from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import json
import logging
import cv2
import numpy as np
import matplotlib.pyplot as plt
import open3d as o3d

from scene_loader import LoadedScene, SceneLoader
from scene_projector import ProjectionOutput, SceneProjector

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CacheConfig:
    min_visibility: float = 0.35
    min_mask_pixels: int = 64
    min_depth_inliers: int = 32
    median_thresh_mm: float = 25.0
    cache_points: int = 512             # Pool size per frame; Dataset subsamples M=256 at runtime
    crop_size: int = 64
    pad_ratio: float = 0.10
    scale: float = 0.985
    calyx_in_mm: bool = True
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    seed: int = 42

def load_aligned_T_wo(
    scene_dir: Path, tom_id: str, T_wo_orig: np.ndarray, scale: float = 0.985
) -> np.ndarray:
    """Maps T_wo from raw mesh.obj space to the pedicel-aligned canonical frame."""
    num = tom_id.split("_")[-1]
    align_path = scene_dir / "models" / f"m{num}" / "T_align.json"
    if not align_path.is_file():
        logger.warning("No T_align.json for %s; using raw T_wo", tom_id)
        return T_wo_orig

    with align_path.open("r", encoding="utf-8") as f:
        T_align_mm = np.array(json.load(f)["T_align"], dtype=np.float64)

    # Convert T_align translation from mm to meters (and match mesh scale)
    T_align_mm[:3, 3] = (T_align_mm[:3, 3] / 1000.0) * scale
    return T_wo_orig @ np.linalg.inv(T_align_mm) # T_w,aligned = T_w,o @ (T_aligned,o)^-1

def load_aligned_mesh(
    scene_dir: Path, tom_id: str, scale: float = 0.985
) -> o3d.geometry.TriangleMesh:
    """Loads a mesh.obj and applies pedicel-alignment if T_align.json is available."""
    num = tom_id.split("_")[-1]
    model_dir = scene_dir / "models" / f"m{num}"
    mesh_path = model_dir / "model" / "mesh.obj"
    align_path = model_dir / "T_align.json"
    mesh = o3d.io.read_triangle_mesh(str(mesh_path))
    mesh.scale(scale * 1000.0, center=np.zeros(3))  # Scale to meters
    
    num = tom_id.split("_")[-1]
    align_path = scene_dir / "models" / f"m{num}" / "T_align.json"
    

    if align_path.is_file():
        with align_path.open("r", encoding="utf-8") as f:
            T_align_mm = np.array(json.load(f)["T_align"], dtype=np.float64)
            T_align_mm[:3, 3] *= scale
            mesh.transform(T_align_mm)
    else:
        logger.warning("No T_align.json found for %s; rendering unaligned mesh.", mesh_path)

    return mesh


def extract_crop_and_bbox_ray(
    img_rgb: np.ndarray,
    mask: np.ndarray,
    K: np.ndarray,
    out_size: int = 64,
    pad_ratio: float = 0.10,
) -> Tuple[np.ndarray, np.ndarray]:
    masked = img_rgb.copy()
    masked[~mask] = 0

    ys, xs = np.where(mask)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1

    side = int(np.ceil(max(y1 - y0, x1 - x0) * (1.0 + pad_ratio)))
    cy, cx = 0.5 * (y0 + y1), 0.5 * (x0 + x1)

    fx, fy = float(K[0, 0]), float(K[1, 1])
    k_cx, k_cy = float(K[0, 2]), float(K[1, 2])
    bbox_ray = np.array(
        [(cx - k_cx) / fx, (cy - k_cy) / fy, side / fx, side / fy],
        dtype=np.float32,
    )

    # Fixed side x side canvas so (cx, cy) stays centered even at image borders
    top = int(round(cy)) - side // 2
    left = int(round(cx)) - side // 2
    sq = np.zeros((side, side, 3), dtype=np.uint8)

    sy0, sx0 = max(0, top), max(0, left)
    sy1, sx1 = min(img_rgb.shape[0], top + side), min(img_rgb.shape[1], left + side)
    if sy1 > sy0 and sx1 > sx0:
        sq[sy0 - top : sy1 - top, sx0 - left : sx1 - left] = masked[sy0:sy1, sx0:sx1]

    resized = cv2.resize(sq, (out_size, out_size), interpolation=cv2.INTER_AREA)
    return resized, bbox_ray


def extract_local_depth_points(
    depth_mm: np.ndarray,
    mask: np.ndarray,
    body_mask: np.ndarray,
    K_inv: np.ndarray,
    cache_points: int,
    median_thresh_mm: float,
    rng: np.random.Generator,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Filters depth by median +-25mm, back-projects into C_i (mm), and samples cache_points."""
    ys, xs = np.where(mask & (depth_mm > 0))
    if len(xs) == 0:
        return None

    z_mm = depth_mm[ys, xs].astype(np.float32)
    z_med = float(np.median(z_mm))
    inliers = np.abs(z_mm - z_med) <= median_thresh_mm

    xs, ys, z_mm = xs[inliers], ys[inliers], z_mm[inliers]
    if len(xs) == 0:
        return None

    body_eroded = cv2.erode(body_mask.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1) > 0
    is_body = body_eroded[ys, xs]

    uv1 = np.vstack([xs, ys, np.ones_like(xs, dtype=np.float32)])
    pts_ci_mm = ((K_inv @ uv1) * z_mm[None, :]).T.astype(np.float32)

    replace = len(pts_ci_mm) < cache_points
    idx = rng.choice(len(pts_ci_mm), size=cache_points, replace=replace)
    return pts_ci_mm[idx], is_body[idx]


def assign_instance_splits(
    instance_keys: List[str],
    train_ratio: float,
    val_ratio: float,
    seed: int,
    scene_to_cluster: Optional[Dict[str, str]] = None,
    existing_split_map: Optional[Dict[str, str]] = None,
) -> Dict[str, str]:
    """
    Assigns each 'scene_name/tom_id' to train/val/test using deficit-based balancing.
    Recordings sharing a cluster in `scene_to_cluster` are grouped by 'cluster/tom_id'
    so the same physical tomato never leaks across splits.
    """
    split_map = dict(existing_split_map) if existing_split_map else {}
    cluster_map = scene_to_cluster or {}

    # Group instance_keys by physical tomato: f"{cluster}/{tom_id}"
    groups: Dict[str, List[str]] = {}
    for inst_key in sorted(set(instance_keys)):
        scene_name, tom_id = inst_key.split("/", 1)
        cluster = cluster_map.get(scene_name, scene_name)
        phys_key = f"{cluster}/{tom_id}"
        groups.setdefault(phys_key, []).append(inst_key)

    # Inherit existing split if any recording of this physical tomato was already assigned
    unassigned_phys: List[str] = []
    for phys_key, members in groups.items():
        known = next((split_map[m] for m in members if m in split_map), None)
        if known is not None:
            for m in members:
                split_map[m] = known
        else:
            unassigned_phys.append(phys_key)

    if not unassigned_phys:
        return split_map

    rng = np.random.default_rng(seed + len(split_map))
    rng.shuffle(unassigned_phys)

    test_ratio = max(0.0, 1.0 - train_ratio - val_ratio)
    targets = {"train": train_ratio, "val": val_ratio, "test": test_ratio}

    # Count unique physical tomatoes per split (not duplicate recordings)
    phys_counts = {s: 0 for s in targets}
    for phys_key, members in groups.items():
        if members[0] in split_map and phys_key not in unassigned_phys:
            phys_counts[split_map[members[0]]] += 1

    for phys_key in unassigned_phys:
        total_next = sum(phys_counts.values()) + 1
        best_split = max(
            targets.keys(),
            key=lambda s: targets[s] * total_next - phys_counts[s],
        )
        for m in groups[phys_key]:
            split_map[m] = best_split
        phys_counts[best_split] += 1

    return split_map


def build_instance_caches(
    scene_dirs: List[Union[Path, str]],
    output_dir: Union[Path, str],
    cfg: Optional[CacheConfig] = None,
    scene_to_cluster: Optional[Dict[str, str]] = None,
    overwrite: bool = False,
) -> Dict[str, int]:
    """Saves one .npz cache per tomato instance under output_dir/{split}/."""
    if cfg is None:
        cfg = CacheConfig()

    out_root = Path(output_dir)
    for split in ("train", "val", "test"):
        (out_root / split).mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(cfg.seed)

    loaded_scenes: List[LoadedScene] = []
    all_keys: List[str] = []
    for sdir in scene_dirs:
        scene = SceneLoader(sdir).load_scene()
        loaded_scenes.append(scene)
        for asset in scene.assets:
            all_keys.append(f"{scene.scene_dir.name}/{asset.tom_id}")

    manifest_path = out_root / "manifest.json"
    existing_split_map: Dict[str, str] = {}
    if manifest_path.is_file():
        with manifest_path.open("r", encoding="utf-8") as f:
            existing_split_map = json.load(f).get("split_map", {})

    split_map = assign_instance_splits(
        all_keys,
        cfg.train_ratio,
        cfg.val_ratio,
        cfg.seed,
        scene_to_cluster=scene_to_cluster,
        existing_split_map=existing_split_map,
    )
    counts = {"train": 0, "val": 0, "test": 0}
    manifest: List[Dict[str, object]] = []

    for scene in loaded_scenes:
        scene_name = scene.scene_dir.name

        if not overwrite and all(
            (out_root / split_map[f"{scene_name}/{a.tom_id}"] / f"{scene_name}__{a.tom_id}.npz").is_file()
            for a in scene.assets
        ):
            logger.info("Skipping %s: all instances already cached", scene_name)
            continue

        projector = SceneProjector.from_loaded_scene(
            scene, scale=cfg.scale, calyx_in_mm=cfg.calyx_in_mm
        )
        K_inv = np.linalg.inv(projector.K)

        per_tom: Dict[str, Dict[str, list]] = {
            a.tom_id: {"frame_ids": [], "rgb": [], "bbox": [], "pts": [], "is_body": [], "T_cw": [], "center_w": []}
            for a in scene.assets
        }

        for view in scene.views:
            proj: ProjectionOutput = projector.project_scene(view.T_cw)
            img_rgb: Optional[np.ndarray] = None
            depth_mm: Optional[np.ndarray] = None

            for asset in scene.assets:
                tid = asset.tom_id
                mask = proj.visible_masks.get(tid)
                vis = proj.visibility.get(tid, 0.0)
                if mask is None or vis < cfg.min_visibility or int(mask.sum()) < cfg.min_mask_pixels:
                    continue

                if img_rgb is None:
                    img_rgb = cv2.cvtColor(cv2.imread(str(view.rgb_path)), cv2.COLOR_BGR2RGB)
                    depth_mm = cv2.imread(str(view.depth_path), cv2.IMREAD_UNCHANGED)

                # Quick pre-check on raw depth count before sampling
                valid_raw = int(np.count_nonzero(mask & (depth_mm > 0)))
                if valid_raw < cfg.min_depth_inliers:
                    continue

                body_mask = proj.visible_body_masks[tid]
                res = extract_local_depth_points(
                    depth_mm, mask, body_mask, K_inv, cfg.cache_points, cfg.median_thresh_mm, rng
                )
                if res is None:
                    continue
                pts_ci, pts_is_body = res

                crop, bbox_ray = extract_crop_and_bbox_ray(
                    img_rgb, mask, projector.K, out_size=cfg.crop_size, pad_ratio=cfg.pad_ratio
                )
                per_tom[tid]["frame_ids"].append(view.frame_id)
                per_tom[tid]["rgb"].append(crop)
                per_tom[tid]["bbox"].append(bbox_ray)
                per_tom[tid]["pts"].append(pts_ci)
                per_tom[tid]["is_body"].append(pts_is_body)
                per_tom[tid]["T_cw"].append(view.T_cw.astype(np.float32))
                per_tom[tid]["center_w"].append(view.center_w.astype(np.float32))

        asset_by_id = {a.tom_id: a for a in scene.assets}
        for tid, buf in per_tom.items():
            n_frames = len(buf["frame_ids"])
            if n_frames == 0:
                logger.warning("Skipping %s/%s: 0 valid frames", scene_name, tid)
                continue

            inst_key = f"{scene_name}/{tid}"
            split = split_map[inst_key]
            fname = f"{scene_name}__{tid}.npz"

            T_wo_orig = asset_by_id[tid].T_wo.astype(np.float64)

            T_wo_aligned = load_aligned_T_wo(
                scene.scene_dir, tid, T_wo_orig, scale=cfg.scale
            )
            mesh = load_aligned_mesh(
                scene.scene_dir, tid, scale=cfg.scale
            )
            verts_obj_mm = np.asarray(mesh.sample_points_uniformly(1024).points, dtype=np.float32)
            np.savez(
                out_root / split / fname,
                rgb_crops=np.stack(buf["rgb"], axis=0),            # (T, 64, 64, 3) uint8
                bbox_rays=np.stack(buf["bbox"], axis=0),           # (T, 4) float32
                pts_ci_mm=np.stack(buf["pts"], axis=0),            # (T, 512, 3) float32
                pts_is_body=np.stack(buf["is_body"], axis=0),      # (T, 512) bool
                T_cw=np.stack(buf["T_cw"], axis=0),                # (T, 4, 4) float32 (meters)
                center_w=np.stack(buf["center_w"], axis=0),        # (T, 3) float32 (meters)
                T_wo=T_wo_aligned.astype(np.float32),              # (4, 4) float32 (meters)
                verts_obj_mm=verts_obj_mm.astype(np.float32),      # (V, 3) float32 (mm, in T_wo_aligned frame)
                frame_ids=np.array(buf["frame_ids"]),
            )

            manifest.append({"split": split, "instance_key": inst_key, "file": f"{split}/{fname}", "num_frames": n_frames})
            counts[split] += 1
            logger.info("Saved %s [%s]: %d valid frames", inst_key, split, n_frames)

    with (out_root / "manifest.json").open("w", encoding="utf-8") as f:
        json.dump({"counts": counts, "split_map": split_map, "instances": manifest}, f, indent=2)

    return counts


def visualize_instance_cache(
    npz_path: Union[Path, str],
    body_mesh_path: Optional[Union[Path, str]] = None,
    align_json_path: Optional[Union[Path, str]] = None,
    scale: float = 0.985,
    num_preview: int = 5,
    body_only: bool = False,
) -> None:
    d = np.load(npz_path)
    rgb_crops = d["rgb_crops"]      # (T, 64, 64, 3)
    bbox_rays = d["bbox_rays"]      # (T, 4)
    pts_ci_mm = d["pts_ci_mm"]      # (T, 512, 3)
    pts_is_body = d["pts_is_body"] if body_only else None  # (T, 512) bool
    T_cw = d["T_cw"]                # (T, 4, 4)
    T_wo = d["T_wo"]                # (4, 4) pedicel-aligned T_wo in meters
    frame_ids = d["frame_ids"]

    total = len(rgb_crops)
    idxs = np.linspace(0, total - 1, min(num_preview, total), dtype=int)

    # 1. 2D Check: RGB crops + bbox_rays
    fig, axes = plt.subplots(1, len(idxs), figsize=(3.2 * len(idxs), 3.4))
    if len(idxs) == 1:
        axes = [axes]
    for ax, i in zip(axes, idxs):
        ax.imshow(rgb_crops[i])
        bx, by, bw, bh = bbox_rays[i]
        ax.set_title(f"{frame_ids[i]}\nray=({bx:.2f},{by:.2f}) s={bw:.2f}", fontsize=8)
        ax.axis("off")
    plt.suptitle(f"Cache: {Path(npz_path).name} ({total} valid frames)")
    plt.tight_layout()
    plt.show()

    # 2. 3D Check: Transform sampled frames' points into the last frame C_ref
    T_cw_ref = T_cw[idxs[-1]]
    geoms = []
    palette = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [0, 1, 1]]

    for k, i in enumerate(idxs):
        R_i = T_cw[i][:3, :3]
        t_i = T_cw[i][:3, 3]
        T_wc_i = np.eye(4, dtype=np.float64)
        T_wc_i[:3, :3] = R_i.T
        T_wc_i[:3, 3] = -R_i.T @ t_i

        T_i_to_ref = T_cw_ref @ T_wc_i
        pts_i = pts_ci_mm[i][pts_is_body[i]] if body_only else pts_ci_mm[i]
        if len(pts_i) == 0:
            continue
        pts_ref = pts_i @ T_i_to_ref[:3, :3].T + (T_i_to_ref[:3, 3] * 1000.0)[None, :]

        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(pts_ref)
        pcd.paint_uniform_color(palette[k % len(palette)])
        geoms.append(pcd)

    # Draw the pedicel-aligned coordinate frame at T_ref_obj
    T_ref_obj = T_cw_ref @ T_wo.astype(np.float64)
    T_ref_obj[:3, 3] *= 1000.0
    frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=35.0)
    frame.transform(T_ref_obj)
    geoms.append(frame)

    if body_mesh_path is not None:
        mesh_p = Path(body_mesh_path)
        mesh = o3d.io.read_triangle_mesh(str(mesh_p))
        mesh.scale(scale * 1000.0, center=np.zeros(3))

        if align_json_path is None:
            candidate = mesh_p.parent.parent / "T_align.json"
            if candidate.is_file():
                align_json_path = candidate

        if align_json_path is not None and Path(align_json_path).is_file():
            with open(align_json_path, "r", encoding="utf-8") as f:
                T_align_mm = np.array(json.load(f)["T_align"], dtype=np.float64)
            T_align_mm[:3, 3] *= scale
            mesh.transform(T_align_mm)

        mesh.transform(T_ref_obj)
        wireframe = o3d.geometry.LineSet.create_from_triangle_mesh(mesh)
        wireframe.paint_uniform_color([0.6, 0.6, 0.6])
        geoms.append(wireframe)

    o3d.visualization.draw_geometries(geoms)