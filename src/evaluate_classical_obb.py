import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import open3d as o3d

from two_stream_dataset import TwoStreamMultiViewDataset
from losses_and_metrics import compute_sample_obb_metrics


def _canonicalize_xy_to_camera_np(center_mm: np.ndarray, z_axis: np.ndarray) -> np.ndarray:
    """
    Locks +X toward camera C_N origin given an estimated stem axis +Z and reference point.
    Matches TwoStreamMultiViewDataset._canonicalize_xy_to_camera.
    """
    z_obj = z_axis / (np.linalg.norm(z_axis) + 1e-8)
    v_cam = -center_mm / (np.linalg.norm(center_mm) + 1e-8)
    if abs(float(np.dot(v_cam, z_obj))) > 0.99:
        v_cam = np.array([0.0, 1.0, 0.0], dtype=np.float64)

    x_obj = v_cam - np.dot(v_cam, z_obj) * z_obj
    x_obj = x_obj / (np.linalg.norm(x_obj) + 1e-8)
    y_obj = np.cross(z_obj, x_obj)
    return np.column_stack([x_obj, y_obj, z_obj]).astype(np.float64)


def clean_body_cluster(
    pts_mm: np.ndarray,
    eps_mm: float = 6.0,
    min_points: int = 4,
    sor_neighbors: int = 16,
    sor_std_ratio: float = 1.0,
) -> np.ndarray:
    """
    Cleans body point cloud using deduplicated DBSCAN clustering + SOR:
    1. Deduplicates resampled points so duplicate pixels cannot bias cluster counts.
    2. Runs DBSCAN (`eps_mm`, `min_points`) and keeps only the largest connected
       cluster, dropping isolated flying pixels (> eps_mm away).
    3. Applies SOR (`sor_neighbors`, `sor_std_ratio`) to trim sparse attached tails.
    """
    pts_unique = np.unique(pts_mm.astype(np.float64), axis=0)
    if len(pts_unique) < 10:
        return pts_unique

    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts_unique))
    labels = np.asarray(
        pcd.cluster_dbscan(eps=eps_mm, min_points=min_points, print_progress=False)
    )

    valid_labels = labels[labels >= 0]
    if len(valid_labels) > 0:
        counts = np.bincount(valid_labels)
        largest_id = int(np.argmax(counts))
        cluster_idx = np.where(labels == largest_id)[0]
        if len(cluster_idx) >= 6:
            pcd = pcd.select_by_index(cluster_idx)

    # Statistical outlier removal for sparse attached tails
    n_pts = len(pcd.points)
    if n_pts >= sor_neighbors + 4:
        pcd_clean, _ = pcd.remove_statistical_outlier(
            nb_neighbors=min(sor_neighbors, n_pts - 1),
            std_ratio=sor_std_ratio,
        )
        if len(pcd_clean.points) >= 6:
            pcd = pcd_clean

    return np.asarray(pcd.points, dtype=np.float64)


def fit_classical_obb(
    pts_mm: np.ndarray,
    is_body_mask: Optional[np.ndarray] = None,
    eps_mm: float = 6.0,
    sor_std_ratio: float = 1.0,
    extent_q: float = 0.02,
    oracle_gt_t_mm: Optional[np.ndarray] = None,
    oracle_gt_z: Optional[np.ndarray] = None,
    oracle_radius_mm: float = 5.0,
    oracle_length_mm: float = 25.0,
    min_ped_points: int = 5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray], np.ndarray]:
    """
    Hybrid Classical Depth Centroid + PCA/OBB baseline on C_N point cloud.
    1. Pedicel sampling runs on the FULL raw point cloud `pts_mm` (before body
       masking/clustering) so calyx/stem points are preserved for direction estimation.
    2. Body OBB estimation runs ONLY on `pts_mm[is_body_mask]` (when provided),
       cleaned via deduplicated DBSCAN largest-cluster selection + SOR, using
       [extent_q, 1 - extent_q] quantiles so thin crossing stems don't stretch the box.
    Returns:
        center_hat, R_hat, dims_hat, pred_t_mm, ped_pts
    """
    if is_body_mask is not None and int(np.count_nonzero(is_body_mask)) >= 6:
        raw_body = pts_mm[is_body_mask.astype(bool)]
    else:
        raw_body = pts_mm
    body_pts = clean_body_cluster(
        raw_body, eps_mm=eps_mm, sor_std_ratio=sor_std_ratio
    )
    p_bar = body_pts.mean(axis=0)
    centered = body_pts - p_bar[None, :]

    pred_t_mm: Optional[np.ndarray] = None
    ped_pts = np.empty((0, 3), dtype=np.float64)

    if oracle_gt_t_mm is not None:
        rel = pts_mm.astype(np.float64) - oracle_gt_t_mm[None, :]
        if oracle_gt_z is not None:
            z_gt = oracle_gt_z.astype(np.float64)
            z_gt = z_gt / (np.linalg.norm(z_gt) + 1e-8)
            h = rel @ z_gt
            radial = np.linalg.norm(rel - h[:, None] * z_gt[None, :], axis=-1)
            mask = (h >= -2.0) & (h <= oracle_length_mm) & (radial <= oracle_radius_mm)
        else:
            mask = np.linalg.norm(rel, axis=-1) <= oracle_radius_mm

        cand_ped = pts_mm[mask].astype(np.float64)
        if len(cand_ped) >= min_ped_points:
            ped_pts = cand_ped
            ped_mean = ped_pts.mean(axis=0)

            ped_centered = ped_pts - ped_mean[None, :]
            ped_cov = (ped_centered.T @ ped_centered) / max(1, len(ped_centered) - 1)
            eigvals, eigvecs = np.linalg.eigh(ped_cov)
            z_hat = eigvecs[:, int(np.argmax(eigvals))]

            if float(np.dot(z_hat, ped_mean - p_bar)) < 0.0:
                z_hat = -z_hat

            proj_z = ped_centered @ z_hat
            pred_t_mm = ped_mean + float(np.quantile(proj_z, 0.10)) * z_hat

    if pred_t_mm is None:
        v_cam = -p_bar / (np.linalg.norm(p_bar) + 1e-8)
        proj = centered - (centered @ v_cam)[:, None] * v_cam[None, :]
        cov = (proj.T @ proj) / max(1, len(proj) - 1)
        eigvals, eigvecs = np.linalg.eigh(cov)
        z_hat = eigvecs[:, int(np.argmax(eigvals))]
        if float(np.dot(z_hat, np.array([0.0, -1.0, 0.0]))) < 0.0:
            z_hat = -z_hat

    ref_point = pred_t_mm if pred_t_mm is not None else p_bar
    R_hat = _canonicalize_xy_to_camera_np(ref_point, z_hat)

    pts_local = centered @ R_hat
    if 0.0 < extent_q < 0.5 and len(pts_local) >= 20:
        p_min = np.quantile(pts_local, extent_q, axis=0)
        p_max = np.quantile(pts_local, 1.0 - extent_q, axis=0)
    else:
        p_min = pts_local.min(axis=0)
        p_max = pts_local.max(axis=0)
    dims_hat = np.maximum(p_max - p_min, 1.0)
    center_local = 0.5 * (p_min + p_max)
    center_hat = p_bar + R_hat @ center_local

    return center_hat, R_hat, dims_hat, pred_t_mm, ped_pts


def evaluate_classical(
    test_dir: Path,
    num_views: int = 1,
    window_size: int = 5,
    num_points: int = 512,
    eval_baselines_mm: Tuple[float, ...] = (60.0, 100.0, 150.0),
    eps_mm: float = 6.0,
    sor_std_ratio: float = 1.0,
    extent_q: float = 0.02,
    simulate_oracle_pedicel: bool = False,
    oracle_radius_mm: float = 5.0,
    oracle_length_mm: float = 25.0,
    min_ped_points: int = 5,
) -> Dict[str, float]:
    ds = TwoStreamMultiViewDataset(
        split_dir=test_dir,
        window_size=window_size,
        num_points=num_points,
        is_train=False,
        eval_baselines_mm=eval_baselines_mm,
    )

    records: List[Dict[str, float]] = []
    ped_hits = 0
    for i in range(len(ds)):
        sample = ds[i]
        pcd_cN = sample["pcd_cN"].numpy()  # (window_size, M, 3)
        has_body_mask = "pcd_is_body" in sample

        if num_views == 1:
            pts_mm = pcd_cN[-1]
            is_body = sample["pcd_is_body"][-1].numpy().astype(bool) if has_body_mask else None
        elif num_views == window_size:
            pts_mm = pcd_cN.reshape(-1, 3)
            is_body = sample["pcd_is_body"].numpy().reshape(-1).astype(bool) if has_body_mask else None
        else:
            raise ValueError(f"Expected num_views in (1, {window_size}), got {num_views}")

        gt_t_mm = sample["gt_t_mm"].numpy().astype(np.float64)
        gt_r6d = sample["gt_r6d"].numpy()
        x_gt = gt_r6d[:3] / (np.linalg.norm(gt_r6d[:3]) + 1e-8)
        y_gt = gt_r6d[3:6] / (np.linalg.norm(gt_r6d[3:6]) + 1e-8)
        z_gt = np.cross(x_gt, y_gt)
        gt_R = np.column_stack([x_gt, y_gt, z_gt]).astype(np.float64)

        gt_dims_mm = sample["gt_dims_mm"].numpy().astype(np.float64)
        gt_off_mm = sample["gt_bbox_offset_mm"].numpy().astype(np.float64)

        c_hat, R_hat, dims_hat, t_hat, _ = fit_classical_obb(
            pts_mm,
            is_body_mask=is_body,
            eps_mm=eps_mm,
            sor_std_ratio=sor_std_ratio,
            extent_q=extent_q,
            oracle_gt_t_mm=gt_t_mm if simulate_oracle_pedicel else None,
            oracle_gt_z=z_gt if simulate_oracle_pedicel else None,
            oracle_radius_mm=oracle_radius_mm,
            oracle_length_mm=oracle_length_mm,
            min_ped_points=min_ped_points,
        )
        if t_hat is not None:
            ped_hits += 1

        metrics = compute_sample_obb_metrics(
            pred_center_mm=c_hat,
            pred_R=R_hat,
            pred_dims_mm=dims_hat,
            gt_t_mm=gt_t_mm,
            gt_R=gt_R,
            gt_dims_mm=gt_dims_mm,
            gt_bbox_offset_mm=gt_off_mm,
            pred_t_mm=t_hat,
        )
        records.append(metrics)

    summary: Dict[str, float] = {
        "num_samples": float(len(records)),
        "pedicel_hit_rate": float(ped_hits / max(1, len(records))),
    }
    base_keys = [
        "body_center_err_mm",
        "stem_angle_deg",
        "gripper_width_err_mm",
        "dims_l1_mm",
        "corner_err_mm",
        "obb_iou_3d",
        "obb_iou_50",
    ]
    for k in base_keys:
        vals = np.array([r[k] for r in records], dtype=np.float64)
        summary[f"{k}_mean"] = float(vals.mean()) if len(vals) else 0.0
        summary[f"{k}_std"] = float(vals.std()) if len(vals) else 0.0

    ped_vals = np.array(
        [r["pedicel_err_mm"] for r in records if "pedicel_err_mm" in r],
        dtype=np.float64,
    )
    if len(ped_vals) > 0:
        summary["pedicel_err_mm_mean"] = float(ped_vals.mean())
        summary["pedicel_err_mm_std"] = float(ped_vals.std())
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Classical Depth Centroid + PCA/OBB Baseline")
    parser.add_argument("--test_dir", type=Path, required=True, help="Path to test split .npz directory")
    parser.add_argument("--window_size", type=int, default=5, help="Multi-view window size")
    parser.add_argument("--num_points", type=int, default=512, help="Points per view in TwoStreamMultiViewDataset")
    parser.add_argument("--eval_baselines", type=float, nargs="+", default=[60.0, 100.0, 150.0], help="Eval inter-view baselines (mm)")
    parser.add_argument("--eps_mm", type=float, default=8.0, help="DBSCAN neighborhood radius (mm) for body clustering")
    parser.add_argument("--sor_std_ratio", type=float, default=1.0, help="Statistical outlier removal std ratio")
    parser.add_argument("--extent_q", type=float, default=0.02, help="Lower/upper quantile for OBB extent fitting")
    parser.add_argument("--oracle_radius_mm", type=float, default=5.0, help="Cylinder radius around stem axis for oracle pedicel check")
    parser.add_argument("--oracle_length_mm", type=float, default=25.0, help="Cylinder length along +gt_z from gt_t_mm")
    parser.add_argument("--min_ped_points", type=int, default=5, help="Minimum pedicel points before falling back to pure classical PCA")
    parser.add_argument("--out_json", type=Path, default=None, help="Optional path to save JSON summary")
    args = parser.parse_args()

    eval_baselines = tuple(args.eval_baselines)
    configs = [
        ("Classical OBB (N=1, C5)", 1, False),
        (f"Classical OBB (N={args.window_size}, Fused)", args.window_size, False),
        ("Hybrid Classical + Oracle Pedicel (N=1)", 1, True),
        (f"Hybrid Classical + Oracle Pedicel (N={args.window_size})", args.window_size, True),
    ]

    results: Dict[str, object] = {}
    for label, n_views, use_oracle in configs:
        overall = evaluate_classical(
            test_dir=args.test_dir,
            num_views=n_views,
            window_size=args.window_size,
            num_points=args.num_points,
            eval_baselines_mm=eval_baselines,
            eps_mm=args.eps_mm,
            sor_std_ratio=args.sor_std_ratio,
            extent_q=args.extent_q,
            simulate_oracle_pedicel=use_oracle,
            oracle_radius_mm=args.oracle_radius_mm,
            oracle_length_mm=args.oracle_length_mm,
            min_ped_points=args.min_ped_points,
        )
        ped_str = ""
        if use_oracle and "pedicel_err_mm_mean" in overall:
            ped_str = f" | Pedicel={overall['pedicel_err_mm_mean']:.2f}mm (hit={overall['pedicel_hit_rate']*100:.1f}%)"
        print(
            f"[{label}] N_samples={int(overall['num_samples'])} | "
            f"BodyCenter={overall['body_center_err_mm_mean']:.2f}±{overall['body_center_err_mm_std']:.2f}mm | "
            f"OBB_IoU={overall['obb_iou_3d_mean']:.3f} (IoU@0.5={overall['obb_iou_50_mean']*100:.1f}%) | "
            f"8-Corner={overall['corner_err_mm_mean']:.2f}mm | "
            f"StemAngle={overall['stem_angle_deg_mean']:.1f}° | "
            f"GripperW={overall['gripper_width_err_mm_mean']:.2f}mm"
            f"{ped_str}"
        )

        by_baseline: Dict[str, Dict[str, float]] = {}
        for b_mm in eval_baselines:
            b_res = evaluate_classical(
                test_dir=args.test_dir,
                num_views=n_views,
                window_size=args.window_size,
                num_points=args.num_points,
                eval_baselines_mm=(b_mm,),
                eps_mm=args.eps_mm,
                sor_std_ratio=args.sor_std_ratio,
                extent_q=args.extent_q,
                simulate_oracle_pedicel=use_oracle,
                oracle_radius_mm=args.oracle_radius_mm,
                oracle_length_mm=args.oracle_length_mm,
                min_ped_points=args.min_ped_points,
            )
            key = f"{b_mm:g}mm"
            by_baseline[key] = b_res
            b_ped = f" | Pedicel={b_res['pedicel_err_mm_mean']:.2f}mm" if (use_oracle and "pedicel_err_mm_mean" in b_res) else ""
            print(
                f"    [Baseline {key} (N={int(b_res['num_samples'])})] "
                f"OBB_IoU={b_res['obb_iou_3d_mean']:.3f} (IoU@0.5={b_res['obb_iou_50_mean']*100:.1f}%) | "
                f"BodyCenter={b_res['body_center_err_mm_mean']:.2f}mm | "
                f"StemAngle={b_res['stem_angle_deg_mean']:.1f}°{b_ped}"
            )

        results[label] = {"overall": overall, "by_baseline": by_baseline}

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        with args.out_json.open("w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()