import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import torch
from torch.utils.data import DataLoader

from two_stream_dataset import TwoStreamMultiViewDataset
from two_stream_model import SingleShotTwoStreamNet, MultiViewTwoStreamNet
from losses_and_metrics import compute_sample_obb_metrics, r6d_to_rotmat


def count_calyx_visible_views(
    pcd_cN: np.ndarray,
    gt_t_mm: np.ndarray,
    gt_R: np.ndarray,
    radius_mm: float = 8.0,
    length_mm: float = 25.0,
    min_ped_points: int = 5,
) -> Tuple[int, List[int]]:
    """
    Counts how many views in a window (N, M, 3) directly observe the pedicel/calyx
    region in 3D (points inside a cylinder of radius `radius_mm` and height
    [-3, length_mm] along +gt_z from gt_t_mm).
    Returns:
        n_vis_views: number of views with >= min_ped_points in the pedicel zone
        per_view_counts: list of point counts for each of the N views
    """
    z_gt = gt_R[:, 2].astype(np.float64)
    z_gt = z_gt / (np.linalg.norm(z_gt) + 1e-8)

    per_view_counts: List[int] = []
    for v in range(pcd_cN.shape[0]):
        rel = pcd_cN[v].astype(np.float64) - gt_t_mm[None, :]
        h = rel @ z_gt
        radial = np.linalg.norm(rel - h[:, None] * z_gt[None, :], axis=-1)
        mask = (h >= -3.0) & (h <= length_mm) & (radial <= radius_mm)
        per_view_counts.append(int(np.count_nonzero(mask)))

    n_vis_views = sum(1 for c in per_view_counts if c >= min_ped_points)
    return n_vis_views, per_view_counts


@torch.no_grad()
def run_calyx_protocol(
    model: torch.nn.Module,
    model_type: str,
    loader: DataLoader,
    device: torch.device,
    radius_mm: float = 8.0,
    length_mm: float = 25.0,
    min_ped_points: int = 5,
) -> List[Dict[str, float]]:
    """Evaluates every test window and tags it with its calyx-visible view count."""
    model.eval()
    rows: List[Dict[str, float]] = []

    for batch in loader:
        rgb = batch["rgb"].to(device)
        bbox_rays = batch["bbox_rays"].to(device)
        pcd_cN = batch["pcd_cN"].to(device)
        tau_iN = batch["tau_iN"].to(device)

        if model_type == "n1":
            pred = model(rgb[:, -1], bbox_rays[:, -1], pcd_cN[:, -1])
        else:
            pred = model(rgb, bbox_rays, pcd_cN, tau_iN)

        R_pred = r6d_to_rotmat(pred["r6d"]).cpu().numpy()
        R_gt = r6d_to_rotmat(batch["gt_r6d"]).numpy()
        t_pred = pred["t_mm"].cpu().numpy()
        dims_pred = pred["dims_mm"].cpu().numpy()
        off_pred = pred["bbox_offset_mm"].cpu().numpy()

        t_gt = batch["gt_t_mm"].numpy()
        dims_gt = batch["gt_dims_mm"].numpy()
        off_gt = batch["gt_bbox_offset_mm"].numpy()
        pcd_np = batch["pcd_cN"].numpy()

        for b in range(len(t_pred)):
            c_pred = t_pred[b] + R_pred[b] @ off_pred[b]
            m = compute_sample_obb_metrics(
                pred_center_mm=c_pred,
                pred_R=R_pred[b],
                pred_dims_mm=dims_pred[b],
                gt_t_mm=t_gt[b],
                gt_R=R_gt[b],
                gt_dims_mm=dims_gt[b],
                gt_bbox_offset_mm=off_gt[b],
                pred_t_mm=t_pred[b],
            )
            n_vis, per_v = count_calyx_visible_views(
                pcd_np[b],
                t_gt[b],
                R_gt[b],
                radius_mm=radius_mm,
                length_mm=length_mm,
                min_ped_points=min_ped_points,
            )
            m["n_calyx_views"] = float(n_vis)
            m["ref_has_calyx"] = 1.0 if per_v[-1] >= min_ped_points else 0.0
            rows.append(m)

    return rows


def summarize_subset(rows: List[Dict[str, float]]) -> Dict[str, float]:
    if not rows:
        return {"num_samples": 0.0}
    keys = [
        "obb_iou_3d",
        "obb_iou_50",
        "pedicel_err_mm",
        "body_center_err_mm",
        "stem_angle_deg",
        "gripper_width_err_mm",
        "corner_err_mm",
    ]
    out: Dict[str, float] = {"num_samples": float(len(rows))}
    for k in keys:
        vals = np.array([r[k] for r in rows], dtype=np.float64)
        out[k] = float(vals.mean())
    return out


def build_model_from_ckpt(
    ckpt_path: Path,
    model_type: str,
    num_layers: int,
    num_heads: int,
    no_pose_pe: bool,
    spatial_grid: int,
    device: torch.device,
) -> torch.nn.Module:
    if model_type == "n1":
        model: torch.nn.Module = SingleShotTwoStreamNet(
            fused_dim=128,
            pretrained_resnet=False,
            color_jitter=False,
            spatial_grid=spatial_grid,
        ).to(device)
    else:
        model = MultiViewTwoStreamNet(
            fused_dim=128,
            num_layers=num_layers,
            num_heads=num_heads,
            pretrained_resnet=False,
            color_jitter=False,
            spatial_grid=spatial_grid,
            use_pose_pe=not no_pose_pe,
        ).to(device)
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Calyx-Visibility Stratified & Filtered Evaluation Protocol (min N calyx views)"
    )
    parser.add_argument("--test_dir", type=Path, required=True, help="Path to test split .npz directory")
    parser.add_argument("--ckpts", type=Path, nargs="+", required=True, help="One or more trained .pt checkpoints (e.g. 3 seeds)")
    parser.add_argument("--model_type", type=str, default="n5", choices=["n1", "n5"], help="Model architecture")
    parser.add_argument("--window_size", type=int, default=5)
    parser.add_argument("--num_points", type=int, default=512)
    parser.add_argument("--eval_baselines", type=float, nargs="+", default=[60.0, 100.0, 150.0])
    parser.add_argument("--min_calyx_views", type=int, nargs="+", default=[0, 1, 2, 3], help="Threshold protocols (>= k calyx-visible views)")
    parser.add_argument("--calyx_radius_mm", type=float, default=8.0, help="Cylinder radius around stem axis (mm)")
    parser.add_argument("--calyx_length_mm", type=float, default=25.0, help="Cylinder length along +gt_z (mm)")
    parser.add_argument("--min_ped_points", type=int, default=5, help="Min 3D points in pedicel cylinder to mark a view as calyx-visible")
    parser.add_argument("--num_layers", type=int, default=2)
    parser.add_argument("--num_heads", type=int, default=4)
    parser.add_argument("--no_pose_pe", action="store_true")
    parser.add_argument("--spatial_grid", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--out_json", type=Path, default=None, help="Optional JSON output path")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = TwoStreamMultiViewDataset(
        split_dir=args.test_dir,
        window_size=args.window_size,
        num_points=args.num_points,
        is_train=False,
        eval_baselines_mm=tuple(args.eval_baselines),
    )
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)

    # Evaluate every checkpoint and aggregate mean +/- std across checkpoints (seeds)
    per_ckpt_thresholds: Dict[str, List[Dict[str, float]]] = {}
    per_ckpt_exact: Dict[str, List[Dict[str, float]]] = {}
    ref_split_records: Dict[str, List[Dict[str, float]]] = {"ref_calyx_occluded": [], "ref_calyx_visible": []}

    for ckpt_p in args.ckpts:
        model = build_model_from_ckpt(
            ckpt_p, args.model_type, args.num_layers, args.num_heads, args.no_pose_pe, args.spatial_grid, device
        )
        rows = run_calyx_protocol(
            model,
            args.model_type,
            loader,
            device,
            radius_mm=args.calyx_radius_mm,
            length_mm=args.calyx_length_mm,
            min_ped_points=args.min_ped_points,
        )

        # Cumulative threshold protocols: >= k calyx views
        for k in args.min_calyx_views:
            key = f">={k}_calyx_views"
            sub = [r for r in rows if r["n_calyx_views"] >= k]
            per_ckpt_thresholds.setdefault(key, []).append(summarize_subset(sub))

        # Exact bucket protocols: == 0 (fully occluded), == 1, ..., == window_size
        for k in range(0, args.window_size + 1):
            key = f"exact_{k}_calyx_views"
            sub = [r for r in rows if int(r["n_calyx_views"]) == k]
            if sub:
                per_ckpt_exact.setdefault(key, []).append(summarize_subset(sub))

        # Reference view C_N occluded vs visible (highlights multi-view recovery!)
        ref_split_records["ref_calyx_occluded"].append(
            summarize_subset([r for r in rows if r["ref_has_calyx"] == 0.0 and r["n_calyx_views"] >= 1])
        )
        ref_split_records["ref_calyx_visible"].append(
            summarize_subset([r for r in rows if r["ref_has_calyx"] == 1.0])
        )

    def _agg(list_of_dicts: List[Dict[str, float]]) -> Dict[str, Dict[str, float]]:
        keys = [k for k in list_of_dicts[0].keys()]
        out: Dict[str, Dict[str, float]] = {}
        for k in keys:
            vals = np.array([d[k] for d in list_of_dicts], dtype=np.float64)
            out[k] = {"mean": float(vals.mean()), "std": float(vals.std())}
        return out

    def _print_row(label: str, agg: Dict[str, Dict[str, float]], total_n: float) -> None:
        n = agg["num_samples"]["mean"]
        if n == 0:
            print(f"  {label:24s} | N=   0 (  0.0%)")
            return
        pct = 100.0 * n / max(1.0, total_n)
        print(
            f"  {label:24s} | N={int(n):4d} ({pct:5.1f}%) | "
            f"IoU={agg['obb_iou_3d']['mean']:.3f}±{agg['obb_iou_3d']['std']:.3f} | "
            f"IoU@0.5={agg['obb_iou_50']['mean']*100:5.1f}% | "
            f"Ped={agg['pedicel_err_mm']['mean']:5.2f}±{agg['pedicel_err_mm']['std']:.2f}mm | "
            f"BodyC={agg['body_center_err_mm']['mean']:4.2f}mm | "
            f"Stem={agg['stem_angle_deg']['mean']:4.1f}±{agg['stem_angle_deg']['std']:.1f}°"
        )

    total_n = float(len(ds))
    print(f"\n=== Calyx-Visibility Evaluation Protocol ({args.model_type.upper()}, {len(args.ckpts)} ckpt(s), total N={int(total_n)}) ===")
    print("  -- Cumulative Thresholds (at least K views see calyx/pedicel) --")
    thresh_agg = {k: _agg(v) for k, v in per_ckpt_thresholds.items()}
    for k, agg in thresh_agg.items():
        _print_row(k, agg, total_n)

    print("\n  -- Exact Calyx-Visible View Count --")
    exact_agg = {k: _agg(v) for k, v in per_ckpt_exact.items()}
    for k, agg in exact_agg.items():
        _print_row(k, agg, total_n)

    print("\n  -- Reference-View Occlusion Recovery (C_N occluded, >=1 aux view sees calyx) --")
    ref_agg = {k: _agg(v) for k, v in ref_split_records.items()}
    for k, agg in ref_agg.items():
        _print_row(k, agg, total_n)

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        with args.out_json.open("w", encoding="utf-8") as f:
            json.dump(
                {
                    "config": {
                        "model_type": args.model_type,
                        "ckpts": [str(p) for p in args.ckpts],
                        "window_size": args.window_size,
                        "num_points": args.num_points,
                        "eval_baselines_mm": args.eval_baselines,
                        "calyx_radius_mm": args.calyx_radius_mm,
                        "calyx_length_mm": args.calyx_length_mm,
                        "min_ped_points": args.min_ped_points,
                    },
                    "thresholds": thresh_agg,
                    "exact_counts": exact_agg,
                    "ref_recovery": ref_agg,
                },
                f,
                indent=2,
            )


if __name__ == "__main__":
    main()