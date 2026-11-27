import argparse
import json
import math
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, get_worker_info

from two_stream_dataset import TwoStreamMultiViewDataset
from two_stream_model import SingleShotTwoStreamNet
from losses_and_metrics import CompositePoseLoss, compute_sample_obb_metrics, r6d_to_rotmat


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id: int) -> None:
    """Reseeds per-worker RNGs (including TwoStreamMultiViewDataset.rng) to prevent duplicate batches."""
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)
    info = get_worker_info()
    if info is not None and hasattr(info.dataset, "rng"):
        info.dataset.rng = np.random.default_rng(worker_seed)


def apply_inplane_roll_aug_n1(
    rgb: torch.Tensor,
    bbox_rays: torch.Tensor,
    pcd_cN: torch.Tensor,
    targets: Dict[str, torch.Tensor],
    max_roll_deg: float = 35.0,
    roll_p: float = 0.75,
    angles_rad: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
    """
    Applies a consistent random in-plane roll R_z(theta) around camera C_N's
    optical axis (+Z) to the single-view RGB crop, bbox_rays, 3D point cloud,
    and canonicalized GT targets (preserving camera-locked +X exactly).
    """
    apply_mask = None
    if angles_rad is None:
        if max_roll_deg <= 0.0 or roll_p <= 0.0:
            return rgb, bbox_rays, pcd_cN, targets
        max_rad = math.radians(max_roll_deg)
        angles_rad = torch.empty(rgb.shape[0], device=rgb.device, dtype=rgb.dtype).uniform_(-max_rad, max_rad)
        if roll_p < 1.0:
            apply_mask = torch.rand(rgb.shape[0], device=rgb.device) < roll_p
            angles_rad = torch.where(apply_mask, angles_rad, torch.zeros_like(angles_rad))

    cos_a = torch.cos(angles_rad)  # (B,)
    sin_a = torch.sin(angles_rad)  # (B,)
    zeros = torch.zeros_like(cos_a)
    ones = torch.ones_like(cos_a)

    R_z = torch.stack(
        [
            torch.stack([cos_a, -sin_a, zeros], dim=-1),
            torch.stack([sin_a, cos_a, zeros], dim=-1),
            torch.stack([zeros, zeros, ones], dim=-1),
        ],
        dim=-2,
    )  # (B, 3, 3)

    # 1. Rotate 64x64 RGB crop
    theta_2x3 = torch.stack(
        [
            torch.stack([cos_a, sin_a, zeros], dim=-1),
            torch.stack([-sin_a, cos_a, zeros], dim=-1),
        ],
        dim=-2,
    )
    grid = F.affine_grid(theta_2x3, rgb.size(), align_corners=False)
    rgb_rot = F.grid_sample(rgb, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    if apply_mask is not None:
        rgb_rot = torch.where(apply_mask.view(rgb.shape[0], 1, 1, 1), rgb_rot, rgb)

    # 2. Rotate bbox_rays (rx, ry)
    rx, ry = bbox_rays[:, 0], bbox_rays[:, 1]
    bbox_rot = torch.stack(
        [rx * cos_a - ry * sin_a, rx * sin_a + ry * cos_a, bbox_rays[:, 2], bbox_rays[:, 3]],
        dim=-1,
    )

    # 3. Rotate 3D points pcd_cN: (B, M, 3)
    pcd_rot = torch.einsum("bij,bmj->bmi", R_z, pcd_cN)

    # 4. Rotate GT translation and 6D rotation
    gt_t_rot = torch.einsum("bij,bj->bi", R_z, targets["gt_t_mm"])
    gt_r1 = torch.einsum("bij,bj->bi", R_z, targets["gt_r6d"][:, :3])
    gt_r2 = torch.einsum("bij,bj->bi", R_z, targets["gt_r6d"][:, 3:6])
    targets_rot = {
        "gt_t_mm": gt_t_rot,
        "gt_r6d": torch.cat([gt_r1, gt_r2], dim=-1),
        "gt_dims_mm": targets["gt_dims_mm"],
        "gt_bbox_offset_mm": targets["gt_bbox_offset_mm"],
    }
    return rgb_rot, bbox_rot, pcd_rot, targets_rot


def _compute_cam_lock_cos(t_pred_mm: np.ndarray, R_pred: np.ndarray) -> float:
    """
    Alignment of predicted +X with the camera-facing ray projected orthogonal to +Z.
    Matches TwoStreamMultiViewDataset._canonicalize_xy_to_camera (GT == 1.000).
    """
    z_pred = R_pred[:, 2]
    v_cam = -t_pred_mm / (np.linalg.norm(t_pred_mm) + 1e-8)
    if abs(float(np.dot(v_cam, z_pred))) > 0.99:
        v_cam = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    v_proj = v_cam - float(np.dot(v_cam, z_pred)) * z_pred
    v_proj = v_proj / (np.linalg.norm(v_proj) + 1e-8)
    return float(np.dot(R_pred[:, 0], v_proj))


def build_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer, epochs: int, warmup_epochs: int
) -> torch.optim.lr_scheduler.LambdaLR:
    """Linear warmup from 0.1x to 1.0x LR, followed by cosine decay to 0.01x LR."""
    warmup = max(0, min(warmup_epochs, epochs - 1))

    def lr_lambda(epoch_idx: int) -> float:
        if warmup > 0 and epoch_idx < warmup:
            return 0.1 + 0.9 * float(epoch_idx + 1) / float(warmup)
        progress = float(epoch_idx - warmup) / float(max(1, epochs - warmup))
        return 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


@torch.no_grad()
def evaluate_model(
    model: SingleShotTwoStreamNet,
    loader: DataLoader,
    criterion: CompositePoseLoss,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    loss_keys = ("loss_total", "loss_t", "loss_r", "loss_dims", "loss_off")
    loss_accum: Dict[str, List[float]] = {k: [] for k in loss_keys}
    records: List[Dict[str, float]] = []
    cam_lock_cos: List[float] = []

    for batch in loader:
        # Slice reference frame C_N (index -1) for Single-Shot N=1
        rgb = batch["rgb"][:, -1].to(device)
        bbox_rays = batch["bbox_rays"][:, -1].to(device)
        pcd_cN = batch["pcd_cN"][:, -1].to(device)

        targets = {
            "gt_t_mm": batch["gt_t_mm"].to(device),
            "gt_r6d": batch["gt_r6d"].to(device),
            "gt_dims_mm": batch["gt_dims_mm"].to(device),
            "gt_bbox_offset_mm": batch["gt_bbox_offset_mm"].to(device),
        }
        pred = model(rgb, bbox_rays, pcd_cN)
        _, stats = criterion(pred, targets)
        for k in loss_keys:
            loss_accum[k].append(stats[k])

        R_pred = r6d_to_rotmat(pred["r6d"]).cpu().numpy()
        R_gt = r6d_to_rotmat(targets["gt_r6d"]).cpu().numpy()
        t_pred = pred["t_mm"].cpu().numpy()
        dims_pred = pred["dims_mm"].cpu().numpy()
        off_pred = pred["bbox_offset_mm"].cpu().numpy()

        t_gt = targets["gt_t_mm"].cpu().numpy()
        dims_gt = targets["gt_dims_mm"].cpu().numpy()
        off_gt = targets["gt_bbox_offset_mm"].cpu().numpy()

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
            records.append(m)
            cam_lock_cos.append(_compute_cam_lock_cos(t_pred[b], R_pred[b]))

    summary: Dict[str, float] = {
        "num_samples": float(len(records)),
        "cam_lock_cos": float(np.mean(cam_lock_cos)) if cam_lock_cos else 0.0,
    }
    for k in loss_keys:
        summary[k] = float(np.mean(loss_accum[k])) if loss_accum[k] else 0.0
    if records:
        for k in records[0].keys():
            summary[k] = float(np.mean([r[k] for r in records]))
    return summary


def train_one_seed(
    seed: int,
    data_root: Path,
    out_dir: Path,
    epochs: int,
    warmup_epochs: int,
    batch_size: int,
    lr: float,
    backbone_lr_scale: float,
    weight_decay: float,
    w_r: float,
    fusion_dropout: float,
    color_jitter: bool,
    roll_aug_deg: float,
    num_points: int,
    baseline_range_mm: Tuple[float, float],
    eval_baselines_mm: Tuple[float, ...],
    samples_per_epoch: int,
    num_workers: int,
    device: torch.device,
) -> Dict[str, object]:
    set_seed(seed)

    train_ds = TwoStreamMultiViewDataset(
        split_dir=data_root / "train",
        window_size=5,
        num_points=num_points,
        is_train=True,
        baseline_range_mm=baseline_range_mm,
        samples_per_epoch=samples_per_epoch,
        seed=seed,
    )
    val_ds = TwoStreamMultiViewDataset(
        split_dir=data_root / "val",
        window_size=5,
        num_points=num_points,
        is_train=False,
        eval_baselines_mm=eval_baselines_mm,
        seed=seed,
    )
    test_ds = TwoStreamMultiViewDataset(
        split_dir=data_root / "test",
        window_size=5,
        num_points=num_points,
        is_train=False,
        eval_baselines_mm=eval_baselines_mm,
        seed=seed,
    )

    loader_gen = torch.Generator()
    loader_gen.manual_seed(seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        worker_init_fn=seed_worker,
        generator=loader_gen,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True
    )

    model = SingleShotTwoStreamNet(
        fused_dim=128,
        modality_drop_p=0.15,
        fusion_dropout=fusion_dropout,
        pretrained_resnet=True,
        color_jitter=color_jitter,
        jitter_std_mm=1.5,
    ).to(device)
    criterion = CompositePoseLoss(w_t=1.0, w_r=w_r, w_dims=1.0, w_offset=1.0, beta_mm=2.0)
    optimizer = torch.optim.AdamW(
        model.param_groups(lr=lr, backbone_lr_scale=backbone_lr_scale),
        weight_decay=weight_decay,
    )
    scheduler = build_warmup_cosine_scheduler(optimizer, epochs=epochs, warmup_epochs=warmup_epochs)

    ckpt_path = out_dir / f"best_n1_seed{seed}.pt"
    best_val_loss = float("inf")
    loss_keys = ("loss_total", "loss_t", "loss_r", "loss_dims", "loss_off")

    for epoch in range(1, epochs + 1):
        model.train()
        train_stats: Dict[str, List[float]] = {k: [] for k in loss_keys}
        for batch in train_loader:
            rgb = batch["rgb"][:, -1].to(device)
            bbox_rays = batch["bbox_rays"][:, -1].to(device)
            pcd_cN = batch["pcd_cN"][:, -1].to(device)
            targets = {
                "gt_t_mm": batch["gt_t_mm"].to(device),
                "gt_r6d": batch["gt_r6d"].to(device),
                "gt_dims_mm": batch["gt_dims_mm"].to(device),
                "gt_bbox_offset_mm": batch["gt_bbox_offset_mm"].to(device),
            }

            if roll_aug_deg > 0.0:
                rgb, bbox_rays, pcd_cN, targets = apply_inplane_roll_aug_n1(
                    rgb, bbox_rays, pcd_cN, targets, max_roll_deg=roll_aug_deg
                )

            optimizer.zero_grad(set_to_none=True)
            pred = model(rgb, bbox_rays, pcd_cN)
            loss, stats = criterion(pred, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            for k in loss_keys:
                train_stats[k].append(stats[k])

        scheduler.step()
        val_metrics = evaluate_model(model, val_loader, criterion, device)

        if val_metrics["loss_total"] < best_val_loss:
            best_val_loss = val_metrics["loss_total"]
            torch.save(
                {"epoch": epoch, "seed": seed, "model_state": model.state_dict(), "val_metrics": val_metrics},
                ckpt_path,
            )

        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(
                f"[Seed {seed} | Ep {epoch:02d}/{epochs}] "
                f"Train={np.mean(train_stats['loss_total']):.2f} "
                f"(t={np.mean(train_stats['loss_t']):.2f}, r={np.mean(train_stats['loss_r']):.3f}, "
                f"d={np.mean(train_stats['loss_dims']):.2f}, o={np.mean(train_stats['loss_off']):.2f}) | "
                f"ValLoss={val_metrics['loss_total']:.2f} | "
                f"ValIoU={val_metrics['obb_iou_3d']:.3f} | "
                f"ValPed={val_metrics['pedicel_err_mm']:.2f}mm | "
                f"ValStem={val_metrics['stem_angle_deg']:.1f}° | "
                f"CamLock={val_metrics['cam_lock_cos']:.3f}"
            )

    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    test_overall = evaluate_model(model, test_loader, criterion, device)
    print(
        f"==> [Seed {seed} TEST Overall (N={int(test_overall['num_samples'])}, best_ep={ckpt['epoch']})] "
        f"OBB_IoU={test_overall['obb_iou_3d']:.3f} (IoU@0.5={test_overall['obb_iou_50']*100:.1f}%) | "
        f"Pedicel={test_overall['pedicel_err_mm']:.2f}mm | "
        f"BodyCenter={test_overall['body_center_err_mm']:.2f}mm | "
        f"StemAngle={test_overall['stem_angle_deg']:.1f}° | "
        f"GripperW={test_overall['gripper_width_err_mm']:.2f}mm | "
        f"8-Corner={test_overall['corner_err_mm']:.2f}mm | "
        f"CamLock={test_overall['cam_lock_cos']:.3f}"
    )

    by_baseline: Dict[str, Dict[str, float]] = {}
    for b_mm in eval_baselines_mm:
        b_ds = TwoStreamMultiViewDataset(
            split_dir=data_root / "test",
            window_size=5,
            num_points=num_points,
            is_train=False,
            eval_baselines_mm=(b_mm,),
            seed=seed,
        )
        if len(b_ds) == 0:
            continue
        b_loader = DataLoader(
            b_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True
        )
        b_metrics = evaluate_model(model, b_loader, criterion, device)
        key = f"{b_mm:g}mm"
        by_baseline[key] = b_metrics
        print(
            f"    [Baseline {key} (N={int(b_metrics['num_samples'])})] "
            f"OBB_IoU={b_metrics['obb_iou_3d']:.3f} (IoU@0.5={b_metrics['obb_iou_50']*100:.1f}%) | "
            f"Pedicel={b_metrics['pedicel_err_mm']:.2f}mm | "
            f"BodyCenter={b_metrics['body_center_err_mm']:.2f}mm | "
            f"StemAngle={b_metrics['stem_angle_deg']:.1f}°"
        )

    return {"overall": test_overall, "by_baseline": by_baseline}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & Evaluate Single-Shot (N=1) Two-Stream Baseline")
    parser.add_argument("--data_root", type=Path, required=True, help="Root cache dir containing train/val/test")
    parser.add_argument("--out_dir", type=Path, default=Path("runs/n1_baseline"), help="Output directory for checkpoints & JSON")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 999], help="Random seeds")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--warmup_epochs", type=int, default=3, help="Linear LR warmup epochs before cosine decay")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--backbone_lr_scale", type=float, default=0.33, help="LR multiplier for pretrained ResNet-18")
    parser.add_argument("--weight_decay", type=float, default=1e-3, help="AdamW weight decay")
    parser.add_argument("--w_r", type=float, default=10.0, help="Weight for Geodesic SO(3) rotation loss")
    parser.add_argument("--fusion_dropout", type=float, default=0.20, help="Dropout inside TwoStreamEncoder fusion MLP")
    parser.add_argument("--no_color_jitter", action="store_true", help="Disable foreground RGB color jitter during training")
    parser.add_argument("--roll_aug_deg", type=float, default=35.0, help="Max +/- in-plane roll augmentation (deg); 0 disables")
    parser.add_argument("--num_points", type=int, default=256, help="Points per view sampled from cache")
    parser.add_argument("--train_baseline_min", type=float, default=40.0, help="Min training inter-view baseline (mm)")
    parser.add_argument("--train_baseline_max", type=float, default=160.0, help="Max training inter-view baseline (mm)")
    parser.add_argument("--eval_baselines", type=float, nargs="+", default=[60.0, 100.0, 150.0], help="Eval inter-view baselines (mm)")
    parser.add_argument("--samples_per_epoch", type=int, default=2000)
    parser.add_argument("--num_workers", type=int, default=4)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    eval_baselines = tuple(args.eval_baselines)
    baseline_range = (args.train_baseline_min, args.train_baseline_max)
    color_jitter = not args.no_color_jitter
    print(
        f"Running N=1 Two-Stream baseline on {device} | seeds={args.seeds} | "
        f"color_jitter={color_jitter} roll_aug=±{args.roll_aug_deg:g}° wd={args.weight_decay} w_r={args.w_r:g} | "
        f"num_points={args.num_points} | eval_baselines_mm={eval_baselines}"
    )

    per_seed: Dict[str, Dict[str, object]] = {}
    for seed in args.seeds:
        per_seed[str(seed)] = train_one_seed(
            seed=seed,
            data_root=args.data_root,
            out_dir=args.out_dir,
            epochs=args.epochs,
            warmup_epochs=args.warmup_epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            backbone_lr_scale=args.backbone_lr_scale,
            weight_decay=args.weight_decay,
            w_r=args.w_r,
            fusion_dropout=args.fusion_dropout,
            color_jitter=color_jitter,
            roll_aug_deg=args.roll_aug_deg,
            num_points=args.num_points,
            baseline_range_mm=baseline_range,
            eval_baselines_mm=eval_baselines,
            samples_per_epoch=args.samples_per_epoch,
            num_workers=args.num_workers,
            device=device,
        )

    # Aggregate mean +/- std across seeds (overall)
    first_overall = per_seed[str(args.seeds[0])]["overall"]
    metric_keys = list(first_overall.keys())
    aggregate: Dict[str, Dict[str, float]] = {}
    for k in metric_keys:
        vals = np.array([per_seed[str(s)]["overall"][k] for s in args.seeds], dtype=np.float64)
        aggregate[k] = {"mean": float(vals.mean()), "std": float(vals.std())}

    # Aggregate per baseline
    aggregate_by_baseline: Dict[str, Dict[str, Dict[str, float]]] = {}
    first_by_b = per_seed[str(args.seeds[0])]["by_baseline"]
    for b_key in first_by_b.keys():
        aggregate_by_baseline[b_key] = {}
        for k in metric_keys:
            vals = np.array([per_seed[str(s)]["by_baseline"][b_key][k] for s in args.seeds], dtype=np.float64)
            aggregate_by_baseline[b_key][k] = {"mean": float(vals.mean()), "std": float(vals.std())}

    if len(args.seeds) > 1:
        print(f"\n=== Single-Shot (N=1) {len(args.seeds)}-Seed Overall Summary (mean ± std) ===")
        for k in metric_keys:
            print(f"  {k:24s}: {aggregate[k]['mean']:.4f} ± {aggregate[k]['std']:.4f}")
        for b_key, b_agg in aggregate_by_baseline.items():
            print(f"\n=== Single-Shot (N=1) Baseline {b_key} Summary (mean ± std) ===")
            for k in ("obb_iou_3d", "obb_iou_50", "pedicel_err_mm", "body_center_err_mm", "stem_angle_deg", "gripper_width_err_mm", "corner_err_mm", "cam_lock_cos"):
                if k in b_agg:
                    print(f"  {k:24s}: {b_agg[k]['mean']:.4f} ± {b_agg[k]['std']:.4f}")

    with (args.out_dir / "n1_results.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "config": {
                    "seeds": args.seeds,
                    "epochs": args.epochs,
                    "warmup_epochs": args.warmup_epochs,
                    "batch_size": args.batch_size,
                    "lr": args.lr,
                    "backbone_lr_scale": args.backbone_lr_scale,
                    "weight_decay": args.weight_decay,
                    "w_r": args.w_r,
                    "fusion_dropout": args.fusion_dropout,
                    "color_jitter": color_jitter,
                    "roll_aug_deg": args.roll_aug_deg,
                    "num_points": args.num_points,
                    "baseline_range_mm": list(baseline_range),
                    "eval_baselines_mm": list(eval_baselines),
                    "samples_per_epoch": args.samples_per_epoch,
                },
                "per_seed": per_seed,
                "aggregate": aggregate,
                "aggregate_by_baseline": aggregate_by_baseline,
            },
            f,
            indent=2,
        )


if __name__ == "__main__":
    main()