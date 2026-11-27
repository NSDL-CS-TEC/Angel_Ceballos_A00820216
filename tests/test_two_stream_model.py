import math
import numpy as np
import pytest
import torch

from losses_and_metrics import CompositePoseLoss, r6d_to_rotmat
from two_stream_model import (
    MultiViewTwoStreamNet,
    PointNetStream,
    PoseRegressionHeads,
    SingleShotTwoStreamNet,
    TwoStreamEncoder,
    VisualStream,
    _apply_fg_color_jitter,
)
from train_eval_n1 import _compute_cam_lock_cos
from train_eval_n5 import apply_inplane_roll_aug


def _make_dummy_n1(bsz: int = 4, num_pts: int = 256):
    rgb = torch.rand(bsz, 3, 64, 64)
    bbox_rays = torch.randn(bsz, 4) * 0.2
    pcd_cN = torch.randn(bsz, num_pts, 3) * 25.0 + torch.tensor([0.0, 0.0, 400.0])
    return rgb, bbox_rays, pcd_cN


def _make_dummy_n5(bsz: int = 3, n_views: int = 5, num_pts: int = 256):
    rgb = torch.rand(bsz, n_views, 3, 64, 64)
    bbox_rays = torch.randn(bsz, n_views, 4) * 0.2
    pcd_cN = torch.randn(bsz, n_views, num_pts, 3) * 25.0 + torch.tensor([0.0, 0.0, 400.0])
    tau_iN = torch.zeros(bsz, n_views, 9)
    # Random translations (mm) for context views, zero for reference view C_N
    tau_iN[:, :-1, :3] = torch.randn(bsz, n_views - 1, 3) * 100.0
    # Valid identity 6D rotation [1, 0, 0, 0, 1, 0]
    tau_iN[..., 3] = 1.0
    tau_iN[..., 7] = 1.0
    return rgb, bbox_rays, pcd_cN, tau_iN


def _make_dummy_targets(bsz: int):
    gt_t_mm = torch.randn(bsz, 3) * 20.0 + torch.tensor([0.0, 0.0, 400.0])
    gt_r6d = torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0]).repeat(bsz, 1)
    gt_dims_mm = torch.full((bsz, 3), 55.0)
    gt_bbox_offset_mm = torch.tensor([0.0, 0.0, -25.0]).repeat(bsz, 1)
    return {
        "gt_t_mm": gt_t_mm,
        "gt_r6d": gt_r6d,
        "gt_dims_mm": gt_dims_mm,
        "gt_bbox_offset_mm": gt_bbox_offset_mm,
    }


def test_fg_color_jitter_preserves_black_background():
    """Foreground color jitter keeps masked 0.0 background pixels strictly zero."""
    rgb = torch.zeros(2, 3, 64, 64)
    rgb[:, :, 16:48, 16:48] = 0.6
    out = _apply_fg_color_jitter(rgb)
    assert out.shape == rgb.shape
    assert (out >= 0.0).all() and (out <= 1.0).all()
    assert (out[:, :, :16, :] == 0.0).all()
    assert (out[:, :, 48:, :] == 0.0).all()


def test_visual_stream_shapes_and_spatial_sensitivity():
    """VisualStream keeps 4x4 layer4 grid and responds to 2D spatial shifts (unlike avgpool)."""
    stream = VisualStream(out_dim=128, pretrained=False).eval()
    rgb = torch.zeros(2, 3, 64, 64)
    rgb[0, 1, 4:16, 4:16] = 1.0
    rgb[1, 1, 48:60, 48:60] = 1.0
    bbox = torch.zeros(2, 4)

    with torch.no_grad():
        f_map = stream._forward_backbone((rgb - stream.img_mean) / stream.img_std)
        assert f_map.shape == (2, 512, 4, 4)
        out = stream(rgb, bbox)
        assert out.shape == (2, 128)
        assert torch.isfinite(out).all()
        assert not torch.allclose(out[0], out[1], atol=1e-4)


def test_pointnet_stream_shapes_and_permutation_invariance():
    """PointNetStream outputs (B, 128) + centroid (B, 3) and is invariant to point order at eval."""
    stream = PointNetStream(out_dim=128, jitter_std_mm=1.5).eval()
    _, _, pcd = _make_dummy_n1(bsz=3, num_pts=256)
    perm = torch.randperm(256)
    pcd_perm = pcd[:, perm, :]

    with torch.no_grad():
        f1, p_bar1 = stream(pcd)
        f2, p_bar2 = stream(pcd_perm)

    assert f1.shape == (3, 128)
    assert p_bar1.shape == (3, 3)
    assert torch.allclose(p_bar1, pcd.mean(dim=1), atol=1e-5)
    assert torch.allclose(f1, f2, atol=1e-5)
    assert torch.allclose(p_bar1, p_bar2, atol=1e-5)


def test_two_stream_encoder_modality_dropout_eval_determinism():
    """TwoStreamEncoder is deterministic in eval mode and finite in train mode with dropout."""
    enc = TwoStreamEncoder(stream_dim=128, fused_dim=128, modality_drop_p=0.5, pretrained_resnet=False)
    rgb, bbox, pcd = _make_dummy_n1(bsz=4)

    enc.train()
    f_tr, p_tr = enc(rgb, bbox, pcd)
    assert f_tr.shape == (4, 128)
    assert p_tr.shape == (4, 3)
    assert torch.isfinite(f_tr).all()

    enc.eval()
    with torch.no_grad():
        f_ev1, _ = enc(rgb, bbox, pcd)
        f_ev2, _ = enc(rgb, bbox, pcd)
    assert torch.allclose(f_ev1, f_ev2, atol=1e-6)


def test_pose_regression_heads_initialization_and_constraints():
    """PoseRegressionHeads starts near ~45 mm dims and valid identity rotation for zero input."""
    heads = PoseRegressionHeads(in_dim=128).eval()
    with torch.no_grad():
        heads.head_dims[-1].weight.zero_()
        heads.head_r6d[-1].weight.zero_()
        feat = torch.zeros(2, 128)
        p_bar = torch.tensor([[10.0, -5.0, 400.0], [0.0, 0.0, 350.0]])
        out = heads(feat, p_bar)

    assert torch.allclose(out["dims_mm"], torch.full((2, 3), 45.0), atol=1e-3)
    assert (out["dims_mm"] > 1.0).all()
    R = r6d_to_rotmat(out["r6d"])
    eye = torch.eye(3).unsqueeze(0).repeat(2, 1, 1)
    assert torch.allclose(R, eye, atol=1e-5)


def test_single_shot_forward_backward_and_param_groups():
    """SingleShotTwoStreamNet runs forward/backward cleanly and partitions all params for differential LR."""
    model = SingleShotTwoStreamNet(fused_dim=128, pretrained_resnet=False)
    groups = model.param_groups(lr=3e-4, backbone_lr_scale=0.33)
    assert len(groups) == 2
    assert math.isclose(groups[0]["lr"], 3e-4 * 0.33, rel_tol=1e-6)
    assert math.isclose(groups[1]["lr"], 3e-4, rel_tol=1e-6)

    g0_ids = {id(p) for p in groups[0]["params"]}
    g1_ids = {id(p) for p in groups[1]["params"]}
    all_ids = {id(p) for p in model.parameters()}
    assert g0_ids.isdisjoint(g1_ids)
    assert g0_ids | g1_ids == all_ids

    rgb, bbox, pcd = _make_dummy_n1(bsz=4)
    targets = _make_dummy_targets(bsz=4)
    criterion = CompositePoseLoss()

    pred = model(rgb, bbox, pcd)
    loss, stats = criterion(pred, targets)
    assert torch.isfinite(loss)
    assert set(stats.keys()) == {"loss_total", "loss_t", "loss_r", "loss_dims", "loss_off"}

    loss.backward()
    grads_present = [p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad]
    assert all(grads_present)


@pytest.mark.parametrize("n_views", [2, 5, 7, 10])
@pytest.mark.parametrize("use_pose_pe", [True, False])
@pytest.mark.parametrize("anchor_mode", ["mean", "ref"])
def test_multiview_forward_backward_variants(n_views: int, use_pose_pe: bool, anchor_mode: str):
    """MultiViewTwoStreamNet handles arbitrary N views (2, 5, 7, 10), pose PE ablation, and anchor modes."""
    model = MultiViewTwoStreamNet(
        fused_dim=128,
        num_layers=2,
        num_heads=4,
        pretrained_resnet=False,
        use_pose_pe=use_pose_pe,
        anchor_mode=anchor_mode,
    )
    rgb, bbox, pcd, tau = _make_dummy_n5(bsz=2, n_views=n_views, num_pts=64)
    targets = _make_dummy_targets(bsz=2)
    criterion = CompositePoseLoss()

    pred = model(rgb, bbox, pcd, tau)
    assert pred["t_mm"].shape == (2, 3)
    assert pred["r6d"].shape == (2, 6)
    assert pred["dims_mm"].shape == (2, 3)
    assert pred["bbox_offset_mm"].shape == (2, 3)
    assert (pred["dims_mm"] > 1.0).all()

    loss, _ = criterion(pred, targets)
    assert torch.isfinite(loss)
    loss.backward()

    pose_pe_has_grad = any(p.grad is not None for p in model.pose_pe.parameters())
    assert pose_pe_has_grad == use_pose_pe


def test_inplane_roll_aug_2d_3d_consistency():
    """In-plane roll rotates 2D crop, 3D points, and canonicalized GT consistently (+90 deg check)."""
    rgb = torch.zeros(1, 5, 3, 64, 64)
    # Bright dot at top-center of crop (row=16, col=32) -> (x=0, y=-0.5 in normalized coords)
    rgb[:, :, :, 14:18, 30:34] = 1.0
    bbox = torch.tensor([[[0.0, 0.0, 0.2, 0.2]] * 5])
    # 3D point projecting to top-center: X=0, Y=-20, Z=400 -> X/Z=0, Y/Z=-0.05 -> v_crop = (-0.05/0.2 + 0.5)*64 = 16
    pcd = torch.tensor([[[[0.0, -20.0, 400.0]]] * 5])
    tau = torch.zeros(1, 5, 9)
    tau[..., 3] = 1.0
    tau[..., 7] = 1.0

    # Canonicalized GT at t=[0, -20, 400] with z=[0, -1, 0]
    t_gt = np.array([0.0, -20.0, 400.0])
    z_gt = np.array([0.0, -1.0, 0.0])
    v_cam = -t_gt / np.linalg.norm(t_gt)
    x_gt = v_cam - np.dot(v_cam, z_gt) * z_gt
    x_gt /= np.linalg.norm(x_gt)
    y_gt = np.cross(z_gt, x_gt)
    targets = {
        "gt_t_mm": torch.from_numpy(t_gt).float().unsqueeze(0),
        "gt_r6d": torch.from_numpy(np.concatenate([x_gt, y_gt])).float().unsqueeze(0),
        "gt_dims_mm": torch.tensor([[50.0, 50.0, 50.0]]),
        "gt_bbox_offset_mm": torch.tensor([[0.0, 0.0, -25.0]]),
    }

    angle = torch.tensor([math.pi / 2.0])  # +90 deg: top-center moves to mid-right (row=32, col=48)
    rgb_r, bbox_r, pcd_r, tau_r, tgt_r = apply_inplane_roll_aug(
        rgb, bbox, pcd, tau, targets, angles_rad=angle
    )

    # 3D point (0, -20, 400) rotated +90 deg around +Z -> (+20, 0, 400)
    assert torch.allclose(pcd_r[0, -1, 0], torch.tensor([20.0, 0.0, 400.0]), atol=1e-4)
    # Bright patch in rotated 2D image should now peak near row=32, col=48
    img_sum = rgb_r[0, -1, 0]
    peak_y, peak_x = divmod(int(img_sum.argmax()), 64)
    assert abs(peak_y - 32) <= 2 and abs(peak_x - 48) <= 2

    # Camera-locked +X must remain exact (CamLockCos == 1.000) after roll
    R_rot = r6d_to_rotmat(tgt_r["gt_r6d"])[0].numpy()
    cos_val = _compute_cam_lock_cos(tgt_r["gt_t_mm"][0].numpy(), R_rot)
    assert math.isclose(cos_val, 1.0, abs_tol=1e-5)


def test_cam_lock_cos_equals_one_for_canonicalized_gt():
    """Orthogonal-projected CamLockCos must equal 1.000 for any camera-locked GT frame."""
    rng = np.random.default_rng(0)
    for _ in range(10):
        t_mm = rng.uniform([-100.0, -100.0, 250.0], [100.0, 100.0, 600.0])
        z_obj = rng.normal(size=3)
        z_obj /= np.linalg.norm(z_obj)

        v_cam = -t_mm / np.linalg.norm(t_mm)
        if abs(float(np.dot(v_cam, z_obj))) > 0.99:
            v_cam = np.array([0.0, 1.0, 0.0])
        x_obj = v_cam - np.dot(v_cam, z_obj) * z_obj
        x_obj /= np.linalg.norm(x_obj)
        y_obj = np.cross(z_obj, x_obj)
        R_gt = np.column_stack([x_obj, y_obj, z_obj])

        cos_val = _compute_cam_lock_cos(t_mm, R_gt)
        assert math.isclose(cos_val, 1.0, abs_tol=1e-6)