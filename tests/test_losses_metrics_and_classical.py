import math
import numpy as np
import pytest
import torch

from losses_and_metrics import (
    CompositePoseLoss,
    compute_3d_obb_iou,
    compute_sample_obb_metrics,
    geodesic_so3_loss,
    r6d_to_rotmat,
)
from evaluate_classical_obb import clean_body_cluster, fit_classical_obb


def _rot_z(theta_rad: float) -> np.ndarray:
    c, s = math.cos(theta_rad), math.sin(theta_rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


# ---------------------------------------------------------------------------
# 1. Rotation & Loss Tests
# ---------------------------------------------------------------------------

def test_r6d_to_rotmat_orthonormal_and_det() -> None:
    rng = torch.Generator().manual_seed(42)
    r6d = torch.randn(16, 6, generator=rng)
    R = r6d_to_rotmat(r6d)
    assert R.shape == (16, 3, 3)

    eye = torch.eye(3).unsqueeze(0).expand(16, 3, 3)
    assert torch.allclose(torch.bmm(R.transpose(1, 2), R), eye, atol=1e-5)
    dets = torch.linalg.det(R)
    assert torch.allclose(dets, torch.ones(16), atol=1e-5)


def test_geodesic_so3_loss_zero_and_finite_grad() -> None:
    r6d = torch.tensor([[1.0, 0.0, 0.0, 0.0, 1.0, 0.0]], requires_grad=True)
    R_pred = r6d_to_rotmat(r6d)
    R_gt = R_pred.detach().clone()

    loss = geodesic_so3_loss(R_pred, R_gt)
    assert float(loss.item()) < 1e-5
    loss.backward()
    assert r6d.grad is not None
    assert torch.all(torch.isfinite(r6d.grad))


def test_geodesic_so3_loss_known_angle() -> None:
    R_id = torch.eye(3).unsqueeze(0)
    R_90 = torch.from_numpy(_rot_z(math.pi / 2.0)).float().unsqueeze(0)
    loss = geodesic_so3_loss(R_id, R_90)
    assert abs(float(loss.item()) - (math.pi / 2.0)) < 1e-4


def test_composite_pose_loss_exact_and_gradients() -> None:
    criterion = CompositePoseLoss(w_t=1.0, w_r=10.0, w_dims=1.0, w_offset=1.0, beta_mm=2.0)

    t_gt = torch.tensor([[10.0, -5.0, 380.0]])
    r6d_gt = torch.tensor([[1.0, 0.0, 0.0, 0.0, 1.0, 0.0]])
    dims_gt = torch.tensor([[42.0, 48.0, 44.0]])
    off_gt = torch.tensor([[0.0, 0.0, -22.0]])

    targets = {
        "gt_t_mm": t_gt,
        "gt_r6d": r6d_gt,
        "gt_dims_mm": dims_gt,
        "gt_bbox_offset_mm": off_gt,
    }

    # Exact match -> near-zero loss
    pred_exact = {
        "t_mm": t_gt.clone(),
        "r6d": r6d_gt.clone(),
        "dims_mm": dims_gt.clone(),
        "bbox_offset_mm": off_gt.clone(),
    }
    loss_exact, stats = criterion(pred_exact, targets)
    assert float(loss_exact.item()) < 1e-4
    assert set(stats.keys()) == {"loss_total", "loss_t", "loss_r", "loss_dims", "loss_off"}

    # Perturbed match -> finite gradients on all heads
    pred_pert = {
        "t_mm": (t_gt + 5.0).requires_grad_(True),
        "r6d": (r6d_gt + torch.tensor([[0.0, 0.3, 0.0, -0.3, 0.0, 0.0]])).requires_grad_(True),
        "dims_mm": (dims_gt - 4.0).requires_grad_(True),
        "bbox_offset_mm": (off_gt + 3.0).requires_grad_(True),
    }
    loss_pert, _ = criterion(pred_pert, targets)
    loss_pert.backward()
    for k, v in pred_pert.items():
        assert v.grad is not None and torch.all(torch.isfinite(v.grad)), f"Bad grad on {k}"


# ---------------------------------------------------------------------------
# 2. Exact 3D OBB IoU & Sample Metrics Tests
# ---------------------------------------------------------------------------

def test_3d_obb_iou_cases() -> None:
    R = _rot_z(0.45)
    c1 = np.array([12.0, -8.0, 410.0])
    d1 = np.array([40.0, 50.0, 46.0])

    # Identical rotated boxes -> IoU = 1.0
    assert abs(compute_3d_obb_iou(c1, R, d1, c1, R, d1) - 1.0) < 1e-6

    # Disjoint boxes -> IoU = 0.0
    assert compute_3d_obb_iou(c1, R, d1, c1 + np.array([120.0, 0.0, 0.0]), R, d1) == 0.0

    # Half-overlapping axis-aligned boxes -> inter = 0.5V, union = 1.5V -> IoU = 1/3
    R_eye = np.eye(3)
    iou_half = compute_3d_obb_iou(c1, R_eye, d1, c1 + np.array([20.0, 0.0, 0.0]), R_eye, d1)
    assert abs(iou_half - (1.0 / 3.0)) < 1e-5

    # Symmetry check on rotated boxes
    c2 = c1 + np.array([8.0, -5.0, 4.0])
    R2 = _rot_z(-0.2)
    d2 = np.array([38.0, 52.0, 44.0])
    iou_ab = compute_3d_obb_iou(c1, R, d1, c2, R2, d2)
    iou_ba = compute_3d_obb_iou(c2, R2, d2, c1, R, d1)
    assert 0.0 < iou_ab < 1.0
    assert abs(iou_ab - iou_ba) < 1e-6


def test_compute_sample_obb_metrics() -> None:
    gt_R = np.eye(3)
    gt_t = np.array([0.0, -20.0, 400.0])
    gt_off = np.array([0.0, 0.0, -22.0])
    gt_dims = np.array([40.0, 46.0, 44.0])
    gt_center = gt_t + gt_R @ gt_off

    # Exact prediction without pred_t_mm
    m_exact = compute_sample_obb_metrics(
        pred_center_mm=gt_center,
        pred_R=gt_R,
        pred_dims_mm=gt_dims,
        gt_t_mm=gt_t,
        gt_R=gt_R,
        gt_dims_mm=gt_dims,
        gt_bbox_offset_mm=gt_off,
        pred_t_mm=None,
    )
    assert "pedicel_err_mm" not in m_exact
    assert m_exact["body_center_err_mm"] < 1e-6
    assert m_exact["stem_angle_deg"] < 1e-4
    assert m_exact["obb_iou_3d"] > 0.9999
    assert m_exact["obb_iou_50"] == 1.0

    # 90-degree rotated stem & shifted pedicel
    pred_R_90 = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
    m_rot = compute_sample_obb_metrics(
        pred_center_mm=gt_center + np.array([3.0, 4.0, 0.0]),
        pred_R=pred_R_90,
        pred_dims_mm=np.array([40.0, 50.0, 44.0]),
        gt_t_mm=gt_t,
        gt_R=gt_R,
        gt_dims_mm=gt_dims,
        gt_bbox_offset_mm=gt_off,
        pred_t_mm=gt_t + np.array([0.0, 0.0, 5.0]),
    )
    assert abs(m_rot["body_center_err_mm"] - 5.0) < 1e-5
    assert abs(m_rot["stem_angle_deg"] - 90.0) < 1e-3
    assert abs(m_rot["gripper_width_err_mm"] - 4.0) < 1e-5
    assert abs(m_rot["pedicel_err_mm"] - 5.0) < 1e-5


# ---------------------------------------------------------------------------
# 3. Classical OBB & Clustering Tests
# ---------------------------------------------------------------------------

def _make_synthetic_tomato_cloud(seed: int = 42) -> tuple:
    rng = np.random.default_rng(seed)
    # Dense ellipsoid body centered at (0, 0, 400), radius ~22 mm
    phi = rng.uniform(0, 2 * np.pi, size=300)
    costheta = rng.uniform(-1, 1, size=300)
    u = np.sqrt(1.0 - costheta ** 2)
    body = np.column_stack([20.0 * u * np.cos(phi), 23.0 * u * np.sin(phi), 21.0 * costheta])
    body += np.array([0.0, 0.0, 400.0])

    # Stem cylinder starting at gt_t = (0, -21, 400) along gt_z = (0, -1, 0) (camera-up)
    gt_t = np.array([0.0, -21.0, 400.0])
    gt_z = np.array([0.0, -1.0, 0.0])
    h = rng.uniform(0.5, 22.0, size=30)
    stem = gt_t[None, :] + h[:, None] * gt_z[None, :] + rng.normal(0.0, 1.0, size=(30, 3))

    pts_all = np.vstack([body, stem])
    is_body = np.zeros(len(pts_all), dtype=bool)
    is_body[: len(body)] = True
    return pts_all, is_body, gt_t, gt_z


def test_clean_body_cluster_drops_detached_outliers() -> None:
    pts_all, is_body, _, _ = _make_synthetic_tomato_cloud()
    body = pts_all[is_body]
    # Add 10 detached outlier points 40 mm away and duplicate some body points
    outliers = np.array([[45.0, 45.0, 400.0]] * 5 + [[-45.0, -45.0, 400.0]] * 5)
    noisy = np.vstack([body, body[:20], outliers])

    cleaned = clean_body_cluster(noisy, eps_mm=6.0, sor_std_ratio=1.5)
    assert len(cleaned) > 200
    # Ensure detached outliers at +-45 mm were dropped
    assert np.max(np.abs(cleaned[:, 0])) < 30.0


def test_fit_classical_obb_pure_and_hybrid() -> None:
    pts_all, is_body, gt_t, gt_z = _make_synthetic_tomato_cloud()

    # Pure Classical mode
    c_pure, R_pure, dims_pure, t_pure, ped_pure = fit_classical_obb(
        pts_all, is_body_mask=is_body, oracle_gt_t_mm=None
    )
    assert t_pure is None
    assert len(ped_pure) == 0
    assert abs(np.linalg.det(R_pure) - 1.0) < 1e-5
    assert np.all(dims_pure > 30.0)
    assert np.linalg.norm(c_pure - np.array([0.0, 0.0, 400.0])) < 5.0

    # Hybrid Oracle-Pedicel mode
    c_hyb, R_hyb, dims_hyb, t_hyb, ped_hyb = fit_classical_obb(
        pts_all,
        is_body_mask=is_body,
        oracle_gt_t_mm=gt_t,
        oracle_gt_z=gt_z,
        oracle_radius_mm=5.0,
        oracle_length_mm=25.0,
        min_ped_points=5,
    )
    assert t_hyb is not None
    assert len(ped_hyb) >= 5
    assert np.linalg.norm(t_hyb - gt_t) < 6.0
    # Stem axis +Z should align closely with gt_z = (0, -1, 0)
    assert float(np.dot(R_hyb[:, 2], gt_z)) > 0.90

    # Fallback when min_ped_points is higher than available stem points
    _, _, _, t_fb, ped_fb = fit_classical_obb(
        pts_all,
        is_body_mask=is_body,
        oracle_gt_t_mm=gt_t,
        oracle_gt_z=gt_z,
        min_ped_points=999,
    )
    assert t_fb is None
    assert len(ped_fb) == 0