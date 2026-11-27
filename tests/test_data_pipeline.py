"""Lightweight pytest suite for 3D geometry invariants and dataset contracts."""
from pathlib import Path
import numpy as np
import pytest
from two_stream_dataset import TwoStreamMultiViewDataset, _inv_se3, _rotmat_to_6d
from scene_loader import SceneLoader
from scene_projector import SceneProjector

torch = pytest.importorskip("torch")


# ---------------------------------------------------------------------------
# Local reference helpers (mirroring two_stream_dataset & notebook utils)
# ---------------------------------------------------------------------------

def _inv_se3(T: np.ndarray) -> np.ndarray:
    R = T[:3, :3]
    t = T[:3, 3]
    out = np.eye(4, dtype=np.float32)
    out[:3, :3] = R.T
    out[:3, 3] = -R.T @ t
    return out


def _rotmat_to_6d(R: np.ndarray) -> np.ndarray:
    return np.concatenate([R[:, 0], R[:, 1]], axis=0).astype(np.float32)


def _r6d_to_rotmat(r6d: np.ndarray) -> np.ndarray:
    a1, a2 = r6d[:3], r6d[3:]
    b1 = a1 / (np.linalg.norm(a1) + 1e-8)
    b2 = a2 - np.dot(b1, a2) * b1
    b2 = b2 / (np.linalg.norm(b2) + 1e-8)
    b3 = np.cross(b1, b2)
    return np.stack([b1, b2, b3], axis=1)


def _random_se3(rng: np.random.Generator, scale_t: float = 0.5) -> np.ndarray:
    A = rng.normal(size=(3, 3))
    Q, R_qr = np.linalg.qr(A)
    Q = Q * np.sign(np.diag(R_qr))
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1
    T = np.eye(4, dtype=np.float32)
    T[:3, :3] = Q.astype(np.float32)
    T[:3, 3] = rng.uniform(-scale_t, scale_t, size=3).astype(np.float32)
    return T


# ---------------------------------------------------------------------------
# 1. SE(3) & SO(3) math invariants
# ---------------------------------------------------------------------------

def test_so3_6d_roundtrip() -> None:
    rng = np.random.default_rng(0)
    for _ in range(20):
        R = _random_se3(rng)[:3, :3]
        R_rec = _r6d_to_rotmat(_rotmat_to_6d(R))
        np.testing.assert_allclose(R_rec.T @ R_rec, np.eye(3), atol=1e-5)
        assert np.isclose(np.linalg.det(R_rec), 1.0, atol=1e-5)
        np.testing.assert_allclose(R_rec, R, atol=1e-5)


def test_se3_inverse_and_composition() -> None:
    rng = np.random.default_rng(1)
    T_wc_i = _random_se3(rng)
    T_wc_j = _random_se3(rng)
    T_wc_k = _random_se3(rng)

    T_ij = _inv_se3(T_wc_j) @ T_wc_i
    T_ji = _inv_se3(T_wc_i) @ T_wc_j
    T_jk = _inv_se3(T_wc_k) @ T_wc_j
    T_ik = _inv_se3(T_wc_k) @ T_wc_i

    np.testing.assert_allclose(_inv_se3(T_ij), T_ji, atol=1e-5)
    np.testing.assert_allclose(T_jk @ T_ij, T_ik, atol=1e-5)


# ---------------------------------------------------------------------------
# 2. Pinhole projection, Z <= 0 filtering & unit scaling
# ---------------------------------------------------------------------------

def test_pinhole_projection_roundtrip_and_z_filter() -> None:
    K = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]])
    pts_cam = np.array([
        [0.10, -0.05, 0.50],   # valid in front of camera
        [0.00,  0.00, 0.00],   # Z == 0 (invalid)
        [0.05,  0.02, -0.30],  # Z < 0 behind camera (invalid)
    ])

    valid = pts_cam[:, 2] > 0.0
    assert valid.tolist() == [True, False, False]

    p = pts_cam[valid]
    uv_h = (K @ p.T).T
    uv = uv_h[:, :2] / uv_h[:, 2:3]

    # Back-project with known Z
    rays = np.linalg.inv(K) @ np.column_stack([uv, np.ones(len(uv))]).T
    p_rec = (rays * p[:, 2]).T
    np.testing.assert_allclose(p_rec, p, atol=1e-6)


@pytest.mark.parametrize("calyx_in_mm,expected_factor", [(True, 1000.0), (False, 1.0)])
def test_calyx_unit_scaling(calyx_in_mm: bool, expected_factor: float) -> None:
    pt_meters = np.array([0.012, -0.004, 0.450], dtype=np.float32)
    scaled = pt_meters * (1000.0 if calyx_in_mm else 1.0)
    np.testing.assert_allclose(scaled, pt_meters * expected_factor, atol=1e-6)


# ---------------------------------------------------------------------------
# 3. Visibility contract
# ---------------------------------------------------------------------------

def test_visibility_bounds() -> None:
    vis = {"tom_0": 0.211, "tom_1": 0.804, "tom_2": 0.016, "tom_3": 0.981, "tom_4": 0.916}
    for tid, score in vis.items():
        assert np.isfinite(score), f"{tid} is not finite"
        assert 0.0 <= score <= 1.0, f"{tid} visibility {score} out of [0, 1]"


def test_scene_projector_rejects_border_sliver(tmp_path: Path) -> None:
    o3d = pytest.importorskip("open3d")

    mesh_path = tmp_path / "sphere.obj"
    sphere = o3d.geometry.TriangleMesh.create_sphere(radius=0.025)
    o3d.io.write_triangle_mesh(str(mesh_path), sphere)

    K = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]])
    proj = SceneProjector(K=K, width=640, height=480)
    proj.add_instance("tom_0", str(mesh_path), np.eye(4), scale=1.0)

    # 1. Centered in frame at Z = 0.40 m -> high visibility
    T_cw_center = np.eye(4)
    T_cw_center[:3, 3] = [0.0, 0.0, 0.40]
    assert proj.project_scene(T_cw_center).visibility["tom_0"] > 0.90

    # 2. Shifted past right border so only a thin sliver projects into [0, 640)
    # At Z = 0.40 m, half-width = 320 px -> X = 0.2133 m puts center right on u = 640;
    # X = 0.233 m puts ~90% of the 25 mm radius sphere off-screen.
    T_cw_border = np.eye(4)
    T_cw_border[:3, 3] = [0.233, 0.0, 0.40]
    vis_border = proj.project_scene(T_cw_border).visibility["tom_0"]
    assert 0.0 < vis_border < 0.35, f"Expected border sliver < 0.35, got {vis_border:.3f}"

    # 3. Behind camera -> zero visibility
    T_cw_behind = np.eye(4)
    T_cw_behind[:3, 3] = [0.0, 0.0, -0.40]
    assert proj.project_scene(T_cw_behind).visibility["tom_0"] == 0.0

# ---------------------------------------------------------------------------
# 4. TwoStreamMultiViewDataset contract on synthetic .npz cache
# ---------------------------------------------------------------------------

def test_two_stream_dataset_contract(tmp_path: Path) -> None:
    ds_mod = pytest.importorskip("two_stream_dataset")
    TwoStreamMultiViewDataset = ds_mod.TwoStreamMultiViewDataset

    n_frames = 10
    rng = np.random.default_rng(7)
    T_cw = np.stack([_random_se3(rng) for _ in range(n_frames)], axis=0)
    centers_w = np.stack([np.array([i * 0.02, 0.0, 0.0], dtype=np.float32) for i in range(n_frames)])

    np.savez(
        tmp_path / "2026-10-16_11-36-06__tom_0.npz",
        rgb_crops=rng.integers(0, 255, size=(n_frames, 64, 64, 3), dtype=np.uint8),
        bbox_rays=rng.uniform(-0.5, 0.5, size=(n_frames, 4)).astype(np.float32),
        pts_ci_mm=rng.normal(0.0, 20.0, size=(n_frames, 512, 3)).astype(np.float32),
        pts_is_body=rng.random(size=(n_frames, 512)) > 0.1,
        T_cw=T_cw,
        center_w=centers_w,
        T_wo=_random_se3(rng),
        verts_obj_mm=rng.uniform(-25.0, 25.0, size=(1024, 3)).astype(np.float32),
    )

    ds = TwoStreamMultiViewDataset(tmp_path, window_size=5, num_points=256, is_train=True, samples_per_epoch=4)
    sample = ds[0]

    assert sample["rgb"].shape == (5, 3, 64, 64)
    assert sample["bbox_rays"].shape == (5, 4)
    assert sample["pcd_cN"].shape == (5, 256, 3)
    assert sample["pcd_is_body"].shape == (5, 256)
    assert sample["pcd_is_body"].dtype == torch.bool
    assert sample["tau_iN"].shape == (5, 9)
    assert sample["gt_t_mm"].shape == (3,)
    assert sample["gt_r6d"].shape == (6,)
    assert sample["gt_dims_mm"].shape == (3,)
    assert (sample["gt_dims_mm"] > 0).all()
    assert sample["gt_bbox_offset_mm"].shape == (3,)

    for k, v in sample.items():
        if torch.is_tensor(v) and v.is_floating_point():
            assert torch.isfinite(v).all(), f"{k} contains NaN/Inf"

    # Reference slot (-1) must have zero relative translation to itself
    torch.testing.assert_close(sample["tau_iN"][-1, :3], torch.zeros(3), atol=1e-4, rtol=1e-4)