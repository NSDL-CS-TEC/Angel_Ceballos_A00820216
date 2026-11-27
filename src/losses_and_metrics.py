from typing import Dict, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def r6d_to_rotmat(r6d: torch.Tensor) -> torch.Tensor:
    """
    Converts 6D rotation representation (first two columns of R) to a valid
    orthonormal rotation matrix in SO(3) via Gram-Schmidt.
    Args:
        r6d: (..., 6) tensor [col0_x, col0_y, col0_z, col1_x, col1_y, col1_z]
    Returns:
        R: (..., 3, 3) orthonormal rotation matrix with det(R) = +1
    """
    a1 = r6d[..., :3]
    a2 = r6d[..., 3:6]

    b1 = F.normalize(a1, dim=-1, eps=1e-8)
    proj = (b1 * a2).sum(dim=-1, keepdim=True) * b1
    b2 = F.normalize(a2 - proj, dim=-1, eps=1e-8)
    b3 = torch.cross(b1, b2, dim=-1)

    return torch.stack([b1, b2, b3], dim=-1)


def geodesic_so3_loss(R_pred: torch.Tensor, R_gt: torch.Tensor) -> torch.Tensor:
    """
    Numerically stable geodesic distance on SO(3) in radians:
        theta = atan2(||skew(R_rel)||_F / sqrt(2), (tr(R_rel) - 1) / 2)
    Using atan2 avoids the infinite gradient of acos(x) as x -> 1.
    """
    R_rel = torch.matmul(R_pred.transpose(-1, -2), R_gt)
    trace = R_rel[..., 0, 0] + R_rel[..., 1, 1] + R_rel[..., 2, 2]
    cos_theta = 0.5 * (trace - 1.0)

    # Skew-symmetric part of R_rel has Frobenius norm sqrt(2) * |sin(theta)|
    skew_01 = R_rel[..., 2, 1] - R_rel[..., 1, 2]
    skew_02 = R_rel[..., 0, 2] - R_rel[..., 2, 0]
    skew_12 = R_rel[..., 1, 0] - R_rel[..., 0, 1]
    sin_theta = 0.5 * torch.sqrt(
        (skew_01 * skew_01 + skew_02 * skew_02 + skew_12 * skew_12).clamp(min=1e-12)
    )
    return torch.atan2(sin_theta, cos_theta).mean()


class CompositePoseLoss(nn.Module):
    """
    Composite loss for the 12-parameter pedicel-aligned formulation:
      - Smooth-L1 on translation (mm), dimensions (mm), and bbox offset (mm)
      - Geodesic SO(3) loss on orthonormalized 6D rotation
    """

    def __init__(
        self,
        w_t: float = 1.0,
        w_r: float = 10.0,
        w_dims: float = 1.0,
        w_offset: float = 1.0,
        beta_mm: float = 2.0,
    ) -> None:
        super().__init__()
        self.w_t = w_t
        self.w_r = w_r
        self.w_dims = w_dims
        self.w_offset = w_offset
        self.smooth_l1 = nn.SmoothL1Loss(beta=beta_mm)

    def forward(
        self,
        pred: Dict[str, torch.Tensor],
        target: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        loss_t = self.smooth_l1(pred["t_mm"], target["gt_t_mm"])
        loss_dims = self.smooth_l1(pred["dims_mm"], target["gt_dims_mm"])
        loss_off = self.smooth_l1(pred["bbox_offset_mm"], target["gt_bbox_offset_mm"])

        R_pred = r6d_to_rotmat(pred["r6d"])
        R_gt = r6d_to_rotmat(target["gt_r6d"])
        loss_r = geodesic_so3_loss(R_pred, R_gt)

        total = (
            self.w_t * loss_t
            + self.w_r * loss_r
            + self.w_dims * loss_dims
            + self.w_offset * loss_off
        )
        stats = {
            "loss_total": float(total.item()),
            "loss_t": float(loss_t.item()),
            "loss_r": float(loss_r.item()),
            "loss_dims": float(loss_dims.item()),
            "loss_off": float(loss_off.item()),
        }
        return total, stats


def get_obb_corners(
    center: np.ndarray,
    R: np.ndarray,
    dims: np.ndarray,
) -> np.ndarray:
    """
    Returns the 8 ordered 3D corners of an oriented bounding box in shape (8, 3).
    """
    hx, hy, hz = 0.5 * dims
    local_corners = np.array(
        [
            [-hx, -hy, -hz],
            [+hx, -hy, -hz],
            [+hx, +hy, -hz],
            [-hx, +hy, -hz],
            [-hx, -hy, +hz],
            [+hx, -hy, +hz],
            [+hx, +hy, +hz],
            [-hx, +hy, +hz],
        ],
        dtype=np.float64,
    )
    return local_corners @ R.T + center[None, :]


def _box_faces_from_corners(corners: np.ndarray) -> Tuple[np.ndarray, ...]:
    """Returns the 6 outward-oriented quad faces of an OBB given its 8 ordered corners."""
    face_indices = (
        (0, 3, 2, 1),  # -z
        (4, 5, 6, 7),  # +z
        (0, 1, 5, 4),  # -y
        (2, 3, 7, 6),  # +y
        (0, 4, 7, 3),  # -x
        (1, 2, 6, 5),  # +x
    )
    return tuple(corners[list(idx)] for idx in face_indices)


def _clip_poly_against_plane(
    poly: np.ndarray, plane_pt: np.ndarray, plane_outward_normal: np.ndarray
) -> np.ndarray:
    """Clips a 3D convex polygon against the half-space (x - p) . n <= 0."""
    if len(poly) == 0:
        return poly

    dists = (poly - plane_pt[None, :]) @ plane_outward_normal
    eps = 1e-9
    out = []
    n_verts = len(poly)
    for i in range(n_verts):
        curr_v, curr_d = poly[i], dists[i]
        next_v, next_d = poly[(i + 1) % n_verts], dists[(i + 1) % n_verts]
        curr_in = curr_d <= eps
        next_in = next_d <= eps

        if curr_in and next_in:
            out.append(next_v)
        elif curr_in and not next_in:
            t = curr_d / (curr_d - next_d + 1e-15)
            out.append(curr_v + t * (next_v - curr_v))
        elif not curr_in and next_in:
            t = curr_d / (curr_d - next_d + 1e-15)
            out.append(curr_v + t * (next_v - curr_v))
            out.append(next_v)

    if not out:
        return np.empty((0, 3), dtype=np.float64)
    return np.array(out, dtype=np.float64)


def _clip_box_to_box_volume(
    c1: np.ndarray,
    R1: np.ndarray,
    d1: np.ndarray,
    c2: np.ndarray,
    R2: np.ndarray,
    d2: np.ndarray,
) -> float:
    """
    Computes exact intersection volume of two 3D OBBs by clipping the 6 faces
    of each box against the 6 half-spaces of the other, then summing signed
    tetrahedron volumes.
    """
    def _halfspaces(c: np.ndarray, R: np.ndarray, d: np.ndarray):
        planes = []
        for axis in range(3):
            n = R[:, axis]
            half_len = 0.5 * d[axis]
            planes.append((c + half_len * n, n))
            planes.append((c - half_len * n, -n))
        return planes

    corners1 = get_obb_corners(c1, R1, d1)
    corners2 = get_obb_corners(c2, R2, d2)
    planes1 = _halfspaces(c1, R1, d1)
    planes2 = _halfspaces(c2, R2, d2)

    # Shift origin to c1 for numerical stability when summing tetrahedra
    origin = c1
    vol_sum = 0.0

    for poly in _box_faces_from_corners(corners1):
        for pt, n in planes2:
            poly = _clip_poly_against_plane(poly, pt, n)
            if len(poly) < 3:
                break
        if len(poly) >= 3:
            p0 = poly[0] - origin
            for k in range(1, len(poly) - 1):
                p1 = poly[k] - origin
                p2 = poly[k + 1] - origin
                vol_sum += float(np.dot(p0, np.cross(p1, p2)))

    # Add faces of box 2 strictly inside box 1 (deduplicating coplanar faces)
    for poly in _box_faces_from_corners(corners2):
        for pt, n in planes1:
            poly = _clip_poly_against_plane(poly, pt, n)
            if len(poly) < 3:
                break
        if len(poly) >= 3:
            # Skip if coplanar with any face of box 1 to avoid double counting
            v0, v1, v2 = poly[0], poly[1], poly[2]
            fn = np.cross(v1 - v0, v2 - v0)
            fn_norm = np.linalg.norm(fn)
            if fn_norm < 1e-12:
                continue
            fn /= fn_norm
            coplanar = False
            for pt, n in planes1:
                if abs(float(np.dot(fn, n))) > 1.0 - 1e-6 and abs(float(np.dot(v0 - pt, n))) < 1e-6:
                    coplanar = True
                    break
            if coplanar:
                continue

            p0 = poly[0] - origin
            for k in range(1, len(poly) - 1):
                p1 = poly[k] - origin
                p2 = poly[k + 1] - origin
                vol_sum += float(np.dot(p0, np.cross(p1, p2)))

    return max(0.0, vol_sum / 6.0)


def compute_3d_obb_iou(
    c1: np.ndarray,
    R1: np.ndarray,
    d1: np.ndarray,
    c2: np.ndarray,
    R2: np.ndarray,
    d2: np.ndarray,
) -> float:
    """Exact 3D IoU between two oriented bounding boxes."""
    v1 = float(np.prod(np.maximum(d1, 0.0)))
    v2 = float(np.prod(np.maximum(d2, 0.0)))
    if v1 <= 1e-9 or v2 <= 1e-9:
        return 0.0

    # Fast AABB-style sphere reject before exact polygon clipping
    r1 = 0.5 * float(np.linalg.norm(d1))
    r2 = 0.5 * float(np.linalg.norm(d2))
    if float(np.linalg.norm(c1 - c2)) >= (r1 + r2):
        return 0.0

    inter = _clip_box_to_box_volume(c1, R1, d1, c2, R2, d2)
    union = v1 + v2 - inter
    return float(inter / union) if union > 1e-9 else 0.0


def compute_sample_obb_metrics(
    pred_center_mm: np.ndarray,
    pred_R: np.ndarray,
    pred_dims_mm: np.ndarray,
    gt_t_mm: np.ndarray,
    gt_R: np.ndarray,
    gt_dims_mm: np.ndarray,
    gt_bbox_offset_mm: np.ndarray,
    pred_t_mm: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """
    Computes OBB-native evaluation metrics for a single prediction against GT.
    Body Center is always compared against c_body_gt = gt_t_mm + gt_R @ gt_bbox_offset_mm.
    """
    gt_center_mm = gt_t_mm + gt_R @ gt_bbox_offset_mm

    body_center_err = float(np.linalg.norm(pred_center_mm - gt_center_mm))
    stem_cos = float(np.clip(np.dot(pred_R[:, 2], gt_R[:, 2]), -1.0, 1.0))
    stem_angle_deg = float(np.degrees(np.arccos(stem_cos)))

    dims_l1 = float(np.mean(np.abs(pred_dims_mm - gt_dims_mm)))
    gripper_width_err = float(abs(pred_dims_mm[1] - gt_dims_mm[1]))

    c_pred = get_obb_corners(pred_center_mm, pred_R, pred_dims_mm)
    c_gt = get_obb_corners(gt_center_mm, gt_R, gt_dims_mm)
    corner_err = float(np.mean(np.linalg.norm(c_pred - c_gt, axis=-1)))

    iou_3d = compute_3d_obb_iou(
        pred_center_mm, pred_R, pred_dims_mm,
        gt_center_mm, gt_R, gt_dims_mm,
    )

    out = {
        "body_center_err_mm": body_center_err,
        "stem_angle_deg": stem_angle_deg,
        "gripper_width_err_mm": gripper_width_err,
        "dims_l1_mm": dims_l1,
        "corner_err_mm": corner_err,
        "obb_iou_3d": iou_3d,
        "obb_iou_50": 1.0 if iou_3d >= 0.50 else 0.0,
    }
    if pred_t_mm is not None:
        out["pedicel_err_mm"] = float(np.linalg.norm(pred_t_mm - gt_t_mm))
    return out