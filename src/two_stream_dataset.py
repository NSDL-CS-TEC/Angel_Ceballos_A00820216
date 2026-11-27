from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import torch
from torch.utils.data import Dataset


def _rotmat_to_6d(R: np.ndarray) -> np.ndarray:
    return np.concatenate([R[:, 0], R[:, 1]], axis=0).astype(np.float32)


def _inv_se3(T: np.ndarray) -> np.ndarray:
    R = T[:3, :3]
    t = T[:3, 3]
    out = np.eye(4, dtype=np.float32)
    out[:3, :3] = R.T
    out[:3, 3] = -R.T @ t
    return out


class TwoStreamMultiViewDataset(Dataset):
    """
    Loads per-instance .npz caches.
    - is_train=True: dynamically samples N views with random min_baseline_mm,
      random reference view C_N (at idx -1), shuffled N-1 context views, and M-point subsampling.
    - is_train=False: uses deterministic windows across eval_baselines_mm with anchor = last view.
    """

    def __init__(
        self,
        split_dir: Union[Path, str],
        window_size: int = 5,
        num_points: int = 256,
        is_train: bool = True,
        baseline_range_mm: Tuple[float, float] = (10.0, 45.0),
        eval_baselines_mm: Tuple[float, ...] = (15.0, 30.0),
        samples_per_epoch: int = 2000,
        permute_context: bool = True,
        swap_anchor: bool = True,
        seed: int = 42,
    ) -> None:
        self.window_size = window_size
        self.num_points = num_points
        self.is_train = is_train
        self.baseline_range_mm = baseline_range_mm
        self.permute_context = permute_context
        self.swap_anchor = swap_anchor
        self.samples_per_epoch = samples_per_epoch
        self.rng = np.random.default_rng(seed)

        files = sorted(Path(split_dir).glob("*.npz"))
        if not files:
            raise FileNotFoundError(f"No .npz instance caches found in {split_dir}")

        self.instances: List[Dict[str, np.ndarray]] = []
        for f in files:
            with np.load(f) as d:
                if len(d["T_cw"]) < window_size:
                    continue
                self.instances.append(
                    {
                        "name": f.stem,
                        "rgb_crops": d["rgb_crops"],
                        "bbox_rays": d["bbox_rays"],
                        "pts_ci_mm": d["pts_ci_mm"],
                        "pts_is_body": d["pts_is_body"],
                        "T_cw": d["T_cw"],
                        "center_w": d["center_w"],
                        "T_wo": d["T_wo"],
                        "verts_obj_mm": d["verts_obj_mm"],
                    }
                )

        if not self.instances:
            raise ValueError(f"No instances in {split_dir} have >= {window_size} valid frames.")

        # Pre-compute deterministic windows for val/test
        self.eval_windows: List[Tuple[int, List[int]]] = []
        if not self.is_train:
            for inst_idx, inst in enumerate(self.instances):
                centers = inst["center_w"]
                n_frames = len(centers)
                for b_mm in eval_baselines_mm:
                    b_m = b_mm / 1000.0
                    for start in range(0, n_frames - window_size + 1, 2):
                        win = [start]
                        for cand in range(start + 1, n_frames):
                            if all(float(np.linalg.norm(centers[cand] - centers[w])) >= b_m for w in win):
                                win.append(cand)
                                if len(win) == window_size:
                                    break
                        if len(win) == window_size:
                            self.eval_windows.append((inst_idx, win))

    def __len__(self) -> int:
        return self.samples_per_epoch if self.is_train else len(self.eval_windows)

    def _sample_train_indices(self, centers: np.ndarray) -> List[int]:
        n_frames = len(centers)
        min_b_m = float(self.rng.uniform(*self.baseline_range_mm)) / 1000.0

        # Pick a random starting frame and sweep forward or backward
        direction = 1 if self.rng.random() < 0.5 else -1
        order = np.arange(n_frames) if direction == 1 else np.arange(n_frames - 1, -1, -1)
        start_pos = int(self.rng.integers(0, max(1, n_frames - self.window_size + 1)))

        chosen = [int(order[start_pos])]
        for pos in order[start_pos + 1 :]:
            if all(float(np.linalg.norm(centers[pos] - centers[c])) >= min_b_m for c in chosen):
                chosen.append(int(pos))
                if len(chosen) == self.window_size:
                    break

        # Fallback if baseline was too large for remaining frames: uniform spacing
        if len(chosen) < self.window_size:
            chosen = np.linspace(0, n_frames - 1, self.window_size, dtype=int).tolist()

        # Reference-view swapping: pick any view in the window as C_N (placed at idx -1)
        if self.swap_anchor:
            ref_pos = int(self.rng.integers(0, self.window_size))
            ref_idx = chosen.pop(ref_pos)
        else:
            ref_idx = chosen.pop(-1)

        if self.permute_context:
            self.rng.shuffle(chosen)

        return chosen + [ref_idx]

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        if self.is_train:
            inst = self.instances[int(self.rng.integers(0, len(self.instances)))]
            view_indices = self._sample_train_indices(inst["center_w"])
        else:
            inst_idx, view_indices = self.eval_windows[idx]
            inst = self.instances[inst_idx]

        ref_idx = view_indices[-1]
        T_cw_ref = inst["T_cw"][ref_idx]

        rgb_list, bbox_list, pcd_list, is_body_list, tau_list = [], [], [], [], []
        for v_idx in view_indices:
            rgb_list.append(inst["rgb_crops"][v_idx])
            bbox_list.append(inst["bbox_rays"][v_idx])

            # Transform C_i -> C_N (reference)
            T_iN = T_cw_ref @ _inv_se3(inst["T_cw"][v_idx])
            R_iN = T_iN[:3, :3]
            t_iN_mm = T_iN[:3, 3] * 1000.0

            pts_pool = inst["pts_ci_mm"][v_idx]  # (512, 3)
            if self.is_train:
                pt_idx = self.rng.choice(len(pts_pool), size=self.num_points, replace=False)
            else:
                pt_idx = np.arange(self.num_points)
            pts_cN = pts_pool[pt_idx] @ R_iN.T + t_iN_mm[None, :]

            pcd_list.append(pts_cN.astype(np.float32))
            is_body_list.append(inst["pts_is_body"][v_idx][pt_idx])
            tau_list.append(np.concatenate([t_iN_mm, _rotmat_to_6d(R_iN)]))

        # GT pose in reference frame C_N
        T_cN_obj = T_cw_ref @ inst["T_wo"]
        gt_t_mm = (T_cN_obj[:3, 3] * 1000.0).astype(np.float32)
        R_canon = self._canonicalize_xy_to_camera(T_cN_obj)
        gt_r6d = _rotmat_to_6d(R_canon)

        # Dynamic 3D bbox in the C_N-aligned canonical frame
        R_0 = T_cN_obj[:3, :3]
        R_obj_to_canon = R_canon.T @ R_0
        verts_canon = inst["verts_obj_mm"] @ R_obj_to_canon.T
        p_min = verts_canon.min(axis=0)
        p_max = verts_canon.max(axis=0)
        gt_dims_mm = (p_max - p_min).astype(np.float32)
        gt_bbox_offset_mm = (0.5 * (p_min + p_max)).astype(np.float32)

        # (N, 64, 64, 3) -> (N, 3, 64, 64) float32 in [0, 1]
        rgb_tensor = torch.from_numpy(np.stack(rgb_list, axis=0)).permute(0, 3, 1, 2).float() / 255.0

        return {
            "rgb": rgb_tensor,                                              # (N, 3, 64, 64)
            "bbox_rays": torch.from_numpy(np.stack(bbox_list, axis=0)),     # (N, 4)
            "pcd_cN": torch.from_numpy(np.stack(pcd_list, axis=0)),         # (N, M, 3)
            "pcd_is_body": torch.from_numpy(np.stack(is_body_list, axis=0)),  # (N, M) bool
            "tau_iN": torch.from_numpy(np.stack(tau_list, axis=0)),         # (N, 9)
            "gt_t_mm": torch.from_numpy(gt_t_mm),                           # (3,)
            "gt_r6d": torch.from_numpy(gt_r6d),                             # (6,)
            "gt_dims_mm": torch.from_numpy(gt_dims_mm),                     # (3,)
            "gt_bbox_offset_mm": torch.from_numpy(gt_bbox_offset_mm),       # (3,)
            "instance_name": inst["name"],
        }

    def _canonicalize_xy_to_camera(self, T_cN_obj: np.ndarray) -> np.ndarray:
        """
        Keeps pedicel +Z fixed and locks +X toward camera C_N's optical center,
        removing the 360-degree yaw ambiguity around the stem axis.
        """
        t = T_cN_obj[:3, 3]
        z_obj = T_cN_obj[:3, 2]
        z_obj = z_obj / (np.linalg.norm(z_obj) + 1e-8)

        # Vector pointing from tomato pedicel back toward camera C_N origin
        v_cam = -t / (np.linalg.norm(t) + 1e-8)
        if abs(float(np.dot(v_cam, z_obj))) > 0.99:
            v_cam = np.array([0.0, 1.0, 0.0], dtype=np.float32)

        x_obj = v_cam - np.dot(v_cam, z_obj) * z_obj
        x_obj = x_obj / (np.linalg.norm(x_obj) + 1e-8)
        y_obj = np.cross(z_obj, x_obj)

        return np.column_stack([x_obj, y_obj, z_obj]).astype(np.float32)