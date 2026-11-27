# Two-Stream Multi-View Tomato Pose & 3D BBox Data Pipeline Specification

This document describes the end-to-end data pipeline across `src/scene_loader.py`, `src/scene_projector.py`, `src/instance_cache_builder.py`, and `src/two_stream_dataset.py`—covering coordinate frames, raw scene inputs, per-instance `.npz` caches, `TwoStreamMultiViewDataset` parameters, and all model input/output tensors.

---

## 1. Coordinate Frame Conventions

| Frame | Origin | Axes Orientation | Units |
| :--- | :--- | :--- | :--- |
| **World (`w`)** | COLMAP reconstruction origin | COLMAP global axes | meters |
| **Camera (`C_i`, `C_N`)** | Optical center of view `i` (or reference view `N`) | `+X` right, `+Y` down, `+Z` forward into scene (OpenCV/COLMAP) | meters in `.npz` (`T_cw`), **mm** in Dataset outputs |
| **Original Scan (`orig`)** | Raw `mesh.obj` scan origin | Arbitrary scanner orientation | meters |
| **Aligned Object (`obj`)** | Pedicel–calyx joint (`T_align`) | `+Z` up along stem; `X/Y` inherited from scan | **mm** in `verts_obj_mm` |
| **Canonical Object (`canon`)** | Pedicel–calyx joint (`T_align`) | `+Z` up along stem, `+X` facing $`C_N`$, `+Y = Z × X` (lateral gripper width) | **mm** in `gt_dims_mm`, `gt_bbox_offset_mm` |

### Frame Transform Chain
1. **`T_align` sandwich (World ↔ Aligned Object):**
   - Mesh points: $`\mathbf{p}_{\text{aligned}} = T_{\text{align}} \, \mathbf{p}_{\text{orig}}`$ (in `load_aligned_mesh`, `T_align.json` translation is scaled by `scale = 0.985`).
   - Pose matrix: $`T_{w,\text{aligned}} = T_{w,\text{orig}} \, T_{\text{align}}^{-1}`$ (in `load_aligned_T_wo`).
   - In world space they cancel out: $`T_{w,\text{aligned}} \, \mathbf{p}_{\text{aligned}} = T_{w,\text{orig}} \, \mathbf{p}_{\text{orig}}`$.
2. **`R_canon` sandwich (Aligned Object ↔ Canon ↔ $`C_N`$):**
   - $`T_{C_N,\text{obj}} = T_{cw,\text{ref}} \, T_{w,\text{aligned}}`$, with rotation $`R_0 = (T_{C_N,\text{obj}})_{:3,:3}`$ (`aligned_obj -> C_N`) and joint translation `gt_t_mm`.
   - `_canonicalize_xy_to_camera` keeps `+Z` (`z_obj`) fixed, projects `-t` onto the plane orthogonal to `z_obj` to define `+X` (`x_obj`), and sets `y_obj = z_obj × x_obj`, forming `R_canon` (`canon -> C_N`).
   - `R_obj_to_canon = R_canon.T @ R_0` applies the pure Z-rotation `aligned_obj -> canon` to `verts_obj_mm` before taking `min`/`max` for `gt_dims_mm` and `gt_bbox_offset_mm`.

---

## 2. Raw Scene Inputs (`SceneLoader`)

Expected directory layout under `scene_dir`:

| Path | Format | Contents / Units |
| :--- | :--- | :--- |
| `stereo/sparse/0_txt/cameras.txt` | COLMAP text | Camera intrinsics `K` (`SIMPLE_PINHOLE`, `PINHOLE`, `OPENCV`, etc.) |
| `stereo/sparse/0_txt/images.txt` | COLMAP text | Per-view extrinsics `T_cw` (`w -> c`, meters) filtered by `camera_prefix="left"` |
| `stereo/imgs/left/{frame_id}.png` | RGB PNG | Full-resolution left stereo images |
| `stereo/depth/{frame_id}.png` | 16-bit PNG | Stereo depth maps in **mm** |
| `optimization_report.json` | JSON | Per-tomato `final_T_wo` (`4×4` SE(3), meters) |
| `models/m{num}/model/mesh.obj` | OBJ | Tomato body mesh (meters, scaled by `0.985`) |
| `models/m{num}/calyx/calyx_mesh.obj` | OBJ (optional) | Calyx/pedicel mesh (mm when `calyx_in_mm=True`, scaled by `0.985 / 1000.0`) |
| `models/m{num}/T_align.json` | JSON (optional) | `T_align` (`4×4` SE(3), translation in **mm** before `scale`) mapping `orig -> obj` |

---

## 3. Instance Cache Builder (`instance_cache_builder.py`)

`build_instance_caches` projects each scene via Open3D `RaycastingScene` (`SceneProjector`) and writes one `.npz` file per physical tomato recording under `{output_dir}/{split}/{scene_name}__{tom_id}.npz`, plus `manifest.json`.

### Key `CacheConfig` Defaults
* `min_visibility = 0.35`: Minimum amodal body visibility ratio (`body_vis / amodal_body_area`).
* `min_mask_pixels = 64`: Minimum visible `(body | calyx)` mask pixels.
* `min_depth_inliers = 32`: Minimum valid (`depth > 0`) pixels inside the mask.
* `median_thresh_mm = 25.0`: Depth outlier gate (`|z - median(z)| <= 25.0 mm`).
* `cache_points = 512`: Points sampled per frame into `pts_ci_mm`.
* `crop_size = 64` (or `128` for `data_128`), `pad_ratio = 0.10`: Square-padded masked RGB crop size.
* `scale = 0.985`, `calyx_in_mm = True`: Mesh and calyx scale factors.
* `train_ratio = 0.70`, `val_ratio = 0.15` (remainder `test`): Deficit-balanced split grouped by `cluster/tom_id` via `scene_to_cluster` to prevent physical tomato leakage across splits.

### Cached `.npz` Schema (Per Tomato Instance)

| Key | Shape | Dtype | Units / Frame | Description |
| :--- | :--- | :--- | :--- | :--- |
| `rgb_crops` | `(T, H, W, 3)` | `uint8` | `[0, 255]` | Background-masked, square-padded RGB crops (`H=W=64` or `128`) |
| `bbox_rays` | `(T, 4)` | `float32` | Normalized rays | `(cx_ray, cy_ray, side/fx, side/fy)` in camera `C_i` |
| `pts_ci_mm` | `(T, 512, 3)` | `float32` | `C_i` (mm) | Back-projected depth points (body + calyx) |
| `pts_is_body` | `(T, 512)` | `bool` | — | `True` if pixel hit `body_vis`, `False` if `cal_vis` |
| `T_cw` | `(T, 4, 4)` | `float32` | `w -> C_i` (meters) | COLMAP world-to-camera pose |
| `center_w` | `(T, 3)` | `float32` | World (meters) | Camera optical center `T_wc[:3, 3]` |
| `T_wo` | `(4, 4)` | `float32` | `obj -> w` (meters) | Pedicel-aligned `T_wo_aligned` |
| `verts_obj_mm` | `(1024, 3)` | `float32` | `obj` (mm) | Uniformly sampled body surface points in `T_align` frame |
| `frame_ids` | `(T,)` | `str` | — | Frame identifiers |

---

## 4. `TwoStreamMultiViewDataset` (`two_stream_dataset.py`)

### Constructor Parameters (Inputs)

| Parameter | Default | Description |
| :--- | :--- | :--- |
| `split_dir` | — | Directory containing `{split}/*.npz` caches |
| `window_size` | `5` | Number of views `N` per sample (slot `-1` is reference `C_N`) |
| `num_points` | `512` | Number of depth points `M` subsampled per view |
| `is_train` | `True` | `True`: random instance/baseline/anchor/permutation; `False`: deterministic eval windows |
| `baseline_range_mm` | `(40.0, 160.0)` | Min inter-frame camera baseline sampled uniformly during training |
| `eval_baselines_mm` | `(60.0, 100.0, 150.0)` | Fixed baselines used to build deterministic val/test windows |
| `samples_per_epoch` | `2000` | Virtual epoch length when `is_train=True` |
| `permute_context` | `True` | Shuffles the `N - 1` context views during training |
| `swap_anchor` | `True` | Randomly picks any of the `N` views as reference `C_N` (slot `-1`) |
| `seed` | `42` | RNG seed |

### `__getitem__` Outputs (Collated Batch with Batch Size `B`)

#### Model Inputs & Metadata
| Key | Shape (single / batch) | Dtype | Frame / Units | Description |
| :--- | :--- | :--- | :--- | :--- |
| `rgb` | `(N, 3, H, W)` / `(B, N, 3, H, W)` | `float32` | `[0.0, 1.0]` | Normalized RGB crops for Stream 1 (2D CNN) |
| `bbox_rays` | `(N, 4)` / `(B, N, 4)` | `float32` | Normalized rays | Crop center ray & angular size `(cx_ray, cy_ray, w_ray, h_ray)` |
| `pcd_cN` | `(N, M, 3)` / `(B, N, M, 3)` | `float32` | `C_N` (mm) | Depth points transformed into reference camera `C_N` for Stream 2 |
| `pcd_is_body` | `(N, M)` / `(B, N, M)` | `bool` | — | `True` for tomato body points, `False` for calyx (for body-only baselines) |
| `tau_iN` | `(N, 9)` / `(B, N, 9)` | `float32` | `C_i -> C_N` | Relative pose `[t_iN_mm (3), r6d_iN (6)]`; slot `-1` has `t = 0, R = I` |
| `instance_name` | `str` / `list[str]` (len `B`) | `str` | — | Instance stem (`{scene_name}__{tom_id}`) |

#### 12-Parameter Ground-Truth Targets
| Key | Shape (single / batch) | Dtype | Frame / Units | Description |
| :--- | :--- | :--- | :--- | :--- |
| `gt_t_mm` | `(3,)` / `(B, 3)` | `float32` | `C_N` (mm) | Pedicel–calyx joint (`t_align`) 3D position |
| `gt_r6d` | `(6,)` / `(B, 6)` | `float32` | `canon -> C_N` | First two columns `[+X_canon, +Y_canon]` of `R_canon` (`3 DoF`) |
| `gt_dims_mm` | `(3,)` / `(B, 3)` | `float32` | `canon` (mm) | Tight 3D OBB extents `(dx, dy, dz)` (`dy` = gripper width) |
| `gt_bbox_offset_mm` | `(3,)` / `(B, 3)` | `float32` | `canon` (mm) | Local delta from `t_align` to the OBB geometric center |

---

## 5. Downstream Reconstruction & Usage Notes

* **Recovering `R_canon` from `gt_r6d`:** Apply Gram-Schmidt orthonormalization to the two 3D vectors in `gt_r6d` (`b1 = normalize(a1)`, `b2 = normalize(a2 - (b1·a2)b1)`, `b3 = b1 × b2`).
* **3D OBB in `C_N`:**
  ```python
  obb_center_cN = gt_t_mm + R_canon @ gt_bbox_offset_mm
  obb = o3d.geometry.OrientedBoundingBox(obb_center_cN, R_canon, gt_dims_mm)
  ```
* **2D Projection onto the `C_N` Crop (using `bbox_rays[-1]` and `H = rgb.shape[-1]`):**
  For any 3D point `(X, Y, Z)` in `C_N` (`Z > 0`) and `(bx, by, bw, bh) = bbox_rays[-1]`:
  ```python
  u = ((X / Z - bx) / bw + 0.5) * H
  v = ((Y / Z - by) / bh + 0.5) * H
  ```
* **Classical Body-Only PCA/OBB Baseline:**
  ```python
  pts_1view = pcd_cN[-1][pcd_is_body[-1]]
  pts_5view = pcd_cN.reshape(-1, 3)[pcd_is_body.reshape(-1)]
  ```
* **Residual Translation Target (used in training):** Let `p_bar = pcd_cN.mean(dim=(1, 2))` and train the network to predict `delta_t = gt_t_mm - p_bar` so the target stays small and depth-invariant.
