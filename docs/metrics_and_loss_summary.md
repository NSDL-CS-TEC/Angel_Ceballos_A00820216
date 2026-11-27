# 12-Parameter Pedicel-Aligned Pose: Losses & Evaluation Metrics

This reference summarizes the learned parameterization, composite training loss (`losses_and_metrics.py`), and OBB-native evaluation metrics used across the Classical OBB and Two-Stream ($N=1$ / $N=5$) baselines.

---

## 1. Learned Parameterization & Composite Training Loss

The network outputs **15 unconstrained values** that map cleanly to the **12 geometric parameters** of the pedicel-aligned 3D Oriented Bounding Box (OBB):

| Head | Raw Output | Mapping to Physical Parameter | Loss Term | Weight |
| :--- | :--- | :--- | :--- | :--- |
| **Translation (`head_dt`)** | $\Delta\hat{\mathbf{t}} \in \mathbb{R}^3$ | $\hat{\mathbf{t}} = \bar{\mathbf{p}}_{C_N} + \Delta\hat{\mathbf{t}}$ (mm) | `SmoothL1Loss(beta=2.0)` | `w_t = 1.0` |
| **Rotation (`head_r6d`)** | $\hat{\mathbf{r}}_{6\text{d}} \in \mathbb{R}^6$ | Gram-Schmidt $\to \hat{\mathbf{R}} \in SO(3)$ | `Geodesic SO(3)` (rad) | `w_r = 10.0` |
| **Dimensions (`head_dims`)** | $\mathbf{u} \in \mathbb{R}^3$ | $\hat{\mathbf{d}} = \text{softplus}(\mathbf{u}) + 1.0$ (mm) | `SmoothL1Loss(beta=2.0)` | `w_dims = 1.0` |
| **Body Offset (`head_offset`)** | $\hat{\mathbf{\delta}} \in \mathbb{R}^3$ | Canonical vector from $\hat{\mathbf{t}}$ to body center | `SmoothL1Loss(beta=2.0)` | `w_offset = 1.0` |

### Key Design Choices

* **Translation-Equivariant Residual ($\bar{\mathbf{p}}_{C_N} + \Delta\hat{\mathbf{t}}$):** `PointNetStream` centers the input point cloud at $\bar{\mathbf{p}}_{C_N}$ and scales by a fixed `50.0 mm` (preserving true metric fruit size). Predicting $\Delta\hat{\mathbf{t}}$ keeps regression targets small ($\sim 15\text{–}25\text{ mm}$) and invariant to global camera depth.
* **6D Rotation + Gram-Schmidt (`r6d_to_rotmat`):** Normalizes $\mathbf{a}_1 \to \mathbf{b}_1$, orthogonalizes $\mathbf{a}_2$ against $\mathbf{b}_1 \to \mathbf{b}_2$, and takes $\mathbf{b}_3 = \mathbf{b}_1 \times \mathbf{b}_2$, guaranteeing $\hat{\mathbf{R}}^T \hat{\mathbf{R}} = \mathbf{I}$ and $\det(\hat{\mathbf{R}}) = +1$ without Euler gimbal lock or quaternion $\pm q$ sign flips.
* **Numerically Stable Geodesic $SO(3)$ Loss:** Measures the single shortest 3D rotation angle $\theta \in [0, \pi]$ aligning all three axes of $\hat{\mathbf{R}}$ to $\mathbf{R}_{\text{gt}}$ via $\mathbf{R}_{\text{rel}} = \hat{\mathbf{R}}^T \mathbf{R}_{\text{gt}}$:
  $$\mathcal{L}_{SO(3)} = \operatorname{atan2}\!\left(\frac{\|\operatorname{skew}(\mathbf{R}_{\text{rel}})\|_F}{\sqrt{2}},\; \frac{\operatorname{tr}(\mathbf{R}_{\text{rel}}) - 1}{2}\right)$$
  Using `atan2` instead of `acos` avoids infinite gradients ($\frac{d}{dx}\arccos(x) \to -\infty$) as $\theta \to 0$. Weighted by `w_r = 10.0` to balance radians against millimeters.
* **Strictly Positive Dimensions (`F.softplus`):** $\ln(1 + e^u) + 1.0$ guarantees $(d_x, d_y, d_z) > 1.0\text{ mm}$ with smooth, non-zero gradients everywhere; bias is initialized near `45.0 mm`.
* **Smooth-$L_1$ (`beta=2.0`):** Quadratic ($L_2$) for errors $< 2.0\text{ mm}$ for smooth convergence, and linear ($L_1$) for errors $\ge 2.0\text{ mm}$ for robustness to stereo depth outliers.

---

## 2. Evaluation Metrics (OBB-Native)

Mesh-based **ADD-S** is omitted as a primary metric because: (1) no CAD mesh is assumed at test time when regressing unseen 3D boxes, (2) `_canonicalize_xy_to_camera` already removes the $360^\circ$ yaw symmetry around the stem, and (3) spherical nearest-neighbor matching masks large stem-axis tilt errors and ignores box dimensions.

| Metric | Definition | Target | What It Evaluates |
| :--- | :--- | :--- | :--- |
| **3D OBB IoU** | $\frac{\text{Vol}(B_{\text{pred}} \cap B_{\text{gt}})}{\text{Vol}(B_{\text{pred}} \cup B_{\text{gt}})}$ via exact 3D polygon clipping | $\uparrow$ (max `1.0`) | Joint accuracy of center, orientation, and dimensions |
| **IoU@0.50 (%)** | Fraction of test windows with `obb_iou_3d >= 0.50` | $\uparrow$ (max `100%`) | Pass rate for tight 3D box overlap |
| **8-Corner Distance (mm)** | Mean Euclidean distance between the 8 ordered predicted and GT box corners | $\downarrow$ (`0.0 mm`) | Direct OBB analog of ADD in millimeters |
| **Body Center Error (mm)** | $\|\hat{\mathbf{c}}_{\text{obb}} - \mathbf{c}_{\text{body,gt}}\|_2$, where $\mathbf{c} = \mathbf{t} + \mathbf{R}\mathbf{\delta}$ | $\downarrow$ (`0.0 mm`) | Fair geometric center accuracy (used for Classical OBB) |
| **Pedicel Joint Error (mm)** | $\|\hat{\mathbf{t}} - \mathbf{t}_{\text{gt}}\|_2$ | $\downarrow$ (`0.0 mm`) | Harvesting grasp/cut-point localization accuracy |
| **Stem-Axis Angle (°)** | $\arccos(\operatorname{clip}(\hat{\mathbf{z}} \cdot \mathbf{z}_{\text{gt}}, -1, 1))$ | $\downarrow$ (`0.0°`) | Alignment of predicted stem vector $+\mathbf{z}$ |
| **Gripper Width Error (mm)** | $\|\hat{d}_y - d_{y,\text{gt}}\|$ | $\downarrow$ (`0.0 mm`) | Lateral jaw-opening accuracy along $+\mathbf{y} = \mathbf{z} \times \mathbf{x}$ |
| **Dimensions L1 (mm)** | $\frac{1}{3}\sum_{k \in \{x,y,z\}} |\hat{d}_k - d_{k,\text{gt}}|$ | $\downarrow$ (`0.0 mm`) | Average box side-length error (orientation-independent) |
| **CamLockCos** *(sanity)* | $\hat{\mathbf{x}} \cdot \operatorname{norm}(\mathbf{v}_{\text{cam}} - (\mathbf{v}_{\text{cam}} \cdot \hat{\mathbf{z}})\hat{\mathbf{z}})$ | `1.000` | Verifies $+\mathbf{x}$ stays locked toward camera $C_N$ (`GT = 1.000`) |
