# Two-Stream Multi-View Transformer: Architecture, Training & Experimental Summary

This document specifies the model architectures (`src/two_stream_model.py`), exact parameter counts, training and augmentation pipelines (`src/train_eval_n1.py`, `src/train_eval_n5.py`), evaluation protocols (`src/evaluate_classical_obb.py`, `src/evaluate_calyx_protocol.py`), and complete 3-seed benchmark results developed on top of the data pipeline (`docs/two_stream_dataset_spec.md`) and 12-parameter OBB loss/metrics (`docs/metrics_and_loss_summary.md`).

---

## 1. Model Architecture & Parameter Counts (`src/two_stream_model.py`)

Both the single-shot baseline (`SingleShotTwoStreamNet`, $N=1$) and the multi-view transformer (`MultiViewTwoStreamNet`, $N$ views) share the same per-view Two-Stream encoder and 12-parameter pose regression heads.

### 1.1 Per-View Two-Stream Encoder

| Module | Input | Architecture & Design Details | Output |
| :--- | :--- | :--- | :--- |
| **`VisualStream`** | `rgb` `(B, 3, H, W)` + `bbox_rays` `(B, 4)` | ImageNet-pretrained ResNet-18 (`11,176,512` params, `maxpool = nn.Identity()`). Spatial-preserving 1×1 conv + flatten (`4×4` grid $\to$ `Conv2d(512, 32, 1)` = 512-d for `64×64`; `8×8` grid $\to$ `Conv2d(512, 16, 1)` = 1024-d for `128×128`) concatenated with `ray_mlp` (`4 → 32 → 32`) $\to$ Linear + LayerNorm + GELU. | `f_vis` `(B, 128)` |
| **`PointNetStream`** | `pcd_cN` `(B, M, 3)` | Centers points on $\bar{\mathbf{p}}$ (per-view mean for $N=1$; shared cross-view $\bar{\mathbf{p}}_{\text{global}} = \text{mean}_{v,m}(\mathbf{p}_{v,m})$ for $N>1$ via `p_bar_override` so multi-view 3D extents are preserved), adds $1.5\text{ mm}$ Gaussian jitter in training, scales by fixed `/ 50.0` mm (preserving metric fruit size), passes through shared MLP (`3 → 64 → 128 → 256`) + max-pool, and concatenates $\bar{\mathbf{p}} / 1000.0$ $\to$ Linear + LayerNorm + GELU. | `f_geo` `(B, 128)` |
| **`TwoStreamEncoder`** | `f_vis`, `f_geo` | Applies mutually exclusive **Modality Dropout** ($p=0.15$ total: 7.5% drop RGB, 7.5% drop PointNet, never both) during training, then fuses `[f_vis, f_geo]` via LayerNorm + MLP (`256 → 256 → 128`, `fusion_dropout=0.20`). | `f_fused` `(B, 128)` |

### 1.2 Multi-View Transformer (`MultiViewTwoStreamNet`)

Given a variable-length window of $k \in \{1, \dots, N\}$ views aligned to reference camera frame $C_N$ (slot `-1`):

1. **Per-View Encoding:** All $k$ views pass through the shared `TwoStreamEncoder` with shared global centroid anchor $\bar{\mathbf{p}}_{\text{global}}$.
2. **Relative Pose Positional Embedding ($\phi_{\text{pos}}$):** Maps $\tau_{i \to N} = [\mathbf{t}_{i \to N} / 100.0,\; \mathbf{r}_{6\text{d}, i \to N}] \in \mathbb{R}^9$ through a 2-layer MLP (`9 → 64 → 128`, GELU) and adds it to each view token (ablated via `--no_pose_pe`).
3. **View Role Embedding:** Adds a learned 2-entry embedding distinguishing auxiliary context views (`0`) from the target reference frame $C_N$ (`1`).
4. **Cross-View Self-Attention:** Pre-LN `TransformerEncoder` (`d_model=128`, `nhead=4`, `dim_feedforward=256`, `dropout=0.15`, `L ∈ {2, 4, 8}` layers).
5. **Reference Readout & Heads (`PoseRegressionHeads`):** Reads out the final reference token `tokens[:, -1]` and predicts the 15 unconstrained outputs mapped to the 12 OBB parameters (`delta_t` added to $\bar{\mathbf{p}}_{\text{global}}$, `r6d` bias-initialized to identity `[1,0,0,0,1,0]`, `dims` bias-initialized near `45 mm`, and `bbox_offset`).

### 1.3 Trainable Parameter Counts & Checkpoint Sizes

| Model Variant | Trainable Parameters | Checkpoint Size (`.pt`, fp32) |
| :--- | :---: | :---: |
| `SingleShotTwoStreamNet` (`N=1`, `64×64`, `4×4`) | `11,473,743` (**11.47M**) | ~46.0 MB |
| `MultiViewTwoStreamNet` (`N=5`, `2L`, `64×64`, `4×4`) | `11,748,559` (**11.75M**) | ~47.1 MB |
| `MultiViewTwoStreamNet` (`N=5`, `4L`, `64×64`, `4×4`) | `12,013,519` (**12.01M**) | 48.2 MB |
| `MultiViewTwoStreamNet` (`N=5`, `8L`, `128×128`, `8×8`) | `12,600,751` (**12.60M**) | 50.5 MB |

---

## 2. Training, Regularization & Compute Specification

| Component | Setting | Rationale |
| :--- | :--- | :--- |
| **Optimizer & Differential LR** | AdamW (`lr=3e-4`, `weight_decay=1e-3`, ResNet-18 backbone scaled by `0.33×`) | Prevents early drift of ImageNet features while heads and Transformer adapt rapidly. |
| **LR Schedule** | 3-epoch linear warmup + Cosine Annealing | Stabilizes early `r6d` / Transformer gradients across seeds. |
| **Batch Size & Steps / Epochs** | `N=1`: batch size `32` (`63` steps/ep, `50` ep). `N=5`: batch size `16` (`125` steps/ep @ `2,000` windows/ep; `50` ep for `64×64`, `70` ep for `128×128`, `45` ep for `train+val` refit). | Balances GPU memory with stable gradient estimates per epoch. |
| **Composite Loss** | Smooth-$L_1$ ($\beta=2.0$) on `t_mm`, `dims_mm`, `bbox_offset_mm` + `atan2` Geodesic $SO(3)$ (`w_r=10.0`) | Balances radian rotation error against millimeter translation/dimension errors. |
| **Foreground-Only Color Jitter** | GPU-vectorized, window-consistent (`jitter_p=0.75`): $\pm 55^\circ$ Rodrigues hue rotation, brightness `0.65–1.35`, saturation `0.40–1.50`, random grayscale (`p=0.15`), per-view exposure `0.85–1.15`, noise $\sigma=0.02$; strict `0.0` background preserved | Bridges ripe red / unripe green appearance shifts without corrupting masked black backgrounds. |
| **2D+3D Consistent Roll Aug** | Random in-plane roll $\theta \in [-35^\circ, +35^\circ]$ (`roll_p=0.75`) applied simultaneously to RGB crops, `bbox_rays`, `pcd_cN`, `tau_iN`, `gt_t_mm`, and `gt_r6d` (with `+X` re-canonicalization) | Expands stem-angle diversity while preserving exact 2D–3D projective geometry. |
| **Variable-Window Training** | `--min_train_views 1`: samples $k \sim \mathcal{U}\{1, \dots, 5\}$ per batch (always keeping $C_N$) | Acts as structural view-dropout regularization and enables zero-shot inference at any $k \in \{1 \dots 5\}$. |
| **Checkpoint Selection & Refit** | `min(ValLoss)` on train/val split (`38` train / `8` val); final `--merge_val` refit merges `val` into `train` (`46` instances, `45` ep) and saves `final_n5_seed{s}.pt` | Strict model selection on `val` first, followed by full-data refit once hyperparameters are locked. |
| **Hardware & Wall-Clock Time** | Single **NVIDIA GeForce RTX 3060 (12 GB VRAM)**: ~6.8 min/seed (`4L`, `64×64`, 45 ep), ~12.7 min/seed (`8L`, `128×128`, 45 ep) | Reproducible on a single consumer GPU in under 40 minutes for 3 seeds. |
| **Reproducibility** | Fixed seeds (`42, 123, 999`) + per-worker `seed_worker` RNG reseeding | Eliminates multi-worker dataset sampling duplication. |

---

## 3. Evaluation Protocols

All test evaluations run deterministically on the held-out test split (**4 physical tomatoes / 8 recording instances**), yielding **$N = 1{,}668$ evaluation windows** across three inter-view camera baselines: `60 mm` ($643$), `100 mm` ($585$), and `150 mm` ($440$).

1. **Classical & Hybrid Oracle Baselines (`src/evaluate_classical_obb.py`):**
   - *Classical OBB (`N=1`, `N=5` fused):* Statistical outlier removal + DBSCAN body clustering + quantile PCA OBB fit (no pedicel detector).
   - *Hybrid + Oracle Pedicel (`N=1`, `N=5`):* Uses ground-truth 3D pedicel cylinder hits (`radius=5 mm`, `length=25 mm`, `min_ped_points=5`) to lock the stem axis `+Z`, isolating geometric upper bounds (`52.0%` hit rate at $N=1$, `94.1%` at $N=5$).
2. **Main Multi-View Benchmark (`src/train_eval_n1.py`, `src/train_eval_n5.py`):**
   - Reports 3-seed `mean ± std` overall, per baseline (`60 / 100 / 150 mm`), and zero-shot view-count scaling (`k = 1, 2, 3, 4, 5`).
3. **Calyx-Visibility & Occlusion Recovery Protocol (`src/evaluate_calyx_protocol.py`):**
   - Tags each view in a 5-view window by whether $\ge 5$ stereo 3D points fall inside the pedicel/calyx cylinder (`radius=8 mm`, `length=25 mm`).
   - Evaluates cumulative thresholds ($\ge 0, 1, 2, 3$ calyx views), exact counts (`0..5`), and **Reference-View Occlusion Recovery** ($C_N$ calyx occluded while $\ge 1$ auxiliary view observes it, $\approx 33\%$ of test windows).

---

## 4. Complete 3-Seed Test Results ($N = 1{,}668$)

### 4.1 Section 4.1 — Baselines, Ablations & Scaling

| Model Variant (3 seeds, `N=1,668`) | OBB IoU $\uparrow$ | IoU@0.50 $\uparrow$ | Pedicel (mm) $\downarrow$ | Body Ctr (mm) $\downarrow$ | Stem Ang ($^\circ$) $\downarrow$ | Gripper W (mm) $\downarrow$ | 8-Corner (mm) $\downarrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Classical OBB (`N=1`) | 0.105 | 0.0% | — | 26.82 | 71.1° | 29.75 | 56.66 |
| Classical OBB (`N=5`, fused) | 0.334 | 6.0% | — | 17.09 | 67.5° | 21.39 | 49.78 |
| Hybrid + Oracle Pedicel (`N=1`) | 0.123 | 0.0% | 2.99* | 25.64 | 43.0° | 23.72 | 45.40 |
| Hybrid + Oracle Pedicel (`N=5`) | 0.351 | 11.3% | 2.00* | 16.89 | 17.6° | 13.65 | 26.48 |
| Single-Shot Two-Stream (`N=1`) | 0.623 ± 0.004 | 87.6 ± 1.1% | 7.37 ± 0.26 | 6.47 ± 0.13 | 17.9 ± 0.1° | 7.38 ± 0.38 | 17.96 ± 0.09 |
| `N=5` w/o $\phi_{\text{pos}}$ (2L) | 0.649 ± 0.013 | 95.0 ± 2.4% | 6.86 ± 0.55 | 5.80 ± 0.25 | 17.0 ± 0.7° | 6.54 ± 0.63 | 16.84 ± 0.61 |
| `N=5` Fixed Window (2L) | 0.641 ± 0.002 | 96.2 ± 0.6% | 6.08 ± 0.07 | 5.75 ± 0.06 | 15.3 ± 0.2° | 7.19 ± 0.01 | 16.13 ± 0.02 |
| `N=5` Fixed Window (4L) | 0.646 ± 0.011 | 95.9 ± 2.0% | 6.09 ± 0.23 | 5.45 ± 0.40 | **14.2 ± 0.4°** | 7.30 ± 0.41 | 15.43 ± 0.56 |
| `N=5` Var-Win (2L, `64×64`, `4×4`) | 0.654 ± 0.006 | 96.7 ± 1.1% | 6.15 ± 0.25 | 5.24 ± 0.13 | 15.8 ± 1.0° | 6.62 ± 0.22 | 16.28 ± 0.78 |
| `N=5` Var-Win (4L, `64×64`, `4×4`) | 0.663 ± 0.004 | 97.1 ± 1.1% | 5.77 ± 0.24 | 5.12 ± 0.11 | 15.1 ± 0.2° | 6.44 ± 0.47 | 15.47 ± 0.07 |
| `N=5` Var-Win (8L, `128×128`, `8×8`) | 0.659 ± 0.016 | 96.8 ± 0.8% | 5.82 ± 0.35 | **4.98 ± 0.33** | 14.4 ± 0.3° | 6.95 ± 0.87 | 15.07 ± 0.30 |
| **Var-Win 4L (`64×64`, `train+val`, 45 ep)** | **0.667 ± 0.002** | 97.3 ± 0.2% | 5.63 ± 0.18 | 5.32 ± 0.17 | 15.0 ± 0.4° | **5.88 ± 0.23** | 15.23 ± 0.33 |
| **Var-Win 8L (`128×128`, `train+val`, 45 ep)** | 0.662 ± 0.006 | **97.6 ± 0.3%** | **5.53 ± 0.06** | 5.42 ± 0.13 | **14.2 ± 0.1°** | 6.26 ± 0.20 | **14.93 ± 0.12** |

*\*Hybrid oracle pedicel errors are computed only on ground-truth pedicel hits (`52.0%` at $N=1$, `94.1%` at $N=5$).*

### 4.2 Section 4.2 — Calyx-Visibility & Occlusion Recovery (`train+val` Refits vs. `N=1`)

| Visibility Regime | Model | OBB IoU $\uparrow$ | IoU@0.50 $\uparrow$ | Pedicel (mm) $\downarrow$ | Body Ctr (mm) $\downarrow$ | Stem Ang ($^\circ$) $\downarrow$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **$C_N$ Occluded** ($\ge 1$ aux view, $\approx 33\%$) | Single-Shot (`N=1`) | 0.586 | 83.6% | 9.94 ± 0.31 | 7.60 | 24.3 ± 0.4° |
| | Var-Win 4L (`64×64`, `train+val`) | **0.639 ± 0.002** | **96.3%** | 6.31 ± 0.13 | **5.86** | 19.0 ± 0.4° |
| | Var-Win 8L (`128×128`, `train+val`) | 0.634 ± 0.006 | 95.4% | **6.17 ± 0.05** | 5.94 | **17.5 ± 0.3°** |
| **$C_N$ Visible** ($\approx 61\%$) | Single-Shot (`N=1`) | 0.645 | 89.2% | 5.93 | — | 14.2° |
| | Var-Win 4L (`64×64`, `train+val`) | **0.684 ± 0.003** | 97.9% | 5.03 ± 0.23 | **4.93** | 12.5 ± 0.3° |
| | Var-Win 8L (`128×128`, `train+val`) | 0.680 ± 0.006 | **98.8%** | **4.88 ± 0.09** | 4.99 | **12.1 ± 0.4°** |
| **Exact 0 Calyx Views** ($\approx 5.4\%$) | Var-Win 4L (`64×64`, `train+val`) | **0.644 ± 0.011** | 97.0% | **8.21 ± 0.51** | **6.41** | 18.2 ± 1.4° |
| | Var-Win 8L (`128×128`, `train+val`) | 0.633 ± 0.010 | **97.8%** | 8.85 ± 0.14 | 7.02 | **17.5 ± 0.2°** |
| **$\ge 3$ Calyx Views** ($\approx 68\%$) | Var-Win 4L (`64×64`, `train+val`) | **0.684 ± 0.004** | 98.0% | 5.24 ± 0.18 | **5.14** | 13.2 ± 0.5° |
| | Var-Win 8L (`128×128`, `train+val`) | 0.682 ± 0.007 | **98.4%** | **4.93 ± 0.03** | 5.20 | **12.3 ± 0.2°** |
| **Exact 5 Calyx Views** ($\approx 17\%$) | Var-Win 4L (`64×64`, `train+val`) | 0.699 ± 0.007 | 99.5% | 4.64 ± 0.34 | 4.43 | 12.0 ± 0.6° |
| | Var-Win 8L (`128×128`, `train+val`) | **0.707 ± 0.006** | **100.0%** | **4.19 ± 0.08** | **4.22** | **10.8 ± 0.7°** |

---

## 5. Verification & Reproducible Execution

* **Unit Test Suite (`src/test_two_stream_model.py`):** Offline `pytest` suite verifying `VisualStream`, `PointNetStream`, `TwoStreamEncoder`, `SingleShotTwoStreamNet`, `MultiViewTwoStreamNet` ($N \in \{1, 5, 7, 10\}$), differential `param_groups`, orthogonal `CamLockCos`, foreground jitter background preservation, and exact $+90^\circ$ 2D↔3D roll consistency.
* **Config-Driven Execution (`config.yaml`, `train.py`, `evaluate.py`):** Run from the `project/` root directory:
  ```bash
  PYTHONPATH=src pytest -q src/test_two_stream_model.py
  python train.py --config config.yaml --exp n5_varwin_4l_trainval --dry_run
  python train.py --config config.yaml --exp n5_varwin_4l_trainval
  python evaluate.py --config config.yaml --exp calyx_n5_4l_trainval
  python evaluate.py --config config.yaml --exp report_plots
  ```
