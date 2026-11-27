# Tomato 6-DoF Multi-View Pose & Pedicel-Aligned 3D OBB Estimation

Feed-forward multi-view **12-parameter pedicel-aligned 3D Oriented Bounding Box (OBB)** estimation for robotic tomato harvesting. Given a short window of $N$ calibrated RGB-D views aligned into the latest camera frame $C_N$, a **Two-Stream Late-Fusion Transformer** (ResNet-18 spatial visual stream + shared-centroid PointNet geometric stream + relative-pose Transformer encoder) jointly regresses the pedicel–calyx joint position, camera-locked 3D stem orientation, fruit dimensions (including lateral gripper width), and body-center offset—without requiring test-time CAD meshes.

---

## Project Structure

```text
project/
├── README.md
├── config.yaml                               # Unified YAML configuration for all train/eval presets
├── train.py                                  # Root training entry point (reads config.yaml)
├── evaluate.py                               # Root evaluation & plotting entry point (reads config.yaml)
├── requirements.txt                          # Python dependencies (Python 3.9+)
├── data_64/                                  # Pre-built 64x64 .npz instance caches (not in Git; Google Drive)
├── data_128/                                 # Pre-built 128x128 .npz instance caches (not in Git; Google Drive)
├── src/
│   ├── scene_loader.py                       # COLMAP & stereo RGB-D scene loader
│   ├── scene_projector.py                    # Open3D RaycastingScene mask/depth projection
│   ├── instance_cache_builder.py             # Strict instance-level train/val/test .npz cache builder
│   ├── two_stream_dataset.py                 # Multi-view window sampler & +X camera canonicalization
│   ├── losses_and_metrics.py                 # CompositePoseLoss & OBB-native 3D metrics
│   ├── two_stream_model.py                   # SingleShotTwoStreamNet (N=1) & MultiViewTwoStreamNet (N)
│   ├── train_eval_n1.py                      # 3-seed N=1 training & evaluation loop
│   ├── train_eval_n5.py                      # 3-seed N=5 Transformer training, ablations & --merge_val
│   ├── evaluate_classical_obb.py             # Classical PCA/OBB & Hybrid Oracle Pedicel baselines
│   ├── evaluate_calyx_protocol.py            # Calyx-visibility & reference-view occlusion recovery
│   ├── generate_report_plots.py              # 300-DPI publication figures for Sections 4.1 & 4.2
│   └── explore_two_stream_models.ipynb       # Qualitative OBB & calyx-regime inspection notebook
├── tests/
│   ├── test_data_pipeline.py                 # Raycasting, border-sliver rejection & dataset split tests
│   ├── test_losses_metrics_and_classical.py  # SO(3) 6D round-trip, exact 3D OBB IoU & classical tests
│   └── test_two_stream_model.py              # Streams, multi-view shapes, CamLock & roll-aug tests
├── results/                                  # Evaluation JSONs (tracked) & .pt checkpoints (external)
├── figures/                                  # Generated 300-DPI report plots & qualitative overlays
├── report/                                   # Final project report PDF & LaTeX source
└── docs/
    ├── two_stream_dataset_spec.md            # Coordinate frames, .npz schema & dataset specification
    ├── metrics_and_loss_summary.md           # 12-param OBB formulation, losses & evaluation metrics
    └── two_stream_models_and_experiments.md  # Architecture, ablations & complete 3-seed tables
```

---

## Reproducibility & Experimental Specification

| Item | Specification |
| :--- | :--- |
| **Dataset Source & Version** | Custom real-world multi-view stereo RGB-D tomato dataset (`v1.0`, OAK-D SR + COLMAP poses + FoundationStereo depth + GA/Soft-Rasterization GT meshes). Pre-built `.npz` caches (`data_64`, `data_128`) hosted on [Google Drive](https://drive.google.com/drive/folders/1F5RFrCpR012aI8d4FxCeaSYAFemah1lS?usp=sharing). |
| **Data Split** | 10 recordings across 5 plant clusters, **27 unique physical tomatoes** split strictly by instance ID (zero leakage): **19 train / 4 val / 4 test** (`38 / 8 / 8` recording-instance `.npz` files; merged `train+val` = `46` instances). |
| **Preprocessing & Augmentations** | Open3D raycast silhouettes (`min_visibility=0.35`, `median_thresh=25 mm`, `M=512` stereo points in $C_N$, camera-locked `+X` canonicalization). Training augs: foreground-only window-consistent color jitter (`p=0.75`, $\pm 55^\circ$ hue, random grayscale `p=0.15`), 2D+3D consistent in-plane roll ($\pm 35^\circ$, `p=0.75`), point jitter ($\sigma=1.5\text{ mm}$), Modality Dropout (`p=0.15`), variable-window sampling ($k \in [1, 5]$). |
| **Architecture & Parameter Count** | ResNet-18 (`11.18M` backbone, `maxpool=Identity`, spatial `4×4`/`8×8` head) + shared-centroid PointNet + Pre-LN Transformer ($d=128$, $H=4$). Total trainable parameters: **`11.47M`** (`N=1`), **`11.75M`** (`N=5, 2L`), **`12.01M`** (`N=5, 4L, 64×64`), **`12.60M`** (`N=5, 8L, 128×128`). |
| **Objective** | `CompositePoseLoss`: Smooth-$L_1$ ($\beta=2.0$) on `t_mm`, `dims_mm`, `bbox_offset_mm` (`w=1.0`) + numerically stable `atan2` Geodesic $SO(3)$ rotation loss (`w_r=10.0`). |
| **Optimizer & Schedule** | AdamW (`lr=3e-4`, ResNet-18 backbone `0.33×` LR, `weight_decay=1e-3`, grad clip `5.0`), 3-epoch linear warmup + Cosine Annealing. |
| **Batch Size & Epochs / Steps** | `N=1`: batch size `32` (`63` steps/epoch). `N=5`: batch size `16` (`125` steps/epoch @ `2,000` windows/epoch). Train-split runs default to `50` epochs in `config.yaml` (validation plateaus by epoch 50; benchmarked up to `100` epochs for `64×64` and `70` epochs for `128×128`), and `45` epochs for `train+val` refits. |
| **Hardware & Runtime** | Single **NVIDIA GeForce RTX 3060 (12 GB VRAM)**: ~6.8 min/seed for `Var-Win 4L` (`64×64`, 45 ep) and ~12.7 min/seed for `Var-Win 8L` (`128×128`, 45 ep). |
| **Random Seeds** | Fixed 3-seed protocol: `42, 123, 999` with per-worker `seed_worker` RNG reseeding. |
| **Evaluation Protocol** | Deterministic held-out test set ($N = 1{,}668$ windows across `60 / 100 / 150 mm` baselines): OBB-native metrics (3D OBB IoU, IoU@0.50, Pedicel/Body Center/8-Corner/Gripper Width error in mm, Stem Angle in °, CamLockCos) + Calyx-Visibility & Reference-View Occlusion Recovery (`src/evaluate_calyx_protocol.py`). |

---

## Getting Started

### 1. Download Cached Dataset
Download the pre-built `.npz` instance caches (`data_64` and `data_128`, already split strictly by physical tomato instance into `train/`, `val/`, and `test/`) from [Google Drive](https://drive.google.com/drive/folders/1F5RFrCpR012aI8d4FxCeaSYAFemah1lS?usp=sharing) and extract them into the project root:

```text
project/
├── data_64/   # train/, val/, test/, manifest.json
└── data_128/  # train/, val/, test/, manifest.json
```

### 2. Create Environment & Install Dependencies
Create a Python 3.9 Conda environment, install PyTorch with CUDA 11.8 support, and install the remaining dependencies:

```bash
conda create -n tomato_pose_env python=3.9 pip
conda activate tomato_pose_env

python -m pip install --index-url https://download.pytorch.org/whl/cu118 \
  torch==2.0.0+cu118 torchvision==0.15.1+cu118

python -m pip install -r requirements.txt
```

### 3. Verify & Reproduce Experiments
Run all commands from the `project/` root directory:

```bash
# 1. Run offline unit tests
pytest ./tests/

# 2. List configured training & evaluation presets
python train.py --config config.yaml --list
python evaluate.py --config config.yaml --list

# 3. Preview exact CLI commands without executing
python train.py --config config.yaml --exp n5_varwin_4l_trainval --dry_run
python evaluate.py --config config.yaml --exp calyx_n5_4l_trainval --dry_run

# 4. Train & evaluate end-to-end from config.yaml
python train.py --config config.yaml --exp n5_varwin_4l_trainval
python evaluate.py --config config.yaml --exp calyx_n5_4l_trainval
python evaluate.py --config config.yaml --exp report_plots
```

---

## Storage Policy for Checkpoints & Large Artifacts

* **Tracked in Git:** Source code (`src/`, `tests/`, `train.py`, `evaluate.py`), configuration (`config.yaml`, `requirements.txt`), documentation (`docs/`), final report (`report/`), lightweight JSON evaluation summaries (`results/*.json`), and final report figures (`figures/*.png`).
* **Excluded from Git (External Storage):** Cached `.npz` datasets (`data_64/`, `data_128/`), raw COLMAP/stereo recordings, and trained PyTorch model checkpoints (`results/**/*.pt`, ~`46–51 MB` per seed) are excluded via `.gitignore`. Pre-built dataset caches are hosted on [Google Drive](https://drive.google.com/drive/folders/1F5RFrCpR012aI8d4FxCeaSYAFemah1lS?usp=sharing), and all checkpoints can be regenerated deterministically using `train.py --config config.yaml`.

---

## Headline Results (`N = 1,668` Test Windows, 3 Seeds)

| Method | Params | OBB IoU $\uparrow$ | IoU@0.50 $\uparrow$ | Pedicel (mm) $\downarrow$ | Stem Angle ($^\circ$) $\downarrow$ | Gripper W (mm) $\downarrow$ | 8-Corner (mm) $\downarrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Classical OBB (`N=5`, fused) | — | 0.334 | 6.0% | — | 67.5° | 21.39 | 49.78 |
| Hybrid + Oracle Pedicel (`N=5`) | — | 0.351 | 11.3% | 2.00* | 17.6° | 13.65 | 26.48 |
| Single-Shot Two-Stream (`N=1`) | 11.47M | 0.623 ± 0.004 | 87.6 ± 1.1% | 7.37 ± 0.26 | 17.9 ± 0.1° | 7.38 ± 0.38 | 17.96 ± 0.09 |
| `N=5` Var-Win 4L (`64×64`, `train+val`) | 12.01M | **0.667 ± 0.002** | 97.3 ± 0.2% | 5.63 ± 0.18 | 15.0 ± 0.4° | **5.88 ± 0.23** | 15.23 ± 0.33 |
| `N=5` Var-Win 8L (`128×128`, `train+val`) | 12.60M | 0.662 ± 0.006 | **97.6 ± 0.3%** | **5.53 ± 0.06** | **14.2 ± 0.1°** | 6.26 ± 0.20 | **14.93 ± 0.12** |

* **Reference-view occlusion recovery ($\approx 33\%$ of test windows where $C_N$ cannot see the calyx):** Multi-view fusion cuts Pedicel error by **37.9%** (`9.94 mm → 6.17 mm`) and Stem Angle error by **6.8°** (`24.3° → 17.5°`) relative to single-shot $N=1$.
* **Full calyx visibility (all 5 views):** `Var-Win 8L` reaches **`0.707` OBB IoU**, **`100.0%` IoU@0.50**, **`4.19 ± 0.08 mm`** Pedicel error, and **`10.8 ± 0.7°`** Stem Angle error.

---

## Documentation (`docs/`)

* **[docs/two\_stream\_dataset\_spec.md](https://www.google.com/search?q=docs/two_stream_dataset_spec.md)** — Coordinate frames, Open3D raycasting cache builder, `.npz` schema, and `TwoStreamMultiViewDataset` tensor specification.
* **[docs/metrics\_and\_loss\_summary.md](https://www.google.com/search?q=docs/metrics_and_loss_summary.md)** — 12-parameter OBB parameterization, `CompositePoseLoss` (Smooth-$L_1$ + `atan2` Geodesic $SO(3)$), and OBB-native evaluation metrics.
* **[docs/two\_stream\_models\_and\_experiments.md](https://www.google.com/search?q=docs/two_stream_models_and_experiments.md)** — Two-Stream Transformer architecture, parameter counts, augmentations, evaluation protocols, and full 3-seed benchmark tables (Sections 4.1 & 4.2).
