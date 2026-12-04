# Reproducibility Assessment Report

## Repository assessed

**Archive:** `Angel_Ceballos_A00820216-main.zip`  
**Project:** *Tomato 6-DoF Multi-View Pose & Pedicel-Aligned 3D OBB Estimation*  
**Assessment scope:** Repository contents supplied in the archive, evaluated against the required minimal reproducible experiment bundle and documentation requirements.

## Executive assessment

**Overall status: Substantially documented and structurally complete, but not yet independently reproducible from the archive alone.**

The repository has a strong experiment-oriented structure: it includes a README, unified configuration, train/evaluate entry points, source code, tests, tracked evaluation summaries, figures, and a final report. Documentation is unusually detailed for the model, data pipeline, objective, experimental protocol, and results.

The principal reproducibility blockers are external artifacts that are not packaged or version-pinned in a machine-verifiable manner: cached data are only referenced through an external Google Drive link, trained checkpoints are absent, PyTorch/torchvision are installed outside `requirements.txt`, and there is no environment lockfile or automated end-to-end reproduction script. The repository therefore supports **code inspection, configuration reproduction, unit testing, and retraining after manual artifact recovery**, but does not permit a third party to reproduce the reported numerical results solely from the submitted archive.

### Readiness classification

| Dimension | Status | Assessment |
|---|---|---|
| Required repository structure | **Pass** | All required top-level components are present, except that the dataset directories are intentionally external. |
| Method and experiment documentation | **Pass** | Dataset processing, architecture, losses, augmentations, splits, seeds, metrics, and results are documented in substantial detail. |
| Environment recreation | **Partial** | Most dependencies are pinned, but PyTorch and torchvision are absent from `requirements.txt`; CUDA and platform assumptions are manual. |
| Data accessibility and identity | **Partial / blocker** | A download location is documented, but the actual data are excluded and no immutable version identifier, manifest snapshot, checksum, or download verification is in the archive. |
| Evaluation from released weights | **Fail** | Evaluation presets reference `.pt` checkpoints that are excluded and not supplied or linked individually. |
| Exact result regeneration | **Partial / blocker** | Seeds and scripts are present, but deterministic backend controls and artifact/version integrity are incomplete. |
| Software quality assurance | **Pass** | Unit-test coverage is included for the data pipeline, geometric losses/metrics, and model behavior. |

## Required bundle compliance

| Required item | Evidence in the repository | Status | Notes |
|---|---|---:|---|
| `README.md` | Root `README.md` | Present | Includes project overview, project layout, setup, reproduction commands, storage policy, and headline results. |
| `config.yaml` | Root `config.yaml` | Present | Centralizes training and evaluation presets, hyperparameters, paths, seeds, and output locations. |
| `train.py` | Root `train.py` | Present | Config-driven dispatcher with `--list`, `--dry_run`, individual experiment, and `all` modes. |
| `evaluate.py` | Root `evaluate.py` | Present | Config-driven evaluation/plotting dispatcher. |
| `requirements.txt` or `environment.yml` | Root `requirements.txt` | Present, incomplete | Several packages are version-pinned, but core deep-learning packages are not included. |
| `src/` | Root `src/` | Present | Data preparation, dataset, model, loss/metrics, training, evaluation, and plotting code are present. |
| `results/` | Root `results/` | Present | JSON summaries are tracked for multiple experiments; binary checkpoints are excluded. |
| `figures/` | Root `figures/` | Present | Generated quantitative and qualitative figures are included. |
| `report/` | Root `report/` | Present | Final PDF plus LaTeX source and figures are included. |

## Evidence of documented reproducibility

### Dataset, preprocessing, and split

The README documents a custom real-world multi-view RGB-D tomato dataset identified as `v1.0`, using OAK-D SR, COLMAP poses, FoundationStereo depth, and GT mesh processing. The data-pipeline specification additionally defines raw input layouts, coordinate frames, cache schema, visibility filtering, depth outlier gating, point sampling, crops, scale factors, and grouped train/validation/test splitting.

The split is explicitly reported as 27 physical tomatoes across 10 recordings and five plant clusters, with strict instance-level isolation: 19 train, 4 validation, and 4 test tomatoes. The cache-builder documentation specifies split ratios and grouping by cluster/tomato identifier to prevent leakage.

Training augmentations are documented in both the README and the architecture/experiments document: foreground-only color perturbation, window-consistent in-plane roll, 3D point jitter, modality dropout, and variable-window sampling. The configuration exposes major operational parameters, including baseline range, number of points, crop/grid scale, and number of workers.

### Architecture, objective, optimization, and compute

The architecture is specified as a Two-Stream Late-Fusion Transformer: ResNet-18 visual processing, PointNet geometric processing, relative-pose positional embeddings, and a Transformer encoder. Parameter counts are given for all reported model variants, including 11.47M parameters for the single-view model and 12.01M / 12.60M for the principal 4-layer and 8-layer multi-view variants.

The loss specification identifies Smooth-L1 terms for translation, dimensions, and body offset plus a geodesic SO(3) rotation loss. Optimization documentation specifies AdamW, differential backbone learning rate, weight decay, gradient clipping, linear warmup, cosine annealing, batch sizes, samples per epoch, epoch counts, and a target GPU class (RTX 3060, 12 GB).

### Seeds, evaluation protocol, and results

The three-seed protocol (`42`, `123`, `999`) is included in `config.yaml`, persisted in result JSON files, and applied in both training implementations to Python, NumPy, and PyTorch RNGs. DataLoader worker reseeding and generator seeding are also implemented.

The deterministic held-out evaluation is documented as 1,668 windows across 60, 100, and 150 mm baselines. Metrics are carefully defined in the metrics document, including 3D OBB IoU, IoU@0.50, corner distance, pedicel error, body-center error, stem-axis angle, gripper-width error, dimensional error, and the camera-lock sanity metric. Result JSONs provide per-seed and aggregate measurements; the report documentation provides tables and figure generation commands.

### Reproduction commands and artifact policy

The README provides commands to install dependencies, run tests, enumerate experiment presets, inspect resolved commands with `--dry_run`, train a selected experiment, evaluate checkpoints, and generate report figures. It also states that datasets, raw recordings, and `.pt` checkpoints are excluded from Git while source, documentation, JSON results, and figures are tracked.

## Reproducibility gaps and required remediation

### Critical gaps — must be addressed for an independently reproducible release

1. **External dataset is not immutable or verifiable.**
   - The repository references external cached datasets (`data_64`, `data_128`) but does not ship them, a manifest snapshot, archive checksums, per-file checksums, a dataset DOI/version tag, or a retrieval script.
   - The documented label `v1.0` is useful, but it is insufficient to prove that a reproducer downloaded the exact data used for the reported numbers.
   - **Required remediation:** Publish a versioned dataset release (e.g., DOI-backed archive, release tag, or immutable storage object), include a `data/MANIFEST.sha256` or equivalent checksum file, and provide `scripts/download_data.py` or `scripts/download_data.sh` that retrieves and verifies both resolutions. Include expected cache counts, split membership, and file hashes.

2. **Released evaluation cannot run because required checkpoints are absent.**
   - `config.yaml` points to `.pt` checkpoints for calyx evaluation, while `.gitignore` excludes all `*.pt` files. The README says weights can be regenerated, but the archive does not provide released model weights or a stable external checkpoint index.
   - This prevents direct verification of the published test metrics without retraining.
   - **Required remediation:** Release the checkpoints for every reported final model and seed, with SHA-256 checksums and a `checkpoints/README.md` mapping each file to its exact configuration, dataset version, Git commit, seed, epoch, and result JSON. Alternatively, supply a resolver/downloader and update all evaluation commands to use it.

3. **Environment specification is incomplete.**
   - `requirements.txt` pins several packages but omits `torch` and `torchvision`, which are essential imports throughout the training and evaluation source. The README gives a separate PyTorch CUDA 11.8 installation command, but this is not encoded as a reproducible dependency file.
   - Python is described as 3.9+ in the README, which admits multiple potentially incompatible environments. No conda environment file, lockfile, OS support statement, CUDA-driver compatibility matrix, or package-resolution artifact is included.
   - **Required remediation:** Add a tested `environment.yml` (or platform-specific locked requirements files) containing Python, PyTorch, torchvision, CUDA runtime/channel details, and every direct dependency. State the tested OS, Python, CUDA runtime, NVIDIA driver range, and GPU. For broader reproducibility, provide a CPU-compatible evaluation environment or document GPU-only limitations explicitly.

4. **Exact deterministic-training claim is not fully supported by backend settings.**
   - The code seeds Python, NumPy, CPU PyTorch, CUDA PyTorch, DataLoader generators, and workers. However, it does not visibly enable PyTorch deterministic algorithms or configure cuDNN deterministic/benchmark behavior.
   - GPU kernels and hardware/library differences can still yield variation despite fixed seeds; therefore, “deterministically regenerated” checkpoints should be qualified.
   - **Required remediation:** Explicitly set and document deterministic flags where feasible (e.g., deterministic algorithms and cuDNN configuration), set relevant CUDA workspace environment variables if needed, state known nondeterministic operations, and define an acceptance tolerance for metric reproduction.

### High-priority gaps — needed for transparent result traceability

5. **No provenance record connects outputs to source revision and environment.**
   - Result JSON records hyperparameters and per-seed scores but does not visibly include the repository commit hash, dataset manifest hash, Python/PyTorch/CUDA versions, GPU name, host OS, command line, or timestamp.
   - Since the delivered archive does not include `.git/`, its source revision cannot be independently established.
   - **Required remediation:** Write a `run_metadata.json` beside every result/checkpoint containing Git commit, dirty-tree status, command, resolved configuration, data/checkpoint hashes, package versions, CUDA/device details, timestamps, and seed. Create a tagged release and cite that tag/commit in the README and final report.

6. **No one-command end-to-end reproduction target.**
   - The README contains manual commands, but dataset acquisition, environment activation, training, checkpoint resolution, evaluation, and figure generation require multiple manual decisions.
   - **Required remediation:** Add a `Makefile`, `justfile`, or cross-platform `scripts/reproduce.py` with targets such as `setup`, `download-data`, `test`, `train-final-4l`, `evaluate-final-4l`, `figures`, and `reproduce-paper`. Each target should validate prerequisites and fail with actionable diagnostics.

7. **Raw-data cache generation is specified but not turnkey.**
   - The pipeline document describes the expected raw-scene layout and cache builder. However, it does not provide a complete user-facing command/configuration for obtaining the raw recordings, generating caches, or checking that generated split membership matches the released experiment.
   - **Required remediation:** Provide a dedicated cache-build CLI and example invocation, a raw-data availability statement, a scene-to-cluster mapping file, expected generated file counts, and a cache-validation command. If raw data cannot be released, clearly define the cached `.npz` data as the canonical reproducibility artifact.

8. **Checkpoint selection and final refit provenance needs explicit linkage.**
   - The documentation explains validation-based selection followed by train+validation refits, but the archive does not provide machine-readable records showing which train/validation run established each final configuration or which checkpoint generated each published table row.
   - **Required remediation:** Add an experiment registry (CSV/JSON/Markdown) mapping every reported row and figure to configuration name, checkpoint hash, source revision, seed set, dataset hash, and exact generation command.

### Medium-priority gaps — recommended to improve usability and verification

9. **Minimal smoke-test path is absent.**
   - Unit tests are valuable, but no small synthetic or toy cache bundle is included for exercising `train.py` and `evaluate.py` end to end without downloading private/large data.
   - **Recommended remediation:** Add `tests/fixtures/mini_data/` or a deterministic generator that creates a minimal cache, then provide a CPU smoke command that trains for one or two steps and produces an evaluation JSON.

10. **Dependency policy needs clarification.**
   - Some imports rely on transitive packages or the separately installed PyTorch stack. Notebook dependencies and notebook execution policy are not explicit.
   - **Recommended remediation:** Add a dependency audit, include direct dependencies explicitly, and state whether notebooks are illustrative only or expected to be executable. Consider a `pip check` step in the setup workflow.

11. **Artifact naming and results hygiene can be improved.**
   - The `results/` directory contains duplicate-style names such as folders with `copy` suffixes. This is not a functional failure, but it weakens the clarity of the canonical result set.
   - **Recommended remediation:** Retain only canonical outputs in `results/`, move exploratory duplicates to an `archive/` directory or exclude them, and provide an index of the result files used in the report.

12. **License and third-party data/model terms need explicit documentation.**
   - The repository includes an MIT License, but the dataset, ImageNet-pretrained weights, COLMAP, FoundationStereo, and any externally sourced data/models may have separate licensing or access conditions.
   - **Recommended remediation:** Add a `DATA_LICENSE.md` and `THIRD_PARTY_NOTICES.md` describing redistribution rights, citation requirements, access restrictions, and license compatibility.

13. **Automated continuous verification is absent from the delivered bundle.**
   - Test files are provided, but no visible CI workflow is included in the archive.
   - **Recommended remediation:** Add a CI workflow that creates the pinned environment, runs unit tests, performs the CPU smoke test, and validates configuration/schema files on every revision.

## Recommended acceptance criteria for a complete reproducible release

The repository should be considered fully reproducible once it satisfies all of the following:

- A clean checkout at a named Git tag or immutable commit can recreate the tested environment from a single declared environment file.
- A documented download command obtains the exact dataset and checkpoint artifacts and verifies SHA-256 checksums.
- Dataset release metadata identifies the canonical split and cache manifest used by every reported experiment.
- A single command or ordered automation target reproduces the chosen final experiment, evaluates it, and regenerates its figures.
- Released checkpoint files allow evaluation-only reproduction of published metrics without retraining.
- Each output records code revision, resolved configuration, data/checkpoint hashes, hardware, driver/CUDA/PyTorch versions, and seed.
- Determinism is either enforced or quantified with an explicit numerical tolerance across supported hardware/software configurations.
- A lightweight CPU smoke test works from the repository without access to the full private dataset.

## Suggested implementation plan

1. **Pin execution environment:** Add `environment.yml` or locked requirements files, including PyTorch/torchvision and CUDA configuration; document tested platform details.
2. **Release artifacts reproducibly:** Publish versioned data caches and final checkpoints with checksums, a manifest, stable storage, and license/access documentation.
3. **Automate reproduction:** Add scripts or build targets for setup, artifact retrieval, tests, training, evaluation, and figure generation.
4. **Capture provenance:** Extend training/evaluation outputs with source revision, environment/device metadata, exact commands, and artifact hashes.
5. **Add verification:** Commit a toy-data smoke test and CI workflow; clarify deterministic behavior and tolerances.
6. **Curate the release:** Index canonical results, remove or archive duplicate outputs, and map report tables/figures to exact artifacts.

## Final conclusion

This is a well-organized research-code submission with strong methodological documentation and a nearly complete structural experiment bundle. The use of centralized configurations, explicit seed sets, result JSONs, geometric metric definitions, tests, and report-generation scripts provides a solid foundation.

To reach a complete reproducible-repository standard, the release must close the artifact and provenance gap: provide immutable, verified data and checkpoints; fully specify the runtime; expose deterministic or tolerance-based behavior; and automate the complete workflow from acquisition through figure regeneration. Until then, the repository should be described as **retrainable with externally hosted data, but not independently reproducible from the attached archive alone**.
