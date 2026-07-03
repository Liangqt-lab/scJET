# scJET Nature Methods Reproducibility Package

This repository contains the manuscript figure archive and a reproducible code path for scJET, a full-gene single-cell generative model used for the Nature Methods submission.

The package has two execution modes:

- `--demo`: dependency-free smoke test using deterministic synthetic full-gene data. This validates preprocessing, training, sampling, evaluation, and figure generation.
- `--full`: real-data mode using the dataset paths configured in `configs/*.yaml` and the scientific Python stack in `requirements.txt` or `environment.yml`.

## Overview

scJET models complete gene-expression vectors rather than highly variable gene subsets. The model uses a patch tokenizer only as a computational device: consecutive genes are segmented into fixed-size patches so a transformer can process long full-gene vectors efficiently. These patches are not interpreted as biological gene modules.

Training uses clean-target denoising. The corruption process interpolates between a clean expression vector and noise, and the model predicts the clean expression target directly. A velocity-field head is also implemented for deterministic sampling and flow-matching style solvers.

## Repository Layout

```text
scJET/                  Core model, diffusion, conditioning code
data/                   Dataset loading and standardized preprocessing
metrics/                MMD, Wasserstein, kNN, PRDC, gene/pathway metrics
configs/                Dataset-specific run configs
scripts_figures/        Figure regeneration scripts
figures/                Canonical downloaded manuscript SVG panels
scripts/                External SSH download and integrity scripts
paper/                  Paper placeholders and figure mapping table
run_all.sh              One-click reproducibility pipeline
make_all_figures.sh     Regenerate SVG panels into reproducible_outputs/
```

## Installation

For the smoke pipeline, only Python 3.10+ is required:

```bash
bash run_all.sh --demo
```

For full-data reproduction:

```bash
conda env create -f environment.yml
conda activate scjet-manuscript
```

or:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Docker:

```bash
docker build -t scjet-manuscript .
docker run --rm scjet-manuscript
```

## Data And Preprocessing

Configure data locations in `configs/pbmc68k.yaml`, `configs/tms.yaml`, or `configs/ipf.yaml`. Supported real-data inputs are `.h5ad`, `.csv`, and the package JSON format written by `preprocess.py`.

Preprocessing performs:

1. library-size normalization to 10,000 counts
2. `log1p`
3. gene-wise scaling

No HVG filtering is performed anywhere in the preprocessing layer.

## Training

Demo mode:

```bash
python3 preprocess.py --config configs/pbmc68k.yaml --demo
python3 train.py --config configs/pbmc68k.yaml --demo --small
```

Full mode:

```bash
python3 preprocess.py --config configs/pbmc68k.yaml
python3 train.py --config configs/pbmc68k.yaml
```

Training writes checkpoints to `reproducible_outputs/checkpoints/`. The lightweight path saves clean-target means and EMA state; the PyTorch model code in `scJET/` exposes full clean-target and velocity losses for large-scale training.

## Sampling

Unconditional:

```bash
python3 sample.py --mode unconditional
```

Conditional:

```bash
python3 sample.py --mode conditional --label type_1
```

Trajectory interpolation:

```bash
python3 sample.py --mode trajectory
```

Samples are written to `reproducible_outputs/samples/generated_samples.json`.

## Evaluation

```bash
python3 evaluate.py
```

The evaluator writes:

- `metrics.json`
- `fig1f_ablation_metrics.csv`
- `fig1g_latent_fullgene.csv`
- `fig2c_benchmark_table.csv`
- `extended_data_fig1c_f.csv`

These tables drive the generated Figure 1, Figure 2, and Extended Data SVGs.

## Figure Reproduction

Generate all reproducible SVGs:

```bash
bash make_all_figures.sh
```

Outputs are written to `reproducible_outputs/figures/`. The canonical downloaded manuscript SVG files in `figures/` are not modified.

For a complete smoke run:

```bash
bash run_all.sh --demo
```

## Reproduce Fig 1-2 In Three Commands

```bash
python3 preprocess.py --config configs/pbmc68k.yaml --demo
python3 train.py --config configs/pbmc68k.yaml --demo --small && python3 sample.py && python3 evaluate.py
bash make_all_figures.sh
```

## Expected Runtime

Demo mode: less than 1 minute on a laptop CPU.

Full mode depends on dataset size and GPU availability. Typical full-gene transformer training is expected to require a CUDA GPU with at least 24 GB memory for manuscript-scale runs; multi-GPU execution is recommended for full PBMC68k/TMS/IPF sweeps.

## Hardware Requirements

Minimum smoke test:

- Python 3.10+
- CPU only
- less than 1 GB RAM

Recommended full run:

- Linux workstation or HPC node
- CUDA-capable GPU, 24 GB+ VRAM
- 64 GB+ system RAM
- fast local scratch storage for `.h5ad` files and generated samples

## Remote Figure Provenance

`figure_manifest.json` records remote figure provenance. Scripts in `scripts/` can re-download source SVGs when SSH access is available. Credentials are not hardcoded and should be supplied through SSH keys, an agent, interactive prompts, or local-only environment variables.

## Release

Current package version is stored in `VERSION`. See `CHANGELOG.md` for release notes.
