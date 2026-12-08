# CatRes-GraphPLM

Catalytic residue prediction through gated fusion of protein language model embeddings and local structural graphs.

This repository contains experimental source code, environment records, dataset partitions, saved configurations, result tables, and figure-generation scripts.

## Repository layout

| Path | Contents |
| --- | --- |
| `CatRes-GraphPLM/` | Main model, training, evaluation, multiple-seed runs, and saved records |
| `Data_processed/` | Structure download, feature extraction, dataset checking, and CD-HIT filtering |
| `CDHIT_experiments/` | CatRes-GraphPLM and SCREEN, CRpred, L1pred, AEGAN baseline experiments |
| `Ablation_study_alldatasets/` | Five ablation variants, runners, configurations, and results |
| `Dataset/` | Ordered IDs, sequences, residue labels, and split metadata |
| `Draw_pictures/` | Figure scripts, supporting tables, and case-level predictions |
| `environment.yml`, `envs/` | Exported environments and version records |
| [docs/DATA_AND_FEATURES.md](docs/DATA_AND_FEATURES.md) | External resources and feature extraction instructions |
| [docs/EXPERIMENT_RECORDS.md](docs/EXPERIMENT_RECORDS.md) | Configurations, result files, and experiment correspondence |

## Environment

The exported Linux environment records Python 3.8.16 and PyTorch 1.13.1 with CUDA build 11.6.

```bash
conda env create -f environment.yml
conda activate catres-graphplm
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

CD-HIT has a separate environment:

```bash
conda env create -n catres-cdhit -f envs/cdhit_env.yml
```

See [envs/README.md](envs/README.md) for the scope of the exported records. The export contains Linux-specific builds; installation on a fresh machine has not been verified.

## Data preparation

The original and CD-HIT dataset partitions are documented in [Dataset/README.md](Dataset/README.md). Generate features locally using the commands in [Data and features](docs/DATA_AND_FEATURES.md), then run the experiments below from the repository root.

The main model uses ProtT5 and ESM-2 residue embeddings together with atom features, sequence features, and contact maps. Baseline pipelines may additionally use PSSM/HHM features.

## Training and evaluation

Main benchmark, seed 1 and positive-weight cap 30:

```bash
SEED=1 POS_WEIGHT_CAP=30 bash CatRes-GraphPLM/run_benchmark.sh all
```

Evaluation after training:

```bash
SEED=1 POS_WEIGHT_CAP=30 bash CatRes-GraphPLM/run_benchmark.sh test
```

Multiple seeds, the CD-HIT comparison run, and ablations:

```bash
bash CatRes-GraphPLM/run_benchmark.sh multiseed
SEED=0 POS_WEIGHT_CAP=30 bash CDHIT_experiments/CatRes-GraphPLM/run_cdhit.sh all
bash Ablation_study_alldatasets/run_all_ablations.sh all
```

Baseline runners:

```bash
bash CDHIT_experiments/SCREEN/run_screen_reproduce.sh all
bash CDHIT_experiments/CRpred/run_crpred_cdhit.sh all
bash CDHIT_experiments/L1pred/run_l1pred_cdhit.sh all
bash CDHIT_experiments/AEGAN/run_aegan_cdhit.sh all
```

SCREEN uses locally adapted upstream code. CRpred, L1pred, and AEGAN include method-level adaptations; their subdirectories retain the upstream/adaptation notes. Active AEGAN entry points are `train_aegan_catres_graphplm.py` and `test_aegan_catres_graphplm.py`; `AEGAN/code/` and the L1pred Perl modules are upstream reference code.

## Results and figures

Saved configurations, validation metrics, training histories, per-dataset test results, and aggregate results remain alongside their experiment directories. [Experiment records](docs/EXPERIMENT_RECORDS.md) identifies the relevant files.

Generate the aggregate performance/ablation figure from the saved tables:

```bash
python Draw_pictures/scripts/draw_figure3.py
```

Structural and representation visualization workflows are described in [Draw_pictures/README.md](Draw_pictures/README.md). Some visualization helpers use Python 3.10 annotations; the PyMOL setup script creates a separate Python 3.10 environment.

Training selects checkpoints using validation AUPRC. Threshold-dependent test metrics follow the existing SCREEN-style per-test oracle best-F1 protocol. Source defaults, saved configurations, and the selected runner together document each experimental setting.
