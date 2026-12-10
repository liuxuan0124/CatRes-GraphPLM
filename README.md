# CatRes-GraphPLM

Catalytic residue prediction through gated fusion of protein language model embeddings and local structural graphs.

This repository contains the main model, preprocessing scripts, an environment specification, saved configurations, and result tables.

## Repository layout

| Path | Contents |
| --- | --- |
| `CatRes-GraphPLM/` | Main model, training, evaluation, multiple-seed runs, and saved records |
| `Data_processed/` | Structure download, feature extraction, dataset checking, and CD-HIT filtering |
| `environment.yml` | Exported Linux environment specification |
| [docs/DATA_AND_FEATURES.md](docs/DATA_AND_FEATURES.md) | External resources and feature extraction instructions |
| [docs/EXPERIMENT_RECORDS.md](docs/EXPERIMENT_RECORDS.md) | Configurations, result files, and experiment correspondence |

## Environment

The exported Linux environment records Python 3.8.16 and PyTorch 1.13.1 with CUDA build 11.6.

```bash
conda env create -f environment.yml
conda activate catres-graphplm
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

The export records the current environment and contains Linux-specific builds; installation on a fresh machine has not been verified.

## Data preparation

Obtain the benchmark sequences, labels, and ID lists and generate features locally using [Data and features](docs/DATA_AND_FEATURES.md). The default local data location is `Dataset/raw_dataset/`; use `DATASET_ROOT` to point the runner to another prepared dataset directory.

The main model uses ProtT5 and ESM-2 residue embeddings together with atom features, sequence features, and contact maps.

## Training and evaluation

Main benchmark, seed 1 and positive-weight cap 30:

```bash
SEED=1 POS_WEIGHT_CAP=30 bash CatRes-GraphPLM/run_benchmark.sh all
```

Evaluation after training:

```bash
SEED=1 POS_WEIGHT_CAP=30 bash CatRes-GraphPLM/run_benchmark.sh test
```

Multiple seeds:

```bash
bash CatRes-GraphPLM/run_benchmark.sh multiseed
```

## Results

Saved configurations, validation metrics, training histories, per-dataset test results, and aggregate results remain alongside their experiment directories. [Experiment records](docs/EXPERIMENT_RECORDS.md) identifies the relevant files.

Regenerate the main-model aggregate tables from saved per-run summaries:

```bash
python CatRes-GraphPLM/aggregate_robustness_runs.py
```

Training selects checkpoints using validation AUPRC. Threshold-dependent test metrics follow the existing SCREEN-style per-test oracle best-F1 protocol. Source defaults, saved configurations, and the selected runner together document each experimental setting.
