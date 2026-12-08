# CatRes-GraphPLM

Experimental source code, exported environment records, and dataset partitions for catalytic residue prediction.

## Contents

| Directory or file | Contents |
| --- | --- |
| `CatRes_myproject/` | Main model, training, evaluation, and multiple-seed runners |
| `Data_processed/` | Structure download, feature extraction, and CD-HIT filtering scripts |
| `CDHIT_experiments/` | CatRes-GraphPLM and SCREEN, CRpred, L1pred, AEGAN baseline experiments |
| `Ablation_study_alldatasets/` | Shared ablation implementation, five model variants, and runners |
| `Dataset/` | Original and filtered ID lists, sequences, residue labels, and split metadata |
| `environment.yml` | Exported Linux environment based on MPBind-ESM2 |
| `envs/` | Version, GPU, and CD-HIT environment records |

Training and preprocessing source files are copied without changes from the local experimental workspace. Saved model weights, precomputed features, results, and plotting materials are not included. Some aggregation scripts read result files produced by training and evaluation.

## Environment

The environment export records Python 3.8.16 and PyTorch 1.13.1 with CUDA build 11.6. It includes Linux-specific builds. Installation from this export on a fresh machine has not been verified. The export describes the current environment and does not independently establish which environment was used for every historical run.

On a compatible Linux machine with an NVIDIA GPU:

```bash
conda env create -f environment.yml
conda activate catres-graphplm
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

CD-HIT is recorded separately:

```bash
conda env create -n catres-cdhit -f envs/cdhit_env.yml
```

## Data and preprocessing

See `Dataset/README.md` for partition definitions and sample counts. Both dataset variants retain the filenames and directory layout expected by the experimental code. The small `training_PDB2EC1.npy` files are EC annotation mappings used by SCREEN.

Training also requires external PLM weights and generated features. The packaged files alone are not sufficient to start training. Main-model inputs include ProtT5 and ESM-2 residue embeddings, atom and sequence features, and contact maps. The feature extraction scripts are in `Data_processed/`; the original command examples are in `Data_processed/FEATURE_COMMANDS.md`.

Set dataset paths and PLM weight paths for your machine before preprocessing. Existing examples contain server-specific paths. ProtT5 and ESM-2 extraction accept `--model-path`; `Data_processed/server_model_paths.py` records the original model locations. Baseline feature pipelines may additionally require PSSM/HHM inputs and external tools.

## Training and evaluation

After preparing the features, run the main experiment from this repository root:

```bash
SEED=1 POS_WEIGHT_CAP=30 bash CatRes_myproject/run_benchmark.sh all
```

Evaluation of an existing checkpoint:

```bash
SEED=1 POS_WEIGHT_CAP=30 bash CatRes_myproject/run_benchmark.sh test
```

Other experiment entry points:

```bash
bash CatRes_myproject/run_benchmark.sh multiseed
bash CDHIT_experiments/CatRes-GraphPLM/run_cdhit.sh all
bash Ablation_study_alldatasets/run_all_ablations.sh all
```

Baseline implementations and their original/adaptation notes are in their respective subdirectories. SCREEN uses locally adapted upstream code; CRpred, L1pred, and AEGAN include method-level adaptations. The active AEGAN entry points are `train_aegan_catsite.py` and `test_aegan_catsite.py`; upstream reference implementations unused by these entry points are not included in this compact package.

Subdirectory documentation is retained from the workspace and may mention local paths, historical runs, or artifacts outside this package. Source defaults and the selected run command determine the experiment configuration. The included evaluation code uses the existing per-test best-F1 threshold protocol for threshold-dependent metrics.
