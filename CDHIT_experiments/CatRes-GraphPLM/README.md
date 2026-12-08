# CatRes-GraphPLM CD-HIT Experiment

This folder runs CatRes-GraphPLM on the 40 percent CD-HIT filtered dataset.

## Dataset

Default dataset root:

```bash
/home/liuxuan/liuxuan/CatRes-GraphPLM/Dataset/CD-HIT_dataset
```

The filtered training set contains 578 proteins after removing training proteins
with sequence identity >= 40 percent to any protein in the five benchmark test
sets.

## Model

- ProtT5 residue embedding: 1024 dimensions
- ESM2 residue embedding: 1280 dimensions
- Atom feature + seqfea: 14 dimensions
- Local graph branch: contact-map GCN x3, cutoff 6A
- Fusion: sigmoid gated fusion of PLM branch and local graph branch
- Classifier: residue-level binary classification

## Run

Train and test one final run:

```bash
cd /home/liuxuan/liuxuan/CatRes-GraphPLM/CDHIT_experiments/CatRes-GraphPLM

CUDA_VISIBLE_DEVICES=0 SEED=1 POS_WEIGHT_CAP=30 EPOCHS=200 NUM_WORKERS=2 \
nohup bash run_cdhit.sh all > logs/catres_graphplm_cdhit.nohup.log 2>&1 &

tail -f logs/catres_graphplm_cdhit.nohup.log
```

Only train:

```bash
nohup bash run_cdhit.sh train > logs/catres_graphplm_cdhit_train.nohup.log 2>&1 &
```

Only test:

```bash
nohup bash run_cdhit.sh test > logs/catres_graphplm_cdhit_test.nohup.log 2>&1 &
```

Outputs are written under:

```bash
runs_cdhit/seed_${SEED}/pos_weight_cap_${POS_WEIGHT_CAP}/
```

Important files:

- `Model/best_model.pt`
- `Model/config.json`
- `Model/best_valid_metrics.json`
- `results/train_history.tsv`
- `results/test_all_summary_*.tsv`
- `logs/train_*.log`
- `logs/test_*.log`

## Optional Multi-Seed Run

```bash
SEEDS="0 1 2 3 4" CAPS="30" nohup bash run_cdhit.sh multiseed > logs/catres_graphplm_cdhit_multiseed.nohup.log 2>&1 &
```
