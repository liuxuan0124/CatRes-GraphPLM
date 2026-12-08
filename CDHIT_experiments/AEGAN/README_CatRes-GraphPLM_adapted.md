# AEGAN CD-HIT Baseline

This folder runs the AEGAN adapted baseline on the CatRes-GraphPLM 40 percent
CD-HIT filtered dataset.

## Dataset

Default dataset root:

```bash
/home/liuxuan/liuxuan/CatRes-GraphPLM/Dataset/CD-HIT_dataset
```

The training set contains 578 proteins after removing training proteins with
sequence identity >= 40 percent to any benchmark test protein.

## Adapted Inputs

The original AEGAN preprocessing is not reused directly. For fair comparison on
the same CD-HIT dataset, this implementation uses prepared CatRes-GraphPLM
features:

- Node feature: `processed_pssm(20) + Atchley(5) + matched_atomfea(7) + seqfea(7) = 39`
- Edge feature: `contact_map distance one-hot(32) + signed sequence offset + absolute sequence offset + contact indicator = 35`
- Local graph: 21 spatial neighbors
- Adjacency: `contact_map distance <= 8A`

Training uses the SCREEN-style order split:

- first 90 percent of training proteins for training
- last 10 percent for internal validation
- `seed=0` only affects negative sampling and model initialization

## Server Run

Train and test once:

```bash
cd /home/liuxuan/liuxuan/CatRes-GraphPLM/CDHIT_experiments/AEGAN

CUDA_VISIBLE_DEVICES=0 SEED=0 EPOCHS=200 NUM_WORKERS=0 \
nohup bash run_aegan_cdhit.sh all > logs/aegan_cdhit.nohup.log 2>&1 &

tail -f logs/aegan_cdhit.nohup.log
```

Only train:

```bash
CUDA_VISIBLE_DEVICES=0 SEED=0 EPOCHS=200 NUM_WORKERS=0 \
nohup bash run_aegan_cdhit.sh train > logs/aegan_cdhit_train.nohup.log 2>&1 &
```

Only test:

```bash
CUDA_VISIBLE_DEVICES=0 NUM_WORKERS=0 \
nohup bash run_aegan_cdhit.sh test > logs/aegan_cdhit_test.nohup.log 2>&1 &
```

The older helper scripts are also updated:

```bash
bash run_train_nohup.sh
bash run_test_all.sh
```

## Outputs

- `Model/best_model.pt`
- `Model/config.json`
- `Model/best_valid_metrics.json`
- `results/test_all_summary_*.tsv`
- `logs/train_*.log`
- `logs/test_*.log`

## Note

This is a method-level reproduction of AEGAN on the same CatRes-GraphPLM CD-HIT
dataset, not a byte-for-byte reproduction of AEGAN's original preprocessing.
