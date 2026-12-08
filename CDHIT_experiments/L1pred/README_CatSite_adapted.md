# L1pred CD-HIT Baseline

Paper: `L1pred: A Sequence-Based Prediction Tool for Catalytic Residues in Enzymes with the L1-logreg Classifier`

This folder runs the L1pred adapted baseline on the CatRes-GraphPLM 40 percent
CD-HIT filtered dataset.

## Dataset

Default dataset root:

```bash
/home/liuxuan/liuxuan/CatRes-GraphPLM/Dataset/CD-HIT_dataset
```

The training set contains 578 proteins after removing training proteins with
sequence identity >= 40 percent to any benchmark test protein.

## Adapted Inputs

The original L1pred paper uses L1-regularized logistic regression and sequence
features including residue type, overlapping properties, hydrophobicity, JSD,
VJSD, predicted SS, predicted ASA, and Consurf.

For this CD-HIT comparison, the adapted implementation uses available
CatRes-GraphPLM features:

- RT window features
- OP window features
- ACH window features
- JSD/VJSD computed from processed PSSM after sigmoid normalization
- PSSM166 pattern from the original L1pred scripts
- CatRes `seqfea(7)` window features as the available replacement for SS/ASA/Consurf

Classifier:

- `sklearn LogisticRegression(penalty="l1", solver="saga")`
- default `C=500`, approximately corresponding to paper `lambda=0.002`
- training negative sampling: `1 positive : 6 negatives`

Split and testing:

- first 90 percent training proteins for training
- last 10 percent for internal validation
- no random protein split
- all residues are evaluated on validation/test
- each test dataset searches its own best threshold for max F1

## Server Run

Train and test once:

```bash
cd /home/liuxuan/liuxuan/CatRes-GraphPLM/CDHIT_experiments/L1pred

SEED=0 nohup bash run_l1pred_cdhit.sh all > logs/l1pred_cdhit.nohup.log 2>&1 &

tail -f logs/l1pred_cdhit.nohup.log
```

Only train:

```bash
SEED=0 nohup bash run_l1pred_cdhit.sh train > logs/l1pred_cdhit_train.nohup.log 2>&1 &
```

Only test:

```bash
nohup bash run_l1pred_cdhit.sh test > logs/l1pred_cdhit_test.nohup.log 2>&1 &
```

The older helper scripts are also updated:

```bash
bash run_train_nohup.sh
bash run_test_all.sh
```

## Outputs

- `Model/l1pred_logreg.pkl`
- `Model/config.json`
- `Model/best_valid_metrics.json`
- `results/test_all_summary_*.tsv`
- `logs/train_*.log`
- `logs/test_*.log`

## Note

This is a method-level reproduction of L1pred on the same CatRes-GraphPLM CD-HIT
dataset, not a byte-for-byte reconstruction of the original web-server feature
pipeline.
