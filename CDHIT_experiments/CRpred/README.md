# CRpred-adapted Baseline

This folder implements a CRpred-style sequence baseline for fair comparison on CatSite-GraphPLM data.

Original paper:

```text
Accurate sequence-based prediction of catalytic residues, Bioinformatics, 2008
```

## Adaptation

The original CRpred uses sequence-derived features and an RBF SVM:

```text
ResType
PSSM 21-window
Entropy from PSI-BLAST profile
Average cumulative hydrophobicity
Catalytic residue pair motifs
RBF SVM
```

This adaptation uses the CD-HIT filtered CatRes-GraphPLM dataset and processed features:

```text
Dataset/CD-HIT_dataset/*/pssm/processed_pssm/*.npy
Dataset/CD-HIT_dataset/*/seqfea/*.npy
training/test label files
```

The CRPair motifs are mined from the training split only, avoiding validation or test leakage.

## Split And Test Policy

Training data uses SCREEN-style order split:

```text
first 90% training_data proteins: train
last 10% training_data proteins: validation
seed = 0
```

Testing uses the same policy as CatSite-GraphPLM:

```text
Each test dataset searches its own max-F1 threshold.
Metrics: Precision, Recall, F1, MCC, AUC, AUPRC, Threshold
```

## Server Run

```bash
cd /home/liuxuan/liuxuan/CatRes-GraphPLM/CDHIT_experiments/CRpred
nohup bash run_crpred_cdhit.sh all > logs/crpred_cdhit.nohup.log 2>&1 &
tail -f logs/crpred_cdhit.nohup.log
```

Testing only:

```bash
cd /home/liuxuan/liuxuan/CatRes-GraphPLM/CDHIT_experiments/CRpred
bash run_crpred_cdhit.sh test
```

Outputs:

```text
Model/crpred_svm.pkl
Model/config.json
Model/best_valid_metrics.json
results/test_all_summary_*.tsv
logs/*.log
```

During SVM fitting the log prints a heartbeat:

```text
[svm-fit] still running, elapsed=60.0s
```

`SVC(probability=True)` also enables libsvm verbose output. If fitting is too slow, rerun training with `--no-probability`; testing will then use `sigmoid(decision_function)` scores.
