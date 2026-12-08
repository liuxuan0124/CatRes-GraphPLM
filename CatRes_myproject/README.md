# CatRes-GraphPLM Benchmark Run

This folder contains scripts for the CatRes-GraphPLM benchmark run and four-seed robustness analysis.

Single-run benchmark setting:

```text
seed = 1
POS_WEIGHT_CAP = 30
GCN layers = 3
model = CatRes-GraphPLM
```

The checkpoint inside each run is selected by internal validation AUPRC. External test sets are evaluated only after checkpoint selection and are not used by these scripts to choose the epoch, seed, or hyperparameters.

Threshold-dependent external-test metrics (precision, recall, F1, and MCC) are reported under the SCREEN-style oracle Best-F1 protocol: each test set searches thresholds from 0.01 to 0.99 using its labels. These values are for benchmark comparison and should not be treated as deployment performance at a pre-specified threshold. AUC and AUPRC are threshold-independent ranking metrics.

Server defaults:

```text
EXP_DIR=/home/liuxuan/liuxuan/CatRes-GraphPLM/CatRes_myproject
DATASET_ROOT=/home/liuxuan/liuxuan/CatRes-GraphPLM/Dataset/raw_dataset
SEED=1
POS_WEIGHT_CAP=30
```

Run train + external-test evaluation:

```bash
cd /home/liuxuan/liuxuan/CatRes-GraphPLM/CatRes_myproject
chmod +x run_benchmark.sh
nohup bash run_benchmark.sh all > benchmark_seed1_cap30.nohup.log 2>&1 &
```

Follow progress:

```bash
tail -f /home/liuxuan/liuxuan/CatRes-GraphPLM/CatRes_myproject/benchmark_seed1_cap30.nohup.log
tail -f /home/liuxuan/liuxuan/CatRes-GraphPLM/CatRes_myproject/runs/seed_1/pos_weight_cap_30/logs/train_*.log
```

Evaluate the copied best checkpoint only:

```bash
cd /home/liuxuan/liuxuan/CatRes-GraphPLM/CatRes_myproject
nohup bash run_benchmark.sh test > benchmark_seed1_cap30_test.nohup.log 2>&1 &
```

Optional multi-seed mode is still available:

```bash
CAPS="30" SEEDS="0 1 2 3" nohup bash run_benchmark.sh multiseed > benchmark_multiseed.nohup.log 2>&1 &
```

Run the remaining robustness seeds without rerunning existing seed 1:

```bash
cd /home/liuxuan/liuxuan/CatRes-GraphPLM/CatRes_myproject
chmod +x run_robustness_seeds.sh aggregate_robustness_runs.py
nohup bash run_robustness_seeds.sh > robustness_seeds_0_2_3_cap30.nohup.log 2>&1 &
```

Follow progress:

```bash
tail -f /home/liuxuan/liuxuan/CatRes-GraphPLM/CatRes_myproject/robustness_seeds_0_2_3_cap30.nohup.log
tail -f /home/liuxuan/liuxuan/CatRes-GraphPLM/CatRes_myproject/logs/multiseed_*.log
```

`run_robustness_seeds.sh` writes new runs to:

```text
runs/seed_0/pos_weight_cap_30/
runs/seed_2/pos_weight_cap_30/
runs/seed_3/pos_weight_cap_30/
```

After training and testing finish, it aggregates the latest available summaries for seeds 0, 1, 2, and 3 into:

```text
results/robustness_seed_summary_<timestamp>.tsv
results/robustness_seed_mean_std_<timestamp>.tsv
```

By default, the script refuses to overwrite a seed if `best_model.pt` already exists. To intentionally rerun existing target seeds:

```bash
FORCE=1 nohup bash run_robustness_seeds.sh > robustness_seeds_0_2_3_cap30_force.nohup.log 2>&1 &
```

Key copied outputs:

```text
runs/seed_1/pos_weight_cap_30/Model/best_model.pt
runs/seed_1/pos_weight_cap_30/Model/config.json
runs/seed_1/pos_weight_cap_30/Model/best_valid_metrics.json
runs/seed_1/pos_weight_cap_30/results/test_all_summary_20260620_195056.tsv
runs/seed_1/pos_weight_cap_30/logs/train_20260620_195056.log
runs/seed_1/pos_weight_cap_30/logs/test_20260620_195056.log
```
