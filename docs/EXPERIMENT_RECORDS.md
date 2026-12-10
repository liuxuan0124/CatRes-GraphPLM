# Experiment configurations and saved results

Records retain their directory relationships and numerical values. Project/module names and affected path references have been updated to CatRes-GraphPLM. Absolute server paths describe the original execution context and may need to be mapped to a local checkout.

## Main benchmark and multiple seeds

- Single-run benchmark: `CatRes-GraphPLM/runs/seed_1/pos_weight_cap_30/`.
- Multiple seeds: `CatRes-GraphPLM/runs/seed_{0,1,2,3}/pos_weight_cap_30/`.
- Configurations and validation metrics: each run's `Model/config.json` and `Model/best_valid_metrics.json`.
- Training and testing: each run's `results/train_history.tsv` and `results/test_all_summary_*.tsv`.
- Saved aggregate tables: `CatRes-GraphPLM/results/seed_aggregate_summary_20260701_113840.tsv` and `seed_aggregate_mean_std_20260701_113840.tsv`.

## Regenerate aggregate tables

Run from the repository root:

```bash
python CatRes-GraphPLM/aggregate_robustness_runs.py
```

This reads the latest test summary for each selected seed and writes combined and mean/standard-deviation tables beneath `CatRes-GraphPLM/results/`. It does not rerun model training or inference.
