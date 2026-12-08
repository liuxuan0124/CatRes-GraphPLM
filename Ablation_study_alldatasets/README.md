# CatRes-GraphPLM 完整数据集消融实验

该目录包含五个互相独立的完整数据集消融实验。默认使用 `Dataset/raw_dataset`，不进行 CD-HIT 40% 训练/测试相似性过滤。每个实验文件夹内都有自己的 `train.py`、`test.py`、`run_ablation.sh`、`logs/`、`Model/` 和 `results/`，训练和测试结果不会互相覆盖。

## 五个实验

| 文件夹 | 实验含义 |
| --- | --- |
| `prot5_only` | 只使用 ProtT5 residue embedding |
| `esm2_only` | 只使用 ESM-2 residue embedding |
| `prot5_esm2` | 使用 ProtT5 + ESM-2，不使用结构图分支 |
| `local_graph_only` | 只使用 atom features + residue descriptors + contact-map GCN |
| `without_gated_fusion` | 保留 PLM 分支和 local graph 分支，但将 sigmoid gated fusion 替换为 concat projection |

## 默认参数

| 参数 | 默认值 |
| --- | --- |
| 数据集 | `/home/liuxuan/liuxuan/CatRes-GraphPLM/Dataset/raw_dataset` |
| `SEEDS` | `0 1 2 3` |
| `POS_WEIGHT_CAP` | `30` |
| `EPOCHS` | `200` |
| `PATIENCE` | `20` |
| `NUM_WORKERS` | `2` |
| `CUDA_VISIBLE_DEVICES` | `0` |
| contact-map cutoff | `6.0 A` |
| GCN layers | `3` |
| hidden dim | `512` |

测试阶段默认对每个测试集单独搜索最大 F1 对应的 threshold；如果手动传入 `--threshold`，则所有测试集共用该固定 threshold。

## 一键跑全部消融实验 seed 0/1/2/3

```bash
cd /home/liuxuan/liuxuan/CatRes-GraphPLM/Ablation_study_alldatasets
chmod +x run_multiseed_ablations.sh aggregate_multiseed_ablations.py run_all_ablations.sh run_all_tests.sh */run_ablation.sh
nohup bash run_multiseed_ablations.sh all > all_ablations_seed0_1_2_3.nohup.log 2>&1 &
tail -f all_ablations_seed0_1_2_3.nohup.log
```

兼容旧命令：

```bash
cd /home/liuxuan/liuxuan/CatRes-GraphPLM/Ablation_study_alldatasets
nohup bash run_all_ablations.sh > all_ablations_seed0_1_2_3.nohup.log 2>&1 &
```

默认会顺序运行 5 个消融实验，每个实验运行 `seed=0,1,2,3`。如果某个 seed 已经存在 `best_model.pt`，默认跳过，避免覆盖已有结果。需要强制重跑时使用：

```bash
FORCE=1 nohup bash run_multiseed_ablations.sh all > all_ablations_seed0_1_2_3_force.nohup.log 2>&1 &
```

## 只重新测试已有 seed 模型

```bash
cd /home/liuxuan/liuxuan/CatRes-GraphPLM/Ablation_study_alldatasets
nohup bash run_all_tests.sh > all_tests_seed0_1_2_3_search_threshold.nohup.log 2>&1 &
tail -f all_tests_seed0_1_2_3_search_threshold.nohup.log
```

## 单独运行某个实验

ProtT5 only:

```bash
cd /home/liuxuan/liuxuan/CatRes-GraphPLM/Ablation_study_alldatasets/prot5_only
SEED=0 nohup bash run_ablation.sh all > prot5_only_seed0.nohup.log 2>&1 &
SEED=1 nohup bash run_ablation.sh all > prot5_only_seed1.nohup.log 2>&1 &
SEED=2 nohup bash run_ablation.sh all > prot5_only_seed2.nohup.log 2>&1 &
SEED=3 nohup bash run_ablation.sh all > prot5_only_seed3.nohup.log 2>&1 &
```

ESM-2 only:

```bash
cd /home/liuxuan/liuxuan/CatRes-GraphPLM/Ablation_study_alldatasets/esm2_only
SEED=0 nohup bash run_ablation.sh all > esm2_only_seed0.nohup.log 2>&1 &
SEED=1 nohup bash run_ablation.sh all > esm2_only_seed1.nohup.log 2>&1 &
SEED=2 nohup bash run_ablation.sh all > esm2_only_seed2.nohup.log 2>&1 &
SEED=3 nohup bash run_ablation.sh all > esm2_only_seed3.nohup.log 2>&1 &
```

ProtT5 + ESM-2:

```bash
cd /home/liuxuan/liuxuan/CatRes-GraphPLM/Ablation_study_alldatasets/prot5_esm2
SEED=0 nohup bash run_ablation.sh all > prot5_esm2_seed0.nohup.log 2>&1 &
SEED=1 nohup bash run_ablation.sh all > prot5_esm2_seed1.nohup.log 2>&1 &
SEED=2 nohup bash run_ablation.sh all > prot5_esm2_seed2.nohup.log 2>&1 &
SEED=3 nohup bash run_ablation.sh all > prot5_esm2_seed3.nohup.log 2>&1 &
```

Local graph only:

```bash
cd /home/liuxuan/liuxuan/CatRes-GraphPLM/Ablation_study_alldatasets/local_graph_only
SEED=0 nohup bash run_ablation.sh all > local_graph_only_seed0.nohup.log 2>&1 &
SEED=1 nohup bash run_ablation.sh all > local_graph_only_seed1.nohup.log 2>&1 &
SEED=2 nohup bash run_ablation.sh all > local_graph_only_seed2.nohup.log 2>&1 &
SEED=3 nohup bash run_ablation.sh all > local_graph_only_seed3.nohup.log 2>&1 &
```

Without gated fusion:

```bash
cd /home/liuxuan/liuxuan/CatRes-GraphPLM/Ablation_study_alldatasets/without_gated_fusion
SEED=0 nohup bash run_ablation.sh all > without_gated_fusion_seed0.nohup.log 2>&1 &
SEED=1 nohup bash run_ablation.sh all > without_gated_fusion_seed1.nohup.log 2>&1 &
SEED=2 nohup bash run_ablation.sh all > without_gated_fusion_seed2.nohup.log 2>&1 &
SEED=3 nohup bash run_ablation.sh all > without_gated_fusion_seed3.nohup.log 2>&1 &
```

## 输出文件

每个 seed 运行完成后会生成：

- `{variant}/runs/seed_{seed}/pos_weight_cap_30/logs/train_*.log`: 训练日志，包含 epoch 进度、loss、valid precision/recall/F1/MCC/AUC/AUPRC。
- `{variant}/runs/seed_{seed}/pos_weight_cap_30/logs/test_*.log`: 测试日志，包含 EF-fold、EF-superfamily、HA-superfamily、NN、PC 五个测试集结果。
- `{variant}/runs/seed_{seed}/pos_weight_cap_30/Model/best_model.pt`: validation AUPRC 最优模型。
- `{variant}/runs/seed_{seed}/pos_weight_cap_30/Model/config.json`: 实验配置。
- `{variant}/runs/seed_{seed}/pos_weight_cap_30/Model/best_valid_metrics.json`: 最优验证集指标。
- `{variant}/runs/seed_{seed}/pos_weight_cap_30/results/train_history.tsv`: 每个 epoch 的训练和验证指标。
- `{variant}/runs/seed_{seed}/pos_weight_cap_30/results/test_all_summary_*.tsv`: 五个测试集和 MEAN 汇总结果。

全部 seed 完成后，根目录 `results/` 会生成跨 seed 汇总：

- `results/ablation_multiseed_summary_<timestamp>.tsv`: 每个 variant/seed/dataset 的原始结果。
- `results/ablation_multiseed_mean_std_<timestamp>.tsv`: 每个 variant/dataset 在 seeds 0/1/2/3 上的 mean/std。

## 修改参数

可以通过环境变量临时覆盖默认参数，例如：

```bash
cd /home/liuxuan/liuxuan/CatRes-GraphPLM/Ablation_study_alldatasets/prot5_esm2
SEED=1 POS_WEIGHT_CAP=10 EPOCHS=300 CUDA_VISIBLE_DEVICES=1 nohup bash run_ablation.sh all > logs/prot5_esm2_seed1_cap10.nohup.log 2>&1 &
```

如果只想用已经训练好的模型重新测试，并手动指定固定 threshold：

```bash
cd /home/liuxuan/liuxuan/CatRes-GraphPLM/Ablation_study_alldatasets/prot5_esm2
nohup python test.py --threshold 0.50 > logs/test_fixed_threshold_050.log 2>&1 &
```

如果只想用已经训练好的模型重新测试，并让每个测试集单独搜索最佳 threshold：

```bash
cd /home/liuxuan/liuxuan/CatRes-GraphPLM/Ablation_study_alldatasets/prot5_esm2
SEED=1 nohup bash run_ablation.sh test > retest_seed1_search_threshold.nohup.log 2>&1 &
```

如果需要复用旧的单目录 `Model/ results/ logs/` 布局，可显式指定：

```bash
LEGACY_LAYOUT=1 nohup bash run_ablation.sh all > legacy_layout.nohup.log 2>&1 &
```
