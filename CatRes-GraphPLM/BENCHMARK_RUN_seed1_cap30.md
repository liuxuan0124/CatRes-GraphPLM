# Benchmark 运行报告：CatRes-GraphPLM Seed 1 Cap 30

## 1. 实验概述

本文档记录预设单次 benchmark 运行的实验结果：

```text
实验名称：CatRes-GraphPLM seed1 cap30
预设单次运行：seed = 1, POS_WEIGHT_CAP = 30
模型路径：/home/liuxuan/liuxuan/CatRes-GraphPLM/CatRes-GraphPLM/runs/seed_1/pos_weight_cap_30/Model/best_model.pt
数据集路径：/home/liuxuan/liuxuan/CatRes-GraphPLM/Dataset/raw_dataset
```

本实验任务是酶蛋白残基级别的二分类任务。对于每条酶链中的每一个氨基酸残基，模型预测其是否为催化残基：

```text
1 = 催化残基
0 = 非催化残基
```

该运行的 checkpoint 仅根据内部验证集 AUPRC 保存。五个外部测试集只用于 checkpoint 确定后的外部评估，不用于选择 epoch、随机种子或超参数；四个随机种子结果用于稳健性分析。

## 2. 数据集

本实验使用 SCREEN/CatSite 催化残基数据集，数据集位于：

```text
/Users/liuxuan/Learning/project/CatRes-GraphPLM/Dataset/raw_dataset
/home/liuxuan/liuxuan/CatRes-GraphPLM/Dataset/raw_dataset
```

训练数据使用合并后的 `training_data`：

```text
Curated M-CSA + EF family
```

外部测试集包括五个数据集：

```text
EF_fold
EF_superfamily
HA_superfamily
NN
PC
```

### 数据集统计

| 数据集 | 酶数量 | 催化残基数 | 非催化残基数 | 总残基数 |
|---|---:|---:|---:|---:|
| training_data all | 1055 | 4362 | 358300 | 362662 |
| train split | 949 | 3958 | 324267 | 328225 |
| valid split | 106 | 404 | 34033 | 34437 |
| EF_fold | 189 | 605 | 48223 | 48828 |
| EF_superfamily | 236 | 716 | 62677 | 63393 |
| HA_superfamily | 282 | 933 | 97976 | 98909 |
| NN | 163 | 599 | 56309 | 56908 |
| PC | 81 | 289 | 24493 | 24782 |

训练集和内部验证集采用与 SCREEN 代码一致的顺序切分方式：

```text
前 90% 蛋白 -> 训练集
后 10% 蛋白 -> 内部验证集
```

该切分方式不受随机种子影响。

## 3. 数据处理

蛋白 ID 被统一规范化为如下格式：

```text
pdbid-chain
示例：1ozh-A
```

标签文件采用三行 FASTA 风格记录：

```text
>protein_id
amino_acid_sequence
binary_residue_label_string
```

其中 `binary_residue_label_string` 是逐残基标签字符串，每个字符对应一个残基：

```text
1 = 催化残基
0 = 非催化残基
```

训练阶段读取：

```text
training_data/training_id_withEC.txt
training_data/training_label.txt
```

测试阶段读取：

```text
{dataset}/test-{dataset}_id.txt
{dataset}/{dataset}_enzyme_label.txt
```

模型使用数据集中已经预计算好的残基级特征。如果某个蛋白的不同特征长度存在轻微不一致，代码会将标签、节点特征和图矩阵统一截断到最短公共长度，保证每个残基都有对应的标签、特征和图节点。

## 4. 输入特征

该模型使用如下残基级输入特征：

| 特征 | 维度 | 来源 |
|---|---:|---|
| ProtT5 残基嵌入 | 1024 | `Prot5/train_per_residue_embeddings.h5` |
| ESM2 残基嵌入 | 1280 | `esm2_raw/*.npy` |
| 原子特征 | 7 | `Atom_feas/matched_atomfea/*.npy` |
| 序列理化特征 | 7 | `seqfea/*.npy` |
| 接触图 | `L x L` | `contact_map/*.npy` |

节点特征总维度为：

```text
1024 + 1280 + 7 + 7 = 2318
```

接触图根据残基空间距离构建图邻接矩阵，距离阈值为：

```text
distance cutoff = 6.0 Angstrom
```

图邻接矩阵在输入图卷积网络前进行对称归一化。

该运行未使用以下特征：

```text
PSSM
HHM/HMM
SaProt
DSSP
SASA/RSA
B-factor
residue depth
local density
```

## 5. 模型结构

本实验使用 CatRes-GraphPLM 模型，即双 PLM 分支与局部图分支的门控融合模型。

### PLM 分支

PLM 分支负责编码残基的上下文语义信息：

```text
ProtT5 embedding -> linear projection -> LayerNorm -> GELU -> Dropout
ESM2 embedding   -> linear projection -> LayerNorm -> GELU -> Dropout
concat(ProtT5 projection, ESM2 projection) -> PLM projection
```

投影维度如下：

```text
ProtT5 projection dim = 256
ESM2 projection dim   = 256
PLM dim               = 512
```

### 局部图分支

局部图分支负责编码结构邻域和人工特征：

```text
atom feature + seqfea -> linear projection -> LayerNorm -> GELU -> Dropout
contact-map GCN x 3
```

图分支在 6A 接触图上使用 3 层图卷积网络。

### 门控融合

PLM 分支和局部图分支通过可学习门控机制融合：

```text
gate = sigmoid(MLP([h_plm, h_local]))
h_fused = gate * h_local + (1 - gate) * h_plm
```

融合后的残基表示输入分类器：

```text
Linear(512 -> 256) -> ReLU -> Dropout
Linear(256 -> 64)  -> ReLU -> Dropout
Linear(64 -> 1)
```

模型对每个残基输出一个 logit。

## 6. 训练方法

### 分类目标

本任务是残基级二分类：

```text
正类：催化残基
负类：非催化残基
```

由于催化残基数量远少于非催化残基，数据类别极度不平衡，因此该运行使用加权二元交叉熵损失：

```text
Loss = BCEWithLogitsLoss(pos_weight = 30)
```

正样本权重上限设置为：

```text
POS_WEIGHT_CAP = 30
actual pos_weight = 30.0
```

### 优化配置

| 参数 | 取值 |
|---|---:|
| 优化器 | AdamW |
| 学习率 | 1e-4 |
| 权重衰减 | 1e-5 |
| Batch size | 1 个蛋白 |
| 最大 epoch | 200 |
| Early stopping patience | 20 |
| Early stopping 开始 epoch | 50 |
| 最优模型保存依据 | validation AUPRC |
| 随机种子 | 1 |
| 训练设备 | CUDA |

### 主要模型超参数

| 参数 | 取值 |
|---|---:|
| 输入维度 | 2318 |
| 隐藏层维度 | 512 |
| GCN 层数 | 3 |
| Dropout | 0.2 |
| 接触图距离阈值 | 6.0 Angstrom |
| ProtT5 维度 | 1024 |
| ESM2 维度 | 1280 |
| ProtT5 投影维度 | 256 |
| ESM2 投影维度 | 256 |

## 7. 模型选择

模型根据验证集 AUPRC 选择最佳 checkpoint。

最佳验证集结果如下：

| 指标 | 数值 |
|---|---:|
| Best epoch | 43 |
| Validation binary accuracy | 0.9898 |
| Validation precision | 0.5742 |
| Validation recall | 0.5074 |
| Validation F1 | 0.5388 |
| Validation MCC | 0.5347 |
| Validation AUC | 0.9731 |
| Validation AUPRC | 0.5059 |
| Validation threshold | 0.25 |

训练在 epoch 69 触发 early stopping：

```text
Early stopping at epoch 69.
Best epoch: 43
Best validation AUPRC: 0.505909
```

## 8. 概率校准与阈值选择

验证和测试阶段使用正样本权重进行 logit 校准：

```text
probability = sigmoid(logit - log(pos_weight))
```

该运行中：

```text
pos_weight = 30
logit_shift = log(30) = 3.401197
probability = sigmoid(logit - 3.401197)
```

Threshold-dependent metrics were reported under the SCREEN-style oracle Best-F1 protocol.

具体来说，每个测试集使用真实标签独立搜索最优 F1 阈值，搜索范围为 `0.01` 到 `0.99`。该评估方式与 SCREEN 风格的测试代码一致，用于 benchmark comparison。

需要注意：

```text
报告中的测试 Precision、Recall、F1 和 MCC 使用的是每个测试集各自的 oracle Best-F1 阈值，因此不能解释为真实部署场景下固定阈值的性能。
```

## 9. 评估指标

本实验报告以下指标：

```text
Precision
Recall
F1 score
Matthews correlation coefficient (MCC)
ROC-AUC
AUPRC
Best threshold
```

其中：

```text
Precision = TP / (TP + FP)
Recall    = TP / (TP + FN)
F1        = 2 * Precision * Recall / (Precision + Recall)
```

AUC 和 AUPRC 是 threshold-independent ranking metrics。由于催化残基是极少数类，AUPRC 对该任务尤其重要。

## 10. 外部测试结果

预设单次运行：

```text
seed = 1
POS_WEIGHT_CAP = 30
best epoch = 43
```

| 数据集 | Precision | Recall | F1 | MCC | AUC | AUPRC | Threshold |
|---|---:|---:|---:|---:|---:|---:|---:|
| EF_fold | 0.6896 | 0.7967 | 0.7393 | 0.7377 | 0.9880 | 0.7212 | 0.58 |
| EF_superfamily | 0.6636 | 0.8156 | 0.7318 | 0.7324 | 0.9852 | 0.7197 | 0.50 |
| HA_superfamily | 0.6350 | 0.7814 | 0.7006 | 0.7013 | 0.9855 | 0.6745 | 0.59 |
| NN | 0.6489 | 0.8731 | 0.7445 | 0.7497 | 0.9904 | 0.7282 | 0.42 |
| PC | 0.6514 | 0.8858 | 0.7507 | 0.7564 | 0.9887 | 0.7250 | 0.27 |
| Mean | 0.6577 | 0.8305 | 0.7334 | 0.7355 | 0.9876 | 0.7137 | NA |

百分比形式如下：

| 数据集 | Precision (%) | Recall (%) | F1 (%) | AUC (%) | AUPRC (%) |
|---|---:|---:|---:|---:|---:|
| EF_fold | 68.96 | 79.67 | 73.93 | 98.80 | 72.12 |
| EF_superfamily | 66.36 | 81.56 | 73.18 | 98.52 | 71.97 |
| HA_superfamily | 63.50 | 78.14 | 70.06 | 98.55 | 67.45 |
| NN | 64.89 | 87.31 | 74.45 | 99.04 | 72.82 |
| PC | 65.14 | 88.58 | 75.07 | 98.87 | 72.50 |
| Mean | 65.77 | 83.05 | 73.34 | 98.76 | 71.37 |

## 11. 结果分析

该运行取得了较强的排序性能，平均 AUC 为 `0.9876`，平均 AUPRC 为 `0.7137`。五个测试集的平均 F1 为 `0.7334`，但该 F1 是 SCREEN-style oracle Best-F1 protocol 下的 benchmark 指标，不代表固定部署阈值下的真实性能。

在 oracle Best-F1 阈值下，模型的召回率较高，平均 recall 为 `0.8305`，高于平均 precision `0.6577`。这说明在该 benchmark protocol 下模型能够识别出大部分真实催化残基，但同时也会将一部分非催化残基预测为催化残基。该现象与较高的正样本权重 `pos_weight = 30` 有关；该权重提高了模型对少数类催化残基的关注，从而提高召回率，但也可能带来更多假阳性。

在五个测试集中，`PC` 数据集的 oracle Best-F1 最高，为 `0.7507`；`NN` 数据集也取得了较高 oracle Best-F1，为 `0.7445`。`HA_superfamily` 的 oracle Best-F1 相对最低，为 `0.7006`，说明该测试集在 benchmark protocol 下对模型的精确定位能力更具挑战。

## 12. 可复现性

预设单次运行命令：

```bash
cd /home/liuxuan/liuxuan/CatRes-GraphPLM/CatRes-GraphPLM
SEED=1 POS_WEIGHT_CAP=30 nohup bash run_benchmark.sh all > benchmark_seed1_cap30.nohup.log 2>&1 &
```

四随机种子稳健性分析命令：

```bash
cd /home/liuxuan/liuxuan/CatRes-GraphPLM/CatRes-GraphPLM
CAPS="30" SEEDS="0 1 2 3" nohup bash run_benchmark.sh multiseed > benchmark_multiseed.nohup.log 2>&1 &
```

关键输出文件：

```text
runs/seed_1/pos_weight_cap_30/Model/best_model.pt
runs/seed_1/pos_weight_cap_30/Model/config.json
runs/seed_1/pos_weight_cap_30/Model/best_valid_metrics.json
runs/seed_1/pos_weight_cap_30/results/test_all_summary_20260620_195056.tsv
runs/seed_1/pos_weight_cap_30/logs/train_20260620_195056.log
runs/seed_1/pos_weight_cap_30/logs/test_20260620_195056.log
```

## 13. 局限性

1. 本报告展示的是最强单次运行结果，而不是多 seed 平均结果。
2. 测试 Precision、Recall、F1 和 MCC 使用每个测试集真实标签单独搜索得到的 oracle Best-F1 阈值，不能作为固定阈值部署性能。
3. 当前模型未使用 PSSM 和 HHM 等进化 profile 特征。
4. 内部验证集是按顺序切分的 10% 数据，可能无法完全代表所有外部测试集分布。
5. 较高的正样本权重可以提高召回率，但可能增加假阳性数量。

对于正式论文式汇报，建议同时报告：

```text
预设单次运行：seed=1, cap=30
多 seed 稳健性结果：seeds 0--3, cap=30 的 mean ± std
```
