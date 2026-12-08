# CatRes-GraphPLM raw dataset feature generation

服务器代码路径：

`/home/liuxuan/liuxuan/CatRes-GraphPLM/Data_processed`

目标目录：

`/home/liuxuan/liuxuan/CatRes-GraphPLM/Dataset/raw_dataset`

参考目录格式：

`/home/liuxuan/liuxuan/CatRes-GraphPLM/Dataset/raw_dataset`

## 1. 本地可运行：放置 HHM/PSSM

从 `/home/liuxuan/liuxuan/result` 复制并解析 HHM/PSSM，生成：

- `hhm/*.hhm`
- `hhm/processed_hhm/*.npy`
- `pssm/*.pssm`
- `pssm/processed_pssm/*.npy`

```bash
cd /home/liuxuan/liuxuan/CatRes-GraphPLM
python3 Data_processed/place_result_pssm_hhm.py \
  --dataset-root /home/liuxuan/liuxuan/CatRes-GraphPLM/Dataset/raw_dataset \
  --result-root /home/liuxuan/liuxuan/result \
  --overwrite
```

## 2. 本地/服务器：准备 PDB 链文件

生成：

- `PDB/*.pdb.gz`
- `PDB/SavechainPDB/*.pdb`

该步骤需要联网访问 RCSB。如果本地网络不通，放到服务器跑。

```bash
cd /home/liuxuan/liuxuan/CatRes-GraphPLM
python3 Data_processed/download_missing_pdbs.py \
  --dataset-root /home/liuxuan/liuxuan/CatRes-GraphPLM/Dataset/raw_dataset \
  --datasets training_data EF_fold EF_superfamily HA_superfamily NN PC \
  --include-pc \
  --single-chain-remap
```

只检查不下载：

```bash
python3 Data_processed/download_missing_pdbs.py \
  --dataset-root /home/liuxuan/liuxuan/CatRes-GraphPLM/Dataset/raw_dataset \
  --datasets training_data EF_fold EF_superfamily HA_superfamily NN PC \
  --include-pc \
  --check-only
```

## 3. 本地可运行：CPU 特征

依赖 `PDB/SavechainPDB/*.pdb`。生成：

- `seqfea/*.npy`
- `Atom_feas/*.csv.pkl`
- `Atom_feas/processed_atomfea/*.npy`
- `Atom_feas/matched_atomfea/*.npy`
- `contact_map/*.npy`

```bash
cd /home/liuxuan/liuxuan/CatRes-GraphPLM
python3 Data_processed/extract_cpu_features.py \
  --dataset-root /home/liuxuan/liuxuan/CatRes-GraphPLM/Dataset/raw_dataset \
  --datasets training_data EF_fold EF_superfamily HA_superfamily NN PC \
  --include-contact-map \
  --num-workers 4 \
  --overwrite
```

## 4. 服务器/GPU：Prot5

生成：

- `Prot5/train_per_residue_embeddings.h5`
- `Prot5/train_per_protein_embeddings.h5`

```bash
cd /home/liuxuan/liuxuan/CatRes-GraphPLM
python3 Data_processed/extract_prot5_features.py \
  --dataset-root /home/liuxuan/liuxuan/CatRes-GraphPLM/Dataset/raw_dataset \
  --out-root /home/liuxuan/liuxuan/CatRes-GraphPLM/Dataset/raw_dataset \
  --model-path /home/liuxuan/liuxuan/models/prot_t5_xl_uniref50 \
  --device cuda \
  --datasets training_data EF_fold EF_superfamily HA_superfamily NN PC \
  --overwrite
```

## 5. 服务器/GPU：ESM2

生成：

- `esm2_raw/*.npy`

```bash
cd /home/liuxuan/liuxuan/CatRes-GraphPLM
python3 Data_processed/extract_esm2_features.py \
  --dataset-root /home/liuxuan/liuxuan/CatRes-GraphPLM/Dataset/raw_dataset \
  --out-root /home/liuxuan/liuxuan/CatRes-GraphPLM/Dataset/raw_dataset \
  --model-path /home/liuxuan/liuxuan/models/esm2_t33_650M_UR50D \
  --device cuda \
  --datasets training_data EF_fold EF_superfamily HA_superfamily NN PC \
  --overwrite
```

## 6. 服务器/GPU：SaProt

依赖 `PDB/SavechainPDB/*.pdb` 和 Foldseek。生成：

- `saprot_raw/*.npy`

```bash
cd /home/liuxuan/liuxuan/CatRes-GraphPLM
python3 Data_processed/extract_saprot_features.py \
  --dataset-root /home/liuxuan/liuxuan/CatRes-GraphPLM/Dataset/raw_dataset \
  --out-root /home/liuxuan/liuxuan/CatRes-GraphPLM/Dataset/raw_dataset \
  --model-path /home/liuxuan/liuxuan/models/SaProt_650M_PDB \
  --foldseek-bin /home/liuxuan/liuxuan/models/foldseek-prebuilt/bin/foldseek \
  --foldseek-cache-root /home/liuxuan/liuxuan/CatRes-GraphPLM/Data_processed/saprot_3di_cache \
  --device cuda \
  --datasets training_data EF_fold EF_superfamily HA_superfamily NN PC \
  --allow-unknown-structure \
  --overwrite
```

## 7. 完整性审核

```bash
cd /home/liuxuan/liuxuan/CatRes-GraphPLM
python3 Data_processed/audit_feature_completeness.py \
  --dataset-root /home/liuxuan/liuxuan/CatRes-GraphPLM/Dataset/raw_dataset \
  --datasets training_data EF_fold EF_superfamily HA_superfamily NN PC
```

## 8. CD-HIT 40% 训练集去相似

该步骤保持五个测试集不变，仅删除 `training_data` 中与任一测试集序列相似性大于等于 40% 的训练序列。

输出目录：

```text
/home/liuxuan/liuxuan/CatRes-GraphPLM/Dataset/CD-HIT_dataset
```

一键运行：

```bash
cd /home/liuxuan/liuxuan/CatRes-GraphPLM
nohup bash Data_processed/run_cd_hit_40.sh > cd_hit_40.nohup.log 2>&1 &
```

查看日志：

```bash
tail -f /home/liuxuan/liuxuan/CatRes-GraphPLM/cd_hit_40.nohup.log
```

如果 `cd-hit-2d` 不在环境变量中，可以指定路径：

```bash
CD_HIT_BIN=/path/to/cd-hit-2d nohup bash Data_processed/run_cd_hit_40.sh > cd_hit_40.nohup.log 2>&1 &
```

关键输出：

```text
Dataset/CD-HIT_dataset/training_data/training_id_withEC.txt
Dataset/CD-HIT_dataset/training_data/training_label.txt
Dataset/CD-HIT_dataset/training_data/training_PDB2EC1.npy
Dataset/CD-HIT_dataset/cdhit_work/all_test_reference.fasta
Dataset/CD-HIT_dataset/cdhit_work/training_candidates.fasta
Dataset/CD-HIT_dataset/cdhit_work/training_filtered_lt40_to_tests.fasta
Dataset/CD-HIT_dataset/cdhit_work/removed_train_ge40_to_tests.tsv
Dataset/CD-HIT_dataset/cdhit_work/cdhit_filter_summary.json
```
