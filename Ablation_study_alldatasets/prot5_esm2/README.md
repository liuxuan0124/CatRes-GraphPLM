# ProtT5 + ESM-2

该消融实验使用 ProtT5 与 ESM-2 的 residue embedding 融合表示进行残基级分类，不使用 contact-map GCN 结构分支。

服务器运行：

```bash
cd /home/liuxuan/liuxuan/CatRes-GraphPLM/Ablation_study_alldatasets/prot5_esm2
nohup bash run_ablation.sh all > logs/prot5_esm2.nohup.log 2>&1 &
tail -f logs/prot5_esm2.nohup.log
```
