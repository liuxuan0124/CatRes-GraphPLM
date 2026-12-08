# ProtT5 only

该消融实验只使用 ProtT5 residue embedding 进行残基级分类，不使用 ESM-2 特征，也不使用 contact-map GCN 结构分支。

服务器运行：

```bash
cd /home/liuxuan/liuxuan/CatRes-GraphPLM/Ablation_study_alldatasets/prot5_only
nohup bash run_ablation.sh all > logs/prot5_only.nohup.log 2>&1 &
tail -f logs/prot5_only.nohup.log
```
