# Without gated fusion

该消融实验保留 ProtT5 + ESM-2 PLM 分支和 contact-map GCN 结构分支，但删除 sigmoid gated fusion，改为 concat 后线性投影融合。

服务器运行：

```bash
cd /home/liuxuan/liuxuan/CatRes-GraphPLM/Ablation_study_alldatasets/without_gated_fusion
nohup bash run_ablation.sh all > logs/without_gated_fusion.nohup.log 2>&1 &
tail -f logs/without_gated_fusion.nohup.log
```
