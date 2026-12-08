# Local graph only

该消融实验只使用局部结构图分支：atom features + residue descriptors 作为节点特征，通过 contact-map GCN x3 学习结构邻域表示，不使用 ProtT5/ESM-2 PLM 分支。

服务器运行：

```bash
cd /home/liuxuan/liuxuan/CatRes-GraphPLM/Ablation_study_alldatasets/local_graph_only
nohup bash run_ablation.sh all > logs/local_graph_only.nohup.log 2>&1 &
tail -f logs/local_graph_only.nohup.log
```
