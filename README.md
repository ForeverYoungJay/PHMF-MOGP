# PHMF-MOGP 方法与结果配图

基于 PHMF-MOGP v1 已完成的五折嵌套交叉验证。图内使用英文，提供适合预览的 300 DPI PNG 和可缩放的矢量 PDF。

## 图 1 · 两阶段模型与验证流程

![PHMF-MOGP 两阶段模型与验证流程](figures/01_method.png)

阶段 1 根据激光粉末床熔融（LPBF）的工艺和材料特征预测孔隙形貌。阶段 2 使用实测孔隙形貌训练，并预测屈服强度、抗拉强度和断裂伸长率。直接路径在测试时输入实测形貌，端到端路径将每个外层测试折的 500 个阶段 1 联合后验样本传入阶段 2。外层和内层均按独立工艺条件分组，分别用于测试和选择模型。LMC 指线性共区域化模型，NPR 指非圆形孔隙面积占比。阶段 1 的文献相对密度以孔隙率形式纳入建模。

[矢量 PDF](figures/01_method.pdf)

## 图 2 · 未见工艺条件上的机械性能预测

![机械性能预测的残差 MAE 和 NLPD 对比](figures/02_prediction_performance.png)

评估尺度为按外层训练折拟合的域标准化残差，域由合金、热处理和加载方向定义。左图显示五个外层折的 MAE 均值 ± 1 个标准差。直接路径在三个指标上的平均 MAE 最低，端到端路径的平均 MAE 均低于域均值基线。右图显示相对域均值基线的负对数预测密度（NLPD）改善量，端到端对断裂伸长率的改善量为 −0.004。

[矢量 PDF](figures/02_prediction_performance.pdf)

## 图 3 · 形貌输入与低保真数据迁移诊断

![孔隙形貌替换与 Dataset D 迁移诊断](figures/03_morphology_diagnostics.png)

左图在合并的折外（OOF）样本上计算直接路径 MAE 改善的保留比例。联合替换实测孔隙率和形状后，分别保留约 97%（YS，屈服强度）、96%（UTS，抗拉强度）和 86%（TE，断裂伸长率）的改善。替换结果取决于已训练的阶段 2 模型。右图使用验证和测试样本一致的嵌套消融，比较有无辅助训练数据 Dataset D。点表示无 D 的 MAE 减去有 D 的 MAE，横线为按工艺条件重采样的 95% bootstrap 区间。B、C 两个数据集的 XCT 孔隙率和 D95 区间均跨越零。

[矢量 PDF](figures/03_morphology_diagnostics.pdf)

## 复现配图

```bash
python -m pip install matplotlib==3.11.2
python figures/plot_figures.py
```

[绘图脚本](figures/plot_figures.py)读取仓库内的汇总文件。文件来自以下 PHMF-MOGP v1 实验产物。

| 配图 | 上游文件 |
| --- | --- |
| 图 1 | `configs/phmf_cv_v1.json` |
| 图 2 | `results/phmf_cv_v1/stage2_model_comparison.csv` |
| 图 3a | `results/phmf_cv_v1/stage1_bottleneck_diagnostics/scenario_metrics_pooled.csv` |
| 图 3b | `results/stage1_low_fidelity_matched_nested_v1/transfer_diagnostics/path_relevant_xct_transfer_summary.csv` |
