# MORPH 投稿复现材料

我们提供确认用于投稿分析的建树代码、数据、结果表和图源。所有分析沿用固定输入和已保存的结果。解压后先阅读[运行说明](REPRODUCE.md)，可从[结果索引](RESULTS_INDEX.csv)定位相应文件。

| 内容 | 核对入口 |
| --- | --- |
| 乳腺冻结森林 | `FOREST_DATA_INDEX.csv`。18 个区域–身份组合、WholeCell 和 Nuclear 两个计数视图、36 套森林。胞体视图的 R0、R1、R2 展示轨迹分别含 2,599、439、8,298 个状态。 |
| 功能程序检验与绘图 | `SUBMISSION_FINAL/` 和 `outputs/`。保存完整 2,448 行基因排除检验、七数据集补充导出和 Figure 1 图源。 |
| 生物学验证 | `biological_validation/`。提供外部参考、四方法比较、逐基因及逐状态结果、程序定义和可运行的数值复核。 |
| R1 专项稳健性 | `outputs/biological_reference_validation_20261121/r1_gene_disjoint_robustness/`。含六基因排除、空间分块、共同有效状态及 8 个分子稀释种子。 |
| 跨树关系 | 描述性接触重算位于 `SUBMISSION_FINAL/modules/MAIN_CrossTree_Contact_Reproducible/`。480 例条件秩校准位于 `outputs/cross_tree_relation_followup_20261124/`。600 组环境消融、碰撞特征及局部修正在 `relation_simulations/`。 |
| 给定根模拟依据 | `deliverables/MORPH_Figure3_v70_240_20261125/`。保存 240 组配对、80 组共享状态和另行归档的 630 细胞示例。 |

我们保留实际失败、负结果与缺失项。两条乳腺接触属于描述性结果。组织正式 CMI-E 检验、GSE195861 恶性条码标签不足的评估，以及部分早期逐状态中间结果的可用性均在英文 README 及运行说明中列明。根位置作为已给定输入使用。各试验的分母、种子和版本按原实验保留。

完整压缩包提供现存的原始输入和逐实例资料。GitHub 目录提供复现代码、处理后输入、统计结果与数据来源索引。两处均可以使用随附的 SHA-256 文件清单核验材料。
