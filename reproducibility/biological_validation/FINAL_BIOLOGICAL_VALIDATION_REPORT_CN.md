# MORPH 生物学验证最终交付（2026-11-26）

## 结论与冻结边界

六组完整状态重拟合和全部25,704行功能评分已完成；四个方法名称对应三种真实排序。可冻结为“有明确边界的生物学解释与条件排序比较”，不能冻结为“全面优于基线的真实谱系准确率”。未修改既有论文、冻结算法、根、树边或历史结果；本轮不上传 GitHub。14基因排除是实际重新构图/拟合，不是删除评价表行。

## 新比较的真实结果

| cohort | method | n_states | rho | partial_rho | partial_low | partial_high |
| --- | --- | --- | --- | --- | --- | --- |
| R0-b0 | MORPH | 2590 | 0.396807 | 0.388124 | 0.327484 | 0.436939 |
| R0-b0 | CellRank-on-DPT | 2590 | 0.415138 | 0.365257 | 0.298557 | 0.417899 |
| R0-b0 | PAGA+DPT | 2590 | 0.415138 | 0.365257 | 0.298557 | 0.417899 |
| R0-b0 | Palantir | 2590 | 0.440577 | 0.393598 | 0.324971 | 0.436011 |
| R1-b0 | MORPH | 428 | 0.381444 | 0.371097 | 0.280706 | 0.464024 |
| R1-b0 | CellRank-on-DPT | 428 | 0.574835 | 0.571129 | 0.482475 | 0.649328 |
| R1-b0 | PAGA+DPT | 428 | 0.574835 | 0.571129 | 0.482475 | 0.649328 |
| R1-b0 | Palantir | 428 | 0.525404 | 0.531704 | 0.449183 | 0.609032 |
| R2-b0 | MORPH | 8258 | 0.216387 | 0.145782 | 0.0866617 | 0.209046 |
| R2-b0 | CellRank-on-DPT | 8258 | 0.224033 | 0.0398165 | -0.0252995 | 0.108864 |
| R2-b0 | PAGA+DPT | 8258 | 0.224033 | 0.0398165 | -0.0252995 | 0.108864 |
| R2-b0 | Palantir | 8258 | 0.109624 | 0.095071 | 0.0136203 | 0.170126 |

500 μm 空间区块为预定主显示尺度，250/750 μm 全部保留。R1 排除基因后 MORPH 明显低于 DPT 和 Palantir；R0 无明确调整后优势。R2 相对 DPT 的调整后差异为0.105966，区间[0.040903,0.160732]；相对 Palantir 为0.050711，区间跨零。其绝对调整后ρ仅0.145782，且 MORPH 额外使用空间/临床阶段信息。不能选择性只写 R2。CellRank 两个 R2 条件的 GPCCA 终点层180秒超时，排序与转移核可用，不能称完整终点推断成功。两个 DPT 方法完全共享排序。设计A完成，完整发现设计B未开展。

## 固定森林的生物学结果

R0/R1/R2分别2599/439/8298状态；原固定程序ρ与调整后ρ见下表，和新拟合分开保存。

| cohort | n_states | rho_unadjusted | rho_partial_frozen_order | covariates | gene_disjoint_refit | status |
| --- | --- | --- | --- | --- | --- | --- |
| R0-b0 | 2599 | 0.43433 | 0.442175 | non-target nuclear depth;nucleus area;state mass;x;y | False | EXPLORATORY_WITHIN_SECTION_NO_INDEPENDENT_P_VALUE |
| R1-b0 | 439 | 0.452535 | 0.469837 | non-target nuclear depth;nucleus area;state mass;x;y | False | EXPLORATORY_WITHIN_SECTION_NO_INDEPENDENT_P_VALUE |
| R2-b0 | 8298 | 0.375923 | 0.345228 | non-target nuclear depth;nucleus area;state mass;x;y | False | EXPLORATORY_WITHIN_SECTION_NO_INDEPENDENT_P_VALUE |

R1外部固定面板两套端点参考均6/6，跨基因ρ分别0.314286/0.485714，配对来源仅2/3。GSE194123旧5/5、ρ0.8是别名未修正结果，保留但不当独立实验。GSE242330八个分数从实际48行counts/全测量基因深度复算，两个profile严格上升；4阶段精确双侧p=0.083333，不是显著时间准确率。12/12去一基因稳定性属于response敏感性，不是重新拟合。背景匹配仅58/10000通过，探索性1/59。重要：GSE219011和GSE242330同属PMID38643512，不能称三项独立研究。

R0组织匹配后仍2/4、ρ=-0.4，CAF识别AUROC0.560311[0.508234,0.609994]，没有证据说明组织匹配挽救方向一致性。该分类分数不使用MORPH排序。R2四套临床对比2/4、1/4、2/4、1/4；真正tau端点1/4、0/4、1/4、0/4，均保留。ER+/HER2+/PR−已核验，PAM50未核验，不能挑LumB。20患者24489癌上皮仅无序功能表达参考。GSE195861缺可连接原作者恶性barcode标签，NOT_RUN。

R0/R2提取24/72个结构分支，21/56可检验，9/21及18/56存在校正后功能差异；是内部结构解释，不是真实谱系。MMP1/MMP2/SQLE峰值区间跨零。R2测量Adipogenesis与p53的中间竞争性效应见下表，不能外推完整通路激活。

| term | n_measured_genes | n_paired_blocks | competitive_effect | q_global |
| --- | --- | --- | --- | --- |
| Hallmark_2020::Adipogenesis | 7 | 97 | 0.0481959 | 0.0321781 |
| Hallmark_2020::p53 Pathway | 6 | 97 | 0.079686 | 0.016081 |

## 证据与投稿安排

主图候选A给固定轨迹、完整参考计数及B-cell阶段；B给分支/中间功能及不确定性；C给三轨迹全部受控比较及不利结果。主文建议A+C，B可作补充或第三候选，避免主文强调未外部确认分支。主图提供PDF/SVG/PNG和300dpi RGB TIFF；8pt主体、9pt标题，尺寸7.5英寸、符合当前PLOS宽度/高度上限。最终排入论文时仍须按整篇稿件统一图号和引用。补充保留全部313基因、43程序、全尺度差异、别名审计、全部阴性/NA结果。历史figure仅作来源，不自动视为最终选图。

每项核心分数都有18字段证据链、真实原始计数例子与代码函数；master表逐项给源CSV行列，完整表另列索引。独立外部方向参照、内部统计、探索比较及不支持结论在claim矩阵分开。冻结果不代表所有潜在问题已解决：单组织切片、无独立R0/R2真实时间或谱系、作者表达标签非完全独立、PAM50和恶性barcode缺失、无完整拓扑扰动ensemble、信息模态不同、R2终点层超时。不得写99%生物学准确率、真实DCIS-to-IDC谱系重建或全面优势。

## 文件与复现

详见README.md、RUN_COMMANDS.md、FINAL_REPRODUCIBILITY_REPORT.md及FINAL_FILE_HASHES.sha256。论文六类英文片段同时提供TeX和Markdown，未修改原manuscript。压缩包是当前目录/MORPH_Final_Biological_Validation.zip。大型原始GEO/Xenium矩阵不重复打包，来源/哈希和必要统计输入随包；六组拟合必要的原始成员计数已精简打包。历史版本名只在不可改写的算法依赖和来源记录中保留，公开论文名称为MORPH。

最终验收：126/126项新交付检查及73/73项独立目录数值重放通过，944份受保护文件未改变。三张主图最终>=8pt并完成TIFF像素核验。源码冻结边界：首次拟合前锁定了协议与5个核心导入源码哈希，但未单独记录初次执行driver的完整哈希；最终driver与技术修复均随包，不追认完整预注册。TeX未编译。详见FINAL_REPRODUCIBILITY_REPORT.md。
