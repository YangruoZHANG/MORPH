# MORPH 跨轨迹关系 A/B/C 专项实验报告

日期：2026-11-25｜正式规模：A=240、B=180、C=180｜正式失败：0

## 1. 执行与复现边界

本次实际复跑了交付包中的冻结 CMI-E/Phase B，并通过 Phase D v3 的真实调用
入口使用 Phase C v6 `refine_event()`。原交付 150 个文件的大小和 SHA256 全部
通过；乳腺参考例以 seed 7131001、399 次置换实际复跑，23 个 CSV 逐列验证
通过（rtol=1e-9、atol=1e-11）。

历史 `generate_cmie_datasets_v1.py` 未找到，因此按协议独立建立
`NEW_GENERATOR_FROM_PROTOCOL_20261125_V4`。这批结果是对冻结算法的新模拟验证，
不是旧生成器复现，也不自动代表未提供的 v70 完整工程。既有 240/80、1,170
signed-LR 结果没有重跑或混入。

正式环境为 Python 3.12.1 隔离环境；Phase B 的 numpy/scipy/pandas/anndata/
scikit-learn/h5py 均使用交付 requirements 精确版本。正式协议、源码哈希、参数、
种子和评价规则见 `PROTOCOL_LOCK.json`。

## 2. Experiment A：环境程序消融

设计为 4 种环境情景 × 3 效应等级 × 2 个正负关系分配 × 10 重复，共 240
case。每例含一个 promotion、一个 inhibition 和四个有向 null。Full 与 no-env
只在正式实现的 `--disable-environment-programs` 开关上不同。

跨效应等级的逐 case 均值如下：

| 环境情景 | Arm | Promotion Recall | Inhibition Recall | F1 | FPR | Wrong-sign Rate |
|---|---:|---:|---:|---:|---:|---:|
| clean | Full | 0.867 | 0.800 | 0.918 | 0.000 | 0.000 |
| clean | no-env | 0.883 | 0.783 | 0.918 | 0.000 | 0.000 |
| measured | Full | 0.633 | 0.600 | 0.935 | 0.000 | 0.000 |
| measured | no-env | 0.500 | 0.550 | 0.877 | 0.004 | 0.000 |
| noisy | Full | 0.667 | 0.600 | 0.862 | 0.008 | 0.000 |
| noisy | no-env | 0.633 | 0.583 | 0.879 | 0.008 | 0.000 |
| omitted | Full | 0.450 | 0.467 | 0.896 | 0.004 | 0.000 |
| omitted | no-env | 0.450 | 0.417 | 0.892 | 0.000 | 0.000 |

在预定的 measured、中等效应层，Full 相对 no-env 的配对差为：promotion recall
+0.300（95% bootstrap CI 0.050–0.550），inhibition recall +0.150（0.000–0.300），
F1 +0.095（0.024–0.167；有效配对 n=14）。该层 FPR 差为 0。clean 场景两 arm
基本一致，符合无混杂时环境调整不应制造明显增益的预期。带噪 proxy 的收益不稳定，
遗漏环境变量时两者均明显漏检；Full 也未消除所有 FPR。这些负面结果均保留。

结论：准确测量的环境程序能在本设计中提高主要关系召回与 F1，但收益依赖 proxy
质量和混杂是否被观测；不能将环境调整描述为在所有情景下单调改善。

## 3. Experiment B：Collision signature 与定位

设计为六类场景 × 三档强度 × 10 重复，共 180 case。正式评分分开处理主要关系、
条件 signature、端到端 collision 和定位；主要关系漏检没有从 collision 分母删除。

Full 的主要结果：

| 场景 | Primary Recall | Collision Recall | 条件 Signature Recall | Collision FPR | Branch Accuracy |
|---|---:|---:|---:|---:|---:|
| promotion+collision | 0.833 | 0.233 | 0.280 | NA | 1.000 |
| inhibition+collision | 1.000 | 0.167 | 0.167 | NA | 1.000 |
| ordinary promotion | 0.833 | NA | NA | 0.000 | 1.000 |
| ordinary inhibition | 1.000 | NA | NA | 0.000 | 1.000 |
| contact-only | NA | NA | NA | 0.000 | NA |
| environment false collision | NA | NA | NA | 0.000 | NA |

关闭环境程序后，真实 collision recall 上升到 promotion 0.633、inhibition 0.767，
但环境诱导虚假 collision 的 FPR 同时上升到 0.833；Full 在该场景的 FPR 为 0。
这说明附加 signature 确实在主要关系 gate 后运行，并且环境调整明显提高了特异性，
代价是较低的 signature 灵敏度。Full 对真实 collision 的 collision precision 为 1.0，
但召回较低，不能把结果写成“高灵敏度 collision 检测”。

正式调用被检出时受影响分支准确率为 1.0。候选级事件细胞 F1 约 0.33；该字段来自
正式定位证据，即使最终关系 abstain 也可能存在候选定位，因此不应与“正式事件细胞
调用的条件 F1”混写。

## 4. Experiment C：关系引导局部拓扑修正

设计为六类情景 × 30 重复，共 180 case。比较 Baseline、Local-cost-only、Full
MORPH 和 Oracle-relation。Full 使用正式 Phase B 共识后调用 Phase D；Oracle 只给
真实关系/分支，不给真实父边；四者使用同一候选范围和结构约束。

在可恢复错误中：

| 场景 | 方法 | Edge F1 | Correction Recall | Swap Precision | Pseudotime Spearman |
|---|---|---:|---:|---:|---:|
| recoverable | Baseline | 0.955 | 0.000 | NA | 0.982 |
| recoverable | Local-cost-only | 1.000 | 1.000 | 1.000 | 1.000 |
| recoverable | Full MORPH | 0.982 | 0.600 | 1.000 | 0.993 |
| recoverable | Oracle-relation | 0.970 | 0.333 | 1.000 | 0.988 |
| ambiguous | Baseline | 0.955 | 0.000 | NA | 0.982 |
| ambiguous | Local-cost-only | 0.962 | 0.233 | 0.778 | 0.987 |
| ambiguous | Full MORPH | 0.979 | 0.533 | 1.000 | 0.992 |
| ambiguous | Oracle-relation | 0.962 | 0.167 | 1.000 | 0.985 |

Full MORPH 的已接受换边没有错误换边（两个可修复层的 swap precision 均为 1.0），
但由于安全门控 abstain，correction recall 只有 0.600/0.533。Oracle-relation 反而
更保守（0.333/0.167），说明关系真值本身不足以绕过 transition/cost 安全门控；Oracle
不是父边 oracle，不能被解释成理论上界。

Full MORPH 在正确树、无关系、关系不合格和无合法候选边四类场景的 False
Modification Rate 均为 0。Local-cost-only 分别为 0.233、1.000、1.000、0.300，
显示纯局部成本能修正更多显性错误，但会在不应修改时频繁改树。所有方法、所有情景的
connected/acyclic/candidate-legal 综合结构完整性均为 1.0。Branch ARI 在本受控
设计中恒为 1.0，原因是单次局部父边错误没有改变粗粒度分支簇；它在本实验中的判别力
低于 Edge F1 和伪时间相关。

## 5. 总体解释与局限

1. A 支持“准确环境 proxy 有助于关系识别”，但 noisy/omitted 场景收益有限。
2. B 支持 collision 是主要关系之后的附加 signature，而不是互斥三分类；环境调整
   显著抑制伪 collision，但真实 signature recall 偏低。
3. C 支持关系门控可降低错误修改：Full 的 swap precision 和 abstention 特异性高，
   但 correction recall 中等。Local-cost-only 的高修复率伴随明显 false modification。
4. 所有结果来自新协议生成器和历史冻结代码；需要在最终论文中明确版本边界，避免与
   1,170 组 signed-LR 或 v70 主图结果混为同一算法批次。
5. A 的 FPR 很低且多层为零，B 的候选级细胞定位 F1 较低，C 的 Branch ARI 饱和；
   这些限制应与正结果同时报告。

## 6. 交付索引

- 逐例、汇总、区间：`results/<A|B|C>/formal/summary/`
- 图：`results/<A|B|C>/formal/summary/figures/`
- 原始算法输出与日志：`results/<A|B|C>/formal/<case_id>/`
- 真值和输入：`data/<A|B|C>/formal/<case_id>/`
- 协议与哈希：`PROTOCOL.md`、`PROTOCOL_LOCK.json`、`SOURCE_AUDIT.md`
- 复现命令：`REPRODUCE_CN.md`

