# PAPER INTEGRATION：A/B/C 专项结果接入建议

## 建议放置位置

- Methods：新增“Environment-program ablation and cross-trajectory validation”。
- Results：在多根发现/建树模拟之后新增三个小节，避免继续扩展普通建树模拟。
- Supplement：放完整情景表、逐层 CI、gate 失败原因、全部结构检查和 pilot 审计。

## 可直接改写的 Methods 要点

所有专项实验均调用冻结的正式实现。Experiment A 在相同数据、seed、候选搜索、
统计检验、阈值和双尺度共识下，仅切换环境程序协变量。Experiment B 将 collision
定义为已支持 primary relation 后的附加 signature gate，并分别评价主要关系、
signature 与分支/细胞定位。Experiment C 使用真实 Phase B→Phase D 调用链及 Phase C
v6 `refine_event()`，每事件最多一次合法局部换边；比较 baseline、无关系 local-cost、
Full MORPH 和 relation oracle。独立 case 为 bootstrap 单位，使用 5000 次重采样。

## 可直接改写的 Results 要点

### 环境调整消融

在准确测量环境、 中等效应层，Full 相对 no-environment 的 promotion recall 提高
0.300（95% bootstrap CI 0.050–0.550），inhibition recall 提高 0.150
（0.000–0.300），F1 提高 0.095（0.024–0.167）。无混杂时两 arm 基本一致；
proxy 带噪或遗漏环境变量时增益减弱，说明环境校正依赖协变量质量。

### Collision signature

Full 的 primary recall 为 promotion+collision 0.833、inhibition+collision 1.000，
但端到端 collision recall 仅 0.233 和 0.167。关闭环境程序可提高 collision recall，
却使环境诱导虚假 collision 的 FPR 从 0 增至 0.833。这一权衡支持将 collision 作为
primary gate 后的保守附加 signature，而非平行三分类标签。

### Relation-guided refinement

Full MORPH 在 recoverable 和 ambiguous error 中的 correction recall 分别为 0.600
和 0.533，已接受换边的 precision 均为 1.000；对应 Edge F1 从 0.955 提高到
0.982 和 0.979。正确树、无关系、不合格关系和无合法候选边的 false modification
rate 均为 0。Local-cost-only 虽在 recoverable error 中达到 1.000 recall，却在上述
四类 abstention 场景产生 0.233、1.000、1.000、0.300 的错误修改率。Oracle-relation
因仍受结构证据门控约束，correction recall 低于 Full，不应写成父边上界。

## 建议主文表格

主文可放三行核心结论：

| 验证 | 核心对比 | 建议报告值 |
|---|---|---|
| A | Full vs no-env，measured/medium | ΔPromotion Recall 0.300 [0.050,0.550]；ΔF1 0.095 [0.024,0.167] |
| B | Full 环境伪 collision | FPR 0；no-env FPR 0.833 |
| C | Full recoverable/ambiguous | Correction Recall 0.600/0.533；Swap Precision 1.000/1.000；abstain FMR 0 |

## 图文件

- `results/A/formal/summary/figures/experiment_A_metrics.png`
- `results/B/formal/summary/figures/experiment_B_metrics.png`
- `results/C/formal/summary/figures/experiment_C_metrics.png`

## 必须同时披露

- 模拟生成器为本次按协议新建，不是缺失历史生成器复现。
- 评价代码对应交付的历史冻结 Phase B/C/D，不能自动等同 v70 完整工程。
- B 的真实 collision recall 偏低；C 的 Oracle-relation 不构成父边 oracle；Branch ARI
  在受控树中饱和；A noisy/omitted 的环境调整收益有限。
- 不与旧 1,170 signed-LR、240/80 建树结果合并计算 q、FPR 或总体样本量。

