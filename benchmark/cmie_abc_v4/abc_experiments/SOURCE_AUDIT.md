# SOURCE AUDIT

审计日期：2026-11-25（Asia/Shanghai）。

## 源码身份

- `verify_repack.py`：150 个交付文件的大小和 SHA256 全部通过。
- Phase B 三个文件与 `CMI_E_reproducible` 参考包逐字节一致。
- 参考例以 seed 7131001、399 permutations、0.65/0.80 双尺度实际复跑；
  `verify_results.py` 对 23 个 CSV 逐列验证通过，浮点容差 rtol=1e-9、
  atol=1e-11，正式调用数仍为 0。
- Phase D v3 实际从 Phase C v6 导入
  `refine_event as structural_transition_refine`，并依赖 Phase C v1 的辅助函数。
- `generate_cmie_datasets_v1.py` 未在交付包中找到。本实验使用按协议独立编写的
  `NEW_GENERATOR_FROM_PROTOCOL_20261125_V4`；不声称复现历史生成器。

## 环境审计

- 既有 `cascat` Conda 环境因 Torch `c10.dll` 初始化失败不可用。
- Anaconda base 存在 NumPy 2.x 与旧 PyArrow/NumExpr/Bottleneck ABI 冲突。
- 正式环境为交付根目录 `.venv_abc`（Python 3.12.1），冻结依赖见
  `environment_freeze.txt`；正式 Phase B 的六个 requirements 使用精确版本。

## 输入契约

- Phase B：非负原始计数 h5ad；空间坐标与 cell type；完整 cell→metacell
  映射；冻结 T0 root/unit/membership/pseudotime/branch；预定义 program catalog。
- Phase C/D：额外提供 T0 edge、candidate edge、root node、state/branch
  composition、metacell h5ad、TRUE_EVENTS、TRUE_SPATIAL_CONTACTS、T0/T1 truth edges。
- 真值文件只由评分和 Oracle 对照使用；Full Phase B/D 不读取关系 beta、真分支
  或真实父边进行选择。

## Pilot 记录

- A：24 case，39 permutations；全部执行成功。中强效应多数检出，弱效应含漏检；
  null FPR 为 0，未为制造差异而调参。
- B：18 case，39 permutations；primary 真关系全部检出，contact-only 全拒绝；
  Full 阻断环境伪 collision，no-env 全误报；真实 signature 含漏检并保留。
- C：生成器 V1–V3 暴露分支标签、树合法性和候选范围问题，数据与结果分别归档；
  V4 通过完整接口与结构验收。Full 有正确修复也有成本 abstention；Oracle 仍可因
  结构证据门控 abstain，作为不利结果保留。

## 版本边界

这些实验验证交付的历史冻结 Phase B 和真实 Phase C/D 调用链，不将其自动解释为
未提供的 v70 完整工程。既有 240/80、1,170 signed-LR 结果未重跑或混入。

