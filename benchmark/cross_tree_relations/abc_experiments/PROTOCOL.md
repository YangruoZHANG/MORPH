# 冻结执行协议

## Experiment A

- 正式规模：4 环境情景 × 3 效应等级 × 2 符号配置 × 10 重复 = 240 case。
- 每个 case 含一个 promotion、一个 inhibition 和四个有向 null。
- 配对 arm：`full` 与 `no_env`；同 case、尺度和算法随机种子一致。
- 唯一差异：`no_env` 增加正式实现原生的
  `--disable-environment-programs`。

## Experiment B

- 正式规模：6 情景 × 3 signature/effect 等级 × 10 重复 = 180 case。
- 情景：promotion+collision、inhibition+collision、普通 promotion、
  普通 inhibition、contact-only、environment-induced false collision。
- collision 按正式实现作为 primary relation 之后的附加 signature gate。
- 正式算法对照为 `full` 与 `no_env`；空间接近和 primary-only 为预定义
  参考读出，不代替正式检测器。

## Experiment C

- 正式规模：6 情景 × 30 重复 = 180 case。
- 使用真实树、受控 T0 错误树、候选图、关系真值和状态/分支组成。
- `full` 调用 Phase B 双尺度结果后再调用正式 Phase D v3；`oracle` 调用
  Phase C v6 的真实 `refine_event()`；`local_cost_only` 仅为无关系成本对照。
- C5 的 inhibition/collision 各 15 例；正式算子的禁用门控必须原样保留。

## 共同冻结项

- Phase B permutations=399，q=0.15，effect=0.10，raw effect=0.15，
  minimum OOF gain=-0.10，conjunctive primary gate，event-local competition。
- 双尺度 contact support=0.65/0.80；两尺度使用相同 case seed。
- Phase D gamma=0.35；Phase C 报告 gamma=0.35 主结果并保留全部 gamma。
- 独立数据集是 bootstrap 和置信区间的重采样单位，5000 次配对 bootstrap。
- 所有输出、失败、abstention、负结果和日志保留，不以结果筛选 case。

