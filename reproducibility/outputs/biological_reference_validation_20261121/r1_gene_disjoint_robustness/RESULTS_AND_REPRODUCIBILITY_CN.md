# R1 B-cell 分泌程序恢复与技术鲁棒性

## 结论

可以在主文报告这块 Xenium breast 切片的固定输入四方法结果。排除全部六个分泌基因后，四种方法在两种计数视图中均恢复了正向分泌程序关联。MORPH 在两种视图中的效应点估计均低于三个基线。Whole-cell 的 shared DPT 与 nuclear 的 Palantir 分别有最高点估计。两种 DPT 流程在此比较中产生完全相同的排序，合计为一个独立排序。分块重采样以同一切片的空间块为单位，因此比较可以支持单切片内的程序恢复与差异，不能估计跨患者性能或真实谱系准确率。

80% 保留的分子扰动可在补充材料报告为技术稳定性。MORPH whole-cell 排序稳定性低于各基线。Nuclear 中，MORPH 比 Palantir 的排序关联更稳定，但覆盖较低，与 shared DPT 的配对差区间包含零。不同方法的候选图语义和密度不同，候选边保留率属于技术诊断。

## 历史 MORPH 复核

历史输入以冻结 B-cell 身份核心的 465 个状态和 1,675 个原始细胞重建几何。保留 R1 区域支持与源状态可达性步骤，来自 S01370 的 63 个源细胞以一个状态输入。历史 full-data 名册分别为 439（whole-cell）和 414（nuclear）。六基因排除后，历史实际评估分别使用 438 和 412 个状态，其中 429 和 397 个属于本次 439 名册。使用历史评分函数与注册统计协议重新拟合，0.4437137877517679 和 0.5665143313348421 完全复现，六次逐基因剔除同向性也一致。两套结果中的全表达视图均表示**推断时使用的计数**。响应在两种视图中都是核内分泌基因表达。

来源是冻结目录的 SECRETORY_B 面板、HOLDOUT_07_WholeCell.json、HOLDOUT_07_Nuclear.json 及其对应构建、评分代码。历史输出与新结果见 [历史逐状态](historical_morph_replay_states.csv)、[历史复算](historical_morph_replay.csv)和[输入校验清单](input_manifest.tsv)。

## 新四方法比较

四方法都收到相同的 439 个状态、1,637 个原始成员、280 个共同推断基因和同一个起点 S01370。先排除 DERL3、MZB1、PRDM1、SLAMF7、TENT5C、TNFRSF17 以及冻结的 27 个身份先验基因，再计算 raw-cell Pearson residual、PCA15、状态内 PC 均值和各方法候选图。此处用冻结 v70 的代价、空间核与 multipath 求解器在固定 R1 名册上根条件拟合。它和历史全 B-cell 支持推断的范围不同。状态内分泌分数、非目标核内深度、核面积、状态原始成员数和组织代表坐标均由相同的冻结材料构造，并提供给所有评分器。

| 推断计数 | 四方法共同评估 | MORPH | CellRank-on-DPT | PAGA+DPT | Palantir |
| --- | ---: | ---: | ---: | ---: | ---: |
| Whole-cell | 429 | 0.442 | 0.553 | 0.553 | 0.522 |
| Nuclear | 384 | 0.578 | 0.599 | 0.599 | 0.665 |

MORPH unthinned 可达性为 429/439 和 384/439。其余三个流程在两种视图均覆盖 439/439。两种视图的共同评估分母不同，不用两行数值直接估计计数视图变化的因果效应。三个非 Palantir 输出在各次重拟合中都以 S01370 为最早输出状态。Palantir 明确接收同一个起始状态，其未扰动结果里该状态的原生名次为 whole-cell 第 4 与 nuclear 第 8。扰动中原生名次为第 1–12，完整记录在 [根方向审计](root_orientation_audit.csv)。

同一视图的点估计来自共同状态的秩残差。250、500、750 μm 只改变空间重采样块定义。Whole-cell 对应 215、114、68 个块，nuclear 对应 192、105、64 个块。每次按块进行 9,999 次双侧符号翻转，报告 1,999 次空间块 bootstrap 的描述性 95% 区间。完整程序家族 24 项 BY 校正 q 均为约 0.000378。所有方法和视图均为 6/6 LOO 同向，逐单基因效应均为正。LOO 时推断仍排除全部六基因，只改变响应平均的组成。单基因、LOO 在独立敏感性家族中校正。

| 视图 | MORPH 减去 | Δρ | 500 μm 描述性 95% 配对区间 |
| --- | --- | ---: | --- |
| Whole-cell | shared DPT | −0.110 | [−0.177, −0.051] |
| Whole-cell | Palantir | −0.080 | [−0.145, −0.015] |
| Nuclear | shared DPT | −0.021 | [−0.077, +0.035] |
| Nuclear | Palantir | −0.087 | [−0.155, −0.021] |

三个尺度都呈现相同的区间过零模式。配对差区间是描述性估计，未用它们作多重假设检验。完整结果见 [分块表](four_method_partial_spearman.csv)、[配对差表](paired_method_differences.csv)、[逐基因及 LOO](per_gene_and_leave_one_out.csv)和[逐状态结果](unthinned_state_results.csv)。

## 80% 分子保留

每个视图使用八个锁定种子对每个原始细胞×推断基因的计数作 Binomial(count, .8) 抽样。一个视图和种子的实际扰动矩阵被四方法共用。保留率指每个分子保留的概率，逐次实现值见逐种子结果。Whole-cell 和 nuclear 由 SeedSequence([seed, view_index]) 提供分离流。全部 18 个视图×扰动组的排名和原生算法层均有输出。基线为同方法未扰动的新排除基因重拟合。排名比较用该种子与未扰动均被四方法覆盖的状态，whole-cell 交集 408–422，nuclear 361–375。另保存各方法自身交集上的结果。

| 计数 | 方法 | 八种子平均 Spearman | 空间及技术协变量调整后 | 平均扰动覆盖率 | 候选边 Jaccard |
| --- | --- | ---: | ---: | ---: | ---: |
| Whole-cell | MORPH | 0.919 | 0.877 | 96.3% | 0.400 |
| Whole-cell | shared DPT | 0.973 | 0.964 | 100% | 0.516 |
| Whole-cell | Palantir | 0.969 | 0.958 | 100% | 0.516 |
| Nuclear | MORPH | 0.868 | 0.836 | 89.8% | 0.290 |
| Nuclear | shared DPT | 0.880 | 0.843 | 100% | 0.381 |
| Nuclear | Palantir | 0.829 | 0.791 | 100% | 0.381 |

Nuclear 校正后，MORPH 减 Palantir 的八种子平均 Δρ 为 +0.044，描述性种子 bootstrap 区间 [+0.020, +0.069]。相对 shared DPT 为 −0.007 [−0.034, +0.022]。Whole-cell 分别为 −0.080 [−0.099, −0.064] 和 −0.087 [−0.105, −0.071]。各图用自己的未扰动候选边作比较。Palantir 的扩散核与 DPT 图在 18 个组的无向非零边端点集合完全相同，因此这部分候选边稳定性重合。PAGA 抽象、GPCCA 终点和 Palantir 命运概率另存于 fits；它们不承担本次排序生物关联的打分。见 [候选边支持审计](native_graph_support_audit.csv)。

[逐种子](thinning_each_seed.csv) · [技术区间](thinning_summary.csv) · [配对技术差](thinning_paired_differences.csv) · [逐状态扰动输出](thinned_state_results.csv) · [方法覆盖](refit_coverage.csv) · [所有运行状态](fit_status.csv)

## 复现

从项目根目录，使用 runtime.json 记录的 Python 3.13.9 和 requirements.txt 中的库版本。脚本引用已存在的冻结源码、原始计数、核内计数和状态输入。正式核验不依赖 GEO 数据。精确输入及代码路径和校验值见 input_manifest.tsv。

~~~powershell
$d = "outputs/biological_reference_validation_20261121/r1_gene_disjoint_robustness"
$env:PYTHONDONTWRITEBYTECODE = "1"
python "$d/refit.py"
python "$d/score.py"
python "$d/verify.py"
~~~

refit.py 支持 `--mode historical`、`--mode full` 和 `--mode thinning`。已有锁定参数的组通过 COMPLETE.json 继续运行。再次从头运行拟合时请使用独立工作副本；保留本目录的结果与原始快照。锁定 SHA-256 见 LOCKED_PROTOCOL.sha256。最终核验覆盖 18 个拟合组、72 个方法排序、24 个完整程序检验、288 个单基因/LOO 检验和 64 个方法×视图×扰动种子结果。初次技术执行中两视图复用了种子的 RNG 流。对照锁定协议后，在查看比较结果前改为独立的视图随机流，并重新执行所有技术拟合。随机种子清单、保留概率和统计规则不变。初次运行日志与输入流记录保留。

[锁定协议](LOCKED_PROTOCOL.json) · [拟合日志](refit.log) · [最终扰动日志](refit_independent_view_streams.log) · [最终计分日志](score_final.log) · [核验日志](verification.log)
