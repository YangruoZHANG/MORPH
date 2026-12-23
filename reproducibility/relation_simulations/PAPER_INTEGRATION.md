# Paper integration

本研究为新独立模拟，应置于Methods的Cross-trajectory relation validation小节，并在Supplementary Methods写明生成机制、已知根/状态/分支输入、pilot分离、完整阈值和独立case重采样。不得将其标作1170 signed-LR的复算。

## Experiment A

支持讨论环境程序调整在四种可观测性条件下的影响。Results应同时引用Full/no_env的召回、FPR、NA分母及配对差，而不是只挑误报下降。建议图A置于环境调整消融小节，所有弱效应、带噪、遗漏情景进入补充表。准确测量场景的实际配对差见下表；设计建议不作为事先注册的联合成功检验。

```csv
experiment,scenario,effect,metric,comparison,mean_difference,ci_low,ci_high,n_paired_valid

A,measured,0.15,recall,full minus no_env,-0.05,-0.125,0.0,20

A,measured,0.15,fpr,full minus no_env,0.0,0.0,0.0,20

A,measured,0.35,recall,full minus no_env,0.025,0.0,0.075,20

A,measured,0.35,fpr,full minus no_env,0.0,0.0,0.0,20

A,measured,0.65,recall,full minus no_env,-0.05,-0.125,0.0,20

A,measured,0.65,fpr,full minus no_env,0.0,0.0,0.0,20

```

## Experiment B

支持对“primary之后附加signature”的实现与表现进行分层说明。图B及完整primary/signature/定位分母适合关系类型识别小节。若端到端召回弱，即使条件召回较高，也只能报告“primary检出后的signature表现”，不能声称整体collision高准确率。空间接触基线用于显示几何接近的局限。

## Experiment C

支持受控错误边与拒绝场景下的局部换边检查。图C和结构检查适合Guarded topology refinement小节，Oracle为上界参考。任何Full相对Baseline或Local-cost-only的改善都必须报告具体情景和配对区间。若没有改善，应保留负结果并限制方法性主张。

```csv
experiment,scenario,effect,metric,comparison,mean_difference,ci_low,ci_high,n_paired_valid

C,ambiguous,,edge_f1,Full Refinement minus Baseline Tree,0.0,0.0,0.0,30

C,ambiguous,,edge_f1,Full Refinement minus Local-cost-only,-0.0006043700604369,-0.0008368200836819,-0.0003719200371919,30

C,ambiguous,,edge_f1,Oracle-relation Refinement minus Full Refinement,0.0002324500232449,4.649000464899873e-05,0.0004184100418409,30

C,correct,,edge_f1,Full Refinement minus Baseline Tree,0.0,0.0,0.0,30

C,correct,,edge_f1,Full Refinement minus Local-cost-only,0.0,0.0,0.0,30

C,correct,,edge_f1,Oracle-relation Refinement minus Full Refinement,0.0,0.0,0.0,30

C,ineligible,,edge_f1,Full Refinement minus Baseline Tree,0.0,0.0,0.0,30

C,ineligible,,edge_f1,Full Refinement minus Local-cost-only,-0.0007438400743839,-0.0009762900976289,-0.0005113900511389,30

C,ineligible,,edge_f1,Oracle-relation Refinement minus Full Refinement,0.0,0.0,0.0,30

C,null_error,,edge_f1,Full Refinement minus Baseline Tree,0.0,0.0,0.0,30

C,null_error,,edge_f1,Full Refinement minus Local-cost-only,-0.0007903300790329,-0.0010227801022779,-0.0005578800557879,30

C,null_error,,edge_f1,Oracle-relation Refinement minus Full Refinement,0.0,0.0,0.0,30

C,recoverable,,edge_f1,Full Refinement minus Baseline Tree,4.649000464899873e-05,0.0,0.0001394700139469,30

C,recoverable,,edge_f1,Full Refinement minus Local-cost-only,-0.0006973500697349,-0.0009762900976289,-0.0004184100418409,30

C,recoverable,,edge_f1,Oracle-relation Refinement minus Full Refinement,0.0001859600185959,4.649000464899873e-05,0.0003719200371919,30

C,unavailable_parent,,edge_f1,Full Refinement minus Baseline Tree,0.0,0.0,0.0,30

C,unavailable_parent,,edge_f1,Full Refinement minus Local-cost-only,0.0,0.0,0.0,30

C,unavailable_parent,,edge_f1,Oracle-relation Refinement minus Full Refinement,0.0,0.0,0.0,30

```

## 仍缺乏证据的结论

- 当前乳腺两条候选接触的真实促进/抑制作用及临床独立重复。
- 从原始表达自动发现根、状态和候选图后的完整端到端关系/修复准确率。
- 未测环境下普遍消除假相关的能力。
- 与signed-LR 1170结果可互换的统计解释。
- 真实谱系、细胞迁移和干预因果效应。
- C后续修剪阶段及其他候选图/生成机制的泛化。

主文是否采用具体优势应以RESULTS_CN.md和全部原表为准，保留所有失败、不利条件和NA。


## Based on the completed results

- A. 准确环境测量、效应0.15：Full减no_env的FPR差=0.0000 [0.0000, 0.0000]，召回差=-0.0500 [-0.1250, 0.0000]。配对区间没有支持该条件的误报下降。 Full召回=0.0750；设计中的0.8召回参考只作建议，不标作事先注册的联合成功门槛。
- A. 准确环境测量、效应0.35：Full减no_env的FPR差=0.0000 [0.0000, 0.0000]，召回差=0.0250 [0.0000, 0.0750]。配对区间没有支持该条件的误报下降。 Full召回=0.2250；设计中的0.8召回参考只作建议，不标作事先注册的联合成功门槛。
- A. 准确环境测量、效应0.65：Full减no_env的FPR差=0.0000 [0.0000, 0.0000]，召回差=-0.0500 [-0.1250, 0.0000]。配对区间没有支持该条件的误报下降。 Full召回=0.3750；设计中的0.8召回参考只作建议，不标作事先注册的联合成功门槛。
- B. promotion_signature：端到端signature召回=0.4000，primary正确检出后的条件召回=0.7500，正确signature检出后的分支定位准确率=0.9167。协议未为B预先设定0.8通过门槛；应描述实际端到端表现，并列报告假阳性及逐强度结果，不能用条件召回替代整体性能。
- B. inhibition_signature：端到端signature召回=0.4000，primary正确检出后的条件召回=0.7500，正确signature检出后的分支定位准确率=1.0000。协议未为B预先设定0.8通过门槛；应描述实际端到端表现，并列报告假阳性及逐强度结果，不能用条件召回替代整体性能。
- C. C recoverable：Full减Baseline的Edge F1差=0.000046 [0.000000, 0.000139]。区间没有支持稳定的正向结构改善，不能将其写成已证明的修复优势。
- C. C ambiguous：Full减Baseline的Edge F1差=0.000000 [0.000000, 0.000000]。区间没有支持稳定的正向结构改善，不能将其写成已证明的修复优势。


## 最终执行修复与主张边界

10个C实例在已接受换边后的日志路径缺少receiver_tau_start字段。该字段在原生refine_event中只用于audit字典，不参与任何候选选择、阈值或换边决策。保留初始ERROR/STATUS与未改输入哈希后，仅从原有CMI-E证据续算局部修复。缺失true-scale元数据记为null，未虚构真值起点。原生源码哈希、数据、种子、统计阈值均未修改；最终600/600完成，全部720个结构输出通过检查。pilot未覆盖这个接受换边日志路径，限制与修复均公开。

- recoverable: Full修正1/30；Local-cost-only修正16/30；Oracle修正5/30。
- ambiguous: Full修正0/30；Local-cost-only修正13/30；Oracle修正5/30。

Full在这两种修复情景下均未超过Local-cost-only，当前结果不能支持“关系引导修复整体更有效”的主张。A的两臂观察FPR均为0，不支持通过本实验归因于环境程序的误报降低；零误报的退化bootstrap区间不是总体FPR等于零的证明。B须同时报告40%端到端和75%条件signature召回，不能只展示后者。所有情景、失败历史、不利结果和NA均保留。
