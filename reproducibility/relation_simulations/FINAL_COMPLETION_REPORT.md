# A/B/C 正式实验完成记录

experiment  status  
A           COMPLETE    240
B           COMPLETE    180
C           COMPLETE    180

逐关系记录8280行；四臂拓扑记录720行。原生源码、冻结协议、独立种子及配对开关核验通过。10个C日志接口错误已从缓存证据修复，未重跑CMI-E，历史错误保留。

A：两臂FPR均为0，Full准确环境情景召回0.075/0.225/0.375。
B：促进+signature与抑制+signature均12/30端到端检出，正确primary检出后12/16；二者不得混为同一分母。
C：recoverable Full 1/30 vs Local-cost-only 16/30；ambiguous Full 0/30 vs Local-cost-only 13/30。不能据此声称Full更有效。

全部原表及负结果见analysis，论文适用边界见PAPER_INTEGRATION.md；复现入口见RUN_COMMANDS.md。

Completed at 2026-11-26T00:37:15.814732+08:00
