"""Make a bounded comparison report; never publish a failed spatial model."""
from pathlib import Path
import json,hashlib,shutil
import pandas as pd
import numpy as np
ROOT=Path(__file__).resolve().parents[2];BASE=ROOT/'outputs/NicheForest_current_research_freeze_20261024';OUT=ROOT/'outputs/Trajectory_continuity_revision_20261024'

def main():
 a=pd.read_csv(OUT/'MODEL_AUDIT.csv');tests=pd.read_csv(OUT/'new_program_validation/ALL_NEW_TESTS.csv');hybrid=pd.read_csv(OUT/'hybrid_v21/ALL_NEW_PROGRAM_TESTS.csv');paths=pd.read_csv(OUT/'DISPLAY_PATH_AUDIT.csv');stability=pd.read_csv(OUT/'MOLECULE_THINNING.csv')
 assert len(tests)==24 and len(hybrid)==72
 assert int(tests.loc[tests.method.eq('Multipath'),'qualified'].sum())==0
 assert int(hybrid.loc[hybrid.method.eq('Multipath'),'qualified'].sum())==0
 protected=['data/BREAST_ORIGINAL_COUNTS.h5ad','data/CANONICAL_SPATIAL_ANCHORS.csv','forest/FINAL_NODE_ASSIGNMENTS.csv','forest/FINAL_DIRECTED_EDGES.csv','evidence/ALL_PROGRAM_TESTS.csv']
 original=pd.read_csv(BASE/'SOURCE_SHA256.csv').set_index('file');integrity=[]
 for rel in protected:
  sha=hashlib.sha256((BASE/rel).read_bytes()).hexdigest();assert sha==original.loc[rel,'sha256'];integrity.append({'file':rel,'sha256':sha,'unchanged':True})
 decision={'status':'Development visualization and model comparison completed; no replacement of the frozen molecular model.',
  'short_local_display_not_approved_as_complete_trajectory':True,
  'new_local_candidate':{'n_illustrated_root_identity_cohorts':3,'source_cell_ids_unchanged':True,'physical_edge_cap_um':150,'program_tests_per_constructor':12,'n_qualified_multipath_associations':0},
  'hybrid_candidate':{'physical_caps_um':[300,600,1200],'program_tests_per_constructor':36,'n_qualified_multipath_associations':0},
  'diagnostic_scope':'Four previously chosen marker panels; fixed frozen cohorts and source cells. Excludes each panel from features and recomputes candidates/order, but the frozen cohort selection and external annotations are not independently held-out.',
  'interpretation':'Longer and more locally continuous state paths do not establish a developmental process. Original program effects/q values cannot be transferred to these spatial refits.',
  'n_protected_sources_verified':len(protected),'protected_sources':integrity,
  'formal_figures_pptx_latex_replaced':False,'causal_or_ancestry_claims_added':False,'publication_ready':False}
 (OUT/'DECISION_AND_PROVENANCE.json').write_text(json.dumps(decision,indent=2),encoding='utf-8')
 table=[]
 for rid,identity in [('R0','Stromal'),('R1','B_cell'),('R2','Malignant_epithelial')]:
  row=a.loc[a.root_id.eq(rid)].iloc[0];p=paths.loc[paths.root_id.eq(rid)&paths.model.str.startswith('Spatially')].iloc[0]
  table.append(f"| {rid} {identity} | {int(row.new_reachable_n):,}/{int(row.frozen_global_n):,} | {row.edge_median_um:.1f} | {int(p.longest_path_nodes)} |")
 report='''# 连续轨迹改进：展示改善与模型结论分开

## 本轮结论

已经画出更长、含主要分叉的连续路线候选，不再只截取源点旁的一小段。但本轮空间重拟合没有保持此前关键程序的强效应，**不采用它替换正式生物学结果**。这份图是可审查的开发候选，不是新的冻结发表图。

旧版局部图的问题不只在路径抽样：旧分子森林的三例父边物理长度中位数为约1.2–2.4毫米。事后再要求它在150微米邻接中严格顺序递增，几乎只剩源点附近。这两个目标在当前结果里冲突。

## 改了哪些算法

1. 保留原始细胞ID、身份、固定空间根坐标以及真实源细胞集合，未移动星号、未增加远处起点。
2. 在计算顺序之前构造空间与表达共同约束的邻接，然后重新计算多路径势和父边。该路线是重新求解的候选，不是假装成原森林的逐边结果。
3. 第一类候选只允许150微米内的真实同身份邻接；第二类把局部物理邻接与表达互近邻合并，逐一报告300、600、1200微米的限制，不偷偷选择最漂亮的一档。
4. 处理长链上极小势的数值问题，采用直接M矩阵解及保正迭代，并核验逐细胞相对方程误差。随机图上两种求解的状态距离最大差约2.72×10^-10。没有把负势截成零来制造路线。
5. 展示从每个候选的所有终端路径中选取五条，兼顾新增路径节点和终点空间范围，不读取marker分数。每条线段都有源、目标细胞ID，可回查真实坐标。背景沿实际路径细胞保留，不沿远距离虚线中间的空白区域伪造细胞。

## 严格局部候选的实际结果

| 区域/身份 | 可达细胞/原分子支持 | 父边长度中位数（微米） | 展示的最长路径细胞数 |
|---|---:|---:|---:|
'''+ '\n'.join(table)+'''

150微米、30近邻是主试验参数，另检查100/200微米和15/50近邻。分子80%稀释重复三次，只作为技术敏感性检查。可达支持对部分参数敏感，尤其B细胞与上皮，因此不能凭排序相关性很高就认定模型已经稳健。

## 生物学检查为什么没有通过

对既有四个面板（基质重塑、B细胞初始相关、B细胞分泌相关、上皮基底样）重新排除整面板基因，再重建特征、候选图和顺序。三个固定队列全交叉，分别对两种构树器进行完整家族校正。

- 严格局部候选：每种构树器12个假设，多路径0个通过原定联合门槛。
- 三档混合候选：每种构树器36个假设，多路径0个通过原定联合门槛。
- 例如严格局部候选的对应部分相关：R0基质重塑约-0.129，R1初始B约-0.137，R1分泌B约+0.159，R2基底样约-0.095。都未达到预先沿用的绝对相关0.3门槛，不能继承旧模型的显著性。

这些是固定队列下的开发诊断。冻结队列本身曾使用全部表达信息选择，因此本检查并非独立的全链验证。结果不通过已足以拒绝“正式模型更好”的主张；即使通过，也不能直接证明谱系或因果。

## 怎样读新图

`THREE_ROOT_CONTINUOUS_CANDIDATE.png`：严格局部重拟合，实线为真实候选边，均不超过150微米。长路线不等同于细胞真实迁移。

`FULL_vs_SPATIAL_PATH_COMPARISON.png`：上排从完整冻结分子森林提取真实完整路径，下排为空间重拟合。上排大量虚线揭示非局部状态关联，不能把它们当组织内连续道路。

`hybrid_v21/THREE_ROOT_CONTINUOUS_CANDIDATE_cap1200.png`：混合方案的完整范围示例，虚线明确表示大于150微米的非局部状态边。该档范围更广，但不代表生物学验证更好，也没有被选为正式结果。

背景颜色沿用同一套身份内marker展示规则，不通过重新换色来制造新过程。颜色提示某处存在何种表达程序，不能因为一条线穿过该处就推断“前一种细胞变成后一种细胞”。

## 对正式版本的处理

旧分子状态模型可继续作为条件性分子状态分析的比较基线，但旧的短局部图不能再作为完整发育过程的主图。当前连续路线只提供候选视图，不替换正式Fig1/2/4，不把未经支持的新生物学解释写进PPT或LaTeX。原冻结计数、根表、节点、父边和程序结果的哈希均核验未变。

这轮没有把“线更长”当成“结果更好”。目前已经明确：在这些候选里，空间连续性改善与原先的强分子程序证据没有同时成立。

## 复现

在原项目环境中，依次运行：

```powershell
python algorithm/experimental/improve_trajectory_continuity_v20_20261024.py
python algorithm/validation/validate_continuity_candidate_v20_20261024.py
python algorithm/experimental/test_hybrid_continuity_v21_20261024.py
python algorithm/validation/test_continuity_solver_v20_20261024.py
python algorithm/visualization/draw_continuity_revision_v20_20261024.py
python algorithm/visualization/draw_continuity_revision_v20_20261024.py --hybrid-cap 1200
```

本补充试验使用之前复现包的原始计数与冻结队列，不是新增实验样本。当前目录保存全部参数、每条展示路径、技术扰动、程序检验及源文件校验。源码副本用于审查，运行入口仍按原项目目录组织。
'''
 (OUT/'本轮改进与检验说明.md').write_text(report,encoding='utf-8')
 files=['algorithm/experimental/improve_trajectory_continuity_v20_20261024.py','algorithm/experimental/test_hybrid_continuity_v21_20261024.py','algorithm/validation/validate_continuity_candidate_v20_20261024.py','algorithm/validation/test_continuity_solver_v20_20261024.py','algorithm/visualization/draw_continuity_revision_v20_20261024.py','algorithm/reporting/report_continuity_revision_20261024.py']
 for rel in files:
  target=OUT/'source'/rel;target.parent.mkdir(exist_ok=True,parents=True);shutil.copy2(ROOT/rel,target)
 print('Report complete. No unsupported candidate adopted; frozen inputs verified unchanged.',flush=True)

if __name__=='__main__':main()
