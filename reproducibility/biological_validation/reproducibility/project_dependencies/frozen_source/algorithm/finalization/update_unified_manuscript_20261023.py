"""Align manuscript and explanation text to the matched metacell comparison."""
from pathlib import Path
import json,shutil,re,hashlib
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
OLD=ROOT/'outputs/Publication_alignment_20261023'
OUT=ROOT/'outputs/Unified_result_candidate_20261023_v2'
(OUT/'manuscript/figures').mkdir(parents=True,exist_ok=True)
source=(OLD/'manuscript/Manuscript_tree_revised.tex').read_text(encoding='utf-8')
text=source
def replace(old,new):
    global text
    assert text.count(old)==1,(old[:65],text.count(old))
    text=text.replace(old,new)
def span(start,end,new):
    global text
    a=text.index(start);b=text.index(end,a);text=text[:a]+new+'\n\n'+text[b:]
span('For the contextual comparison in Fig.',r'\paragraph{Post hoc visualization of the frozen biological structure.}',r'''For the supplied-root comparison in Fig.~\ref{fig:overview}D, CellRank,
PAGA+DPT and Palantir received exactly the same root-specific metacell sets
and anchors as NicheForest: 202, 724 and 51 metacells for R0, R1 and R2.
All methods used the same 313 measured genes. Expression coordinates were
obtained with the log1p, gene-standardization and 20-component PCA steps
used for candidate geometry (PCA seed 20260809); external methods received
expression features but not spatial coordinates. We constructed a native
Gaussian neighbor graph with 30 neighbors and exact sklearn neighbor search.
Three fits used seeds 202610230--202610232; the first seed was fixed for
display before fitting.

No RNA velocity measurements were available. CellRank therefore combined
0.8 times a soft DPT PseudotimeKernel with 0.2 times a ConnectivityKernel.
This is a supplied-root comparison, not autonomous CellRank root discovery.
GPCCA selected macrostates by minChi over 3--8 states and called terminal
states at stability at least 0.96. If the upper search boundary split a
complex-conjugate eigenvalue pair, a separately recorded numerical recovery
extended that boundary to nine without changing the transition matrix or
forcing terminal states. PAGA used Leiden resolution 0.7 and its native
connectivities tree. Palantir used native diffusion maps, up to 500
waypoints and \texttt{use\_early\_cell\_as\_start=True}, preserving the
supplied anchor exactly. Unresolved terminals or one-group outputs were
retained rather than replaced with fabricated branch paths.

We projected native transition or expression-neighbor paths into the
original tissue coordinates. PAGA paths were realized within adjacent
clusters of its rooted graph. Path arrows indicated rooted display order;
these paths were not substituted for the methods' native transition
matrices, fate probabilities or principal state graphs. Cell identity
colors were assigned after inference from the same published annotations
used in the NicheForest panels.

\paragraph{Conditional gene-holdout construction analysis.}
To test construction separately from the supplied root assignments, we
specified five 70:30 gene splits before evaluation (seeds
202610230--202610234). The 883-metacell universe, root-specific input
supports, anchors and memberships were fixed. For each split, PCA,
candidate geometry, branch estimation and fine-tree edge costs were
rebuilt using construction genes only. We compared the state-constrained
constructor with an MSF on identical candidate edges and costs; the MSF
was partitioned to the same branch count by cutting its largest edges.
The primary endpoint predicted held-out gene expression from
branch-specific quadratic pseudotime with ridge penalty 10, assessed by
four-fold cross-validation over 4-by-4 spatial quantile blocks. Tests
that failed to retain the exact input support were recorded and excluded
from paired prediction comparisons without shrinking the attempted-test
denominator. This analysis isolates conditional construction: the original
metacells, roots and membership inputs had already used all panel genes.''')
span('The CellRank, PAGA+DPT and Palantir tissue projections supplied a',r'\begin{figure}[!tbp]',r'''The matched CellRank, PAGA+DPT and Palantir projections showed how
alternative constructions organized the same metacells from the same
supplied anchors (Fig.~\ref{fig:overview}D). At the fixed display seed,
CellRank and PAGA each provided two projected paths for R0 and two for R1;
Palantir provided two and three, respectively. R2's small support did not
yield a stable terminal or resolved branch path under the stated public
method settings. These are conditional outputs, not evidence that an
unresolved path is biologically absent. The full root-by-method displays
and repeat results were retained alongside the native inference objects.

The gene-holdout analysis supported a contribution of branch-state
organization in the largest root support, R1. Across all five R1 gene
splits, the state-constrained constructor improved held-out prediction
\(R^2\) by 0.025--0.061 relative to the matched-branch-count MSF. Overall,
six of 15 root--split attempts retained exact support and all six had
positive prediction differences. The other nine attempts lost some
reachable nodes after rebuilding geometry without the test genes and
were not used for paired comparisons. A further ablation assigned the MSF
exactly the same expression-derived branch labels as the constrained
model. The mean prediction difference then changed to \(-0.0025\), with
five of six comparisons slightly favoring the shared-label MSF. Thus the
held-out evidence supported the branch-program partition, but did not
establish an additional prediction advantage from hard fine-edge
constraints. No alternative tree from these analyses replaced the
primary breast reconstruction.''')
replace(r'''\textbf{D}, CellRank, PAGA+DPT and Palantir trajectories projected into the
original tissue coordinates from an existing 1,800-cell lymphoid subset.
These contextual displays are not a matched-granularity superiority test.''',r'''\textbf{D}, CellRank with a DPT kernel, PAGA+DPT and Palantir projected into
the original tissue coordinates from the identical root-specific metacell
sets and supplied anchors. The displayed seed was fixed before fitting.
Stars and root labels include R2 even when no terminal path was resolved.
Native paths are descriptive projections, not lineage-accuracy ground truth.''')
replace('Stars indicate anchors, open circles mark selected tips, and arrows follow\nincreasing rooted pseudotime.',
        'Stars indicate anchors and open circles mark selected NicheForest tips.\nNicheForest arrows follow increasing rooted pseudotime; external-method\narrows follow the rooted order of their displayed native paths.')
prefix=r'\subsection*{Propagating root support'
assert source[:source.index(prefix)]==text[:text.index(prefix)]
def section(s,a,b):return s[s.index(a):s.index(b,s.index(a))]
assert section(source,r'\subsection*{Evaluation framework',r'\subsection*{Functional validation')==section(text,r'\subsection*{Evaluation framework',r'\subsection*{Functional validation')
(OUT/'manuscript/Manuscript_tree_revised.tex').write_text(text,encoding='utf-8')
for name,a,b in [('Results_tree_revised.tex',r'\subsection*{Reconstructing distinct root-conditioned trajectories',r'\section*{Discussion}'),
                 ('Methods_tree_revised.tex',prefix,r'\section*{Results}')]:
    (OUT/'manuscript'/name).write_text(section(text,a,b),encoding='utf-8')
filenames={1:'Figure1_Spatially resolved reconstruction of root-conditioned trajectories.png',
           2:'Figure2_Soft root sharing and evidence-guided organization of trajectory forests.png',
           4:'Figure4_Root-conditioned trajectories resolve distinct and shared biological programs.png'}
for n,name in filenames.items():shutil.copy2(OUT/f'Figure{n}_unified.png',OUT/'manuscript/figures'/name)
f3=ROOT/'outputs/Figures_1_4_editable_PPTX/Figure3_State-constrained forests improve branch recovery across diverse trajectory regimes.png'
shutil.copy2(f3,OUT/'manuscript/figures'/f3.name)
pages=json.loads((OLD/'_build/aligned_explanations.json').read_text(encoding='utf-8'))
for page in pages:
    if page['title'].startswith('Fig1D'):
        page['sections']=[
          {'heading':'相同的输入与相同的根','text':'新版不再用抽样 raw cell。CellRank、PAGA+DPT、Palantir 分别使用与 NicheForest 完全相同的 R0/R1/R2 输入：202、724、51 个 metacell，精确根也是 MC1011、MC0241、MC2015。三次种子重复；展示第一种子，不按效果挑图。'},
          {'heading':'CellRank 和 Palantir 的关键设置','text':'CellRank 没有 RNA velocity，使用给定根 DPT 的 PseudotimeKernel，不宣称本图是在自行找根。Palantir 显式固定 use_early_cell_as_start=True，避免默认行为将输入起点移到另一个边缘细胞。'},
          {'heading':'如何看待 R2 没有路径','text':'R2 的 51 个 metacell 中，PAGA 只分出一个群；Palantir 未选出终态；CellRank 在数值边界修复后也没有达到 stability≥0.96 的终态。保留根星号，不补画路径。不把未解析出分支等同于该生物过程不存在。'}]
pages.append({'title':'新增受控证据：留出基因与支持集完整性','image':str(OUT/'FigureS_conditional_gene_holdout.png'),
 'sections':[
  {'heading':'检验的是什么','text':'固定已有根和 membership，每次用 70% 基因重建表达几何与树，剩余 30% 基因只用于预测检验。五个基因分割方案在跑结果前写入协议；MSF 和状态约束模型使用相同候选边、权重及匹配分支数。'},
  {'heading':'结果与完整分母','text':'15 个 root–split 尝试中，6 个保持完全相同的节点集，这 6 个的留出预测 R² 差值均为正。R1 五次均可比，差值 0.025–0.061；其余9个主要涉及 R0/R2，因重建后的可达节点减少而未进入成对比较。不能只报6个正结果而隐去9个未满足条件的尝试。'}]})
pages.append({'title':'区分分支标签与细边约束的贡献','sections':[
 {'heading':'为什么还要做这个消融','text':'前面的 MSF 用最长边切分来匹配分支数，而我们的模型按表达程序分支。因此，预测优势可能来自分支标签，而非细边约束本身。新增消融让 MSF 直接共用完全相同的表达分支标签，只保留树边和相应伪时序的区别。'},
 {'heading':'实际结果','text':'共用分支标签后，状态约束模型相对 MSF 的留出预测 R² 平均差为 -0.0025，六组中五组略低。这意味着现有结果更支持分支程序估计的作用，还不能证明硬性细边约束不可替代。'},
 {'heading':'如何影响版本选择','text':'本轮不据此偷偷改主模型，也不删除不利结果。主树和它对应的 P8/P9 保持一致；新的消融用于判断后续方法是否应简化。若更换主树，必须同时更新富集、基准结果与全部图文。'}]})
pages.append({'title':'所有主图与富集来自同一份树','sections':[
 {'heading':'主结果的唯一来源','text':'Fig1、Fig2 使用同一 P6 节点、边、根、membership 和伪时序；Fig4 的 P8 输入记录与这些文件的哈希完全一致。P9 的883个节点、根条件、分支和伪时序也已逐项核对。'},
 {'heading':'这次新增了什么、没有改什么','text':'新增的是同粒度的三个外部方法比较、五组留出基因分析和来源一致性检查；没有把任何实验树提升为主版本，因此原 P8 富集继续对应同一 P6，而不是套在新树上。'},
 {'heading':'版本状态','text':'25项来源一致性检查通过。它证明没有混用结果，不证明发育谱系一定正确。原始 paper-ready FAIL 保留；当前仍是明确边界的统一主分析候选版，不能写成所有验证已通过。'}]})
(OUT/'_build/aligned_explanations.json').write_text(json.dumps(pages,ensure_ascii=False,indent=2),encoding='utf-8')
changes={'previous_delivery':'20261023 v1','new_changes':['Same-metacell supplied-root baselines replace raw-cell subset in Fig1D',
 'CellRank DPT kernel explicitly distinguished from autonomous root discovery','Palantir exact anchor enforced',
 'Three-seed repeats and native R2 abstentions retained','Five-split heldout analysis with complete15-attempt denominator',
 '25 exact source-alignment checks; P8/P9 remain attached to unchanged P6'],
 'protected_sections_identical':True,'P6_graph_changed':False,'P8_enrichment_changed':False}
(OUT/'manuscript/CHANGES_v2.json').write_text(json.dumps(changes,indent=2))
print('Matched comparison, holdout evidence, and all explanations aligned',flush=True)
