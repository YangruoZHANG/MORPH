"""Evidence-bound Chinese report and separate English draft; no manuscript edits."""
from common import *
def table(d,cols=None):return d[cols].to_markdown(index=False,floatfmt='.5g') if cols else d.to_markdown(index=False,floatfmt='.5g')
def main():
 dyn=read(O/'INTERMEDIATE_STATE_DYNAMICS.csv');bs=read(O/'spatial_block_dynamics_stability.csv');branch=read(O/'STRUCTURAL_BRANCH_VALIDATION.csv');top=read(O/'frozen_topology_checks.csv');en=read(O/'NEW_INTERMEDIATE_COMPETITIVE_ENRICHMENT.csv');bt=read(O/'structural_branch_programme_tests.csv');ext=read(O/'NEW_EXTERNAL_REFERENCE_RESULTS.csv');pair=read(O/'external_R2_gene_pair_coexpression.csv');method=read(O/'method_programme_dynamics_summary.csv');types=read(O/'retained_GSE59246_all_subtypes.csv');cov=read(O/'method_coverage_scope.csv')
 primary=ext[ext.programme.eq('fixed_ECM_four')&ext.analysis.eq('author_CAF_unordered_functional_state_recognition')].iloc[0];contrast=ext[ext.programme.eq('fixed_ECM_four')&ext.analysis.eq('unordered_myCAF_vs_MSC_iCAF_vs_frozen_endpoint')].iloc[0]
 markers=[]
 for c,g in [('R0-b0','MMP1'),('R0-b0','MMP2'),('R2-b0','SQLE'),('R2-b0','SCD')]:
  r=dyn[dyn.cohort.eq(c)&dyn.feature.eq(g)&dyn.view.eq('Nuclear')].iloc[0];q=bs[bs.cohort.eq(c)&bs.feature.eq(g)&bs.view.eq('Nuclear')&bs.scale_um.eq(500)].iloc[0]
  markers.append(dict(cohort=c,gene=g,classification=r.classification,**{f'S{k}':r[f'S{k}_mean'] for k in range(4)},endpoint=r.endpoint_effect,interior_peak=r.intermediate_peak_effect,block_low=q.intermediate_low,block_high=q.intermediate_high,class_bootstrap_agreement=q.bootstrap_class_agreement))
 mt=pd.DataFrame(markers);mt.to_csv(O/'key_marker_intermediate_summary.csv',index=False)
 branch_counts=[]
 for c in COHORTS:
  t=branch[branch.cohort.eq(c)];h=bt[bt.cohort.eq(c)&bt.scale_um.eq(500)&bt.significant]
  branch_counts.append(dict(cohort=c,n_structural_branches=len(t),n_testable_at_500=int(t.functional_test_status.eq('RUN').sum()),n_with_programme_difference=h.structural_branch.nunique(),n_distinct_programmes=h.programme.nunique(),n_branch_programme_tests_q05=len(h)))
 bc=pd.DataFrame(branch_counts);bc.to_csv(O/'structural_branch_function_summary.csv',index=False)
 enr=en[en.scale_um.eq(500)&en.contrast.eq('intermediate_minus_endpoints')&en.significant]
 counts=enr.groupby(['cohort','sign']).size().rename('n_term_labels').reset_index()
 report=f'''# MORPH R0/R2 定向生物学补充报告

## 结论先行

本次补充了真实乳腺癌单细胞参考、临床亚型来源、冻结拓扑结构分支、全313基因及原43程序的完整动态、空间区块鲁棒性和四方法探索性比较。**没有得到足以宣称R0/R2外部一致性已改善、真实谱系已验证或MORPH普遍优于基线的新证据。** 确有内部功能异质性，但与独立验证分开报告。

未修改冻结算法、原树、根、状态、伪时间、既有程序或manuscript；未重复前次131项检查；R1别名修正、GSE242330 pseudobulk/LOO/背景对照及全部旧负结果保留原处。本次单独输出，未上传GitHub。

## 1. 更匹配的外部参考：真实运行，不只下载metadata

GSE176078官方包最终558,829,202 bytes，SHA256 `c64894a9d50ec8af645b97e3e2685bde9389da24ef0004e9f66f9114c6474f57`；从旧42 MB partial复制后断点续传，未改旧缓存。实际解析29,733×100,064 counts、177,994,136个非零项，matrix barcode与metadata一一核对；31,062个评价细胞（6,573 CAF +24,489 Cancer Epithelial）使用ALL-library计数归一化，重算depth与作者nCount完全相等。4,355 Normal Epithelial明确排除于恶性组。

初轮仅精确大小写匹配识别305个面板基因。核查发现4个ORF大小写及4个已验证旧符号：SDPR→CAVIN2、KIAA0101→PCLAF、PROL1→OPRPN、C8orf4→TCIM。修正后313/313；原305列逐位不变，R0/R2固定四基因结果不变，原提取与首轮结果另存 execution_history。TENT5C沿用已核实FAM46C映射。没有更换基因或阈值；修正使全部43原始程序可评价，全部输出不按得分筛选。

### R0：CAF状态对照没有改善方向一致性

作者CAF s1/s2为MSC/iCAF-like，s4/s5为myCAF-like；s3过渡组保留在完整均值表，不强行作为时间中点。18/26位患者达到两类各>=20细胞，共{int(primary.n_evaluation_cells):,}个二元评价细胞。逐患者留一，固定ECM四基因等权、不训练权重、不翻转分数：

- macro AUROC **{primary.macro_AUROC:.6f}**，1000次patient bootstrap区间 **[{primary.AUROC_low:.6f}, {primary.AUROC_high:.6f}]**。
- macro AUPRC **{primary.macro_AUPRC:.6f}**，区间 **[{primary.AUPRC_low:.6f}, {primary.AUPRC_high:.6f}]**；平均正例比例 **{primary.mean_positive_prevalence:.6f}**。
- 固定四基因的myCAF−MSC/iCAF患者配对均值，与冻结R0 S3−S0比较，**{int(contrast.n_concordant)}/4**同向，跨基因Spearman **{contrast.across_gene_spearman:.3f}**。这是横截面功能对照，不是时间恢复。

{table(read(O/'external_CAF_four_gene_contrast.csv'))}

因此乳腺背景匹配后也未改善该四基因符号结果。WI-38组织/刺激背景不同是局限，但新结果反对“弱结果仅因用了肺成纤维细胞参考”的单一解释。四基因组合对myCAF身份只有弱辨别，R0不宜被整体解释为统一iCAF→myCAF序列。作者CAF标签由表达聚类/轨迹分析产生，且Xenium assay panel设计使用过乳腺atlas信息，不能称完全独立于转录特征选择的真值，更不能称真实谱系准确率。

### R2：真实作者癌上皮状态，仍没有独立代谢时间真值

24,489 Cancer Epithelial来自20位患者，保留Cancer Basal SC、Cycling、Her2 SC、LumA SC、LumB SC全部类别和ER+/HER2+/TNBC临床类别；来源为作者原CNV辅助分类，不混用Normal Epithelial。四基因、FASN/SCD/SQLE三基因及全部43原程序的逐patient×state结果均输出。临床受体类与表达SC类不当作PAM50或线性时间。

外部患者平均表达的六对相关如下；这些与MORPH状态相关的统计单位不同，仅作表达模式描述，不是方法性能差异：

{table(pair,['gene1','gene2','n_external_patients','external_patient_spearman','patient_boot_low','patient_boot_high','morph_state_spearman'])}

多数外部相关区间跨零，不能由此宣称稳定代谢程序/时间轨迹被独立恢复；没有独立代谢状态真值，不计算此任务AUROC。

GSE195861依然NOT_RUN：原GEO/P3 counts有真实表达，无可连接的作者恶性barcode标签。新取得HTAN四队列45 MB注释，其中Japan32,636行，但CSV无barcode/原始行名，不能通过nCount/nFeature猜连接。大RDS可能保存行名但未获取，不伪造对应。未执行缺乏适当参考和依赖的恶性细胞重识别。其余候选及数据可及性理由见REFERENCE_SELECTION_AUDIT.md，未按结果筛选参考。

## 2. 原始肿瘤亚型：不能选择LumB改善结论

原作者Methods和BioProject核实xe1所属Sample #1为Discovery Life Sciences的FFPE乳腺标本，2021-07-26采集，T2N1M0/Stage II-B，**ER+/HER2+/PR−**；PAM50未找到。另一个Sample #2的ER−状态不套用。局部DCIS的三受体RNA阳性不重定义整块临床受体状态。

GSE59246所有原分层保留：

{table(types,['analysis','n_dcis','n_invasive','k','n','effect_rho'])}

LumB的3/4、rho=1没有独立PAM50匹配支持，不能设为主要参考。临床HER2+不等于PAM50 Her2，后者原结果0/4、rho=-1也必须保留。原GSE3893 **1/4、rho=-1，9个matched tumours**及其余病理数据负/混合结果保持不变。

## 3. 结构分支与功能：内部异质性，不是已验证lineage

原始树边完整、各有一个源、无重复父节点，所有边沿原tau前进。拓扑规则在表达计分之前锁定：最少50状态、10原叶、10端点状态、最长后代路径8边；递归保留合格后代子树，节点互斥。共享主干/不合格短枝只计一次，不以leaf路径充当独立样本。

{table(top,['cohort','n_nodes','n_edges','n_leaves','n_selected_branches','n_assigned','n_trunk_residual'])}

{table(bc)}

上述功能差异为branch对其他合格branch在同物理区块内的原43程序均值对照，>=8配对区块，正负方向均检验，联合BH覆盖24,768项。共有162项跨尺度检验通过q<=.05；这是term/scale/branch测试数，不是162条独立生物学发现。主尺度R0只有21/24、R2只有56/72个分支可检验，其余标INSUFFICIENT_BLOCKS。

全部branch的固定程序、313基因端点与动态亦导出。相反端点方向只作描述；没有独立生物学分支标签。身份、空间坐标和R2病理阶段与构建条件关联，不当作外部验证。40/50/75状态门槛提取数分别R0=32/24/14，R2=84/72/45；相对50门槛ARI见原表，提示分支粒度敏感。**这不是重拟合拓扑稳定性**；未找到本次可用的同定义R0/R2扰动森林ensemble，相关独立稳健性NOT_RUN。

## 4. 完整中间动态与新增竞争性富集

Nuclear和WholeCell全部313基因，另用原Nuclear43 programme分数；不臆造原定义不存在的WholeCell programme视图。固定原tau的四组与20个rank bins，不翻转顺序。分类规则、所有相邻差、端点效应、内部峰/谷效应均输出；原先看似峰的基因没有单独更换规则。

{table(mt)}

500 μm的MMP1、MMP2、SQLE中间峰区间均跨零。SCD最高组为S3，虽有中间回落但不符合“中间峰”规则。250/500/750 μm与500次空间block bootstrap全部保留；区间是单切片描述，不是患者population CI。LODO只移除一个空间block，不是独立拓扑重拟合。

新富集沿用原313背景、GO2023/Reactome2022+Primary43和paired spatial-block programme-minus-complement框架。四个新对照为S1−S0、S2−S1、S3−S2、中间两组−两端组；三个尺度、两方向、所有set共同BH，共 **40,176项**，通过 **{int(en.significant.sum())}项**。500 μm中间对照通过term数：

{table(counts)}

R2原43程序中Adipogenesis的competitive q≈0.03218、p53 Pathway q≈0.01608为中间正对照内部证据；并不是外部确认的中间细胞类型。GO项只覆盖少量目标panel基因，重叠/重复term不当独立信号，例如恶性上皮中“B-cell”命名term不能据此宣称B细胞身份。旧富集保留，新检验在NEW_INTERMEDIATE_COMPETITIVE_ENRICHMENT.csv单列，未替代原q值。

## 5. 公平附加动态比较：解释范围有限

四种方法使用完全相同的1201评价状态、表达、原43程序和动态规则；原source orientation不改。R0覆盖46.21%，R2覆盖14.47%；MORPH原拟合完整队列，基线拟合1201子集，故只能探索性比较。

{table(method[method.scale_um.eq(500)],['cohort','method','n_programmes','intermediate_activation','transient_repression','mean_bootstrap_class_agreement','mean_LODO_class_agreement'])}

保留所有不利结果：R0 programme分类bootstrap稳定性MORPH约.742低于DPT约.816和Palantir约.864；R2 MORPH约.764、DPT约.774、Palantir约.706，不能据某一尺度挑选胜负。两条DPT标签的真实rank相同，不是两份独立排序证据。更多非单调程序不等于更准确。严格完整同输入四方法重拟合本次未开展，明确NOT_RUN；各方法结构分支也无共同可靠语义/真值，不硬做branch superiority。

## 6. 对六个问题的直接回答

1. **能否获得新独立解释证据？** 有真实乳腺癌CAF功能参考和肿瘤临床来源；匹配参考仍2/4，表明组织不匹配不足以单独解释弱一致性。尚无因果证据确定完整原因。
2. **组织/状态/亚型匹配后改善了吗？** R0没有方向改善，识别分数仅弱；R2没有已核实PAM50可择优匹配，新癌上皮参考是无序表达模式描述，没有证实病理/时间一致性改善。
3. **独立支持的中间功能状态？** 内部有中间动态与富集，但关键单基因峰区间跨零；现有二端病理参考不能直接检验中间动态。不能据参考只有两类就说它不存在中间状态。本次没有获得独立中间代谢时间真值。
4. **结构分支是否不同功能？** 部分通过空间block校正的内部程序均值差异；无独立lineage证据且粒度敏感，不称validated biological branches。
5. **优势还是可解释性？** 可支持对冻结森林的分辨率限定的内部功能解释，及有限CAF状态识别；不支持新发现真实谱系、额外状态覆盖、核心方法普遍优于三基线。
6. **还缺什么？** GSE195861 barcode-level原作者恶性标签或可访问的含索引RDS；独立中间代谢/时间标签；独立R0/R2重复样本/扰动拓扑ensemble；严格完整同输入四方法重拟合；独立分支真值；原组织PAM50。每项状态见MISSING_AND_NOT_RUN.csv。

## 7. 稿件位置建议

主文可用一句保守的内部功能异质性描述，明确尚非外部lineage验证；新增CAF弱/负结果和原R2全部病理负结果应透明披露。完整动态/branch/多尺度/方法投影放Supplementary。不要把高于随机的CAF AUROC改写成MORPH trajectory accuracy，因为该分数不使用MORPH预测排序。英文独立草稿见MANUSCRIPT_READY_BIOLOGICAL_RESULTS.md；未修改现稿。

全部数字来自本目录CSV具体列；输入、原始来源、SHA256、运行命令、环境和缺失项在随包清单中。图均PDF/SVG/PNG，caption给出单位与边界。
'''
 (O/'BIOLOGICAL_FOLLOWUP_REPORT.md').write_text(report,encoding='utf-8')
 english=f'''# Manuscript-ready biological follow-up draft

## Results

### A breast cancer CAF reference did not resolve the weak stromal endpoint agreement

We compared the frozen R0 stromal expression effects with the author-annotated breast cancer atlas GSE176078. We verified the count matrix and barcode-level annotations for 100,064 cells, including 6,573 CAFs and 24,489 cancer epithelial cells. The CAF annotations represented cross-sectional functional states rather than independently observed differentiation times. Eighteen of 26 patients contributed at least 20 cells to each of the myCAF-like (s4/s5) and MSC/iCAF-like (s1/s2) groups. The fixed four-gene ECM score yielded a mean held-out-patient AUROC of {primary.macro_AUROC:.3f} (patient-bootstrap interval {primary.AUROC_low:.3f}–{primary.AUROC_high:.3f}) and AUPRC of {primary.macro_AUPRC:.3f} (interval {primary.AUPRC_low:.3f}–{primary.AUPRC_high:.3f}; mean positive-class prevalence {primary.mean_positive_prevalence:.3f}). This score evaluated recognition of reference functional labels and did not measure MORPH trajectory accuracy.

The equal-patient myCAF-minus-MSC/iCAF contrast agreed with the frozen R0 endpoint direction for two of four genes (PCOLCE and MMP2), whereas FBLN1 and MMP1 were discordant (across-gene Spearman correlation, −0.400; four genes). Thus, a reference with a closer tissue and disease context did not improve the fixed-panel sign agreement. This comparison concerns a different biological contrast from the previously reported WI-38 stimulation experiment and does not establish a common temporal ordering of CAF states.

### Source-tumour receptor information did not justify selecting a favourable intrinsic subtype

The original study identified the source specimen as an ER-positive, HER2-positive and PR-negative breast tumour (T2N1M0, stage II-B). We did not identify a verified PAM50 assignment. Consequently, clinical receptor status could not justify selecting the favourable Luminal B subset of GSE59246. All original subtype-stratified comparisons were retained, including 3/4 directional agreement for Luminal B (across-gene correlation 1.0) and 0/4 for the Her2-labelled group (correlation −1.0). These are small, four-gene comparisons rather than estimates of lineage accuracy.

### Frozen structural branches displayed internal functional heterogeneity with resolution sensitivity

A topology-only partition of the unchanged parent–child trees identified 24 R0 and 72 R2 structural branches, assigning 1,450 of 2,599 and 4,508 of 8,298 states, respectively. Shared trunk and residual nodes were counted once. At the primary 500-μm scale, 21 R0 and 56 R2 branches had at least eight physical blocks containing both the branch and comparator states. Nine R0 and 18 R2 branches showed a difference in at least one original programme after joint correction across all branch, programme, scale and direction tests. These results describe functional heterogeneity within the fitted forest. Extraction varied with the minimum branch size, and independent lineage labels and matched R0/R2 topology perturbation ensembles were unavailable; we therefore refer to these groups as structural branches.

### Intermediate expression patterns were not uniformly robust

We evaluated all 313 measured genes and the original 43 nuclear expression programmes using fixed pseudotime quartiles and continuous rank-bin profiles. MMP1 and MMP2 in R0 and SQLE in R2 exhibited interior maxima, but their 500-μm block-resampling intervals for the interior-minus-endpoint maximum included zero. SCD in R2 showed a local reversal but its maximum remained in the final quartile. The new spatial-block competitive tests identified internal intermediate-associated programme contrasts, including adipogenesis and p53 pathway scores in R2 (joint q=0.0322 and 0.0161, respectively). These within-section tests do not independently establish an intermediate cell type. Two-stage pathology references cannot directly assess the intermediate patterns, but their limited design does not demonstrate that such states are absent from the reference tissue.

### External malignant-cell profiles and baseline projections did not establish a general performance advantage

We retained all five author cancer epithelial states in GSE176078, encompassing 24,489 cells from 20 patients, and excluded author-annotated normal epithelial cells. Fixed four-gene and three-gene lipid scores and all original programme profiles were reported without imposing a temporal ordering on the author states. Patient-level coexpression of the lipid genes provided descriptive expression-pattern comparisons; most pairwise correlation intervals included zero. No independent ordered metabolic-state labels were available for AUROC evaluation. GSE195861 remained unscored because a verified malignant-cell barcode join was unavailable, despite locating an additional integrated-atlas annotation release.

Four-method dynamics comparisons used the same 1,201 evaluation states per cohort, the same expression matrix and the same dynamic classification rules. These states covered 46.2% of R0 and 14.5% of R2. The original MORPH fits used the full cohorts whereas the archived baselines used the subset, so these comparisons were exploratory. Programme classification stability did not consistently favour MORPH. More non-monotonic programmes or structural branches were not treated as evidence of better recovery.

## Methods

### Frozen inputs, structural partition and dynamic definitions

All original roots, edges, states, pseudotime orientations and programme gene definitions were held fixed. Rules were recorded before new expression scoring. Starting at the original source, we traversed qualifying descendant subtrees using thresholds of at least 50 states, ten original leaves, ten states per endpoint quartile and a longest descendant path of eight edges. Eligible terminal subtrees were retained as disjoint structural branches; upstream and non-qualifying nodes were assigned once to a trunk/residual group. Root-to-leaf paths were exported but were not treated as independent replicates. Minimum-size sensitivities of 40 and 75 states assessed partition resolution, not independent refit stability.

For each feature, we exported means in the original four pseudotime quartiles, the endpoint contrast, all adjacent contrasts, and 20-bin continuous rank profiles. The interior-peak contrast was max(S1,S2)−max(S0,S3). Dynamic classification used a tolerance of 10% of the four-mean range, with monotonic increases/decreases assessed before transient activation/repression. All genes and programmes were retained, including flat or unclassified non-monotonic patterns. The historical nuclear programme scores were reused without redefining their gene sets or normalization.

### Spatial-block uncertainty and competitive tests

We used fixed 250-, 500- and 750-μm physical grids. Five hundred spatial-block bootstrap draws and leave-one-block-out analyses quantified within-section descriptive variability; nodes were not regarded as independent patients. New competitive contrasts compared each adjacent quartile pair and the pooled intermediate versus endpoint groups within blocks containing both groups. Gene contrasts were divided by the larger of the cohort gene standard deviation and 0.05. A programme-versus-complement mean contrast supplied one observation per block. One-sided tests in both directions required at least eight paired blocks. Benjamini–Hochberg correction was applied jointly to all 40,176 new cohort, contrast, scale, gene-set and direction tests. Branch-versus-other-branch programme tests formed a separate, complete family of 24,768 tests. Neither family replaced the historical enrichment analysis.

### Author-annotated external reference evaluation

The GSE176078 sparse counts were streamed using all genes to compute each cell's library size. Evaluation expression was log(1+10,000×gene count/library count). Symbol normalization used verified previous-symbol mappings and case normalization, preserving the initial extraction and all unaffected columns. Author CAF labels and patient identifiers were joined by exact barcode. For each held-out patient, gene centring and scaling were estimated on the other patients and fixed equal-weight programme scores were calculated without fitting label-dependent coefficients or reversing their sign. AUROC and AUPRC required at least 20 positive and 20 negative cells in that patient; macro means and 1,000 patient-bootstrap draws were reported. The unordered CAF expression contrast used equal-patient paired class means. Authors' expression-derived state labels and the panel's atlas-informed design limit the independence of this evaluation.

Author Cancer Epithelial labels were retained according to the source atlas taxonomy, which used copy-number-informed separation of cancer and normal epithelial populations. No additional epithelial cells were reclassified as malignant. Cancer-state programme scores and all six four-gene pairwise correlations were reported as unordered descriptive comparisons. External patient-averaged correlations were not treated as equivalent to correlations across Xenium states. Metadata-only releases lacking barcodes were not aligned by cell counts or expression-depth heuristics.

### Source and reference availability

The breast specimen source was verified against the original study (Janesick et al., doi:10.1038/s41467-023-43458-x), Zenodo record 10076046 and BioProject PRJNA1017494. The breast cancer atlas was obtained from GSE176078 (Wu et al., doi:10.1038/s41588-021-00911-1). The additional annotation audit used Zenodo record 21539847 and did not establish a GSE195861 barcode join. All candidates, exclusions, sample labels, source URLs and checksums are supplied. No existing manuscript or frozen algorithm was changed.

## Discussion

The tissue-matched CAF comparison weakens the explanation that the limited stromal agreement arose solely from using a lung fibroblast stimulation reference. A heterogeneous stromal ordering need not reproduce a single iCAF-to-myCAF contrast, and the fixed ECM panel showed only modest recognition of the source CAF labels. These observations also leave model error, targeted-panel limitations and spatially structured expression as alternatives. Internal branch differences and intermediate programme contrasts support a bounded functional interpretation of the fitted forest, but do not resolve cell ancestry. Independent intermediate-state measurements, repeated specimens, perturbation-based branch stability and strictly matched baseline refits remain necessary before these findings can support a comparative trajectory-recovery claim.

## Supplementary placement and claim boundaries

Retain the previous B-cell alias correction, GSE242330 pseudobulk/leave-one-gene-out/background results and all R2 pathology negatives unchanged. Place the complete new CAF results, original43 programme profiles, all gene dynamics, branch definitions, sensitivity analyses and exploratory baseline projections in Supplementary tables/figures. A brief main-text statement may describe internal functional heterogeneity while disclosing the weak external stromal agreement. Do not state that MORPH recovered independently validated intermediate lineages, captured reference-absent states or outperformed the three baselines on these data.
'''
 (O/'MANUSCRIPT_READY_BIOLOGICAL_RESULTS.md').write_text(english,encoding='utf-8')
 missing=[('GSE195861 author barcode malignancy','NOT_RUN','No original malignant barcode annotation; third-party CSV lacks barcode/row names; 5.1GB indexed RDS not acquired'),('Independent intermediate metabolic time labels','NOT_FOUND','Cross-sectional CAF/cancer states and two-stage pathology do not supply real intermediate lineage/time truth'),('R0/R2 refit topology ensemble','NOT_RUN','No matching independent perturbation ensemble used; extraction-threshold sensitivity is not refit stability'),('Full same-input four-method refit','NOT_RUN','Optional new full-cohort fits not undertaken; available archived fitting rosters differ'),('Cross-method biological branch accuracy','NOT_RUN','No shared validated branch semantics or independent ground truth'),('Source-tumour PAM50','NOT_FOUND','Clinical ER/HER2/PR only; no confirmed intrinsic subtype in reviewed sources'),('Cords patient-level CAF matrix','NOT_RUN','2.17GB scRNA object ZIP not acquired; only actual DE/clinical tables audited'),('CAP RDS evaluation','NOT_RUN','205MB RDS not parsed; no installed R/RDS loader, CAP not automatically CAF')]
 save([dict(task=t,status=s,missing_or_blocker=r) for t,s,r in missing],'MISSING_AND_NOT_RUN.csv')
 print('Chinese report and separate English Results/Methods/Discussion written',flush=True)
if __name__=='__main__':main()
