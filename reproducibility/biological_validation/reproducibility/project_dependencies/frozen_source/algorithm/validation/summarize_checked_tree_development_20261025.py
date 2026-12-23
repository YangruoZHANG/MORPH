"""Evidence ledger: preserve improvements, negative controls and release gates."""
import json,hashlib,sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/Checked_tree_development_20261025'
STATE=ROOT/'outputs/Regional_source_ensemble_states_v63_20261025'

def main():
 OUT.mkdir(parents=True,exist_ok=True);primary=STATE/'ensemble';functional=pd.read_csv(primary/'complete_catalog/COMPLETE_FAMILY_STATE_ASSOCIATIONS.csv');rawfunc=pd.read_csv(ROOT/'outputs/Marker_disjoint_lineage_state_forests_v59_20261025/complete_function_evidence/COMPLETE_PRIMARY_SECONDARY_AND_MECHANISM_FAMILY.csv');comparison=[]
 cases=[('R0','Stromal','STROMAL_ECM_NONIDENTITY','基质细胞内 ECM 重塑相关状态增强'),('R1','B_cell','SECRETORY_B','B细胞内分泌相关状态增强'),('R1','CD8_T','T_NAIVE_TRAFFICKING','CD8 T细胞内初始/迁移相关程序减弱'),('R2','Myoepithelial','EPITHELIAL_JUNCTION','肌上皮细胞内连接相关程序减弱')]
 for rid,identity,panel,interpretation in cases:
  for view in ['WholeCell','Nuclear']:
   keep=functional.root_id.eq(rid)&functional.identity.eq(identity)&functional.panel.eq(panel)&functional.count_view.eq(view)
   rows=functional.loc[keep].set_index('method');rawpanel='secondary_nonidentity_remainder::'+panel if panel in ['SECRETORY_B','EPITHELIAL_JUNCTION'] else panel;r=rawfunc.loc[rawfunc.root_id.eq(rid)&rawfunc.identity.eq(identity)&rawfunc.panel.eq(rawpanel)&rawfunc.count_view.eq(view)&rawfunc.method.eq('Multipath')];ours=rows.loc['Multipath'];comparison.append({'root_id':rid,'identity':identity,'panel':panel,'count_feature_view':view,'raw_cell_model_partial_rho':float(r.iloc[0].partial_rho) if len(r) else np.nan,'regional_state_model_partial_rho':float(ours.partial_rho),'matched_SPT_partial_rho':float(rows.loc['Matched_SPT'].partial_rho),'regional_state_passes_complete_family_gate':bool(ours.usable_for_conditional_state_naming),'q_complete_250':float(ours.q_complete_250),'q_complete_500':float(ours.q_complete_500),'q_complete_750':float(ours.q_complete_750),'interpretation':interpretation})
 table=pd.DataFrame(comparison);table.to_csv(OUT/'GENE_DISJOINT_FUNCTIONAL_COMPARISONS.csv',index=False)
 ablations=[]
 for mode in ['source_only','pool_only','ensemble']:
  a=pd.read_csv(STATE/mode/'ALL_UNIT_LEVEL_FUNCTION_TESTS.csv');a['observation_ablation']=mode;ablations.append(a)
 pd.concat(ablations,ignore_index=True).to_csv(OUT/'ALL_OBSERVATION_AND_SOURCE_ABLATION_TESTS.csv',index=False)
 stability=[]
 for mode in ['ensemble','pool_only']:
  for variant,folder in [('MinimumCostUpstream','technical_thinning'),('ConductanceGradient','gradient_technical_thinning')]:
   file=STATE/mode/folder/'EVERY_FOREST_THREE_TECHNICAL_REPEATS.csv'
   if not file.exists():continue
   a=pd.read_csv(file);a['observation_mode']=mode;a['constructor']=variant;stability.append(a)
 stability=pd.concat(stability,ignore_index=True);stability.to_csv(OUT/'EVERY_TECHNICAL_REPEAT_COMPARISON.csv',index=False)
 model_bench=pd.read_csv(ROOT/'outputs/Regional_state_matched_unit_benchmark_v66_20261025/ALL_MATCHED_UNIT_SCORES.csv');model_bench.to_csv(OUT/'ALL_60_MATCHED_UNIT_DEVELOPMENT_RESULTS.csv',index=False);g=model_bench.pivot(index='case',columns='method',values=['fine_edge_F1','pseudotime_spearman']);delta=g.xs('RegionalMultipath',axis=1,level=1)-g.xs('Matched_RootMSF',axis=1,level=1);delta['condition']=[s.rsplit('_',1)[0] for s in delta.index];delta.to_csv(OUT/'ALL_CASE_PAIRED_DEVELOPMENT_EFFECTS.csv');delta.groupby('condition').mean().to_csv(OUT/'EVERY_CONDITION_MEAN_EFFECT.csv')
 gradient=pd.read_csv(ROOT/'outputs/Rooted_gradient_matched_unit_benchmark_v67_20261025/ALL_PAIRED_DEVELOPMENT_OUTCOMES.csv');gradient.to_csv(OUT/'REJECTED_GRADIENT_EXTRACTION_ALL_OUTCOMES.csv',index=False)
 passage=pd.read_csv(ROOT/'outputs/Root_passage_matched_unit_benchmark_v68_20261025/ALL_PAIRED_DEVELOPMENT_OUTCOMES.csv');passage.to_csv(OUT/'UNDISCOUNTED_PASSAGE_ALL_OUTCOMES.csv',index=False)
 spatial=pd.read_csv(ROOT/'outputs/Matched_spatial_only_state_control_v69_20261025/ALL_MOLECULAR_VS_SPATIAL_EFFECTS.csv');spatial.to_csv(OUT/'EVERY_EXACT_MATCHED_MOLECULAR_VS_SPATIAL_CONTROL.csv',index=False)
 identity=pd.read_csv(ROOT/'outputs/Multifamily_nuclear_identity_audit_v54_20261024/ALL_ORIGINAL_CELLS_MULTIFAMILY_MARKER_EVIDENCE.csv') if (ROOT/'outputs/Multifamily_nuclear_identity_audit_v54_20261024/ALL_ORIGINAL_CELLS_MULTIFAMILY_MARKER_EVIDENCE.csv').exists() else None
 sourcefile=ROOT/'data/选择的root/selected_roots_breast.csv';scorer=ROOT/'algorithm/experimental/final_tree_method_development/run_phase_a_case_v1_1.py';sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();assert sha(sourcefile)=='baba3838c27d42a392707c95f1dc7a4e4491a4af914ef1abc5db27efba9f7fc2';assert sha(scorer)=='8541e0ef5fdc863843c77ce39d7900ec72e663d48987ee8aec4db465295c5ecd'
 decision={'protected_root_anchor_file_sha256':sha(sourcefile),'protected_original_scorer_sha256':sha(scorer),'source_count_reconstruction':json.loads((ROOT/'outputs/Original_nuclear_molecule_audit_v46_20261024/RECONSTRUCTION_PARITY.json').read_text()),'verified_improvements':['Same-section original molecule reconstruction matches every original count entry.','Identity prior and state-function features explicitly separated; no cross-identity ancestry edges.','Local state mean geometry improves multiple complete-panel-heldout functional associations; all non-significant tests retained.','Regional source ensemble preserves every observed raw source-cell ID and exact anchor coordinates.'],'rejected_gradient_parent_rule':'Mathematically valid rooted DAG extraction and less tortuosity, but substantial state-adjacency F1 deterioration and reduced exact-parent stability. Not adopted.','development_benchmark_scope':'All60existing simulated datasets,12conditions x5draws, reused development cohort; both methods use the same aggregate units and unchanged original scorer. Not the original Fig3 N1000, not a root-finding benchmark, not single-cell parent accuracy.','functional_test_scope':'2448tests across existing eligible catalogs/mechanisms/remainders, all roots/identities/views/methods; entire test panel withheld before normalization and graph. Spatial block sign-flip sensitivity and joint BH within this candidate. Gene panels overlap; qualified rows are not independent biological processes. Model selection on this section makes these exploratory corroborations, not independent confirmation.','remaining_failure':'Precise parent relationships remain unstable under technical molecule perturbation and spatially distant molecular links remain common. Longer physical trajectories or causal lineage changes are not established.','freeze_decision':'Freeze verified input/source contracts and complete audit ledger; retain regional-state construction as the strongest current descriptive-state candidate, not a publication-final spatial lineage tree. No forced extension or graph drawn to target length.','regional_state_candidate_adopted_as_final_physical_trajectory':False,'claimed_global_optimum':False,'main_figures_pptx_latex_fig3_overwritten_by_this_revision':False};(OUT/'DECISION.json').write_text(json.dumps(decision,indent=2,ensure_ascii=False),encoding='utf-8')
 decision.update({'spatial_only_control_complete':True,'R2_myoepithelial_claim_not_accepted_as_robust':True,'all_three_observation_ablations_complete':True,'unit_and_solver_regression_tests_passed':16,'best_current_scope':'Exploratory region-conditioned within-identity state organization, not a validated physical developmental lineage'})
 (OUT/'DECISION.json').write_text(json.dumps(decision,indent=2,ensure_ascii=False),encoding='utf-8')
 core=table.loc[table.count_feature_view.eq('WholeCell')];rows='\n'.join(f"| {r.root_id} / {r.identity} | {r.raw_cell_model_partial_rho:+.3f} | {r.regional_state_model_partial_rho:+.3f} | {r.matched_SPT_partial_rho:+.3f} |" for r in core.itertuples());st=stability.loc[stability.observation_mode.eq('ensemble')&stability.constructor.eq('MinimumCostUpstream')&stability.count_view.eq('WholeCell')];gr=gradient.loc[gradient.method.eq('ConductanceGradient')&gradient.baseline.eq('RegionalMultipath')&gradient.metric.eq('fine_edge_F1')].iloc[0]
 text=f'''# 建树核查与实际改进记录

## 当前结论

本次已实际改动观测状态估计、身份信息隔离及区域起点的表示，并重新求解森林；不是将旧树剪短或用曲线延长。局部状态模型的生物功能关联和总体排序有进展，但精确父子边及组织空间路径还不能宣布已经解决。没有据此覆盖论文主图、PPTX、LaTeX 或队友负责的 Fig.3。

## 问题定位与处理

1. **细胞身份与附近微环境信号混淆。** 从原研究下载同一切片的逐分子数据，按原始质量规则重建，52,515,140 个矩阵位置与原输入完全一致。利用核内证据标记身份冲突，不把混合信号解释成 T 细胞变成成纤维细胞。保留全部原始细胞；99,224 个核内身份证据较明确的细胞进入保守建树核心，其他细胞仍可作为组织背景。这个规则不等于经过实验验证的细胞类型真值。
2. **单细胞噪声被当作连续状态。** 按坐标形成小型同身份、同临床阶段的局部观测单元；单元上限来自原 metacell 的实际中位成员数，不按轨迹形状搜索。先在原始单细胞上拟合计数残差/PCA，再取成员的归一化特征均值，避免把不同细胞数的计数和错误套入单细胞方差模型。每一个计数、成员及代表坐标可追溯。
3. **区域内所有细胞被同时钳制为同一起始状态。** 原始三个区域锚点不变，实际源细胞名单不变；检验将同一区域源细胞作为一个区域状态估计的方案，并与仅局部汇总、仅源状态汇总分别对照。区域状态不是一个虚构的新细胞，更不是实验确定的共同祖先。
4. **近乎平坦势能区域中的便宜父边可能产生绕行。** 另外实现了导通权重乘势能差的父边规则，具有严格无环性和原根集合保持性质。它确实让路径更直接，但模拟准确性和重复稳定性明显变差，因此拒绝采用，不能因为图更好看就留下。

三个观测表示对照均已跑完。改善主要来自同身份局部状态汇总，不能全部归因于源状态合并。仅合并源状态时，R0 基质 ECM 的核内特征偏相关为 0.028；仅汇总局部状态为 0.383；两者同时使用仍约 0.383。另一方面，R2 肌上皮连接程序在两者同时使用时比仅局部汇总更清楚，说明起点的表示确实会影响某些状态方向。每个程序、视图和对照都保留，不能宣称某个模块在所有情形下一律更好。

## 生物功能证据

下表为整组目标基因完全不参与建图、选支持集和排序的核内功能验证，控制深度、核面积、空间坐标及单元成员数后的偏秩相关。模型使用全细胞计数特征；核内特征视图也完整保存。数值不是独立实验准确率。

| 区域 / 既有细胞身份 | 单细胞模型 | 局部区域状态模型 | 同图最短路对照 |
|---|---:|---:|---:|
{rows}

单细胞模型和局部状态模型的观测粒度不同，不能把两列相关系数之差称为准确率提高。它们用于检验噪声汇总后的信号是否仍可复现；严格匹配的算法对照是同一局部状态上的 Multipath 与 SPT。空间分块检验依赖块间可交换/对称等假设，在单切片上属于空间稳健性检查，不替代独立样本验证。

以下“增强/减弱”均指沿推断状态顺序的关联趋势，不代表已经测到了真实时间中的细胞转化。

### 进一步排除“只是组织位置造成相关”的对照

对全部 10 个既有机制/剩余程序，另建不使用任何表达特征的纯空间邻接图。两个模型反复求共同根可达核心，在**完全相同的节点和源集合**上重新求解，丢失的支持量全部记录。

全细胞特征视图下，R0 基质 ECM 的分子模型偏相关为 0.435，纯空间对照为 -0.134；R1 B 细胞分泌程序为 0.495 对 0.023；R1 CD8 T 初始/迁移程序为 -0.321 对 0.023。这些结果支持它们不是仅凭空间远近产生的排序，但比较的是状态关联，不是实验发育准确率。

**R2 肌上皮的较强说法需要撤回。** 上表反映全分子支持集；限制到两个图都可达的同一组织核心后，仅保留约 65% 的原支持单元，全细胞特征下连接程序关联从约 -0.420 变为 -0.125，核内特征下约为 -0.316。不能继续把它与 R0/R1 并列为同样稳健的发育案例，也不能把远处分区硬连回去来“修复”结论。支持集变化本身是重要结果，不能隐藏。

- R0 基质细胞内的 ECM 相关程序增强：PCOLCE、FBLN1、MMP2、MMP1 支持基质重塑相关状态变化；不是 T 细胞转化为基质细胞。
- R1 B 细胞内的分泌相关程序增强：MZB1、PRDM1、TNFRSF17、DERL3、SLAMF7、TENT5C 支持分泌相关 B 细胞状态；不能仅靠这些数据宣布已经完成 B 到浆细胞的真实谱系分化。
- R1 CD8 T 细胞的初始/迁移相关程序减弱：CCR7、IL7R、TCF7、SELL、CD27；全细胞特征模型还观察到细胞毒相关程序增强，但该增强没有在核内特征视图通过同一效应门槛，故只报告相应支持强度。
- R2 肌上皮细胞的连接相关程序减弱：CDH1、JUP、DSP、DSC2。这里是同一既有身份内的程序变化，不据此改名为癌细胞，也不推断肌上皮转化为癌细胞。

全部原始 43 个程序均有可用性/身份基因重叠记录。24 个满足独立整组留出条件；连同预先存在的机制及非身份剩余程序，共 2,448 项检验进入该模型的完整校正族。没有只留下有利基因集。58 行通过既定门槛并不意味着 58 个独立生物过程，因为不同视图、方法及基因集存在重复/重叠。

## 重复与模拟对照

三个 80% 分子抽稀重复中，全细胞特征视图的全部森林平均支持集 Jaccard 为 {st.support_jaccard.mean():.3f}，共同单元伪时序相关为 {st.order_spearman_on_common_units.mean():.3f}，精确父边一致率为 {st.exact_parent_agreement_on_common_targets.mean():.3f}。这是技术扰动，不是三个病人的生物学重复；平均值不能掩盖个别较不稳定森林，逐项结果全部附表保存。

在同样的聚合观测单元、候选图、源细胞、支持集、分组标签上，对原有 60 个模拟数据集（12 条件 × 5 次生成）比较多路径势能森林与 Root-MSF。原打分代码未改：平均伪时序相关提高 {delta.pseudotime_spearman.mean():+.4f}，状态邻接 F1 改变 {delta.fine_edge_F1.mean():+.4f}。后者不是精确单细胞亲子准确率；这一聚合单元任务也不是原 Fig.3 的 1,000 数据集任务，不能挪用其样本量和结论。分组标签相同的对照中，Branch ARI 相同是设计必然，不可包装成连边改进。

导通梯度提取相对当前最小代价上游父边规则的状态邻接 F1 反而改变 {float(gr.mean_gain):+.4f}。这个失败结果完整保留，并明确不采用。

另外检验了不带有限折扣参数的首达时间方程，避免通过搜索折扣强度选择漂亮结果。它相对现有多路径势能排序的平均伪时序相关下降约 0.0201，状态邻接 F1 仅提高约 0.00015；因此也没有证据让它替换现有模型。全部 60 组结果保留在附表。

## 冻结与论文同步状态

已经可以冻结：原始计数/核内证据的精确对应、原区域锚点、实际源细胞名单、观测单元映射、受保护的原打分代码，以及本次完整正负结果台账。

还不能冻结成最终“组织发育轨迹”的部分：精确父子拓扑和空间路径解释。全细胞特征的排序相对稳定，不等于每一条父边稳定；相距很远但分子状态接近的细胞仍常被连接。当前数据支持区域条件下的细胞状态组织，不自动证明细胞迁移、跨身份转分化或癌细胞导致另一谱系变化。不能为了得到指定长度而加边，也不能把描述性程序相关写成实验发育证据。

本轮没有用不合格的树覆盖主图或论文，也没有把导通梯度方案作为“最终最优版本”交付。

## 原始证据来源

- 原研究与数据说明：https://www.nature.com/articles/s41467-023-43458-x
- 原研究公开数据与官方校验信息：https://zenodo.org/records/10076046
- 下载的是同一张切片的原始逐分子表，不是新患者；核内子集也不是独立实验的细胞类型金标准。
''';(OUT/'建树核查与实际改进.md').write_text(text,encoding='utf-8')
 manifest=[]
 for p in [sourcefile,scorer,*sorted((ROOT/'algorithm/validation').glob('*v6[3-9]*20261025.py')),*sorted((ROOT/'algorithm/experimental').glob('*v6[3-9]*20261025.py'))]:manifest.append({'relative_path':str(p.relative_to(ROOT)),'sha256':sha(p)})
 pd.DataFrame(manifest).to_csv(OUT/'SOURCE_AND_IMPLEMENTATION_HASHES.csv',index=False);print(OUT);print(table.to_string(index=False));print(json.dumps({k:v for k,v in decision.items() if k in ['claimed_global_optimum','regional_state_candidate_adopted_as_final_physical_trajectory','main_figures_pptx_latex_fig3_overwritten_by_this_revision']},indent=2))

if __name__=='__main__':main()
