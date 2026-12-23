"""Evidence ledger and real-parent invariants, without a paper-final flag."""
import json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/Checked_state_algorithm_revision_20261024'
BASE=ROOT/'outputs/NicheForest_current_research_freeze_20261024'

def main():
 OUT.mkdir(parents=True,exist_ok=True)
 depth=pd.read_csv(ROOT/'outputs/Count_aware_program_revision_v33_20261024/real_depth_sensitivity/FROZEN_CLASSIFIER_DEPTH_SENSITIVITY.csv')
 depth_summary=depth.groupby(['root_id','identity','method'],as_index=False).agg(n_trials=('technical_seed','size'),mean_assignment_change=('assignment_change_fraction','mean'),mean_ARI=('partition_ARI_to_original','mean'))
 depth_summary.to_csv(OUT/'REAL_TECHNICAL_DEPTH_STABILITY.csv',index=False)
 controls=[]
 for tag,path in [('Multinomial','outputs/Count_evidence_state_revision_v37_20261024/controls/ALL_SCORES.csv'),('Negative_binomial','outputs/Overdispersed_state_controls_v41_20261024/ALL_SCORES.csv')]:
  a=pd.read_csv(ROOT/path);metric='ARI' if tag=='Negative_binomial' else 'ARI_to_truth'
  g=a.groupby(['mode','method'],as_index=False).agg(n=('seed','size'),multistate_calls=('multistate_call','sum'),mean_ARI=(metric,'mean'));g['observation_control']=tag;controls.append(g)
 pd.concat(controls).to_csv(OUT/'ALL_MECHANISM_CONTROL_SUMMARIES.csv',index=False)
 hold=[]
 for file in sorted((ROOT/'outputs/Count_evidence_state_revision_v37_20261024/molecule_holdout/R1_B_cell').glob('*/AUDIT.json')):hold.append(json.loads(file.read_text()))
 assert len(hold)==3
 pd.DataFrame(hold).to_csv(OUT/'R1_FRESH_MOLECULE_HOLDOUT.csv',index=False)
 obs=pd.read_csv(BASE/'data/MODEL_CELL_INPUT.csv');graph=sparse.load_npz(BASE/'forest/CANDIDATE_COSTS.npz');real=[]
 for rid,identity in [('R0','Stromal'),('R1','B_cell'),('R2','Malignant_epithelial')]:
  folder=ROOT/f'outputs/Count_aware_program_revision_v33_20261024/real_data/{rid}_{identity}'
  frame=pd.read_csv(folder/'NODE_ASSIGNMENTS.csv');edges=pd.read_csv(folder/'PARENT_EDGES.csv');lookup=frame.set_index('node_id');ids=frame.node_id.to_numpy(int)
  assert len(np.unique(ids))==len(ids) and edges.target.is_unique
  coordinate_error=float(np.max(np.abs(frame[['spatial_x','spatial_y']].to_numpy()-obs.iloc[ids][['spatial_x','spatial_y']].to_numpy())))
  # Permit only decimal CSV round-trip machine error, never cell displacement.
  assert coordinate_error<=1e-10,coordinate_error
  u=edges.source.to_numpy(int);v=edges.target.to_numpy(int)
  assert (lookup.loc[u].potential_distance.to_numpy()<lookup.loc[v].potential_distance.to_numpy()).all()
  assert (np.asarray(graph[v,u]).ravel()>0).all()
  actual_sources=set(ids)-set(v);declared_sources=set(frame.loc[frame.is_source_cell,'node_id'].astype(int));assert actual_sources==declared_sources
  assert all(x in lookup.index for x in u)
  if identity=='Malignant_epithelial':
   stage=lookup.published_cell_type.map({'DCIS_1':0,'DCIS_2':0,'Invasive_Tumor':1,'Prolif_Invasive_Tumor':1})
   assert (stage.loc[u].to_numpy()<=stage.loc[v].to_numpy()).all()
  real.append({'root_id':rid,'identity':identity,'n_cells':len(ids),'n_edges':len(edges),'n_regional_sources':len(actual_sources),'actual_parent_changes':int((edges.source!=edges.initial_source).sum()),'actual_coordinates_preserved':True,'max_coordinate_CSV_roundtrip_error_um':coordinate_error,'regional_source_set_preserved':True,'strict_order_and_no_cycles':True,'all_edges_original_candidates':True,'original_single_root_cell_semantics_proven':False})
 pd.DataFrame(real).to_csv(OUT/'REAL_PARENT_INVARIANTS.csv',index=False)
 audit=pd.read_csv(ROOT/'outputs/Matched_reference_annotation_audit_v40_20261024/REFERENCE_AND_TARGET_MARKER_CODETECTION.csv')
 joint=audit.loc[audit.population.eq('R0_b1')&audit.panel.eq('T_and_Stromal_both_at_least2')].iloc[0]
 status={'component':'Count-aware states with explicit one-state alternative','component_engineering_validation_completed':True,'whole_constructor_publication_accepted':False,'paper_figures_replaced':False,'prior_figure3_results_modified':False,'automatic_identity_relabeling_performed':False,'R0_b1_n_cells':int(joint.n_cells),'R0_b1_joint_T_stroma_marker_detection_fraction':float(joint.fraction_at_least2_detected_genes),'scope':'Technical robustness and expression-state evidence only; neither developmental ancestry nor physical migration validated. Regional source sets are not the original single root metacells.','real_parent_invariants':real}
 development=ROOT/'outputs/Count_evidence_state_revision_v37_20261024/development/DEVELOPMENT_EFFECTS.csv'
 if development.exists():
  effects=pd.read_csv(development);effects.to_csv(OUT/'FULL_RECONSTRUCTION_DEVELOPMENT_EFFECTS.csv',index=False);status['full_reconstruction_development_completed']=True
  status['whole_reconstruction_development_effects']=effects.to_dict('records')
  status['decision_reason']='Reject promotion of the full revised constructor: full-count branch diagnostic decreases despite better technical state robustness. State classes cannot simply substitute for fate branches.'
 else:status['full_reconstruction_development_completed']=False
 (OUT/'DECISION.json').write_text(json.dumps(status,indent=2),encoding='utf-8')
 manifest=[]
 paths=[ROOT/'data/选择的root/selected_roots_breast.csv',ROOT/'algorithm/experimental/final_tree_method_development/run_phase_a_case_v1_1.py']
 paths+=list((ROOT/'algorithm/experimental').glob('*state_estimator_v37*.py'))+list((ROOT/'algorithm/experimental').glob('*program_estimator_v33*.py'))
 for path in paths:manifest.append({'path':str(path.relative_to(ROOT)),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
 expected_protected=['baba3838c27d42a392707c95f1dc7a4e4491a4af914ef1abc5db27efba9f7fc2','8541e0ef5fdc863843c77ce39d7900ec72e663d48987ee8aec4db465295c5ecd']
 assert [r['sha256'] for r in manifest[:2]]==expected_protected,'Protected original root input or scorer changed.'
 (OUT/'PROTECTED_INPUT_AND_IMPLEMENTATION_SHA256.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
 lines=['# 构树算法实际修改与验收记录（2026-10-24）','','## 结论','','已验证两项状态估计修正：统一计数归一化，以及允许单状态。三组真实细胞的父边确实重建，并核验候选边、区域源细胞、原始坐标及严格单调顺序；不是重新画线。但这些证据尚不能把整个构树模型标为论文最终版。','','## 改了什么，为什么改','','1. 状态模块原来用 raw log1p 计数，候选图却使用 theta100 Pearson 残差。现统一观测模型，防止把测序深度差异直接当成状态差异。没有改变原找根和原打分代码。','2. 原状态选择对足够大的队列只试 K=2..6，没有 K=1。新增加单状态与候选多状态的负二项 profile plug-in BIC 比较；这不是精确贝叶斯因子，也不是生物学分支数。','3. 用原始候选边重新选择父边，源集合和顺序在这一步保持不变。未添加几何绕行点，也未以轨迹长度、分散程度或图片美观为选择目标。','','## 真实数据技术扰动','','冻结各自完整计数下的 PCA/质心分类器，对随机一半细胞将分子保留率降到25%，独立重复3次。以下是标签变化率，不是重新聚类误差或生物重复：','','| 队列 | 原模块 | 计数修正后 |','|---|---:|---:|']
 for rid in ['R0','R1','R2']:
  d=depth_summary.loc[depth_summary.root_id.eq(rid)].set_index('method');lines.append(f"| {rid} | {d.loc['RawLog','mean_assignment_change']:.2%} | {d.loc['CountAware','mean_assignment_change']:.2%} |")
 lines+=['','## 模拟机制对照','','两套观测模型各30个单状态阴性、30个双状态阳性。所有计数和真值已保存，真值不进入拟合。两套阴性中旧模块均30/30强制多分；修正模块均0/30。两套阳性均30/30检出多状态。有限机制对照不能替代真实谱系或全模型验证。','','## R1 新留出检验','','3次新的80/20分子拆分，构建特征、图、根支持、顺序、状态和父边均只使用80%构建分子。祖先状态谱预测增益（每个留出分子）分别为 '+', '.join(f"{r['program_log_score_gain_per_molecule']:+.6f}" for r in hold)+'。','单父细胞预测增益分别为 '+', '.join(f"{r['fine_parent_log_score_gain_per_molecule']:+.6f}" for r in hold)+'。后者并非每次提高，因此不能写成细胞级祖先连接已更准确。三次是同一切片的技术拆分，不是三位患者；未继承旧检验的 q 值。','','## 生物学审计揭示的问题','','R0 名义基质队列中的 b1 共 '+str(int(joint.n_cells))+' 个细胞，'+f"{float(joint.fraction_at_least2_detected_genes):.2%}"+' 同时检出至少2个T身份标记和至少2个基质身份标记。不能直接改标成T细胞，也不能解释为T细胞发育成成纤维细胞。混合信号、分割及注释必须分开处理。','已核对原作者167,780个细胞的原始坐标，最大误差约4.55e-13 µm。配套全转录组参考仅采用27,460个精确条码匹配注释，并仅比较307个双方测到的基因；无标签细胞、缺失标签、参考中未测基因均未填补。参考属于同一研究，不是新独立患者。','','## 根与解释边界','','当前候选模型使用固定空间锚点附近的多个同身份区域源细胞，不是旧P6的单个根metacell。保持锚点坐标不能等同于保持了那个单细胞祖先实体。不能将区域内B/肿瘤/基质状态组织写成原T-like根细胞的跨谱系后代。论文最终建树必须统一这一语义。','现有切片可以支持表达状态与组织位置关联；没有依据声称所有黑色箭头都是真实细胞转化，或证明癌细胞因果性诱导了另一种细胞。','','## 文件与复现','','- 本目录 CSV/JSON：逐项汇总、真实父边不变量、保护文件哈希和决策。','- outputs/Count_evidence_state_revision_v37_20261024/：单状态证据、真实状态及新的分子留出重建。','- outputs/Overdispersed_state_controls_v41_20261024/：完整负二项机制对照计数、真值与结果。','- outputs/Matched_reference_annotation_audit_v40_20261024/：参考条码、探针合并映射、原始几何与标记共检出。','- algorithm/validation/test_count_evidence_state_v37_20261024.py：8项已通过的边界/根/候选边/无环回归测试。','','原研究：https://www.nature.com/articles/s41467-023-43458-x','计数归一化依据：https://doi.org/10.1186/s13059-021-02451-7','','**不会用未通过整体验收的树替换论文图，也不会把技术稳定性包装成发育谱系验证。**']
 if development.exists():
  full=effects.loc[effects['mode'].eq('full')].set_index('metric');stress=effects.loc[effects['mode'].eq('depth_stress')].set_index('metric')
  section=['## 完整构树回测：不通过整体晋级','','修正模块已放回24组既有开发模拟的完整流程，逐个保存原评分器输出，没有只挑效果好的条件。以下均为新减旧：',
   f"- 完整计数：细边F1 {full.loc['fine_edge_F1','mean_gain']:+.6f}；原 branch ARI 诊断 {full.loc['branch_ARI_rootwise','mean_gain']:+.6f}。",
   f"- 深度扰动：细边F1 {stress.loc['fine_edge_F1','mean_gain']:+.6f}；原 branch ARI 诊断 {stress.loc['branch_ARI_rootwise','mean_gain']:+.6f}。",
   '- 顺序和覆盖率在配对方法间未变，这是因为这些模块在配对设计中固定，不能作为新方法提高的证据。',
   '单状态保护改善了阴性对照，但直接把表达状态标签当作命运分支，会丢失部分开发模拟中的分支区分。不能因技术稳定性更好就将整棵树宣布为更优。当前决定：保留已验证的计数归一化修正与状态证据诊断，拒绝将这个完整组合晋级论文最终构树模型。不能为了让回测恢复而反复降低证据门槛。','']
  at=lines.index('## 生物学审计揭示的问题');lines[at:at]=section
 (OUT/'实际改进与生物学核查.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');print(json.dumps(status,indent=2))

if __name__=='__main__':main()
