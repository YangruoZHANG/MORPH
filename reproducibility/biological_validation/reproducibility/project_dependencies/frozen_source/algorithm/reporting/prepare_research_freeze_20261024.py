"""Assemble one auditable current research result, without claiming submission.

Clean data fields prevent historical heuristic identities or display hubs from
being reused downstream. Original root selection/scoring/old releases stay
untouched. Stage knowledge and regional-anchor semantics are explicit inputs.
"""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='2'
from pathlib import Path
import sys,json,hashlib,shutil
import numpy as np
import pandas as pd
import anndata as ad
from scipy import sparse
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'algorithm/experimental'))
from niche_conditioned_identity_forests_v15_20261023 import load,IDENTITIES
from cell_resolved_multipath_v14_20261023 import support_sets,constructors
from stage_admissible_epithelial_v16_20261023 import stage_fit
OUT=ROOT/'outputs/NicheForest_current_research_freeze_20261024'
PANELS=ROOT/'outputs/Niche_program_validation_v16_20261024'
DISPLAY=[('R0','Stromal','secondary_curated::STROMAL_REMODELLING'),
         ('R1','B_cell','secondary_curated::SECRETORY_B'),
         ('R2','Malignant_epithelial','secondary_curated::BASAL_IDENTITY')]

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def run():
 for folder in ['data','forest','evidence','panels','manuscript','_build','code','native_inputs']:(OUT/folder).mkdir(exist_ok=True,parents=True)
 raw,counts,obs,roots=load()
 # Retain original root labels as audit-only heuristic metadata, not cell truth.
 roots=roots.rename(columns={'root_type':'upstream_exploratory_type_not_ground_truth'})
 roots.to_csv(OUT/'data/CANONICAL_SPATIAL_ANCHORS.csv',index=False)
 original_roots=pd.read_csv(ROOT/'data/选择的root/selected_roots_breast.csv')
 np.testing.assert_allclose(roots[['x','y']].to_numpy(),original_roots[['x','y']].to_numpy(),atol=0,rtol=0)
 cells=pd.read_csv(ROOT/'outputs/Manuscript_method_biology_alignment_20261022/RAW_CELLS_WITH_PUBLISHED_ANNOTATIONS.csv',dtype={'cell_name':str})
 clean=cells[['cell_name','spatial_x','spatial_y','published_cell_type']].copy();clean['raw_row']=np.arange(len(clean));clean['identity']=clean.published_cell_type.map(IDENTITIES)
 mapping=pd.read_csv(ROOT/'NicheForest_v7_4_6_all7_reproduction_bundle/data/xenium_breast/cell_cluster_mapping.csv',dtype={'cell':str})
 cluster=mapping.set_index('cell').cluster.reindex(clean.cell_name).to_numpy();assert pd.notna(cluster).all()
 clean['fixed_graph_partition']=cluster
 clean.to_csv(OUT/'data/PUBLISHED_CELL_METADATA.csv',index=False)
 modelobs=obs[['cell_name','spatial_x','spatial_y','published_cell_type','identity','raw_row']].copy();modelobs.to_csv(OUT/'data/MODEL_CELL_INPUT.csv',index_label='node_id')
 rawdata=ad.AnnData(X=sparse.csr_matrix(raw.X),obs=clean.set_index('cell_name'));rawdata.var_names=raw.var_names;rawdata.obsm['spatial']=clean[['spatial_x','spatial_y']].to_numpy()
 rawdata.write_h5ad(OUT/'data/BREAST_ORIGINAL_COUNTS.h5ad',compression='gzip')
 matrix=sparse.load_npz(ROOT/'outputs/Niche_conditioned_identity_forests_v15_20261023/CANDIDATE_COSTS.npz')
 sparse.save_npz(OUT/'forest/CANDIDATE_COSTS.npz',matrix)
 fitroots=roots.rename(columns={'upstream_exploratory_type_not_ground_truth':'root_type'})
 support,seed_audit=support_sets(matrix,obs,fitroots);seed_audit.to_csv(OUT/'forest/REGIONAL_SOURCE_AUDIT.csv',index=False)
 nodes=[];edges=[];baseline=[];initial=[];audit=[];affinity=np.zeros((len(obs),3));finalmask=np.zeros((len(obs),3),bool)
 for key,item in support.items():
  rid,identity=key;j=int(rid[-1]);allfit=constructors(matrix,item)
  fit=stage_fit(matrix,obs,item) if identity=='Malignant_epithelial' else allfit
  if fit is None:continue
  ids=fit['nodes'];parent=fit['parent_local'];tau=fit['tau'];finalmask[ids,j]=True
  for node,p in item['membership'].items():affinity[node,j]=p
  frame=modelobs.iloc[ids].copy();frame['node_id']=ids;frame['root_id']=rid;frame['pseudotime']=tau/(max(tau) or 1)
  frame['potential_distance']=tau;frame['is_source_cell']=parent<0;frame['initial_region_affinity']=[item['membership'][int(i)] for i in ids]
  frame['annotation_stage_prior']=identity=='Malignant_epithelial';nodes.append(frame)
  for v,p in enumerate(parent):
   if p>=0:edges.append({'root_id':rid,'identity':identity,'source':int(ids[p]),'target':int(ids[v]),'cost':float(matrix[ids[p],ids[v]]),'delta_tau':float(tau[v]-tau[p])})
  baseparent=fit['SPT_parent_local'];basetau=fit['SPT_tau']
  for v,p in enumerate(baseparent):
   if p>=0:baseline.append({'root_id':rid,'identity':identity,'source':int(ids[p]),'target':int(ids[v]),'tau_source':float(basetau[p]),'tau_target':float(basetau[v])})
  for v,p in enumerate(allfit['SPT_parent_local']):
   if p>=0:initial.append({'root_id':rid,'identity':identity,'source':int(allfit['nodes'][p]),'target':int(allfit['nodes'][v])})
  assert len(edges)>=0 and (tau[parent>=0]>tau[parent[parent>=0]]).all()
  assert len(ids)-int((parent<0).sum())==int((parent>=0).sum())
  assert all(obs.identity.iloc[ids[v]]==obs.identity.iloc[ids[p]] for v,p in enumerate(parent) if p>=0)
  audit.append({'root_id':rid,'identity':identity,'n_nodes':len(ids),'n_source_cells':len(fit['seeds']),'n_edges':int((parent>=0).sum()),
   'matched_SPT_replaced_parents':int(np.sum(parent!=baseparent)),
   'stage_prior_input':identity=='Malignant_epithelial','source_stage':fit.get('source_stage'),
   'removed_unreachable_after_stage_prior':fit.get('unreachable_n',0),
   'linear_residual':fit.get('residual',fit.get('relative_linear_residual'))})
  print('Freeze exact forest',key,len(ids),flush=True)
 node=pd.concat(nodes,ignore_index=True);edge=pd.DataFrame(edges)
 masked=affinity*finalmask;normalized=masked/np.maximum(masked.sum(1,keepdims=True),1e-12)
 node['structural_root_affinity']=[normalized[int(n),int(r[-1])] for n,r in zip(node.node_id,node.root_id)]
 node.to_csv(OUT/'forest/FINAL_NODE_ASSIGNMENTS.csv',index=False);edge.to_csv(OUT/'forest/FINAL_DIRECTED_EDGES.csv',index=False)
 pd.DataFrame(baseline).to_csv(OUT/'forest/MATCHED_STAGE_ADMISSIBLE_T0_SPT_EDGES.csv',index=False)
 pd.DataFrame(initial).to_csv(OUT/'forest/UNCONSTRAINED_INITIAL_T0_SPT_EDGES.csv',index=False)
 pd.DataFrame(audit).to_csv(OUT/'forest/FOREST_AUDIT.csv',index=False)
 prior=modelobs[['cell_name','identity','raw_row']].copy();prior['node_id']=np.arange(len(obs))
 for j in range(3):prior[f'R{j}_initial_affinity']=affinity[:,j];prior[f'R{j}_final_structural_affinity']=normalized[:,j]
 prior.to_csv(OUT/'forest/ROOT_AFFINITIES.csv',index=False)
 # Original partitions unchanged, but their actual published identities are mixed.
 composition=pd.crosstab(clean.fixed_graph_partition,clean.published_cell_type,normalize='index')
 composition.to_csv(OUT/'evidence/PUBLISHED_IDENTITY_BY_FIXED_GRAPH_PARTITION.csv')
 composition.reindex(['C13','C00','C21']).to_csv(OUT/'evidence/ROOT_PARTITION_IDENTITY_MIXTURE.csv')
 tests=pd.read_csv(PANELS/'ALL_PROGRAM_TESTS.csv');rows=[]
 for rid,identity,program in DISPLAY:
  row=tests.loc[tests.root_id.eq(rid)&tests.identity.eq(identity)&tests.program.eq(program)&tests.method.eq('Multipath')].iloc[0]
  assert bool(row.usable_for_naming)
  rows.append({'root_id':rid,'identity':identity,'program':program,'partial_rho':row.partial_rho,'q_all_spatial_scales_max':max(row.q_250,row.q_500,row.q_750),
    'display_selection':'Illustrative identity-concordant supported secondary program, selected from fully reported program family; not an independent model-win example'})
 pd.DataFrame(rows).to_csv(OUT/'evidence/ILLUSTRATIVE_CASES.csv',index=False)
 for name in ['ALL_PROGRAM_TESTS.csv','LOCKED_PROGRAM_CATALOG.csv','FULL_DATA_DESCRIPTIVE_TRENDS.csv','FULL_DATA_PROGRAM_DECILES.csv','WITHHELD_GENE_MANIFEST.csv','PROTOCOL.json']:
  shutil.copy2(PANELS/name,OUT/'evidence'/('PROGRAM_'+name if name=='PROTOCOL.json' else name))
 sources={
 'ordering_confirmation':ROOT/'outputs/Multipath_ordering_v10_confirmation_20261023',
 'original_metric_confirmation':ROOT/'outputs/Current_constructor_original_metrics_20261024',
 'context_validation':ROOT/'outputs/Cell_resolved_context_v17_20261024',
 'cell_graph_stability':ROOT/'outputs/Niche_conditioned_identity_forests_v15_20261023',
 'stage_stability':ROOT/'outputs/Epithelial_stage_stability_20261024',
 'grid_failure_sensitivity':ROOT/'outputs/Full_chain_sensitivity_v13_20261023',
 'coarse_state_abstention':ROOT/'outputs/Supported_state_partitions_v12_20261023'}
 for label,source in sources.items():
  target=OUT/'evidence'/label;target.mkdir(exist_ok=True)
  for f in source.glob('*'):
   if f.is_file() and f.suffix.lower() in ['.json','.csv'] and not f.name.endswith('.partial.csv'):
    if label=='cell_graph_stability' and f.name not in ['MOLECULE_THINNING_STABILITY.csv','ALL_IDENTITY_FOREST_AUDITS.csv','PROTOCOL.json']:continue
    shutil.copy2(f,target/f.name)
 literature=ROOT/'outputs/End_to_end_method_audit_20261023/literature/VERIFIED_SOURCE_MANIFEST.json'
 if literature.exists():shutil.copy2(literature,OUT/'evidence/VERIFIED_LITERATURE_MANIFEST.json')
 # Copy local author code only; third-party packages are declared as dependencies.
 needed=[
 'algorithm/experimental/cell_resolved_multipath_v14_20261023.py','algorithm/experimental/niche_conditioned_identity_forests_v15_20261023.py',
 'algorithm/experimental/stage_admissible_epithelial_v16_20261023.py','algorithm/experimental/root_region_state_forest_v5_20261023.py',
 'algorithm/experimental/rebuild_local_multiroot_forest_20261023.py','algorithm/experimental/test_external_field_coupling_20261023.py',
 'algorithm/experimental/test_receptor_gated_context_v11_20261023.py',
 'algorithm/validation/validate_niche_programs_v16_20261024.py','algorithm/validation/test_cell_resolved_context_v17_20261024.py',
 'algorithm/validation/test_multipath_invariants_20261024.py','algorithm/validation/score_current_constructor_with_original_metrics_20261024.py',
 'algorithm/validation/run_paper_baseline_adapter_smoke.py','algorithm/validation/run_native_regional_comparison_20261024.py',
 'algorithm/experimental/run_matched_metacell_baselines_20261023.py']
 for rel in needed:
  target=OUT/'code'/rel;target.parent.mkdir(exist_ok=True,parents=True);shutil.copy2(ROOT/rel,target)
 for dirname in ['final_tree_method_development','cross_trajectory_gold_standard']:
  source=ROOT/'algorithm/experimental'/dirname;target=OUT/'code/algorithm/experimental'/dirname
  for f in source.rglob('*.py'):
   destination=target/f.relative_to(source);destination.parent.mkdir(exist_ok=True,parents=True);shutil.copy2(f,destination)
 simulator=ROOT/'outputs/Fig3_teammate_reproduction_20261015/NicheForest_Fig3_Reproduction/simulate/make_multiorigin_spatial.py'
 (OUT/'code/simulate').mkdir(exist_ok=True);shutil.copy2(simulator,OUT/'code/simulate/make_multiorigin_spatial.py')
 original_score=ROOT/'algorithm/experimental/final_tree_method_development/run_phase_a_case_v1_1.py'
 registry={
 'release':'20261024 regional identity-conditioned research freeze',
 'model_scope':'Observed within-identity states conditional on fixed spatial root regions; a regional source is not an inferred common ancestor of its different cell identities.',
 'root_coordinates_unchanged':True,'original_root_csv_sha256':sha(ROOT/'data/选择的root/selected_roots_breast.csv'),
 'original_scoring_unchanged':True,'original_scoring_sha256':sha(original_score),
 'upstream_root_type_label':'Exploratory metadata, contradicted by mixed original-study identity compositions; never used as a lineage restriction.',
 'obsolete_identity_fields':'Heuristic cell_type_coarse/fine and old metacell proxy IDs are deliberately absent from canonical frozen metadata.',
 'n_raw_cells':raw.n_obs,'n_measured_genes':raw.n_vars,'n_model_cells':len(obs),'n_final_unique_cells':int(node.node_id.nunique()),
 'n_root_identity_forests':len(audit),'n_root_cell_assignments':len(node),'n_directed_edges':len(edge),
 'clinical_stage_prior':'Input for malignant epithelial cells only, not a validated accuracy outcome; no clinical stage prior for immune/stromal graphs.',
 'n_accepted_context_rewirings':0,'context_interpretation':'210 registered T-recipient LR hypotheses, none passed; no causal promotion/inhibition or T-to-stroma/cancer conversion claimed.',
 'programs':53,'n_tests_per_method':int(tests.method.eq('Multipath').sum()),'n_qualified_program_group_associations':int((tests.method.eq('Multipath')&tests.qualified).sum()),
 'interpretation_guard':'Statistical program associations do not change cell identity. Cross-lineage signature names, hormone-pathway labels in a targeted panel, and sample-annotation purity are not independent proof of fate or mechanism.',
 'discrete_branches':'No assertion of seven stable new biological branches; continuous cell-state ordering and descriptive program bins are distinct from validated branch endpoints.',
 'best_tested_claim':'Selected for conditional ordering/technical stability and biological admissibility within the registered comparisons. No universal biological optimality claim.',
 'analysis_freeze_complete':True,'publication_ready':False,
 'publication_dependency':'Fig3 teammate must replace legacy constructor-specific benchmark graphics using the supplied current adapter/results; original Fig3 artwork remains unchanged. Independent ancestry/causal claims cannot be added from these snapshot data.',
 'fig3_artwork_modified':False,'historical_failed_gates_overwritten':False}
 (OUT/'SINGLE_SOURCE_REGISTRY.json').write_text(json.dumps(registry,indent=2,ensure_ascii=False),encoding='utf-8')
 pd.DataFrame([{'file':str(p.relative_to(OUT)),'sha256':sha(p),'bytes':p.stat().st_size} for p in sorted(OUT.rglob('*')) if p.is_file() and p.name!='SOURCE_SHA256.csv']).to_csv(OUT/'SOURCE_SHA256.csv',index=False)
 print(json.dumps(registry,indent=2,ensure_ascii=False),flush=True)

if __name__=='__main__':run()
