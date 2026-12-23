"""Copy actual audited results, generate provenance and concrete count examples."""
from pathlib import Path
import sys,json,hashlib,shutil,gzip,ast
import pandas as pd,numpy as np,anndata as ad
from scipy import sparse
O=Path(__file__).resolve().parents[1];R=O.parents[1];A=R/'outputs/biological_consistency_comprehensive_audit_20261125';T=R/'outputs/biological_validation_targeted_followup_20261126';B=R/'outputs/biological_reference_validation_20261121';sys.path.insert(0,str(R/'validation/external_biology'));from run_all import paths
P=paths(R)
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def guards():
 files=list((R/'manuscript').rglob('*.tex'))+list((R/'SUBMISSION_FINAL/manuscript').rglob('*.tex'))
 files+=list((R/'SUBMISSION_FINAL/outputs/NicheForest_state_forests_v70_FROZEN_20261025/algorithm').rglob('*.py'))
 files+=[p for folder in [A,T] for p in folder.glob('*.csv')]
 records=[dict(path=p.relative_to(R).as_posix(),sha256=sha(p),bytes=p.stat().st_size) for p in files]
 (O/'reproducibility/PROTECTED_FILE_BASELINE.json').write_text(json.dumps(records,indent=2),encoding='utf-8');print('Protected files',len(records))
def consolidate():
 for name in ['final_statistics','figure_source_data','main_figures','supplementary_figures','logs','reproducibility']: (O/name).mkdir(exist_ok=True)
 copied=[]
 for label,folder in [('audit',A),('followup',T)]:
  dest=O/'final_statistics'/label;dest.mkdir(exist_ok=True)
  for p in folder.glob('*.csv'):
   if any(s in p.name for s in ['MANIFEST','SOURCE_MANIFEST','file_inventory']):continue
   shutil.copy2(p,dest/p.name);copied.append(dict(source=p.relative_to(R).as_posix(),destination=(dest/p.name).relative_to(O).as_posix(),sha256=sha(p)))
 # Historical B-cell endpoint scores and actual minimal paired-donor inputs are retained.
 dest=O/'reproducibility/historical_inputs';dest.mkdir(exist_ok=True)
 for p in (A/'minimal_statistical_inputs').rglob('*'):
  if p.is_file():d=dest/p.relative_to(A/'minimal_statistical_inputs');d.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,d)
 for rel in ['followup/subject_and_lodo.csv','followup/marker_paired_effects.csv','followup/exclusion_by_gene.csv','r1_gene_disjoint_robustness/four_method_partial_spearman.csv','r1_gene_disjoint_robustness/historical_morph_replay.csv','r1_gene_disjoint_robustness/paired_method_differences.csv','r1_gene_disjoint_robustness/thinning_per_seed.csv']:
  p=B/rel
  if p.exists():d=O/'final_statistics/retained'/rel;d.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,d)
 pd.DataFrame(copied).to_csv(O/'reproducibility/HISTORICAL_RESULT_SOURCE_INDEX.csv',index=False)
 # Formula examples start at actual counts; no template numbers used as inputs.
 core=pd.read_csv(P['core']);op=sparse.load_npz(P['operator']).tocsr();raw=ad.read_h5ad(P['whole']);genes=list(raw.var_names);examples=[];norminfo=[]
 for view in ['WholeCell','Nuclear']:
  counts=sparse.csr_matrix(raw.X) if view=='WholeCell' else sparse.load_npz(P['nuclear']).tocsr();depth=np.asarray(counts.sum(1)).ravel();median=np.median(depth[depth>0]);saved=np.load(B/f'data/state_expression_{view}.npz',allow_pickle=True)['expression']
  norminfo.append(dict(view=view,n_raw_cells=counts.shape[0],n_genes=counts.shape[1],n_retained_core_cells=len(core),n_states=op.shape[0],n_positive_depth=int((depth>0).sum()),median_positive_depth=median,depth_universe='all167780 original cells, before retained-core filtering',normalization='median-depth scaling; NOT CPM'))
  for c,g in [('R0-b0','MMP2'),('R1-b0','MZB1'),('R2-b0','FASN')]:
   n=pd.read_csv(P[c]);state=int(n.node_id.min());row=op.getrow(state);ix=row.indices;rr=core.raw_row.iloc[ix].to_numpy();v=counts[rr,genes.index(g)].toarray().ravel();trans=np.log1p(v*median/np.maximum(depth[rr],1));estimate=float(row.data@trans)
   assert np.isclose(estimate,saved[state,genes.index(g)],atol=1e-12)
   for k in range(len(ix)):examples.append(dict(cohort=c,view=view,state_id=state,gene=g,raw_row=int(rr[k]),core_cell_id=int(ix[k]),raw_gene_count=float(v[k]),raw_cell_panel_depth=float(depth[rr[k]]),positive_depth_median=float(median),scaled_count=float(v[k]*median/max(depth[rr[k]],1)),ln1p_scaled=float(trans[k]),member_weight=float(row.data[k]),metacell_mean=estimate,cached_metacell_mean=saved[state,genes.index(g)]))
 pd.DataFrame(examples).to_csv(O/'figure_source_data/RAW_TO_STATE_NUMERICAL_EXAMPLES.csv',index=False);pd.DataFrame(norminfo).to_csv(O/'final_statistics/EXPRESSION_NORMALIZATION_CONSTANTS.csv',index=False)
 stage=pd.read_csv(A/'06_gse242330_stage_gene_expression.csv');stage['CPM']=stage.pooled_count/stage.total_all_assay_count*1e6;assert np.allclose(np.log1p(stage.CPM),stage.ln1p_CPM,atol=1e-12);stage.to_csv(O/'figure_source_data/GSE242330_COUNTS_TO_SCORE_ALL48_ROWS.csv',index=False);stage[stage.replicate.eq(1)&stage.stage.eq('MBC')].to_csv(O/'figure_source_data/GSE242330_WORKED_MBC_EXAMPLE.csv',index=False)
 print('Consolidated',len(copied),'historical CSVs; actual count examples complete',flush=True)
if __name__=='__main__':
 if '--guards' in sys.argv:guards()
 else:consolidate()
