"""Actual frozen MORPH and native baseline refits on identical full cohort inputs."""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='2'
os.environ['NUMBA_DISABLE_JIT']='0' if 'R2-b0' in __import__('sys').argv else '1';os.environ['NUMBA_CACHE_DIR']=str(__import__('pathlib').Path(__file__).resolve().parents[1]/'reproducibility/numba_cache');os.environ['NICHEFOREST_COUNT_SPATIAL_AGREEMENT']='1';os.environ['NICHEFOREST_POSITIVE_ITERATION']='1'
from pathlib import Path
import sys,json,time,traceback,subprocess,argparse,hashlib
import numpy as np,pandas as pd,anndata as ad
from scipy import sparse
from scipy.sparse.csgraph import connected_components
O=Path(__file__).resolve().parents[1];R=O.parents[1];OLD=R/'outputs/biological_validation_targeted_followup_20261126';A=R/'outputs/biological_consistency_comprehensive_audit_20261125';B=R/'outputs/biological_reference_validation_20261121';SNAP=R/'SUBMISSION_FINAL/outputs/NicheForest_state_forests_v70_FROZEN_20261025'
# PORTABLE_FALLBACK: only import/data locations change, not any scientific parameter.
if not SNAP.exists():SNAP=O/'reproducibility/project_dependencies/frozen_source'
sys.path.insert(0,str(O/'reproducibility/project_dependencies/external_biology'))
sys.path.insert(0,str(R/'validation/external_biology'))
from run_all import paths
P=paths(R)
for f in ['experimental','validation']:sys.path.insert(0,str(SNAP/'algorithm'/f))
from rebuild_regional_source_ensembles_v63_20261025 import geometry,fit,MARKERS
SEED=202610440;METHODS=['MORPH','CellRank-on-DPT','PAGA+DPT','Palantir'];PANELS={'R0-b0':['PCOLCE','FBLN1','MMP2','MMP1'],'R1-b0':['MZB1','PRDM1','TNFRSF17','DERL3','SLAMF7','TENT5C'],'R2-b0':['FASN','SCD','SQLE','SEC24A']}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def component(g,root):
 _,lab=connected_components(g,directed=False);use=np.flatnonzero(lab==lab[root]);assert len(use)>=20;return use
def prepare():
 dest=O/'reproducibility/controlled_inputs';dest.mkdir(parents=True,exist_ok=True);raw=ad.read_h5ad(P['whole']);core=pd.read_csv(P['core']);op=sparse.load_npz(P['operator']).tocsr();genes=pd.Index(raw.var_names);prior=set(sum(MARKERS.values(),[]));held=set(sum(PANELS.values(),[]));records=[]
 for c in PANELS:
  d=dest/c;d.mkdir(exist_ok=True);n=pd.read_csv(P[c]);ids=np.sort(n.node_id);n=n.set_index('node_id').loc[ids].reset_index();mean=op[ids];keep=np.unique(mean.indices);local=mean[:,keep].tocsr();assert np.allclose(local.sum(1),1);obs=core.iloc[keep].reset_index(drop=True);counts=sparse.csr_matrix(raw.X)[obs.raw_row].astype(np.int64)
  n.to_csv(d/'states.csv',index=False);obs.to_csv(d/'raw_members.csv',index=False);sparse.save_npz(d/'member_mean.npz',local);sparse.save_npz(d/'raw_counts.npz',counts)
  roster=pd.DataFrame(dict(gene=genes,identity_prior=genes.isin(prior),held14=genes.isin(held)));roster.to_csv(d/'features.csv',index=False)
  oldpath=B/f'cross_method_benchmark/exploratory/{c}/method_state_orders.csv' if c!='R1-b0' else B/'cross_method_benchmark/method_state_orders.csv';old=pd.read_csv(oldpath);oldids=np.sort(old.state_id.unique());meta=pd.read_parquet(B/'data/target_states.parquet');m=meta[meta.cohort.eq(c)&meta.count_view.eq('Nuclear')]
  for q in ['S0','S1','S2','S3']:records.append(dict(cohort=c,quartile=q,full_states=int(m.quartile.eq(q).sum()),old_evaluation_states=int((m.quartile.eq(q)&m.state_id.isin(oldids)).sum()),full_n=len(m),old_n=len(oldids),new_sampling='none; all frozen states offered'))
 pd.DataFrame(records).to_csv(O/'final_statistics/old_subset_representativeness_audit.csv',index=False)
 protocol=O/'CONTROLLED_METHOD_COMPARISON_PROTOCOL.md';(O/'reproducibility/CONTROLLED_PROTOCOL_LOCK.json').write_text(json.dumps(dict(protocol_sha256=sha(protocol),seed=SEED,pca_seed=42,panels=PANELS,all14_held_out=sorted(held),source_module_files={str(Path(sys.modules[k].__file__).relative_to(R)):sha(sys.modules[k].__file__) for k in ['rebuild_regional_source_ensembles_v63_20261025','regional_source_ensemble_units_v63_20261025','count_spatial_agreement_kernel_v70_20261025','cell_resolved_multipath_v14_20261023','improve_trajectory_continuity_v20_20261024']}),indent=2),encoding='utf-8')
 print('Prepared full-state exact member inputs for all three cohorts',flush=True)
def native_cellrank(path):
 from cellrank.kernels import PseudotimeKernel,ConnectivityKernel
 from cellrank.estimators import GPCCA
 a=ad.read_h5ad(path/'DPT_native_input.h5ad');pk=PseudotimeKernel(a,time_key='dpt_pseudotime').compute_transition_matrix(threshold_scheme='soft',nu=.5,n_jobs=1,show_progress_bar=False);ck=ConnectivityKernel(a).compute_transition_matrix();kernel=.8*pk+.2*ck;sparse.save_npz(path/'CellRank_transition_matrix.npz',kernel.transition_matrix);est=GPCCA(kernel);est.compute_schur(n_components=12,method='brandts');est.compute_macrostates(n_states=None,n_cells=20);est.predict_terminal_states(method='stability',stability_threshold=.96,n_cells=20,allow_overlap=False);est.terminal_states.to_csv(path/'CellRank_terminals.csv')
def job(c,condition):
 dest=O/'controlled_fits'/c/condition;dest.mkdir(parents=True,exist_ok=True)
 if (dest/'COMPLETE.json').exists():return
 lock=json.loads((O/'reproducibility/CONTROLLED_PROTOCOL_LOCK.json').read_text());assert lock['protocol_sha256']==sha(O/'CONTROLLED_METHOD_COMPARISON_PROTOCOL.md')
 d=O/'reproducibility/controlled_inputs'/c;n=pd.read_csv(d/'states.csv');ids=n.node_id.to_numpy(int);root=int(np.flatnonzero(n.is_source_state).item());rawobs=pd.read_csv(d/'raw_members.csv');mean=sparse.load_npz(d/'member_mean.npz');counts=sparse.load_npz(d/'raw_counts.npz');roster=pd.read_csv(d/'features.csv');usegenes=~roster.identity_prior & (~roster.held14 if condition=='held14' else True);columns=np.flatnonzero(usegenes);roster['used_for_fit']=usegenes;roster.to_csv(dest/'feature_roster.csv',index=False);training=counts[:,columns];sparse.save_npz(dest/'shared_training_counts.npz',training)
 np.save(dest/'offered_state_ids.npy',ids);status=[];orders=pd.DataFrame(dict(state_id=ids,is_source=ids==ids[root]));start=time.monotonic();graph,pc=geometry(counts,rawobs,n,mean,columns);preprocess=time.monotonic()-start;np.save(dest/'shared_PCA15.npy',pc);sparse.save_npz(dest/'MORPH_candidates.npz',graph)
 def log(method,stage,success,details,seconds):
  status.append(dict(cohort=c,condition=condition,method=method,stage=stage,status='COMPLETE' if success else 'FAILED',details=details,seconds=seconds,preprocessing_seconds_shared=preprocess));pd.DataFrame(status).to_csv(dest/'status.csv',index=False);print(c,condition,method,stage,status[-1]['status'],flush=True)
 def rank(name,ix,tau):
  tau=np.asarray(tau,float);ok=np.isfinite(tau);assert ok.sum()>=20;assert root in np.asarray(ix)[ok];orders[name]=np.nan;orders.loc[np.asarray(ix)[ok],name]=tau[ok];orders.to_csv(dest/'state_pseudotime.csv',index=False)
 try:
  t=time.monotonic();use=component(graph,root);nn=n.copy();nn.node_id=np.arange(len(n));item=dict(nodes=use,seeds=np.array([root]));f=fit(graph,nn,(c[:2],n.identity.iloc[0]),item);rank('MORPH',f['nodes'],f['tau']);parents=f['parent_local'];mask=parents>=0;pd.DataFrame(dict(source=ids[f['nodes'][parents[mask]]],target=ids[f['nodes'][mask]])).to_csv(dest/'MORPH_parents.csv',index=False);log('MORPH','ranking',True,str(len(f['nodes'])),time.monotonic()-t)
 except Exception:log('MORPH','ranking',False,traceback.format_exc(),time.monotonic()-t)
 import scanpy as sc
 a=ad.AnnData(X=(sparse.diags(n.n_raw_cells.to_numpy())@mean@training).tocsr(),obs=pd.DataFrame(index=ids.astype(str)));a.var_names=roster.gene[usegenes];a.obsm['X_pca']=pc;dpt=None
 try:
  t=time.monotonic();sc.pp.neighbors(a,n_neighbors=30,n_pcs=15,method='gauss',transformer='sklearn',random_state=SEED);sparse.save_npz(dest/'DPT_candidates.npz',a.obsp['connectivities']);use=component(a.obsp['connectivities'],root);dpt=a[use].copy();dpt.uns['iroot']=int(np.flatnonzero(use==root).item());sc.tl.diffmap(dpt,n_comps=15,random_state=SEED);sc.tl.dpt(dpt,n_dcs=10)
  for method in METHODS[1:3]:rank(method,use,dpt.obs.dpt_pseudotime);log(method,'shared_DPT_ranking',True,str(len(use)),time.monotonic()-t)
  dpt.write_h5ad(dest/'DPT_native_input.h5ad',compression='gzip')
 except Exception:
  for method in METHODS[1:3]:log(method,'ranking',False,traceback.format_exc(),time.monotonic()-t)
 if dpt is not None:
  t=time.monotonic()
  try:
   sc.tl.leiden(dpt,resolution=.7,key_added='native_leiden',random_state=SEED,flavor='leidenalg',directed=True,n_iterations=-1);sc.tl.paga(dpt,groups='native_leiden');sparse.save_npz(dest/'PAGA_abstract.npz',dpt.uns['paga']['connectivities']);log('PAGA+DPT','native_layer',True,'native Leiden/PAGA',time.monotonic()-t)
  except Exception:log('PAGA+DPT','native_layer',False,traceback.format_exc(),time.monotonic()-t)
  t=time.monotonic()
  try:
   proc=subprocess.run([sys.executable,__file__,'--cellrank',str(dest)],capture_output=True,text=True,timeout=180);(dest/'CellRank_native_stdout.txt').write_text(proc.stdout,encoding='utf-8');(dest/'CellRank_native_stderr.txt').write_text(proc.stderr,encoding='utf-8');log('CellRank-on-DPT','native_layer',proc.returncode==0,proc.stderr[-4000:],time.monotonic()-t)
  except Exception:log('CellRank-on-DPT','native_layer',False,traceback.format_exc(),time.monotonic()-t)
 try:
  import palantir as pl
  t=time.monotonic();kernel=pl.utils.compute_kernel(pd.DataFrame(pc,index=ids.astype(str)),knn=30,alpha=0,backend='scanpy');sparse.save_npz(dest/'Palantir_candidates.npz',kernel);use=component(kernel,root);dm=pl.utils.diffusion_maps_from_kernel(kernel[use][:,use],n_components=10,seed=SEED);dm['EigenVectors'].index=ids[use].astype(str);ms=pl.utils.determine_multiscale_space(dm);p=pl.core.run_palantir(ms,early_cell=str(ids[root]),num_waypoints=min(500,len(use)),knn=30,n_jobs=1,seed=SEED,use_early_cell_as_start=True);rank('Palantir',use,p.pseudotime.reindex(ids[use].astype(str)));p.branch_probs.to_csv(dest/'Palantir_fate_probabilities.csv');log('Palantir','ranking',True,str(len(use)),time.monotonic()-t)
 except Exception:log('Palantir','ranking',False,traceback.format_exc(),time.monotonic()-t)
 orders.reindex(columns=['state_id','is_source',*METHODS]).to_csv(dest/'state_pseudotime.csv',index=False);(dest/'COMPLETE.json').write_text(json.dumps(dict(cohort=c,condition=condition,n_offered=len(n),n_raw_members=counts.shape[0],n_features=len(columns),protocol_sha256=lock['protocol_sha256'],root_state_id=int(ids[root]),shared_pc_sha256=sha(dest/'shared_PCA15.npy')),indent=2));print('JOB COMPLETE',c,condition,flush=True)
def main():
 p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--cohort',choices=PANELS);p.add_argument('--condition',choices=['full_features','held14']);p.add_argument('--cellrank');a=p.parse_args()
 if a.prepare:prepare()
 elif a.cellrank:native_cellrank(Path(a.cellrank))
 else:job(a.cohort,a.condition)
if __name__=='__main__':main()
