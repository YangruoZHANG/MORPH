"""Native shared-input diagnostics, not an autonomous-root accuracy claim.

Every method receives identical real cells and the same actual supplied seed.
The full regional model has multiple source cells; a matched single-seed
NicheForest control is saved separately to expose that distinction.
"""
import os
os.environ['NUMBA_DISABLE_JIT']='1'
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='2'
import sys,json,traceback
from pathlib import Path
import numpy as np
import pandas as pd
import anndata as ad
import networkx as nx
from scipy import sparse
from scipy.sparse.csgraph import connected_components
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'algorithm/experimental'))
from cell_resolved_multipath_v14_20261023 import candidate,constructors
from run_matched_metacell_baselines_20261023 import paths,graph as native_cost
OUT=ROOT/'outputs/Native_regional_comparison_20261024'
GROUPS=[('R0','Malignant_epithelial'),('R1','B_cell'),('R2','Malignant_epithelial')]
PROTOCOL={
 'scope':'Qualitative native-method comparison conditional on a supplied start cell. Not autonomous root finding, not a biological accuracy benchmark.',
 'inputs':'For prespecified regional examples R0 malignant epithelial, R1 B cells, R2 malignant epithelial use all declared eligible seeds plus up to1200 other real cells, deterministic seed202610440. Do not select a sample on a favorable curve. Same cells/counts/Pearson-PCA15 and closest actual seed to unchanged spatial anchor for every method.',
 'source':'Examples use the stage-assisted regional alternative, explicitly NOT descendants of an original T-like root cell. Regional multimodal source differs from single supplied-cell interface of native methods. A single-source matched NicheForest control is therefore also saved.',
 'methods':['CellRank native DPT PseudotimeKernel/GPCCA','PAGA+DPT','Palantir'],
 'CellRank':'0.8 PseudotimeKernel soft nu0.5 +0.2 ConnectivityKernel. GPCCA Schur12 and automatic n_states. Terminal stability>=.96, no forced terminal count.',
 'PAGA':'Native Leiden0.7, native PAGA connectivities_tree; neighboring-cluster paths realized on native expression kNN graph.',
 'Palantir':'Native diffusion maps and500waypoints, early cell exactly fixed, native terminal states.',
 'display':'Native paths projected at exact raw spatial coordinates. Canonical anchor star stays fixed and actual supplied seed separately recorded. No invented bridges or substitute paths after method failure.',
 'evaluation':'Completion, exact input/seed identity and native terminal/path outputs. No assertion other methods are biologically less accurate from picture appearance.',
 'repeat_seeds':[202610440,202610441,202610442]}

def save_paths(a,tau,routes,dest,name,extra):
 pd.DataFrame({'node_id':a.obs.node_id.astype(int),'cell_name':a.obs_names,'pseudotime':tau}).to_csv(dest/f'{name}_NODES.csv',index=False)
 records=[]
 for j,route in enumerate(routes):
  for order,(u,v) in enumerate(zip(route[:-1],route[1:])):
   records.append({'path_id':j,'order':order,'source':int(a.obs.node_id.iloc[u]),'target':int(a.obs.node_id.iloc[v]),'delta_tau':float(tau[v]-tau[u])})
 pd.DataFrame(records,columns=['path_id','order','source','target','delta_tau']).to_csv(dest/f'{name}_PATH_EDGES.csv',index=False)
 return {'method':name,'status':'completed','n_cells':a.n_obs,'n_paths':len(routes),'seed_cell':str(a.obs_names[int(a.uns['iroot'])]),**extra}

def fit(a,dest,seed):
 import scanpy as sc
 import cellrank as cr
 import palantir
 from cellrank.kernels import PseudotimeKernel,ConnectivityKernel
 from cellrank.estimators import GPCCA
 sc.pp.neighbors(a,n_neighbors=min(30,a.n_obs-1),n_pcs=15,method='gauss',transformer='sklearn',random_state=seed)
 if connected_components(a.obsp['connectivities'],directed=False)[0]!=1:raise ValueError('Native expression graph disconnected; no artificial bridge added')
 sc.tl.diffmap(a,n_comps=15,random_state=seed);sc.tl.dpt(a,n_dcs=10)
 pt=a.obs.dpt_pseudotime.to_numpy(float);root=int(a.uns['iroot']);results=[]
 for method in ['CellRank_DPT','PAGA_DPT','Palantir']:
  try:
   if method=='CellRank_DPT':
    pk=PseudotimeKernel(a,time_key='dpt_pseudotime').compute_transition_matrix(threshold_scheme='soft',nu=.5,n_jobs=1,show_progress_bar=False)
    ck=ConnectivityKernel(a).compute_transition_matrix();kernel=.8*pk+.2*ck
    sparse.save_npz(dest/'CellRank_transition_matrix.npz',kernel.transition_matrix)
    est=GPCCA(kernel);est.compute_schur(n_components=12,method='brandts');est.compute_macrostates(n_states=None,n_cells=20)
    est.predict_terminal_states(method='stability',stability_threshold=.96,n_cells=20,allow_overlap=False)
    targets=[]
    for label in est.terminal_states.cat.categories:
     ix=np.flatnonzero(est.terminal_states.eq(label).to_numpy())
     if len(ix):targets.append(int(ix[np.argmax(np.asarray(est.macrostates_memberships)[ix].max(axis=1))]))
    routes=paths(native_cost(a,kernel.transition_matrix),root,targets);tau=pt;extra={'n_terminals':len(targets)}
   elif method=='PAGA_DPT':
    sc.tl.leiden(a,resolution=.7,key_added='native_leiden',random_state=seed)
    groups=a.obs.native_leiden.cat.codes.to_numpy();ng=a.obs.native_leiden.cat.categories.size;routes=[]
    if ng>1:
     sc.tl.paga(a,groups='native_leiden');paga=a.uns['paga']['connectivities_tree'].tocoo();pg=nx.Graph();pg.add_nodes_from(range(ng))
     for u,v,w in zip(paga.row,paga.col,paga.data):pg.add_edge(int(u),int(v),weight=1/max(w,1e-8))
     reps=[]
     for group in range(ng):
      ids=np.flatnonzero(groups==group);center=a.obsm['X_pca'][ids].mean(0);reps.append(int(ids[np.argmin(np.linalg.norm(a.obsm['X_pca'][ids]-center,axis=1))]))
     start_group=int(groups[root])
     for leaf in pg:
      if pg.degree(leaf)!=1 or leaf==start_group or not nx.has_path(pg,start_group,leaf):continue
      gl=nx.shortest_path(pg,start_group,leaf,weight='weight');chain=[root]+[reps[g] for g in gl[1:]];route=[]
      for u,v in zip(chain[:-1],chain[1:]):
       allowed=(groups==groups[u])|(groups==groups[v]);gg=native_cost(a).tolil();gg[~allowed,:]=0;gg[:,~allowed]=0
       part=paths(gg.tocsr(),u,[v])
       if not part:raise ValueError('No native neighbor realization of PAGA edge')
       route.extend(part[0] if not route else part[0][1:])
      if route:routes.append(route)
     sparse.save_npz(dest/'PAGA_connectivities.npz',a.uns['paga']['connectivities'])
    tau=pt;extra={'n_groups':ng}
   else:
    palantir.utils.run_diffusion_maps(a,n_components=10,knn=30,seed=seed);palantir.utils.determine_multiscale_space(a)
    p=palantir.core.run_palantir(a,early_cell=str(a.obs_names[root]),num_waypoints=min(500,a.n_obs),knn=30,n_jobs=1,seed=seed,use_early_cell_as_start=True)
    tau=p.pseudotime.reindex(a.obs_names).to_numpy(float);targets=[a.obs_names.get_loc(str(x)) for x in p.branch_probs.columns]
    routes=paths(native_cost(a),root,targets);p.branch_probs.to_csv(dest/'Palantir_fate_probabilities.csv');extra={'n_terminals':len(targets)}
   results.append(save_paths(a,tau,routes,dest,method,extra))
  except Exception as exc:
   (dest/f'{method}_FAILURE.txt').write_text(traceback.format_exc());results.append({'method':method,'status':'failed','reason':str(exc)})
  print(dest.name,seed,method,results[-1]['status'],flush=True)
 a.write_h5ad(dest/'EXACT_SHARED_INPUT_AND_NATIVE_RESULTS.h5ad',compression='gzip')
 return results

def run():
 OUT.mkdir(exist_ok=True,parents=True);pp=OUT/'PROTOCOL.json'
 if pp.exists():assert json.loads(pp.read_text())==PROTOCOL
 else:pp.write_text(json.dumps(PROTOCOL,indent=2))
 full=ad.read_h5ad(ROOT/'outputs/Niche_conditioned_identity_forests_v15_20261023/EXACT_ALL_IDENTITY_COUNTS.h5ad',backed='r')
 obs=pd.read_csv(ROOT/'outputs/Niche_conditioned_identity_forests_v15_20261023/EXACT_CELL_INPUT.csv').set_index('node_id')
 roots=pd.read_csv(ROOT/'outputs/Niche_conditioned_identity_forests_v15_20261023/IMMUTABLE_SPATIAL_ROOTS.csv').set_index('root_id')
 statuses=[]
 for seed in PROTOCOL['repeat_seeds']:
  for rid,identity in GROUPS:
   folder=ROOT/'outputs/Stage_admissible_epithelial_v16_20261023' if identity=='Malignant_epithelial' else ROOT/'outputs/Niche_conditioned_identity_forests_v15_20261023'
   file=folder/(f'{rid}_NODES.csv' if identity=='Malignant_epithelial' else f'{rid}_{identity}_NODES.csv')
   population=pd.read_csv(file);source=population.loc[population.is_region_seed.astype(str).str.lower().eq('true'),'node_id'].to_numpy(int)
   rng=np.random.default_rng(seed);others=np.setdiff1d(population.node_id,source);selected=np.sort(np.r_[source,rng.choice(others,min(1200,len(others)),replace=False)])
   coords=obs.loc[selected,['spatial_x','spatial_y']].to_numpy();origin=roots.loc[rid,['x','y']].to_numpy(float)
   actual=int(source[np.argmin(np.linalg.norm(obs.loc[source,['spatial_x','spatial_y']].to_numpy()-origin,axis=1))]);iroot=int(pd.Index(selected).get_loc(actual))
   a=full[selected].to_memory();a.obs['node_id']=selected;a.obs_names=obs.loc[selected,'cell_name'].to_numpy();a.obsm['spatial']=coords;a.uns['iroot']=iroot
   counts=a.X.toarray();matrix,pc=candidate(counts,coords,np.repeat(identity,len(selected)));a.obsm['X_pca']=pc
   dest=OUT/str(seed)/rid;dest.mkdir(exist_ok=True,parents=True)
   pd.DataFrame({'node_id':selected,'cell_name':a.obs_names,'is_supplied_seed':selected==actual}).to_csv(dest/'EXACT_SHARED_CELLS_AND_SEED.csv',index=False)
   d=__import__('scipy').sparse.csgraph.dijkstra(matrix,directed=False,indices=iroot);ids=np.flatnonzero(np.isfinite(d))
   own=constructors(matrix,{'nodes':ids,'seeds':np.array([iroot])});p=own['parent_local'];localids=own['nodes']
   pd.DataFrame({'source':[int(selected[localids[p[j]]]) for j in np.flatnonzero(p>=0)],'target':[int(selected[localids[j]]) for j in np.flatnonzero(p>=0)]}).to_csv(dest/'MATCHED_SINGLE_SEED_NICHEFOREST_EDGES.csv',index=False)
   if (dest/'STATUS.json').exists():result=json.loads((dest/'STATUS.json').read_text())
   else:
    try:result=fit(a,dest,seed)
    except Exception as exc:
     result=[{'method':'all_native','status':'failed','reason':str(exc)}];(dest/'INPUT_FAILURE.txt').write_text(traceback.format_exc())
    (dest/'STATUS.json').write_text(json.dumps(result,indent=2))
   statuses.extend([{'root_id':rid,'identity':identity,'repeat_seed':seed,**r} for r in result])
   pd.DataFrame(statuses).to_csv(OUT/'ALL_NATIVE_METHOD_STATUS.csv',index=False)

if __name__=='__main__':run()
