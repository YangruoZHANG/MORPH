"""Locked follow-up of selected alpha .97 on fresh synthetic seeds and panels.

Keep formal Fig3 scoring untouched. All new outcomes and failures are saved.
"""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='2'
import sys,json,hashlib,importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
import networkx as nx
import anndata as ad
from scipy import sparse
from scipy.stats import spearmanr
from sklearn.preprocessing import StandardScaler
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'algorithm/experimental'))
from compare_multpath_ordering_v10_20261023 import hitting_tree,single_source
from validate_count_aware_forest_v6_20261023 import graph,root_graphs,matched_mst,evaluate,bh
from run_paper_baseline_adapter_smoke import roots_from_truth
OUT=ROOT/'outputs/Multipath_ordering_v10_confirmation_20261023'
V6=ROOT/'outputs/Count_aware_state_forest_v6_20261023'
LOCAL=ROOT/'outputs/Local_multiroot_revision_v3_20261023'
PROTOCOL={
 'alpha':.97,
 'choice':'Highest median signed synthetic gain among three eligible v10 settings; no further parameter tuning on confirmation outcomes',
 'new_data':'12 conditions x 5 seeds 202610310..314, same simulator, 35 cells/edge and 300 genes. Supplied roots only. No truth labels in fitting.',
 'primary_unit':'One dataset: equal-weight mean signed Spearman across supplied roots, then paired dataset difference. Bootstrap stratified by condition, 9999 resamples.',
 'accept':'Mean paired dataset gain >=0.02, bootstrap lower 95% CI >0, every condition mean gain >=-0.05; coverage exactly matched. Independent seed draws, not a new simulator family or independent biological replication.',
 'panels':'All 43 original whole-panel-excluded candidate graphs, same root supports; no feature from each heldout measured panel enters its graph or order. Same v6 trend test criteria, BH over all valid new tests.',
 'branches':'No claim of validated branches from an improved fine ordering; formal branch/state-edge benchmark remains separately required.',
 'protected':'AMCP, scoring code, old P6 and Fig3 artwork unchanged; no automatic paper-ready promotion.'}

def run():
 OUT.mkdir(parents=True,exist_ok=True);pp=OUT/'PROTOCOL.json'
 if pp.exists():assert json.loads(pp.read_text())==PROTOCOL
 else:pp.write_text(json.dumps(PROTOCOL,indent=2))
 print('locked protocol',hashlib.sha256(pp.read_bytes()).hexdigest(),flush=True)
 simpath=ROOT/'outputs/Fig3_teammate_reproduction_20261015/NicheForest_Fig3_Reproduction/simulate/make_multiorigin_spatial.py'
 spec=importlib.util.spec_from_file_location('new_sim',simpath);sim=importlib.util.module_from_spec(spec);spec.loader.exec_module(sim)
 rows=[];manifest=[]
 for condition,cfg in sim.grid_conditions():
  for seed in range(202610310,202610315):
   a=sim.simulate(name=condition,condition=condition,seed=seed,cells_per_edge=35,**cfg)
   dd=OUT/'datasets';dd.mkdir(exist_ok=True);path=dd/f'{condition}_{seed}.h5ad';a.write_h5ad(path)
   manifest.append({'condition':condition,'seed':seed,'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'path':str(path)})
   c=a.X.toarray() if sparse.issparse(a.X) else np.asarray(a.X)
   g,_=graph(c,a.obsm['spatial'],np.repeat('unlabelled',a.n_obs),np.arange(a.n_vars))
   for rid,cell in enumerate(roots_from_truth(a)):
    spt=single_source(g,a.obs_names.get_loc(cell))
    fits={'State_SPT':spt,'Hitting_0.97':hitting_tree(g,spt,.97),'Matched_Root_MSF':matched_mst(g,spt)}
    # All truth use is restricted to scoring after fit.
    truth_ids=np.flatnonzero(a.obs.origin.astype(str).to_numpy()==str(rid))
    for name,item in fits.items():
     ids=[i for i in truth_ids if i in item['distance']]
     rows.append({'condition':condition,'seed':seed,'root':rid,'method':name,'coverage':len(ids)/len(truth_ids),
      'signed_spearman':spearmanr(a.uns['timecourse'][ids],[item['distance'][i] for i in ids]).statistic if len(ids)>2 else np.nan})
   print('confirmation',condition,seed,flush=True)
 rr=pd.DataFrame(rows);rr.to_csv(OUT/'ALL_SIMULATION_RESULTS.csv',index=False)
 pd.DataFrame(manifest).to_csv(OUT/'DATA_MANIFEST.csv',index=False)
 means=rr.groupby(['condition','seed','method'])[['signed_spearman','coverage']].mean().reset_index()
 p=means.pivot(index=['condition','seed'],columns='method',values='signed_spearman')
 p['gain']=p['Hitting_0.97']-p.State_SPT;p.to_csv(OUT/'PAIRED_DATASET_SCORES.csv')
 rng=np.random.default_rng(202610315);arrays=[g.gain.to_numpy() for _,g in p.reset_index().groupby('condition')]
 boots=np.array([np.mean(np.concatenate([rng.choice(a,len(a),replace=True) for a in arrays])) for _ in range(9999)])
 ci=np.quantile(boots,[.025,.975]);conditions=p.gain.groupby(level='condition').mean()
 cov=means.pivot(index=['condition','seed'],columns='method',values='coverage')
 passed=bool(p.gain.mean()>=.02 and ci[0]>0 and conditions.min()>=-.05 and np.allclose(cov.State_SPT,cov['Hitting_0.97']))
 decision={'n_datasets':len(p),'mean_gain':float(p.gain.mean()),'median_gain':float(p.gain.median()),'stratified_bootstrap_95CI':ci.tolist(),'worst_condition_mean_gain':float(conditions.min()),'ordering_confirmation_pass':passed,'full_model_freeze':False}
 (OUT/'SIMULATION_DECISION.json').write_text(json.dumps(decision,indent=2));print(decision,flush=True)
 data=ad.read_h5ad(LOCAL/'LOCAL_COUNTS.h5ad');counts=data.X.toarray()
 obs=pd.read_csv(LOCAL/'LOCAL_UNITS.csv').set_index('node_id');xy=obs[['spatial_x','spatial_y']].to_numpy()
 roots=pd.read_csv(ROOT/'outputs/Root_region_state_forest_v5_20261023/CANONICAL_ROOTS.csv')
 cat=pd.read_csv(V6/'PROGRAM_CATALOG.csv')
 log=np.log1p(counts/np.maximum(counts.sum(1,keepdims=True),1)*1e4);z=np.zeros(log.shape)
 for ident in obs.identity.unique():
  ix=np.flatnonzero(obs.identity.to_numpy()==ident);z[ix]=StandardScaler().fit_transform(log[ix])
 tests=[]
 for index,row in enumerate(cat.itertuples()):
  panel=row.family+'::'+row.gene_set
  target=[data.var_names.get_loc(g) for g in row.panel_genes.split(';') if g in data.var_names]
  edges=pd.read_csv(V6/'leave_panel_out'/f'program_{index:02d}'/'CANDIDATES.csv')
  g=nx.from_pandas_edgelist(edges,'source','target',edge_attr='weight');g.add_nodes_from(range(len(obs)))
  ff,_=root_graphs(g,obs,roots,150)
  for key,item in ff.items():
   fitted=hitting_tree(g,item,.97)
   if len(item['nodes'])<20:continue
   record=evaluate(key,fitted,z[:,target].mean(1),z,target,obs,counts,202610320+index)
   record.update({'program':panel,'program_index':index,'n_withheld_genes':len(target),'method':'Hitting_0.97'})
   tests.append(record)
  print('panel confirmation',index,flush=True)
 t=pd.DataFrame(tests);t['q_all_tests']=bh(t.spatial_permutation_p)
 t['qualified']=t.q_all_tests.le(.1)&t.partial_rho.abs().ge(.3)&t.leave_one_gene_sign_agreement.ge(.8)
 t.to_csv(OUT/'ALL_PANEL_EXCLUDED_TRENDS.csv',index=False)
 print('Qualified panels',int(t.qualified.sum()),flush=True)

if __name__=='__main__':run()
