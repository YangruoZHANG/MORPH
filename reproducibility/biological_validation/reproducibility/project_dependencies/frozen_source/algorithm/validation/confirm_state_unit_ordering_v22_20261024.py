"""Fresh independent simulated draws, truth used only after fitting.

Compare at ORIGINAL-cell resolution despite differing observation units.
No claims about branch/topology accuracy from an ordering-only endpoint.
"""
import os,sys,json,importlib.util,hashlib
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='2'
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
for rel in ['algorithm/experimental','algorithm/validation']:sys.path.insert(0,str(ROOT/rel))
import source_preserving_state_units_v22_20261024 as M
import score_current_constructor_with_original_metrics_20261024 as S
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import spearmanr
from scipy.sparse.csgraph import minimum_spanning_tree,dijkstra
OUT=M.OUT/'fresh_simulation'
PROTOCOL={'datasets':'12 unchanged simulator conditions x2 INDEPENDENT seeds; unique seeds202611000..202611023, assigned in grid order. Not reuse of the prior correlated pilot.','input':'Measured simulated counts and coordinates only, every cell identity unknown and stage unknown. Only true initial cells supplied equally, no origin/time/branch used in fitting.','grouping':'Identical coordinate-only pure-source pooling as breast, max mass from original observed median9. Exact supplied source roots eligible even if one cell, explicitly distinct from uncertain-region>=6raw-cell support rule.','models':'Raw-cell multipath; pooled multipath; pooled matched RootMSF. Same original alpha/k/PCA/affinity settings; no graph-radius search.','evaluation':'Expand pooled pseudotime to all exact original-member cells; signed true-time Spearman on each true-origin root, equal-root mean per dataset; original-cell coverage. No topology claim.','primary_gate':'Pooled multipath mean signed-order gain versus pooled RootMSF>=.02 and condition-stratified paired bootstrap95CI lower>0; mean loss vs raw multipath no worse than-.02; coverage loss<=.02; worst condition gain vsMSF>=-.05.','uncertainty':'9999 paired bootstrap resamples within each condition; all24 seeds distinct. Independent simulator draws, NOT independent biological replication.','protected':'Original formal scorer/Fig3, roots, frozen files untouched. No automatic final freeze from this endpoint alone.'}
if M.MEAN_PC:
 PROTOCOL=dict(PROTOCOL)
 PROTOCOL['normalization_correction']=M.PROTOCOL['exposure_correction']
 PROTOCOL['scope']='Development reuse of the same independent draws to diagnose exposure normalization, not a fresh confirmation after v22. Must confirm again on new seeds before adoption.'

def main():
 OUT.mkdir(parents=True,exist_ok=True);p=OUT/'PROTOCOL.json'
 if p.exists():assert json.loads(p.read_text())==PROTOCOL
 else:p.write_text(json.dumps(PROTOCOL,indent=2))
 path=ROOT/'outputs/Fig3_teammate_reproduction_20261015/NicheForest_Fig3_Reproduction/simulate/make_multiorigin_spatial.py';spec=importlib.util.spec_from_file_location('independent_draw_sim',path);sim=importlib.util.module_from_spec(spec);spec.loader.exec_module(sim)
 rows=[];hashes=[]
 for ci,(condition,cfg) in enumerate(sim.grid_conditions()):
  for repeat in range(2):
   seed=202611000+2*ci+repeat;dest=OUT/f'{condition}_{seed}';dest.mkdir(exist_ok=True)
   if (dest/'SCORES.csv').exists():rows+=pd.read_csv(dest/'SCORES.csv').to_dict('records');continue
   a=sim.simulate(name=condition,condition=condition,seed=seed,cells_per_edge=35,**cfg);a.write_h5ad(dest/'EXACT_INPUT_AND_TRUTH.h5ad')
   xy=a.obsm['spatial'];obs=pd.DataFrame({'cell_name':a.obs_names.astype(str),'raw_row':np.arange(a.n_obs),'identity':'unknown','published_cell_type':'unknown','spatial_x':xy[:,0],'spatial_y':xy[:,1]});obs.index.name='node_id'
   seeds=[int(a.obs_names.get_loc(s)) for s in S.roots_from_truth(a)]
   source=pd.DataFrame({'root_id':[f'R{j}' for j in range(len(seeds))],'node_id':seeds,'is_source_cell':True})
   counts,units,members,mass=M.make_units(a,obs,source);members.to_csv(dest/'EXACT_MEMBERS.csv',index=False)
   if M.MEAN_PC:M.configure_raw_geometry(a.X,obs,members)
   unitof=members.set_index('raw_node_id').loc[np.arange(a.n_obs),'unit_node_id'].to_numpy(int)
   graph=M.geometry(counts,units);support,_=M.supports(graph,units,minimum_source_raw_cells=1)
   rawgraph,_=S.candidate(a.X.toarray() if sparse.issparse(a.X) else np.asarray(a.X),xy,np.repeat('unknown',a.n_obs));rawsupport=S.supports(rawgraph,seeds)
   local=[]
   for j,rawitem in enumerate(rawsupport):
    rid=f'R{j}';rawfit=S.constructors(rawgraph,rawitem);pooled=S.constructors(graph,support[rid,'unknown']);ids=pooled['nodes'];sub=graph[ids][:,ids];mst=minimum_spanning_tree(sub);mst=mst.maximum(mst.T)
    si=pd.Index(ids).get_indexer(support[rid,'unknown']['seeds']);distance=dijkstra(mst,directed=False,indices=si,min_only=True)
    predictions={'Raw_cell_Multipath':pd.Series(rawfit['tau'],index=rawfit['nodes'])}
    for method,tau in [('Pooled_Multipath',pooled['tau']),('Pooled_RootMSF',distance)]:
     t=np.full(len(units),np.nan);t[ids]=tau;predictions[method]=pd.Series(t[unitof],index=np.arange(a.n_obs)).dropna()
    # No truth access above this line beyond supplied initial-cell IDs.
    truthids=np.flatnonzero(a.obs.origin.astype(str).to_numpy()==str(j));truth=np.asarray(a.uns['timecourse'])
    for method,tau in predictions.items():
     common=np.intersect1d(truthids,tau.index);rho=float(spearmanr(tau.loc[common],truth[common]).statistic) if len(common)>=3 else np.nan
     local.append({'condition':condition,'seed':seed,'root_id':rid,'method':method,'signed_spearman':rho,'original_cell_coverage':len(common)/len(truthids)})
   pd.DataFrame(local).to_csv(dest/'SCORES.csv',index=False);rows+=local
   hashes.append({'condition':condition,'seed':seed,'counts_sha256':hashlib.sha256(sparse.csr_matrix(a.X).data.tobytes()).hexdigest()})
   pd.DataFrame(rows).to_csv(OUT/'ALL_ROOT_SCORES.partial.csv',index=False);print(condition,seed,'all original cells scored',flush=True)
 result=pd.DataFrame(rows);result.to_csv(OUT/'ALL_ROOT_SCORES.csv',index=False);means=result.groupby(['condition','seed','method'])[['signed_spearman','original_cell_coverage']].mean().reset_index();means.to_csv(OUT/'DATASET_SCORES.csv',index=False)
 p=means.pivot(index=['condition','seed'],columns='method',values='signed_spearman');p['gain_vs_MSF']=p.Pooled_Multipath-p.Pooled_RootMSF;p['gain_vs_raw']=p.Pooled_Multipath-p.Raw_cell_Multipath;p.to_csv(OUT/'PAIRED_DATASET_EFFECTS.csv')
 rng=np.random.default_rng(202611024);arrays=[g.gain_vs_MSF.to_numpy() for _,g in p.reset_index().groupby('condition')];boots=np.array([np.mean(np.concatenate([rng.choice(x,len(x),replace=True) for x in arrays])) for _ in range(9999)]);ci=np.quantile(boots,[.025,.975])
 coverage=means.pivot(index=['condition','seed'],columns='method',values='original_cell_coverage');loss=(coverage.Pooled_Multipath-coverage.Raw_cell_Multipath).mean()
 passed=bool(p.gain_vs_MSF.mean()>=.02 and ci[0]>0 and p.gain_vs_raw.mean()>=-.02 and loss>=-.02 and p.gain_vs_MSF.groupby(level='condition').mean().min()>=-.05)
 decision={'n_independent_simulated_draws':len(p),'all_seed_ids_distinct':len(p.reset_index().seed.unique())==len(p),'mean_gain_vs_pooled_RootMSF':float(p.gain_vs_MSF.mean()),'paired_stratified_bootstrap95CI':ci.tolist(),'mean_gain_vs_raw_Multipath':float(p.gain_vs_raw.mean()),'mean_original_cell_coverage_change_vs_raw':float(loss),'ordering_gate_pass':passed,'topology_accuracy_not_evaluated':True,'final_release_accepted':False}
 (OUT/'DECISION.json').write_text(json.dumps(decision,indent=2));pd.DataFrame(hashes).to_csv(OUT/'NEW_COUNTS_HASHES.csv',index=False);print(decision,flush=True)

if __name__=='__main__':main()
