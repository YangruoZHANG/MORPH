"""Frozen diagnostic draw reuse for a mathematically corrected quotient.

This stage is developmental. A positive result requires untouched new draws
before a final claim. Raw-cell support, not grouped counts, defines coverage.
"""
import os,sys,json,importlib.util
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='2'
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
for rel in ['algorithm/experimental','algorithm/validation']:sys.path.insert(0,str(ROOT/rel))
import source_preserving_markov_quotient_v24_20261024 as Q
import score_current_constructor_with_original_metrics_20261024 as S
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import spearmanr
OUT=Q.OUT/'simulation_development'

def main():
 OUT.mkdir(parents=True,exist_ok=True)
 (OUT/'PROTOCOL.json').write_text(json.dumps({'scope':'Development reuse of24 existing unique simulation draws; no claim of new independent confirmation after seeingv22/v23.','fixed':'All raw geometry, alpha and roots fixed. Molecular group merging and exact conductance/mass quotient only. Root supports and raw source membership preserved. No desired path shape.','endpoints':'Original-cell signed-time ranks, equal-root per dataset. Quotient multipath versus raw multipath and exact quotient -logP SPT. Coverage must be exactly matched.','gate':'Mean loss versus raw multipath>=-.02; mean gain versus quotientSPT>=.02 and paired stratified bootstrap95CI lower>0; exactly matched original-cell support/coverage. Independent confirmation needed if passed.'},indent=2))
 path=ROOT/'outputs/Fig3_teammate_reproduction_20261015/NicheForest_Fig3_Reproduction/simulate/make_multiorigin_spatial.py';spec=importlib.util.spec_from_file_location('fixed_development_sim',path);sim=importlib.util.module_from_spec(spec);spec.loader.exec_module(sim)
 rows=[]
 for ci,(condition,cfg) in enumerate(sim.grid_conditions()):
  for repeat in range(2):
   seed=202611000+2*ci+repeat;dest=OUT/f'{condition}_{seed}';dest.mkdir(exist_ok=True)
   if (dest/'SCORES.csv').exists():rows+=pd.read_csv(dest/'SCORES.csv').to_dict('records');continue
   a=sim.simulate(name=condition,condition=condition,seed=seed,cells_per_edge=35,**cfg);xy=a.obsm['spatial'];a.write_h5ad(dest/'EXACT_INPUT_AND_TRUTH.h5ad')
   obs=pd.DataFrame({'cell_name':a.obs_names.astype(str),'raw_row':np.arange(a.n_obs),'identity':'unknown','published_cell_type':'unknown','spatial_x':xy[:,0],'spatial_y':xy[:,1]});obs.index.name='node_id'
   seeds=[int(a.obs_names.get_loc(s)) for s in S.roots_from_truth(a)];source=pd.DataFrame({'root_id':[f'R{j}' for j in range(len(seeds))],'node_id':seeds,'is_source_cell':True});counts=sparse.csr_matrix(a.X).astype(float)
   quotient=Q.fit(counts,obs,source,minimum_sources=1);quotient['members'].to_csv(dest/'EXACT_MEMBERS.csv',index=False)
   rawgraph,_=S.candidate(counts.toarray(),xy,np.repeat('unknown',a.n_obs));rawsupport=S.supports(rawgraph,seeds);local=[]
   for j,item in enumerate(rawsupport):
    rid=f'R{j}';fine=S.constructors(rawgraph,item);coarse=quotient['fits'][rid,'unknown'];unitof=quotient['labels'];pred={'Raw_Multipath':pd.Series(fine['tau'],index=fine['nodes'])}
    for name,field in [('Quotient_Multipath','tau'),('Quotient_SPT','SPT_tau')]:
     t=np.full(len(quotient['units']),np.nan);t[coarse['nodes']]=coarse[field];pred[name]=pd.Series(t[unitof]).dropna()
    assert set(pred['Raw_Multipath'].index)==set(pred['Quotient_Multipath'].index),'Coarsening changed original-cell support'
    truthids=np.flatnonzero(a.obs.origin.astype(str).to_numpy()==str(j));truth=np.asarray(a.uns['timecourse'])
    for name,tau in pred.items():
     common=np.intersect1d(truthids,tau.index);rho=float(spearmanr(tau.loc[common],truth[common]).statistic) if len(common)>=3 else np.nan
     local.append({'condition':condition,'seed':seed,'root_id':rid,'method':name,'signed_spearman':rho,'original_cell_coverage':len(common)/len(truthids),'n_units':len(quotient['units']),'n_raw_cells':a.n_obs})
   pd.DataFrame(local).to_csv(dest/'SCORES.csv',index=False);rows+=local;pd.DataFrame(rows).to_csv(OUT/'ALL_ROOT_SCORES.partial.csv',index=False);print(condition,seed,'scored exact quotient',flush=True)
 result=pd.DataFrame(rows);result.to_csv(OUT/'ALL_ROOT_SCORES.csv',index=False);means=result.groupby(['condition','seed','method'])[['signed_spearman','original_cell_coverage']].mean().reset_index();means.to_csv(OUT/'DATASET_SCORES.csv',index=False)
 p=means.pivot(index=['condition','seed'],columns='method',values='signed_spearman');p['gain_vs_raw']=p.Quotient_Multipath-p.Raw_Multipath;p['gain_vs_quotientSPT']=p.Quotient_Multipath-p.Quotient_SPT;p.to_csv(OUT/'PAIRED_EFFECTS.csv')
 rng=np.random.default_rng(202611050);arrays=[g.gain_vs_quotientSPT.to_numpy() for _,g in p.reset_index().groupby('condition')];boot=np.array([np.mean(np.concatenate([rng.choice(x,len(x),replace=True) for x in arrays])) for _ in range(9999)]);ci=np.quantile(boot,[.025,.975])
 coverage=means.pivot(index=['condition','seed'],columns='method',values='original_cell_coverage');same=bool(np.allclose(coverage.Quotient_Multipath,coverage.Raw_Multipath))
 passed=bool(p.gain_vs_raw.mean()>=-.02 and p.gain_vs_quotientSPT.mean()>=.02 and ci[0]>0 and same)
 decision={'n_fixed_development_draws':len(p),'mean_gain_vs_raw':float(p.gain_vs_raw.mean()),'mean_gain_vs_quotientSPT':float(p.gain_vs_quotientSPT.mean()),'paired_stratified_bootstrap95CI':ci.tolist(),'exact_raw_cell_coverage_match':same,'development_gate_pass':passed,'independent_confirmation_required':True,'final_release_accepted':False}
 (OUT/'DECISION.json').write_text(json.dumps(decision,indent=2));print(decision,flush=True)

if __name__=='__main__':main()
