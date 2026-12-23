"""Count-denoising hypothesis, matched original scorer and untouched roots."""
import os,sys,json
from pathlib import Path
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='2'
ROOT=Path(__file__).resolve().parents[2]
for p in ['algorithm/experimental','algorithm/validation']:sys.path.insert(0,str(ROOT/p))
import numpy as np
import pandas as pd
import anndata as ad
from scipy import sparse
import score_current_constructor_with_original_metrics_20261024 as S
import count_aware_program_estimator_v33_20261024 as STATES
from poisson_topic_geometry_v62_20261025 import candidate,fit_topics
IN=ROOT/'outputs/Count_aware_program_revision_v33_20261024/development'
OUT=ROOT/'outputs/Poisson_topic_geometry_v62_20261025/development'

def main():
 OUT.mkdir(parents=True,exist_ok=True);rows=[];predict=[]
 protocol={'role':'Same24 reused development cases, not independent acceptance.','hypothesis':'Point Pearson-PCA neighbors may retain single-observation count noise. Fit a Poisson KL count factor model, separate cell library exposure from normalized topic state, and use Hellinger composition geometry. No gene/state/fate labels choose factors.','settings':'15factors matching the previous feature budget, same reciprocal30NN, original bounded spatial cost, root-support and alpha.97 forest. No coordinate/radius/branch/length search.','annotations':'Same count-aware state estimator, refitted to legitimately changed supports; these are expression-state labels, not experimental fates. All coverage/source changes reported.','prediction':'New seed202617000+original_case_seed,80/20 count allocation. Factor model fit ONLY to construction molecules; predict test using identical0.5per-gene count smoothing as the direct-cell profile baseline. Final full-count reconstruction scored separately against truth. No predictive test molecule chooses geometry settings.','zero_rows':'No expression candidates constructed for cells with zero retained-gene counts; unsupported cells abstain rather than receive invented expression. All such cases reported.','gate':'Report ALL outcomes and convergence. No automatic final release.'};(OUT/'PROTOCOL.json').write_text(json.dumps(protocol,indent=2))
 for file in sorted(IN.glob('*/SCORES.csv')):
  folder=file.parent;dest=OUT/folder.name;dest.mkdir(exist_ok=True)
  if (dest/'SCORES.csv').exists():rows.extend(pd.read_csv(dest/'SCORES.csv').to_dict('records'));predict.append(json.loads((dest/'COUNT_PREDICTION.json').read_text()));continue
  a=ad.read_h5ad(ROOT/'outputs/Local_state_geometry_v31_20261024/independent_simulation'/folder.name/'EXACT_COUNTS_AND_TRUTH.h5ad');x=a.X.toarray() if sparse.issparse(a.X) else np.asarray(a.X);condition=str(a.uns['condition']);seed=int(folder.name.rsplit('_',1)[1]);rng=np.random.default_rng(202617000+seed);train=rng.binomial(x.astype(int),.8);held=x-train;_,mean,fit_audit=fit_topics(train);q=(mean+.5)/(mean.sum(1,keepdims=True)+.5*x.shape[1]);baseline=(train+.5)/(train.sum(1,keepdims=True)+.5*x.shape[1]);gain=np.sum(held*(np.log(q)-np.log(baseline)),axis=1);prediction={'condition':condition,'seed':seed,'test_log_score_gain_per_molecule':float(gain.sum()/max(held.sum(),1)),**fit_audit};(dest/'COUNT_PREDICTION.json').write_text(json.dumps(prediction,indent=2));np.savez_compressed(dest/'EXACT_COUNT_PREDICTION_SPLIT.npz',construction=train,test=held,test_per_cell_log_score_gain=gain);predict.append(prediction)
  g,features,records=candidate(x,a.obsm['spatial'],np.repeat('unknown',a.n_obs));(dest/'FACTOR_FIT_AUDIT.json').write_text(json.dumps(records,indent=2));seeds=[int(a.obs_names.get_loc(s)) for s in S.roots_from_truth(a)];supports=S.supports(g,seeds);result={'nodes':[],'edges':[],'backbone':[]}
  for j,item in enumerate(supports):
   rid=f'R{j}';fit=S.constructors(g,item);ids=fit['nodes'];labels,audit=STATES.stable_hvg_kmeans(x,ids);pd.DataFrame(audit).to_csv(dest/f'{rid}_STATE_ANNOTATION_AUDIT.csv',index=False)
   for node,tau in zip(ids,fit['tau']):result['nodes'].append({'root_id':rid,'node_id':int(node),'unit_id':str(a.obs_names[node]),'branch_id':rid+'_'+labels[int(node)],'pseudotime':float(tau),'is_root':int(node)==seeds[j]})
   for v,u in enumerate(fit['parent_local']):
    if u<0:continue
    s,t=int(ids[u]),int(ids[v]);result['edges'].append({'root_id':rid,'source':s,'target':t,'source_name':str(a.obs_names[s]),'target_name':str(a.obs_names[t])})
    if labels[s]!=labels[t]:result['backbone'].append({'root_id':rid,'source_state':labels[s],'target_state':labels[t]})
  for kind in result:
   result[kind]=pd.DataFrame(result[kind],columns={'nodes':['root_id','node_id','unit_id','branch_id','pseudotime','is_root'],'edges':['root_id','source','target','source_name','target_name'],'backbone':['root_id','source_state','target_state']}[kind]);result[kind].to_csv(dest/(kind.upper()+'.csv'),index=False)
  truth=S.truth_context(a,list(map(str,a.uns['roots'])),seeds);metrics=S.Q.t0_metrics(condition,'Poisson_topic_geometry',result,truth);metrics.to_csv(dest/'UNCHANGED_ORIGINAL_SCORER.csv',index=False);r=metrics.loc[metrics.root_id.eq('ALL')].iloc[0];one={'condition':condition,'seed':seed,'fine_edge_F1':r.fine_edge_F1,'branch_ARI_rootwise':r.branch_ARI_rootwise,'pseudotime_spearman':r.pseudotime_spearman,'coverage':result['nodes'].unit_id.nunique()/a.n_obs,'all_factor_fits_converged':all(f['converged'] for f in records)};pd.DataFrame([one]).to_csv(dest/'SCORES.csv',index=False);rows.append(one);pd.DataFrame(rows).to_csv(OUT/'ALL_SCORES.partial.csv',index=False);print(condition,seed,'Poisson topic reconstruction scored',flush=True)
 a=pd.DataFrame(rows);a.to_csv(OUT/'ALL_SCORES.csv',index=False);pd.DataFrame(predict).to_csv(OUT/'COUNT_PREDICTION_SUMMARY.csv',index=False);old=pd.read_csv(IN/'ALL_SCORES.csv');old=old.loc[old['mode'].eq('full')&old.method.eq('CountAware_Programs')];m=a.merge(old,on=['condition','seed'],suffixes=('_new','_old'));effects=[]
 for key in ['fine_edge_F1','branch_ARI_rootwise','pseudotime_spearman','coverage']:
  delta=m[key+'_new']-m[key+'_old'];effects.append({'metric':key,'mean_gain':delta.mean(),'worst_condition_gain':delta.groupby(m.condition).mean().min(),'n_datasets':len(delta)})
 pd.DataFrame(effects).to_csv(OUT/'DEVELOPMENT_EFFECTS.csv',index=False);print(pd.DataFrame(effects).to_string(index=False),flush=True)

if __name__=='__main__':main()
