"""Matched support-rule ablation with fixed roots and original scoring."""
import os,sys,json
from pathlib import Path
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='2'
ROOT=Path(__file__).resolve().parents[2]
for p in ['algorithm/experimental','algorithm/validation']:sys.path.insert(0,str(ROOT/p))
import numpy as np
import pandas as pd
import anndata as ad
from scipy import sparse
from scipy.sparse.csgraph import dijkstra
from sklearn.metrics import adjusted_rand_score
import score_current_constructor_with_original_metrics_20261024 as S
import count_aware_program_estimator_v33_20261024 as STATES
from competing_root_supports_v45_20261024 import supports
IN=ROOT/'outputs/Count_aware_program_revision_v33_20261024/development'
OUT=ROOT/'outputs/Competing_root_supports_v45_20261024/development'

def main():
 OUT.mkdir(parents=True,exist_ok=True);rows=[];membership=[]
 protocol={'role':'Same24 fixed development cases. Not independent confirmation.','hypothesis':'Nearest-path-distance softmax support ignores many-path competition between fixed roots. Compare with discounted competing absorbing-root affinities on the exact same graph, alpha.97 and membership cutoff.2 unchanged.','protected':'Root IDs, source counts, graph construction, counts and spatial coordinates fixed. Only root support rule changes; root finding and original scorer unchanged. State estimator is the same count-aware proposal, fitted on each selected cohort.','interpretation':'Root-affinity discrimination, downstream state/order diagnostics; not causal interaction or biological lineage proof. Unsupported components remain unsupported.','outcomes':'Original metrics plus origin-assignment ARI/Brier as an explicitly synthetic provenance diagnostic. Different membership legitimately changes evaluated support; report overall and per-root coverage, sizes and every case, not just ARI.'}
 (OUT/'PROTOCOL.json').write_text(json.dumps(protocol,indent=2))
 for path in sorted(IN.glob('*/SCORES.csv')):
  folder=path.parent;dest=OUT/folder.name;dest.mkdir(exist_ok=True)
  if (dest/'SCORES.csv').exists():rows.extend(pd.read_csv(dest/'SCORES.csv').to_dict('records'));membership.extend(pd.read_csv(dest/'MEMBERSHIP_METRICS.csv').to_dict('records'));continue
  a=ad.read_h5ad(ROOT/'outputs/Local_state_geometry_v31_20261024/independent_simulation'/folder.name/'EXACT_COUNTS_AND_TRUTH.h5ad');x=a.X.toarray() if sparse.issparse(a.X) else np.asarray(a.X);condition=str(a.uns['condition']);seed=int(folder.name.rsplit('_',1)[1]);seeds=[int(a.obs_names.get_loc(s)) for s in S.roots_from_truth(a)];g,_=S.candidate(x,a.obsm['spatial'],np.repeat('unknown',a.n_obs));items,p,record=supports(g,[np.array([s]) for s in seeds]);(dest/'SUPPORT_AUDIT.json').write_text(json.dumps(record,indent=2));np.savez_compressed(dest/'EXACT_COMPETING_AFFINITIES.npz',probabilities=p,source_ids=seeds,cell_names=a.obs_names.astype(str).to_numpy(dtype=str))
  dist=np.array([dijkstra(g,directed=False,indices=s) for s in seeds]).T;nearest=dist.min(1);valid=np.isfinite(nearest);positive=nearest[valid&(nearest>0)];scale=np.median(positive) if len(positive) else 1.;oldp=np.zeros_like(p);oldp[valid]=np.exp(-(dist[valid]-nearest[valid,None])/max(scale,1e-8));oldp/=np.maximum(oldp.sum(1,keepdims=True),1e-300)
  origin=a.obs.origin.astype(int).to_numpy();onehot=np.eye(len(seeds))[origin];mm=[]
  for name,prob in [('Distance_softmax',oldp),('Competing_absorption',p)]:
   mask=prob.sum(1)>0;mm.append({'condition':condition,'seed':seed,'method':name,'n_supported_cells':int(mask.sum()),'origin_assignment_ARI':adjusted_rand_score(origin[mask],np.argmax(prob[mask],axis=1)),'origin_Brier_score':float(np.mean(np.sum((prob[mask]-onehot[mask])**2,axis=1)))})
  pd.DataFrame(mm).to_csv(dest/'MEMBERSHIP_METRICS.csv',index=False);membership.extend(mm)
  result={'nodes':[],'edges':[],'backbone':[]};support_rows=[]
  for j,item in enumerate(items):
   rid=f'R{j}';fit=S.constructors(g,item);ids=fit['nodes'];labels,audit=STATES.stable_hvg_kmeans(x,ids);pd.DataFrame(audit).to_csv(dest/f'{rid}_EXPRESSION_STATE_AUDIT.csv',index=False);support_rows.append({'root_id':rid,'n_selected_cells':len(ids),'n_actual_sources':len(item['seeds']),'n_synthetic_same_origin_cells':int(np.sum(origin[ids]==j))})
   for node,tau in zip(ids,fit['tau']):result['nodes'].append({'root_id':rid,'node_id':int(node),'unit_id':str(a.obs_names[node]),'branch_id':rid+'_'+labels[int(node)],'pseudotime':float(tau),'is_root':int(node)==seeds[j]})
   for v,u in enumerate(fit['parent_local']):
    if u<0:continue
    s,t=int(ids[u]),int(ids[v]);result['edges'].append({'root_id':rid,'source':s,'target':t,'source_name':str(a.obs_names[s]),'target_name':str(a.obs_names[t])})
    if labels[s]!=labels[t]:result['backbone'].append({'root_id':rid,'source_state':labels[s],'target_state':labels[t]})
  pd.DataFrame(support_rows).to_csv(dest/'ROOT_SUPPORT_SIZES.csv',index=False)
  for kind in result:
   result[kind]=pd.DataFrame(result[kind],columns={'nodes':['root_id','node_id','unit_id','branch_id','pseudotime','is_root'],'edges':['root_id','source','target','source_name','target_name'],'backbone':['root_id','source_state','target_state']}[kind]);result[kind].to_csv(dest/(kind.upper()+'.csv'),index=False)
  truth=S.truth_context(a,list(map(str,a.uns['roots'])),seeds);metrics=S.Q.t0_metrics(condition,'Competing_roots',result,truth);metrics.to_csv(dest/'UNCHANGED_ORIGINAL_SCORER.csv',index=False);r=metrics.loc[metrics.root_id.eq('ALL')].iloc[0];one={'condition':condition,'seed':seed,'method':'Competing_roots','fine_edge_F1':r.fine_edge_F1,'branch_ARI_rootwise':r.branch_ARI_rootwise,'pseudotime_spearman':r.pseudotime_spearman,'coverage':result['nodes'].unit_id.nunique()/a.n_obs};pd.DataFrame([one]).to_csv(dest/'SCORES.csv',index=False);rows.append(one);pd.DataFrame(rows).to_csv(OUT/'ALL_SCORES.partial.csv',index=False);print(condition,seed,'competing root support scored',flush=True)
 new=pd.DataFrame(rows);new.to_csv(OUT/'ALL_SCORES.csv',index=False);pd.DataFrame(membership).to_csv(OUT/'MEMBERSHIP_METRICS.csv',index=False);old=pd.read_csv(IN/'ALL_SCORES.csv');old=old.loc[old['mode'].eq('full')&old.method.eq('CountAware_Programs')];m=new.merge(old,on=['condition','seed'],suffixes=('_new','_old'));effects=[]
 for key in ['fine_edge_F1','branch_ARI_rootwise','pseudotime_spearman','coverage']:
  delta=m[key+'_new']-m[key+'_old'];effects.append({'metric':key,'mean_gain':delta.mean(),'worst_condition_gain':delta.groupby(m.condition).mean().min(),'n_datasets':len(delta)})
 pd.DataFrame(effects).to_csv(OUT/'DEVELOPMENT_EFFECTS.csv',index=False);print(pd.DataFrame(effects).to_string(index=False),flush=True)

if __name__=='__main__':main()
