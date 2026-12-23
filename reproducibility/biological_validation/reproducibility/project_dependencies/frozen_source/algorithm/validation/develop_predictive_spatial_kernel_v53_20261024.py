"""Mechanistic adaptation experiment; all reused development regimes reported."""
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
from local_state_geometry_v31_20261024 import gabriel
from predictively_calibrated_spatial_kernel_v53_20261024 import calibrate,reconstruct
IN=ROOT/'outputs/Count_aware_program_revision_v33_20261024/development'
OUT=ROOT/'outputs/Predictive_spatial_kernel_v53_20261024/development'

def main():
 OUT.mkdir(parents=True,exist_ok=True);rows=[];calibrations=[]
 protocol={'role':'Same24 reused development datasets, not independent acceptance.','hypothesis':'Earlier spatial augmentations were imposed even when geometry conflicts with molecular progression. Estimate its contribution by predictive count likelihood rather than a fixed geometry penalty or hard radius.','split':'A fresh conditional allocation of every measured count into60% graph construction,20% coefficient calibration,20% independent test; seeds202616000+original_case_seed. Saved exact arrays. These are molecule splits, not biological replicates.','coefficient':'One coefficient per dataset fitted before root-conditioned reconstruction. Count-graph and measured-cell Gabriel-neighbor prediction use the SAME Jeffreys count profile estimator. Maximize calibration log-score analytically in a convex mixture; test molecules never choose coefficient. Root IDs, simulated truth and desired shape never enter coefficient fitting.','full_reconstruction':'After predictive diagnostic, refit candidate features on the complete observed counts as in the matched baseline. Same original support and source cells, same alpha.97. Mix individually normalized original-expression and measured-Gabriel kernels with the calibrated coefficient; new potential/parents. This final full-count refit is evaluated against simulation truth, not claimed to be molecule-heldout prediction.','scope':'Same original count-aware state labels for an isolated constructor contrast; not a claim of fate branch recovery. Spatial edges remain conditional state associations, not proof of migration. Original scorer unchanged.','gate':'Report ALL prediction and truth outcomes, worst-condition harms and actual parent changes. No automatic publication flag or coefficient selected on the original scorer.'}
 (OUT/'PROTOCOL.json').write_text(json.dumps(protocol,indent=2))
 for file in sorted(IN.glob('*/SCORES.csv')):
  folder=file.parent;dest=OUT/folder.name;dest.mkdir(exist_ok=True)
  if (dest/'SCORES.csv').exists():rows.extend(pd.read_csv(dest/'SCORES.csv').to_dict('records'));calibrations.append(json.loads((dest/'PREDICTIVE_CALIBRATION.json').read_text()));continue
  a=ad.read_h5ad(ROOT/'outputs/Local_state_geometry_v31_20261024/independent_simulation'/folder.name/'EXACT_COUNTS_AND_TRUTH.h5ad');x=a.X.toarray() if sparse.issparse(a.X) else np.asarray(a.X);xy=np.asarray(a.obsm['spatial']);condition=str(a.uns['condition']);seed=int(folder.name.rsplit('_',1)[1]);rng=np.random.default_rng(202616000+seed);train=rng.binomial(x.astype(int),.6);remaining=x-train;selection=rng.binomial(remaining.astype(int),.5);held=remaining-selection;train_graph,_=S.candidate(train,xy,np.repeat('unknown',len(x)));spatial=gabriel(xy,np.zeros(len(x),int));weight,audit,gain=calibrate(train,selection,held,train_graph,spatial);audit.update({'condition':condition,'seed':seed});(dest/'PREDICTIVE_CALIBRATION.json').write_text(json.dumps(audit,indent=2));np.savez_compressed(dest/'EXACT_MOLECULE_ALLOCATION_AND_TEST.npz',construction=train,calibration=selection,test=held,test_per_cell_log_score_gain=gain);calibrations.append(audit)
  seeds=[int(a.obs_names.get_loc(s)) for s in S.roots_from_truth(a)];g,_=S.candidate(x,xy,np.repeat('unknown',len(x)));items=S.supports(g,seeds);result={'nodes':[],'edges':[],'backbone':[]};states=pd.read_csv(folder/'full/CountAware_Programs/NODES.csv')
  for j,item in enumerate(items):
   rid=f'R{j}';old=S.constructors(g,item);ids=old['nodes'];si=pd.Index(ids).get_indexer(item['seeds']);local_spatial=gabriel(xy[ids],np.zeros(len(ids),int));fit=reconstruct(g[ids][:,ids],local_spatial,weight,si,ids,baseline_fit=old);labels=states.loc[states.root_id.eq(rid)].set_index('node_id').branch_id.to_dict();(dest/f'{rid}_ACTUAL_RECONSTRUCTION_AUDIT.json').write_text(json.dumps(fit['audit'],indent=2))
   for node,tau in zip(ids,fit['tau']):result['nodes'].append({'root_id':rid,'node_id':int(node),'unit_id':str(a.obs_names[node]),'branch_id':labels[int(node)],'pseudotime':float(tau),'is_root':int(node)==seeds[j]})
   for v,u in enumerate(fit['parent_local']):
    if u<0:continue
    s,t=int(ids[u]),int(ids[v]);result['edges'].append({'root_id':rid,'source':s,'target':t,'source_name':str(a.obs_names[s]),'target_name':str(a.obs_names[t])})
    if labels[s]!=labels[t]:result['backbone'].append({'root_id':rid,'source_state':str(labels[s]).removeprefix(rid+'_'),'target_state':str(labels[t]).removeprefix(rid+'_')})
  for kind in result:
   result[kind]=pd.DataFrame(result[kind],columns={'nodes':['root_id','node_id','unit_id','branch_id','pseudotime','is_root'],'edges':['root_id','source','target','source_name','target_name'],'backbone':['root_id','source_state','target_state']}[kind]);result[kind].to_csv(dest/(kind.upper()+'.csv'),index=False)
  truth=S.truth_context(a,list(map(str,a.uns['roots'])),seeds);metrics=S.Q.t0_metrics(condition,'Predictive_spatial_kernel',result,truth);metrics.to_csv(dest/'UNCHANGED_ORIGINAL_SCORER.csv',index=False);r=metrics.loc[metrics.root_id.eq('ALL')].iloc[0];row={'condition':condition,'seed':seed,'lambda_spatial':weight,'fine_edge_F1':r.fine_edge_F1,'branch_ARI_rootwise':r.branch_ARI_rootwise,'pseudotime_spearman':r.pseudotime_spearman,'coverage':result['nodes'].unit_id.nunique()/a.n_obs};pd.DataFrame([row]).to_csv(dest/'SCORES.csv',index=False);rows.append(row);pd.DataFrame(rows).to_csv(OUT/'ALL_SCORES.partial.csv',index=False);print(condition,seed,'predictive coefficient',round(weight,4),'complete reconstruction scored',flush=True)
 a=pd.DataFrame(rows);a.to_csv(OUT/'ALL_SCORES.csv',index=False);pd.DataFrame(calibrations).to_csv(OUT/'ALL_PREDICTIVE_CALIBRATIONS.csv',index=False);old=pd.read_csv(IN/'ALL_SCORES.csv');old=old.loc[old['mode'].eq('full')&old.method.eq('CountAware_Programs')];m=a.merge(old,on=['condition','seed'],suffixes=('_new','_old'));effects=[]
 for key in ['fine_edge_F1','branch_ARI_rootwise','pseudotime_spearman','coverage']:
  delta=m[key+'_new']-m[key+'_old'];effects.append({'metric':key,'mean_gain':delta.mean(),'worst_condition_gain':delta.groupby(m.condition).mean().min(),'n_datasets':len(delta)})
 pd.DataFrame(effects).to_csv(OUT/'DEVELOPMENT_EFFECTS.csv',index=False);print(pd.DataFrame(effects).to_string(index=False),flush=True)

if __name__=='__main__':main()
