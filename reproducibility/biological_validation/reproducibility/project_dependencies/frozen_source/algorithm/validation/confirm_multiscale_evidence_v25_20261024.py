"""One fixed, genuinely rewired forest; unchanged original topology scorer."""
import os,sys,json,importlib.util,hashlib
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='2'
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
for p in ['algorithm/experimental','algorithm/validation']:sys.path.insert(0,str(ROOT/p))
import score_current_constructor_with_original_metrics_20261024 as S
from multiscale_evidence_forest_v25_20261024 import rewire
import numpy as np
import pandas as pd
from scipy import sparse
OUT=ROOT/'outputs/Multiscale_evidence_forest_v25_20261024'
PROTOCOL={'method':'Freeze the original count-derived fine graph/order/source support; group connected nonsource equal-stage subtrees by increasing ORIGINAL edge cost, mass<=original measured median9. Reestimate every unit ENTRY parent from aggregated upstream inter-unit conductance; only original candidate edges and strictly earlier fine potentials allowed.','difference':'Changes actual fine parent edges, not visual contraction/pruning; no root movement, added point, smoothing, new radius or geometric target. Fine-cell pseudotime never replaced by unit time.','confirmation':'12 original simulator conditions x3 fresh independent seed draws202611100..202611135 in grid order;35cells/edge;true initial cell supplied equally, no origin/branch/time/stage in fit.','isolation':'Exact same raw cells, sources, potential and original stableHVGv9 program labels. Change parent objective only.','scoring':'Original unchanged t0_metrics. Primary dataset equal-root fine_edge_F1 difference; coverage/ARI/PT identical by construction.','gate':'Mean state-edgeF1 gain>=.01, condition-stratified paired bootstrap95CI lower>0, worst condition mean gain>=-.05, coverage and order unchanged. No path-length/shape or marker-based selection.','scope':'New simulator draws, not independent biological replication. Positive result still requires real-panel validation and technical stability before adopting final model.'}

def main():
 OUT.mkdir(parents=True,exist_ok=True);pp=OUT/'PROTOCOL.json'
 if pp.exists():assert json.loads(pp.read_text())==PROTOCOL
 else:pp.write_text(json.dumps(PROTOCOL,indent=2))
 scorer=ROOT/'algorithm/experimental/final_tree_method_development/run_phase_a_case_v1_1.py';sha=hashlib.sha256(scorer.read_bytes()).hexdigest()
 path=ROOT/'outputs/Fig3_teammate_reproduction_20261015/NicheForest_Fig3_Reproduction/simulate/make_multiorigin_spatial.py';spec=importlib.util.spec_from_file_location('fresh_multiscale_sim',path);sim=importlib.util.module_from_spec(spec);spec.loader.exec_module(sim);rows=[];audit=[]
 for ci,(condition,cfg) in enumerate(sim.grid_conditions()):
  for repeat in range(3):
   seed=202611100+3*ci+repeat;dest=OUT/f'{condition}_{seed}';dest.mkdir(exist_ok=True)
   if (dest/'SCORES.csv').exists():rows+=pd.read_csv(dest/'SCORES.csv').to_dict('records');continue
   a=sim.simulate(name=condition,condition=condition,seed=seed,cells_per_edge=35,**cfg);a.write_h5ad(dest/'EXACT_COUNTS_AND_TRUTH.h5ad');counts=a.X.toarray() if sparse.issparse(a.X) else np.asarray(a.X)
   graph,pc=S.candidate(counts,a.obsm['spatial'],np.repeat('unknown',a.n_obs));seeds=[int(a.obs_names.get_loc(s)) for s in S.roots_from_truth(a)];supports=S.supports(graph,seeds);names=a.obs_names.astype(str)
   results={method:{'nodes':[],'edges':[],'backbone':[]} for method in ['Original_Multipath','Multiscale_Evidence']}
   for j,item in enumerate(supports):
    rid=f'R{j}';ids=item['nodes'];f=S.constructors(graph,item);labels,_=S.BRANCH.stable_hvg_kmeans(counts,list(map(int,ids)),complexity_penalty=.1);tau=dict(zip(ids,f['tau']))
    parent,units,record=rewire(graph[ids][:,ids],f['h'],f['parent_local'],ids);record.update({'condition':condition,'seed':seed,'root_id':rid});audit.append(record)
    for method,p in [('Original_Multipath',f['parent_local']),('Multiscale_Evidence',parent)]:
     rr=results[method]
     for node in ids:rr['nodes'].append({'root_id':rid,'node_id':int(node),'unit_id':str(names[node]),'branch_id':rid+'_'+labels[int(node)],'pseudotime':float(tau[node]),'is_root':int(node)==seeds[j]})
     for v,u in enumerate(p):
      if u<0:continue
      x,y=int(ids[u]),int(ids[v]);rr['edges'].append({'root_id':rid,'source':x,'target':y,'source_name':str(names[x]),'target_name':str(names[y])})
      if labels[x]!=labels[y]:rr['backbone'].append({'root_id':rid,'source_state':labels[x],'target_state':labels[y]})
   truth=S.truth_context(a,list(map(str,a.uns['roots'])),seeds);local=[]
   for method,result in results.items():
    for k in result:result[k]=pd.DataFrame(result[k],columns={'nodes':['root_id','node_id','unit_id','branch_id','pseudotime','is_root'],'edges':['root_id','source','target','source_name','target_name'],'backbone':['root_id','source_state','target_state']}[k])
    folder=dest/method;folder.mkdir(exist_ok=True)
    for k,df in result.items():df.to_csv(folder/(k.upper()+'.csv'),index=False)
    metrics=S.Q.t0_metrics(condition,method,result,truth);metrics.to_csv(folder/'UNCHANGED_ORIGINAL_SCORER.csv',index=False);r=metrics.loc[metrics.root_id.eq('ALL')].iloc[0]
    local.append({'condition':condition,'seed':seed,'method':method,'coverage':result['nodes'].unit_id.nunique()/a.n_obs,'branch_ARI_rootwise':r.branch_ARI_rootwise,'fine_edge_F1':r.fine_edge_F1,'pseudotime_spearman':r.pseudotime_spearman,'is_forest':r.is_forest})
   pd.DataFrame(local).to_csv(dest/'SCORES.csv',index=False);rows+=local;pd.DataFrame(rows).to_csv(OUT/'ALL_METRICS.partial.csv',index=False);pd.DataFrame(audit).to_csv(OUT/'STRUCTURAL_CHANGE_AUDIT.csv',index=False);print(condition,seed,'original scorer complete',flush=True)
 result=pd.DataFrame(rows);result.to_csv(OUT/'ALL_METRICS.csv',index=False);paired=result.pivot(index=['condition','seed'],columns='method',values='fine_edge_F1');paired['gain']=paired.Multiscale_Evidence-paired.Original_Multipath;paired.to_csv(OUT/'PAIRED_STATE_EDGE_F1.csv')
 rng=np.random.default_rng(202611140);arrays=[g.gain.to_numpy() for _,g in paired.reset_index().groupby('condition')];boots=np.array([np.mean(np.concatenate([rng.choice(x,len(x),replace=True) for x in arrays])) for _ in range(9999)]);ci=np.quantile(boots,[.025,.975]);invariants={}
 for field in ['coverage','branch_ARI_rootwise','pseudotime_spearman']:
  x=result.pivot(index=['condition','seed'],columns='method',values=field);invariants[field]=bool(np.allclose(x.Multiscale_Evidence,x.Original_Multipath,equal_nan=True))
 passed=bool(paired.gain.mean()>=.01 and ci[0]>0 and paired.gain.groupby(level='condition').mean().min()>=-.05 and all(invariants.values()))
 decision={'n_independent_simulator_draws':len(paired),'mean_state_edge_F1_gain':float(paired.gain.mean()),'paired_stratified_bootstrap95CI':ci.tolist(),'worst_condition_mean_gain':float(paired.gain.groupby(level='condition').mean().min()),'invariants':invariants,'topology_gate_pass':passed,'full_release_accepted':False,'original_scorer_sha256':sha};assert hashlib.sha256(scorer.read_bytes()).hexdigest()==sha
 (OUT/'DECISION.json').write_text(json.dumps(decision,indent=2));print(decision,flush=True)

if __name__=='__main__':main()
