"""Fresh fixed-protocol check of one structural parent-objective change.

No drawing, parameter search, old-sample-size reuse or original scorer edit.
"""
import os,sys,json,hashlib,importlib.util
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='2'
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
for p in ['algorithm/experimental','algorithm/validation']:sys.path.insert(0,str(ROOT/p))
import score_current_constructor_with_original_metrics_20261024 as S
from root_conditioned_map_tree_20261024 import map_parents
import numpy as np
import pandas as pd
import networkx as nx
from scipy import sparse
OUT=ROOT/'outputs/Tree_root_cause_audit_20261024/fresh_objective_confirmation'
PROTOCOL={'experiment':'One structural objective only: whole source-conditioned MAP path versus original minimum single edge cost','parameters':'All feature, graph, membership, alpha and grouping settings unchanged. No parameter search or plot-dependent choice.','datasets':'12 original simulator conditions x2 fresh seeds202610600,202610601;35cells/edge,300genes. Same simulator family, not independent biological data.','roots':'True initial cell supplied equally. Finding roots not evaluated.','isolation':'Primary grouping fixed to the same original v9 stable-HVG program labels. Same nodes, sources, h and pseudotime; only parent edges may change.','scoring':'Original run_phase_a_case_v1_1.t0_metrics unchanged, all outcomes reported.','primary':'Equal-root state-edge F1 per dataset, MAP minus greedy, condition-stratified paired bootstrap95CI9999 resamples.','adoption_gate':'Mean state-edge F1 gain>=.01 and CI lower>0; identical coverage and pseudotime, worst condition mean gain>=-.05; only a structural benchmark pass, not a biological release.'}

def main():
 OUT.mkdir(exist_ok=True,parents=True);pp=OUT/'PROTOCOL.json'
 if pp.exists():assert json.loads(pp.read_text())==PROTOCOL
 else:pp.write_text(json.dumps(PROTOCOL,indent=2))
 scorer=ROOT/'algorithm/experimental/final_tree_method_development/run_phase_a_case_v1_1.py';sha=hashlib.sha256(scorer.read_bytes()).hexdigest()
 path=ROOT/'outputs/Fig3_teammate_reproduction_20261015/NicheForest_Fig3_Reproduction/simulate/make_multiorigin_spatial.py'
 spec=importlib.util.spec_from_file_location('locked_sim',path);sim=importlib.util.module_from_spec(spec);spec.loader.exec_module(sim)
 rows=[]
 for condition,cfg in sim.grid_conditions():
  for seed in [202610600,202610601]:
   dest=OUT/f'{condition}_{seed}';dest.mkdir(exist_ok=True)
   if (dest/'SCORES.csv').exists():rows.extend(pd.read_csv(dest/'SCORES.csv').to_dict('records'));continue
   a=sim.simulate(name=condition,condition=condition,seed=seed,cells_per_edge=35,**cfg)
   a.write_h5ad(dest/'EXACT_NEW_COUNTS_AND_TRUTH.h5ad')
   counts=a.X.toarray() if sparse.issparse(a.X) else np.asarray(a.X)
   graph,pc=S.candidate(counts,a.obsm['spatial'],np.repeat('unknown',a.n_obs))
   seeds=[int(a.obs_names.get_loc(s)) for s in S.roots_from_truth(a)];supports=S.supports(graph,seeds)
   names=a.obs_names.astype(str);results={m:{'nodes':[],'edges':[],'backbone':[]} for m in ['Original_greedy','Conditioned_path_MAP']}
   for j,item in enumerate(supports):
    rid=f'R{j}';ids=item['nodes'];fit=S.constructors(graph,item);si=pd.Index(ids).get_indexer(item['seeds'])
    new,objective=map_parents(graph[ids][:,ids],fit['h'],ids,si)
    labels,_=S.BRANCH.stable_hvg_kmeans(counts,list(map(int,ids)),complexity_penalty=.1)
    tau=dict(zip(ids,fit['tau']))
    for method,parent in [('Original_greedy',fit['parent_local']),('Conditioned_path_MAP',new)]:
     rr=results[method]
     for node in ids:rr['nodes'].append({'root_id':rid,'node_id':int(node),'unit_id':str(names[node]),'branch_id':rid+'_'+labels[int(node)],'pseudotime':float(tau[node]),'is_root':int(node)==seeds[j]})
     for k,p in enumerate(parent):
      if p<0:continue
      u,v=int(ids[p]),int(ids[k]);assert tau[u]<tau[v]
      rr['edges'].append({'root_id':rid,'source':u,'target':v,'source_name':str(names[u]),'target_name':str(names[v])})
      if labels[u]!=labels[v]:rr['backbone'].append({'root_id':rid,'source_state':labels[u],'target_state':labels[v]})
   truth=S.truth_context(a,list(map(str,a.uns['roots'])),seeds);local=[]
   for method,rr in results.items():
    for key in rr:rr[key]=pd.DataFrame(rr[key],columns={'nodes':['root_id','node_id','unit_id','branch_id','pseudotime','is_root'],'edges':['root_id','source','target','source_name','target_name'],'backbone':['root_id','source_state','target_state']}[key])
    folder=dest/method;folder.mkdir(exist_ok=True)
    for key,df in rr.items():df.to_csv(folder/(key.upper()+'.csv'),index=False)
    metrics=S.Q.t0_metrics(condition,method,rr,truth);metrics.to_csv(folder/'UNCHANGED_ORIGINAL_SCORER.csv',index=False)
    r=metrics.loc[metrics.root_id.eq('ALL')].iloc[0]
    local.append({'condition':condition,'seed':seed,'method':method,'coverage':rr['nodes'].unit_id.nunique()/a.n_obs,'branch_ARI_rootwise':r.branch_ARI_rootwise,'fine_edge_F1':r.fine_edge_F1,'pseudotime_spearman':r.pseudotime_spearman,'is_forest':r.is_forest})
   pd.DataFrame(local).to_csv(dest/'SCORES.csv',index=False);rows+=local
   pd.DataFrame(rows).to_csv(OUT/'ALL_SCORES.partial.csv',index=False)
   print(condition,seed,'scored',flush=True)
 rr=pd.DataFrame(rows);rr.to_csv(OUT/'ALL_SCORES.csv',index=False)
 p=rr.pivot(index=['condition','seed'],columns='method',values='fine_edge_F1');p['gain']=p.Conditioned_path_MAP-p.Original_greedy
 p.to_csv(OUT/'PAIRED_STATE_EDGE_F1.csv');arrays=[g.gain.to_numpy() for _,g in p.reset_index().groupby('condition')];rng=np.random.default_rng(202610602)
 boots=np.array([np.mean(np.concatenate([rng.choice(a,len(a),replace=True) for a in arrays])) for _ in range(9999)])
 ci=np.quantile(boots,[.025,.975]);means=p.gain.groupby(level='condition').mean()
 invariants={}
 for field in ['coverage','branch_ARI_rootwise','pseudotime_spearman']:
  x=rr.pivot(index=['condition','seed'],columns='method',values=field);invariants[field]=bool(np.allclose(x.Conditioned_path_MAP,x.Original_greedy,equal_nan=True))
 passed=bool(p.gain.mean()>=.01 and ci[0]>0 and means.min()>=-.05 and all(invariants.values()))
 # The same random seed is crossed over conditions. Those conditions are
 # correlated, so the within-condition bootstrap is NOT an independence-
 # validated confidence interval. Save seed-block effects and report this
 # batch as a correlated development pilot, never 24 independent replicates.
 blocks=p.gain.groupby(level='seed').mean();blocks.to_csv(OUT/'INDEPENDENT_SEED_BLOCK_EFFECTS.csv')
 decision={'n_new_condition_seed_cases':len(p),'n_distinct_seed_blocks':len(blocks),'inference_status':'Correlated development pilot; only two independent simulator seed blocks. No confirmatory uncertainty or significance claim.','mean_state_edge_F1_gain':float(p.gain.mean()),'within_condition_bootstrap_interval_NOT_independence_validated':ci.tolist(),'seed_block_effects':{str(k):float(v) for k,v in blocks.items()},'worst_condition_mean_gain':float(means.min()),'invariants':invariants,'numerical_gate_pass':passed,'structural_confirmation_pass':False,'biological_release_accepted':False,'scorer_sha256':sha}
 assert hashlib.sha256(scorer.read_bytes()).hexdigest()==sha
 (OUT/'DECISION.json').write_text(json.dumps(decision,indent=2));rr.groupby('method')[['coverage','branch_ARI_rootwise','fine_edge_F1','pseudotime_spearman']].mean().to_csv(OUT/'METHOD_MEANS.csv')
 print(decision,flush=True)

if __name__=='__main__':main()
