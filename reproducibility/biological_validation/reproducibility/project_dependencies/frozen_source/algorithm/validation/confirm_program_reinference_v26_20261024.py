"""Fresh fixed-protocol test of genuine coarse-to-fine reinference."""
import os,sys,json,importlib.util,hashlib
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='2'
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
for p in ['algorithm/experimental','algorithm/validation']:sys.path.insert(0,str(ROOT/p))
import score_current_constructor_with_original_metrics_20261024 as S
from program_constrained_reinference_v26_20261024 import refit
import numpy as np
import pandas as pd
import networkx as nx
from scipy import sparse
OUT=ROOT/'outputs/Program_constrained_reinference_v26_20261024'
PROTOCOL={'method':'Original learned program labels (v9) are now used in tree construction, not just coloring/scoring. Split disconnected candidate regions, infer supplied-source-rooted directed state arborescence from upstream molecular conductance, retain candidate links only within states or selected state arcs, then refit the entire fine hitting potential and parents. No hard trunk/time cut or spatial radius.','fixed':'Original geometry, sources, affiliation, alpha and program estimator. No path-shape criterion. Every original supported cell must remain reachable.','draws':'12 unchanged simulator conditions x3 unique fresh seeds202611200..202611235. True initial cell only supplied equally. All origin/time/network labels withheld until scoring.','original_metrics':'Unchanged original t0_metrics; all coverage/ARI/state-edgeF1/PT outcomes saved.','new_endpoint':'Expected ancestry-compatible edge mass: original truth milestone probabilities and reflexive transitive closure of the TRUE root-specific milestone DAG, averaged per predicted edge then equally per supplied root. Computed only after fitting. Does not replace the original scorer.','gate':'Mean ancestry-compatible edge gain>=.02 with paired condition-stratified bootstrap95CI lower>0, state-edgeF1 mean loss no worse than-.02, signed PT mean loss no worse than-.02, exact coverage match. No primary significance claims from any previous candidate.','scope':'36 fresh simulator draws, not biological replication. Further held-out real-data and stability tests required before adoption.'}

def ancestry_score(a,result,rootnames):
 network=nx.DiGraph()
 for row in a.uns['milestone_network'].itertuples(index=False):network.add_edge(str(row[0]),str(row[1]))
 states=sorted(network.nodes());index={s:i for i,s in enumerate(states)};P=np.zeros((a.n_obs,len(states)));cellindex={str(s):i for i,s in enumerate(a.obs_names)}
 for r in a.uns['milestone_percentages'].itertuples():P[cellindex[str(r.cell_id)],index[str(r.milestone_id)]]=float(r.percentage)
 values=[]
 for j,root in enumerate(rootnames):
  sub=network.subgraph({root}|nx.descendants(network,root));A=np.zeros((len(states),len(states)))
  for u in sub:
   for v in {u}|nx.descendants(sub,u):A[index[u],index[v]]=1
  e=result['edges'].loc[result['edges'].root_id.eq(f'R{j}')]
  ed=e[['source','target']].to_numpy(int)
  values.append(float(np.mean(np.einsum('ij,ij->i',P[ed[:,0]]@A,P[ed[:,1]]))) if len(ed) else 0.)
 return float(np.mean(values))

def main():
 OUT.mkdir(parents=True,exist_ok=True);pp=OUT/'PROTOCOL.json'
 if pp.exists():assert json.loads(pp.read_text())==PROTOCOL
 else:pp.write_text(json.dumps(PROTOCOL,indent=2))
 scorer=ROOT/'algorithm/experimental/final_tree_method_development/run_phase_a_case_v1_1.py';sha=hashlib.sha256(scorer.read_bytes()).hexdigest()
 path=ROOT/'outputs/Fig3_teammate_reproduction_20261015/NicheForest_Fig3_Reproduction/simulate/make_multiorigin_spatial.py';spec=importlib.util.spec_from_file_location('fresh_program_sim',path);sim=importlib.util.module_from_spec(spec);spec.loader.exec_module(sim);rows=[];changes=[]
 for ci,(condition,cfg) in enumerate(sim.grid_conditions()):
  for repeat in range(3):
   seed=202611200+3*ci+repeat;dest=OUT/f'{condition}_{seed}';dest.mkdir(exist_ok=True)
   if (dest/'SCORES.csv').exists():rows+=pd.read_csv(dest/'SCORES.csv').to_dict('records');continue
   a=sim.simulate(name=condition,condition=condition,seed=seed,cells_per_edge=35,**cfg);a.write_h5ad(dest/'EXACT_COUNTS_AND_TRUTH.h5ad');counts=a.X.toarray() if sparse.issparse(a.X) else np.asarray(a.X)
   graph,pc=S.candidate(counts,a.obsm['spatial'],np.repeat('unknown',a.n_obs));seeds=[int(a.obs_names.get_loc(s)) for s in S.roots_from_truth(a)];supports=S.supports(graph,seeds);names=a.obs_names.astype(str);results={m:{'nodes':[],'edges':[],'backbone':[]} for m in ['Original_Multipath','Program_Reinference']}
   for j,item in enumerate(supports):
    rid=f'R{j}';ids=item['nodes'];old=S.constructors(graph,item);labels,_=S.BRANCH.stable_hvg_kmeans(counts,list(map(int,ids)),complexity_penalty=.1);si=pd.Index(ids).get_indexer(item['seeds'])
    new=refit(graph[ids][:,ids],old['h'],si,np.array([labels[int(i)] for i in ids]),ids)
    changes.append({'condition':condition,'seed':seed,'root_id':rid,'n_cells':len(ids),'changed_parents':int(np.sum(old['parent_local']!=new['parent_local'])),'n_program_regions':new['n_program_regions'],'old_candidates':new['n_initial_candidate_edges'],'state_supported_candidates':new['n_retained_candidate_edges']})
    for method,f in [('Original_Multipath',old),('Program_Reinference',new)]:
     r=results[method];tau=dict(zip(ids,f['tau']))
     for node in ids:r['nodes'].append({'root_id':rid,'node_id':int(node),'unit_id':str(names[node]),'branch_id':rid+'_'+labels[int(node)],'pseudotime':float(tau[node]),'is_root':int(node)==seeds[j]})
     for v,u in enumerate(f['parent_local']):
      if u<0:continue
      x,y=int(ids[u]),int(ids[v]);r['edges'].append({'root_id':rid,'source':x,'target':y,'source_name':str(names[x]),'target_name':str(names[y])})
      if labels[x]!=labels[y]:r['backbone'].append({'root_id':rid,'source_state':labels[x],'target_state':labels[y]})
   # First use of simulation labels/network beyond the supplied initial cells.
   truth=S.truth_context(a,list(map(str,a.uns['roots'])),seeds);local=[]
   for method,result in results.items():
    for k in result:result[k]=pd.DataFrame(result[k],columns={'nodes':['root_id','node_id','unit_id','branch_id','pseudotime','is_root'],'edges':['root_id','source','target','source_name','target_name'],'backbone':['root_id','source_state','target_state']}[k])
    folder=dest/method;folder.mkdir(exist_ok=True)
    for k,df in result.items():df.to_csv(folder/(k.upper()+'.csv'),index=False)
    metrics=S.Q.t0_metrics(condition,method,result,truth);metrics.to_csv(folder/'UNCHANGED_ORIGINAL_SCORER.csv',index=False);r=metrics.loc[metrics.root_id.eq('ALL')].iloc[0]
    local.append({'condition':condition,'seed':seed,'method':method,'coverage':result['nodes'].unit_id.nunique()/a.n_obs,'branch_ARI_rootwise':r.branch_ARI_rootwise,'fine_edge_F1':r.fine_edge_F1,'pseudotime_spearman':r.pseudotime_spearman,'ancestry_compatible_edge_mass':ancestry_score(a,result,list(map(str,a.uns['roots']))),'is_forest':r.is_forest})
   pd.DataFrame(local).to_csv(dest/'SCORES.csv',index=False);rows+=local;pd.DataFrame(rows).to_csv(OUT/'ALL_METRICS.partial.csv',index=False);pd.DataFrame(changes).to_csv(OUT/'GENUINE_RECONSTRUCTION_CHANGES.csv',index=False);print(condition,seed,'reinference scored',flush=True)
 result=pd.DataFrame(rows);result.to_csv(OUT/'ALL_METRICS.csv',index=False);diff={}
 for metric in ['coverage','fine_edge_F1','pseudotime_spearman','ancestry_compatible_edge_mass']:
  p=result.pivot(index=['condition','seed'],columns='method',values=metric);diff[metric]=p.Program_Reinference-p.Original_Multipath
 effects=pd.DataFrame(diff);effects.to_csv(OUT/'PAIRED_EFFECTS.csv');arrays=[g.ancestry_compatible_edge_mass.to_numpy() for _,g in effects.reset_index().groupby('condition')];rng=np.random.default_rng(202611240);boots=np.array([np.mean(np.concatenate([rng.choice(x,len(x),replace=True) for x in arrays])) for _ in range(9999)]);ci=np.quantile(boots,[.025,.975]);m=effects.mean()
 passed=bool(m.ancestry_compatible_edge_mass>=.02 and ci[0]>0 and m.fine_edge_F1>=-.02 and m.pseudotime_spearman>=-.02 and np.allclose(effects.coverage,0))
 decision={'n_fresh_independent_simulator_draws':len(effects),'mean_paired_effects':m.to_dict(),'ancestry_edge_gain_paired95CI':ci.tolist(),'gate_pass':passed,'full_release_accepted':False,'original_scorer_sha256':sha};assert hashlib.sha256(scorer.read_bytes()).hexdigest()==sha
 (OUT/'DECISION.json').write_text(json.dumps(decision,indent=2));print(decision,flush=True)

if __name__=='__main__':main()
