"""Program-homogeneous connected-state evidence, no size/radius tuning.

Replaces the arbitrary size-limited coarse observations by learned expression
program boundaries. Original fine order/coverage/sources are not approximated.
"""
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
OUT=ROOT/'outputs/Program_evidence_forest_v28_20261024'
CONSISTENT=os.environ.get('NICHEFOREST_PROGRAM_PARENT')=='consistent'
LOCAL_STATE=os.environ.get('NICHEFOREST_PROGRAM_PARENT')=='local_state'
PARETO=os.environ.get('NICHEFOREST_PROGRAM_PARENT')=='pareto'
LOCKED_CONFIRM=CONSISTENT and os.environ.get('NICHEFOREST_LOCKED_CONFIRMATION')=='1'
METHOD='Pareto_State' if PARETO else 'Local_State' if LOCAL_STATE else 'Program_Consistent' if CONSISTENT else 'Program_Evidence'
PROTOCOL={'method':'Preserve original raw h/graph/source/support. Contract CONNECTED, nonsource equal-program equal-clinical-stage subtrees; no unit-size cap, physical radius, imposed trunk or time bins. Reestimate each earliest-entry parent from upstream multicell conductance. All fine nodes/edges remain actual candidate cells.','programs':'Original unchanged stableHVGv9 learned programs, same labels for both old and revised trees. No synthetic branch/time labels in fitting.','draws':'12 unchanged simulator conditions x3 unique fresh seeds202611400..202611435;35cells/edge, true initial cells supplied equally.','scoring':'Original unmodified t0_metrics, same outputs. Primary equal-root fine/state-edgeF1 paired difference at identical original-cell resolution.','gate':'Mean F1 gain>=.01 and paired stratified bootstrap95CI lower>0; worst condition mean gain>=-.05; exact coverage/ARI/pseudotime invariants. All failures recorded, no choice by plot appearance.','scope':'A new structural hypothesis on fresh simulator draws. Not independent biological replication; real-data source, state and stability checks required before freeze.'}
if CONSISTENT:
 from program_consistent_parent_v29_20261024 import reconstruct
 OUT=ROOT/'outputs/Program_consistent_forest_v29_20261024'
 PROTOCOL=dict(PROTOCOL)
 PROTOCOL['method']='Every fine-cell parent is reestimated in the existing increasing-h DAG. Prefer upstream same-program candidates; at a state frontier use observed upstream inter-program conductance. No new numerical penalty, radius, trunk cut or branch count; all original fine cells/sources/order preserved.'
 PROTOCOL['draws']='12 unchanged simulator conditions x3 unique fresh seeds202611500..202611535;35cells/edge. Same supplied initial cells; labels/time/network withheld until scoring.'
if LOCKED_CONFIRM:
 OUT=OUT/'locked_independent_confirmation'
 PROTOCOL=dict(PROTOCOL)
 PROTOCOL['draws']='12 unchanged simulator conditions x5 untouched unique seeds202611700..202611759. Method locked after the prior36 development draws.'
 PROTOCOL['gate']='Confirm a MODEST positive F1 effect: paired mean gain>0 and paired stratified95CI lower>0; worst condition mean>=-.02; exact coverage/ARI/PT. This does NOT retroactively pass the earlier1percentage-point development gate and does NOT support a large-effect claim. Further real-data emission/stability checks required.'
if LOCAL_STATE:
 from local_state_geometry_v31_20261024 import reconstruct
 OUT=ROOT/'outputs/Local_state_geometry_v31_20261024/independent_simulation'
 PROTOCOL=dict(PROTOCOL)
 PROTOCOL['method']='Count-trained v29 upstream program choice. Among original increasing-h expression candidates and same-program Gabriel neighbors, choose the shortest measured projected edge in that chosen parent program. No radius, state count, curvature weight or desired trajectory extent. Exact original fine order and source sets preserved.'
 PROTOCOL['draws']='12 unchanged conditions x5 untouched seeds202612000..202612059. Hypothesis fixed before these outcomes.'
 PROTOCOL['gate']='Positive mean original state-edgeF1 difference and paired stratified95CI lower>0; worst condition mean>=-.02; unchanged coverage/ARI/PT. No publication-ready flag from a simulation alone.'
if PARETO:
 from pareto_local_state_v32_20261024 import reconstruct
 OUT=ROOT/'outputs/Pareto_local_state_v32_20261024/independent_simulation'
 PROTOCOL=dict(PROTOCOL)
 PROTOCOL['method']='Fixed v29 upstream program choice. Consider only same-state measured Gabriel neighbors with strict original potential and no worse empirical transcript-proportion Hellinger distance or projected spatial distance than the v29 parent. Select minimum spatial distance, then molecular distance and ID. No weight, radius, count target or plot-shape criterion.'
 PROTOCOL['draws']='12 unchanged conditions x5 untouched seeds202612100..202612159. Hypothesis fixed before these outcomes.'
 PROTOCOL['gate']='Positive mean original state-edgeF1 difference and paired stratified95CI lower>0; worst condition mean>=-.02; unchanged coverage/ARI/PT. No publication-ready flag from simulation alone.'

def main():
 OUT.mkdir(parents=True,exist_ok=True);pp=OUT/'PROTOCOL.json'
 if pp.exists():assert json.loads(pp.read_text())==PROTOCOL
 else:pp.write_text(json.dumps(PROTOCOL,indent=2))
 scorer=ROOT/'algorithm/experimental/final_tree_method_development/run_phase_a_case_v1_1.py';sha=hashlib.sha256(scorer.read_bytes()).hexdigest();path=ROOT/'outputs/Fig3_teammate_reproduction_20261015/NicheForest_Fig3_Reproduction/simulate/make_multiorigin_spatial.py';spec=importlib.util.spec_from_file_location('fresh_program_evidence_sim',path);sim=importlib.util.module_from_spec(spec);spec.loader.exec_module(sim);rows=[];audit=[]
 for ci,(condition,cfg) in enumerate(sim.grid_conditions()):
  for repeat in range(5 if (LOCKED_CONFIRM or LOCAL_STATE or PARETO) else 3):
   seed=(202612100+5*ci+repeat) if PARETO else (202612000+5*ci+repeat) if LOCAL_STATE else (202611700+5*ci+repeat) if LOCKED_CONFIRM else ((202611500 if CONSISTENT else 202611400)+3*ci+repeat);dest=OUT/f'{condition}_{seed}';dest.mkdir(exist_ok=True)
   if (dest/'SCORES.csv').exists():rows+=pd.read_csv(dest/'SCORES.csv').to_dict('records');continue
   a=sim.simulate(name=condition,condition=condition,seed=seed,cells_per_edge=35,**cfg);a.write_h5ad(dest/'EXACT_COUNTS_AND_TRUTH.h5ad');counts=a.X.toarray() if sparse.issparse(a.X) else np.asarray(a.X);graph,pc=S.candidate(counts,a.obsm['spatial'],np.repeat('unknown',a.n_obs));seeds=[int(a.obs_names.get_loc(s)) for s in S.roots_from_truth(a)];supports=S.supports(graph,seeds);names=a.obs_names.astype(str)
   results={m:{'nodes':[],'edges':[],'backbone':[]} for m in ['Original_Multipath',METHOD]}
   for j,item in enumerate(supports):
    rid=f'R{j}';ids=item['nodes'];f=S.constructors(graph,item);labels,_=S.BRANCH.stable_hvg_kmeans(counts,list(map(int,ids)),complexity_penalty=.1);tau=dict(zip(ids,f['tau']));programs=np.array([labels[int(i)] for i in ids])
    if PARETO:parent,record=reconstruct(graph[ids][:,ids],f['h'],f['parent_local'],ids,programs,a.obsm['spatial'][ids],counts[ids])
    elif LOCAL_STATE:parent,record=reconstruct(graph[ids][:,ids],f['h'],f['parent_local'],ids,programs,a.obsm['spatial'][ids])
    elif CONSISTENT:parent,record=reconstruct(graph[ids][:,ids],f['h'],f['parent_local'],ids,programs)
    else:parent,states,record=rewire(graph[ids][:,ids],f['h'],f['parent_local'],ids,maximum_mass=None,programs=programs)
    record.update({'condition':condition,'seed':seed,'root_id':rid});audit.append(record)
    for method,p in [('Original_Multipath',f['parent_local']),(METHOD,parent)]:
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
    metrics=S.Q.t0_metrics(condition,method,result,truth);metrics.to_csv(folder/'UNCHANGED_ORIGINAL_SCORER.csv',index=False);r=metrics.loc[metrics.root_id.eq('ALL')].iloc[0];local.append({'condition':condition,'seed':seed,'method':method,'coverage':result['nodes'].unit_id.nunique()/a.n_obs,'branch_ARI_rootwise':r.branch_ARI_rootwise,'fine_edge_F1':r.fine_edge_F1,'pseudotime_spearman':r.pseudotime_spearman,'is_forest':r.is_forest})
   pd.DataFrame(local).to_csv(dest/'SCORES.csv',index=False);rows+=local;pd.DataFrame(rows).to_csv(OUT/'ALL_METRICS.partial.csv',index=False);pd.DataFrame(audit).to_csv(OUT/'GENUINE_RECONSTRUCTION_CHANGES.csv',index=False);print(condition,seed,'program evidence scored',flush=True)
 result=pd.DataFrame(rows);result.to_csv(OUT/'ALL_METRICS.csv',index=False);p=result.pivot(index=['condition','seed'],columns='method',values='fine_edge_F1');p['gain']=p[METHOD]-p.Original_Multipath;p.to_csv(OUT/'PAIRED_EFFECTS.csv');rng=np.random.default_rng(202611540 if CONSISTENT else 202611440);arrays=[g.gain.to_numpy() for _,g in p.reset_index().groupby('condition')];boots=np.array([np.mean(np.concatenate([rng.choice(x,len(x),replace=True) for x in arrays])) for _ in range(9999)]);ci=np.quantile(boots,[.025,.975]);invariants={}
 for field in ['coverage','branch_ARI_rootwise','pseudotime_spearman']:
  x=result.pivot(index=['condition','seed'],columns='method',values=field);invariants[field]=bool(np.allclose(x[METHOD],x.Original_Multipath,equal_nan=True))
 passed=bool(p.gain.mean()>(0 if (LOCKED_CONFIRM or LOCAL_STATE or PARETO) else .01) and ci[0]>0 and p.gain.groupby(level='condition').mean().min()>=(-.02 if (LOCKED_CONFIRM or LOCAL_STATE or PARETO) else -.05) and all(invariants.values()));decision={'n_fresh_independent_simulator_draws':len(p),'mean_state_edge_F1_gain':float(p.gain.mean()),'paired_stratified_bootstrap95CI':ci.tolist(),'worst_condition_mean_gain':float(p.gain.groupby(level='condition').mean().min()),'invariants':invariants,'gate_pass':passed,'validates_modest_effect_only':LOCKED_CONFIRM,'earlier_one_percentage_point_gate_not_overridden':LOCKED_CONFIRM,'full_release_accepted':False,'original_scorer_sha256':sha};assert hashlib.sha256(scorer.read_bytes()).hexdigest()==sha
 (OUT/'DECISION.json').write_text(json.dumps(decision,indent=2));print(decision,flush=True)

if __name__=='__main__':main()
