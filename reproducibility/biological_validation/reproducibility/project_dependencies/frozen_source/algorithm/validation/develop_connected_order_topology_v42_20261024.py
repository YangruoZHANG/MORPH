"""Factorial development check, unchanged truth scorer, every condition kept."""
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
from connected_order_topology_v42_20261024 import reconstruct
RANK_SECTIONS=os.environ.get('NICHEFOREST_RANK_SECTIONS')=='1'
IN=ROOT/'outputs/Count_aware_program_revision_v33_20261024/development'
OUT=ROOT/'outputs/Connected_order_topology_v42_20261024/development_prefix_verified'
if RANK_SECTIONS:OUT=ROOT/'outputs/Rank_invariant_order_topology_v43_20261024/development'

def main():
 OUT.mkdir(exist_ok=True,parents=True)
 protocol={'role':'Hypothesis development on the same24 datasets. Not fresh confirmation or biological replication.',
 'hypothesis':'Expression-class labels were being substituted for trajectory arms. Learn connected count-graph order sections separately; FD statistical bin rule, original conductance normalized by region volume, rooted arborescence, re-solve fine potential.',
 'factorial':'Original raw-log program labels versus connected topology labels, crossed with original versus refitted parents/order. Labels are identical between paired constructors to isolate the edge/order effect.',
 'protected':'Same exact observed count-derived graph, source cells and support; original scorer unchanged. No added spatial edges, truth labels, target branch count, length, visual offsets or coordinates used to choose the new topology.',
 'gene_state_scope':'Count-aware expression states remain annotations, not fate labels. Topological arms are provisional graph structures, not experimental lineage.',
 'gate':'Report fine/state-edge F1, branch ARI, order correlation and coverage for every case. No automatic final release. Hypotheses failing ordering or topology are retained as rejected, not retuned against the displayed figure.'}
 (OUT/'PROTOCOL.json').write_text(json.dumps(protocol,indent=2));rows=[]
 if RANK_SECTIONS:
  protocol['section_coordinate']='Empirical ranks of initial potential distance, ties averaged. Standard FD bin rule on ranks; invariant to strictly monotonic reparameterization. This corrects the order-unit dependence, not a branch count/length search.'
  (OUT/'PROTOCOL.json').write_text(json.dumps(protocol,indent=2))
 for file in sorted(IN.glob('*/SCORES.csv')):
  folder=file.parent;dest=OUT/folder.name;dest.mkdir(exist_ok=True)
  if (dest/'SCORES.csv').exists():rows.extend(pd.read_csv(dest/'SCORES.csv').to_dict('records'));continue
  a=ad.read_h5ad(ROOT/'outputs/Local_state_geometry_v31_20261024/independent_simulation'/folder.name/'EXACT_COUNTS_AND_TRUTH.h5ad');x=a.X.toarray() if sparse.issparse(a.X) else np.asarray(a.X);condition=str(a.uns['condition']);seed=int(folder.name.rsplit('_',1)[1]);seeds=[int(a.obs_names.get_loc(s)) for s in S.roots_from_truth(a)];g,pc=S.candidate(x,a.obsm['spatial'],np.repeat('unknown',a.n_obs));items=S.supports(g,seeds)
  groups=['Program_Initial','Program_Refit','Topology_Initial','Topology_Refit'];results={k:{'nodes':[],'edges':[],'backbone':[]} for k in groups};changes=[]
  labels0=pd.read_csv(folder/'full/RawLog_Programs/NODES.csv')
  for j,item in enumerate(items):
   rid=f'R{j}';old=S.constructors(g,item);ids=old['nodes'];si=pd.Index(ids).get_indexer(item['seeds']);new=reconstruct(g[ids][:,ids],old['h'],si,ids,rank_sections=RANK_SECTIONS);original_labels=labels0.loc[labels0.root_id.eq(rid)].set_index('node_id').branch_id.to_dict();labels_new={int(i):rid+'_'+str(label) for i,label in zip(ids,new['topological_branch'])};(dest/f'{rid}_AUDIT.json').write_text(json.dumps(new['audit'],indent=2))
   pd.DataFrame({'node_id':ids,'connected_order_region':new['program_region'],'FD_order_section':new['initial_order_section'],'topological_arm':new['topological_branch'],'initial_h':old['h'],'refitted_h':new['h'],'initial_parent':np.where(old['parent_local']>=0,ids[np.maximum(old['parent_local'],0)],-1),'refitted_parent':np.where(new['parent_local']>=0,ids[np.maximum(new['parent_local'],0)],-1)}).to_csv(dest/f'{rid}_EXACT_RECONSTRUCTION.csv',index=False)
   changes.append({'root_id':rid,'n_nodes':len(ids),'actual_parent_changes':int(np.sum(old['parent_local']!=new['parent_local']))})
   for grouping,labels in [('Program',original_labels),('Topology',labels_new)]:
    for constructor,fit in [('Initial',old),('Refit',new)]:
     result=results[grouping+'_'+constructor];parent=fit['parent_local'];time=fit['tau']
     for node,tau in zip(ids,time):result['nodes'].append({'root_id':rid,'node_id':int(node),'unit_id':str(a.obs_names[node]),'branch_id':labels[int(node)],'pseudotime':float(tau),'is_root':int(node)==seeds[j]})
     for v,u in enumerate(parent):
      if u<0:continue
      s,t=int(ids[u]),int(ids[v]);result['edges'].append({'root_id':rid,'source':s,'target':t,'source_name':str(a.obs_names[s]),'target_name':str(a.obs_names[t])})
      if labels[s]!=labels[t]:
       prefix=rid+'_';left=str(labels[s]).removeprefix(prefix);right=str(labels[t]).removeprefix(prefix);result['backbone'].append({'root_id':rid,'source_state':left,'target_state':right})
  pd.DataFrame(changes).to_csv(dest/'ACTUAL_PARENT_CHANGES.csv',index=False)
  truth=S.truth_context(a,list(map(str,a.uns['roots'])),seeds);local=[]
  for name,result in results.items():
   where=dest/name;where.mkdir(exist_ok=True)
   for kind in result:
    result[kind]=pd.DataFrame(result[kind],columns={'nodes':['root_id','node_id','unit_id','branch_id','pseudotime','is_root'],'edges':['root_id','source','target','source_name','target_name'],'backbone':['root_id','source_state','target_state']}[kind]);result[kind].to_csv(where/(kind.upper()+'.csv'),index=False)
   metrics=S.Q.t0_metrics(condition,name,result,truth);metrics.to_csv(where/'UNCHANGED_ORIGINAL_SCORER.csv',index=False);r=metrics.loc[metrics.root_id.eq('ALL')].iloc[0];local.append({'condition':condition,'seed':seed,'method':name,'fine_edge_F1':r.fine_edge_F1,'branch_ARI_rootwise':r.branch_ARI_rootwise,'pseudotime_spearman':r.pseudotime_spearman,'coverage':result['nodes'].unit_id.nunique()/a.n_obs})
  pd.DataFrame(local).to_csv(dest/'SCORES.csv',index=False);rows.extend(local);pd.DataFrame(rows).to_csv(OUT/'ALL_SCORES.partial.csv',index=False);print(condition,seed,'factorial reconstruction complete',flush=True)
 a=pd.DataFrame(rows);a.to_csv(OUT/'ALL_SCORES.csv',index=False);effects=[]
 for left,right,role in [('Program_Refit','Program_Initial','constructor_only'),('Topology_Initial','Program_Initial','branch_representation_only'),('Topology_Refit','Program_Initial','combined')]:
  for metric in ['fine_edge_F1','branch_ARI_rootwise','pseudotime_spearman','coverage']:
   p=a.pivot(index=['condition','seed'],columns='method',values=metric);delta=p[left]-p[right];effects.append({'contrast':role,'metric':metric,'mean_gain':delta.mean(),'worst_condition_gain':delta.groupby(level='condition').mean().min(),'n_datasets':len(delta)})
 pd.DataFrame(effects).to_csv(OUT/'DEVELOPMENT_EFFECTS.csv',index=False);print(pd.DataFrame(effects).to_string(index=False),flush=True)

if __name__=='__main__':main()
