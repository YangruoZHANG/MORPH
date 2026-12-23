"""Frozen-topology-only extraction; never imports an expression matrix."""
from common import *
from collections import defaultdict
def extract(n,e,minimum):
 ids=set(n.node_id);children={int(i):[] for i in ids};parent={}
 for a,b in e[['source','target']].itertuples(index=False,name=None):
  assert a in ids and b in ids and b not in parent
  children[a].append(b);parent[b]=a
 roots=sorted(ids-set(parent));assert len(roots)==1
 for v in children:children[v].sort()
 order=[];stack=roots.copy();depth={roots[0]:0}
 while stack:
  u=stack.pop();order.append(u)
  for v in children[u]:depth[v]=depth[u]+1;stack.append(v)
 assert len(order)==len(ids),'cycle or unreachable'
 desc={};leaves={};height={}
 for u in reversed(order):
  desc[u]=[u]+[x for v in children[u] for x in desc[v]]
  leaves[u]=sum(leaves[v] for v in children[u]) if children[u] else 1
  height[u]=1+max(height[v] for v in children[u]) if children[u] else 0
 tau=n.set_index('node_id').pseudotime
 def qualifies(u):
  if len(desc[u])<minimum or leaves[u]<10 or height[u]<8:return False
  return np.bincount(quartiles(tau.loc[desc[u]]),minlength=4).min()>=10
 chosen=[]
 def visit(u):
  ok=[v for v in children[u] if qualifies(v)]
  if ok:
   for v in ok:visit(v)
  elif qualifies(u):chosen.append(u)
 visit(roots[0]);return chosen,desc,leaves,height,depth,children,parent,roots
def main():
 rows=[];assignment=[];paths=[];point=[];sensitivity=[];checks=[]
 for c in COHORTS:
  n=read(P[c]);ep=P[c].with_name('FULL_STATE_EDGES.csv');e=read(ep)
  orig=n.set_index('node_id');chosen,desc,leaves,height,depth,ch,parent,roots=extract(n,e,50)
  used=set()
  for j,u in enumerate(sorted(chosen)):
   label=f'{c}_SB{j+1:03}';s=orig.loc[desc[u]];q=quartiles(s.pseudotime);assert not used.intersection(s.index);used.update(s.index)
   rows.append(dict(cohort=c,structural_branch=label,subtree_root=u,parent=parent.get(u),n_states=len(s),n_raw_cells=int(s.n_raw_cells.sum()),n_leaves=leaves[u],max_descendant_path_edges=height[u],n_S0=int((q==0).sum()),n_S3=int((q==3).sum()),tau_min=s.pseudotime.min(),tau_max=s.pseudotime.max(),n_spatial_blocks_500=len(np.unique(blocks(s,500))),published_cell_types=';'.join(s.published_cell_type.unique()),stage_counts=json.dumps(s.stage.value_counts().to_dict()),structure_status='frozen disjoint descendant subtree; not validated biological lineage',independent_topology_stability='NOT_RUN: no matched R0/R2 perturbation forest ensemble',identity_independence='identity-conditioned construction; not independent ground truth',pathology_independence='R2 uses stage direction constraints; not independent ground truth'))
   for i,v in enumerate(s.index):assignment.append(dict(cohort=c,state_id=int(v),structural_branch=label,branch_quartile=int(q[i]),is_shared_trunk=False))
  for u in sorted(set(n.node_id)-used):assignment.append(dict(cohort=c,state_id=int(u),structural_branch='TRUNK_OR_RESIDUAL',branch_quartile=-1,is_shared_trunk=True))
  for u in ch:
   if not ch[u]:
    v=u;path=[v]
    while v in parent:v=parent[v];path.append(v)
    paths.append(dict(cohort=c,leaf=u,n_edges=len(path)-1,root_to_leaf_state_ids=';'.join(map(str,path[::-1])),independent_replicate=False))
   if len(ch[u])>1:point.append(dict(cohort=c,branch_point=u,out_degree=len(ch[u]),descendant_states=len(desc[u]),depth=depth[u]))
  primary={u:next((root for root in chosen if u in desc[root]),-1) for u in n.node_id}
  for minimum in [40,50,75]:
   alt=extract(n,e,minimum)[0];membership={u:next((root for root in alt if u in desc[root]),-1) for u in n.node_id}
   from sklearn.metrics import adjusted_rand_score
   sensitivity.append(dict(cohort=c,min_states=minimum,n_branches=len(alt),assigned_states=sum(len(desc[u]) for u in alt),ARI_vs_min50=adjusted_rand_score(list(primary.values()),list(membership.values())),scope='topology extraction resolution only; no refit robustness'))
  checks.append(dict(cohort=c,n_nodes=len(n),n_edges=len(e),n_sources=len(roots),n_leaves=len(paths)-sum(x['n_leaves'] for x in checks) if False else sum(not ch[u] for u in ch),n_selected_branches=len(chosen),n_assigned=len(used),n_trunk_residual=len(n)-len(used),disjoint_partition_complete=len(used)+len(set(n.node_id)-used)==len(n),all_edges_earlier_to_later=bool((orig.loc[e.source,'pseudotime'].to_numpy()<orig.loc[e.target,'pseudotime'].to_numpy()).all()),nodes_sha256=sha(P[c]),edges_sha256=sha(ep)))
 save(rows,'STRUCTURAL_BRANCH_VALIDATION.csv');save(assignment,'structural_branch_state_assignments.csv');save(paths,'root_to_leaf_paths.csv');save(point,'structural_branch_points.csv');save(sensitivity,'branch_extraction_threshold_sensitivity.csv');save(checks,'frozen_topology_checks.csv');print(pd.DataFrame(checks).to_string(index=False))
if __name__=='__main__':main()
