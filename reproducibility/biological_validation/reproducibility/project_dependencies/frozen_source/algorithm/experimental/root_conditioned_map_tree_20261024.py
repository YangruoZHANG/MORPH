"""Parameter-free parent-objective correction, NOT an accepted release.

Preserve the fitted graph, cells, sources and potential. Compare the original
minimum one-edge cost forest with maximum root-conditioned path probability.
No radius, kNN, alpha or geometric/biological target is optimized here.
"""
import numpy as np
from scipy import sparse

def map_parents(backward_cost, h, node_ids, source_positions, alpha=.97):
 """Global MAP paths on the already declared increasing-h parent DAG.

Q[v,u] = alpha P[v,u] h[u]/h[v] is the source-conditioned backward
transition. Restrict to the existing increasing-h DAG without renormalizing.
The path score is the SUM of -log Q, not just the final edge's cost.
Source cells remain absorbing roots. No edge is added.
 """
 g=backward_cost.tocsr();ids=np.asarray(node_ids);h=np.asarray(h,float)
 assert len(ids)==len(h)==g.shape[0] and np.isfinite(h).all() and (h>0).all()
 w=g.copy();w.data=np.exp(-np.minimum(w.data*w.data,700))
 degree=np.asarray(w.sum(1)).ravel()
 sources=np.zeros(len(ids),bool);sources[source_positions]=True
 score=np.full(len(ids),np.inf);score[sources]=0;parent=np.full(len(ids),-1,int)
 # Descending potential is a topological sort for all admissible parents.
 for v in np.lexsort((ids,-h)):
  if sources[v]:continue
  start,end=g.indptr[v:v+2];nn=g.indices[start:end];cost=g.data[start:end]
  good=(h[nn]>h[v])&np.isfinite(score[nn]);u=nn[good];c=cost[good]
  if not len(u):raise ValueError(f'No source-reaching increasing-potential parent for cell {ids[v]}')
  logq=np.log(alpha)-c*c-np.log(degree[v])+np.log(h[u])-np.log(h[v])
  if np.max(logq)>1e-7:raise ValueError('Invalid conditioned transition: check potential solve/source alignment')
  # Tiny positive logs from floating-point solves are bounded only after
  # verifying the equation above; this does not modify the fitted potential.
  edge=-np.minimum(logq,0);value=score[u]+edge
  chosen=np.lexsort((ids[u],value))[0];parent[v]=u[chosen];score[v]=value[chosen]
 free=np.flatnonzero(~sources)
 assert (h[parent[free]]>h[free]).all()
 assert set(np.flatnonzero(parent<0))==set(source_positions)
 return parent,score

def route_statistics(parent,xy):
 """All root-to-cell routes, not visually chosen endpoints."""
 parent=np.asarray(parent,int);n=len(parent);length=np.zeros(n);hops=np.zeros(n,int);start=np.arange(n)
 remaining=set(np.flatnonzero(parent>=0));done=parent<0
 # Tree traversal avoids recursion depth limits and quadratic path tracing.
 children=[[] for _ in range(n)]
 for v,u in enumerate(parent):
  if u>=0:children[u].append(v)
 stack=list(np.flatnonzero(done))
 while stack:
  u=stack.pop()
  for v in children[u]:
   length[v]=length[u]+np.linalg.norm(xy[v]-xy[u]);hops[v]=hops[u]+1;start[v]=start[u];stack.append(v)
  remaining.discard(u)
 assert not remaining,'Parent graph has a cycle'
 straight=np.linalg.norm(xy-xy[start],axis=1)
 ratio=np.full(n,np.nan);valid=straight>1e-8;ratio[valid]=length[valid]/straight[valid]
 return dict(walk_um=length,hops=hops,start=start,straight_um=straight,tortuosity=ratio)
