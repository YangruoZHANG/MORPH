"""Learn program topology, then re-infer the complete fine forest.

Existing learned expression programs constrain a directed state arborescence;
there is no imposed trunk/time cut, branch count or spatial edge ceiling.
All original fine cells and supplied sources remain, and pseudotime is solved
again on the resulting state-supported candidate network.
"""
import numpy as np
import networkx as nx
from scipy import sparse
from scipy.sparse.csgraph import connected_components,dijkstra
from scipy.sparse.linalg import bicgstab,gmres

def refit(backward_cost,initial_h,seeds,programs,raw_ids,stage=None,normalize_capacity=False,use_initial_orientation=True):
 g=backward_cost.tocsr();ids=np.asarray(raw_ids,int);n=len(ids);initial_h=np.asarray(initial_h,float)
 if stage is None:stage=np.full(n,-1,int)
 stage=np.asarray(stage);programs=np.asarray(programs);labels=np.full(n,-1,int);ng=0
 for p in sorted(np.unique(programs)):
  for s in sorted(np.unique(stage[programs==p])):
   ix=np.flatnonzero((programs==p)&(stage==s));nc,c=connected_components(g[ix][:,ix],directed=False)
   labels[ix]=c+ng;ng+=nc
 assert (labels>=0).all()
 seedgroups=set(labels[np.asarray(seeds,int)])
 coo=g.tocoo();cross=(labels[coo.row]!=labels[coo.col])
 if use_initial_orientation:cross &= initial_h[coo.col]>initial_h[coo.row]
 child=labels[coo.row[cross]];parent=labels[coo.col[cross]];weight=np.exp(-np.minimum(coo.data[cross]**2,700))
 capacity=sparse.csr_matrix((weight,(child,parent)),shape=(ng,ng))
 if normalize_capacity:
  allw=np.exp(-np.minimum(coo.data**2,700));outmass=np.bincount(labels[coo.row],weights=allw,minlength=ng);inmass=np.bincount(labels[coo.col],weights=allw,minlength=ng)
  capacity=sparse.diags(1/np.sqrt(np.maximum(outmass,1e-300)))@capacity@sparse.diags(1/np.sqrt(np.maximum(inmass,1e-300)))
 denom=np.asarray(capacity.sum(1)).ravel()
 topology=nx.DiGraph();topology.add_nodes_from(range(ng));topology.add_node(-1)
 for group in seedgroups:topology.add_edge(-1,int(group),weight=0.)
 cc=capacity.tocoo()
 for v,u,w in zip(cc.row,cc.col,cc.data):
  if int(v) in seedgroups:continue
  topology.add_edge(int(u),int(v),weight=float(-np.log(np.clip(w/max(denom[v],1e-300),1e-300,1))))
 if len(nx.descendants(topology,-1))!=ng:raise RuntimeError('Some learned states lack a supplied-source-supported transition')
 tree=nx.minimum_spanning_arborescence(topology,attr='weight',preserve_attrs=True)
 assert tree.in_degree(-1)==0 and tree.number_of_edges()==ng
 arcs={(v,u) for u,v in tree.edges() if u!=-1} # child,parent for backward transition
 keep=np.array([(labels[v]==labels[u]) or ((int(labels[v]),int(labels[u])) in arcs) for v,u in zip(coo.row,coo.col)])
 constrained=sparse.csr_matrix((coo.data[keep],(coo.row[keep],coo.col[keep])),shape=g.shape)
 reached=np.isfinite(dijkstra(constrained.T.tocsr(),directed=True,indices=seeds,min_only=True))
 assert reached.all(),'A state constraint cannot silently drop cells'
 W=constrained.copy();W.data=np.exp(-np.minimum(W.data*W.data,700));D=np.asarray(W.sum(1)).ravel();P=sparse.diags(1/np.maximum(D,1e-300))@W
 free=np.setdiff1d(np.arange(n),seeds);h=np.ones(n)
 A=sparse.eye(len(free),format='csr')-.97*P[free][:,free];b=.97*np.asarray(P[free][:,seeds].sum(1)).ravel()
 if len(free):
  values,info=bicgstab(A,b,rtol=1e-12,atol=0,maxiter=5000)
  if info!=0:values,info=gmres(A,b,rtol=1e-12,atol=0,restart=100,maxiter=1000)
  h[free]=values
  relative=np.max(np.abs(h[free]-.97*(P@h)[free])/np.maximum(np.abs(h[free]),1e-300))
  if info!=0 or not (h>0).all() or relative>=1e-8:
   h[free]=0
   for iteration in range(6000):
    previous=h.copy();h=.97*(P@h);h[seeds]=1
    if iteration%25==0 and (h>0).all():
     if np.max(np.abs(h[free]-previous[free])/np.maximum(h[free],1e-300))<1e-11:break
   else:raise RuntimeError('State-constrained potential failed positive convergence')
 assert (h>0).all() and (h<=1+1e-9).all()
 parent=np.full(n,-1,int)
 for v in free:
  start,end=constrained.indptr[v:v+2];nn=constrained.indices[start:end];cost=constrained.data[start:end];ok=h[nn]>h[v];u=nn[ok];values=cost[ok];assert len(u)
  parent[v]=u[np.lexsort((ids[u],values))[0]]
 assert np.array_equal(np.flatnonzero(parent<0),np.sort(seeds));assert (h[parent[free]]>h[free]).all()
 return {'nodes':ids,'seeds':ids[seeds],'h':h,'tau':-np.log(h),'parent_local':parent,'program_region':labels,'n_program_regions':ng,'n_retained_candidate_edges':constrained.nnz,'n_initial_candidate_edges':g.nnz,'source_supported_state_arcs':sorted(arcs)}
