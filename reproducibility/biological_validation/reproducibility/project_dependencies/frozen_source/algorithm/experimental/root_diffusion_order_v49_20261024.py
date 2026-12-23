"""Direct root diffusion order with an explicit candidate-feasible repair.

The failed diffusion-edge-SPT experiment changed the local metric. Here the
original graph/cost remain fixed: estimate root diffusion distance directly,
compute its source-connected minimax envelope, use original-cost shortest
paths only to order envelope plateaus, then minimize original parent cost
under the resulting order. All operations use actual cell candidates.
No root/coordinate displacement, shape term, branch count or spatial cap.
"""
import heapq
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components,dijkstra
from scipy.sparse.linalg import eigsh
from scipy.spatial import cKDTree

def reconstruct(original_cost,seeds,raw_ids):
 g=sparse.csr_matrix(original_cost);ids=np.asarray(raw_ids,int);seeds=np.asarray(seeds,int);n=len(ids)
 if g.shape!=(n,n) or not len(seeds):raise ValueError('Invalid candidate graph or sources.')
 symmetric=g.maximum(g.T).tocsr();nc,component=connected_components(symmetric,directed=False);target=np.zeros(n);spectral=[]
 for cid in range(nc):
  ix=np.flatnonzero(component==cid);local_seeds=np.flatnonzero(np.isin(ix,seeds))
  if not len(local_seeds):raise RuntimeError('A candidate component lacks a supplied root; cannot fabricate an origin.')
  if len(ix)==1:spectral.append({'component':cid,'n_cells':1,'n_nontrivial_modes':0});continue
  w=symmetric[ix][:,ix].copy();w.data=np.exp(-np.minimum(w.data*w.data,700));degree=np.asarray(w.sum(1)).ravel();inv=1/np.sqrt(np.maximum(degree,1e-300));operator=sparse.diags(inv)@w@sparse.diags(inv)
  if len(ix)<=17:values,vectors=np.linalg.eigh(operator.toarray())
  else:values,vectors=eigsh(operator,k=16,which='LA',v0=np.ones(len(ix)),tol=1e-9,maxiter=10000)
  order=np.argsort(values)[::-1];values=values[order][1:16];vectors=vectors[:,order][:,1:16]
  if len(values):
   values=np.clip(values,-1+1e-10,1-1e-10);coordinates=inv[:,None]*vectors*(values/(1-values))[None,:];dist,_=cKDTree(coordinates[local_seeds]).query(coordinates,k=1);target[ix]=dist
  spectral.append({'component':cid,'n_cells':len(ix),'n_nontrivial_modes':len(values)})
 target[seeds]=0
 # Scalar minimax semiring: U(v)=min_source_paths max_{u in path} DPT(u).
 # It supplies reachability; it is not a claim of joint lexicographic MAP.
 forward=g.T.tocsr();envelope=np.full(n,np.inf);envelope[seeds]=0;queue=[(0.,int(s)) for s in seeds];heapq.heapify(queue)
 while queue:
  value,u=heapq.heappop(queue)
  if value!=envelope[u]:continue
  for v in forward.indices[forward.indptr[u]:forward.indptr[u+1]]:
   proposed=max(value,float(target[v]))
   if proposed<envelope[v]:envelope[v]=proposed;heapq.heappush(queue,(proposed,int(v)))
 if not np.isfinite(envelope).all():raise RuntimeError('Directed candidate graph cannot reach every declared supported cell.')
 coo=g.tocoo();allowed=envelope[coo.col]<=envelope[coo.row];compatible=sparse.csr_matrix((coo.data[allowed],(coo.row[allowed],coo.col[allowed])),shape=g.shape)
 distance=dijkstra(compatible.T.tocsr(),directed=True,indices=seeds,min_only=True);assert np.isfinite(distance).all()
 order=np.lexsort((ids,distance,envelope));ordinal=np.empty(n,int);ordinal[order]=np.arange(n);parent=np.full(n,-1,int);free=np.setdiff1d(np.arange(n),seeds)
 for v in free:
  start,end=g.indptr[v:v+2];nn=g.indices[start:end];cost=g.data[start:end];keep=(envelope[nn]<envelope[v])|((envelope[nn]==envelope[v])&(distance[nn]<distance[v]));options=nn[keep];weights=cost[keep]
  if not len(options):raise RuntimeError('Candidate-feasible repaired order has an unsupported minimum.')
  parent[v]=options[np.lexsort((ids[options],weights))[0]]
 tau=ordinal.astype(float)/max(n-1,1);tau[seeds]=0
 assert (tau[parent[free]]<tau[free]).all();assert np.array_equal(np.flatnonzero(parent<0),np.sort(seeds));assert (np.asarray(g[free,parent[free]]).ravel()>0).all()
 return {'nodes':ids,'seeds':ids[seeds],'parent_local':parent,'tau':tau,'direct_diffusion_distance':target,'source_connected_envelope':envelope,'plateau_order_distance':distance,'audit':{'n_cells':n,'n_sources':len(seeds),'spectral_components':spectral,'n_cells_order_repaired':int(np.sum(envelope>target)),'original_candidate_edges_only':True,'original_parent_cost_unchanged':True,'no_spatial_edge_or_shape_term_added':True,'sources_preserved':True,'new_fine_order_and_parents':True,'pseudotime_scope':'Ordinal root-conditioned order, not elapsed biological time; disconnected components have no experimentally calibrated common clock.','final_accepted':False}}
