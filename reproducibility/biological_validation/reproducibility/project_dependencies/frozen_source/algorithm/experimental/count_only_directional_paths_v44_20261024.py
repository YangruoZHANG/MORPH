"""Uncertainty-aware rooted paths on the original count graph only.

Minimize cumulative original negative-log conductance plus negative-log
technical-perturbation direction frequency. Unlike a hard point-order DAG,
direction uncertainty is an edge likelihood; roots determine new path order.
No spatial candidate augmentation, radius, curvature or desired length.
"""
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import dijkstra

def reconstruct(original_cost,seeds,raw_ids,order_replicates,stage=None):
 g=sparse.csr_matrix(original_cost);ids=np.asarray(raw_ids,int);seeds=np.asarray(seeds,int);n=len(ids);order=np.asarray(order_replicates,float)
 if g.shape!=(n,n) or order.ndim!=2 or order.shape[1]!=n or not len(seeds):raise ValueError('Invalid graph, roots or technical orders.')
 coo=g.tocoo();v,u=coo.row,coo.col;keep=~np.isin(v,seeds)
 if stage is not None:
  stage=np.asarray(stage);keep &= stage[u]<=stage[v]
 v,u,base=v[keep],u[keep],coo.data[keep]
 a,b=order[:,u],order[:,v];valid=np.isfinite(a)&np.isfinite(b);trials=valid.sum(0);forward=(((b>a)+.5*(b==a))*valid).sum(0)
 probability=(forward+.5)/(trials+1);probability[np.isin(u,seeds)]=1
 weights=np.maximum(base**2-np.log(probability),np.finfo(float).eps)
 backward=sparse.csr_matrix((weights,(v,u)),shape=(n,n))
 distance,pred,source=dijkstra(backward.T.tocsr(),directed=True,indices=seeds,min_only=True,return_predecessors=True)
 if not np.isfinite(distance).all():raise RuntimeError('Original source-supported candidates became unreachable.')
 parent=np.where(pred<0,-1,pred).astype(int);parent[seeds]=-1;free=np.flatnonzero(parent>=0)
 assert np.array_equal(np.sort(np.flatnonzero(parent<0)),np.sort(seeds))
 assert (distance[parent[free]]<distance[free]).all()
 assert (np.asarray(g[free,parent[free]]).ravel()>0).all()
 if stage is not None:assert (stage[parent[free]]<=stage[free]).all()
 return {'parent_local':parent,'tau':distance,'nodes':ids,'seeds':ids[seeds],'candidate_cost':backward,'audit':{'n_cells':n,'n_sources':len(seeds),'n_original_directed_candidates':g.nnz,'n_allowed_directed_candidates':len(v),'n_technical_perturbations':len(order),'n_pairs_with_no_technical_direction_comparison':int((trials==0).sum()),'all_original_support_cells_retained':True,'sources_preserved':True,'only_original_candidate_edges':True,'no_physical_shape_term_added':True,'fine_parents_and_order_recomputed':True,'final_accepted':False}}
