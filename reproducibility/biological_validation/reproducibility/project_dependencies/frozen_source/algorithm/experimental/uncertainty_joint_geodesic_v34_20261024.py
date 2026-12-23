"""A rooted state forest with measured local candidates and uncertain order.

No fixed spatial edge ceiling or hard sign of a noisy point pseudotime.
Costs are negative logs of expression and density-scaled spatial affinities
and the direction frequency under construction-count perturbations. Every
node and supplied source remains observed. A root-path likelihood optimum
can change both the parents and the resulting within-tree order.
"""
import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import dijkstra
from local_state_geometry_v31_20261024 import gabriel

def reconstruct(original_cost,pc,xy,seeds,raw_ids,order_replicates,stage=None):
    n=len(xy);seeds=np.asarray(seeds,int);ids=np.asarray(raw_ids,int);g=original_cost.tocsr()
    local=gabriel(xy,np.zeros(n,int)).tocsr()
    union=((g>0)+(local>0)).astype(bool).tocoo();v,u=union.row,union.col
    keep=~np.isin(v,seeds)
    if stage is not None:keep &= stage[u]<=stage[v]
    v,u=v[keep],u[keep]
    # Same self-tuned expression scale as the original nearest-neighbor model,
    # computed on the supplied retained cohort, without an absolute cutoff.
    k=min(30,n-1);distance,_=cKDTree(pc).query(pc,k=k+1);exscale=np.maximum(distance[:,-1],1e-8)
    spatial_scale=np.empty(n)
    for i in range(n):
        nn=local.indices[local.indptr[i]:local.indptr[i+1]]
        lengths=np.linalg.norm(xy[nn]-xy[i],axis=1)
        spatial_scale[i]=np.median(lengths[lengths>0]) if (lengths>0).any() else 1.
    spatial_scale=np.maximum(spatial_scale,1e-8)
    molecular=np.sum((pc[v]-pc[u])**2,axis=1)/(exscale[v]*exscale[u])
    physical=np.sum((xy[v]-xy[u])**2,axis=1)/(spatial_scale[v]*spatial_scale[u])
    order=np.asarray(order_replicates,float);a=order[:,u];b=order[:,v];valid=np.isfinite(a)&np.isfinite(b)
    trials=valid.sum(0);forward=((b>a)&valid).sum(0)+.5*((b==a)&valid).sum(0)
    direction=(forward+.5)/(trials+1.)
    direction[np.isin(u,seeds)]=1.
    cost=np.maximum(molecular+physical-np.log(direction),1e-12)
    backward=sparse.csr_matrix((cost,(v,u)),shape=(n,n))
    distance,pred,source=dijkstra(backward.T.tocsr(),directed=True,indices=seeds,min_only=True,return_predecessors=True)
    assert np.isfinite(distance).all(),'Candidate augmentation must not hide an unreachable cell.'
    parent=np.where(pred<0,-1,pred).astype(int);parent[seeds]=-1
    free=np.flatnonzero(parent>=0)
    assert set(np.flatnonzero(parent<0))==set(seeds)
    assert (distance[parent[free]]<distance[free]).all()
    if stage is not None:assert (stage[parent[free]]<=stage[free]).all()
    lengths=np.linalg.norm(xy[parent[free]]-xy[free],axis=1)
    return {'parent_local':parent,'tau':distance,'nodes':ids,'seeds':ids[seeds],
            'audit':{'n_cells':n,'n_sources':len(seeds),'n_candidate_edges':len(v),'n_count_perturbations':len(order),'n_missing_direction_comparisons':int((trials==0).sum()),'median_projected_edge_length':float(np.median(lengths)),'mean_projected_edge_length':float(lengths.mean()),'all_nodes_retained':True,'source_set_unchanged':True,'orders_reestimated':True,'final_accepted':False},
            'candidate_cost':backward}
