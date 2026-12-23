"""Rooted intrinsic diffusion-geodesic forest, no spatial shape target.

Replace a discounted first-hit potential by a density-corrected multiscale
diffusion metric. Every edge is still an existing measured-cell candidate.
15nontrivial diffusion coordinates and alpha.97 retain the prior numerical
budgets; no parameter search. Root-path order/parents are both recomputed.
"""
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components,dijkstra
from scipy.sparse.linalg import eigsh

def reconstruct(backward_cost,seeds,ids):
    g=backward_cost.tocsr();n=g.shape[0];seeds=np.asarray(seeds,int);ids=np.asarray(ids,int)
    undirected=g.maximum(g.T).tocsr();nc,components=connected_components(undirected,directed=False)
    rows=[];cols=[];data=[];audit=[]
    for c in range(nc):
        ix=np.flatnonzero(components==c);assert np.isin(seeds,ix).any(),'No unrooted component can be silently retained.'
        sub=undirected[ix][:,ix].tocsr();coo=g[ix][:,ix].tocoo()
        if len(ix)<=2:
            length=np.maximum(coo.data,1e-12);coordinates=np.zeros((len(ix),0));eigen=[]
        else:
            w=sub.copy();w.data=np.exp(-np.minimum(w.data*w.data,700));q=np.asarray(w.sum(1)).ravel();normalized=sparse.diags(1/np.maximum(q,1e-300))@w@sparse.diags(1/np.maximum(q,1e-300));degree=np.asarray(normalized.sum(1)).ravel();inv=1/np.sqrt(np.maximum(degree,1e-300));operator=sparse.diags(inv)@normalized@sparse.diags(inv)
            count=min(16,len(ix)-1);eigen,vectors=eigsh(operator,k=count,which='LA',tol=1e-8,maxiter=10000,v0=np.linspace(.5,1.5,len(ix)))
            order=np.argsort(eigen)[::-1];eigen=eigen[order][1:];vectors=vectors[:,order][:,1:]
            weight=.97*eigen/(1-.97*eigen);coordinates=vectors*inv[:,None]*weight[None,:]
            length=np.linalg.norm(coordinates[coo.row]-coordinates[coo.col],axis=1);positive=length[length>1e-12];scale=np.median(positive) if len(positive) else 1.;length=np.maximum(length/max(scale,1e-300),1e-12)
        rows.extend(ix[coo.row]);cols.extend(ix[coo.col]);data.extend(length)
        audit.append({'n_component_cells':len(ix),'n_diffusion_coordinates':len(eigen),'largest_nontrivial_eigenvalue':float(np.max(eigen)) if len(eigen) else None})
    metric=sparse.csr_matrix((data,(rows,cols)),shape=g.shape)
    tau,prev,source=dijkstra(metric.T.tocsr(),directed=True,indices=seeds,min_only=True,return_predecessors=True);assert np.isfinite(tau).all();parent=np.where(prev<0,-1,prev);parent[seeds]=-1;free=np.flatnonzero(parent>=0)
    assert set(np.flatnonzero(parent<0))==set(seeds);assert (tau[parent[free]]<tau[free]).all()
    return {'nodes':ids,'seeds':ids[seeds],'parent_local':parent,'tau':tau,'intrinsic_candidate_lengths':metric,'audit':{'n_cells':n,'n_sources':len(seeds),'same_nodes_sources_candidates':True,'n_components':nc,'component_spectral_audits':audit,'density_correction':1.,'discount':.97,'n_requested_nontrivial_components':15,'spatial_shape_optimized':False,'final_accepted':False}}
