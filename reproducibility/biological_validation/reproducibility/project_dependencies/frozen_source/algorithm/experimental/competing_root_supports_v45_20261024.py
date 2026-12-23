"""Competing fixed-root absorption instead of nearest-path softmax support.

Roots/source cells are inputs and remain unchanged. All roots compete on
the SAME count graph; a transient cell's affinity sums all discounted paths
to each absorbing source set. A rootless component is explicitly unsupported.
This changes construction membership, not root finding or causal biology.
"""
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import cg

def supports(matrix,source_sets,alpha=.97,cutoff=.2):
 g=sparse.csr_matrix(matrix);n=g.shape[0]
 if g.shape!=(n,n) or ((g-g.T).nnz and np.max(np.abs((g-g.T).data))>1e-12):raise ValueError('This implementation requires a symmetric count candidate graph.')
 sources=[np.unique(np.asarray(s,int)) for s in source_sets]
 if not sources:raise ValueError('At least one fixed source set is required.')
 if any(not len(s) or (s<0).any() or (s>=n).any() for s in sources):raise ValueError('Every supplied source set must be nonempty and valid.')
 k=len(sources);source=np.zeros((n,k))
 for j,s in enumerate(sources):source[s,j]=1
 any_source=np.flatnonzero(source.sum(1)>0);source[any_source]/=source[any_source].sum(1)[:,None]
 nc,component=connected_components(g,directed=False);active=np.isin(component,np.unique(component[any_source]));ids=np.flatnonzero(active);ix=np.full(n,-1,int);ix[ids]=np.arange(len(ids));seed_local=ix[any_source];free=np.setdiff1d(np.arange(len(ids)),seed_local)
 sub=g[ids][:,ids].tocsr();w=sub.copy();w.data=np.exp(-np.minimum(w.data*w.data,700));degree=np.asarray(w.sum(1)).ravel();h=np.zeros((len(ids),k));h[seed_local]=source[any_source]
 A=sparse.diags(degree[free])-alpha*w[free][:,free];pre=sparse.diags(1/np.maximum(degree[free],1e-300));rhs=alpha*(w[free][:,seed_local]@h[seed_local]);residuals=[]
 for j in range(k):
  if not len(free) or not np.any(rhs[:,j]):residuals.append(0.);continue
  value,info=cg(A,rhs[:,j],M=pre,rtol=1e-12,atol=0,maxiter=5000)
  residual=float(np.linalg.norm(A@value-rhs[:,j])/max(np.linalg.norm(rhs[:,j]),1e-300))
  if info!=0 or residual>1e-8 or np.min(value)<-1e-10:raise RuntimeError('Competing absorption solver did not converge.')
  h[free,j]=np.maximum(value,0);residuals.append(residual)
 total=h.sum(1);probability=np.zeros((n,k));probability[ids]=h/np.maximum(total[:,None],1e-300)
 assert np.allclose(probability[any_source],source[any_source],atol=1e-10)
 fits=[]
 for j,seeds in enumerate(sources):
  selected=np.union1d(np.flatnonzero((probability[:,j]>=cutoff)&active),seeds);sub=g[selected][:,selected];_,c=connected_components(sub,directed=False);si=np.searchsorted(selected,seeds);selected=selected[np.isin(c,np.unique(c[si]))]
  fits.append({'nodes':selected,'seeds':seeds})
 return fits,probability,{'alpha':alpha,'unchanged_support_cutoff':cutoff,'n_source_sets':k,'n_source_cells':len(any_source),'n_rootless_unsupported_cells':int((~active).sum()),'relative_solve_residuals':residuals,'source_ids_preserved':True,'graph_candidates_changed':False,'root_finding_changed':False,'final_accepted':False}
