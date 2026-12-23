"""State-consistent fine reconstruction, never a plotting operation.

Preserve every actual cell, supplied source and original measured-order field.
Within the existing increasing-potential DAG, prefer a compatible upstream
cell from the same learned expression program. Cross-state parents remain
available at state frontiers and are ranked by observed upstream conductance.
No physical radius, curvature penalty, state-count target or new cost weight.
"""
import numpy as np
from scipy import sparse

def reconstruct(cost,h,initial_parent,ids,programs):
 g=cost.tocsr();h=np.asarray(h,float);ids=np.asarray(ids,int);original=np.asarray(initial_parent,int);programs=np.asarray(programs)
 _,labels=np.unique(programs,return_inverse=True);ng=labels.max()+1
 coo=g.tocoo();ok=h[coo.col]>h[coo.row]
 C=sparse.csr_matrix((np.exp(-np.minimum(coo.data[ok]**2,700)),(labels[coo.row[ok]],labels[coo.col[ok]])),shape=(ng,ng))
 parent=original.copy();same_state_available=0
 for v in np.flatnonzero(original>=0):
  a,b=g.indptr[v:v+2];nn=g.indices[a:b];costs=g.data[a:b];keep=h[nn]>h[v];options=nn[keep];values=costs[keep];assert len(options)
  same=labels[options]==labels[v]
  if same.any():
   same_state_available+=1;options=options[same];values=values[same];parent[v]=options[np.lexsort((ids[options],values))[0]]
  else:
   evidence=np.asarray(C[labels[v],labels[options]].toarray()).ravel();parent[v]=options[np.lexsort((ids[options],values,-evidence))[0]]
 free=np.flatnonzero(parent>=0)
 assert np.array_equal(parent<0,original<0) and (h[parent[free]]>h[free]).all()
 assert all(g[v,u]>0 for v,u in enumerate(parent) if u>=0)
 return parent,{'n_cells':len(ids),'changed_actual_parent_edges':int(np.sum(parent!=original)),'same_program_upstream_available':same_state_available,'root_and_order_unchanged':True,'no_candidate_edges_added':True,'same_program_parent_fraction':float(np.mean(labels[parent[free]]==labels[free])) if len(free) else None}
