"""Preserve validated fine-cell order, learn parents from multicell evidence.

Unlike the failed quotient-potential approach, aggregation cannot replace or
collapse original-cell pseudotime. Groups are connected subtrees of the fitted
fine forest, hence each has one earliest entry. Only its candidate-legal parent
is re-estimated using aggregated, upstream molecular conductance.
"""
import numpy as np
from scipy import sparse

def rewire(cost,h,original_parent,raw_ids,maximum_mass=9,stage=None,programs=None):
 g=cost.tocsr();h=np.asarray(h,float);p=np.asarray(original_parent,int);ids=np.asarray(raw_ids,int);n=len(ids)
 assert g.shape==(n,n) and (h>0).all()
 if stage is None:stage=np.full(n,-1,int)
 stage=np.asarray(stage);source=p<0;components=np.arange(n);mass=np.ones(n,int)
 if programs is not None:programs=np.asarray(programs)
 def find(i):
  while components[i]!=i:components[i]=components[components[i]];i=components[i]
  return i
 free=np.flatnonzero(~source)
 edgecost=np.array([float(g[v,p[v]]) for v in free])
 for j in np.lexsort((ids[free],edgecost)):
  v=free[j];u=p[v]
  if source[u] or source[v] or stage[u]!=stage[v]:continue
  if programs is not None and programs[u]!=programs[v]:continue
  a,b=find(u),find(v)
  if a==b or (maximum_mass is not None and mass[a]+mass[b]>maximum_mass):continue
  if a>b:a,b=b,a
  components[b]=a;mass[a]+=mass[b]
 _,labels=np.unique([find(i) for i in range(n)],return_inverse=True);ng=labels.max()+1
 coo=g.tocoo();allowed=(h[coo.col]>h[coo.row])&(labels[coo.col]!=labels[coo.row])
 conductance=np.exp(-np.minimum(coo.data[allowed]**2,700));u=coo.row[allowed];v=coo.col[allowed]
 capacity=sparse.csr_matrix((conductance,(labels[u],labels[v])),shape=(ng,ng))
 entries=np.flatnonzero(source | (labels!=labels[np.maximum(p,0)]))
 assert len(entries)==ng,'Every connected subtree must have one earliest entry'
 new=p.copy();changes=[]
 for v in entries:
  if source[v]:continue
  start,end=g.indptr[v:v+2];nn=g.indices[start:end];c=g.data[start:end]
  keep=(h[nn]>h[v])&(labels[nn]!=labels[v])
  options=nn[keep];values=c[keep];assert len(options)
  score=np.asarray(capacity[labels[v],labels[options]].toarray()).ravel()
  # Prefer the unchanged parent on exact capacity ties, then raw cost/ID.
  selected=np.lexsort((ids[options],values,options!=p[v],-score))[0]
  new[v]=options[selected]
  if new[v]!=p[v]:changes.append((int(ids[p[v]]),int(ids[new[v]]),int(ids[v])))
 assert np.array_equal(np.flatnonzero(new<0),np.flatnonzero(source))
 assert (h[new[free]]>h[free]).all()
 assert all(g[v,u]>0 for v,u in enumerate(new) if u>=0)
 return new,labels,{'n_raw_cells':n,'n_connected_molecular_units':ng,'n_entry_parent_changes':len(changes),'maximum_unit_mass':int(np.bincount(labels).max()),'fine_order_exactly_unchanged':True,'source_ids_exactly_unchanged':True,'all_parent_edges_original_candidate_legal':True}
