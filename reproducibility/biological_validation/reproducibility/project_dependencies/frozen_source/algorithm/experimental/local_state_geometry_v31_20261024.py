"""Parameter-free measured-cell Gabriel candidates inside learned states.

Only the observed program selected by the count-trained v29 rule can supply
a parent. Geometry selects an actual parent, never the upstream program.
The increasing original potential keeps the rooted forest acyclic. No radius,
coordinate deformation, extra source or curve-selection target is used.
"""
import numpy as np
from scipy.spatial import Delaunay,cKDTree
from scipy import sparse
from spatial_program_parent_v30_20261024 import reconstruct as spatial_parent

def gabriel(xy,programs):
    rows=[];cols=[]
    for label in np.unique(programs):
        ids=np.flatnonzero(programs==label);p=xy[ids]
        if len(ids)<2:continue
        if len(ids)<4:
            pair=np.array([(i,j) for i in range(len(ids)) for j in range(i+1,len(ids))],int)
        else:
            # No random Qhull jitter and no invented coordinates.
            try:
                t=Delaunay(p).simplices
                pair=np.unique(np.sort(np.concatenate([t[:,[0,1]],t[:,[1,2]],t[:,[0,2]]]),axis=1),axis=0)
            except Exception as exc:
                raise ValueError('Degenerate measured geometry requires explicit review') from exc
        mid=(p[pair[:,0]]+p[pair[:,1]])/2
        radius=np.linalg.norm(p[pair[:,0]]-p[pair[:,1]],axis=1)/2
        # Empty open diameter disk is the exact Gabriel condition.
        nearest=cKDTree(p).query(mid)[0]
        pair=pair[nearest>=radius*(1-1e-12)]
        rows.extend(ids[pair[:,0]]);cols.extend(ids[pair[:,1]])
    rows=np.asarray(rows,int);cols=np.asarray(cols,int)
    return sparse.csr_matrix((np.ones(2*len(rows)),(np.r_[rows,cols],np.r_[cols,rows])),shape=(len(xy),len(xy)))

def reconstruct(cost,h,initial_parent,ids,programs,xy,stage=None):
    v30,audit=spatial_parent(cost,h,initial_parent,ids,programs,xy)
    local=gabriel(np.asarray(xy),np.asarray(programs));parent=v30.copy()
    for v in np.flatnonzero(parent>=0):
        a,b=local.indptr[v:v+2];neighbors=local.indices[a:b]
        keep=(h[neighbors]>h[v])&(programs[neighbors]==programs[v30[v]])
        if stage is not None:keep &= stage[neighbors]<=stage[v]
        eligible=neighbors[keep]
        options=np.unique(np.r_[v30[v],eligible]);distance=np.linalg.norm(xy[options]-xy[v],axis=1)
        parent[v]=options[np.lexsort((ids[options],distance))[0]]
    free=np.flatnonzero(parent>=0)
    assert np.array_equal(parent<0,initial_parent<0)
    assert (h[parent[free]]>h[free]).all()
    assert (programs[parent[free]]==programs[v30[free]]).all()
    if stage is not None:assert (stage[parent[free]]<=stage[free]).all()
    before=np.linalg.norm(xy[v30[free]]-xy[free],axis=1)
    after=np.linalg.norm(xy[parent[free]]-xy[free],axis=1)
    assert (after<=before+1e-10).all()
    audit.update({'changed_actual_parent_edges':int(np.sum(parent!=initial_parent)),
                  'no_candidate_edges_added':False,
                  'added_candidate_rule':'Same-program measured-cell Gabriel graph, with original expression candidates retained.',
                  'new_same_state_gabriel_parent_edges':int(np.sum(parent!=v30)),
                  'projected_edge_length_mean_v31':float(after.mean()),
                  'projected_edge_length_median_v31':float(np.median(after)),
                  'projected_edge_length_p95_v31':float(np.quantile(after,.95)),
                  'v31_accepted':False,
                  'v31_objective':'Minimum total measured projected parent length conditional on original potential and the v29 chosen upstream program, over the augmented candidate DAG.',
                  'scope':'State order and upstream learned program fixed. New local measured-cell candidates only within the same learned state. Long state links may remain and are not migration evidence.'})
    return parent,audit
