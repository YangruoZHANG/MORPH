"""Exact minimum projected length conditional on v29's upstream program.

This is an inference objective on existing expression-neighbor candidates,
not a curve smoother or plotting selection. There is no new radius, spatial
weight or desired path length. The original bounded spatial cost saturates
at long distances, so it cannot serve as a tissue continuity objective.
"""
import numpy as np
from program_consistent_parent_v29_20261024 import reconstruct as program_parent

def reconstruct(cost,h,initial_parent,ids,programs,xy):
    parent,audit=program_parent(cost,h,initial_parent,ids,programs)
    g=cost.tocsr();h=np.asarray(h);xy=np.asarray(xy);ids=np.asarray(ids);programs=np.asarray(programs)
    state_parent=parent.copy()
    for v in np.flatnonzero(parent>=0):
        start,end=g.indptr[v:v+2];nn=g.indices[start:end];values=g.data[start:end]
        keep=(h[nn]>h[v])&(programs[nn]==programs[parent[v]])
        options=nn[keep];values=values[keep];assert len(options)
        distance=np.linalg.norm(xy[options]-xy[v],axis=1)
        parent[v]=options[np.lexsort((ids[options],values,distance))[0]]
    free=np.flatnonzero(parent>=0)
    assert (programs[parent[free]]==programs[state_parent[free]]).all()
    assert (h[parent[free]]>h[free]).all()
    before=np.linalg.norm(xy[state_parent[free]]-xy[free],axis=1)
    after=np.linalg.norm(xy[parent[free]]-xy[free],axis=1)
    assert (after<=before+1e-10).all()
    audit.update({'changed_actual_parent_edges':int(np.sum(parent!=initial_parent)),
                  'extra_parent_changes_from_v29':int(np.sum(parent!=state_parent)),
                  'parent_program_exactly_unchanged_from_v29':True,
                  'projected_edge_length_mean_before_v29':float(before.mean()),
                  'projected_edge_length_mean_v30':float(after.mean()),
                  'projected_edge_length_p95_v30':float(np.quantile(after,.95)),
                  'objective':'Minimum sum of measured projected parent lengths among existing increasing-potential candidates with the v29-selected upstream program. Independent per-node minima form an exact optimum because the order DAG is fixed.'})
    return parent,audit
