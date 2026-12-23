"""Molecular-and-spatial non-deterioration, without a trade-off weight.

The unconstrained geometry hypothesis failed its confounded-regime gate.
Here an observed local parent must Pareto-dominate the count-trained parent:
same upstream learned state, no larger Hellinger distance of empirical
transcript proportions, and no larger measured tissue distance.
"""
import numpy as np
from program_consistent_parent_v29_20261024 import reconstruct as program_parent
from local_state_geometry_v31_20261024 import gabriel

def reconstruct(cost,h,initial_parent,ids,programs,xy,counts,stage=None):
    original,audit=program_parent(cost,h,initial_parent,ids,programs)
    x=np.asarray(counts,float);total=x.sum(1);valid=total>0
    profile=np.sqrt(x/np.maximum(total[:,None],1))
    local=gabriel(xy,programs);parent=original.copy();n_eligible=0
    for v in np.flatnonzero(original>=0):
        old=original[v]
        if not valid[v] or not valid[old]:continue
        a,b=local.indptr[v:v+2];nn=local.indices[a:b]
        keep=(h[nn]>h[v])&(programs[nn]==programs[old])&valid[nn]
        if stage is not None:keep &= stage[nn]<=stage[v]
        nn=nn[keep]
        if not len(nn):continue
        base_molecular=np.sum((profile[old]-profile[v])**2)
        base_spatial=np.linalg.norm(xy[old]-xy[v])
        molecular=np.sum((profile[nn]-profile[v])**2,axis=1)
        distance=np.linalg.norm(xy[nn]-xy[v],axis=1)
        keep=(molecular<=base_molecular+1e-12)&(distance<=base_spatial+1e-12)
        options=np.r_[old,nn[keep]];distances=np.r_[base_spatial,distance[keep]];md=np.r_[base_molecular,molecular[keep]]
        n_eligible+=int(keep.any())
        parent[v]=options[np.lexsort((ids[options],md,distances))[0]]
    free=np.flatnonzero(parent>=0)
    assert (programs[parent[free]]==programs[original[free]]).all()
    assert (h[parent[free]]>h[free]).all()
    before=np.linalg.norm(xy[original[free]]-xy[free],axis=1);after=np.linalg.norm(xy[parent[free]]-xy[free],axis=1)
    bm=np.sum((profile[original[free]]-profile[free])**2,axis=1);am=np.sum((profile[parent[free]]-profile[free])**2,axis=1)
    assert (after<=before+1e-10).all() and (am<=bm+1e-10).all()
    audit.update({'changed_actual_parent_edges':int(np.sum(parent!=initial_parent)),
                  'local_pareto_reselected_parents':int(np.sum(parent!=original)),
                  'eligible_noninferior_local_candidates':n_eligible,
                  'no_candidate_edges_added':False,
                  'parent_program_exactly_unchanged_from_v29':True,
                  'projected_edge_length_mean_before_v29':float(before.mean()),
                  'projected_edge_length_mean_v32':float(after.mean()),
                  'projected_edge_length_median_v32':float(np.median(after)),
                  'empirical_molecular_distance_never_increased':True,
                  'scope':'Conditional measured-state reconstruction, not lineage or migration. Empirical molecular non-deterioration is a constraint, not independent biological validation.',
                  'accepted':False})
    return parent,audit
