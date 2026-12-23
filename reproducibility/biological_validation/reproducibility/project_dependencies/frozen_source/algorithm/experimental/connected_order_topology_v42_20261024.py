"""Separate count-expression annotations from connected trajectory topology.

Build connected isochronal graph sections using the standard FD bin-width
rule, then learn their rooted transition arborescence from original graph
conductance and re-solve the fine-cell potential. No expression-class label,
spatial shape, known branch label or desired trajectory length enters.
This is a tested hypothesis, not an asserted biological ancestry model.
"""
import numpy as np
import networkx as nx
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.stats import rankdata
from program_constrained_reinference_v26_20261024 import refit

def reconstruct(cost,initial_h,seeds,ids,stage=None,rank_sections=False):
 g=sparse.csr_matrix(cost);ids=np.asarray(ids,int);h=np.asarray(initial_h,float);seeds=np.asarray(seeds,int)
 if g.shape!=(len(ids),len(ids)) or len(h)!=len(ids) or not len(seeds):raise ValueError('Invalid graph, potential or sources.')
 if not np.isfinite(h).all() or (h<=0).any() or (h>1+1e-9).any():raise ValueError('Invalid initial source potential.')
 tau=-np.log(np.minimum(h,1))
 coordinate=tau
 if rank_sections:
  coordinate=rankdata(tau,method='average');coordinate=(coordinate-coordinate.min())/max(float(coordinate.max()-coordinate.min()),1)
 boundaries=np.histogram_bin_edges(coordinate,bins='fd')
 section=np.searchsorted(boundaries[1:-1],coordinate,side='right')
 result=refit(g,h,seeds,section,ids,stage=stage,normalize_capacity=True,use_initial_orientation=True)
 regions=result['program_region'];arcs=result['source_supported_state_arcs']
 graph=nx.DiGraph();graph.add_nodes_from(map(int,np.unique(regions)));graph.add_edges_from((int(parent),int(child)) for child,parent in arcs)
 source_regions=set(map(int,regions[seeds]));assert all(graph.in_degree(v)==0 for v in source_regions)
 assert nx.is_directed_acyclic_graph(graph)
 # Branch identities are connected topological arms, not expression classes.
 # A regional multi-source component is explicitly identified, not silently
 # merged into a fictional single biological ancestor.
 names={}
 for component,root in enumerate(sorted(source_regions)):
  names[root]=f'component{component}_trunk';stack=[root]
  while stack:
   u=stack.pop();children=sorted(graph.successors(u))
   for v in children:
    names[v]=f'component{component}_arm{v}' if len(children)>1 else names[u]
    stack.append(v)
 assert len(names)==len(graph)
 result['topological_branch']=np.array([names[int(q)] for q in regions])
 result['initial_order_section']=section
 result['bin_boundaries']=boundaries
 result['audit']={'n_cells':len(ids),'n_FD_order_bins':len(boundaries)-1,'n_connected_order_regions':len(graph),'n_topological_arms_including_trunks':len(set(names.values())),'sources_preserved':True,'original_candidate_edges_only':True,'fine_order_recomputed':True,'expression_states_used_as_branches':False,'rank_invariant_order_sections':rank_sections,'reference_annotations_used_for_branch_fitting':False,'no_spatial_radius_or_curve_control':True,'final_accepted':False}
 return result
