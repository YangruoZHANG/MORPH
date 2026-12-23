"""Connected count-graph states followed by globally rooted state inference.

Expression programs are not identified with developmental branches. Learn
connected Leiden states from the existing count-aware graph, normalize
cross-state evidence for node-volume, infer a rooted state arborescence, and
solve fine-cell potential again. No prescribed state count or spatial shape.
"""
import random
import numpy as np
from scipy import sparse
import igraph as ig
from program_constrained_reinference_v26_20261024 import refit

def reconstruct(cost,initial_h,seeds,ids,stage=None):
    g=cost.tocsr();symmetric=g.maximum(g.T).tocoo();keep=symmetric.row<symmetric.col
    edges=list(zip(map(int,symmetric.row[keep]),map(int,symmetric.col[keep])))
    weights=np.exp(-np.minimum(symmetric.data[keep]**2,700))
    graph=ig.Graph(n=len(ids),edges=edges,directed=False)
    ig.set_random_number_generator(random.Random(20260810))
    partition=graph.community_leiden(objective_function='modularity',weights=weights.tolist(),resolution=1.,n_iterations=-1)
    membership=np.asarray(partition.membership,int)
    result=refit(g,np.asarray(initial_h),np.asarray(seeds),membership,np.asarray(ids),stage=stage,normalize_capacity=True,use_initial_orientation=False)
    result['initial_community']=membership
    result['audit']={'n_cells':len(ids),'n_count_graph_communities':len(partition),'n_connected_stage_states':result['n_program_regions'],'original_candidates':g.nnz,'state_supported_candidates':result['n_retained_candidate_edges'],'same_nodes_sources':True,'fine_order_recomputed':True,'spatial_edge_radius_added':False,'state_count_prescribed':False,'final_accepted':False}
    return result
