"""Depth-corrected state estimation with an explicit single-state null.

The previous estimator always chose at least2 states for n>=6. Here coherent
cross-gene structure must first exceed a gene-wise permutation null. The
null preserves all selected residual marginals and destroys joint structure.
The count-aware multi-state selector is unchanged after rejecting that null.
This is a state-model selection check, not a lineage/branch significance test.
"""
import math
import numpy as np
from sklearn.preprocessing import StandardScaler
from count_aware_program_estimator_v33_20261024 import pearson,stable_hvg_kmeans as multistate

def coherent_structure_test(counts,nodes,permutations=99):
    nodes=sorted(map(int,nodes));x=np.asarray(counts)[nodes];n=len(nodes)
    if n<6:return {'p_coherent_structure':1.,'selected_one_state':True,'reason':'insufficient_cells','n_permutations':0}
    r=pearson(x);ng=min(r.shape[1],max(10,int(math.ceil(2*math.sqrt(r.shape[1])))));genes=np.argsort(r.var(0),kind='mergesort')[-ng:];z=StandardScaler().fit_transform(r[:,genes]);den=max(n-1,1)
    observed=float(np.linalg.eigvalsh(z.T@z/den)[-1]);rng=np.random.default_rng(202612900);null=[]
    for repeat in range(permutations):
        permuted=np.empty_like(z)
        for j in range(z.shape[1]):permuted[:,j]=z[rng.permutation(n),j]
        null.append(float(np.linalg.eigvalsh(permuted.T@permuted/den)[-1]))
    p=(1+np.sum(np.asarray(null)>=observed))/(1+permutations)
    return {'n_cells':n,'n_hvg':ng,'largest_residual_correlation_eigenvalue':observed,'null_largest_eigenvalue95':float(np.quantile(null,.95)),'p_coherent_structure':float(p),'n_permutations':permutations,'selected_one_state':bool(p>.05),'scope':'Internal state-model selection, not biological lineage or post-selection gene enrichment.'}

def stable_hvg_kmeans(counts,nodes,complexity_penalty=.1):
    nodes=sorted(map(int,nodes));test=coherent_structure_test(counts,nodes)
    if test['selected_one_state']:
        return {node:'b0' for node in nodes},[{'n_nodes':len(nodes),'selected_k':1,'candidate_k':1,'selected':True,'selection':'count_aware_single_state_null_not_rejected',**test}]
    labels,audit=multistate(counts,nodes,complexity_penalty)
    return labels,[{**record,**test} for record in audit]
