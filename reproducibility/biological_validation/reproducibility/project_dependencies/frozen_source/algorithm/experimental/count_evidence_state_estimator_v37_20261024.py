"""A count-model evidence safeguard against forced multistate partitions.

The existing stable count-aware proposal remains unchanged. Compare its
negative-binomial mixture profile score with a single-profile count model,
using the same fixed theta100 depth-offset observation model as the graph.
Profiles and mixture weights come from the proposed partition; this is a
two-stage plug-in BIC safeguard, not an exact Bayes factor or optimized
mixture maximum-likelihood claim. A single state remains a valid outcome.
"""
import numpy as np
from scipy.special import logsumexp,xlogy
from count_aware_program_estimator_v33_20261024 import stable_hvg_kmeans as proposal

def profile_evidence(counts,labels):
    x=np.asarray(counts,float);labels=np.asarray(labels)
    if x.ndim!=2 or len(x)==0 or labels.ndim!=1 or len(labels)!=len(x) or not np.isfinite(x).all() or (x<0).any():
        raise ValueError('Evidence requires nonempty finite nonnegative counts and one label per cell.')
    groups=np.unique(labels);n=len(x);depth=x.sum(1);theta=100.;profile=[];weights=[]
    for label in groups:
        mask=labels==label;total=x[mask].sum(0);profile.append(total/max(total.sum(),1));weights.append(mask.mean())
    profile=np.asarray(profile);weights=np.asarray(weights);loglik=0.
    for start in range(0,n,2048):
        a=x[start:start+2048];d=depth[start:start+2048];ll=[]
        for p,w in zip(profile,weights):
            mu=d[:,None]*p
            # Gamma/count constants do not depend on K and cancel in BIC.
            logp=xlogy(a,mu)-(theta+a)*np.log(theta+mu)+theta*np.log(theta)
            ll.append(logp.sum(1)+np.log(w))
        loglik+=float(logsumexp(np.column_stack(ll),axis=1).sum())
    genes=int(np.sum(x.sum(0)>0));k=len(groups);parameters=k*max(genes-1,0)+k-1
    return {'n_states':k,'profile_plugin_log_likelihood_without_shared_constants':loglik,'profile_parameter_count':parameters,'profile_plugin_BIC':float(-2*loglik+parameters*np.log(max(n,2)))}

def accept_proposal(counts,labels):
    one=profile_evidence(counts,np.zeros(len(counts),int));multi=profile_evidence(counts,labels);gain=one['profile_plugin_BIC']-multi['profile_plugin_BIC']
    return bool(gain>0 and multi['n_states']>1),{'null_states':1,'proposed_states':multi['n_states'],'one_state_BIC':one['profile_plugin_BIC'],'proposed_state_BIC':multi['profile_plugin_BIC'],'BIC_gain_supporting_partition':float(gain),'observation_model':'theta100_negative_binomial_library_depth_offset','parameter_penalty':'[K(G_active-1)+K-1]*log(N_cells)','scope':'Two-stage profile plug-in evidence, not an optimized mixture likelihood, biological branch count or gene-enrichment p-value.'}

def stable_hvg_kmeans(counts,nodes,complexity_penalty=.1):
    nodes=sorted(map(int,nodes));labels,audit=proposal(counts,nodes,complexity_penalty)
    if not nodes:return labels,[{**a,'multistate_evidence_accepted':False,'final_selected_states':0,'evidence_status':'empty_cohort_not_evaluated'} for a in audit]
    values=np.array([labels[i] for i in nodes]);accepted,evidence=accept_proposal(np.asarray(counts)[nodes],values)
    if not accepted:labels={i:'b0' for i in nodes}
    records=[{**a,**evidence,'multistate_evidence_accepted':accepted,'final_selected_states':len(set(labels.values()))} for a in audit]
    return labels,records
