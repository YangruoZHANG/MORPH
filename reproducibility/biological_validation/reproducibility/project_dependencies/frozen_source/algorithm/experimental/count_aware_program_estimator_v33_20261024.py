"""Count-aware replacement for a raw-log-count state partition.

Keep the original candidate k, bootstrap count, initialization and complexity
criterion. Only replace the inconsistent raw-log features/HVG ranking with
the same theta100 Pearson residual observation model used by construction.
No truth labels, spatial coordinates, marker lists or held-out counts enter.
"""
from __future__ import annotations
import math
import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score,silhouette_score
from sklearn.preprocessing import StandardScaler
SEED=20260810

def pearson(counts):
    x=np.maximum(np.asarray(counts,float),0);depth=np.maximum(x.sum(1),1);frequency=x.sum(0)/max(x.sum(),1)
    mu=depth[:,None]*frequency[None,:]
    return np.clip((x-mu)/np.sqrt(np.maximum(mu+mu*mu/100,1e-8)),-np.sqrt(len(x)),np.sqrt(len(x)))

def stable_hvg_kmeans(counts,nodes,complexity_penalty=.1):
    nodes=sorted(map(int,nodes));n=len(nodes)
    x=np.asarray(counts)
    if x.ndim!=2 or not np.isfinite(x).all() or (x<0).any():
        raise ValueError('Expected finite nonnegative cell-by-gene counts.')
    if len(set(nodes))!=n or any(i<0 or i>=len(x) for i in nodes):
        raise ValueError('Node IDs must be unique valid count-row indices.')
    if n<6:return {i:'b0' for i in nodes},[{'n_nodes':n,'selected_k':1,'candidate_k':1,'selected':True,'selection':'small_support','normalization':'theta100_Pearson_residual'}]
    matrix=pearson(x[nodes])
    if matrix.shape[1]==0 or np.all(matrix.var(0)<=np.finfo(float).eps):
        return {i:'b0' for i in nodes},[{'n_nodes':n,'selected_k':1,'candidate_k':1,'selected':True,'selection':'no_variable_count_signal','normalization':'theta100_Pearson_residual'}]
    n_hvg=min(matrix.shape[1],max(10,int(math.ceil(2*math.sqrt(matrix.shape[1])))))
    genes=np.argsort(matrix.var(0),kind='mergesort')[-n_hvg:];n_pca=min(10,n-1,n_hvg)
    feature=PCA(n_pca,random_state=SEED).fit_transform(StandardScaler().fit_transform(matrix[:,genes]));candidates=[]
    for k in range(2,min(6,n//3)+1):
        labels=KMeans(k,random_state=SEED,n_init=50).fit_predict(feature)
        if len(np.unique(labels))!=k:continue
        if np.bincount(labels).min()<2:continue
        silhouette=float(silhouette_score(feature,labels));values=[];rng=np.random.default_rng(SEED+k)
        for iteration in range(20):
            keep=np.sort(rng.choice(n_hvg,max(2,int(math.ceil(.8*n_hvg))),replace=False))
            trial_input=StandardScaler().fit_transform(matrix[:,genes[keep]])
            trial_feature=PCA(min(n_pca,n-1,len(keep)),random_state=SEED+iteration).fit_transform(trial_input)
            trial=KMeans(k,random_state=SEED+iteration,n_init=20).fit_predict(trial_feature)
            values.append(adjusted_rand_score(labels,trial))
        stability=float(np.mean(values));score=silhouette*max(stability,0)-complexity_penalty*(k-1)/math.sqrt(n)
        candidates.append({'k':k,'labels':labels,'silhouette':silhouette,'feature_bootstrap_stability':stability,'selection_score':score,'cluster_sizes':';'.join(map(str,sorted(np.bincount(labels).tolist())))})
    if not candidates:return {i:'b0' for i in nodes},[{'n_nodes':n,'selected_k':1,'candidate_k':1,'selected':True,'selection':'no_valid_partition','normalization':'theta100_Pearson_residual'}]
    selected=max(candidates,key=lambda c:(c['selection_score'],-c['k']));prediction=selected['labels'];order=sorted(range(selected['k']),key=lambda label:(float(feature[prediction==label,0].mean()),min(nodes[q] for q in np.flatnonzero(prediction==label))))
    remap={label:j for j,label in enumerate(order)};result={i:f'b{remap[int(label)]}' for i,label in zip(nodes,prediction)}
    audit=[{'n_nodes':n,'selected_k':selected['k'],'candidate_k':c['k'],'selected':c['k']==selected['k'],'selection':'silhouette_x_stability_minus_complexity','normalization':'theta100_Pearson_residual','complexity_penalty':complexity_penalty,'n_hvg':n_hvg,'n_pca':n_pca,**{key:c[key] for key in ['silhouette','feature_bootstrap_stability','selection_score','cluster_sizes']}} for c in candidates]
    return result,audit
