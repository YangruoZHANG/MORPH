"""Second diagnostic: distinguish transcriptional-state edges from tissue proximity.

Uses the versioned v3 local units/root contract unchanged. No manuscript or
frozen artifact is modified. Same-cell-type restriction is annotation-assisted.
"""
from pathlib import Path
import json
import hashlib
import numpy as np
import pandas as pd
import networkx as nx
import anndata as ad
from scipy.spatial.distance import pdist,squareform
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from rebuild_local_multiroot_forest_20261023 import ROOT, soft_support, cv_score

SRC=ROOT/'outputs/Local_multiroot_revision_v3_20261023'
OUT=ROOT/'outputs/Decoupled_state_graph_v4_20261023'
PROTOCOL={
 'status':'Development diagnostic after v3 failure, not confirmatory validation',
 'fixed_inputs':'Exactly v3 1009 local units, cell mapping and canonical supplied-root contract; no relocation or reselection',
 'main_change':'Within-published-CD4 or within-published-CD8 expression mutual-15NN state graph; no hard physical edge cap. Physical edges are not interpreted as cell movement.',
 'spatial_cost':'lambda * d/(d+350um), lambda=0,0.1,0.35; primary exploratory lambda=0.1',
 'genes':'Five prespecified 70:30 measured-gene splits. For each split independently fit PCA15/graph/membership/trees only on training genes; no consensus combining validation genes.',
 'seeds':[202610250,202610251,202610252,202610253,202610254],
 'root_membership':'Recomputed geodesic soft membership >=0.2; keep root-connected component; retain overlapping supports without root-specific coordinate displacement',
 'constructors':'Same supported candidate graph, rooted shortest path tree versus Root-MSF; no hard imposed branch labels',
 'endpoint':'Four spatial-block CV, compare heldout-gene R2 for expression+space plus cubic pseudotime vs expression+space only and matched MSF. This assesses a low-dimensional ordering summary, not all possible uses of a tree.',
 'robustness':'Report root-specific pseudotime rank stability on shared units across gene splits and support Jaccard',
 'boundary':'Published cell identities are imposed, not independent validation; roots are supplied not rediscovered; one section and gene splits are not biological replicates.',
 'promotion':'No promotion on favorable exploratory scores; no pathway-driven hyperparameter choice; formal validation requires unseen simulations/cohorts or independently specified evidence.'}


def main():
 OUT.mkdir(exist_ok=True,parents=True)
 path=OUT/'PROTOCOL.json'
 if path.exists():assert json.loads(path.read_text())==PROTOCOL
 else:path.write_text(json.dumps(PROTOCOL,indent=2))
 print('Protocol',hashlib.sha256(path.read_bytes()).hexdigest(),flush=True)
 raw=ad.read_h5ad(SRC/'LOCAL_COUNTS.h5ad');counts=raw.X.toarray()
 obs=pd.read_csv(SRC/'LOCAL_UNITS.csv').set_index('node_id')
 roots=pd.read_csv(SRC/'IMMUTABLE_ROOT_CONTRACT.csv')
 anchors=roots.mapped_node.to_numpy(int);xy=obs[['spatial_x','spatial_y']].to_numpy()
 same=obs.identity.to_numpy()[:,None]==obs.identity.to_numpy()[None,:]
 spatial=squareform(pdist(xy));metrics=[];support_rows=[];stored={}
 for seed in PROTOCOL['seeds']:
  rng=np.random.default_rng(seed);train=np.sort(rng.choice(raw.n_vars,int(.7*raw.n_vars),replace=False))
  heldout=np.setdiff1d(np.arange(raw.n_vars),train)
  pd.DataFrame({'gene':raw.var_names,'role':np.where(np.isin(np.arange(raw.n_vars),train),'construction','heldout')}).to_csv(OUT/f'GENE_ROLES_{seed}.csv',index=False)
  depth=np.maximum(counts[:,train].sum(1,keepdims=True),1)
  log=np.log1p(counts/depth*np.median(depth))
  pc=PCA(15,random_state=seed).fit_transform(StandardScaler().fit_transform(log[:,train]))
  expr=squareform(pdist(pc));eligible_expr=expr.copy();eligible_expr[~same]=np.inf
  knn=np.zeros(expr.shape,bool);nn=np.argsort(eligible_expr,axis=1)[:,1:16]
  knn[np.arange(len(obs))[:,None],nn]=True
  mask=np.triu(knn&knn.T&same,1);u,v=np.where(mask)
  scale=np.maximum(np.take_along_axis(eligible_expr,nn[:,-1:],axis=1).ravel(),1e-8)
  for lam in [0,.1,.35]:
   dest=OUT/f'seed_{seed}_lambda_{lam}';dest.mkdir(exist_ok=True)
   frame=pd.DataFrame({'source':u,'target':v,'weight':expr[u,v]/np.sqrt(scale[u]*scale[v])+lam*spatial[u,v]/(spatial[u,v]+350)})
   frame.to_csv(dest/'STATE_CANDIDATES.csv',index=False)
   g,probs,supports=soft_support(frame,len(obs),anchors)
   pd.DataFrame(probs,columns=['R0','R1','R2']).to_csv(dest/'SOFT_MEMBERSHIP.csv',index_label='node_id')
   for j,anchor in enumerate(anchors):
    rid=f'R{j}';ids=np.array(sorted(supports[j]));sub=g.subgraph(ids)
    lengths,paths=nx.single_source_dijkstra(sub,int(anchor),weight='weight')
    spt=nx.Graph();spt.add_nodes_from(ids)
    for node,path_nodes in paths.items():
     if len(path_nodes)>1:
      a,b=path_nodes[-2:];spt.add_edge(a,b,weight=sub[a][b]['weight'])
    mst=nx.minimum_spanning_tree(sub,weight='weight')
    features=np.column_stack([pc[ids],xy[ids]])
    baseline=cv_score(features,log[ids][:,heldout],xy[ids]) if len(ids)>=20 else np.nan
    support_rows.append({'seed':seed,'spatial_lambda':lam,'root_id':rid,'n_nodes':len(ids),'n_cells':int(obs.loc[ids,'n_cells'].sum())})
    for name,tree in [('State_SPT',spt),('Matched_Root_MSF',mst)]:
     assert nx.is_tree(tree)
     d=nx.single_source_dijkstra_path_length(tree,int(anchor),weight='weight');maximum=max(d.values()) or 1
     tau=np.array([d[n]/maximum for n in ids]);stored[seed,lam,rid,name]=pd.Series(tau,index=ids)
     nodes=obs.loc[ids].copy();nodes['pseudotime']=tau;nodes['root_id']=rid
     nodes.to_csv(dest/f'{rid}_{name}_NODES.csv',index_label='node_id')
     rows=[]
     for a,b in tree.edges:
      if d[a]>d[b]:a,b=b,a
      rows.append({'source':a,'target':b,'weight':sub[a][b]['weight'],'spatial_um':spatial[a,b],
                   'edge_semantics':'state similarity, not spatial migration'})
     pd.DataFrame(rows,columns=['source','target','weight','spatial_um','edge_semantics']).to_csv(dest/f'{rid}_{name}_EDGES.csv',index=False)
     if len(ids)<20:continue
     score=cv_score(np.column_stack([features,tau,tau*tau,tau**3]),log[ids][:,heldout],xy[ids])
     positions={n:i for i,n in enumerate(ids)}
     a=np.array([positions[e['source']] for e in rows]);b=np.array([positions[e['target']] for e in rows])
     z=StandardScaler().fit_transform(log[ids][:,heldout])
     row={'seed':seed,'spatial_lambda':lam,'root_id':rid,'method':name,'n_nodes':len(ids),
          'heldout_R2':score,'expression_space_only_R2':baseline,'increment_vs_expression_space':score-baseline,
          'heldout_edge_roughness':float(np.mean((z[a]-z[b])**2)),
          'spatial_edge_p95_um':float(np.quantile([e['spatial_um'] for e in rows],.95))}
     metrics.append(row)
   print('Completed',seed,lam,[(s['root_id'],s['n_nodes']) for s in support_rows[-3:]],flush=True)
 results=pd.DataFrame(metrics);results.to_csv(OUT/'HELDOUT_COMPARISON.csv',index=False)
 pd.DataFrame(support_rows).to_csv(OUT/'ROOT_SUPPORTS.csv',index=False)
 effects=results.pivot(index=['seed','spatial_lambda','root_id'],columns='method',values='heldout_R2')
 effects['SPT_minus_MSF_R2']=effects.State_SPT-effects.Matched_Root_MSF
 effects.to_csv(OUT/'PAIRED_CONSTRUCTOR_EFFECT.csv')
 stability=[]
 for lam in [0,.1,.35]:
  for rid in ['R0','R1','R2']:
   for method in ['State_SPT','Matched_Root_MSF']:
    for i,sa in enumerate(PROTOCOL['seeds']):
     for sb in PROTOCOL['seeds'][i+1:]:
      a,b=stored[sa,lam,rid,method],stored[sb,lam,rid,method];common=a.index.intersection(b.index)
      stability.append({'spatial_lambda':lam,'root_id':rid,'method':method,'seed_a':sa,'seed_b':sb,
       'support_jaccard':len(common)/len(a.index.union(b.index)), 'common_nodes':len(common),
       'pseudotime_spearman':a.loc[common].corr(b.loc[common],method='spearman') if len(common)>=20 else np.nan})
 pd.DataFrame(stability).to_csv(OUT/'STABILITY.csv',index=False)
 (OUT/'STATUS.json').write_text(json.dumps({'promoted':False,'protected_artifacts_modified':False,'n_gene_splits':5,
  'n_spatial_weights':3,'n_root_comparisons':len(effects),'interpretation':'State-similarity graph diagnostics, no physical-route or lineage proof'},indent=2))
 print(results.groupby(['spatial_lambda','method'])[['heldout_R2','increment_vs_expression_space']].mean().to_string(),flush=True)


if __name__=='__main__':main()
