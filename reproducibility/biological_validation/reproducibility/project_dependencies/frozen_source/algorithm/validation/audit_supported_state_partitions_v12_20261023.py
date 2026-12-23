"""Allow one state; test rather than force a multistate interpretation.

Expression mixture states are not named developmental branches. A connected
contraction of the fitted fine forest retains every original node and edge.
"""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='2'
import sys,json
from pathlib import Path
import numpy as np
import pandas as pd
import networkx as nx
import anndata as ad
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.metrics import adjusted_rand_score
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'algorithm/experimental'))
from validate_count_aware_forest_v6_20261023 import graph,root_graphs
from compare_multpath_ordering_v10_20261023 import hitting_tree
OUT=ROOT/'outputs/Supported_state_partitions_v12_20261023'
LOCAL=ROOT/'outputs/Local_multiroot_revision_v3_20261023'
PROTOCOL={'candidates':'k=1..6 diagonal Gaussian mixtures on PCA5 NB Pearson residuals within each root/identity support, all measured genes. k=1 always eligible; minimum fitted state size max(10,5% support)',
 'selection':'Lowest BIC among eligible models; require BIC improvement >=10 versus k1, then 10 80%-gene fits at the selected k, median ARI>=.75; otherwise explicitly retain one state.',
 'interpretation':'Descriptive expression mixture states, not validated branch endpoints or distinct ancestry. Gene subsets are perturbations of one section, not biological replicates.',
 'connected_contraction':'Split any mixture label into connected components on the fitted multipath forest before contraction. Preserve every node, every inter-state fine edge, root seeds and acyclicity. No giant disconnected label treated as one biological state.',
 'protected':'No original branch scorer, Fig3, roots or legacy release overwritten'}

def features(counts):
 depth=np.maximum(counts.sum(1),1);freq=counts.sum(0)/max(counts.sum(),1)
 mu=depth[:,None]*freq[None,:]
 r=(counts-mu)/np.sqrt(np.maximum(mu+mu*mu/100,1e-8))
 r=np.clip(r,-np.sqrt(len(r)),np.sqrt(len(r)))
 return PCA(min(5,len(r)-1,r.shape[1]),random_state=42).fit_transform(r)

def select_states(counts):
 z=features(counts);trials=[];minimum=max(10,int(np.ceil(.05*len(z))))
 for k in range(1,min(6,len(z)//minimum)+1):
  fit=GaussianMixture(k,covariance_type='diag',n_init=10,reg_covar=1e-3,random_state=42).fit(z)
  labels=fit.predict(z);sizes=np.bincount(labels,minlength=k)
  trials.append({'k':k,'bic':fit.bic(z),'minimum_size':int(sizes.min()),'eligible':bool(sizes.min()>=minimum),'labels':labels})
 one=trials[0];choice=min([t for t in trials if t['eligible']],key=lambda t:(t['bic'],t['k']))
 gain=one['bic']-choice['bic'];scores=[]
 if choice['k']>1 and gain>=10:
  rng=np.random.default_rng(202610340)
  for seed in range(10):
   genes=rng.choice(counts.shape[1],int(.8*counts.shape[1]),replace=False)
   zz=features(counts[:,genes])
   fit=GaussianMixture(choice['k'],covariance_type='diag',n_init=10,reg_covar=1e-3,random_state=202610340+seed).fit(zz)
   scores.append(adjusted_rand_score(choice['labels'],fit.predict(zz)))
 accepted=choice['k']>1 and gain>=10 and np.median(scores)>=.75 if scores else False
 selected=choice if accepted else one
 return selected['labels'],[{k:v for k,v in t.items() if k!='labels'} for t in trials],{
    'BIC_selected_k':choice['k'],'BIC_gain_vs_one':gain,'median_gene_resample_ARI':float(np.median(scores)) if scores else None,
    'selected_k':selected['k'],'multistate_supported':bool(accepted),'n_nodes':len(z)}

def run():
 OUT.mkdir(exist_ok=True,parents=True);p=OUT/'PROTOCOL.json'
 if p.exists():assert json.loads(p.read_text())==PROTOCOL
 else:p.write_text(json.dumps(PROTOCOL,indent=2))
 data=ad.read_h5ad(LOCAL/'LOCAL_COUNTS.h5ad');counts=data.X.toarray()
 obs=pd.read_csv(LOCAL/'LOCAL_UNITS.csv').set_index('node_id');xy=obs[['spatial_x','spatial_y']].to_numpy()
 roots=pd.read_csv(ROOT/'outputs/Root_region_state_forest_v5_20261023/CANONICAL_ROOTS.csv')
 g,_=graph(counts,xy,obs.identity.to_numpy(),np.arange(data.n_vars));fits,seeds=root_graphs(g,obs,roots,150)
 audits=[];candidates=[];node_rows=[];coarse=[]
 for key,item in fits.items():
  fit=hitting_tree(g,item,.97);ids=np.array(item['nodes']);labels,trials,decision=select_states(counts[ids])
  assignment=dict(zip(ids,labels));regions={};region_id=0
  for label in np.unique(labels):
   same=[u for u in ids if assignment[u]==label]
   for comp in sorted(nx.connected_components(fit['tree'].subgraph(same).to_undirected()),key=min):
    for u in comp:regions[u]=region_id
    region_id+=1
  cg=nx.DiGraph();cg.add_nodes_from(range(region_id))
  for u,v in fit['tree'].edges():
   if regions[u]!=regions[v]:
    cg.add_edge(regions[u],regions[v]);coarse.append({'root_id':key[0],'identity':key[1],'source_region':regions[u],'target_region':regions[v],'source_node':u,'target_node':v})
  assert nx.is_forest(cg.to_undirected()) and nx.is_directed_acyclic_graph(cg)
  decision.update({'root_id':key[0],'identity':key[1],'n_connected_state_regions':region_id,'coarse_is_forest':True})
  audits.append(decision);candidates.extend([{'root_id':key[0],'identity':key[1],**t} for t in trials])
  node_rows.extend([{'root_id':key[0],'identity':key[1],'node_id':int(u),'expression_state':int(assignment[u]),'connected_state_region':int(regions[u]),'pseudotime':fit['distance'][u]} for u in ids])
  print(decision,flush=True)
 pd.DataFrame(audits).to_csv(OUT/'STATE_SELECTION_DECISIONS.csv',index=False)
 pd.DataFrame(candidates).to_csv(OUT/'ALL_CANDIDATE_STATE_MODELS.csv',index=False)
 pd.DataFrame(node_rows).to_csv(OUT/'CONNECTED_STATE_ASSIGNMENTS.csv',index=False)
 pd.DataFrame(coarse).to_csv(OUT/'EXACT_CONNECTED_STATE_BACKBONE.csv',index=False)

if __name__=='__main__':run()
