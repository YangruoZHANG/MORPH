"""Input-unit, graph, root and geometry sensitivity of the selected model.

All variants are reported; they are not used to choose a prettier embedding.
Comparisons use shared original cells when analysis units change.
"""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='2'
import sys,json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import networkx as nx
import anndata as ad
from scipy import sparse
from scipy.spatial.distance import pdist,squareform
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'algorithm/experimental'))
from compare_multpath_ordering_v10_20261023 import hitting_tree
from root_region_state_forest_v5_20261023 import root_graphs
OUT=ROOT/'outputs/Full_chain_sensitivity_v13_20261023'
VARIANTS=[
 {'label':'primary'}, {'label':'tile100','tile':100}, {'label':'tile200','tile':200},
 {'label':'tile_shift75','offset':75}, {'label':'mincells5','mincells':5},
 {'label':'knn15','knn':15},{'label':'knn50','knn':50},
 {'label':'theta20','theta':20},{'label':'Poisson','theta':float('inf')},
 {'label':'PC10','pcs':10},{'label':'PC20','pcs':20},
 {'label':'space0','spatial':0},{'label':'space035','spatial':.35},
 {'label':'rootradius100','radius':100},{'label':'rootradius200','radius':200}]
PROTOCOL={'fixed_roots':'Exact three original input points. No reselection, displacement, forced bridge or cluster hub.',
 'variants':VARIANTS,'primary':'tile150 offset0 mincells3 theta100 PCA15 mutual30 lambda0.1 sourceRadius150 hittingAlpha0.97',
 'comparisons':'Map each fitted unit pseudotime back to its actual constituent raw-cell IDs, then rank correlation on common cell support and support Jaccard. Cells are not independent replicates; descriptive sensitivity only.',
 'selection':'No best-looking variant selection. Report all abstentions. Sensitivity is not an experimental validation of ancestry.'}

def make_units(raw,cells,tile,offset,mincells):
 selected=cells.loc[cells.published_cell_type.isin(['CD4+_T_Cells','CD8+_T_Cells'])].copy()
 selected['gx']=np.floor((selected.spatial_x-offset)/tile).astype(int)
 selected['gy']=np.floor((selected.spatial_y-offset)/tile).astype(int)
 selected['group']=selected.groupby(['published_cell_type','gx','gy'],sort=True).ngroup()
 size=selected.group.value_counts();selected=selected.loc[selected.group.isin(size.index[size>=mincells])].copy()
 selected['node_id']=pd.Categorical(selected.group,categories=sorted(selected.group.unique())).codes
 obs=selected.groupby('node_id').agg(identity=('published_cell_type','first'),spatial_x=('spatial_x','mean'),spatial_y=('spatial_y','mean'),n_cells=('cell_name','size'))
 aggregation=sparse.csr_matrix((np.ones(len(selected)),(selected.node_id,np.arange(len(selected)))),shape=(len(obs),len(selected)))
 counts=(aggregation@sparse.csr_matrix(raw.X)[selected.index]).toarray()
 return counts,obs,selected

def candidate(c,obs,knn,theta,pcs,spatial):
 mu=np.maximum(c.sum(1),1)[:,None]*(c.sum(0)/max(c.sum(),1))[None,:]
 residual=np.clip((c-mu)/np.sqrt(np.maximum(mu+mu*mu/theta,1e-8)),-np.sqrt(len(c)),np.sqrt(len(c)))
 pc=PCA(min(pcs,len(c)-1,c.shape[1]),random_state=42).fit_transform(residual)
 ex=squareform(pdist(pc));same=obs.identity.to_numpy()[:,None]==obs.identity.to_numpy()[None,:]
 maskdist=ex.copy();maskdist[~same]=np.inf
 nn=np.argsort(maskdist,axis=1)[:,1:knn+1];assert np.isfinite(np.take_along_axis(maskdist,nn,axis=1)).all()
 mask=np.zeros(ex.shape,bool);mask[np.arange(len(c))[:,None],nn]=True
 u,v=np.where(np.triu(mask&mask.T&same,1));sigma=np.maximum(np.take_along_axis(maskdist,nn[:,-1:],axis=1).ravel(),1e-8)
 xy=obs[['spatial_x','spatial_y']].to_numpy();sp=np.linalg.norm(xy[u]-xy[v],axis=1)
 edge=pd.DataFrame({'source':u,'target':v,'weight':ex[u,v]/np.sqrt(sigma[u]*sigma[v])+spatial*sp/(sp+350)})
 g=nx.from_pandas_edgelist(edge,'source','target',edge_attr='weight');g.add_nodes_from(range(len(c)))
 return g,edge

def run():
 OUT.mkdir(exist_ok=True,parents=True);pp=OUT/'PROTOCOL.json'
 if pp.exists():assert json.loads(pp.read_text())==json.loads(json.dumps(PROTOCOL))
 else:pp.write_text(json.dumps(PROTOCOL,indent=2))
 raw=ad.read_h5ad(ROOT/'outputs/NicheForest_paper_frozen_candidate/P6_frozen_breast/relation_input/event/synthetic.h5ad')
 cells=pd.read_csv(ROOT/'outputs/Manuscript_method_biology_alignment_20261022/RAW_CELLS_WITH_PUBLISHED_ANNOTATIONS.csv',dtype={'cell_name':str})
 assert np.array_equal(raw.obs_names.astype(str).str.replace('CELL_','',regex=False),cells.cell_name)
 roots=pd.read_csv(ROOT/'outputs/Root_region_state_forest_v5_20261023/CANONICAL_ROOTS.csv')
 reference={};rows=[];audits=[];seedrows=[]
 for change in VARIANTS:
  config={'tile':150,'offset':0,'mincells':3,'knn':30,'theta':100,'pcs':15,'spatial':.1,'radius':150,**change}
  label=config['label'];c,obs,mapping=make_units(raw,cells,config['tile'],config['offset'],config['mincells'])
  g,edge=candidate(c,obs,config['knn'],config['theta'],config['pcs'],config['spatial'])
  fits,seeds=root_graphs(g,obs,roots,config['radius']);seeds['variant']=label;seedrows.extend(seeds.to_dict('records'))
  all_units=set();n_edges=0
  for key in [(r,t) for r in ['R0','R1','R2'] for t in sorted(obs.identity.unique())]:
   if key not in fits:
    rows.append({'variant':label,'root_id':key[0],'identity':key[1],'abstained':True});continue
   item=hitting_tree(g,fits[key],.97);all_units.update(item['nodes']);n_edges+=item['tree'].number_of_edges()
   assert set(item['tree'])==set(item['nodes'])
   assert all(g.has_edge(u,v) and item['distance'][v]>item['distance'][u] for u,v in item['tree'].edges())
   assert {n for n in item['tree'] if item['tree'].in_degree(n)==0}==item['seeds']
   sel=mapping.loc[mapping.node_id.isin(item['nodes'])]
   tau=sel.node_id.map(item['distance']);series=pd.Series(tau.to_numpy(),index=sel.cell_name)
   if label=='primary':reference[key]=series
   original=reference[key];common=series.index.intersection(original.index);union=series.index.union(original.index)
   rows.append({'variant':label,'root_id':key[0],'identity':key[1],'abstained':False,'n_units':len(item['nodes']),
       'cell_support_jaccard':len(common)/len(union),'common_cells':len(common),
       'cell_order_spearman':spearmanr(series.loc[common],original.loc[common]).statistic if len(common)>20 else np.nan})
  audits.append({'variant':label,'n_units':len(obs),'n_T_cells':len(mapping),'retained_unique_units':len(all_units),'n_fine_edges_across_supports':n_edges,'forest_candidate_seed_order_checks':True})
  print(label,'completed',flush=True)
 pd.DataFrame(rows).to_csv(OUT/'ALL_SENSITIVITY_RESULTS.csv',index=False)
 pd.DataFrame(audits).to_csv(OUT/'STRUCTURAL_AUDIT.csv',index=False)
 pd.DataFrame(seedrows).to_csv(OUT/'ALL_ROOT_SEED_AUDITS.csv',index=False)
 pd.DataFrame([{'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in [ROOT/'data/选择的root/selected_roots_breast.csv',Path(__file__)]]).to_csv(OUT/'INPUT_CODE_HASHES.csv',index=False)
 print(pd.DataFrame(rows).groupby('variant')[['cell_support_jaccard','cell_order_spearman']].median().to_string(),flush=True)

if __name__=='__main__':run()
