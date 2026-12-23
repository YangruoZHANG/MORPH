"""Actual parent rewiring audit, with identical nodes, sources and potentials."""
import os,sys,json,argparse
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'algorithm/experimental'))
import numpy as np
import pandas as pd
from scipy import sparse
from rooted_conductance_gradient_forest_v67_20261025 import gradient_parents
BASE=ROOT/'outputs/Regional_source_ensemble_states_v63_20261025'
OUT=ROOT/'outputs/Rooted_gradient_state_forests_v67_20261025'

def path_geometry(ids,parent,xy,tau):
 hops=np.zeros(len(ids));length=np.zeros(len(ids));root=np.full(len(ids),-1,int)
 for v in np.argsort(tau,kind='stable'):
  p=parent[v]
  if p<0:root[v]=v;continue
  hops[v]=hops[p]+1;length[v]=length[p]+np.linalg.norm(xy[ids[v]]-xy[ids[p]]);root[v]=root[p]
 chord=np.linalg.norm(xy[ids]-xy[ids[root]],axis=1);ratio=np.full(len(ids),np.nan);np.divide(length,chord,out=ratio,where=chord>1e-9);return {'median_hops':float(np.median(hops)),'median_root_path_tortuosity':float(np.nanmedian(ratio)),'maximum_hops':float(hops.max())}

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--mode',default='ensemble');args=ap.parse_args();src=BASE/args.mode;dest=OUT/args.mode;dest.mkdir(parents=True,exist_ok=True);units=pd.read_csv(src/'EXACT_STATE_UNITS.csv');xy=units[['spatial_x','spatial_y']].to_numpy();rows=[]
 for view in ['WholeCell','Nuclear']:
  g=sparse.load_npz(src/view/'FULL_CANDIDATE_COSTS.npz')
  for file in (src/view).glob('*/FULL_STATE_NODES.csv'):
   n=pd.read_csv(file);old=pd.read_csv(file.parent/'FULL_STATE_EDGES.csv');ids=n.node_id.to_numpy(int);f={'nodes':ids,'tau':n.pseudotime.to_numpy(float),'seeds':n.loc[n.is_source_state,'node_id'].to_numpy(int)};parent,flux=gradient_parents(g,f,stage=units.stage.to_numpy());free=np.flatnonzero(parent>=0);e=pd.DataFrame({'source':ids[parent[free]],'target':ids[free],'log_positive_conductance_gradient':flux[free]});where=dest/view/file.parent.name;where.mkdir(parents=True,exist_ok=True);n.to_csv(where/'EXACT_UNCHANGED_STATE_NODES.csv',index=False);e.to_csv(where/'GRADIENT_REWIRED_EDGES.csv',index=False);index=pd.Index(ids);original=np.full(len(ids),-1,int);original[index.get_indexer(old.target)]=index.get_indexer(old.source)
   rid,identity=file.parent.name.split('_',1)
   for method,p in [('MinimumCostUpstream',original),('ConductanceGradient',parent)]:
    pp=np.flatnonzero(p>=0);edge=np.linalg.norm(xy[ids[p[pp]]]-xy[ids[pp]],axis=1);r={'count_view':view,'root_id':rid,'identity':identity,'method':method,'n_same_units':len(ids),'n_same_sources':len(f['seeds']),'n_rewired_parent_edges':int(np.sum(parent!=original)),'fraction_rewired':float(np.mean(parent[free]!=original[free])),'median_actual_edge_length_um':float(np.median(edge)),**path_geometry(ids,p,xy,f['tau'])};rows.append(r)
 a=pd.DataFrame(rows);a.to_csv(dest/'ALL_EXACT_MATCHED_PARENT_AND_PATH_AUDITS.csv',index=False);(dest/'SCOPE_AND_INVARIANTS.json').write_text(json.dumps({'source_model':'Regional-state representation, all original observed raw member/source IDs unchanged.','criterion':'Maximum positive conductance times rootward potential difference; no new fitted parameter, candidate, edge interpolation, spatial shift or length target.','same_all_potentials_memberships_functional_orders':True,'functional_order_associations_can_be_referenced_but_do_not_validate_new_edges':True,'clinical_admissibility_preserved':True,'electrical_current_interpretation_only_symmetric_graphs':True,'publication_accepted':False,'main_paper_artifacts_overwritten':False},indent=2));print(a.groupby('method')[['fraction_rewired','median_hops','median_root_path_tortuosity','median_actual_edge_length_um']].mean().to_string())

if __name__=='__main__':main()
