"""Spatial realization with a soft order-step cost, not an arbitrary tau cap.

The rejected v18 hard delta=.15 erased almost every source-neighborhood edge.
Normalized potential distance has no universal physical step unit, especially
across an absorbing source boundary. Keep strict order and penalize jumps,
but do not claim a particular normalized jump is biologically impossible.
"""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='2'
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
ROOT=Path(__file__).resolve().parents[2];BASE=ROOT/'outputs/NicheForest_current_research_freeze_20261024'
OUT=BASE/'forest/spatial_realization_soft'
PROTOCOL={
 'role':'Separate source-reachable spatial realization, not global-forest replacement, cell migration, validated ancestry, or a causal interaction.',
 'motivation':'v18 hard normalized-time step .15 yielded zero routes for many identities. That numerical cap had no biological calibration. Its failed audit is retained. A soft step penalty is used here; source points, identities, stage constraints and strict frozen order remain unchanged.',
 'candidate':'Same-root/identity real cells, directed15 physical nearest neighbors within150um. Parent tau <child tau. Clinical prior parentstage<=childstage only for malignant epithelial.',
 'cost':'spatial_length/75 + gamma*(delta_tau/.10)^2, gamma=.5. Exact minimum source-to-node path on the ordered local DAG, no fixed tau-jump cap.',
 'source':'Exact original declared source-cell set and fixed spatial root point, no source reselection or added remote source.',
 'primary':'radius150um gamma.5; report all radius100/200 and gamma.25/1 sensitivities, no visual root-separation selection.',
 'scope':'Keep unreachable cells in the global state model but explicitly outside local realization. Export both graphs, coverage and state span. No program p value is transferred from the global model to this selected local subset.',
 'display':'Actual local edges, not a spline, drawing shortcut or fictitious cells.'}

def realize(nodes,radius=150,gamma=.5):
 ids=nodes.node_id.to_numpy(int);xy=nodes[['spatial_x','spatial_y']].to_numpy();tau=nodes.pseudotime.to_numpy(float);n=len(nodes)
 source=nodes.is_source_cell.astype(str).str.lower().eq('true').to_numpy();d,nn=cKDTree(xy).query(xy,k=min(16,n),distance_upper_bound=radius)
 stage=nodes.published_cell_type.map({'DCIS_1':0,'DCIS_2':0,'Invasive_Tumor':1,'Prolif_Invasive_Tumor':1}).fillna(0).to_numpy()
 dist=np.full(n,np.inf);dist[source]=0;parent=np.full(n,-1,int);length=np.zeros(n);candidates=0
 for v in np.argsort(tau,kind='stable'):
  good=nn[v]<n;u=nn[v][good];physical=d[v][good];delta=tau[v]-tau[u]
  good=(delta>1e-12)&(stage[u]<=stage[v]);u=u[good];physical=physical[good];delta=delta[good];candidates+=len(u)
  if source[v] or not len(u):continue
  values=dist[u]+physical/75+gamma*(delta/.10)**2;good=np.isfinite(values)
  if not good.any():continue
  u=u[good];values=values[good];physical=physical[good];j=np.lexsort((ids[u],values))[0]
  parent[v]=u[j];dist[v]=values[j];length[v]=physical[j]
 keep=np.isfinite(dist);nonseed=np.flatnonzero(parent>=0)
 assert np.all((parent[keep]<0)==source[keep]);assert np.all(tau[nonseed]>tau[parent[nonseed]])
 assert np.all(length[nonseed]<=radius+1e-8)
 return {'ids':ids,'reachable':keep,'parent_local':parent,'distance':dist,'length':length,'candidate_n':candidates}

def run():
 OUT.mkdir(exist_ok=True,parents=True);p=OUT/'PROTOCOL.json'
 if p.exists():assert json.loads(p.read_text())==PROTOCOL
 else:p.write_text(json.dumps(PROTOCOL,indent=2))
 allnodes=pd.read_csv(BASE/'forest/FINAL_NODE_ASSIGNMENTS.csv',dtype={'cell_name':str});allnodes=allnodes.sort_values(['root_id','identity','node_id'])
 original=pd.read_csv(BASE/'forest/FINAL_DIRECTED_EDGES.csv');frames=[];edges=[];audit=[];sensitivity=[]
 for (rid,identity),frame in allnodes.groupby(['root_id','identity'],sort=True):
  frame=frame.reset_index(drop=True);fit=realize(frame);ids=fit['ids'];parent=fit['parent_local'];keep=fit['reachable'];tau=frame.pseudotime.to_numpy()
  node=frame.loc[keep].copy();node['local_path_cost']=fit['distance'][keep];frames.append(node)
  own=[]
  for v,p in enumerate(parent):
   if p>=0:own.append({'root_id':rid,'identity':identity,'source':int(ids[p]),'target':int(ids[v]),'spatial_length_um':float(fit['length'][v]),'delta_tau':float(tau[v]-tau[p]),'edge_role':'local spatial realization'})
  edges.extend(own);old=set(map(tuple,original.loc[original.root_id.eq(rid)&original.identity.eq(identity),['source','target']].to_numpy(int)))
  audit.append({'root_id':rid,'identity':identity,'global_n':len(frame),'source_n':int(frame.is_source_cell.astype(str).str.lower().eq('true').sum()),'locally_reachable_n':int(keep.sum()),'local_fraction':float(keep.mean()),
   'local_edges':len(own),'new_local_edges_not_global_state_edges':int(sum((e['source'],e['target']) not in old for e in own)),
   'maximum_locally_reachable_tau':float(tau[keep].max()),'median_local_edge_um':float(np.median(fit['length'][parent>=0])) if (parent>=0).any() else None,'maximum_local_edge_um':float(fit['length'].max())})
  for radius,gamma in [(100,.5),(200,.5),(150,.25),(150,1.)]:
   other=realize(frame,radius,gamma);a=keep;b=other['reachable'];sensitivity.append({'root_id':rid,'identity':identity,'radius':radius,'gamma':gamma,'n_local':int(b.sum()),'jaccard_to_primary':float((a&b).sum()/max((a|b).sum(),1)),'maximum_local_tau':float(tau[b].max())})
  print(audit[-1],flush=True)
 pd.concat(frames,ignore_index=True).to_csv(OUT/'LOCAL_ROUTE_NODES.csv',index=False);pd.DataFrame(edges).to_csv(OUT/'LOCAL_ROUTE_EDGES.csv',index=False)
 pd.DataFrame(audit).to_csv(OUT/'LOCAL_REALIZATION_AUDIT.csv',index=False);pd.DataFrame(sensitivity).to_csv(OUT/'LOCAL_REALIZATION_SENSITIVITY.csv',index=False)

if __name__=='__main__':run()
