"""Local spatial realization of frozen phenotypic order, a separate graph.

Expression-state adjacency is not physical motion. These routes are exact
observed-cell spatial edges, selected without moving, smoothing or inventing
cells. Disconnected/discordant states explicitly lack a local realization.
"""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='2'
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/NicheForest_current_research_freeze_20261024'
PROTOCOL={
 'role':'Spatial-realization layer only. The global count-aware multipath state forest, its pseudotime and whole-program statistics remain unchanged. A local route is not observed migration, ancestry or an accepted inter-cell causal effect.',
 'inputs':'Exact frozen original cell coordinates, known identities, clinical-stage admissibility and newly estimated multipath order. No root or cell coordinate can move.',
 'candidates':'Same-root/identity retained actual cells, directed15 nearest physical neighbors within150um; incoming parent must have strictly lower frozen pseudotime, delta<=.15. Malignant parent stage cannot exceed child stage.',
 'objective':'Minimum sum of spatial_length/75 + .5*(delta_tau/.10)^2 along source-to-cell paths in this ordered local DAG. Dynamic programming from the exact declared source cells. No artificial bridge.',
 'outputs':'Separate local route graph and reachability mask, not a relabeling of all global expression edges as spatial edges. No local route for an unreachable state. Report source coverage, state range and all rejected/unreachable counts.',
 'sensitivity':'radius100/150/200um; maximum delta_tau .10/.15/.25. Primary150/.15 fixed before inspecting these routes. No selection for a desired cancer process or visually distinct roots.',
 'display':'Representative actual paths within the primary local graph; all path nodes/edges and selection rule exported. No spline that changes evidence, no replacing source coordinates with a display hub.'}

def realize(nodes,radius=150,max_step=.15):
 ids=nodes.node_id.to_numpy(int);xy=nodes[['spatial_x','spatial_y']].to_numpy();tau=nodes.pseudotime.to_numpy(float)
 source=nodes.is_source_cell.astype(str).str.lower().eq('true').to_numpy();n=len(nodes)
 d,nn=cKDTree(xy).query(xy,k=min(16,n),distance_upper_bound=radius)
 clinical=nodes.published_cell_type.map({'DCIS_1':0,'DCIS_2':0,'Invasive_Tumor':1,'Prolif_Invasive_Tumor':1}).fillna(0).to_numpy()
 distance=np.full(n,np.inf);distance[source]=0;parent=np.full(n,-1,int);length=np.zeros(n);candidate_n=0
 for v in np.argsort(tau,kind='stable'):
  neighbors=nn[v];physical=d[v];valid=neighbors<n;neighbors=neighbors[valid];physical=physical[valid]
  delta=tau[v]-tau[neighbors]
  allowed=(delta>1e-12)&(delta<=max_step)&(clinical[neighbors]<=clinical[v])
  candidates=neighbors[allowed];physical=physical[allowed];delta=delta[allowed];candidate_n+=len(candidates)
  if source[v] or not len(candidates):continue
  cost=physical/75+.5*(delta/.10)**2;total=distance[candidates]+cost
  finite=np.isfinite(total)
  if not finite.any():continue
  candidates=candidates[finite];total=total[finite];physical=physical[finite]
  best=np.lexsort((ids[candidates],total))[0];parent[v]=candidates[best];distance[v]=total[best];length[v]=physical[best]
 reachable=np.isfinite(distance)
 assert np.all((parent[reachable]<0)==source[reachable])
 assert np.all(tau[np.flatnonzero(parent>=0)]>tau[parent[parent>=0]])
 assert np.all(length[parent>=0]<=radius+1e-8)
 return {'ids':ids,'reachable':reachable,'parent_local':parent,'distance':distance,'spatial_length':length,'candidate_edges':candidate_n}

def run():
 folder=OUT/'forest/spatial_realization';folder.mkdir(exist_ok=True,parents=True);p=folder/'PROTOCOL.json'
 if p.exists():assert json.loads(p.read_text())==PROTOCOL
 else:p.write_text(json.dumps(PROTOCOL,indent=2))
 allnodes=pd.read_csv(OUT/'forest/FINAL_NODE_ASSIGNMENTS.csv',dtype={'cell_name':str});audit=[];newnodes=[];newedges=[];sensitivity=[]
 globaledges=pd.read_csv(OUT/'forest/FINAL_DIRECTED_EDGES.csv')
 for (rid,identity),group in allnodes.groupby(['root_id','identity'],sort=True):
  group=group.sort_values('node_id').reset_index(drop=True);primary=realize(group);ids=primary['ids'];keep=primary['reachable'];parent=primary['parent_local'];tau=group.pseudotime.to_numpy()
  node=group.loc[keep].copy();node['local_path_cost']=primary['distance'][keep];newnodes.append(node)
  edges=[]
  for j,p in enumerate(parent):
   if p>=0:edges.append({'root_id':rid,'identity':identity,'source':int(ids[p]),'target':int(ids[j]),'spatial_length_um':float(primary['spatial_length'][j]),'delta_tau':float(tau[j]-tau[p]),'edge_role':'spatial realization, not migration evidence'})
  newedges.extend(edges);existing=set(map(tuple,globaledges.loc[globaledges.root_id.eq(rid)&globaledges.identity.eq(identity),['source','target']].to_numpy(int)))
  entry={'root_id':rid,'identity':identity,'n_global_states':len(group),'n_source_cells':int(group.is_source_cell.astype(str).str.lower().eq('true').sum()),
   'n_locally_reachable':int(keep.sum()),'local_reachability_fraction':float(keep.mean()),'n_local_edges':len(edges),'new_local_edges_not_global_expression_edges':int(sum((e['source'],e['target']) not in existing for e in edges)),
   'maximum_locally_reachable_tau':float(tau[keep].max()) if keep.any() else None,'maximum_spatial_edge_um':float(primary['spatial_length'].max()),'all_sources_fixed':True}
  audit.append(entry);print(entry,flush=True)
  for radius,step in [(100,.15),(200,.15),(150,.10),(150,.25)]:
   other=realize(group,radius,step);a=primary['reachable'];b=other['reachable']
   sensitivity.append({'root_id':rid,'identity':identity,'radius_um':radius,'max_tau_step':step,'reachable_n':int(b.sum()),'support_jaccard_to_primary':float((a&b).sum()/max((a|b).sum(),1)),'maximum_reachable_tau':float(tau[b].max()) if b.any() else None})
 pd.concat(newnodes,ignore_index=True).to_csv(folder/'LOCAL_ROUTE_NODES.csv',index=False)
 pd.DataFrame(newedges).to_csv(folder/'LOCAL_ROUTE_EDGES.csv',index=False)
 pd.DataFrame(audit).to_csv(folder/'LOCAL_REALIZATION_AUDIT.csv',index=False)
 pd.DataFrame(sensitivity).to_csv(folder/'LOCAL_REALIZATION_SENSITIVITY.csv',index=False)

if __name__=='__main__':run()
