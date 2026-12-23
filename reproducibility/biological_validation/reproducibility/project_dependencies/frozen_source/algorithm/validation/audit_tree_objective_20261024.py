"""Read-only source audit and isolated objective experiment. No figure exports."""
import os,sys,json,hashlib
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='2'
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
for p in ['algorithm/experimental','algorithm/visualization']:sys.path.insert(0,str(ROOT/p))
import draw_research_freeze_20261024 as F
import improve_trajectory_continuity_v20_20261024 as L
from root_conditioned_map_tree_20261024 import map_parents,route_statistics
import numpy as np
import pandas as pd
from scipy import sparse
OUT=ROOT/'outputs/Tree_root_cause_audit_20261024'

def summary(e,xy):
 ed=e[['source','target']].drop_duplicates().to_numpy(int)
 length=np.linalg.norm(xy[ed[:,1]]-xy[ed[:,0]],axis=1) if len(ed) else np.array([])
 return {'unique_edges':len(ed),'unique_nodes':len(np.unique(ed)),'edge_median_um':float(np.median(length)) if len(ed) else None,'edge_p90_um':float(np.quantile(length,.9)) if len(ed) else None,'fraction_edges_over150um':float(np.mean(length>150)) if len(ed) else None}

def main():
 OUT.mkdir(exist_ok=True,parents=True)
 protocol={'task':'Diagnose input/objective/display confounding before any new final result','fixed':'Counts, root anchors, identities, source sets, feature transform, candidate graph, alpha and pseudotime. No search over k/radius/desired shape.','experiment':'Single predeclared MAP source-conditioned path objective compared with original one-edge greedy objective; no smoothing or new edge.','not_a_final_result':True,'adoption':'Source consistency and algorithm invariants first; fresh prespecified supplied-root benchmark; identity/state held-out checks and matched comparisons required before manuscript adoption.'}
 (OUT/'PROTOCOL.json').write_text(json.dumps(protocol,indent=2))
 d=F.load();xy=d['model_xy'];records=[];route_records=[]
 protected=[F.OUT/'forest/FINAL_DIRECTED_EDGES.csv',F.OUT/'forest/FINAL_NODE_ASSIGNMENTS.csv',F.OUT/'data/CANONICAL_SPATIAL_ANCHORS.csv']
 hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in protected}
 global_matrix=sparse.load_npz(F.OUT/'forest/CANDIDATE_COSTS.npz')
 for rid,identity in F.CASES:
  frozen=d['nodes'].loc[d['nodes'].root_id.eq(rid)&d['nodes'].identity.eq(identity)].copy()
  local=pd.read_csv(L.OUT/f'{rid}_NODES.csv')
  records.append({'root_id':rid,'identity':identity,'method':'Frozen molecular full tree','input_cells':len(frozen),**summary(d['edges'].loc[d['edges'].root_id.eq(rid)&d['edges'].identity.eq(identity)],xy)})
  records.append({'root_id':rid,'identity':identity,'method':'Spatial candidate full tree','input_cells':len(local),**summary(pd.read_csv(L.OUT/f'{rid}_EDGES.csv'),xy)})
  for method in ['CellRank_DPT','PAGA_DPT','Palantir']:
   e,folder=F.native_edges(rid,method)
   native_input=pd.read_csv(folder/'EXACT_SHARED_CELLS_AND_SEED.csv',dtype={'cell_name':str})
   measured=d['obs'].loc[native_input.node_id,'cell_name'].to_numpy()
   assert np.array_equal(measured,native_input.cell_name),'Cell-ID mismatch in native inputs'
   records.append({'root_id':rid,'identity':identity,'method':method,'input_cells':len(native_input),'path_count':e.path_id.nunique() if len(e) else 0,'fraction_path_steps_decreasing_method_tau':float((e.delta_tau < -1e-8).mean()) if len(e) else None,**summary(e,xy)})
  for kind,frame,matrix in [('molecular',frozen,global_matrix),('spatial',local,sparse.load_npz(L.OUT/f'{rid}_CANDIDATES.npz'))]:
   ids=frame.node_id.to_numpy(int);index=pd.Index(ids)
   e=d['edges'].loc[d['edges'].root_id.eq(rid)&d['edges'].identity.eq(identity)] if kind=='molecular' else pd.read_csv(L.OUT/f'{rid}_EDGES.csv')
   seeds=frame.loc[frame.is_source_cell.astype(str).str.lower().eq('true'),'node_id'].to_numpy(int);si=index.get_indexer(seeds)
   backward=matrix[ids][:,ids].tocsr()
   if identity=='Malignant_epithelial':
    stage=d['obs'].published_cell_type.map({'DCIS_1':0,'DCIS_2':0,'Invasive_Tumor':1,'Prolif_Invasive_Tumor':1}).to_numpy();coo=backward.tocoo();keep=stage[ids[coo.col]]<=stage[ids[coo.row]]
    backward=sparse.csr_matrix((coo.data[keep],(coo.row[keep],coo.col[keep])),shape=backward.shape)
   if kind=='molecular':h=np.exp(-frame.potential_distance.to_numpy())
   else:
    fit=L.fit_cohort(matrix,d['obs'],frame);assert np.array_equal(fit['nodes'],ids)
    h=fit['h']
   parent=np.full(len(ids),-1,int);parent[index.get_indexer(e.target)]=index.get_indexer(e.source)
   new,score=map_parents(backward,h,ids,si)
   for name,p in [('one_edge_greedy',parent),('conditioned_path_MAP',new)]:
    stats=route_statistics(p,xy[ids]);free=p>=0
    route_records.append({'root_id':rid,'identity':identity,'graph':kind,'objective':name,'n_cells':len(ids),'n_sources':len(si),'changed_parents_vs_original':int(np.sum(p!=parent)),'median_hops':float(np.median(stats['hops'][free])),'median_path_walk_um':float(np.median(stats['walk_um'][free])),'median_path_tortuosity':float(np.nanmedian(stats['tortuosity'][free])),'p90_path_tortuosity':float(np.nanquantile(stats['tortuosity'][free],.9)),'p90_path_walk_um':float(np.quantile(stats['walk_um'][free],.9))})
   pd.DataFrame({'node_id':ids,'original_parent_node':np.where(parent>=0,ids[np.maximum(parent,0)],-1),'MAP_parent_node':np.where(new>=0,ids[np.maximum(new,0)],-1),'MAP_negative_log_path_probability':score}).to_csv(OUT/f'{rid}_{kind}_OBJECTIVE_COMPARISON.csv',index=False)
  print('Audited',rid,flush=True)
 pd.DataFrame(records).to_csv(OUT/'INPUT_AND_EDGE_AUDIT.csv',index=False)
 pd.DataFrame(route_records).to_csv(OUT/'ALL_ROUTE_OBJECTIVE_AUDIT.csv',index=False)
 assert hashes=={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in protected}
 (OUT/'PROTECTED_SOURCE_SHA256.json').write_text(json.dumps(hashes,indent=2))
 print(pd.DataFrame(records).to_string(index=False),flush=True)
 print(pd.DataFrame(route_records).to_string(index=False),flush=True)

if __name__=='__main__':main()
