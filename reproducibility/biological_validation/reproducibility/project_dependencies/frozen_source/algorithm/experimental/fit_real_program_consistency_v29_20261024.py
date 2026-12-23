"""Exact original raw-cell graph/order, uniformly state-consistent parents.

Memory-bounded exact silhouette computation; no model-selection subsampling.
Nothing here alters the frozen release or accepts a final model automatically.
"""
import os,sys,json,argparse,hashlib
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='2'
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
for p in ['algorithm/experimental','algorithm/experimental/final_tree_method_development']:sys.path.insert(0,str(ROOT/p))
from program_consistent_parent_v29_20261024 import reconstruct
import branch_program_estimator_v9 as B
import source_preserving_state_units_v22_20261024 as M
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn import set_config
set_config(working_memory=64)
OUT=ROOT/'outputs/Real_program_consistency_v29_20261024'

def main():
 p=argparse.ArgumentParser();p.add_argument('--root');p.add_argument('--identity');args=p.parse_args()
 OUT.mkdir(exist_ok=True,parents=True)
 (OUT/'PROTOCOL.json').write_text(json.dumps({'model':'Raw-cell count-aware state-consistent forest, locked v29','unchanged':'All original raw source/cell IDs, counts, graph, membership, clinical prior, potential and roots. No150um STATE edge cap.','programs':'Original stableHVGv9 estimator, complexity .1, all root-supported observed cells, exact silhouette with working_memory64MB (not subsampling). Clusters are expression programs, not automatically biological branches or new cell types.','parents':'Prefer existing higher-h same-program neighbors; at boundaries maximize upstream inter-program conductance and break ties by original cost/ID. All parent edges candidate-legal, no node pruning.','validation':'Separate untouched synthetic confirmation and molecule-holdout program-emission evidence required; old global-order gene tests only apply to exactly unchanged global h, not to new path/branch subsets.','status':'Not automatically final or publication-ready.'},indent=2))
 raw,obs,nodes,roots=M.load();counts=sparse.csr_matrix(raw.X)[obs.raw_row.to_numpy(int)].toarray().astype(float);graph=sparse.load_npz(M.BASE/'forest/CANDIDATE_COSTS.npz');edges=pd.read_csv(M.BASE/'forest/FINAL_DIRECTED_EDGES.csv')
 keys=list(nodes.groupby(['root_id','identity']).groups)
 if args.root:keys=[key for key in keys if key==(args.root,args.identity)]
 for rid,identity in keys:
  dest=OUT/f'{rid}_{identity}';dest.mkdir(exist_ok=True)
  if (dest/'CASE_AUDIT.json').exists():print('resume complete',rid,identity,flush=True);continue
  frame=nodes.loc[nodes.root_id.eq(rid)&nodes.identity.eq(identity)].copy();ids=frame.node_id.to_numpy(int);index=pd.Index(ids);sub=graph[ids][:,ids].tocoo()
  if identity=='Malignant_epithelial':
   stages=obs.published_cell_type.map({'DCIS_1':0,'DCIS_2':0,'Invasive_Tumor':1,'Prolif_Invasive_Tumor':1}).to_numpy();ok=stages[ids[sub.col]]<=stages[ids[sub.row]];sub=sparse.csr_matrix((sub.data[ok],(sub.row[ok],sub.col[ok])),shape=sub.shape)
  else:sub=sub.tocsr()
  own=edges.loc[edges.root_id.eq(rid)&edges.identity.eq(identity)];parent=np.full(len(ids),-1,int);parent[index.get_indexer(own.target)]=index.get_indexer(own.source);h=np.exp(-frame.potential_distance.to_numpy())
  print('full-cell program learning',rid,identity,len(ids),flush=True)
  labels,audit=B.stable_hvg_kmeans(counts,list(map(int,ids)),complexity_penalty=.1);program=np.array([labels[int(i)] for i in ids]);new,record=reconstruct(sub,h,parent,ids,program)
  frame['learned_expression_program']=program;frame.to_csv(dest/'NODE_ASSIGNMENTS.csv',index=False)
  result=pd.DataFrame([{'root_id':rid,'identity':identity,'source':int(ids[u]),'target':int(ids[v]),'initial_source':int(ids[parent[v]])} for v,u in enumerate(new) if u>=0]);result.to_csv(dest/'REWIRED_EDGES.csv',index=False);pd.DataFrame(audit).to_csv(dest/'PROGRAM_SELECTION_AUDIT.csv',index=False)
  np.testing.assert_array_equal(frame.pseudotime.to_numpy(),nodes.loc[nodes.root_id.eq(rid)&nodes.identity.eq(identity),'pseudotime'].to_numpy())
  record.update({'root_id':rid,'identity':identity,'n_sources':int((new<0).sum()),'n_edges':len(result),'global_gene_order_evidence_unchanged':True,'path_specific_enrichment_not_inherited':True,'final_accepted':False})
  (dest/'CASE_AUDIT.json').write_text(json.dumps(record,indent=2));print(record,flush=True)

if __name__=='__main__':main()
