import os,sys,json
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='2'
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'algorithm/experimental'))
import numpy as np
import pandas as pd
from scipy import sparse
from spatial_program_parent_v30_20261024 import reconstruct
BASE=ROOT/'outputs/NicheForest_current_research_freeze_20261024'
V29=ROOT/'outputs/Real_program_consistency_v29_20261024'
OUT=ROOT/'outputs/Spatial_program_consistency_v30_20261024'
LOCAL_STATE=os.environ.get('NICHEFOREST_LOCAL_STATE')=='1'
PARETO=os.environ.get('NICHEFOREST_LOCAL_STATE')=='pareto'
if LOCAL_STATE:
    from local_state_geometry_v31_20261024 import reconstruct
    OUT=ROOT/'outputs/Local_state_geometry_v31_20261024'
if PARETO:
    from pareto_local_state_v32_20261024 import reconstruct
    OUT=ROOT/'outputs/Pareto_local_state_v32_20261024'

def main():
    OUT.mkdir(exist_ok=True);graph=sparse.load_npz(BASE/'forest/CANDIDATE_COSTS.npz')
    original=pd.read_csv(BASE/'forest/FINAL_DIRECTED_EDGES.csv');allnodes=pd.read_csv(BASE/'forest/FINAL_NODE_ASSIGNMENTS.csv');obs=pd.read_csv(BASE/'data/MODEL_CELL_INPUT.csv')
    if PARETO:
        import anndata as ad
        raw=ad.read_h5ad(BASE/'data/BREAST_ORIGINAL_COUNTS.h5ad');counts=sparse.csr_matrix(raw.X)[obs.raw_row.to_numpy(int)].toarray()
    for (rid,identity),frame in allnodes.groupby(['root_id','identity']):
        dest=OUT/f'{rid}_{identity}';dest.mkdir(exist_ok=True)
        if (dest/'CASE_AUDIT.json').exists():continue
        trained=pd.read_csv(V29/f'{rid}_{identity}/NODE_ASSIGNMENTS.csv');ids=frame.node_id.to_numpy(int);index=pd.Index(ids)
        sub=graph[ids][:,ids].tocoo()
        if identity=='Malignant_epithelial':
            stage=obs.published_cell_type.map({'DCIS_1':0,'DCIS_2':0,'Invasive_Tumor':1,'Prolif_Invasive_Tumor':1}).to_numpy();keep=stage[ids[sub.col]]<=stage[ids[sub.row]];sub=sparse.csr_matrix((sub.data[keep],(sub.row[keep],sub.col[keep])),shape=sub.shape)
        else:sub=sub.tocsr()
        e=original.loc[original.root_id.eq(rid)&original.identity.eq(identity)];p=np.full(len(ids),-1,int);p[index.get_indexer(e.target)]=index.get_indexer(e.source)
        args=(sub,np.exp(-frame.potential_distance.to_numpy()),p,ids,trained.learned_expression_program.to_numpy(),frame[['spatial_x','spatial_y']].to_numpy())
        if PARETO:new,audit=reconstruct(*args,counts[ids],stage=stage[ids] if identity=='Malignant_epithelial' else None)
        else:new,audit=reconstruct(*args,stage=stage[ids] if identity=='Malignant_epithelial' else None) if LOCAL_STATE else reconstruct(*args)
        trained.to_csv(dest/'NODE_ASSIGNMENTS.csv',index=False)
        pd.DataFrame([{'root_id':rid,'identity':identity,'source':int(ids[u]),'target':int(ids[v]),'initial_source':int(ids[p[v]])} for v,u in enumerate(new) if u>=0]).to_csv(dest/'REWIRED_EDGES.csv',index=False)
        audit.update({'root_id':rid,'identity':identity,'n_sources':int((new<0).sum()),'n_edges':int((new>=0).sum()),'global_gene_order_evidence_unchanged':True,'path_specific_enrichment_not_inherited':True,'final_accepted':False})
        (dest/'CASE_AUDIT.json').write_text(json.dumps(audit,indent=2));print(rid,identity,audit['projected_edge_length_mean_before_v29'],audit.get('projected_edge_length_mean_v32',audit.get('projected_edge_length_mean_v30')),flush=True)

if __name__=='__main__':main()
