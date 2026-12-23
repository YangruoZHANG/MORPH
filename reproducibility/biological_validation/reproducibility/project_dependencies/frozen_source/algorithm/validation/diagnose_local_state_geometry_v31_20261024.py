import os,sys,json
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='2'
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'algorithm/experimental'))
import numpy as np
import pandas as pd
from scipy import sparse
from local_state_geometry_v31_20261024 import reconstruct
BASE=ROOT/'outputs/NicheForest_current_research_freeze_20261024'
OUT=ROOT/'outputs/Local_state_geometry_v31_20261024'
V29=ROOT/'outputs/Real_program_consistency_v29_20261024'

def main():
    OUT.mkdir(exist_ok=True);g=sparse.load_npz(BASE/'forest/CANDIDATE_COSTS.npz');old=pd.read_csv(BASE/'forest/FINAL_DIRECTED_EDGES.csv');obs=pd.read_csv(BASE/'data/MODEL_CELL_INPUT.csv')
    for rid,identity in [('R0','Stromal'),('R1','B_cell'),('R2','Malignant_epithelial')]:
        frame=pd.read_csv(V29/f'{rid}_{identity}/NODE_ASSIGNMENTS.csv');ids=frame.node_id.to_numpy(int);index=pd.Index(ids);sub=g[ids][:,ids].tocoo()
        if identity=='Malignant_epithelial':
            stage=obs.published_cell_type.map({'DCIS_1':0,'DCIS_2':0,'Invasive_Tumor':1,'Prolif_Invasive_Tumor':1}).to_numpy();ok=stage[ids[sub.col]]<=stage[ids[sub.row]];sub=sparse.csr_matrix((sub.data[ok],(sub.row[ok],sub.col[ok])),shape=sub.shape)
        else:sub=sub.tocsr()
        e=old.loc[old.root_id.eq(rid)&old.identity.eq(identity)];p=np.full(len(ids),-1,int);p[index.get_indexer(e.target)]=index.get_indexer(e.source)
        xy=frame[['spatial_x','spatial_y']].to_numpy();program=frame.learned_expression_program.to_numpy();h=np.exp(-frame.potential_distance.to_numpy())
        new,a=reconstruct(sub,h,p,ids,program,xy,stage=stage[ids] if identity=='Malignant_epithelial' else None)
        dest=OUT/f'{rid}_{identity}';dest.mkdir(exist_ok=True)
        frame.to_csv(dest/'NODE_ASSIGNMENTS.csv',index=False)
        pd.DataFrame([{'root_id':rid,'identity':identity,'source':int(ids[u]),'target':int(ids[v]),'initial_source':int(ids[p[v]])} for v,u in enumerate(new) if u>=0]).to_csv(dest/'REWIRED_EDGES.csv',index=False)
        free=np.flatnonzero(new>=0);dist=np.linalg.norm(xy[new[free]]-xy[free],axis=1)
        a.update({'root_id':rid,'identity':identity,'actual_after_stage_mean_um':float(dist.mean()),'actual_after_stage_p95_um':float(np.quantile(dist,.95)),'n_sources':int((new<0).sum()),'n_edges':len(free)})
        (dest/'CASE_AUDIT.json').write_text(json.dumps(a,indent=2));print(rid,identity,json.dumps(a),flush=True)

if __name__=='__main__':main()
