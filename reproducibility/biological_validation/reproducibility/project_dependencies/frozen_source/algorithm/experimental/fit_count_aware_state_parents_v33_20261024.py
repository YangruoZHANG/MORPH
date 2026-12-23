"""Real-data fit for the normalization-only constructor revision."""
import os,sys,json,argparse
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='2'
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'algorithm/experimental'))
import numpy as np
import pandas as pd
import anndata as ad
from scipy import sparse
from sklearn import set_config
set_config(working_memory=64)
from count_aware_program_estimator_v33_20261024 import stable_hvg_kmeans
from program_consistent_parent_v29_20261024 import reconstruct
BASE=ROOT/'outputs/NicheForest_current_research_freeze_20261024'
OUT=ROOT/'outputs/Count_aware_program_revision_v33_20261024/real_data'

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--root',required=True);parser.add_argument('--identity',required=True);args=parser.parse_args()
    dest=OUT/f'{args.root}_{args.identity}';dest.mkdir(parents=True,exist_ok=True)
    if (dest/'AUDIT.json').exists():print('existing result retained');return
    obs=pd.read_csv(BASE/'data/MODEL_CELL_INPUT.csv');nodes=pd.read_csv(BASE/'forest/FINAL_NODE_ASSIGNMENTS.csv');frame=nodes.loc[nodes.root_id.eq(args.root)&nodes.identity.eq(args.identity)].copy();ids=frame.node_id.to_numpy(int)
    raw=ad.read_h5ad(BASE/'data/BREAST_ORIGINAL_COUNTS.h5ad');counts=sparse.csr_matrix(raw.X)[obs.iloc[ids].raw_row.to_numpy(int)].toarray()
    graph=sparse.load_npz(BASE/'forest/CANDIDATE_COSTS.npz');sub=graph[ids][:,ids].tocoo()
    if args.identity=='Malignant_epithelial':
        stage=frame.published_cell_type.map({'DCIS_1':0,'DCIS_2':0,'Invasive_Tumor':1,'Prolif_Invasive_Tumor':1}).to_numpy();keep=stage[sub.col]<=stage[sub.row];sub=sparse.csr_matrix((sub.data[keep],(sub.row[keep],sub.col[keep])),shape=sub.shape)
    else:sub=sub.tocsr()
    old=pd.read_csv(BASE/'forest/FINAL_DIRECTED_EDGES.csv');old=old.loc[old.root_id.eq(args.root)&old.identity.eq(args.identity)];index=pd.Index(ids);p=np.full(len(ids),-1,int);p[index.get_indexer(old.target)]=index.get_indexer(old.source)
    print('count-aware state learning',args.root,args.identity,len(ids),flush=True)
    labels,selection=stable_hvg_kmeans(counts,list(range(len(ids))),complexity_penalty=.1);program=np.array([labels[i] for i in range(len(ids))]);new,audit=reconstruct(sub,np.exp(-frame.potential_distance.to_numpy()),p,ids,program)
    frame['learned_expression_program']=program;frame.to_csv(dest/'NODE_ASSIGNMENTS.csv',index=False)
    pd.DataFrame([{'root_id':args.root,'identity':args.identity,'source':int(ids[u]),'target':int(ids[v]),'initial_source':int(ids[p[v]])} for v,u in enumerate(new) if u>=0]).to_csv(dest/'PARENT_EDGES.csv',index=False)
    pd.DataFrame(selection).to_csv(dest/'PROGRAM_SELECTION.csv',index=False)
    depth=counts.sum(1);record=pd.DataFrame({'program':program,'depth':depth,'pseudotime':frame.pseudotime.to_numpy(),'is_source':frame.is_source_cell.to_numpy()});record.groupby('program').agg(n_cells=('depth','size'),median_depth=('depth','median'),mean_pseudotime=('pseudotime','mean')).to_csv(dest/'STATE_DESCRIPTIVE_SUMMARY.csv')
    audit.update({'root_id':args.root,'identity':args.identity,'n_programs':len(np.unique(program)),'sources_and_order_unchanged':True,'no_heldout_or_truth_used':True,'final_accepted':False});(dest/'AUDIT.json').write_text(json.dumps(audit,indent=2));print(audit,flush=True)

if __name__=='__main__':main()
