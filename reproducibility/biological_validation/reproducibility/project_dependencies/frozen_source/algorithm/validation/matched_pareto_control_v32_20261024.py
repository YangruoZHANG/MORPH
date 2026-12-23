"""Same observed-cell, supplied-root controls for the three native methods."""
import os,sys,json,hashlib
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='2'
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
for p in ['algorithm/experimental','algorithm/experimental/final_tree_method_development']:sys.path.insert(0,str(ROOT/p))
import numpy as np
import pandas as pd
import anndata as ad
from scipy import sparse
from scipy.sparse.csgraph import dijkstra
from cell_resolved_multipath_v14_20261023 import candidate,constructors
from pareto_local_state_v32_20261024 import reconstruct
import branch_program_estimator_v9 as B
BASE=ROOT/'outputs/NicheForest_current_research_freeze_20261024'
OUT=ROOT/'outputs/Pareto_local_state_v32_20261024/matched_native_controls'

def main():
    OUT.mkdir(parents=True,exist_ok=True);rows=[]
    obs=pd.read_csv(BASE/'data/MODEL_CELL_INPUT.csv');raw=ad.read_h5ad(BASE/'data/BREAST_ORIGINAL_COUNTS.h5ad');x=sparse.csr_matrix(raw.X)
    for seed in [202610440,202610441,202610442]:
        for rid,identity in [('R0','Stromal'),('R1','B_cell'),('R2','Malignant_epithelial')]:
            prefix=BASE/'native_inputs';folder=prefix/'R0_stromal_secondary'/str(seed)/rid if rid=='R0' else prefix/str(seed)/rid
            dest=OUT/str(seed)/rid;dest.mkdir(exist_ok=True,parents=True)
            if (dest/'AUDIT.json').exists():rows.append(json.loads((dest/'AUDIT.json').read_text()));continue
            a=ad.read_h5ad(folder/'EXACT_SHARED_INPUT_AND_NATIVE_RESULTS.h5ad');ids=a.obs.node_id.to_numpy(int);counts=a.X.toarray() if sparse.issparse(a.X) else np.asarray(a.X)
            np.testing.assert_array_equal(counts,x[obs.iloc[ids].raw_row.to_numpy(int)].toarray())
            assert np.array_equal(a.obs_names.astype(str),obs.iloc[ids].cell_name.astype(str))
            xy=a.obsm['spatial'];np.testing.assert_allclose(xy,obs.iloc[ids][['spatial_x','spatial_y']].to_numpy(),rtol=0,atol=1e-12)
            g,pc=candidate(counts,xy,np.repeat(identity,len(ids)));iroot=int(a.uns['iroot']);valid=np.flatnonzero(np.isfinite(dijkstra(g,directed=False,indices=iroot)))
            f=constructors(g,{'nodes':valid,'seeds':np.array([iroot])});keep=f['nodes'];labels,_=B.stable_hvg_kmeans(counts,list(map(int,keep)),complexity_penalty=.1);program=np.array([labels[int(i)] for i in keep])
            new,audit=reconstruct(g[keep][:,keep],f['h'],f['parent_local'],ids[keep],program,xy[keep],counts[keep])
            pd.DataFrame({'node_id':ids[keep],'cell_name':a.obs_names[keep],'pseudotime':f['tau'],'program':program,'is_supplied_seed':keep==iroot}).to_csv(dest/'MATCHED_NICHEFOREST_NODES.csv',index=False)
            pd.DataFrame([{'source':int(ids[keep[u]]),'target':int(ids[keep[v]])} for v,u in enumerate(new) if u>=0]).to_csv(dest/'MATCHED_NICHEFOREST_EDGES.csv',index=False)
            audit.update({'root_id':rid,'identity':identity,'repeat_seed':seed,'n_shared_cells':len(ids),'n_retained_control_cells':len(keep),'same_exact_original_counts_ids_coordinates':True,'same_supplied_seed':str(a.obs_names[iroot]),'native_input_sha256':hashlib.sha256((folder/'EXACT_SHARED_INPUT_AND_NATIVE_RESULTS.h5ad').read_bytes()).hexdigest(),'scope':'Matched qualitative supplied-root control. No exclusive clinical-stage rule for our control. Not autonomous root discovery or full-data superiority.'})
            (dest/'AUDIT.json').write_text(json.dumps(audit,indent=2));rows.append(audit);print(seed,rid,'matched control complete',flush=True)
    pd.DataFrame(rows).to_csv(OUT/'EXACT_SHARED_INPUT_AUDIT.csv',index=False)

if __name__=='__main__':main()
