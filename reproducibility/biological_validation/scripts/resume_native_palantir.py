import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='2'
os.environ['NUMBA_DISABLE_JIT']='0'
from pathlib import Path
import sys,time,json,traceback
O=Path(__file__).resolve().parents[1];os.environ['NUMBA_CACHE_DIR']=str(O/'reproducibility/numba_cache')
import numpy as np,pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import connected_components
def main():
 c,cond=sys.argv[1:3];dest=O/'controlled_fits'/c/cond;start=time.monotonic();order=pd.read_csv(dest/'state_pseudotime.csv');ids=order.state_id.to_numpy();root=int(np.flatnonzero(order.is_source).item());pc=np.load(dest/'shared_PCA15.npy');status=pd.read_csv(dest/'status.csv')
 try:
  import palantir as pl
  print('Native Palantir compiled kernel begin',flush=True);kernel=pl.utils.compute_kernel(pd.DataFrame(pc,index=ids.astype(str)),knn=30,alpha=0,backend='scanpy');sparse.save_npz(dest/'Palantir_candidates.npz',kernel);print('Native kernel exported',flush=True);_,lab=connected_components(kernel,directed=False);use=np.flatnonzero(lab==lab[root]);dm=pl.utils.diffusion_maps_from_kernel(kernel[use][:,use],n_components=10,seed=202610440);dm['EigenVectors'].index=ids[use].astype(str);ms=pl.utils.determine_multiscale_space(dm);p=pl.core.run_palantir(ms,early_cell=str(ids[root]),num_waypoints=min(500,len(use)),knn=30,n_jobs=1,seed=202610440,use_early_cell_as_start=True);tau=p.pseudotime.reindex(ids[use].astype(str)).to_numpy(float);order['Palantir']=np.nan;order.loc[use,'Palantir']=tau;p.branch_probs.to_csv(dest/'Palantir_fate_probabilities.csv');success=True;detail=f'{np.isfinite(tau).sum()} finite; native scanpy backend, JIT acceleration only'
 except Exception:success=False;detail=traceback.format_exc();print(detail,flush=True)
 order.to_csv(dest/'state_pseudotime.csv',index=False);status=pd.concat([status,pd.DataFrame([dict(cohort=c,condition=cond,method='Palantir',stage='ranking',status='COMPLETE' if success else 'FAILED',details=detail,seconds=time.monotonic()-start,preprocessing_seconds_shared=status.preprocessing_seconds_shared.iloc[0])])],ignore_index=True);status.to_csv(dest/'status.csv',index=False);lock=json.loads((O/'reproducibility/CONTROLLED_PROTOCOL_LOCK.json').read_text());(dest/'COMPLETE.json').write_text(json.dumps(dict(cohort=c,condition=cond,n_offered=len(ids),protocol_sha256=lock['protocol_sha256'],root_state_id=int(ids[root]),palantir_native_acceleration_only=True),indent=2));print('Palantir resume status',success,flush=True)
if __name__=='__main__':main()
