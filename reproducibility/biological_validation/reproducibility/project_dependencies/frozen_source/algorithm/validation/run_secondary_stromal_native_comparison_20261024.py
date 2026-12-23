"""Same native protocol for an explicitly evidence-selected stromal example.

This is a secondary illustration, not an independent performance selection.
"""
import os
os.environ['NUMBA_DISABLE_JIT']='1'
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='2'
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
import anndata as ad
from scipy.sparse.csgraph import dijkstra
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'algorithm/experimental'))
from cell_resolved_multipath_v14_20261023 import candidate,constructors
from run_native_regional_comparison_20261024 import fit
OUT=ROOT/'outputs/Native_regional_comparison_20261024/R0_stromal_secondary'

def run():
 OUT.mkdir(exist_ok=True,parents=True)
 (OUT/'PROTOCOL.json').write_text(json.dumps({'scope':'Secondary example selected for a supported stromal-remodelling association, not a new accuracy endpoint or an independently selected method-win example.',
  'inputs':'All source cells plus1200 others, same seeded real-cell sample and exact actual source for every method; same native functions as original registered shared-input experiment.',
  'repeat_seeds':[202610440,202610441,202610442],'root':'Unchanged supplied C13 region point; Stromal is a separate resident-cell subgraph, not a descendant of the original T-like node.'},indent=2))
 full=ad.read_h5ad(ROOT/'outputs/Niche_conditioned_identity_forests_v15_20261023/EXACT_ALL_IDENTITY_COUNTS.h5ad',backed='r')
 obs=pd.read_csv(ROOT/'outputs/Niche_conditioned_identity_forests_v15_20261023/EXACT_CELL_INPUT.csv').set_index('node_id')
 roots=pd.read_csv(ROOT/'outputs/Niche_conditioned_identity_forests_v15_20261023/IMMUTABLE_SPATIAL_ROOTS.csv').set_index('root_id')
 population=pd.read_csv(ROOT/'outputs/Niche_conditioned_identity_forests_v15_20261023/R0_Stromal_NODES.csv')
 source=population.loc[population.is_region_seed.astype(str).str.lower().eq('true'),'node_id'].to_numpy(int);others=np.setdiff1d(population.node_id,source)
 statuses=[]
 for seed in [202610440,202610441,202610442]:
  selected=np.sort(np.r_[source,np.random.default_rng(seed).choice(others,1200,replace=False)])
  xy=obs.loc[selected,['spatial_x','spatial_y']].to_numpy();origin=roots.loc['R0',['x','y']].to_numpy(float)
  actual=int(source[np.argmin(np.linalg.norm(obs.loc[source,['spatial_x','spatial_y']].to_numpy()-origin,axis=1))]);iroot=pd.Index(selected).get_loc(actual)
  a=full[selected].to_memory();a.obs['node_id']=selected;a.obs_names=obs.loc[selected,'cell_name'].to_numpy();a.obsm['spatial']=xy;a.uns['iroot']=int(iroot)
  costs,pc=candidate(a.X.toarray(),xy,np.repeat('Stromal',len(selected)));a.obsm['X_pca']=pc
  dest=OUT/str(seed)/'R0';dest.mkdir(exist_ok=True,parents=True)
  pd.DataFrame({'node_id':selected,'cell_name':a.obs_names,'is_supplied_seed':selected==actual}).to_csv(dest/'EXACT_SHARED_CELLS_AND_SEED.csv',index=False)
  ids=np.flatnonzero(np.isfinite(dijkstra(costs,directed=False,indices=iroot)));own=constructors(costs,{'nodes':ids,'seeds':np.array([iroot])});parent=own['parent_local'];nodes=own['nodes']
  pd.DataFrame([{'source':int(selected[nodes[p]]),'target':int(selected[nodes[j]])} for j,p in enumerate(parent) if p>=0]).to_csv(dest/'MATCHED_SINGLE_SEED_NICHEFOREST_EDGES.csv',index=False)
  results=json.loads((dest/'STATUS.json').read_text()) if (dest/'STATUS.json').exists() else fit(a,dest,seed)
  (dest/'STATUS.json').write_text(json.dumps(results,indent=2));statuses.extend([{'root_id':'R0','identity':'Stromal','repeat_seed':seed,**r} for r in results])
 pd.DataFrame(statuses).to_csv(OUT/'ALL_NATIVE_METHOD_STATUS.csv',index=False)

if __name__=='__main__':run()
