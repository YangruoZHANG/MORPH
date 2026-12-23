"""Every displayed comparator receives the SAME measured aggregate units.

This is a supplied-root, sampled-unit illustration, not independent root
discovery or a full-data biological accuracy benchmark.
"""
import os,sys,json
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='2'
os.environ['NUMBA_DISABLE_JIT']='1'
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
for rel in ['algorithm/experimental','algorithm/validation']:sys.path.insert(0,str(ROOT/rel))
import source_preserving_state_units_v22_20261024 as M
from run_native_regional_comparison_20261024 import fit
from cell_resolved_multipath_v14_20261023 import candidate,constructors
import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import dijkstra
OUT=M.OUT/'matched_native_methods'
SEED=202610930

def main():
 OUT.mkdir(exist_ok=True,parents=True)
 pp={'scope':'Fixed supplied-root state-unit method comparison. Not autonomous root finding, no accuracy claim from trajectory lengths. Same inputs/actual unit root for all four methods.','selection':'All source units +up to1200 non-source units per previously declared cohort, deterministic seed202610930. Original max1200 comparison budget retained, not tuned on curves.','methods':'NicheForest multipath, native CellRank DPT kernel+GPCCA, native PAGA+DPT, native Palantir. Native hyperparameters unchanged from prior comparison. No clinical-stage rule imposed only on our matched control.','display':'Every exported state unit has a raw-cell member list, real summed counts and measured representative coordinates. Use all exported method terminal paths; do not increase/decrease paths to match desired geometry.','full_model_distinction':'Main full-data analysis uses multiple regional source cells and all supported units. This supplied-single-source sample is a matched secondary control, not a substitute for the full forest.'}
 (OUT/'PROTOCOL.json').write_text(json.dumps(pp,indent=2))
 a=ad.read_h5ad(M.OUT/'EXACT_POOLED_COUNTS.h5ad');units=pd.read_csv(M.OUT/'EXACT_OBSERVATION_UNITS.csv').set_index('node_id');full=pd.read_csv(M.OUT/'STATE_NODE_ASSIGNMENTS.csv');roots=pd.read_csv(M.OUT/'UNCHANGED_SPATIAL_ANCHORS.csv').set_index('root_id');rows=[]
 for rid,identity in [('R0','Stromal'),('R1','B_cell'),('R2','Malignant_epithelial')]:
  dest=OUT/rid;dest.mkdir(exist_ok=True)
  if (dest/'STATUS.json').exists():rows+=json.loads((dest/'STATUS.json').read_text());continue
  n=full.loc[full.root_id.eq(rid)&full.identity.eq(identity)];source=n.loc[n.is_source_cell.astype(str).str.lower().eq('true'),'node_id'].to_numpy(int);others=np.setdiff1d(n.node_id,source)
  selected=np.sort(np.r_[source,np.random.default_rng(SEED).choice(others,min(1200,len(others)),replace=False)])
  root=roots.loc[rid,['x','y']].to_numpy(float);actual=int(source[np.argmin(np.linalg.norm(units.loc[source,['spatial_x','spatial_y']].to_numpy()-root,axis=1))]);iroot=int(pd.Index(selected).get_loc(actual))
  aa=a[selected].copy();aa.obs['node_id']=selected;aa.obs_names=units.unit_id.iloc[selected].to_numpy();aa.obsm['spatial']=units.iloc[selected][['spatial_x','spatial_y']].to_numpy();aa.uns['iroot']=iroot
  g,pc=candidate(aa.X.toarray(),aa.obsm['spatial'],np.repeat(identity,len(selected)));aa.obsm['X_pca']=pc
  keep=np.flatnonzero(np.isfinite(dijkstra(g,directed=False,indices=iroot)));f=constructors(g,{'nodes':keep,'seeds':np.array([iroot])});ids=f['nodes'];p=f['parent_local']
  pd.DataFrame({'node_id':selected[ids],'unit_id':aa.obs_names[ids],'pseudotime':f['tau']/max(max(f['tau']),1e-12),'is_supplied_seed':selected[ids]==actual}).to_csv(dest/'MATCHED_NICHEFOREST_NODES.csv',index=False)
  pd.DataFrame([{'source':int(selected[ids[u]]),'target':int(selected[ids[v]])} for v,u in enumerate(p) if u>=0]).to_csv(dest/'MATCHED_NICHEFOREST_EDGES.csv',index=False)
  pd.DataFrame({'node_id':selected,'unit_id':aa.obs_names,'is_supplied_seed':selected==actual}).to_csv(dest/'EXACT_SHARED_UNITS_AND_SEED.csv',index=False)
  result=fit(aa,dest,SEED);annotated=[{'root_id':rid,'identity':identity,**r} for r in result];rows+=annotated
  (dest/'STATUS.json').write_text(json.dumps(annotated,indent=2));pd.DataFrame(rows).to_csv(OUT/'ALL_METHOD_STATUS.csv',index=False)
 print(pd.DataFrame(rows).to_string(index=False),flush=True)

if __name__=='__main__':main()
