"""Check positivity, equation accuracy, exact sources and fixed data lineage."""
import os,sys,json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'algorithm/experimental'))
import improve_trajectory_continuity_v20_20261024 as M
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.spatial import cKDTree

def main():
 rng=np.random.default_rng(202610524);xy=rng.uniform(0,1000,(300,2));dd,nn=cKDTree(xy).query(xy,k=16);u=np.repeat(np.arange(300),16);v=nn.ravel();good=u!=v
 a=sparse.csr_matrix((.3+dd.ravel()[good]/150,(u[good],v[good])),shape=(300,300));a=a.maximum(a.T)
 obs=pd.DataFrame({'node_id':np.arange(300),'spatial_x':xy[:,0],'spatial_y':xy[:,1],'published_cell_type':'Stromal','identity':'Stromal'})
 frame=obs.copy();frame['is_source_cell']=np.arange(300)<4
 os.environ.pop('NICHEFOREST_POSITIVE_ITERATION',None);direct=M.fit_cohort(a,obs,frame)
 os.environ['NICHEFOREST_POSITIVE_ITERATION']='1';positive=M.fit_cohort(a,obs,frame)
 np.testing.assert_allclose(direct['tau'],positive['tau'],atol=1e-8,rtol=1e-8)
 base=M.BASE;meta=pd.read_csv(base/'data/MODEL_CELL_INPUT.csv',dtype={'cell_name':str}).set_index('node_id');source=pd.read_csv(base/'forest/FINAL_NODE_ASSIGNMENTS.csv');root=pd.read_csv(base/'data/CANONICAL_SPATIAL_ANCHORS.csv')
 assert np.array_equal(root[['x','y']],pd.read_csv(ROOT/'data/选择的root/selected_roots_breast.csv')[['x','y']])
 audits=[]
 for rid,ident in M.CASES:
  n=pd.read_csv(M.OUT/(rid+'_NODES.csv'),dtype={'cell_name':str});e=pd.read_csv(M.OUT/(rid+'_EDGES.csv'))
  true=source.loc[source.root_id.eq(rid)&source.identity.eq(ident)&source.is_source_cell,'node_id'];actual=n.loc[n.is_source_cell,'node_id'];assert set(true)==set(actual)
  xy0=meta.loc[n.node_id,['spatial_x','spatial_y']].to_numpy();xy1=n[['spatial_x','spatial_y']].to_numpy();np.testing.assert_allclose(xy0,xy1,atol=1e-9,rtol=0)
  assert (meta.identity.loc[e.source].to_numpy()==meta.identity.loc[e.target].to_numpy()).all();assert e.spatial_length_um.max()<=150+1e-8
  tau=n.set_index('node_id').pseudotime;assert (tau.loc[e.target].to_numpy()>tau.loc[e.source].to_numpy()).all()
  assert len(e)==len(n)-len(actual)
  audits.append({'root_id':rid,'fixed_source_n':len(actual),'source_ids_exact':True,'coordinates_unchanged_within_CSV_roundtrip_tolerance_um':1e-9,'maximum_coordinate_roundtrip_error_um':float(np.max(np.abs(xy0-xy1))),'all_edges_same_identity':True,'all_edges_within150um':True,'all_edges_increase_new_order':True})
 (M.OUT/'NUMERICAL_AND_ID_AUDIT.json').write_text(json.dumps({'positive_solver_vs_direct_max_tau_error':float(np.max(np.abs(direct['tau']-positive['tau']))),'groups':audits,'passed':True},indent=2))
 print('PASS: positive solver/direct agreement, exact anchors/sources/cells, local edge/order invariants.',flush=True)

if __name__=='__main__':main()
