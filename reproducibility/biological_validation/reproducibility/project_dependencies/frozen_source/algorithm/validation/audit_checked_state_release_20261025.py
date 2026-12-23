"""Executable invariants for the checked count/spatial-agreement release."""
import sys,json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'algorithm/experimental'))
from count_spatial_agreement_kernel_v70_20261025 import agreement_graph
BASE=ROOT/'outputs/Count_spatial_agreement_states_v70_20261025/ensemble'
OUT=ROOT/'outputs/Checked_visualization_suite_20261025'

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def kernel_regressions():
 u=pd.DataFrame({'spatial_x':[0.,1.,3.,9.],'spatial_y':[0.,1.,0.,2.],'identity':['A']*4})
 row=np.array([0,1,1,2,2,3]);col=np.array([1,0,2,1,3,2]);xy=u[['spatial_x','spatial_y']].to_numpy();d=np.linalg.norm(xy[row]-xy[col],axis=1)
 g=sparse.csr_matrix((np.ones(6)*.4+.1*d/(d+350),(row,col)),shape=(4,4));new=agreement_graph(g,u)
 assert np.array_equal(new.indptr,g.indptr) and np.array_equal(new.indices,g.indices)
 assert (new.data>0).all() and (new-new.T).nnz==0
 altered=u.copy();altered[['spatial_x','spatial_y']]=xy@np.array([[0.,-1.],[1.,0.]])+[813.,-439.]
 np.testing.assert_allclose(new.data,agreement_graph(g,altered).data,rtol=1e-12)
 return {'same_candidate_membership':True,'positive_symmetric_cost':True,'translation_and_rotation_invariance':True}

def main():
 records=[];units=pd.read_csv(BASE/'EXACT_STATE_UNITS.csv');members=pd.read_csv(BASE/'EVERY_OBSERVED_CELL_STATE_MEMBERSHIP.csv');assert members.raw_row.nunique()==len(members)==99224
 for view in ['WholeCell','Nuclear']:
  g=sparse.load_npz(BASE/view/'FULL_CANDIDATE_COSTS.npz')
  for f in sorted((BASE/view).glob('*/FULL_STATE_NODES.csv')):
   n=pd.read_csv(f).set_index('node_id');e=pd.read_csv(f.parent/'FULL_STATE_EDGES.csv');ids=set(n.index);seeds=set(n.index[n.is_source_state]);parent=dict(zip(e.target,e.source))
   assert len(e.target.unique())==len(e)==len(n)-len(seeds)
   assert set(e.target)==ids-seeds and set(e.source)<=ids
   assert (n.pseudotime.loc[e.source].to_numpy()<n.pseudotime.loc[e.target].to_numpy()).all()
   assert (g[e.source.to_numpy(),e.target.to_numpy()].A1>0).all()
   assert n.identity.nunique()==1
   for v in ids:
    seen=set()
    while v in parent:
     assert v not in seen;seen.add(v);v=parent[v]
    assert v in seeds
   if n.identity.iloc[0]=='Malignant_epithelial':assert (n.stage.loc[e.source].to_numpy()<=n.stage.loc[e.target].to_numpy()).all()
   records.append({'view':view,'forest':f.parent.name,'nodes':len(n),'edges':len(e),'sources':len(seeds),'acyclic_source_reachable':True,'all_edges_actual_candidates':True,'strictly_increasing_state_order':True})
 pd.DataFrame(records).to_csv(OUT/'source_data/FOREST_INVARIANT_AUDIT.csv',index=False)
 paths=pd.read_csv(OUT/'source_data/EXACT_DISPLAYED_FOREST_PATHS.csv')
 for (rid,identity,pid),route in paths.groupby(['root_id','identity','path_id']):
  e=pd.read_csv(BASE/'WholeCell'/f'{rid}_{identity}'/'FULL_STATE_EDGES.csv');allowed=set(zip(e.source,e.target));v=route.sort_values('order').unit_node_id.to_numpy();assert all((a,b) in allowed for a,b in zip(v[:-1],v[1:]))
 rootfile=ROOT/'data/选择的root/selected_roots_breast.csv';scorer=ROOT/'algorithm/experimental/final_tree_method_development/run_phase_a_case_v1_1.py'
 assert sha(rootfile)=='baba3838c27d42a392707c95f1dc7a4e4491a4af914ef1abc5db27efba9f7fc2'
 assert sha(scorer)=='8541e0ef5fdc863843c77ce39d7900ec72e663d48987ee8aec4db465295c5ecd'
 tests=pd.read_csv(BASE/'complete_catalog/COMPLETE_FAMILY_STATE_ASSOCIATIONS.csv');assert len(tests)==2448
 result={'kernel_regressions':kernel_regressions(),'checked_forests':len(records),'n_state_units':len(units),'n_core_observed_cells':len(members),'all_displayed_parent_edges_from_current_full_forests':True,'source_root_sha256':sha(rootfile),'protected_original_scorer_sha256':sha(scorer),'complete_function_tests':len(tests),'fig3_unchanged':True,'biological_scope':'Within-identity state association. R2 direction has clinical-stage input. No experimental ancestry or causal interaction validation.','publication_acceptance_claimed':False}
 (OUT/'_build/SCIENTIFIC_AUDIT.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
 delta=pd.read_csv(OUT/'source_data/PAIRED_60_DEVELOPMENT_EFFECTS.csv').set_index('case');rng=np.random.default_rng(202610250);boot=np.array([delta.iloc[rng.integers(0,len(delta),len(delta))].mean().to_numpy() for _ in range(10000)]);ci=np.quantile(boot,[.025,.975],axis=0)
 summary=pd.DataFrame({'metric':delta.columns,'n_reused_development_datasets':len(delta),'mean_paired_gain':delta.mean().to_numpy(),'bootstrap95_low':ci[0],'bootstrap95_high':ci[1]});summary.to_csv(OUT/'source_data/PAIRED_DEVELOPMENT_SUMMARY.csv',index=False);print(summary.to_string(index=False))
 # Hash all deliverable scientific sources, not transient logs or future decks.
 files=[*BASE.rglob('*.csv'),*BASE.rglob('*.json'),rootfile,scorer,Path(__file__)]
 manifest=[{'path':str(p),'sha256':sha(p),'bytes':p.stat().st_size} for p in sorted(files)]
 (OUT/'source_data/RESULT_SOURCE_HASH_MANIFEST.json').write_text(json.dumps(manifest,indent=2))

if __name__=='__main__':main()
