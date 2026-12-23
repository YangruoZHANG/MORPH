"""Small exact-identity/count/source invariants, independent of tissue results."""
import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experimental'))
import numpy as np
import pandas as pd
from scipy import sparse
from regional_source_ensemble_units_v63_20261025 import make_units

class SourceUnits(unittest.TestCase):
 def setUp(self):
  self.obs=pd.DataFrame({'identity':['Stromal']*12+['B_cell']*6,'published_cell_type':['Stromal']*12+['B_cell']*6,'spatial_x':np.arange(18)*30.,'spatial_y':np.zeros(18),'cell_name':np.arange(100,118).astype(str),'raw_row':np.arange(18),'original_model_node_id':np.arange(18)+200})
  self.source=pd.DataFrame({'count_view':['WholeCell']*6,'root_id':['R0']*6,'core_node_id':np.arange(6)})
 def test_all_modes_preserve_all_members_and_exact_source_roster(self):
  for mode in ['ensemble','pool_only','source_only']:
   u,m,a,v,_=make_units(self.obs,self.source,mode,maximum=3)
   np.testing.assert_array_equal(np.sort(m.core_cell_id),np.arange(18))
   self.assertEqual(set(m.loc[m.unit_node_id.isin(u.loc[u.source_R0,'node_id']),'core_cell_id']),set(range(6)))
   for _,g in m.groupby('unit_node_id'):self.assertEqual(self.obs.iloc[g.core_cell_id].identity.nunique(),1)
   x=sparse.csr_matrix(np.arange(54).reshape(18,3));np.testing.assert_array_equal(np.asarray((a@x).sum(0)),np.asarray(x.sum(0)))
   np.testing.assert_allclose((v@np.ones(18)),1)
 def test_source_ensemble_changes_representation_not_membership(self):
  u,_,_,_,_=make_units(self.obs,self.source,'ensemble',maximum=3)
  self.assertEqual(int(u.source_R0.sum()),1)
  self.assertEqual(int(u.loc[u.source_R0,'n_raw_cells'].sum()),6)
  self.assertTrue((u.loc[~u.source_R0,'n_raw_cells']<=3).all())
 def test_representatives_are_real_member_coordinates(self):
  u,m,_,_,_=make_units(self.obs,self.source,'ensemble',maximum=3)
  for r in u.itertuples():
   self.assertIn(r.representative_core_cell_id,m.loc[m.unit_node_id.eq(r.node_id),'core_cell_id'].to_numpy())
   np.testing.assert_array_equal([r.spatial_x,r.spatial_y],self.obs.loc[r.representative_core_cell_id,['spatial_x','spatial_y']].to_numpy(float))
 def test_stage_purity(self):
  self.obs.loc[:11,'identity']='Malignant_epithelial';self.obs.loc[:5,'published_cell_type']='DCIS_1';self.obs.loc[6:11,'published_cell_type']='Invasive_Tumor'
  u,m,_,_,_=make_units(self.obs,self.source,'ensemble',maximum=3)
  for _,g in m.groupby('unit_node_id'):self.assertEqual(self.obs.iloc[g.core_cell_id].published_cell_type.nunique(),1)
 def test_out_of_region_source_is_not_silently_merged(self):
  self.obs.loc[5,'spatial_x']=1000
  with self.assertRaises(AssertionError):make_units(self.obs,self.source,'ensemble',maximum=3)

if __name__=='__main__':unittest.main()
