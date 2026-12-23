import sys,unittest
from pathlib import Path
for p in ['experimental','validation']:sys.path.insert(0,str(Path(__file__).resolve().parents[1]/p))
import numpy as np
import pandas as pd
from scipy import sparse
from check_spatial_only_matched_states_v69_20261025 import exact_matched_fits

class MatchedCore(unittest.TestCase):
 def setUp(self):
  self.units=pd.DataFrame({'node_id':np.arange(4),'identity':['Stromal']*4,'published_cell_type':['Stromal']*4,'spatial_x':np.arange(4),'spatial_y':np.zeros(4)});self.full={'nodes':np.arange(4),'seeds':np.array([0])};self.line=sparse.csr_matrix([[0,1,0,0],[1,0,1,0],[0,1,0,1],[0,0,1,0]])
 def test_identical_connected_graphs_keep_every_observed_unit(self):
  a,b,k=exact_matched_fits(self.line,self.line,self.units,self.full);np.testing.assert_array_equal(a['nodes'],np.arange(4));np.testing.assert_array_equal(a['nodes'],b['nodes']);self.assertEqual(k,1)
 def test_bridge_pruning_reaches_common_fixed_point_instead_of_false_match(self):
  other=sparse.csr_matrix([[0,0,1,0],[0,0,0,0],[1,0,0,1],[0,0,1,0]]);a,b,k=exact_matched_fits(self.line,other,self.units,self.full);np.testing.assert_array_equal(a['nodes'],[0]);np.testing.assert_array_equal(a['nodes'],b['nodes']);self.assertGreater(k,1)

if __name__=='__main__':unittest.main()
