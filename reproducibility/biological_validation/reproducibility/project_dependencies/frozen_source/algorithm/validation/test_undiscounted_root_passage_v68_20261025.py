import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experimental'))
import numpy as np
from scipy import sparse
from undiscounted_root_passage_v68_20261025 import passage_fit

class Passage(unittest.TestCase):
 def test_three_node_path_exact_solution(self):
  g=sparse.csr_matrix([[0,1,0],[1,0,1],[0,1,0]])
  f=passage_fit(g,{'nodes':np.arange(3),'seeds':np.array([0])});np.testing.assert_allclose(f['tau'],[0,3,4]);np.testing.assert_array_equal(f['parent_local'],[-1,0,1])
 def test_two_absorbing_sources(self):
  g=sparse.csr_matrix([[0,1,0],[1,0,1],[0,1,0]])
  f=passage_fit(g,{'nodes':np.arange(3),'seeds':np.array([0,2])});np.testing.assert_allclose(f['tau'],[0,1,0]);self.assertEqual(set(np.flatnonzero(f['parent_local']<0)),{0,2})
 def test_unreachable_state_not_imputed(self):
  g=sparse.csr_matrix([[0,1,0],[1,0,0],[0,0,0]])
  with self.assertRaises(ValueError):passage_fit(g,{'nodes':np.arange(3),'seeds':np.array([0])})

if __name__=='__main__':unittest.main()
