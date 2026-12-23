import os,sys,unittest
from pathlib import Path
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='2'
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'algorithm/experimental'))
import numpy as np
from scipy import sparse
from competing_root_supports_v45_20261024 import supports

class RootCompetitionRegression(unittest.TestCase):
 def setUp(self):self.g=sparse.diags([np.ones(4),np.ones(4)],[-1,1],shape=(5,5)).tocsr()
 def test_fixed_sources_and_symmetry(self):
  fits,p,audit=supports(self.g,[[0],[4]])
  np.testing.assert_allclose(p[[0,4]],[[1,0],[0,1]],atol=1e-12);np.testing.assert_allclose(p[:,0],p[::-1,1],atol=1e-12);np.testing.assert_allclose(p.sum(1),1,atol=1e-12)
  np.testing.assert_array_equal(fits[0]['seeds'],[0]);np.testing.assert_array_equal(fits[1]['seeds'],[4])
 def test_root_order_equivariance(self):
  _,p,_=supports(self.g,[[0],[4]]);_,q,_=supports(self.g,[[4],[0]]);np.testing.assert_allclose(p,q[:,::-1],atol=1e-12)
 def test_rootless_component_abstains(self):
  g=sparse.block_diag((self.g,self.g)).tocsr();fits,p,audit=supports(g,[[0],[4]])
  self.assertEqual(audit['n_rootless_unsupported_cells'],5);self.assertTrue((p[5:]==0).all());self.assertTrue(all((item['nodes']<5).all() for item in fits))
 def test_shared_source_explicit(self):
  _,p,_=supports(self.g,[[0,2],[2,4]]);np.testing.assert_allclose(p[2],[.5,.5],atol=1e-12)
 def test_isolated_source_retained(self):
  fits,p,_=supports(sparse.csr_matrix((1,1)),[[0]]);np.testing.assert_array_equal(fits[0]['nodes'],[0]);np.testing.assert_allclose(p,[[1]])
 def test_invalid_sources(self):
  for source in [[],[[]],[[5]]]:
   with self.assertRaises(ValueError):supports(self.g,source)
 def test_directed_graph_not_silently_symmetrized(self):
  with self.assertRaises(ValueError):supports(sparse.csr_matrix([[0,1],[0,0]]),[[0]])

if __name__=='__main__':unittest.main(verbosity=2)
