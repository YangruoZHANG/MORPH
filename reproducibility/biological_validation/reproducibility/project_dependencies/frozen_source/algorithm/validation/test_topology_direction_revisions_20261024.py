"""Source, candidate and order-unit regression tests for new hypotheses."""
import os,sys,unittest
from pathlib import Path
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='2'
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'algorithm/experimental'))
import numpy as np
from scipy import sparse
from cell_resolved_multipath_v14_20261023 import constructors
from connected_order_topology_v42_20261024 import reconstruct as sections
from count_only_directional_paths_v44_20261024 import reconstruct as paths

class StructuralRegressions(unittest.TestCase):
 def setUp(self):
  self.g=sparse.csr_matrix((np.ones(16),(np.array([0,1,1,2,2,3,2,4,4,5,4,6,3,7,6,8]),np.array([1,0,2,1,3,2,4,2,5,4,6,4,7,3,8,6]))),shape=(9,9));self.ids=np.arange(9);self.seeds=np.array([0]);self.h=constructors(self.g,{'nodes':self.ids,'seeds':self.seeds})['h']
 def test_rank_structure_monotone_invariance(self):
  a=sections(self.g,self.h,self.seeds,self.ids,rank_sections=True);b=sections(self.g,self.h**3,self.seeds,self.ids,rank_sections=True)
  np.testing.assert_array_equal(a['program_region'],b['program_region']);np.testing.assert_array_equal(a['parent_local'],b['parent_local']);np.testing.assert_allclose(a['h'],b['h'],atol=1e-12)
 def test_count_paths_sources_candidates(self):
  order=np.repeat((-np.log(self.h))[None,:],5,axis=0);a=paths(self.g,self.seeds,self.ids,order);free=np.flatnonzero(a['parent_local']>=0)
  np.testing.assert_array_equal(np.flatnonzero(a['parent_local']<0),self.seeds)
  self.assertTrue((np.asarray(self.g[free,a['parent_local'][free]]).ravel()>0).all())
  self.assertTrue((a['tau'][a['parent_local'][free]]<a['tau'][free]).all())
 def test_absent_comparisons_remain_explicit(self):
  a=paths(self.g,self.seeds,self.ids,np.full((5,9),np.nan));self.assertGreater(a['audit']['n_pairs_with_no_technical_direction_comparison'],0);self.assertTrue(np.isfinite(a['tau']).all())
 def test_unreachable_cells_not_silently_dropped(self):
  g=sparse.block_diag((self.g,sparse.csr_matrix((1,1))))
  with self.assertRaises(RuntimeError):paths(g,self.seeds,np.arange(10),np.ones((5,10)))
 def test_invalid_potential(self):
  with self.assertRaises(ValueError):sections(self.g,np.zeros(9),self.seeds,self.ids,rank_sections=True)

if __name__=='__main__':unittest.main(verbosity=2)
