import sys,unittest,itertools
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experimental'))
import numpy as np
from scipy import sparse
from rooted_conductance_gradient_forest_v67_20261025 import gradient_parents

class GradientForest(unittest.TestCase):
 def setUp(self):
  self.g=sparse.csr_matrix([[0,.7,.8],[.7,0,.1],[.8,.1,0]])
  self.f={'nodes':np.arange(3),'seeds':np.array([0]),'tau':np.array([0,1,1.000001])}
 def test_flat_cheapest_neighbor_does_not_displace_large_rootward_gradient(self):
  p,_=gradient_parents(self.g,self.f);np.testing.assert_array_equal(p,[-1,0,0])
 def test_underflow_distant_orders_are_finite(self):
  self.f['tau']=np.array([0.,701.,702.]);p,w=gradient_parents(self.g,self.f);self.assertTrue(np.isfinite(w[1:]).all());self.assertTrue((self.f['tau'][p[1:]]<self.f['tau'][1:]).all())
 def test_stage_prior_never_overruled(self):
  self.f['tau']=np.array([0.,.5,1.]);p,_=gradient_parents(self.g,self.f,stage=np.array([0,1,0]));self.assertEqual(p[2],0)
 def test_missing_upstream_candidate_fails_instead_of_drawing_bridge(self):
  self.g[0,2]=0;self.g[2,0]=0;self.g.eliminate_zeros();self.f['tau']=np.array([0,2,1.])
  with self.assertRaises(ValueError):gradient_parents(self.g,self.f)
 def test_seed_set_preserved_exactly(self):
  self.f['seeds']=np.array([0,1]);self.f['tau']=np.array([0,0,1.]);p,_=gradient_parents(self.g,self.f);self.assertEqual(set(np.flatnonzero(p<0)),{0,1})
 def test_global_log_gradient_optimum_on_small_dag(self):
  p,w=gradient_parents(self.g,self.f);maximum=-np.inf
  for p1,p2 in itertools.product([0],[0,1]):
   value=sum(-self.g[v,u]**2-self.f['tau'][u]+np.log(-np.expm1(-(self.f['tau'][v]-self.f['tau'][u]))) for v,u in [(1,p1),(2,p2)])
   maximum=max(maximum,value)
  self.assertAlmostEqual(float(np.nansum(w)),maximum)

if __name__=='__main__':unittest.main()
