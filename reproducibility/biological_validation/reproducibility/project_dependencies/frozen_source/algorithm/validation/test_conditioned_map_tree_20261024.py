"""Small engineering tests; not biological evidence or simulation benchmarks."""
import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'algorithm/experimental'))
from root_conditioned_map_tree_20261024 import map_parents,route_statistics
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

class MAPTests(unittest.TestCase):
 def setup_graph(self):
  c=np.zeros((6,6))
  for u,v,x in [(0,1,.3),(0,2,1),(1,2,.1),(2,3,.1),(0,3,.8),(2,4,.4),(3,4,.2),(4,5,.5),(2,5,.6)]:c[u,v]=c[v,u]=x
  g=sparse.csr_matrix(c);w=g.copy();w.data=np.exp(-w.data**2);p=sparse.diags(1/np.asarray(w.sum(1)).ravel())@w
  h=np.ones(6);h[1:]=spsolve(sparse.eye(5)-.97*p[1:,1:],.97*p[1:,0].toarray().ravel())
  return g,h
 def test_global_objective_equals_exhaustive_paths(self):
  g,h=self.setup_graph();parent,score=map_parents(g,h,np.arange(6),[0]);w=g.copy();w.data=np.exp(-w.data**2);degree=np.asarray(w.sum(1)).ravel()
  def enumerate_cost(v):
   if v==0:return [0.]
   nn=g[v].indices;ans=[]
   for u in nn[h[nn]>h[v]]:
    cost=-np.log(.97*w[v,u]/degree[v]*h[u]/h[v])
    ans.extend(cost+x for x in enumerate_cost(u))
   return ans
  np.testing.assert_allclose(score,[min(enumerate_cost(v)) for v in range(6)],rtol=1e-12,atol=1e-12)
 def test_no_new_edges_and_unchanged_sources(self):
  g,h=self.setup_graph();p,s=map_parents(g,h,np.arange(6),[0])
  self.assertEqual(list(np.flatnonzero(p<0)),[0])
  self.assertTrue(all(g[v,u]>0 and h[u]>h[v] for v,u in enumerate(p) if u>=0))
 def test_route_statistics_uses_exact_edges(self):
  r=route_statistics(np.array([-1,0,1]),np.array([[0,0],[3,0],[3,4]],float))
  np.testing.assert_allclose(r['walk_um'],[0,3,7]);self.assertEqual(r['hops'][2],2)
  self.assertAlmostEqual(r['tortuosity'][2],1.4)
 def test_cycle_rejected(self):
  with self.assertRaises(AssertionError):route_statistics(np.array([1,0]),np.array([[0,0],[1,1]]))
 def test_invalid_potential_rejected(self):
  g,h=self.setup_graph();h[4]=0
  with self.assertRaises(AssertionError):map_parents(g,h,np.arange(6),[0])

if __name__=='__main__':unittest.main(verbosity=2)
