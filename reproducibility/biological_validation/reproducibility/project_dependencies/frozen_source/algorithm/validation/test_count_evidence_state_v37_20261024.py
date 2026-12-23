"""Regression checks; no biological truth or final-release acceptance inferred."""
import os,sys,unittest,json
from pathlib import Path
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='2'
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'algorithm/experimental'))
import numpy as np
from count_evidence_state_estimator_v37_20261024 import stable_hvg_kmeans,profile_evidence,accept_proposal
from program_consistent_parent_v29_20261024 import reconstruct
from scipy import sparse

class StateRegression(unittest.TestCase):
 def test_empty(self):
  labels,audit=stable_hvg_kmeans(np.zeros((0,3)),[])
  self.assertEqual(labels,{});self.assertEqual(audit[0]['final_selected_states'],0)
 def test_zero(self):
  labels,_=stable_hvg_kmeans(np.zeros((12,5)),range(12));self.assertEqual(set(labels.values()),{'b0'})
 def test_identical(self):
  labels,_=stable_hvg_kmeans(np.repeat([[1,3,9]],10,axis=0),range(10));self.assertEqual(set(labels.values()),{'b0'})
 def test_no_genes(self):
  labels,_=stable_hvg_kmeans(np.zeros((12,0)),range(12));self.assertEqual(set(labels.values()),{'b0'})
 def test_invalid(self):
  for x,ids in [(np.array([[np.nan,1]]),[0]),(np.array([[-1,1]]),[0]),(np.ones((3,2)),[0,0]),(np.ones((3,2)),[3])]:
   with self.assertRaises(ValueError):stable_hvg_kmeans(x,ids)
 def test_evidence_label_invariant(self):
  x=np.array([[20,1],[22,2],[1,20],[2,22]])
  a=profile_evidence(x,['a','a','b','b']);b=profile_evidence(x,[8,8,2,2]);self.assertAlmostEqual(a['profile_plugin_BIC'],b['profile_plugin_BIC'])
 def test_singleton(self):
  labels,_=stable_hvg_kmeans(np.array([[5,0]]),[0]);self.assertEqual(labels,{0:'b0'})
 def test_root_order_parent_invariants(self):
  g=sparse.csr_matrix([[0,1,2,0],[1,0,1,1],[2,1,0,1],[0,1,1,0]],dtype=float)
  original=np.array([-1,0,0,1]);h=np.array([1,.8,.6,.4]);ids=np.array([100,101,102,103])
  parent,audit=reconstruct(g,h,original,ids,['a','a','b','b'])
  self.assertTrue(np.array_equal(parent<0,original<0))
  for v,u in enumerate(parent):
   if u>=0:self.assertGreater(h[u],h[v]);self.assertGreater(g[v,u],0)

if __name__=='__main__':unittest.main(verbosity=2)
