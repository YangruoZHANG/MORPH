"""Engineering checks, never described as biological benchmark evidence."""
import os,sys,unittest
from pathlib import Path
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='2'
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'algorithm/experimental'))
import numpy as np
import pandas as pd
import networkx as nx
from scipy import sparse
from scipy.sparse.linalg import spsolve
from cell_resolved_multipath_v14_20261023 import constructors,candidate,support_sets
from stage_admissible_epithelial_v16_20261023 import stage_fit
from validate_count_aware_forest_v6_20261023 import graph as dense_candidate

class MultipathTests(unittest.TestCase):
 def test_sparse_dense_geometry_agree(self):
  rng=np.random.default_rng(41);c=rng.poisson(3,(100,40)).astype(float);xy=rng.normal(size=(100,2))*100;identity=np.repeat(['A','B'],50)
  a,_=candidate(c,xy,identity);_,e=dense_candidate(c,xy,identity,np.arange(40))
  expected=sparse.csr_matrix((np.r_[e.weight,e.weight],(np.r_[e.source,e.target],np.r_[e.target,e.source])),shape=(100,100))
  np.testing.assert_allclose(a.toarray(),expected.toarray(),atol=1e-7,rtol=1e-7)
 def test_linear_solution_and_dirichlet_stationarity(self):
  rng=np.random.default_rng(42);cost=rng.uniform(.1,2,(20,20));cost=(cost+cost.T)/2;np.fill_diagonal(cost,0);a=sparse.csr_matrix(cost)
  item={'nodes':np.arange(20),'seeds':np.array([0,1])};fit=constructors(a,item)
  w=np.exp(-cost**2);np.fill_diagonal(w,0);d=w.sum(1);m=np.diag(d)-.97*w
  h=fit['h'];np.testing.assert_allclose(m[2:,2:]@h[2:],.97*w[2:,:2].sum(1),atol=1e-9)
  self.assertTrue((h[2:]<1).all());self.assertTrue((h>0).all())
  self.assertTrue((np.linalg.eigvalsh(m)>0).all())
 def test_exact_roots_all_nodes_and_acyclicity(self):
  rng=np.random.default_rng(43);g=nx.grid_2d_graph(10,10);g=nx.convert_node_labels_to_integers(g)
  for u,v in g.edges():g[u][v]['weight']=rng.uniform(.1,2)
  a=nx.to_scipy_sparse_array(g,weight='weight',format='csr');fit=constructors(a,{'nodes':np.arange(100),'seeds':np.array([0,9])})
  parent=fit['parent_local'];self.assertEqual(set(np.flatnonzero(parent<0)),{0,9})
  tree=nx.DiGraph();tree.add_nodes_from(range(100));tree.add_edges_from((int(p),j) for j,p in enumerate(parent) if p>=0)
  self.assertTrue(nx.is_directed_acyclic_graph(tree));self.assertEqual(tree.number_of_edges(),98)
  self.assertTrue(all(a[u,v]>0 for u,v in tree.edges()))
  self.assertTrue(all(fit['tau'][v]>fit['tau'][u] for u,v in tree.edges()))
 def test_parent_selection_is_conditional_objective_optimum(self):
  rng=np.random.default_rng(44);x=rng.uniform(.1,3,(30,30));x=(x+x.T)/2;np.fill_diagonal(x,0)
  a=sparse.csr_matrix(x);fit=constructors(a,{'nodes':np.arange(30),'seeds':np.array([0])})
  for v in range(1,30):
   eligible=np.flatnonzero((fit['h']>fit['h'][v])&(x[v]>0))
   self.assertAlmostEqual(x[v,fit['parent_local'][v]],x[v,eligible].min())
 def test_real_reorientation_not_forced_pruning(self):
  rng=np.random.default_rng(45);x=rng.uniform(.1,3,(40,40));x=(x+x.T)/2;np.fill_diagonal(x,0)
  fit=constructors(sparse.csr_matrix(x),{'nodes':np.arange(40),'seeds':np.array([0])})
  self.assertTrue(np.any(fit['parent_local']!=fit['SPT_parent_local']))
  self.assertEqual(len(fit['nodes']),40)
 def test_disconnected_without_seed_abstains(self):
  a=sparse.block_diag([sparse.csr_matrix(np.ones((10,10))-np.eye(10))]*2,format='csr')
  obs=pd.DataFrame({'identity':['T']*20,'cell_name':[str(i) for i in range(20)],'spatial_x':np.r_[np.arange(10),1000+np.arange(10)],'spatial_y':np.zeros(20)})
  roots=pd.DataFrame({'root_id':['R0'],'x':[3.],'y':[0.]})
  fits,audit=support_sets(a,obs,roots,radius=10)
  self.assertEqual(set(fits['R0','T']['nodes']),set(range(10)))
 def test_stage_prior_does_not_invent_ancestry(self):
  n=20;x=np.ones((n,n));np.fill_diagonal(x,0);a=sparse.csr_matrix(x)
  obs=pd.DataFrame({'published_cell_type':['DCIS_1']*10+['Invasive_Tumor']*10})
  fit=stage_fit(a,obs,{'nodes':np.arange(n),'seeds':np.array(list(range(6))+[10,11])})
  self.assertEqual(fit['source_stage'],0);self.assertEqual(set(fit['seeds']),set(range(6)))
  for j,p in enumerate(fit['parent_local']):
   if p>=0:self.assertFalse(fit['nodes'][p]>=10 and fit['nodes'][j]<10)
  invasive=stage_fit(a,obs,{'nodes':np.arange(n),'seeds':np.arange(10,16)})
  self.assertEqual(set(invasive['nodes']),set(range(10,20)))

if __name__=='__main__':unittest.main(verbosity=2)
