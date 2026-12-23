import unittest,sys
from pathlib import Path
import numpy as np
from scipy import sparse
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'algorithm/experimental'))
from local_state_geometry_v31_20261024 import reconstruct,gabriel
from program_consistent_parent_v29_20261024 import reconstruct as original

class ExactStateGeometry(unittest.TestCase):
    def test_empty_disk_and_no_coordinate_change(self):
        xy=np.array([[0.,0.],[1.,0.],[0.,1.],[1.,1.],[.4,.4]])
        frozen=xy.copy();a=gabriel(xy,np.zeros(len(xy),int)).tocoo()
        for u,v in zip(a.row,a.col):
            midpoint=(xy[u]+xy[v])/2;r=np.linalg.norm(xy[u]-xy[v])/2
            self.assertGreaterEqual(np.linalg.norm(xy-midpoint,axis=1).min()+1e-10,r)
        np.testing.assert_array_equal(xy,frozen)

    def test_objective_order_sources_and_program_emissions(self):
        for seed in range(10):
            rng=np.random.default_rng(seed);n=35;xy=rng.normal(size=(n,2));h=np.linspace(1,.01,n);p=np.r_[-1,np.arange(n-1)]
            cost=rng.uniform(.2,2,(n,n));np.fill_diagonal(cost,0);g=sparse.csr_matrix(cost);program=rng.integers(0,4,n);ids=np.arange(n)
            old,_=original(g,h,p,ids,program);new,audit=reconstruct(g,h,p,ids,program,xy)
            self.assertTrue(np.array_equal(new<0,p<0));self.assertTrue((h[new[1:]]>h[1:]).all())
            np.testing.assert_array_equal(program[new[1:]],program[old[1:]])
            local=gabriel(xy,program)
            for v in range(1,n):
                neighbors=np.unique(np.r_[g.indices[g.indptr[v]:g.indptr[v+1]],local.indices[local.indptr[v]:local.indptr[v+1]]])
                candidates=neighbors[(h[neighbors]>h[v])&(program[neighbors]==program[old[v]])]
                expected=np.linalg.norm(xy[candidates]-xy[v],axis=1).min()
                self.assertAlmostEqual(np.linalg.norm(xy[new[v]]-xy[v]),expected)
            # Identical upstream program means the leave-child-out program
            # emission distribution is identical for arbitrary unseen counts.
            train=rng.poisson(2,(n,9));valid=rng.poisson(1,(n,9))
            for v in range(1,n):
                def score(parent):
                    group=program[parent[v]];profile=train[program==group].sum(0).astype(float)
                    if program[v]==group:profile-=train[v]
                    profile+=.5;profile/=profile.sum();return valid[v]@np.log(profile)
                self.assertEqual(score(old),score(new))

    def test_clinical_admissibility(self):
        n=6;xy=np.array([[0.,0.],[1,0],[2,.1],[0,1],[1,1],[2,1]])
        h=np.array([1.,.8,.7,.6,.5,.4]);stage=np.array([0,0,0,1,1,1]);p=np.array([-1,0,1,0,3,4]);program=np.zeros(n,int)
        cost=np.ones((n,n));np.fill_diagonal(cost,0);cost[stage[None,:]>stage[:,None]]=0
        new,_=reconstruct(sparse.csr_matrix(cost),h,p,np.arange(n),program,xy,stage)
        free=np.flatnonzero(new>=0);self.assertTrue((stage[new[free]]<=stage[free]).all())

if __name__=='__main__':unittest.main()
