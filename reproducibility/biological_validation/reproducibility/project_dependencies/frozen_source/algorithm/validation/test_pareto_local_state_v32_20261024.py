import unittest,sys
from pathlib import Path
import numpy as np
from scipy import sparse
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'algorithm/experimental'))
from pareto_local_state_v32_20261024 import reconstruct
from program_consistent_parent_v29_20261024 import reconstruct as baseline

class ParetoInvariants(unittest.TestCase):
    def test_joint_molecular_spatial_nondeterioration_and_emission(self):
        for seed in range(20):
            rng=np.random.default_rng(seed);n=40;xy=rng.normal(size=(n,2));h=np.linspace(1,.01,n);ids=np.arange(n)
            p=np.r_[-1,np.arange(n-1)];c=rng.uniform(.2,2,(n,n));np.fill_diagonal(c,0);g=sparse.csr_matrix(c)
            programs=rng.integers(0,4,n);counts=rng.poisson(2,(n,11));old,_=baseline(g,h,p,ids,programs)
            new,a=reconstruct(g,h,p,ids,programs,xy,counts)
            np.testing.assert_array_equal(new<0,p<0);np.testing.assert_array_equal(programs[new[1:]],programs[old[1:]])
            self.assertTrue((h[new[1:]]>h[1:]).all())
            self.assertTrue((np.linalg.norm(xy[new[1:]]-xy[1:],axis=1)<=np.linalg.norm(xy[old[1:]]-xy[1:],axis=1)+1e-10).all())
            z=np.sqrt(counts/counts.sum(1,keepdims=True));before=np.sum((z[old[1:]]-z[1:])**2,axis=1);after=np.sum((z[new[1:]]-z[1:])**2,axis=1)
            self.assertTrue((after<=before+1e-10).all())

    def test_zero_count_cell_does_not_select_new_local_parent(self):
        n=5;xy=np.array([[0.,0.],[1,0],[2,.2],[0,1],[1,1]]);h=np.linspace(1,.1,n);p=np.array([-1,0,1,2,3]);c=np.ones((n,n));np.fill_diagonal(c,0);g=sparse.csr_matrix(c);z=np.zeros((n,4));labels=np.zeros(n,int)
        old,_=baseline(g,h,p,np.arange(n),labels);new,_=reconstruct(g,h,p,np.arange(n),labels,xy,z)
        np.testing.assert_array_equal(old,new)

    def test_clinical_gate(self):
        rng=np.random.default_rng(50);n=15;xy=rng.normal(size=(n,2));h=np.linspace(1,.01,n);stage=np.r_[np.zeros(7),np.ones(8)];p=np.r_[-1,np.arange(n-1)];c=np.ones((n,n));np.fill_diagonal(c,0);c[stage[None,:]>stage[:,None]]=0
        new,_=reconstruct(sparse.csr_matrix(c),h,p,np.arange(n),np.zeros(n,int),xy,rng.poisson(3,(n,7)),stage)
        free=np.flatnonzero(new>=0);self.assertTrue((stage[new[free]]<=stage[free]).all())

if __name__=='__main__':unittest.main()
