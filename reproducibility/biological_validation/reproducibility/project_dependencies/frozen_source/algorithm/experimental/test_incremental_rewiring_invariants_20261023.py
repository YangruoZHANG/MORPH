"""Engineering invariants only, not biological or synthetic benchmark evidence."""
import unittest
import numpy as np
import networkx as nx
from test_incremental_local_rewiring_20261023 import incremental


class RewiringInvariants(unittest.TestCase):
    def setUp(self):
        grid=nx.grid_2d_graph(8,8)
        grid=nx.convert_node_labels_to_integers(grid,ordering='sorted')
        for u,v in grid.edges:grid[u][v]['weight']=1.+.003*((u+v)%7)
        seeds={0,63};depth,paths=nx.multi_source_dijkstra(grid,sorted(seeds),weight='weight')
        tree=nx.DiGraph();tree.add_nodes_from(grid)
        for v,path in paths.items():
            if len(path)>1:tree.add_edge(path[-2],v,**grid[path[-2]][v])
        self.g=grid;self.ids=np.arange(64)
        self.original={'tree':tree,'seeds':seeds,'distance':depth}
        self.rng=np.random.default_rng(202610279)

    def test_zero_coupling_exactly_recovers_T0(self):
        a=self.rng.normal(size=64);b=self.rng.normal(size=64)
        tree,depth,changed,_=incremental(self.g,self.original,a,b,self.ids,np.ones(64),0)
        self.assertEqual(set(tree.edges),set(self.original['tree'].edges))
        self.assertEqual(depth,self.original['distance']);self.assertEqual(changed,0)

    def test_no_incremental_effect_exactly_recovers_T0(self):
        a=self.rng.normal(size=64)
        tree,_,changed,_=incremental(self.g,self.original,a,a,self.ids,np.ones(64),.2)
        self.assertEqual(set(tree.edges),set(self.original['tree'].edges))
        self.assertEqual(changed,0)

    def test_empty_exposure_abstains(self):
        a=self.rng.normal(size=64);b=self.rng.normal(size=64)
        tree,_,changed,contact=incremental(self.g,self.original,a,b,self.ids,np.zeros(64),.2)
        self.assertEqual(changed,0);self.assertEqual(contact,0)
        self.assertEqual(set(tree.edges),set(self.original['tree'].edges))

    def test_insufficient_contact_abstains(self):
        a=self.rng.normal(size=64);b=self.rng.normal(size=64);ex=np.zeros(64);ex[:19]=1
        _,_,changed,contact=incremental(self.g,self.original,a,b,self.ids,ex,.2)
        self.assertEqual(contact,19);self.assertEqual(changed,0)

    def test_locality_and_root_invariance(self):
        ex=np.zeros(64);ex[:40]=1
        oldparents={v:u for u,v in self.original['tree'].edges}
        for _ in range(10):
            a=self.rng.normal(size=64);b=self.rng.normal(size=64)
            tree,_,_,_=incremental(self.g,self.original,a,b,self.ids,ex,.2)
            self.assertEqual(set(tree),set(self.ids))
            self.assertEqual({v for v in tree if tree.in_degree(v)==0},{0,63})
            self.assertTrue(nx.is_directed_acyclic_graph(tree))
            self.assertTrue(nx.is_forest(tree.to_undirected()))
            for u,v in tree.edges:
                self.assertTrue(self.g.has_edge(u,v))
                self.assertGreater(self.original['distance'][v],self.original['distance'][u])
                if v>=40:self.assertEqual(oldparents[v],u)

    def test_nonzero_update_can_replace_edges_without_pruning(self):
        changed=[]
        for _ in range(20):
            a=self.rng.normal(size=64);b=self.rng.normal(size=64)
            tree,_,number,_=incremental(self.g,self.original,a,b,self.ids,np.ones(64),.2)
            self.assertEqual(tree.number_of_edges(),self.original['tree'].number_of_edges())
            changed.append(number)
        self.assertGreater(max(changed),0)


if __name__=='__main__':unittest.main(verbosity=2)
