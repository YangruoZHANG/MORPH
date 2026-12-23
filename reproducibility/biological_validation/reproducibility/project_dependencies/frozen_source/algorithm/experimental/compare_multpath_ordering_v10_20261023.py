"""Prospective multipath ordering test; never promotes manuscript artifacts.

The discounted hitting potential is NOT DPT or CellRank. It tests the useful
idea of integrating paths rather than fixing T0's distances and orientation.
All fit functions receive counts, coordinates and supplied seeds only.
"""
import os
for k in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS']:
    os.environ[k] = '2'
from pathlib import Path
import sys
import json
import hashlib
import importlib.util
import numpy as np
import pandas as pd
import networkx as nx
import anndata as ad
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.stats import spearmanr
from validate_count_aware_forest_v6_20261023 import graph, matched_mst, root_graphs, SRC, ROOT

OUT = ROOT/'outputs/Multipath_ordering_v10_20261023'
PROTOCOL = {
 'status': 'Prospective development comparison, not a final release',
 'fixed': 'Same v6 count-aware candidates and root-region seeds; supports matched within each fit',
 'models': ['State_SPT','Matched_Root_MSF','Hitting_0.9','Hitting_0.97','Hitting_0.995'],
 'formula': 'h_seed=1; h_i=alpha sum_j P_ij h_j; tau=-log(h); W_ij=exp(-cost_ij^2); P=row_normalize(W)',
 'reconstruction': 'Each nonseed chooses highest-conductance neighbor with strictly larger h; independent new order, no T0-oriented DAG; seeds never receive edges',
 'null': 'No interaction inferred by this model; path changes cannot count as evidence of cross-tree causation',
 'breast': 'Ten within-unit 80% cell subsamples, seeds 202610280..289. Original fixed root coordinates. Stability assessed against each model full fit on common support.',
 'new_simulations': '12 simulator conditions x 3 independent seeds 202610290..292; 300 genes, 35 cells per edge, all conditions retained. True origins/time NEVER supplied to candidate graph or ordering. Supplied initial cells only, equal for every model.',
 'scope': 'Ordering/coverage constructor diagnostic, not the formal branch-ARI/state-edge-F1 benchmark and not a replacement for Fig3',
 'accept': 'Hitting candidate eligible only if median paired synthetic signed-root Spearman gain vs SPT >=0.02, no condition mean loss <-0.05, and breast median stability gain >=0.02 without any root/identity median loss <-0.05. No selection for visually separated roots.',
 'selection': 'No new outcome-dependent alpha/grid/gates; all five methods reported; if none eligible retain v6 SPT foundation, not automatically paper-ready',
}

def hitting_tree(g, item, alpha):
    ids = sorted(item['nodes']); ix = {u:i for i,u in enumerate(ids)}
    seeds = set(item['seeds']); rr=[];cc=[];vv=[]
    for u,v,e in g.subgraph(ids).edges(data=True):
        w = float(np.exp(-min(e['weight']**2,700)))
        rr.extend([ix[u],ix[v]]);cc.extend([ix[v],ix[u]]);vv.extend([w,w])
    w = sparse.csr_matrix((vv,(rr,cc)),shape=(len(ids),len(ids)))
    p = sparse.diags(1/np.maximum(np.asarray(w.sum(1)).ravel(),1e-300))@w
    si = np.array([ix[s] for s in sorted(seeds)],int)
    free=np.array([ix[u] for u in ids if u not in seeds],int)
    h=np.ones(len(ids))
    if len(free):
        h[free]=spsolve(sparse.eye(len(free),format='csr')-alpha*p[free][:,free],
                       alpha*np.asarray(p[free][:,si].sum(1)).ravel())
    assert np.isfinite(h).all() and (h>0).all() and (h<=1+1e-9).all()
    distance={u:float(-np.log(h[ix[u]])) for u in ids}
    tree=nx.DiGraph();tree.add_nodes_from(ids)
    for v in ids:
        if v in seeds:continue
        eligible=[u for u in g[v] if u in ix and h[ix[u]]>h[ix[v]]]
        assert eligible, ('no increasing potential neighbor',v)
        parent=min(eligible,key=lambda u:(g[u][v]['weight'],u))
        tree.add_edge(parent,v,**g[parent][v])
    assert nx.is_directed_acyclic_graph(tree)
    assert nx.is_forest(tree.to_undirected())
    assert {u for u in tree if tree.in_degree(u)==0}==seeds
    return {**item,'distance':distance,'tree':tree}

def models(g,item):
    result={'State_SPT':item,'Matched_Root_MSF':matched_mst(g,item)}
    for a in [.9,.97,.995]:result[f'Hitting_{a}']=hitting_tree(g,item,a)
    return result

def single_source(g,seed):
    d,paths=nx.single_source_dijkstra(g,int(seed),weight='weight')
    tree=nx.DiGraph();tree.add_nodes_from(d)
    for u,path in paths.items():
        if len(path)>1:tree.add_edge(path[-2],u,**g[path[-2]][u])
    return {'nodes':sorted(d),'distance':d,'tree':tree,'seeds':{int(seed)}}

def run():
    OUT.mkdir(exist_ok=True,parents=True)
    protocol=OUT/'PROTOCOL.json'
    if protocol.exists():assert json.loads(protocol.read_text())==PROTOCOL
    else:protocol.write_text(json.dumps(PROTOCOL,indent=2))
    print('protocol',hashlib.sha256(protocol.read_bytes()).hexdigest(),flush=True)
    data=ad.read_h5ad(SRC/'LOCAL_COUNTS.h5ad');counts=data.X.toarray()
    obs=pd.read_csv(SRC/'LOCAL_UNITS.csv').set_index('node_id')
    roots=pd.read_csv(ROOT/'outputs/Root_region_state_forest_v5_20261023/CANONICAL_ROOTS.csv')
    xy=obs[['spatial_x','spatial_y']].to_numpy();identity=obs.identity.to_numpy()
    g,_=graph(counts,xy,identity,np.arange(data.n_vars))
    full,_=root_graphs(g,obs,roots,150)
    reference={key:models(g,item) for key,item in full.items()}
    changes=[]
    for key,mm in reference.items():
        for name,item in mm.items():
            edges=pd.DataFrame([{'source':u,'target':v,'weight':e['weight']} for u,v,e in item['tree'].edges(data=True)])
            edges.to_csv(OUT/f'{key[0]}_{key[1]}_{name}_EDGES.csv',index=False)
            pd.DataFrame({'node_id':item['nodes'],'pseudotime':[item['distance'][i] for i in item['nodes']]}).to_csv(OUT/f'{key[0]}_{key[1]}_{name}_NODES.csv',index=False)
            changes.append({'root':key[0],'identity':key[1],'method':name,'nodes':len(item['nodes']),
                'edge_symmetric_difference_from_SPT':len(set(item['tree'].edges())^set(mm['State_SPT']['tree'].edges()))})
    pd.DataFrame(changes).to_csv(OUT/'FULL_FIT_TOPOLOGY_CHANGES.csv',index=False)
    from root_region_state_forest_v5_20261023 import sparse_aggregate
    raw=ad.read_h5ad(ROOT/'outputs/NicheForest_paper_frozen_candidate/P6_frozen_breast/relation_input/event/synthetic.h5ad')
    mapping=pd.read_csv(SRC/'CELL_TO_LOCAL_UNIT.csv',dtype={'cell_name':str})
    rawids=pd.Index(raw.obs_names.astype(str).str.replace('CELL_','',regex=False)).get_indexer(mapping.cell_name)
    assert (rawids>=0).all();stability=[]
    for seed in range(202610280,202610290):
        rng=np.random.default_rng(seed);keep=[]
        for _,group in mapping.groupby('node_id'):keep.extend(rng.choice(group.index,max(1,int(.8*len(group))),replace=False))
        keep=np.array(keep)
        c=sparse_aggregate(raw,rawids[keep],mapping.loc[keep,'node_id'].to_numpy(),len(obs))
        trial,_=graph(c,xy,identity,np.arange(data.n_vars));fits,_=root_graphs(trial,obs,roots,150)
        for key,mm in reference.items():
            other=models(trial,fits[key]) if key in fits else {}
            for name,item in mm.items():
                b=other.get(name);common=sorted(set(item['nodes'])&set(b['nodes'])) if b else []
                union=set(item['nodes'])|set(b['nodes']) if b else set(item['nodes'])
                stability.append({'seed':seed,'root':key[0],'identity':key[1],'method':name,
                 'support_jaccard':len(common)/len(union),'order_spearman':spearmanr([item['distance'][i] for i in common],[b['distance'][i] for i in common]).statistic if len(common)>=20 else np.nan})
        print('breast resample',seed,flush=True)
    pd.DataFrame(stability).to_csv(OUT/'BREAST_STABILITY.csv',index=False)
    source=ROOT/'outputs/Fig3_teammate_reproduction_20261015/NicheForest_Fig3_Reproduction/simulate/make_multiorigin_spatial.py'
    spec=importlib.util.spec_from_file_location('prospective_sim',source);sim=importlib.util.module_from_spec(spec);spec.loader.exec_module(sim)
    sys.path.insert(0,str(ROOT/'algorithm/validation'))
    from run_paper_baseline_adapter_smoke import roots_from_truth
    records=[];manifests=[]
    for condition,cfg in sim.grid_conditions():
        for seed in range(202610290,202610293):
            a=sim.simulate(name=condition,condition=condition,seed=seed,cells_per_edge=35,**cfg)
            dest=OUT/'prospective_simulations';dest.mkdir(exist_ok=True)
            fp=dest/f'{condition}_{seed}.h5ad';a.write_h5ad(fp)
            manifests.append({'condition':condition,'seed':seed,'file':str(fp),'sha256':hashlib.sha256(fp.read_bytes()).hexdigest()})
            xx=a.X.toarray() if sparse.issparse(a.X) else np.asarray(a.X)
            # No truth identities or time enter any inference call below.
            gg,_=graph(xx,a.obsm['spatial'],np.repeat('unknown',a.n_obs),np.arange(a.n_vars))
            supplied=roots_from_truth(a)
            for rid,cell in enumerate(supplied):
                fitted=models(gg,single_source(gg,a.obs_names.get_loc(cell)))
                # Truth starts here, downstream of frozen inference calls.
                truth_ids=np.flatnonzero(a.obs.origin.astype(str).to_numpy()==str(rid))
                for name,item in fitted.items():
                    ix=[i for i in truth_ids if i in item['distance']]
                    rho=spearmanr(a.uns['timecourse'][ix],[item['distance'][i] for i in ix]).statistic if len(ix)>=20 else np.nan
                    records.append({'condition':condition,'seed':seed,'root':rid,'method':name,'coverage':len(ix)/len(truth_ids),'signed_pseudotime_spearman':rho})
            print('prospective',condition,seed,flush=True)
    pd.DataFrame(records).to_csv(OUT/'PROSPECTIVE_ORDERING_RESULTS.csv',index=False)
    pd.DataFrame(manifests).to_csv(OUT/'PROSPECTIVE_DATA_MANIFEST.csv',index=False)
    b=pd.DataFrame(stability).pivot(index=['seed','root','identity'],columns='method',values='order_spearman')
    s=pd.DataFrame(records).pivot(index=['condition','seed','root'],columns='method',values='signed_pseudotime_spearman')
    decisions=[]
    for name in PROTOCOL['models'][2:]:
        ds=s[name]-s.State_SPT;db=b[name]-b.State_SPT
        cond=ds.groupby(level='condition').mean();units=db.groupby(level=['root','identity']).median()
        passed=bool(ds.median()>=.02 and cond.min()>=-.05 and db.median()>=.02 and units.min()>=-.05)
        decisions.append({'method':name,'median_simulated_order_gain':ds.median(),'worst_condition_mean_gain':cond.min(),'median_breast_stability_gain':db.median(),'worst_root_identity_median_gain':units.min(),'eligible':passed})
    pd.DataFrame(decisions).to_csv(OUT/'MODEL_DECISIONS.csv',index=False)
    print(pd.DataFrame(decisions).to_string(index=False),flush=True)

if __name__=='__main__':run()
