"""Adversarial spatial-dependence check and integrity audit for v6 development.

Cluster sign-flip tests supplement the original quadrant permutations; they do
not create new biological replicates or prove the root is a progenitor.
"""
from pathlib import Path
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[key]='2'
import sys
import json
import hashlib
import numpy as np
import pandas as pd
import anndata as ad
import networkx as nx
from scipy.stats import rankdata
from sklearn.preprocessing import StandardScaler

ROOT=Path(__file__).resolve().parents[2]
SRC=ROOT/'outputs/Count_aware_state_forest_v6_20261023'
OUT=SRC/'spatial_dependence_audit'
PROTOCOL={
 'purpose':'Stricter sensitivity check because quadrant permutations need not preserve fine-scale spatial dependence',
 'graph':'Use each saved leave-entire-panel-out graph/order, never substitute the full-data graph',
 'null_test':'Partial-rank score sum(a_i*b_i), aggregate by fixed spatial square blocks; 9999 Rademacher sign flips of whole block score contributions, plus-one two-sided p',
 'nuisance':'Rank-transformed log cell count, log measured panel depth, x and y; intercept',
 'block_sizes_um':[250,500,750], 'primary_block_size_um':500,
 'minimum_blocks':12,
 'multiple_testing':'Separate BH within each method and block scale over all testable panels and root/identity groups',
 'robust_evidence_rule':'State_SPT original effect>=0.3 and leave-one-gene sign agreement>=0.8, plus q<=0.1 at all three testable block scales; no relaxation for insufficient blocks',
 'interpretation':'Exploratory spatially dependent association checks in one section. Cluster exchangeability is an assumption, not biological replication.',
 'promotion':'Never automatically promote to a publication-ready method',
 'seed':202610275}


def bh(values):
    values=np.asarray(values);order=np.argsort(values);out=np.empty(len(values))
    out[order]=np.minimum.accumulate((values[order]*len(values)/np.arange(1,len(values)+1))[::-1])[::-1]
    return np.minimum(out,1)


def main():
    OUT.mkdir(exist_ok=True,parents=True);pp=OUT/'PROTOCOL.json'
    if pp.exists():assert json.loads(pp.read_text())==PROTOCOL
    else:pp.write_text(json.dumps(PROTOCOL,indent=2))
    print('protocol',hashlib.sha256(pp.read_bytes()).hexdigest(),flush=True)
    data=ad.read_h5ad(ROOT/'outputs/Local_multiroot_revision_v3_20261023/LOCAL_COUNTS.h5ad')
    counts=data.X.toarray();obs=pd.read_csv(ROOT/'outputs/Local_multiroot_revision_v3_20261023/LOCAL_UNITS.csv').set_index('node_id')
    mapping=pd.read_csv(ROOT/'outputs/Local_multiroot_revision_v3_20261023/CELL_TO_LOCAL_UNIT.csv',dtype={'cell_name':str})
    assert not mapping.cell_name.duplicated().any()
    assert mapping.groupby('node_id').published_cell_type.nunique().max()==1
    log=np.log1p(counts/np.maximum(counts.sum(1,keepdims=True),1)*1e4);z=np.zeros(log.shape)
    for ident in obs.identity.unique():
        ii=np.flatnonzero(obs.identity.to_numpy()==ident);z[ii]=StandardScaler().fit_transform(log[ii])
    cat=pd.read_csv(SRC/'PROGRAM_CATALOG.csv');trends=pd.read_csv(SRC/'ALL_LEAVE_PANEL_OUT_TRENDS.csv')
    manifests=pd.read_csv(SRC/'WITHHELD_GENE_MANIFEST.csv')
    rows=[];tree_count=0
    for index,program in enumerate(cat.itertuples()):
        name=program.family+'::'+program.gene_set
        target=[data.var_names.get_loc(g) for g in program.panel_genes.split(';') if g in data.var_names]
        assert set(data.var_names[target])==set(manifests.loc[manifests.program.eq(name),'withheld_gene'])
        score=z[:,target].mean(1)
        dest=SRC/'leave_panel_out'/f'program_{index:02d}'
        candidates=pd.read_csv(dest/'CANDIDATES.csv')
        allowed={tuple(sorted((int(r.source),int(r.target)))) for r in candidates.itertuples()}
        for nodefile in sorted(dest.glob('*_NODES.csv')):
            nodes=pd.read_csv(nodefile);edges=pd.read_csv(nodefile.with_name(nodefile.name.replace('_NODES','_EDGES')))
            method='State_SPT' if '_State_SPT_' in nodefile.name else 'Matched_Root_MSF'
            rid=nodefile.name.split('_')[0];ident=nodes.identity.iloc[0]
            ids=nodes.node_id.to_numpy(int);graph=nx.DiGraph()
            graph.add_nodes_from(ids);graph.add_edges_from(edges[['source','target']].to_numpy(int))
            assert nx.is_directed_acyclic_graph(graph) and nx.is_forest(graph.to_undirected())
            assert all(graph.in_degree(v)<=1 for v in graph)
            seeds=set(nodes.loc[nodes.is_region_seed,'node_id'])
            assert seeds=={v for v in graph if graph.in_degree(v)==0}
            assert all(tuple(sorted((int(r.source),int(r.target)))) in allowed for r in edges.itertuples())
            tau=nodes.set_index('node_id').pseudotime
            assert all(tau.loc[int(r.target)]>tau.loc[int(r.source)] for r in edges.itertuples())
            assert all(obs.loc[int(r.source),'identity']==obs.loc[int(r.target),'identity'] for r in edges.itertuples())
            tree_count+=1
            x=obs.loc[ids,['spatial_x','spatial_y']].to_numpy()
            cov=np.column_stack([np.log1p(obs.loc[ids,'n_cells']),np.log1p(counts[ids].sum(1)),x])
            cov=rankdata(cov,axis=0);cov=(cov-cov.mean(0))/np.maximum(cov.std(0),1)
            design=np.column_stack([np.ones(len(ids)),cov])
            a=rankdata(nodes.pseudotime);b=rankdata(score[ids])
            a-=design@np.linalg.lstsq(design,a,rcond=None)[0]
            b-=design@np.linalg.lstsq(design,b,rcond=None)[0]
            observed=abs(a@b)
            for block_size in PROTOCOL['block_sizes_um']:
                blocks=np.floor(x/block_size).astype(int)
                _,block_id=np.unique(blocks,axis=0,return_inverse=True)
                sums=np.bincount(block_id,weights=a*b);nblocks=len(sums)
                pv=np.nan
                if nblocks>=12:
                    rng=np.random.default_rng(202610275+index+block_size)
                    signs=rng.choice([-1,1],size=(9999,nblocks))
                    null=abs(signs@sums);pv=(1+(null>=observed).sum())/10000
                rows.append({'program':name,'root_id':rid,'identity':ident,'method':method,'block_size_um':block_size,
                             'n_blocks':nblocks,'n_nodes':len(ids),'cluster_signflip_p':pv})
    results=pd.DataFrame(rows);results['q_all_tests']=np.nan
    for _,group in results.groupby(['method','block_size_um']):
        valid=group.cluster_signflip_p.notna();ii=group.index[valid]
        results.loc[ii,'q_all_tests']=bh(group.loc[valid,'cluster_signflip_p'])
    results.to_csv(OUT/'ALL_SPATIAL_CLUSTER_TESTS.csv',index=False)
    robust=[]
    for key,group in results.groupby(['program','root_id','identity','method']):
        original=trends.loc[trends.program.eq(key[0])&trends.root_id.eq(key[1])&trends.identity.eq(key[2])&trends.method.eq(key[3])].iloc[0]
        passed=(len(group)==3 and group.q_all_tests.notna().all() and group.q_all_tests.le(.1).all()
                and abs(original.partial_rho)>=.3 and original.leave_one_gene_sign_agreement>=.8)
        robust.append({'program':key[0],'root_id':key[1],'identity':key[2],'method':key[3],
                       'partial_rho':original.partial_rho,'q_250':group.loc[group.block_size_um.eq(250),'q_all_tests'].iloc[0],
                       'q_500':group.loc[group.block_size_um.eq(500),'q_all_tests'].iloc[0],
                       'q_750':group.loc[group.block_size_um.eq(750),'q_all_tests'].iloc[0],
                       'robust_all_scales':bool(passed)})
    robust=pd.DataFrame(robust);robust.to_csv(OUT/'ROBUST_PROGRAM_EVIDENCE.csv',index=False)
    source_root=pd.read_csv(ROOT/'data/选择的root/selected_roots_breast.csv')
    roots=pd.read_csv(ROOT/'outputs/Root_region_state_forest_v5_20261023/CANONICAL_ROOTS.csv')
    assert np.array_equal(source_root[['x','y']].to_numpy(),roots[['x','y']].to_numpy())
    sources=[ROOT/'algorithm/experimental/root_region_state_forest_v5_20261023.py',
             ROOT/'algorithm/experimental/validate_count_aware_forest_v6_20261023.py',Path(__file__),
             SRC/'PROTOCOL.json',pp,ROOT/'data/选择的root/selected_roots_breast.csv']
    pd.DataFrame([{'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in sources]).to_csv(OUT/'SOURCE_HASHES.csv',index=False)
    decision={'integrity_checks_pass':True,'n_saved_leave_panel_out_forests_checked':tree_count,
              'canonical_root_coordinates_unchanged':True,'robust_SPT_programs':int((robust.method.eq('State_SPT')&robust.robust_all_scales).sum()),
              'robust_MSF_programs':int((robust.method.eq('Matched_Root_MSF')&robust.robust_all_scales).sum()),
              'promoted':False,'publication_ready':False,
              'unresolved':['biological initial-state validity','stable coarse branch topology','unseen synthetic comparison for changed constructor',
                            'scope agreement: state organization versus progenitor-descendant lineage']}
    (OUT/'DECISION.json').write_text(json.dumps(decision,indent=2))
    print(json.dumps(decision,indent=2),flush=True)
    print(robust.loc[robust.robust_all_scales].to_string(index=False),flush=True)


if __name__=='__main__':main()
