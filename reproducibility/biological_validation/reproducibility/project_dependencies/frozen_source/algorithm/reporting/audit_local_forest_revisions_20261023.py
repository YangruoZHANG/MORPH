"""Verify and summarize development diagnostics without promoting any result."""
from pathlib import Path
import hashlib
import json
import platform
import importlib.metadata
import numpy as np
import pandas as pd
import networkx as nx

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/Forest_algorithm_diagnosis_20261023'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    v3=ROOT/'outputs/Local_multiroot_revision_v3_20261023'
    v4=ROOT/'outputs/Decoupled_state_graph_v4_20261023'
    supplied=pd.read_csv(ROOT/'data/选择的root/selected_roots_breast.csv')
    contract=pd.read_csv(v3/'IMMUTABLE_ROOT_CONTRACT.csv')
    assert np.array_equal(supplied[['x','y']].to_numpy(),contract[['fixed_x','fixed_y']].to_numpy())
    mapping=pd.read_csv(v3/'CELL_TO_LOCAL_UNIT.csv',dtype={'cell_name':str})
    units=pd.read_csv(v3/'LOCAL_UNITS.csv').set_index('node_id')
    assert not mapping.cell_name.duplicated().any()
    assert mapping.groupby('node_id').published_cell_type.nunique().max()==1
    assert units.n_cells.min()>=3
    assert mapping.groupby('node_id').size().equals(units.n_cells.rename(None))
    assert mapping.groupby('node_id').spatial_x.agg(lambda s: s.max()-s.min()).max()<=150
    assert mapping.groupby('node_id').spatial_y.agg(lambda s: s.max()-s.min()).max()<=150
    tree_count=0
    for folder in sorted(v4.glob('seed_*_lambda_*')):
        candidates=pd.read_csv(folder/'STATE_CANDIDATES.csv')
        allowed={tuple(sorted((int(r.source),int(r.target)))) for r in candidates.itertuples()}
        for path in folder.glob('*_EDGES.csv'):
            edges=pd.read_csv(path);nodes=pd.read_csv(path.with_name(path.name.replace('_EDGES','_NODES')))
            graph=nx.DiGraph();graph.add_nodes_from(nodes.node_id)
            graph.add_edges_from(edges[['source','target']].to_numpy(int))
            assert nx.is_arborescence(graph),(path,'not rooted directed tree')
            assert all(tuple(sorted((int(r.source),int(r.target)))) in allowed for r in edges.itertuples())
            assert all(units.loc[int(r.source),'identity']==units.loc[int(r.target),'identity'] for r in edges.itertuples())
            root_id=nodes.root_id.iloc[0];seed=int(contract.loc[contract.root_id.eq(root_id),'mapped_node'].iloc[0])
            assert graph.in_degree(seed)==0
            assert len(nx.descendants(graph,seed))==len(nodes)-1
            tau=nodes.set_index('node_id').pseudotime
            assert all(tau.loc[int(r.target)]>tau.loc[int(r.source)] for r in edges.itertuples())
            tree_count+=1
    protected={
        ROOT/'outputs/NicheForest_paper_frozen_candidate/P6_frozen_breast/phase_a/T0_STATE_NODE_ASSIGNMENTS.csv':'4796c9b527ec9d5c81d953af2a79e70f04971c84373b17739ed59f25d85cb019',
        ROOT/'outputs/NicheForest_paper_frozen_candidate/P6_frozen_breast/phase_d/M6_TFINAL_PRUNED.csv':'19148bc717edfe93dbc9f8c295e5533a69931b93b93735527472af3daa5ba988'}
    for path,expected in protected.items():assert sha(path)==expected,(path,'old P6 changed')
    stability=pd.read_csv(v4/'STABILITY.csv').query('spatial_lambda==0.1')
    summary=stability.groupby(['root_id','method'])[['support_jaccard','pseudotime_spearman']].median().reset_index()
    summary.to_csv(OUT/'PRIMARY_ORDER_STABILITY.csv',index=False)
    scores=pd.read_csv(v4/'HELDOUT_COMPARISON.csv').query('spatial_lambda==0.1')
    scores.groupby(['root_id','method'])[['heldout_R2','increment_vs_expression_space']].mean().to_csv(OUT/'PRIMARY_HELDOUT_PREDICTION.csv')
    pairs=pd.read_csv(v4/'PAIRED_CONSTRUCTOR_EFFECT.csv').query('spatial_lambda==0.1')
    pairs.groupby('root_id').SPT_minus_MSF_R2.agg(['mean','min','max']).to_csv(OUT/'PRIMARY_PAIRED_CONSTRUCTOR_EFFECT.csv')
    paths=[ROOT/'data/选择的root/selected_roots_breast.csv',
           ROOT/'outputs/NicheForest_paper_frozen_candidate/P6_frozen_breast/relation_input/event/synthetic.h5ad',
           ROOT/'outputs/Manuscript_method_biology_alignment_20261022/RAW_CELLS_WITH_PUBLISHED_ANNOTATIONS.csv',
           ROOT/'algorithm/experimental/rebuild_local_multiroot_forest_20261023.py',
           ROOT/'algorithm/experimental/test_decoupled_state_graph_20261023.py',
           ROOT/'algorithm/reporting/audit_local_forest_revisions_20261023.py',
           v3/'PROTOCOL.json',v4/'PROTOCOL.json',*protected]
    pd.DataFrame([{'path':str(p),'bytes':p.stat().st_size,'sha256':sha(p)} for p in paths]).to_csv(OUT/'SOURCE_MANIFEST.csv',index=False)
    environment={'python':platform.python_version(),'packages':{p:importlib.metadata.version(p) for p in ['numpy','pandas','scipy','scikit-learn','networkx','anndata']}}
    (OUT/'ENVIRONMENT.json').write_text(json.dumps(environment,indent=2))
    result={'qa_pass':True,'v4_directed_trees_checked':tree_count,'canonical_input_root_coordinates_unchanged':True,
            'old_P6_hashes_unchanged':True,'promoted_to_final':False,'publication_ready':False,
            'positive_finding':'Rooted shortest paths improve gene-split order stability over matched MST in this diagnostic.',
            'unmet':'No consistent additional heldout prediction benefit; initial-state biological validity, lineage direction and an unsupervised identity gate are not established.',
            'scope':'Annotation-assisted development diagnostics; not a complete replacement for state/branch reconstruction or formal scoring.'}
    (OUT/'DECISION.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
