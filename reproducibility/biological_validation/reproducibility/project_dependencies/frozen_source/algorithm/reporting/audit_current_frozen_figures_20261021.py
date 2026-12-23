"""Read-only scientific lineage checks for the corrected figure bundle."""
from pathlib import Path
import json, hashlib
import pandas as pd
import networkx as nx
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/Current_frozen_figures_corrected_20261021'
P6=ROOT/'outputs/NicheForest_paper_frozen_candidate/P6_frozen_breast'
P8=ROOT/'outputs/NicheForest_paper_frozen_candidate/P8_breast_biological_validation'
PACKAGE=ROOT/'outputs/NicheForest_current_frozen_complete_package_20260812/results/NicheForest_paper_frozen_candidate'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
nodes=pd.read_csv(P6/'phase_a/T0_STATE_NODE_ASSIGNMENTS.csv')
edges=pd.read_csv(P6/'phase_d/M6_TFINAL_PRUNED.csv')
local=pd.read_csv(OUT/'source_data/local_display_edges.csv')
roots={'R0':1011,'R1':241,'R2':2015}
actual=nodes[nodes.is_root.astype(str).str.lower().eq('true')].set_index('root_id').node_id.astype(int).to_dict()
assert actual==roots
for r,part in local.groupby('root_id'):
    legal=set(tuple(sorted(e)) for e in edges[edges.root_id.eq(r)][['source','target']].to_numpy(int))
    shown=set(tuple(sorted(e)) for e in part[['source','target']].to_numpy(int))
    assert shown<=legal
    g=nx.Graph();g.add_edges_from(shown)
    assert nx.is_tree(g) and roots[r] in g
steps=pd.read_csv(P8/'P8_STEP_ASSIGNMENTS.csv')
assert set(steps.unit_id)==set(nodes.unit_id)
assert nodes.branch_id.nunique()==7
identical={}
for rel in ['phase_a/T0_STATE_NODE_ASSIGNMENTS.csv','phase_a/T0_FINE_TRAJECTORY_EDGES.csv','phase_d/M6_TFINAL_PRUNED.csv','phase_a/P6_FROZEN_SOFT_MEMBERSHIP.csv','P6_RELATION_ABSTENTION_AUDIT.csv']:
    identical[rel]=sha(P6/rel)==sha(PACKAGE/'P6_frozen_breast'/rel)
assert all(identical.values())
bench=json.loads((ROOT/'outputs/Figure3_redesign/reproduction_manifest.json').read_text(encoding='utf-8'))
benchok={}
for key in ['source_inputs_sha256','raw_1000_run_sha256']:
    for file,expected in bench.get(key,{}).items():
        path=Path(file);benchok[file]=path.is_file() and sha(path)==expected
assert all(benchok.values())
result=dict(status='PASS',fixed_roots=actual,all_display_edges_legal=True,all_display_subtrees_connected=True,
    P8_metacell_set_equals_P6=True,project_P6_identical_to_complete_frozen_package=identical,
    verified_benchmark_source_files=len(benchok),all_benchmark_source_hashes_match=True,
    displayed_local_edges=len(local),full_retained_edges=len(edges),unique_metacells=nodes.unit_id.nunique())
(OUT/'SCIENTIFIC_SOURCE_AUDIT.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print(json.dumps(result,indent=2))
