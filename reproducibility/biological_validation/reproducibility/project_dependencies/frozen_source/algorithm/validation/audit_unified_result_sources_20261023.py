"""Check graph/enrichment/annotation dependencies before assembling a release."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
P6=ROOT/'outputs/NicheForest_paper_frozen_candidate/P6_frozen_breast'
P8=ROOT/'outputs/NicheForest_paper_frozen_candidate/P8_breast_biological_validation'
P9=ROOT/'outputs/NicheForest_paper_frozen_candidate/P9_multitree_vs_singletree'
BIO=ROOT/'outputs/Manuscript_method_biology_alignment_20261022'
OUT=ROOT/'outputs/Unified_result_candidate_20261023_v2'
OUT.mkdir(exist_ok=True)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
checks=[]
def check(name,value,detail):
    checks.append({'check':name,'passed':bool(value),'detail':detail})
    if not value:raise AssertionError(name)
nodes=pd.read_csv(P6/'phase_a/T0_STATE_NODE_ASSIGNMENTS.csv')
edges=pd.read_csv(P6/'phase_a/T0_FINE_TRAJECTORY_EDGES.csv')
units=set(nodes.unit_id);keys=['root_id','unit_id']
roots=nodes.loc[nodes.is_root.astype(str).str.lower().eq('true')].set_index('root_id').unit_id.to_dict()
check('exact_roots',roots=={'R0':'MC1011','R1':'MC0241','R2':'MC2015'},roots)
check('structure_counts',len(units)==883 and len(edges)==974 and nodes.branch_id.nunique()==7,'883 unique nodes;974 edges;7 branches')
for row in pd.read_csv(P8/'P8_INPUT_MANIFEST.csv').itertuples():
    p=Path(row.file)
    check('P8_input_'+p.name,p.is_file() and sha(p)==row.sha256,'Matches stored enrichment input hash')
steps=pd.read_csv(P8/'P8_STEP_ASSIGNMENTS.csv')
joined=nodes.merge(steps,on=keys,suffixes=('_tree','_P8'),validate='one_to_one')
check('P8_all_node_rows',len(joined)==len(nodes)==len(steps),'All 977 root-node rows represented')
check('P8_pseudotime',np.allclose(joined.pseudotime_tree,joined.pseudotime_P8,atol=1e-12),'No pseudotime substitution')
check('P8_branches_states',joined.branch_id_tree.eq(joined.branch_id_P8).all() and joined.state_id_tree.eq(joined.state_id_P8).all(),'Enrichment uses the same branch and state assignments')
p9=pd.read_csv(P9/'P9_FROZEN_MULTITREE_SINGLE_ROW_ASSIGNMENTS.csv')
check('P9_same_universe',set(p9.unit_id)==units and len(p9)==883,'Same 883 unique metacells')
p9join=nodes.merge(p9,on=keys,validate='one_to_one',suffixes=('_tree','_P9'))
check('P9_assignment_and_time',len(p9join)==883 and p9join.branch_id.eq(p9join.program_id).all() and np.allclose(p9join.pseudotime_tree,p9join.pseudotime_P9,atol=1e-12),'Root-specific selection preserves original branch/time')
identity=pd.read_csv(BIO/'METACELL_PUBLISHED_TYPE_FRACTIONS.csv')
check('all_nodes_have_published_identity',units.issubset(set(identity.metacell_id)),'Original-study annotation mapping covers every retained metacell')
baseline=ROOT/'outputs/Matched_metacell_baselines_20261023'
for seed in [202610230,202610231,202610232]:
    for r in ['R0','R1','R2']:
        inp=pd.read_csv(baseline/str(seed)/r/'EXACT_INPUT_AND_ROOT.csv')
        check(f'matched_input_{seed}_{r}',set(inp.unit_id)==set(nodes.loc[nodes.root_id.eq(r),'unit_id']) and inp.loc[inp.is_root.astype(str).str.lower().eq('true'),'unit_id'].tolist()==[roots[r]],'Same metacell set and exact anchor; no raw-cell sampling')
registry={
 'release_kind':'UNIFIED_RESULT_CANDIDATE_NOT_PAPER_FINAL_PASS',
 'single_primary_tree_source':str(P6.relative_to(ROOT)).replace('\\','/'),
 'original_tree_computed':'2026-08-12','isolated_reproduction':'2026-10-22','cell_annotation_and_context_update':'2026-10-23',
 'roots':roots,'n_unique_metacells':883,'n_fine_edges':974,'n_branches':7,'n_logical_states':21,
 'Figure1':'P6 graph and verified cells; D is matched metacell supplied-root baseline analysis, not older raw-cell plots',
 'Figure2':'Same P6 memberships, graph, pseudotime and official zero-call relation results',
 'Figure4':'P8/P9 inputs hash-matched to that same P6 graph, with post hoc published cell types',
 'Figure3':'Out of scope; prior approved panel retained, teammate handles revisions',
 'heldout_experiment':'Separate conditional validation; no successor graph promoted',
 'old_raw_cell_comparison':'Not used in revised Figure1D; retained on disk as historical exploratory output',
 'scientific_status':'Original P12 paper-ready FAIL preserved; all-source consistency PASS does not mean biological-lineage accuracy PASS',
 'canonical_hashes':{p.name:sha(p) for p in [P6/'phase_a/T0_STATE_NODE_ASSIGNMENTS.csv',P6/'phase_a/T0_FINE_TRAJECTORY_EDGES.csv',P6/'phase_a/P6_FROZEN_SOFT_MEMBERSHIP.csv']},
 'checks':checks,
}
(OUT/'SINGLE_SOURCE_REGISTRY.json').write_text(json.dumps(registry,ensure_ascii=False,indent=2),encoding='utf-8')
pd.DataFrame(checks).to_csv(OUT/'SOURCE_ALIGNMENT_CHECKS.csv',index=False)
print('All source checks passed:',len(checks),flush=True)
