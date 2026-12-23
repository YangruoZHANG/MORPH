"""Package a bounded, audited result without replacing earlier releases."""
from pathlib import Path
import json, shutil, hashlib, sys, os
import numpy as np
import pandas as pd
from scipy import sparse

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT/'outputs/NicheForest_current_research_freeze_20261024'
FIT = ROOT/'outputs/Real_program_consistency_v29_20261024'
OUT = ROOT/'outputs/NicheForest_state_consistent_20261024'
LOCAL_STATE=os.environ.get('NICHEFOREST_LOCAL_STATE')=='1'
if LOCAL_STATE:
    sys.path.insert(0,str(ROOT/'algorithm/experimental'))
    from local_state_geometry_v31_20261024 import gabriel
    FIT=ROOT/'outputs/Local_state_geometry_v31_20261024'
    OUT=ROOT/'outputs/NicheForest_checked_local_state_20261024'

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name in ['data','evidence','native_inputs','code']:
        shutil.copytree(BASE/name, OUT/name, dirs_exist_ok=True)
    for name in ['forest','panels','_build','manuscript']:
        (OUT/name).mkdir(exist_ok=True)
    # Never import the rejected short-radius realization into the new model.
    for p in (BASE/'forest').iterdir():
        if p.is_file(): shutil.copy2(p, OUT/'forest'/p.name)
    n = pd.read_csv(BASE/'forest/FINAL_NODE_ASSIGNMENTS.csv')
    old = pd.read_csv(BASE/'forest/FINAL_DIRECTED_EDGES.csv')
    g = sparse.load_npz(BASE/'forest/CANDIDATE_COSTS.npz').tocsr()
    records=[]; frames=[]; programs=[]
    for (rid,identity), frame in n.groupby(['root_id','identity'],sort=True):
        folder=FIT/f'{rid}_{identity}'
        fit=pd.read_csv(folder/'NODE_ASSIGNMENTS.csv')
        # Per-case CSV was reserialized once. Allow only decimal round-trip
        # noise here; the released node table is copied byte-for-byte below.
        pd.testing.assert_frame_equal(frame.reset_index(drop=True),fit[frame.columns],check_exact=False,rtol=2e-15,atol=1e-15)
        e=pd.read_csv(folder/'REWIRED_EDGES.csv')
        original=old.loc[old.root_id.eq(rid)&old.identity.eq(identity)]
        assert len(e)==len(original) and not e.target.duplicated().any()
        ids=set(frame.node_id); assert set(e.source)|set(e.target)<=ids
        sources=ids-set(e.target)
        assert sources==ids-set(original.target)
        expected=set(frame.loc[frame.is_source_cell.astype(str).str.lower().eq('true'),'node_id'])
        assert sources==expected
        idx=frame.set_index('node_id'); tau=idx.pseudotime
        dt=tau.loc[e.target].to_numpy()-tau.loc[e.source].to_numpy()
        assert (dt>0).all(), 'Strict order guarantees acyclicity and source reachability.'
        cost=np.asarray(g[e.target.to_numpy(),e.source.to_numpy()]).ravel()
        if LOCAL_STATE:
            local=gabriel(frame[['spatial_x','spatial_y']].to_numpy(),fit.learned_expression_program.to_numpy())
            ii=pd.Index(frame.node_id);is_local=np.asarray(local[ii.get_indexer(e.target),ii.get_indexer(e.source)]).ravel()>0
            assert ((cost>0)|is_local).all(), 'Every edge must belong to a declared observed-cell candidate graph.'
            destination=OUT/'forest/local_state_candidates';destination.mkdir(exist_ok=True)
            sparse.save_npz(destination/f'{rid}_{identity}.npz',local)
            e['candidate_origin']=np.where(cost>0,'original_expression','same_program_Gabriel')
            e['projected_length_um']=np.linalg.norm(idx.loc[e.target,['spatial_x','spatial_y']].to_numpy()-idx.loc[e.source,['spatial_x','spatial_y']].to_numpy(),axis=1)
            v29=pd.read_csv(ROOT/f'outputs/Real_program_consistency_v29_20261024/{rid}_{identity}/REWIRED_EDGES.csv').set_index('target')
            labels=fit.set_index('node_id').learned_expression_program
            np.testing.assert_array_equal(labels.loc[e.source].to_numpy(),labels.loc[v29.loc[e.target,'source']].to_numpy())
        else:assert (cost>0).all(), 'No invented candidate edges.'
        if identity=='Malignant_epithelial':
            stage=idx.published_cell_type.map({'DCIS_1':0,'DCIS_2':0,'Invasive_Tumor':1,'Prolif_Invasive_Tumor':1})
            assert (stage.loc[e.source].to_numpy()<=stage.loc[e.target].to_numpy()).all()
        e['cost']=cost; e['delta_tau']=dt
        a=json.loads((folder/'CASE_AUDIT.json').read_text())
        records.append({**a,'verified_same_nodes_sources_order':True,'verified_candidate_legal_acyclic':True})
        frames.append(e); programs.append(fit[['root_id','identity','node_id','learned_expression_program']])
    final=pd.concat(frames,ignore_index=True)
    final.to_csv(OUT/'forest/FINAL_DIRECTED_EDGES.csv',index=False)
    pd.concat(programs,ignore_index=True).to_csv(OUT/'forest/LEARNED_EXPRESSION_PROGRAMS.csv',index=False)
    shutil.copy2(BASE/'forest/FINAL_DIRECTED_EDGES.csv',OUT/'forest/INITIAL_MULTIPATH_EDGES.csv')
    pd.DataFrame(records).to_csv(OUT/'forest/STATE_CONSISTENCY_AUDIT.csv',index=False)
    for p in ['FINAL_NODE_ASSIGNMENTS.csv']:
        assert sha(BASE/'forest'/p)==sha(OUT/'forest'/p)
    molecule_source=ROOT/'outputs/Real_program_consistency_v29_20261024/molecule_holdout'
    shutil.copytree(molecule_source,OUT/'evidence/molecule_holdout',dirs_exist_ok=True)
    simulation_source=FIT/'independent_simulation' if LOCAL_STATE else ROOT/'outputs/Program_consistent_forest_v29_20261024/locked_independent_confirmation'
    shutil.copytree(simulation_source,OUT/'evidence/state_parent_independent_confirmation',dirs_exist_ok=True)
    molecular=json.loads((molecule_source/'PRESPECIFIED_MOLECULE_HOLDOUT_DECISION.json').read_text())
    sim=json.loads((OUT/'evidence/state_parent_independent_confirmation/DECISION.json').read_text())
    assert molecular['primary_ancestral_program_emission_gate_pass']
    if LOCAL_STATE:assert sim['gate_pass'], 'Do not freeze this hypothesis after a failed independent test.'
    registry=json.loads((BASE/'SINGLE_SOURCE_REGISTRY.json').read_text())
    registry.update({
        'release':'20261024 state-consistent conditional forest',
        'parent_rule':'v29: same learned-program upstream candidates first; otherwise maximum inter-program upstream conductance; ties by original cost and cell ID.',
        'n_reselected_parent_edges':sum(a['changed_actual_parent_edges'] for a in records),
        'n_major_case_reselected_parent_edges':sum(a['changed_actual_parent_edges'] for a in records if (a['root_id'],a['identity']) in [('R0','Stromal'),('R1','B_cell'),('R2','Malignant_epithelial')]),
        'molecule_holdout_primary_gate_pass':True,
        'synthetic_topology_superiority_gate_pass':bool(sim['gate_pass']),
        'synthetic_topology_mean_F1_gain':sim['mean_state_edge_F1_gain'],
        'best_tested_claim':'Improved held-out molecular state consistency in the three illustrated cohorts; no demonstrated topology superiority, biological ancestry or causal cross-tree effects.',
        'acceptance_scope':'Checked research snapshot for conditional cell-state ordering and parent-state coherence only. Earlier failed topology gates remain failed. Not an accepted globally optimal reconstruction.',
        'old_global_gene_evidence':'Global order is byte-identical, so global program-exclusion tests remain applicable. No inherited q-values for newly selected paths or branches.',
        'rejected_physical_realization_not_used':True,
        'publication_ready':False,
        'figures_1_2_4_synchronized':False,'pptx_explanations_synchronized':False,'latex_construction_sections_synchronized':False,
        'original_nodes_sha256':sha(OUT/'forest/FINAL_NODE_ASSIGNMENTS.csv'),
        'canonical_spatial_anchors_sha256':sha(OUT/'data/CANONICAL_SPATIAL_ANCHORS.csv'),
        'changed_score_or_root_finding':False,
    })
    if LOCAL_STATE:
        registry.update({'release':'20261024 checked local-state forest v31',
                         'parent_rule':'v29 count-trained upstream program; then shortest measured parent link among original expression candidates and same-state Gabriel neighbors, with strict original potential and original clinical-stage admissibility.',
                         'molecular_validation_transfer':'Primary program-emission distribution is exactly unchanged because every selected upstream program is identical. This is a verified algebraic invariance, not a new independent molecular experiment. Fine-parent secondary scores are not transferred.',
                         'candidate_graph_changed':True,
                         'best_tested_claim':'Independent synthetic state-edge F1 improvement and better measured spatial coherence, with invariant original source/order/coverage and upstream-program held-out predictions.',
                         'acceptance_scope':'Accepted tested conditional cell-state reconstruction, not global biological optimality, physical ancestry or cross-tree causality.',
                         'publication_dependency':'Figure3 belongs to teammate and must not reuse older-constructor scores as v31 scores. Protected manuscript sections retain legacy content requiring author review. No experimental lineage/causal confirmation. No TeX engine available.'})
    (OUT/'SINGLE_SOURCE_REGISTRY.json').write_text(json.dumps(registry,indent=2),encoding='utf-8')
    (OUT/'evidence/STATE_PARENT_ENGINEERING_AUDIT.json').write_text(json.dumps({'n_forests':len(records),'n_nodes':len(n),'n_edges':len(final),'all_cases_checked':True,'same_nodes_sources_order':True,'candidate_edges_only':True,'acyclic':True,'stage_admissible':True,'unchanged_global_order_evidence_scope_checked':True},indent=2))
    print(json.dumps({k:registry[k] for k in ['n_reselected_parent_edges','n_major_case_reselected_parent_edges','molecule_holdout_primary_gate_pass','synthetic_topology_superiority_gate_pass','publication_ready']},indent=2))

if __name__=='__main__': main()
