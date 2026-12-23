"""Keep algorithm-development decisions separate from the manuscript release."""
from pathlib import Path
import json,hashlib
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/Coupled_forest_decision_20261023'


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    v6=ROOT/'outputs/Count_aware_state_forest_v6_20261023'
    v7=ROOT/'outputs/External_field_coupling_v7_20261023'
    v8=ROOT/'outputs/Coupled_parent_replacement_v8_20261023'
    v9=ROOT/'outputs/Incremental_local_rewiring_v9_20261023'
    stability=pd.read_csv(v6/'CELL_SUBSAMPLE_STABILITY.csv')
    stability.groupby(['root_id','identity','method'])[['support_jaccard','pseudotime_spearman']].median().to_csv(OUT/'MATCHED_ORDER_STABILITY.csv')
    context=pd.read_csv(v7/'ALL_CONTEXT_TESTS.csv')
    discovered=context.loc[context.candidate_relation].copy()
    discovered['positive_absolute_CV_R2']=discovered.context_CV_R2.gt(0)
    discovered.to_csv(OUT/'ALL_DISCOVERED_CONTEXT_CANDIDATES.csv',index=False)
    old=pd.read_csv(v8/'ALL_GENE_HELDOUT_REWIRING_TESTS.csv')
    local=pd.read_csv(v9/'ALL_GENE_HELDOUT_TESTS.csv')
    old.to_csv(OUT/'REJECTED_GLOBAL_REWIRING_GENE_TESTS.csv',index=False)
    local.to_csv(OUT/'LOCAL_INCREMENTAL_REWIRING_GENE_TESTS.csv',index=False)
    changes=pd.DataFrame([
      {'module':'Count-aware local state graph','decision':'Retain as development foundation, not frozen successor','evidence':'Matched-subset ordering stability improves; input identity and source semantics remain explicit'},
      {'module':'Cross-fitted external fields','decision':'Retain as exploratory predictive association module','evidence':'7 discovery candidates; only 1 has positive absolute spatial-CV R2'},
      {'module':'Total response residual reweighting (v8)','decision':'Reject','evidence':'Replaces 208-258 edges per heldout-gene fit, but only 1/7 genes improves against both T0 and source ablation; both pooled 95% CIs include zero'},
      {'module':'Incremental local source-only loss (v9)','decision':'Keep mathematical/integrity design; reject current biological T1 call','evidence':'Null-source objective recovers T0 exactly; real event has only 9 high-contact units, below predeclared minimum 20, so no edge is changed'},
      {'module':'Causal cancer-to-immune interpretation','decision':'Not supported by this experiment','evidence':'Tumor-associated fields improve some poor predictors but absolute spatial-CV R2 remains negative; no accepted topology update'},
      {'module':'UMAP separation','decision':'Display diagnostic only','evidence':'Not used to select model, source identities, root positions or accepted interactions'},
      {'module':'Formal artifacts','decision':'Do not overwrite','evidence':'No successor passes all method/biological/topological validation requirements; Fig3 remains untouched'}])
    changes.to_csv(OUT/'ALGORITHM_CHANGE_DECISIONS.csv',index=False)
    protected={
      ROOT/'outputs/NicheForest_paper_frozen_candidate/P6_frozen_breast/phase_a/T0_STATE_NODE_ASSIGNMENTS.csv':'4796c9b527ec9d5c81d953af2a79e70f04971c84373b17739ed59f25d85cb019',
      ROOT/'outputs/NicheForest_paper_frozen_candidate/P6_frozen_breast/phase_d/M6_TFINAL_PRUNED.csv':'19148bc717edfe93dbc9f8c295e5533a69931b93b93735527472af3daa5ba988'}
    for path,expected in protected.items():assert hashlib.sha256(path.read_bytes()).hexdigest()==expected
    paths=[ROOT/'algorithm/experimental/test_external_field_coupling_20261023.py',
           ROOT/'algorithm/experimental/test_coupled_parent_replacement_20261023.py',
           ROOT/'algorithm/experimental/test_incremental_local_rewiring_20261023.py',
           ROOT/'algorithm/experimental/test_incremental_rewiring_invariants_20261023.py',Path(__file__),
           v7/'PROTOCOL.json',v8/'PROTOCOL.json',v9/'PROTOCOL.json',
           ROOT/'data/选择的root/selected_roots_breast.csv',*protected]
    pd.DataFrame([{'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in paths]).to_csv(OUT/'SOURCE_HASHES.csv',index=False)
    decision={
      'final_release_complete':False,'publication_ready':False,'new_breast_T1_adopted':False,
      'n_primary_context_tests':int(context.radius_um.eq(200).sum()),
      'n_discovery_candidates':len(discovered),
      'n_candidates_with_positive_absolute_CV_R2':int(discovered.positive_absolute_CV_R2.sum()),
      'v8_development_acceptance':json.loads((v8/'DECISIONS.json').read_text()),
      'v9_development_acceptance':json.loads((v9/'DECISIONS.json').read_text()),
      'engineering_tests':'6/6 passed; nonzero updates can replace parents without pruning; no-source, no-contact and insufficient-contact limits return T0',
      'protected_P6_hashes_unchanged':True,'root_finder_modified':False,'formal_scorer_modified':False,
      'Fig3_modified':False,'figures_deck_manuscript_overwritten':False,
      'remaining':['Stable coarse branch reconstruction for any successor',
                   'Untouched simulation confirmation scored with the unchanged scoring definitions',
                   'Recomputed matched methods and biological/context evidence for one accepted result source',
                   'Only then synchronize Fig1/2/4, PPTX and construction Methods/Results'],
      'decision':'Do not select a model because it produces more edits, separates root colors or supplies desired causal stories. Stop this failed real-data coupling direction rather than tune to significance.'}
    (OUT/'DECISION.json').write_text(json.dumps(decision,indent=2))
    print(json.dumps({k:v for k,v in decision.items() if k not in ['v8_development_acceptance','v9_development_acceptance']},indent=2))


if __name__=='__main__':main()
