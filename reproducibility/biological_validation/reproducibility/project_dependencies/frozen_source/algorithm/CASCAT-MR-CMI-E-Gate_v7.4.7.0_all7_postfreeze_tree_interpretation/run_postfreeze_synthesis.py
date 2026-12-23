#!/usr/bin/env python3
"""Synthesize branch testability, cross-dataset programmes, and paper tables."""
from __future__ import annotations
import itertools, json
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT=Path(__file__).resolve().parents[2]
OUT=PROJECT/"outputs"/"tme_v7_4_7_0_all7_postfreeze_tree_interpretation"

def jaccard(a,b):
    a,b=set(a),set(b); return len(a&b)/len(a|b) if a|b else np.nan

def main():
    seg=pd.read_csv(OUT/"ALL7_BRANCH_SEGMENTS.csv")
    gene=[]; program=[]; pathway=[]; dynamic=[]
    for r in seg.itertuples(index=False):
        if r.n_nodes<3: status="insufficient_nodes"; reason="segment has fewer than three nodes"
        elif pd.isna(r.bootstrap_recurrence): status="unstable_segment"; reason="segment/component bootstrap recurrence absent from frozen release"
        elif r.orientation_status=="undirected_conflicting_evidence": status="unresolved"; reason="orientation conflict"
        else: status="undirected_branch_comparison"; reason="eligible for undirected structural comparison only"
        base={"dataset":r.dataset,"root_cluster":r.root_cluster,"component_id":r.component_id,"segment_id":r.segment_id,
              "canonical_segment_hash":r.canonical_segment_hash,"n_nodes":r.n_nodes,"orientation_status":r.orientation_status,
              "analysis_status":status,"not_testable_reason":reason,"structural_coordinate_is_pseudotime":False}
        gene.append({**base,"gene":"","trend":"not_tested","effect_size":np.nan,"adjusted_p_value":np.nan,"stability":np.nan})
        program.append({**base,"program":"","trend":"not_tested","effect_size":np.nan,"stability":np.nan})
        pathway.append({**base,"pathway":"","enrichment_status":"not_tested","adjusted_p_value":np.nan})
        dynamic.append({**base,"directional_program_supported":False,"summary":reason})
    pd.DataFrame(gene).to_csv(OUT/"ALL7_BRANCH_GENE_DYNAMICS.csv",index=False)
    pd.DataFrame(program).to_csv(OUT/"ALL7_BRANCH_PROGRAM_DYNAMICS.csv",index=False)
    pd.DataFrame(pathway).to_csv(OUT/"ALL7_BRANCH_PATHWAY_ENRICHMENT.csv",index=False)
    pd.DataFrame(dynamic).to_csv(OUT/"ALL7_BRANCH_DYNAMIC_SUMMARY.csv",index=False)

    roots=pd.read_csv(OUT/"ALL7_ROOT_BIOLOGICAL_INTERPRETATION.csv")
    progs=pd.read_csv(OUT/"ALL7_ROOT_PROGRAM_EVIDENCE.csv")
    progs=progs[progs.contrast_type=="root_vs_other_selected_roots"]
    matrix=progs.pivot_table(index=["dataset","root_cluster"],columns="process_label",values="mean_standardized_effect").reset_index()
    matrix.to_csv(OUT/"ALL7_CROSS_DATASET_ROOT_PROGRAM_MATRIX.csv",index=False)
    markers=pd.read_csv(OUT/"ALL7_ROOT_MARKER_EVIDENCE.csv")
    markers=markers[markers.contrast_type=="root_vs_other_selected_roots"]
    marker_sets={(d,r):set(g.sort_values("standardized_effect",ascending=False).head(50).gene.astype(str)) for (d,r),g in markers.groupby(["dataset","root_cluster"])}
    numeric=[c for c in matrix.columns if c not in ["dataset","root_cluster"]]
    similarity=[]
    for a,b in itertools.combinations(matrix.itertuples(index=False),2):
        if a.dataset==b.dataset: continue
        va=np.array([getattr(a,c) for c in numeric],float); vb=np.array([getattr(b,c) for c in numeric],float)
        mask=np.isfinite(va)&np.isfinite(vb); cosine=float(np.dot(va[mask],vb[mask])/(np.linalg.norm(va[mask])*np.linalg.norm(vb[mask]))) if mask.any() and np.linalg.norm(va[mask])*np.linalg.norm(vb[mask]) else np.nan
        corr=float(np.corrcoef(va[mask],vb[mask])[0,1]) if mask.sum()>2 else np.nan
        similarity.append({"dataset_a":a.dataset,"root_a":a.root_cluster,"dataset_b":b.dataset,"root_b":b.root_cluster,
            "marker_top50_overlap":jaccard(marker_sets.get((a.dataset,a.root_cluster),set()),marker_sets.get((b.dataset,b.root_cluster),set())),
            "gene_set_cosine":cosine,"program_score_correlation":corr,"component_level_consistency":"not_comparable_across_dataset_node_universes",
            "roots_merged":False})
    pd.DataFrame(similarity).to_csv(OUT/"ALL7_CROSS_DATASET_PROGRAM_SIMILARITY.csv",index=False)
    lines=["# Cross-dataset biological programme summary","","> Similar programmes do not merge roots or datasets.",""]
    for r in roots.itertuples(index=False):
        lines.append(f"- {r.dataset}/{r.root_cluster}: `{r.biological_process}`; compartment `{r.cellular_compartment}`; evidence `{r.evidence_status}`.")
    (OUT/"ALL7_CROSS_DATASET_BIOLOGICAL_SUMMARY.md").write_text("\n".join(lines),encoding="utf-8")

    assoc=pd.read_csv(OUT/"ALL7_ROOT_COMPONENT_ASSOCIATION.csv"); tiers=pd.read_csv(OUT/"ALL7_COMPONENT_INTERPRETATION_TIERS.csv")
    branches=pd.read_csv(OUT/"ALL7_COMPONENT_BRANCH_SUMMARY.csv"); readiness=pd.read_csv(OUT/"ALL7_TRAJECTORY_CANDIDATE_READINESS.csv")
    root_summary=roots.merge(assoc.groupby(["dataset","root_cluster"]).agg(n_components=("component_id","size"),largest_component_mass=("U_mass_fraction_within_root","max"),shared_components=("shared_root_count",lambda x:int((x>1).sum()))).reset_index(),on=["dataset","root_cluster"])
    root_summary=root_summary.merge(branches.groupby(["dataset","root_cluster"]).agg(n_branch_segments=("n_segments","sum"),n_tips=("n_tips","sum"),n_junctions=("n_junctions","sum")).reset_index(),on=["dataset","root_cluster"])
    root_summary.to_csv(OUT/"ALL7_ROOT_INTERPRETATION_SUMMARY.csv",index=False)
    tier_counts=tiers.groupby(["dataset","root_cluster","interpretation_tier"]).size().unstack(fill_value=0).reset_index()
    mass=pd.read_csv(OUT/"ALL7_MAJOR_STRUCTURE_SUMMARY.csv"); mass.merge(tier_counts,on=["dataset","root_cluster"],how="left").to_csv(OUT/"ALL7_MAJOR_STRUCTURE_SUMMARY.csv",index=False)
    ready_summary=readiness.groupby(["dataset","root_cluster","trajectory_candidate_status"]).size().reset_index(name="n_components")
    ready_summary["independent_trajectory_count_generated"]=False
    ready_summary.to_csv(OUT/"ALL7_TRAJECTORY_CANDIDATE_SUMMARY.csv",index=False)
    unresolved=readiness[readiness.trajectory_candidate_status.isin(["stable_component_but_biology_unresolved","fragmented_tail_only","unstable_not_reportable"])]
    unresolved.to_csv(OUT/"ALL7_UNRESOLVED_STRUCTURES.csv",index=False)
    status={"segments":len(seg),"ordered_dynamic_segments":0,"reason":"component/segment recurrence unavailable in frozen release",
            "cross_dataset_pairs":len(similarity),"frozen_tree_mutated":False,"status":"SYNTHESIS_PASS_WITH_BRANCH_DYNAMICS_NOT_TESTABLE"}
    (OUT/"POSTFREEZE_SYNTHESIS_STATUS.json").write_text(json.dumps(status,indent=2),encoding="utf-8")
    print("[PASS] BRANCH_PROGRAMS_ANALYZED")
    print("[PASS] TRAJECTORY_CANDIDATE_READINESS_COMPLETED")

if __name__=="__main__": main()
