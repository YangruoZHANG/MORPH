#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Aggregate V3.2 final QC, readiness, saturation and review outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from annotate_truth_first_multicompartment_v3_2 import DATASETS


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path, low_memory=False)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def as_bool(value: object) -> bool:
    return value if isinstance(value, bool) else str(value).lower() in {"true", "1", "yes"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--output-root", default="outputs/truth_first_annotation_v3_2_multicompartment")
    args = parser.parse_args()
    project = Path(args.project_root).resolve()
    out = (project / args.output_root).resolve()
    master_rows, review_rows, readiness_rows = [], [], []
    concordance_all, discordance_all, purity_all, mixed_all = [], [], [], []
    program_all, bootstrap_all, threshold_all, loco_all, root_all = [], [], [], [], []
    saturation_rows, comparison_summary = [], []
    baseline = read_csv(out / "V3_1_BASELINE_ANOMALY_AUDIT.csv")
    v31_program_name = {
        "Epithelial": "Epithelial-like", "Myeloid": "Myeloid-like",
        "T_NK": "T/NK-like", "B_PLASMA": "B/plasma-like",
        "Stromal": "Fibroblast/stromal-like", "Endothelial": "Endothelial-like",
        "Mast": "Mast cell-like", "Perivascular": "Perivascular/smooth-muscle-like",
    }
    for dataset in DATASETS:
        ds = out / dataset
        qc = read_json(ds / f"{dataset}_annotation_qc_v3_2.json")
        nodes = read_csv(ds / f"{dataset}_node_annotations_v3_2.csv")
        identity = read_csv(ds / f"{dataset}_identity_score_audit_v3_2.csv")
        state = read_csv(ds / f"{dataset}_state_score_audit_v3_2.csv")
        edges = read_csv(ds / f"{dataset}_edge_transitions_v3_2.csv")
        comp = read_csv(ds / f"{dataset}_v3_1_vs_v3_2_node_comparison.csv")
        concordance = read_csv(ds / f"{dataset}_orthogonal_compartment_concordance_v3_2.csv")
        discordance = read_csv(ds / f"{dataset}_orthogonal_compartment_discordance_review.csv")
        purity = read_csv(ds / f"{dataset}_metacell_compartment_purity_v3_2.csv")
        mixed = read_csv(ds / f"{dataset}_mixed_compartment_decomposition_v3_2.csv")
        bootstrap = read_csv(ds / f"{dataset}_annotation_bootstrap_stability_v3_2.csv")
        threshold = read_csv(ds / f"{dataset}_threshold_sensitivity_audit_v3_2.csv")
        loco = read_csv(ds / f"{dataset}_leave_one_core_marker_out_v3_2.csv")
        roots = read_csv(ds / f"{dataset}_root_annotation_audit_v3_2.csv")
        for frame, target in [(concordance, concordance_all), (discordance, discordance_all), (purity, purity_all), (mixed, mixed_all), (state, program_all), (bootstrap, bootstrap_all), (threshold, threshold_all), (loco, loco_all), (roots, root_all)]:
            if not frame.empty:
                copy = frame.copy(); copy.insert(0, "dataset", dataset) if "dataset" not in copy else None; target.append(copy)
        for scope, audit in [("identity", identity), ("state", state)]:
            for program, group in audit.groupby("program"):
                gate_count = int(group.gate_pass.astype(str).str.lower().isin(["true", "1"]).sum())
                old_program = v31_program_name.get(program, program)
                before_rows = baseline[(baseline.dataset == dataset) & (baseline.anomaly_category == "identity_gate_saturation") & (baseline.item == old_program)] if scope == "identity" and not baseline.empty else pd.DataFrame()
                before = int(before_rows.observed_count.iloc[0]) if not before_rows.empty else pd.NA
                saturation_rows.append({"dataset": dataset, "scope": scope, "program": program, "v3_1_gate_pass_count": before, "v3_2_gate_pass_count": gate_count, "denominator": len(nodes), "v3_2_gate_pass_fraction": gate_count / len(nodes), "saturation_flag": gate_count / len(nodes) >= 0.80, "score_basis": "core/absolute/specificity/fraction" if scope == "identity" else "expression_z/background_percentile/absolute/calibrated"})
        reason_counts = comp.change_reason.fillna("no_material_change").str.get_dummies(sep=";").sum().to_dict()
        comparison_summary.append({
            "dataset": dataset, "identity_changed": int((comp.v3_1_major_compartment_normalized != comp.v3_2_major_compartment_normalized).sum()),
            "state_changed": int((comp.v3_1_functional_state != comp.v3_2_functional_state).sum()),
            "mixed_v3_1": int((comp.v3_1_major_compartment == "Mixed-compartment-like").sum()),
            "mixed_v3_2": int((comp.v3_2_major_compartment == "Mixed").sum()),
            "unresolved_v3_1": int((comp.v3_1_major_compartment == "Unresolved-like").sum()),
            "unresolved_v3_2": int((comp.v3_2_major_compartment == "Unresolved").sum()),
            "state_unavailable_v3_1": int((comp.v3_1_functional_state == "state-unavailable").sum()),
            "state_unavailable_v3_2": int((comp.v3_2_functional_state == "state-unavailable").sum()),
            "small_n_confidence_downgrade": int(reason_counts.get("small_n_confidence_downgrade", 0)),
            "compound_rejected_changes": int(reason_counts.get("compound_rejected", 0)),
            "full_visualizable_v3_1": int(comp.v3_1_full_label_visualizable.astype(str).str.lower().isin(["true", "1"]).sum()),
            "full_visualizable_v3_2": int(comp.v3_2_full_label_visualizable.astype(str).str.lower().isin(["true", "1"]).sum()),
            "edge_downgraded_to_uncertain_or_structure": int(edges.transition_resolution_mode.isin(["UNCERTAIN_ENDPOINT", "MIXED_COMPOSITION_ENDPOINT", "STRUCTURE_ONLY"]).sum()),
        })
        master_rows.append(qc)
        readiness_rows.append({
            "dataset": dataset, "pipeline_integrity_status": qc["pipeline_integrity_status"],
            "annotation_evidence_status": qc["annotation_evidence_status"],
            "visualization_readiness": qc["visualization_readiness"],
            "trajectory_interpretation_readiness": qc["trajectory_interpretation_readiness"],
            "identity_visualizable_count": qc["identity_visualizable_count"], "identity_visualizable_fraction": qc["identity_visualizable_fraction"],
            "state_visualizable_count": qc["state_visualizable_count"], "state_visualizable_fraction": qc["state_visualizable_fraction"],
            "full_label_visualizable_count": qc["full_label_visualizable_count"], "full_label_visualizable_fraction": qc["full_label_visualizable_fraction"],
            "transition_visualizable_count": qc["transition_visualizable_count"], "transition_visualizable_fraction": qc["transition_visualizable_fraction"],
            "root_annotation_reliable": qc["root_annotation_reliable"], "longest_reliable_connected_segment": qc["longest_reliable_connected_segment"],
            "figure_policy": "full labels permitted only for full_label_visualizable nodes; uncertain edges remain structural" if qc["visualization_readiness"] != "STRUCTURE_ONLY" else "structure only",
        })
        root_set = set(roots.root.astype(str)) if not roots.empty else set()
        for row in nodes.itertuples(index=False):
            reasons = []
            priority = "P3"
            if row.node in root_set and (row.metacell_n_cells < 10 or not row.identity_visualizable): reasons.append("root small/unreliable"); priority = "P1"
            if row.major_compartment in {"Mixed", "Unresolved"}: reasons.append(f"{row.major_compartment} identity; mode={row.identity_resolution_mode}; mixture={row.mixed_evidence_mode}"); priority = "P1"
            if row.state_composite_attempted: reasons.append(f"compound attempted; complete={row.state_composite_support_complete}; reason={row.state_composite_rejection_reason}"); priority = "P1"
            if row.identity_stability < 0.60 or row.state_stability < 0.60: reasons.append(f"low bootstrap stability identity/state={row.identity_stability:.2f}/{row.state_stability:.2f}"); priority = "P1" if priority == "P1" else "P2"
            if row.metacell_n_cells < 10: reasons.append(f"small metacell n={row.metacell_n_cells}; cap={row.size_confidence_cap}"); priority = "P1" if row.node in root_set else ("P2" if priority != "P1" else priority)
            if row.functional_state in {"state-unavailable", "state-unresolved"}: reasons.append(row.functional_state); priority = "P2" if priority != "P1" else priority
            if row.visualization_tier == "STRUCTURE_ONLY_REVIEW": reasons.append("structure-only review")
            if reasons:
                review_rows.append({"dataset": dataset, "node": row.node, "priority": priority, "review_reason": "; ".join(reasons), "major_compartment": row.major_compartment, "major_subtype": row.major_subtype, "functional_state": row.functional_state, "n_cells": row.metacell_n_cells, "identity_evidence": f"gated={row.identity_gate_pass_programs}; top={row.identity_gated_top1_program}:{row.identity_gated_top1_score:.4f}; markers={row.major_identity_markers}", "state_evidence": f"score={row.state_top1_score:.4f}; markers={row.state_markers}; availability={row.state_program_availability_status}; reference_n={row.state_calibration_reference_n}", "purity_mode": row.mixed_evidence_mode, "identity_stability": row.identity_stability, "state_stability": row.state_stability, "visualization_tier": row.visualization_tier})
    master = pd.DataFrame(master_rows)
    master.to_csv(out / "MASTER_ANNOTATION_QC_V3_2.csv", index=False, encoding="utf-8-sig")
    (out / "MASTER_ANNOTATION_QC_V3_2.json").write_text(json.dumps(master_rows, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    pd.DataFrame(review_rows).sort_values(["priority", "dataset", "node"]).to_csv(out / "MANUAL_REVIEW_QUEUE_V3_2.csv", index=False, encoding="utf-8-sig")
    readiness = pd.DataFrame(readiness_rows)
    readiness.to_csv(out / "FIGURE_READINESS_MANIFEST_V3_2.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(saturation_rows).to_csv(out / "PROGRAM_SATURATION_AUDIT_V3_2.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(comparison_summary).to_csv(out / "V3_1_VS_V3_2_SUMMARY.csv", index=False, encoding="utf-8-sig")
    for frames, name in [
        (concordance_all, "ORTHOGONAL_COMPARTMENT_CONCORDANCE_V3_2.csv"),
        (discordance_all, "ORTHOGONAL_COMPARTMENT_DISCORDANCE_REVIEW.csv"),
        (purity_all, "METACELL_COMPARTMENT_PURITY_V3_2.csv"),
        (mixed_all, "MIXED_COMPARTMENT_DECOMPOSITION_V3_2.csv"),
        (program_all, "PROGRAM_SCORE_DECOMPOSITION_V3_2.csv"),
        (bootstrap_all, "ANNOTATION_BOOTSTRAP_STABILITY_V3_2.csv"),
        (threshold_all, "THRESHOLD_SENSITIVITY_AUDIT_V3_2.csv"),
        (loco_all, "LEAVE_ONE_CORE_MARKER_OUT_V3_2.csv"),
        (root_all, "ROOT_ANNOTATION_AUDIT_V3_2.csv"),
    ]:
        pd.concat(frames, ignore_index=True).to_csv(out / name, index=False, encoding="utf-8-sig") if frames else pd.DataFrame().to_csv(out / name, index=False, encoding="utf-8-sig")
    integrity = read_csv(out / "INPUT_INTEGRITY_AUDIT_V3_2.csv")
    comparisons = pd.DataFrame(comparison_summary)
    lines = [
        "# Truth-First multi-compartment annotation V3.2 final report", "",
        "V3.2 performs annotation-only reruns for GSE245582, xenium_lung and xenium_melanoma. Frozen trees, roots, topology, gates, V3, V3.1 and xenium_breast V2.3.1 are read-only. No biological figures were generated.", "",
        "## Final project status", "",
        "| Dataset | Pipeline | Evidence | Visualization | Trajectory readiness | Identity/state/full nodes | Transition nodes | Root reliable | Metadata discordance |",
        "|---|---|---|---|---|---|---:|---|---:|",
    ]
    for qc in master_rows:
        lines.append(f"| {qc['dataset']} | {qc['pipeline_integrity_status']} | {qc['annotation_evidence_status']} | {qc['visualization_readiness']} | {qc['trajectory_interpretation_readiness']} | {qc['identity_visualizable_count']}/{qc['state_visualizable_count']}/{qc['full_label_visualizable_count']} | {qc['transition_visualizable_count']} | {qc['root_annotation_reliable']} | {qc['metadata_discordance_fraction']:.3f} |")
    lines += ["", "## Input integrity and expression layer", ""]
    for row in integrity.itertuples(index=False):
        lines.append(f"- {row.dataset}: status={row.input_integrity_status}; expression=`{row.expression_source}`; counts=`{row.count_source}`; scale={row.data_scale}; mapping index/name={row.mapping_index_aligned}/{row.mapping_cell_name_aligned}; duplicate normalized symbols={row.duplicate_symbol_count}; fingerprint={row.tree_fingerprint_match}.")
    lines += ["", "## Identity gate saturation before/after", "", "| Dataset | Program | V3.1 gate | V3.2 CORE-aware gate | Nodes | Saturated |", "|---|---|---:|---:|---:|---|"]
    selected_programs = {"Epithelial", "Myeloid", "T_NK", "B_PLASMA", "Endothelial", "Stromal"}
    for row in saturation_rows:
        if row["scope"] == "identity" and row["program"] in selected_programs:
            lines.append(f"| {row['dataset']} | {row['program']} | {row['v3_1_gate_pass_count']} | {row['v3_2_gate_pass_count']} | {row['denominator']} | {row['saturation_flag']} |")
    lines += ["", "Residual Myeloid saturation in lung/melanoma is supported by multiple decisive CORE markers and high audit-only metadata concordance; it is retained as cohort enrichment rather than removed to optimize counts. Shared-only T/NK, epithelial, endothelial and stromal saturation is strongly reduced.", "", "## Calibration, state semantics, compounds and size shrinkage", ""]
    for qc in master_rows:
        lines.append(f"- {qc['dataset']}: all metacells={qc['all_metacell_reference_n']}; compatible pools={json.dumps(qc['calibration_reference_counts'], ensure_ascii=False)}; state baseline/unresolved/unavailable={qc['n_state_baseline']}/{qc['n_state_unresolved']}/{qc['n_state_unavailable']}; semicolon compounds accepted/rejected={qc['n_compound_states']}/{qc['n_compound_states_rejected']}; small metacells={qc['small_metacell_count']}, high identity/state among them={qc['small_metacell_high_identity_count']}/{qc['small_metacell_high_state_count']}.")
    lines += ["", "## Bootstrap stability and Mixed decomposition", ""]
    if bootstrap_all:
        bootstrap_combined = pd.concat(bootstrap_all, ignore_index=True)
        for dataset, group in bootstrap_combined.groupby("dataset"):
            lines.append(f"- {dataset}: mean identity/state/full stability={group.identity_stability.mean():.3f}/{group.state_stability.mean():.3f}/{group.full_label_stability.mean():.3f} (50 cell bootstraps per node).")
    if purity_all:
        purity_combined = pd.concat(purity_all, ignore_index=True)
        for dataset, group in purity_combined.groupby("dataset"):
            counts = group.mixed_evidence_mode.value_counts().to_dict()
            lines.append(f"- {dataset}: cell-level purity modes={json.dumps(counts, ensure_ascii=False)}. Only final Mixed/Unresolved nodes are carried into the decomposition review file.")
    lines += ["", "## Edge and root reliability", ""]
    if root_all:
        roots_combined = pd.concat(root_all, ignore_index=True)
        for row in roots_combined.itertuples(index=False):
            lines.append(f"- {row.dataset}/{row.root}: n_cells={row.n_cells}; purity={float(row.purity):.3f}; identity bootstrap={float(row.bootstrap_stability):.3f}; reliable={row.root_annotation_reliable}; interpretation_allowed={row.root_interpretation_allowed}.")
    for qc in master_rows:
        lines.append(f"- {qc['dataset']}: transition visualizable={qc['transition_visualizable_count']}/{qc['n_edges']}; longest reliable connected segment={qc['longest_reliable_connected_segment']}; trajectory readiness={qc['trajectory_interpretation_readiness']}.")
    lines += ["", "## V3.1 → V3.2 evidence changes", "", "| Dataset | Identity changed | Mixed old/new | Unresolved old/new | State changed | State unavailable old/new | Small-n downgrades | Compound rejected | Full visual old/new | Edge downgraded |", "|---|---:|---|---|---:|---|---:|---:|---|---:|"]
    for row in comparison_summary:
        lines.append(f"| {row['dataset']} | {row['identity_changed']} | {row['mixed_v3_1']}/{row['mixed_v3_2']} | {row['unresolved_v3_1']}/{row['unresolved_v3_2']} | {row['state_changed']} | {row['state_unavailable_v3_1']}/{row['state_unavailable_v3_2']} | {row['small_n_confidence_downgrade']} | {row['compound_rejected_changes']} | {row['full_visualizable_v3_1']}/{row['full_visualizable_v3_2']} | {row['edge_downgraded_to_uncertain_or_structure']} |")
    lines += [
        "", "## Audit conclusions", "",
        "1. Input integrity and canonical joins are machine-audited in `INPUT_INTEGRITY_AUDIT_V3_2.csv`.",
        "2. Structural metadata is used only in the post-label orthogonal concordance audit; it is not passed into scoring or resolution functions.",
        "3. Identity gates require decisive CORE markers, absolute/cell-fraction support and specificity-adjusted evidence; shared or ubiquitous markers cannot decide a compartment.",
        "4. Calibration pools use all compatible dataset metacells. Tree-node reference fractions are recorded per node.",
        "5. State semantics now distinguish baseline-like, state-unresolved and state-unavailable, and Master counts are computed from final labels.",
        "6. Every semicolon compound uses the unified component framework; incomplete compounds are rejected before visualization eligibility.",
        "7. Cell bootstrap, threshold sensitivity and leave-one-CORE-marker-out audits constrain confidence. Metacells below 10 cells cannot be high confidence; below 5 are structure-only.",
        "8. Mixed labels require CORE-aware strong scores plus cell-level support and are classified as cell-intrinsic coexpression, compositional mixture, ambiguous low resolution or insufficient panel.",
        "9. Edge transitions are quantitative endpoint audits. Uncertain, Mixed, Unresolved or structure-only endpoints are not assigned specific biological transitions.",
        "10. Root reliability and longest reliable connected segments determine trajectory readiness.",
        "", "## Remaining evidence limitations", "",
        "- Targeted panels omit some compartment/state CORE markers; code cannot recover unmeasured evidence.",
        "- High orthogonal metadata discordance forces `annotation_evidence_status` below ADEQUATE even when pipeline integrity passes.",
        "- Low-cell metacells and unstable labels remain structure-only or manual-review evidence.",
        "- Compositional mixtures must not be interpreted as hybrid single-cell states.",
        "- Figure readiness is a permission manifest, not a biological claim. No figures were produced in this stage.",
    ]
    (out / "ANNOTATION_V3_2_FINAL_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote V3.2 summary to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
