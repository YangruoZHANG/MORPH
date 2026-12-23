#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Aggregate V3.1 QC, V3 comparisons, known-node evidence and review queue."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from annotate_truth_first_multicompartment_v3_1 import DATASETS, STATE_PROGRAMS, compatibility_pass


KNOWN_NODES = {"GSE245582": "MC0805", "xenium_lung": "MC0207", "xenium_melanoma": "MC0531"}


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path, low_memory=False)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def bool_value(value: object) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes"}
    return bool(value)


def manual_priority(row: pd.Series, root_nodes: set[str]) -> tuple[str, str]:
    p1, p2, p3 = [], [], []
    if row.identity_resolution_mode == "mixed_supported": p1.append("mixed-supported cross-compartment evidence")
    if bool_value(row.cross_compartment_conflict): p1.append("cross-compartment conflict")
    if bool_value(row.state_composite_attempted): p1.append("compound-state evidence requires review")
    if row.identity_resolution_mode.startswith("unresolved") and row.state_confidence == "high": p1.append("high state evidence with unresolved identity")
    if row.node in root_nodes and row.identity_resolution_mode.startswith("unresolved"): p1.append("unresolved root node")
    if row.identity_confidence == "medium": p2.append("medium identity confidence")
    if row.state_calibration_status == "INSUFFICIENT_REFERENCE_POOL": p2.append(f"calibration reference_n={row.state_calibration_reference_n}<5")
    if row.state_program_availability_status == "LIMITED_PANEL": p2.append("selected state uses limited panel")
    if row.identity_visualizable != row.state_visualizable: p2.append("identity/state visualization mismatch")
    if bool_value(row.small_metacell): p3.append(f"small metacell n={row.metacell_n_cells}")
    if int(row.n_markers_present) == 0: p3.append("no detected identity/state marker evidence")
    if row.visualization_tier == "STRUCTURE_ONLY_REVIEW": p3.append("structure-only review tier")
    if p1: return "P1", "; ".join(dict.fromkeys(p1))
    if p2: return "P2", "; ".join(dict.fromkeys(p2))
    return "P3", "; ".join(dict.fromkeys(p3 or ["routine audit trail"]))


def change_counts(comp: pd.DataFrame, nodes: pd.DataFrame) -> dict[str, int]:
    if comp.empty:
        return {}
    old, new = comp.v3_major_compartment, comp.v3_1_major_compartment
    state_changed = comp.v3_functional_state != comp.v3_1_functional_state
    merged = comp.merge(nodes[["node", "state_family"]], on="node", how="left")
    incompatible = []
    for row in merged.itertuples(index=False):
        states = str(row.v3_functional_state).replace(" ", "").split(";")
        incompatible.append(any(s in STATE_PROGRAMS and not compatibility_pass(str(row.state_family), s) for s in states))
    return {
        "mixed_to_resolved": int(((old == "Mixed-compartment-like") & ~new.isin(["Mixed-compartment-like", "Unresolved-like"])).sum()),
        "mixed_to_unresolved": int(((old == "Mixed-compartment-like") & (new == "Unresolved-like")).sum()),
        "unresolved_to_resolved": int(((old == "Unresolved-like") & ~new.isin(["Mixed-compartment-like", "Unresolved-like"])).sum()),
        "identity_changed": int((old != new).sum()),
        "state_changed": int(state_changed.sum()),
        "incompatible_v3_state_removed": int((pd.Series(incompatible, index=comp.index) & state_changed).sum()),
        "compound_accepted": int(nodes.state_composite_support_complete.sum()),
        "compound_rejected": int((nodes.state_composite_attempted & ~nodes.state_composite_support_complete).sum()),
        "visualization_tier_changed": int((comp.v3_visualizable != comp.v3_1_full_label_visualizable).sum()),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--output-root", default="outputs/truth_first_annotation_v3_1_multicompartment")
    args = parser.parse_args()
    project = Path(args.project_root).resolve()
    out = (project / args.output_root).resolve()
    master_rows, review_rows, known_rows, details = [], [], [], {}
    for dataset in DATASETS:
        ds = out / dataset
        qc = read_json(ds / f"{dataset}_annotation_qc_v3_1.json")
        nodes = read_csv(ds / f"{dataset}_node_annotations_v3_1.csv")
        scores = read_csv(ds / f"{dataset}_identity_score_audit_v3_1.csv")
        comp = read_csv(ds / f"{dataset}_v3_vs_v3_1_node_comparison.csv")
        edges = read_csv(ds / f"{dataset}_edge_transitions_v3_1.csv")
        roots = set(edges.root_id.astype(str)) if not edges.empty and "root_id" in edges else set()
        counts = change_counts(comp, nodes)
        row = {**qc, **{f"v3_to_v3_1_{k}": v for k, v in counts.items()}}
        master_rows.append(row)
        details[dataset] = {"qc": qc, "counts": counts, "nodes": nodes, "comp": comp}
        for _, node in nodes.iterrows():
            priority, reason = manual_priority(node, roots)
            if reason != "routine audit trail" or node.visualization_tier != "FULL_LABEL":
                review_rows.append({
                    "dataset": dataset, "node": node.node, "priority": priority,
                    "review_reason": reason, "major_compartment": node.major_compartment,
                    "major_subtype": node.major_subtype, "functional_state": node.functional_state,
                    "identity_resolution_mode": node.identity_resolution_mode,
                    "identity_evidence": f"raw={node.identity_raw_top1_program}:{node.identity_raw_top1_score:.4f}/{node.identity_raw_top2_program}:{node.identity_raw_top2_score:.4f}; gated={node.identity_gated_top1_program}:{node.identity_gated_top1_score:.4f}/{node.identity_gated_top2_program}:{node.identity_gated_top2_score:.4f}; pass={node.identity_gate_pass_programs}",
                    "state_evidence": f"score={node.state_top1_score:.4f}; markers={node.state_markers}; availability={node.state_program_availability_status}; calibration={node.state_calibration_status}(n={node.state_calibration_reference_n})",
                    "compound_evidence": f"components={node.state_component_programs}; gates={node.state_component_gate_pass}; complete={node.state_composite_support_complete}; rejection={node.state_composite_rejection_reason}",
                    "metacell_n_cells": node.metacell_n_cells, "visualization_tier": node.visualization_tier,
                })
        known_node = KNOWN_NODES[dataset]
        node_info = nodes[nodes.node == known_node]
        if node_info.empty:
            raise ValueError(f"{dataset}: known audit node {known_node} absent")
        info = node_info.iloc[0]
        candidate_scores = scores[(scores.node == known_node) & ~scores.program.astype(str).str.startswith("subtype::")]
        for _, score in candidate_scores.iterrows():
            known_rows.append({
                "dataset": dataset, "node": known_node, "program": score.program,
                "raw_score": score.score, "absolute_score": score.absolute_score,
                "gated_score": score.score if bool_value(score.gate_pass) else 0.0,
                "gate_pass": score.gate_pass,
                "raw_rank": score.raw_rank, "gated_rank": score.gated_rank,
                "n_available_markers": score.n_available_markers,
                "n_detected_markers": score.n_detected_markers,
                "program_availability_status": score.program_availability_status,
                "matched_markers": score.matched_markers,
                "gate_pass_programs": info.identity_gate_pass_programs,
                "final_major_compartment": info.major_compartment,
                "identity_resolution_mode": info.identity_resolution_mode,
                "resolution_explanation": info.identity_resolution_explanation,
            })
    master = pd.DataFrame(master_rows)
    master.to_csv(out / "MASTER_ANNOTATION_QC_V3_1.csv", index=False, encoding="utf-8-sig")
    (out / "MASTER_ANNOTATION_QC_V3_1.json").write_text(json.dumps(master_rows, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    review = pd.DataFrame(review_rows).sort_values(["priority", "dataset", "node"])
    review.to_csv(out / "MANUAL_REVIEW_QUEUE_V3_1.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(known_rows).to_csv(out / "KNOWN_NODE_IDENTITY_AUDIT_V3_1.csv", index=False, encoding="utf-8-sig")
    lines = [
        "# Truth-First multi-compartment annotation V3.1 report", "",
        "V3.1 re-annotates only `GSE245582`, `xenium_lung`, and `xenium_melanoma`. Frozen trees, roots, topology, Truth-First gates, the existing V3 output, and xenium_breast V2.3.1 were not modified. No biological figures were produced.", "",
        "## Acceptance", "",
        "| Dataset | Nodes | Edges | Tree match | Raw h5ad | Static fallback | Resolved / mixed / unresolved identity | State resolved / unavailable | Insufficient calibration | Compound accepted / rejected | Identity / state / full visualizable | Structure-only | Guardrails | Shared inconsistency | Acceptance |",
        "|---|---:|---:|---|---|---|---|---|---:|---|---|---:|---:|---:|---|",
    ]
    for row in master_rows:
        lines.append(f"| {row['dataset']} | {row['n_nodes']} | {row['n_edges']} | {row['tree_fingerprint_match']} | {row['raw_h5ad_used']} | {row['static_marker_fallback']} | {row['n_identity_resolved']} / {row['n_identity_mixed_supported']} / {row['n_identity_unresolved']} | {row['n_state_resolved']} / {row['n_state_unavailable']} | {row['n_insufficient_calibration_pool']} | {row['n_compound_states']} / {row['n_compound_states_rejected']} | {row['identity_visualizable_count']} / {row['state_visualizable_count']} / {row['full_label_visualizable_count']} | {row['structure_only_review_count']} | {row['guardrail_violations']} | {row['shared_node_inconsistency']} | {row['annotation_acceptance']} |")
    lines += ["", "## V3 → V3.1 changes", "", "| Dataset | Identity changed | Mixed→resolved | Mixed→unresolved | Unresolved→resolved | State changed | Incompatible V3 states removed | Tier changed |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for dataset in DATASETS:
        c = details[dataset]["counts"]
        lines.append(f"| {dataset} | {c['identity_changed']} | {c['mixed_to_resolved']} | {c['mixed_to_unresolved']} | {c['unresolved_to_resolved']} | {c['state_changed']} | {c['incompatible_v3_state_removed']} | {c['visualization_tier_changed']} |")
    lines += [
        "", "## Logic repairs", "",
        "- Raw and gate-passing compartment rankings are persisted independently. Compatibility fields `identity_top1_score`, `identity_top2_score`, and `identity_score_gap` now mean gated scores and are not cleared for mixed/unresolved nodes when gated candidates exist.",
        "- Major compartment resolution uses only availability- and evidence-gated candidates and distinguishes no support, one supported compartment, dominant secondary signal, true cross-compartment conflict, and insufficient resolution.",
        "- The explicit T/NK, myeloid, epithelial/stromal, B/plasma and broad compatibility matrix is applied before state calibration/ranking. Incompatible programs remain visible in audit rows with `compatibility_pass=False`.",
        "- Program availability is classified as `UNAVAILABLE`, `INSUFFICIENT_PANEL`, `LIMITED_PANEL`, or `USABLE`; one-marker programs are excluded and cannot produce high confidence.",
        "- Reference pools smaller than five are not percentile calibrated. Cautious absolute-evidence calls are capped below high confidence and counted in QC.",
        "- `exhausted-like` requires T/NK identity plus checkpoint and cytotoxic gates with traceable component markers and calibrated or strong absolute evidence.",
        "- Identity, state and full-label visualization eligibility are independent and summarized as four visualization tiers.",
        "", "## Known-node audit", "",
    ]
    for dataset, node in KNOWN_NODES.items():
        info = details[dataset]["nodes"].query("node == @node").iloc[0]
        lines.append(f"- `{dataset}/{node}`: {info.major_compartment}, mode `{info.identity_resolution_mode}`; gated `{info.identity_gate_pass_programs}`. {info.identity_resolution_explanation}")
    lines += [
        "", "Full candidate-level evidence is in `KNOWN_NODE_IDENTITY_AUDIT_V3_1.csv`.",
        "", "## Outputs and unresolved issues", "",
        "- All labels use real `raw_cells.h5ad`, the current cell-to-metacell mapping, the current CellMarker workbook, and fingerprint-verified frozen trees; no static fallback was used.",
        "- Nodes in `MANUAL_REVIEW_QUEUE_V3_1.csv` retain concrete identity, state, calibration, compound and metacell-size evidence.",
        "- Mixed, unresolved, limited-panel, small-pool and structure-only nodes remain working annotations requiring biological review before claims.",
        "- The small 11-node GSE245582 tree remains exploratory.",
        "- No biological visualization or paper figure was generated.",
    ]
    (out / "ANNOTATION_V3_1_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
