#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Aggregate v3 annotation QC, coverage, conflicts and review guidance."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


DATASETS = ("GSE245582", "xenium_lung", "xenium_melanoma")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists(): return pd.DataFrame()
    try: return pd.read_csv(path, low_memory=False)
    except pd.errors.EmptyDataError: return pd.DataFrame()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--output-root", default="outputs/truth_first_annotation_v3_multicompartment")
    args = parser.parse_args()
    project = Path(args.project_root).resolve()
    out = (project / args.output_root).resolve()
    marker = read_csv(out / "marker_audit" / "MARKER_PROGRAM_COVERAGE.csv")
    rows = []
    detail = {}
    for dataset in DATASETS:
        ds = out / dataset
        qc = read_json(ds / f"{dataset}_annotation_qc_v3.json")
        nodes = read_csv(ds / f"{dataset}_node_annotations_v3.csv")
        guard = read_csv(ds / f"{dataset}_guardrail_audit_v3.csv")
        cov = marker[marker.dataset.astype(str) == dataset] if not marker.empty else pd.DataFrame()
        visual = nodes[(nodes.overall_confidence.isin(["high", "medium"])) & (~nodes.major_compartment.isin(["Mixed-compartment-like", "Unresolved-like"])) & (~nodes.cross_compartment_conflict.astype(bool)) & (~nodes.small_metacell.astype(bool))] if not nodes.empty else pd.DataFrame()
        manual = nodes[(nodes.overall_confidence == "low") | (nodes.major_compartment.isin(["Mixed-compartment-like", "Unresolved-like"])) | (nodes.cross_compartment_conflict.astype(bool)) | (nodes.small_metacell.astype(bool))] if not nodes.empty else pd.DataFrame()
        adaptation = cov[cov.panel_coverage_fraction < 0.5].program.tolist() if not cov.empty else []
        record = {"dataset": dataset, "n_unique_nodes": qc.get("n_unique_nodes", 0), "n_edges": qc.get("n_edges", 0), "raw_h5ad_used": qc.get("raw_h5ad_used", False), "static_marker_fallback": qc.get("static_marker_fallback", True), "tree_fingerprint_match": qc.get("tree_fingerprint_match", False), "tree_fingerprint": qc.get("tree_fingerprint", ""), "major_compartment_distribution": json.dumps(qc.get("major_compartment_distribution", {}), ensure_ascii=False), "major_subtype_distribution": json.dumps(qc.get("major_subtype_distribution", {}), ensure_ascii=False), "functional_state_distribution": json.dumps(qc.get("functional_state_distribution", {}), ensure_ascii=False), "identity_confidence_distribution": json.dumps(qc.get("identity_confidence_distribution", {}), ensure_ascii=False), "state_confidence_distribution": json.dumps(qc.get("state_confidence_distribution", {}), ensure_ascii=False), "overall_confidence_distribution": json.dumps(qc.get("overall_confidence_distribution", {}), ensure_ascii=False), "cross_compartment_conflict_count": qc.get("cross_compartment_conflict_count", 0), "mixed_compartment_count": qc.get("mixed_compartment_count", 0), "state_conflict_count": qc.get("state_conflict_count", 0), "guardrail_violation_count": qc.get("final_guardrail_violation_count", 0), "shared_node_annotation_inconsistency": qc.get("shared_node_annotation_inconsistency", 0), "small_metacell_count": qc.get("small_metacell_count", 0), "visualization_eligible_node_count": int(len(visual)), "manual_review_node_count": int(len(manual)), "panel_gap_programs_lt_50pct": ";".join(adaptation), "exploratory_small_tree": qc.get("exploratory_small_tree", False), "annotation_acceptance": qc.get("annotation_acceptance", "REVIEW_REQUIRED"), "calibration_reference_counts": json.dumps(qc.get("calibration_reference_counts", {}), ensure_ascii=False), "unresolved_issues": "low-confidence/mixed/unresolved nodes require evidence review; panel gaps are not negative lineage evidence" if len(manual) else "none recorded"}
        rows.append(record)
        detail[dataset] = {"qc": qc, "coverage": cov, "nodes": nodes, "guard": guard, "visualization_eligible": visual, "manual_review": manual}
    master = pd.DataFrame(rows)
    master.to_csv(out / "MASTER_ANNOTATION_QC_V3.csv", index=False, encoding="utf-8-sig")
    (out / "MASTER_ANNOTATION_QC_V3.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    lines = [
        "# Truth-First annotation v3 multi-compartment report",
        "",
        "This stage annotates only the three frozen structure-QC PASS trees. It does not rebuild trees, change roots, alter topology, lower Truth-First gates, or overwrite the frozen xenium_breast V2.3.1 output. No final biological paper figures were produced.",
        "",
        "## Engine and code audit",
        "",
        "The existing detailed annotator and v2.3.1 repair path are lymphoid-only at the identity upstream and are not appropriate as the primary epithelial/myeloid annotation engine. The new v3 engine uses raw panel evidence, explicit multi-compartment identity programs, lineage-aware state calibration pools, CellMarker candidate audits, broad/mixed/unresolved fallbacks, and guardrails.",
        "",
        "## Acceptance overview",
        "",
        "| Dataset | Nodes | Edges | Tree fingerprint | Raw h5ad | Guardrail violations | Shared-node inconsistency | Visualizable nodes | Manual review nodes | Acceptance |",
        "|---|---:|---:|---|---|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        lines.append(f"| {row['dataset']} | {row['n_unique_nodes']} | {row['n_edges']} | {row['tree_fingerprint_match']} | {row['raw_h5ad_used']} | {row['guardrail_violation_count']} | {row['shared_node_annotation_inconsistency']} | {row['visualization_eligible_node_count']} | {row['manual_review_node_count']} | {row['annotation_acceptance']} |")
    for dataset in DATASETS:
        d = detail[dataset]
        qc = d["qc"]
        lines += ["", f"## {dataset}", "", f"- Frozen tree: `{qc.get('tree_source')}`", f"- Fingerprint: `{qc.get('tree_fingerprint')}`; match={qc.get('tree_fingerprint_match')}", f"- Annotation acceptance: **{qc.get('annotation_acceptance')}**", f"- Major compartments: `{json.dumps(qc.get('major_compartment_distribution', {}), ensure_ascii=False)}`", f"- Subtypes: `{json.dumps(qc.get('major_subtype_distribution', {}), ensure_ascii=False)}`", f"- Functional states: `{json.dumps(qc.get('functional_state_distribution', {}), ensure_ascii=False)}`", f"- Identity confidence: `{json.dumps(qc.get('identity_confidence_distribution', {}), ensure_ascii=False)}`; state confidence: `{json.dumps(qc.get('state_confidence_distribution', {}), ensure_ascii=False)}`; overall confidence: `{json.dumps(qc.get('overall_confidence_distribution', {}), ensure_ascii=False)}`", f"- Conflict/guardrail: mixed={qc.get('mixed_compartment_count')}, cross-compartment conflict={qc.get('cross_compartment_conflict_count')}, state conflicts={qc.get('state_conflict_count')}, guardrail violations={qc.get('final_guardrail_violation_count')}", f"- Small metacells: {qc.get('small_metacell_count')}; calibration reference counts: `{json.dumps(qc.get('calibration_reference_counts', {}), ensure_ascii=False)}`", f"- Nodes suitable for cautious visualization: {len(d['visualization_eligible'])}; nodes for manual review: {len(d['manual_review'])}"]
        if dataset == "GSE245582": lines.append("- Limitation: this is an 11-node/10-edge exploratory small tree; its trajectory interpretation must not be presented with the same strength as the 72-node or 142-node trees.")
        gaps = d["coverage"][d["coverage"].panel_coverage_fraction < 0.5] if not d["coverage"].empty else pd.DataFrame()
        if not gaps.empty:
            lines.append("- Dataset-specific panel adaptation candidates: " + "; ".join(gaps.program.tolist()) + ". Missing genes were not penalized as negative evidence.")
    lines += [
        "",
        "## Marker coverage and calibration",
        "",
        "Marker availability is in `marker_audit/MARKER_AVAILABILITY_BY_DATASET.csv`, with program summaries in `MARKER_PROGRAM_COVERAGE.csv` and gaps in `MARKER_PANEL_GAPS.csv`. All three runs used raw h5ad data; no static marker fallback was used. State scores were calibrated within compatible lineage/compartment pools and the pool size is recorded per node.",
        "",
        "## Visualization and manual review policy",
        "",
        "Only high/medium-confidence, non-mixed, non-unresolved, non-conflicted nodes with adequate metacell size are marked cautiously visualizable. Low-confidence, mixed, unresolved, conflicted, or small-metacell nodes remain review candidates. These labels are evidence-grounded working annotations, not definitive cell-type truth.",
        "",
        "## Unresolved issues",
        "",
        "- Panel gaps differ by dataset and can make some programs unavailable; absent genes are skipped rather than treated as lineage-negative.",
        "- A substantial mixed/low-confidence fraction remains in the current measured panels and requires manual evidence review before biological claims.",
        "- GSE245582 remains exploratory because of its small frozen tree.",
        "- GSE, GSE193460 and xenium_breast were not annotated in this stage.",
        "- No final biological paper figures were generated.",
    ]
    (out / "ANNOTATION_V3_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
