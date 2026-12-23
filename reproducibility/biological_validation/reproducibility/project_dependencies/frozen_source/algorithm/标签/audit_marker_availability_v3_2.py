#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""V3.2 baseline anomalies, input integrity and marker-specificity audits."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from annotate_truth_first_multicompartment_v3 import read_csv, sha256
from annotate_truth_first_multicompartment_v3_2 import (
    CONTEXT_ONLY,
    DATASETS,
    KNOWN_SHARED,
    MAJOR_PROGRAMS,
    STATE_PROGRAMS,
    canonical_node_id,
    load_dataset_context,
    marker_role,
    read_tree,
)


KNOWN_AUDIT_NODES = {"xenium_lung": "MC1610", "xenium_melanoma": "MC0801"}


def as_bool(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series
    return series.astype(str).str.lower().isin(["true", "1", "yes"])


def baseline_anomaly_audit(project: Path, out: Path) -> pd.DataFrame:
    rows = []
    for dataset in DATASETS:
        ds = project / "outputs" / "truth_first_annotation_v3_1_multicompartment" / dataset
        nodes = read_csv(ds / f"{dataset}_node_annotations_v3_1.csv")
        identity = read_csv(ds / f"{dataset}_identity_score_audit_v3_1.csv")
        edges = read_csv(ds / f"{dataset}_edge_transitions_v3_1.csv")
        qc_path = ds / f"{dataset}_annotation_qc_v3_1.json"
        qc = json.loads(qc_path.read_text(encoding="utf-8"))
        broad = identity[~identity.program.astype(str).str.startswith("subtype::")]
        for program, group in broad.groupby("program"):
            gate_count = int(as_bool(group.gate_pass).sum())
            rows.append({"dataset": dataset, "anomaly_category": "identity_gate_saturation", "item": program, "observed_count": gate_count, "denominator": len(nodes), "observed_fraction": gate_count / len(nodes), "master_reported_count": np.nan, "verified_from": str(ds / f"{dataset}_identity_score_audit_v3_1.csv"), "details": "computed from V3.1 gate_pass rows"})
        conflict = nodes[(nodes.functional_state == "baseline-like") & (nodes.state_program_availability_status == "UNAVAILABLE")]
        rows.append({"dataset": dataset, "anomaly_category": "state_availability_conflict", "item": "baseline-like + UNAVAILABLE", "observed_count": len(conflict), "denominator": len(nodes), "observed_fraction": len(conflict) / len(nodes), "master_reported_count": qc.get("n_state_unavailable", np.nan), "verified_from": str(ds / f"{dataset}_node_annotations_v3_1.csv"), "details": "final state semantics conflict; recomputed from node table"})
        semicolon = nodes.functional_state.astype(str).str.contains(";", regex=False)
        generic_missing = nodes[semicolon & (~as_bool(nodes.state_composite_support_complete) | nodes.state_component_programs.fillna("").eq(""))]
        full_incomplete = nodes[as_bool(nodes.full_label_visualizable) & ~as_bool(nodes.state_composite_support_complete) & semicolon]
        rows.append({"dataset": dataset, "anomaly_category": "compound_count_inconsistency", "item": "semicolon compound labels", "observed_count": int(semicolon.sum()), "denominator": len(nodes), "observed_fraction": float(semicolon.mean()), "master_reported_count": qc.get("n_compound_states", np.nan), "verified_from": str(ds / f"{dataset}_node_annotations_v3_1.csv"), "details": f"generic_missing_component_evidence={len(generic_missing)}; full_label_incomplete={len(full_incomplete)}"})
        uncertain_nodes = set(nodes[nodes.major_compartment.isin(["Mixed-compartment-like", "Unresolved-like"]) | (nodes.visualization_tier == "STRUCTURE_ONLY_REVIEW")].node)
        if not edges.empty:
            uncertain_edges = edges[edges.source.isin(uncertain_nodes) | edges.target.isin(uncertain_nodes)]
            concrete = uncertain_edges[uncertain_edges.transition_type.astype(str).isin(["subtype_and_state_change", "subtype_change", "functional_state_change"])] if "transition_type" in uncertain_edges else uncertain_edges
        else:
            concrete = pd.DataFrame()
        rows.append({"dataset": dataset, "anomaly_category": "edge_over_interpretation", "item": "uncertain endpoint with concrete transition", "observed_count": len(concrete), "denominator": len(edges), "observed_fraction": len(concrete) / len(edges) if len(edges) else 0.0, "master_reported_count": np.nan, "verified_from": str(ds / f"{dataset}_edge_transitions_v3_1.csv"), "details": "Mixed/Unresolved/STRUCTURE_ONLY endpoint retained concrete subtype/state transition type"})
        small = nodes[as_bool(nodes.small_metacell)]
        high_i = int((small.identity_confidence == "high").sum())
        high_s = int((small.state_confidence == "high").sum())
        rows.append({"dataset": dataset, "anomaly_category": "small_metacell_confidence", "item": "small metacell high confidence", "observed_count": high_i + high_s, "denominator": len(small), "observed_fraction": (high_i + high_s) / max(2 * len(small), 1), "master_reported_count": np.nan, "verified_from": str(ds / f"{dataset}_node_annotations_v3_1.csv"), "details": f"high_identity={high_i}; high_state={high_s}; small_nodes={len(small)}"})
        if dataset in KNOWN_AUDIT_NODES:
            node = KNOWN_AUDIT_NODES[dataset]
            selected = nodes[nodes.node == node]
            if not selected.empty:
                x = selected.iloc[0]
                rows.append({"dataset": dataset, "anomaly_category": "known_node_compound_audit", "item": node, "observed_count": int(";" in str(x.functional_state)), "denominator": 1, "observed_fraction": float(";" in str(x.functional_state)), "master_reported_count": int(bool(x.state_composite_support_complete)), "verified_from": str(ds / f"{dataset}_node_annotations_v3_1.csv"), "details": f"state={x.functional_state}; components={x.state_component_programs}; complete={x.state_composite_support_complete}; full={x.full_label_visualizable}"})
    result = pd.DataFrame(rows)
    result.to_csv(out / "V3_1_BASELINE_ANOMALY_AUDIT.csv", index=False, encoding="utf-8-sig")
    lines = ["# V3.1 baseline anomaly report", "", "All counts below were recomputed from V3.1 node/score/edge files; none were copied from the request.", "", "## Verified anomalies", ""]
    for dataset in DATASETS:
        lines.append(f"### {dataset}")
        for row in result[result.dataset == dataset].itertuples(index=False):
            if row.anomaly_category == "identity_gate_saturation" and row.observed_fraction < 0.50:
                continue
            lines.append(f"- {row.anomaly_category} / {row.item}: {row.observed_count}/{row.denominator} ({row.observed_fraction:.3f}); master={row.master_reported_count}; {row.details}")
        lines.append("")
    (out / "V3_1_BASELINE_ANOMALY_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output-root", default="outputs/truth_first_annotation_v3_2_multicompartment")
    args = parser.parse_args()
    project = Path(args.project_root).resolve()
    out = (project / args.output_root).resolve()
    out.mkdir(parents=True, exist_ok=True)
    baseline_anomaly_audit(project, out)
    integrity_rows, specificity_rows, overlap_rows, ubiquitous_rows, coverage_rows = [], [], [], [], []
    for dataset in DATASETS:
        edges, tree_nodes, frozen = read_tree(project, dataset)
        context = load_dataset_context(project, dataset, tree_nodes)
        old_nodes = read_csv(project / "outputs" / "truth_first_annotation_v3_1_multicompartment" / dataset / f"{dataset}_node_annotations_v3_1.csv")
        annotation_n_match = True
        if not old_nodes.empty:
            annotation_n_match = all(int(float(r.metacell_n_cells)) == int(context["mc_counts"].get(canonical_node_id(r.node), -1)) for r in old_nodes.itertuples(index=False))
        raw_edges = read_csv(Path(frozen["tree_path"]))
        source_canonical_match = all(canonical_node_id(x) == canonical_node_id(y) for x, y in zip(raw_edges.source if "source" in raw_edges else raw_edges.source_name, raw_edges.source_name if "source_name" in raw_edges else raw_edges.source))
        target_canonical_match = all(canonical_node_id(x) == canonical_node_id(y) for x, y in zip(raw_edges.target if "target" in raw_edges else raw_edges.target_name, raw_edges.target_name if "target_name" in raw_edges else raw_edges.target))
        integrity_rows.append({
            "dataset": dataset, "raw_h5ad_path": str(context["raw_path"]),
            "expression_source": context["expression_source"], "count_source": context["count_source"],
            "data_scale": context["data_scale"], "negative_value_count": context["negative_value_count"],
            "count_integer_fraction": context["count_integer_fraction"], "gene_symbol_case": context["gene_case"],
            "duplicate_symbol_count": len(context["duplicate_symbols"]), "duplicate_symbols": ";".join(context["duplicate_symbols"]),
            "mapping_index_aligned": context["mapping_index_aligned"], "mapping_cell_name_aligned": context["mapping_name_aligned"],
            "mapping_duplicate_cell_index": context["mapping_duplicate_cell_index"], "mapping_duplicate_cell_name": context["mapping_duplicate_cell_name"],
            "mapping_duplicate_assignment": context["mapping_duplicate_cell_index"] + context["mapping_duplicate_cell_name"],
            "tree_metacell_min_n_cells": min(context["mc_counts"][n] for n in tree_nodes),
            "tree_metacell_max_n_cells": max(context["mc_counts"][n] for n in tree_nodes),
            "node_annotation_n_cells_matches_mapping": annotation_n_match,
            "metacell_summary_n_cells_matches_mapping": context["summary_n_cells_match"],
            "frozen_tree_nodes_all_present": not bool(set(tree_nodes) - set(context["mc_ids"])),
            "source_name_canonical_match": source_canonical_match, "target_name_canonical_match": target_canonical_match,
            "tree_fingerprint_match": sha256(Path(frozen["tree_path"])) == frozen["verified_fingerprint"],
            "raw_h5ad_sha256": sha256(context["raw_path"]), "mapping_sha256": sha256(context["mapping_path"]),
            "metacell_summary_sha256": sha256(context["summary_path"]), "tree_sha256": sha256(Path(frozen["tree_path"])),
            "n_cells": context["n_cells"], "n_genes": context["n_genes"], "n_metacells": context["n_metacells"],
            "canonical_node_format": "MC + minimum four-digit integer", "obsm_keys": ";".join(context["obsm_keys"]),
            "input_integrity_status": "PASS" if context["mapping_index_aligned"] and context["mapping_name_aligned"] and context["summary_n_cells_match"] and annotation_n_match and source_canonical_match and target_canonical_match else "FAIL",
        })
        ubiquitous = {g for g, frac in context["cell_fraction"].items() if frac >= 0.50}
        for gene in sorted(ubiquitous):
            ubiquitous_rows.append({"dataset": dataset, "marker_gene": gene, "detected_cell_fraction": context["cell_fraction"][gene], "ubiquitous_threshold": 0.50, "may_be_decisive": False, "reason": "detected in at least half of all cells"})
        memberships = defaultdict(list)
        for program, markers in MAJOR_PROGRAMS.items():
            for gene in markers:
                memberships[gene].append(program)
                role, weight, decisive = marker_role(program, gene, ubiquitous)
                specificity_rows.append({
                    "dataset": dataset, "program": program, "marker_gene": gene,
                    "marker_role": role, "marker_specificity_scope": "major_compartment",
                    "marker_weight": weight, "may_be_decisive": decisive,
                    "minimum_detected_cells": 2, "minimum_detected_fraction": 0.05,
                    "gene_present": gene in context["genes"], "detected_cell_fraction": context["cell_fraction"].get(gene, 0.0),
                    "ubiquitous": gene in ubiquitous, "known_shared": gene in KNOWN_SHARED,
                })
        for program, markers in STATE_PROGRAMS.items():
            for gene in markers:
                role = "CONTEXT_ONLY" if gene in CONTEXT_ONLY else ("SHARED" if gene in KNOWN_SHARED or gene in ubiquitous else "SUPPORTIVE")
                specificity_rows.append({"dataset": dataset, "program": program, "marker_gene": gene, "marker_role": role, "marker_specificity_scope": "broad_response" if program in {"interferon-responsive", "activated/inflammatory-like", "antigen-presentation-high"} else "state", "marker_weight": 0.0 if role == "CONTEXT_ONLY" else (0.25 if role == "SHARED" else 1.0), "may_be_decisive": False, "minimum_detected_cells": 2, "minimum_detected_fraction": 0.05, "gene_present": gene in context["genes"], "detected_cell_fraction": context["cell_fraction"].get(gene, 0.0), "ubiquitous": gene in ubiquitous, "known_shared": gene in KNOWN_SHARED})
        for gene, programs in sorted(memberships.items()):
            overlap_rows.append({"dataset": dataset, "marker_gene": gene, "n_major_programs": len(programs), "major_programs": ";".join(sorted(programs)), "cross_program_overlap": len(programs) > 1, "may_be_decisive": len(programs) == 1 and gene not in ubiquitous and gene not in KNOWN_SHARED})
        for scope, programs in [("identity", MAJOR_PROGRAMS), ("state", STATE_PROGRAMS)]:
            for program, markers in programs.items():
                available = markers & set(context["genes"])
                coverage_rows.append({"dataset": dataset, "scope": scope, "program": program, "n_registry_markers": len(markers), "n_available_markers": len(available), "available_marker_fraction": len(available) / len(markers), "available_markers": ";".join(sorted(available)), "raw_h5ad_used": True, "static_marker_fallback": False})
        try:
            context["adata"].file.close()
        except Exception:
            pass
    integrity = pd.DataFrame(integrity_rows)
    integrity.to_csv(out / "INPUT_INTEGRITY_AUDIT_V3_2.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(specificity_rows).to_csv(out / "MARKER_SPECIFICITY_AUDIT_V3_2.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(overlap_rows).to_csv(out / "MARKER_PROGRAM_OVERLAP_AUDIT_V3_2.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(ubiquitous_rows).to_csv(out / "UBIQUITOUS_MARKER_AUDIT_V3_2.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(coverage_rows).to_csv(out / "MARKER_PROGRAM_COVERAGE_V3_2.csv", index=False, encoding="utf-8-sig")
    lines = ["# Input integrity report V3.2", "", "| Dataset | Expression source | Count source | Scale | Mapping index/name | Summary n_cells | Tree nodes | Fingerprint | Status |", "|---|---|---|---|---|---|---|---|---|"]
    for row in integrity.itertuples(index=False):
        lines.append(f"| {row.dataset} | {row.expression_source} | {row.count_source} | {row.data_scale} | {row.mapping_index_aligned}/{row.mapping_cell_name_aligned} | {row.metacell_summary_n_cells_matches_mapping} | {row.frozen_tree_nodes_all_present} | {row.tree_fingerprint_match} | {row.input_integrity_status} |")
    lines += ["", "GSE245582 uses `layers/log_normalized` for expression scoring and `layers/counts` for detection/cell-level evidence. Xenium datasets use integer-count `X`, transformed with `log1p` only for expression scoring. Canonical node IDs are used for every join."]
    (out / "INPUT_INTEGRITY_REPORT_V3_2.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote V3.2 pre-run audits to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
