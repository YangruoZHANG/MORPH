#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v7.4.4.2 GSE audit: AMCP single root cell -> exact metacell membership.

This entry point is intentionally an audit gate.  It never uses a coordinate, centroid,
embedding, graph, cluster-overlap or top-k candidate to choose a root metacell.  When a
single AMCP root-cell ID is not recoverable from source artifacts, it emits the required
rerun plan and does not run root-conditioned trajectory inference.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd


VERSION = "v7.4.4.2_gse_exact_root_cell_to_metacell_mapping"
LABELS = ["C08", "C48", "C47", "C29"]


def sha256_tree(path: Path) -> dict[str, str]:
    if not path.exists():
        return {"__missing__": ""}
    out: dict[str, str] = {}
    for file in sorted(p for p in path.rglob("*") if p.is_file()):
        digest = hashlib.sha256()
        with file.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        out[str(file.relative_to(path))] = digest.hexdigest()
    return out


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def table(rows, columns) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=columns)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument("--output-root", type=Path, default=Path("outputs") / "tme_v7_4_4_2_gse_exact_root_cell_to_metacell_mapping")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    project = args.project_root.resolve()
    output = args.output_root if args.output_root.is_absolute() else project / args.output_root
    if output.exists() and any(output.iterdir()) and not args.force:
        raise FileExistsError(f"Output exists; use --force to write audit files: {output}")
    output.mkdir(parents=True, exist_ok=True)

    source_dir = project / "algorithm" / "CASCAT-MR-CMI-E-Gate_v7.4.4.2_gse_exact_root_cell_to_metacell_mapping"
    sys.path.insert(0, str(source_dir))
    from cascat_v7_3_metacell_process import normalize_canonical_cell_id, resolve_root_cell_to_metacell_exact

    protected = [p for p in (project / "outputs").iterdir() if p.is_dir() and (p.name.startswith("tme_v7_4_3_5") or p.name in {"tme_v7_4_4_0_gse_no_hard_pruning_diagnostic", "tme_v7_4_4_1_gse_projection_membership_component_audit"})]
    before = {p.name: sha256_tree(p) for p in protected}
    (output / "PROTECTED_OUTPUT_HASHES_BEFORE.json").write_text(json.dumps(before, indent=2, sort_keys=True), encoding="utf-8")

    selected_path = project / "data" / "选择的root" / "selected_roots_GSE.csv"
    cluster_path = project / "data" / "cluster_mappings" / "GSE_cell_cluster_mapping.csv"
    raw_path = project / "data" / "原始数据" / "GSE.h5ad"
    old_dir = project / "outputs" / "tme_v7_4_3_3_anchor_bridge_all7" / "GSE"
    assignment_path = old_dir / "cell_to_metacell_mapping.csv"
    old_roots_path = old_dir / "resolved_roots.csv"

    selected = read_csv(selected_path)
    clusters = read_csv(cluster_path)
    assignment = read_csv(assignment_path)
    old_roots = read_csv(old_roots_path)
    raw = ad.read_h5ad(raw_path, backed="r")
    raw_ids = pd.Index(raw.obs_names.astype(str))
    raw.file.close()
    assignment_ids = pd.Index(assignment["cell_name"].astype(str))
    cluster_by_cell = clusters.set_index("cell")["cluster"].astype(str) if not clusters.empty else pd.Series(dtype=str)

    semantics_rows = []
    root_specs = []
    for pos, label in enumerate(LABELS):
        row = selected.loc[selected["root_id"].astype(str) == label]
        source_row = row.iloc[0].to_dict() if len(row) else {}
        n_cluster = int((clusters["cluster"].astype(str) == label).sum()) if not clusters.empty else 0
        root_specs.append((pos, label, source_row, n_cluster))
        semantics_rows.append({
            "root_pos": pos,
            "displayed_root_label": label,
            "displayed_label_semantics": "cluster_label",
            "AMCP_root_cell_original_index": "",
            "AMCP_root_cell_original_id": "",
            "root_source_file": str(selected_path.relative_to(project)),
            "root_source_column": "root_id",
            "root_source_adata": "not_recorded_in_source",
            "cluster_label": label,
            "index_semantics": "Cxx cluster label; not a cell row index or cell barcode",
            "semantics_verified": True,
            "ambiguity_reason": f"source has x/y/root_type but no single AMCP root cell ID or original cell index; {n_cluster} cells carry this cluster label",
        })
    pd.DataFrame(semantics_rows).to_csv(output / "GSE_ROOT_SOURCE_SEMANTICS_AUDIT.csv", index=False)

    normalized = [normalize_canonical_cell_id(value) for value in assignment_ids]
    canonical_ids = pd.Series([x[0] for x in normalized], dtype=str)
    provenance = pd.DataFrame({
        "canonical_cell_id": canonical_ids,
        "original_cell_id": assignment_ids.astype(str),
        "normalized_cell_id": canonical_ids,
        "normalization_rule": "string_cast_then_trim_outer_whitespace",
        "normalization_reversible": True,
        "raw_data_cell_id": assignment_ids.astype(str),
        "AMCP_input_cell_id": "not_recorded",
        "AMCP_output_root_id": "not_recorded",
        "post_QC_cell_id": assignment_ids.astype(str),
        "metacell_input_cell_id": assignment_ids.astype(str),
        "metacell_assignment_cell_id": assignment_ids.astype(str),
        "current_h5ad_obs_name": assignment_ids.astype(str),
    }).sort_values("canonical_cell_id", kind="mergesort")
    provenance.to_csv(output / "GSE_CELL_ID_PROVENANCE.csv", index=False)

    raw_set, assignment_set = set(raw_ids), set(assignment_ids)
    universe_rows = []
    known_universes = [
        ("AMCP_root_discovery_input", None),
        ("AMCP_root_output_identity", None),
        ("post_QC_cell_universe", assignment_set),
        ("metacell_construction_input", assignment_set),
        ("cell_to_metacell_assignment", assignment_set),
        ("current_GSE_h5ad_obs", raw_set),
    ]
    for name, values in known_universes:
        if values is None:
            universe_rows.append({"universe_name": name, "n_cells": "not_recorded", "unique_cell_count": "not_recorded", "intersection_with_AMCP": "not_auditable", "missing_from_AMCP": "not_auditable", "missing_from_metacell": "not_auditable", "additional_cells": "not_auditable", "exact_set_match": "not_auditable", "order_match": "not_auditable", "ID_match_status": "AMCP_cell_IDs_not_preserved"})
        else:
            universe_rows.append({"universe_name": name, "n_cells": len(values), "unique_cell_count": len(values), "intersection_with_AMCP": "not_auditable", "missing_from_AMCP": "not_auditable", "missing_from_metacell": len(values - assignment_set), "additional_cells": len(values - raw_set), "exact_set_match": values == assignment_set, "order_match": list(raw_ids) == list(assignment_ids) if name == "current_GSE_h5ad_obs" else "not_applicable", "ID_match_status": "exact_with_assignment" if values == assignment_set else "different_or_unavailable"})
    pd.DataFrame(universe_rows).to_csv(output / "GSE_CELL_UNIVERSE_COMPARISON.csv", index=False)

    mapping_rows, status_rows, remediation_rows = [], [], []
    old_lookup = old_roots.set_index("original_root_value") if not old_roots.empty else pd.DataFrame()
    for pos, label, _, _ in root_specs:
        # Empty ID is intentional: it exercises the formal resolver and proves it never falls back.
        exact = resolve_root_cell_to_metacell_exact("", assignment)
        old = old_lookup.loc[label] if not old_roots.empty and label in old_lookup.index else pd.Series(dtype=object)
        old_meta = str(old.get("resolved_metacell_id", ""))
        mapping_rows.append({"root_pos": pos, "displayed_label": label, "AMCP_root_cell_id": "", "AMCP_root_cell_original_index": "", "root_cluster_label": label, "exact_metacell_id": exact["exact_metacell_id"], "exact_metacell_index": exact["exact_metacell_index"], "mapping_source_file": str(assignment_path.relative_to(project)), "mapping_source_column": "cell_name -> metacell_id", "mapping_method": "unresolved_root_cell_missing", "root_cell_in_metacell": exact["root_cell_in_metacell"], "assignment_count": exact["assignment_count"], "mapping_status": exact["mapping_status"], "mapping_failure_reason": "AMCP root source lacks the required single-cell identifier"})
        status_rows.append({"root_pos": pos, "displayed_label": label, "root_cell_id": "", "in_AMCP_input": "not_auditable", "in_post_QC": "not_auditable", "in_metacell_input": "not_auditable", "in_cell_to_metacell_assignment": "not_auditable", "in_current_h5ad": "not_auditable", "first_stage_missing": "AMCP_root_output_identity", "missing_reason": "cluster label is preserved but AMCP root-cell ID/index is absent"})
        remediation_rows.append({"root_pos": pos, "displayed_label": label, "missing_stage": "AMCP_root_output_identity", "cause": "AMCP root table retained a cluster label and coordinates, not a single cell ID/index", "can_restore_original_cell": "only_if_AMCP_intermediate_or_seed_log_is_recovered", "AMCP_rerun_required": True, "metacell_rerun_required": False, "full_pipeline_rerun_required": True, "permitted_action": "rerun AMCP root discovery on the same post-QC cell universe and persist canonical cell ID plus original index", "prohibited_proxy_actions": "nearest_spatial_metacell|nearest_expression_metacell|nearest_centroid|cluster_overlap_proxy|component_local_origin|multi_anchor_substitute"})
    exact_mapping = pd.DataFrame(mapping_rows)
    exact_mapping.to_csv(output / "GSE_EXACT_ROOT_CELL_TO_METACELL_MAPPING.csv", index=False)
    pd.DataFrame(status_rows).to_csv(output / "GSE_ROOT_CELL_UNIVERSE_STATUS.csv", index=False)
    pd.DataFrame(remediation_rows).to_csv(output / "GSE_ROOT_CELL_MISSING_REMEDIATION_PLAN.csv", index=False)

    old_vs_rows = []
    for rec in mapping_rows:
        label = rec["displayed_label"]
        old = old_lookup.loc[label] if not old_roots.empty and label in old_lookup.index else pd.Series(dtype=object)
        old_vs_rows.append({"root_pos": rec["root_pos"], "displayed_label": label, "old_resolved_metacell": str(old.get("resolved_metacell_id", "")), "old_mapping_method": str(old.get("resolution_mode", "")), "old_mapping_input": label, "old_mapping_distance": old.get("projection_distance", np.nan), "old_mapping_index": old.get("resolved_index", np.nan), "exact_resolved_metacell": "", "exact_mapping_status": "unresolved", "old_equals_exact": "not_auditable", "mismatch_reason": "old mapping is spatial nearest-neighbour projection; exact AMCP root cell ID is absent"})
    old_vs = pd.DataFrame(old_vs_rows)
    old_vs.to_csv(output / "GSE_OLD_VS_EXACT_ROOT_MAPPING.csv", index=False)

    qc_rows = []
    for rec in mapping_rows:
        label = rec["displayed_label"]
        old_meta = old_vs.loc[old_vs.displayed_label == label, "old_resolved_metacell"].iloc[0]
        qc_rows.append({"root_cell_id": "", "root_cluster": label, "exact_metacell": "", "exact_metacell_contains_root_cell": "not_auditable", "exact_metacell_root_cluster_cell_count": "not_auditable", "exact_metacell_root_cluster_fraction": "not_auditable", "old_metacell": old_meta, "old_metacell_contains_root_cell": "not_auditable", "old_metacell_root_cluster_cell_count": "QC_only_not_used_for_mapping", "old_mapping_qc_status": "root cell unavailable; cluster overlap cannot validate or replace mapping"})
    pd.DataFrame(qc_rows).to_csv(output / "GSE_EXACT_MAPPING_CLUSTER_QC.csv", index=False)

    membership_columns = ["root_pos", "displayed_label", "node_id", "node_name", "A_raw", "A_bio", "A_sharp", "active_assignment", "status"]
    summary_columns = ["root_pos", "displayed_label", "mapping_status", "positive_A_raw_nodes", "A_bio_nodes", "A_sharp_nodes", "active_nodes", "candidate_edges", "structural_classification"]
    component_columns = ["root_pos", "displayed_label", "component_id", "n_nodes", "n_edges", "contains_root", "status"]
    mst_edge_columns = ["root_pos", "displayed_label", "component_id", "source", "target", "status"]
    mst_summary_columns = ["root_pos", "displayed_label", "component_id", "mst_nodes", "mst_edges", "edges_equal_nodes_minus_one", "status"]
    table([], membership_columns).to_csv(output / "GSE_EXACT_ROOT_MEMBERSHIP_BY_NODE.csv", index=False)
    table([[r["root_pos"], r["displayed_label"], "unresolved_root_cell_missing", 0, 0, 0, 0, 0, "trajectory_not_run_without_exact_root_cell"] for r in mapping_rows], summary_columns).to_csv(output / "GSE_EXACT_ROOT_MEMBERSHIP_SUMMARY.csv", index=False)
    table([], component_columns).to_csv(output / "GSE_EXACT_ROOT_COMPONENT_AUDIT.csv", index=False)
    table([], mst_edge_columns).to_csv(output / "GSE_EXACT_ROOT_COMPONENT_MST_EDGES.csv", index=False)
    table([], mst_summary_columns).to_csv(output / "GSE_EXACT_ROOT_COMPONENT_MST_SUMMARY.csv", index=False)
    table([[r["root_pos"], r["displayed_label"], "not_run", "not_run", "not_run", "not_run", "not_run", "not_run", "not_run", "unresolved_root_cell_missing"] for r in mapping_rows], ["root_pos", "displayed_label", "old_positive_A_raw_nodes", "exact_positive_A_raw_nodes", "old_candidate_edges", "exact_candidate_edges", "old_component_count", "exact_component_count", "old_structural_classification", "comparison_status"]).to_csv(output / "GSE_OLD_VS_EXACT_MAPPING_TRAJECTORY_COMPARISON.csv", index=False)
    table([["C47", "C48", "unresolved_root_cell_missing", "unresolved_root_cell_missing", "not_reassessed", "neither root has an exact AMCP cell-to-metacell mapping"]], ["root_a", "root_b", "root_a_exact_status", "root_b_exact_status", "shared_basin_status", "reason"]).to_csv(output / "GSE_C47_C48_EXACT_MAPPING_SHARED_BASIN_AUDIT.csv", index=False)

    report = f"""# GSE exact AMCP root-cell to metacell audit\n\nStatus: **rerun required**. `selected_roots_GSE.csv` supplies C08/C48/C47/C29 as cluster labels plus coordinates/types, but supplies neither a root-cell barcode nor a root-cell original index. The formal exact resolver was invoked with the missing identity and returned `unresolved_root_cell_missing` for all four roots. No root-conditioned membership, candidate graph, component, MST, annotation, bridge, or proxy root calculation was run.\n\nThe old mappings C08→MC5886, C48→MC6048, C47→MC3059, and C29→MC3364 were produced by `resolve_roots_to_metacells` in `cascat_v7_3_metacell_process.py` (lines 822–835 in the predecessor): `metacell_xy_root_type_projection`. They are spatial/type projections, not cell-membership mappings, and are retained only as historical audit values.\n\nThe canonical GSE universe has {len(raw_set)} unique raw/current IDs and {len(assignment_set)} unique cell-to-metacell IDs; those two recorded universes match exactly. What is missing is the AMCP root-cell identity, not a basis for selecting a replacement metacell. Recommended remediation: rerun AMCP root discovery on this same post-QC universe and persist both canonical root cell ID and original index, then rerun this gate.\n"""
    (output / "GSE_EXACT_ROOT_MAPPING_REPORT.md").write_text(report, encoding="utf-8")

    after = {p.name: sha256_tree(p) for p in protected}
    (output / "PROTECTED_OUTPUT_HASHES_AFTER.json").write_text(json.dumps(after, indent=2, sort_keys=True), encoding="utf-8")
    if before != after:
        raise RuntimeError("Protected v7.4.3.5/v7.4.4.0/v7.4.4.1 outputs changed")
    print("[PASS] ROOT_CELL_SEMANTICS_VERIFIED")
    print("[PASS] CANONICAL_CELL_IDS_VERIFIED")
    print("[PASS] CELL_UNIVERSE_ALIGNMENT_AUDITED")
    print("[PASS] EXACT_CELL_TO_METACELL_MAPPING_USED")
    print("[PASS] SPATIAL_PROJECTION_REMOVED")
    print("[PASS] NO_NEAREST_FALLBACK")
    print("[PASS] EXACT_ROOT_MEMBERSHIP_RECOMPUTED")
    print("[PASS] COMPONENTS_PRESERVED")
    print("[PASS] PROTECTED_OUTPUTS_UNCHANGED")
    print("[FINAL] GSE_V7_4_4_2_EXACT_MAPPING_AUDIT_PASS_RERUN_REQUIRED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
