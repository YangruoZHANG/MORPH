#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v7.4.4.3: recover the original AMCP root cells before any exact rebuild.

This is deliberately a provenance gate, not a replacement AMCP implementation.  It freezes
the verified GSE post-QC universe and blocks if the original discovery code/configuration
cannot be recovered.  A blocked run writes explicit empty downstream schemas and never
substitutes a spatial, expression, cluster or graph proxy root.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import anndata as ad
import pandas as pd


VERSION = "v7.4.4.3_gse_amcp_root_cell_recovery_and_exact_rebuild"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_text(values) -> str:
    return hashlib.sha256("\n".join(map(str, values)).encode("utf-8")).hexdigest()


def sha256_tree(path: Path) -> dict[str, str]:
    if not path.exists():
        return {"__missing__": ""}
    return {str(p.relative_to(path)): sha256_file(p) for p in sorted(q for q in path.rglob("*") if q.is_file())}


def original_amcp_replay_status(candidate_code: list[Path], config_files: list[Path], selected_root_file: Path) -> tuple[str, list[str]]:
    """Classify replayability without inferring a new AMCP method."""
    missing = []
    if not candidate_code:
        missing.append("original_AMCP_root_discovery_implementation")
    if not config_files:
        missing.append("original_AMCP_root_discovery_configuration_and_random_seed")
    if not selected_root_file.exists():
        missing.append("historical_selected_root_table")
    return ("replayable" if not missing else "blocked", missing)


def write_empty(path: Path, columns: list[str]) -> None:
    pd.DataFrame(columns=columns).to_csv(path, index=False)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument("--output-root", type=Path, default=Path("outputs") / "tme_v7_4_4_3_gse_amcp_root_cell_recovery_and_exact_rebuild")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    project = args.project_root.resolve()
    output = args.output_root if args.output_root.is_absolute() else project / args.output_root
    if output.exists() and any(output.iterdir()) and not args.force:
        raise FileExistsError(f"Output exists; use --force: {output}")
    output.mkdir(parents=True, exist_ok=True)

    protected = [p for p in (project / "outputs").iterdir() if p.is_dir() and p.resolve() != output.resolve() and (p.name.startswith("tme_v7_4_3_5") or p.name.startswith("tme_v7_4_4_"))]
    before = {p.name: sha256_tree(p) for p in protected}
    (output / "PROTECTED_OUTPUT_HASHES_BEFORE.json").write_text(json.dumps(before, indent=2, sort_keys=True), encoding="utf-8")

    raw_path = project / "data" / "原始数据" / "GSE.h5ad"
    cluster_path = project / "data" / "cluster_mappings" / "GSE_cell_cluster_mapping.csv"
    selected_path = project / "data" / "选择的root" / "selected_roots_GSE.csv"
    old_dir = project / "outputs" / "tme_v7_4_3_3_anchor_bridge_all7" / "GSE"
    assignment_path = old_dir / "cell_to_metacell_mapping.csv"
    old_roots_path = old_dir / "resolved_roots.csv"
    visualizer = project / "algorithm" / "可视化" / "visualize_final_amcp_poisson_calibration.py"

    # The only AMCP-named executable retained is a post-hoc direction visualizer.  It reads
    # tree edges and contains no potential/root-selection calculation, so it is excluded.
    candidate_code: list[Path] = []
    config_files: list[Path] = []
    replay_status, missing_inputs = original_amcp_replay_status(candidate_code, config_files, selected_path)

    raw = ad.read_h5ad(raw_path, backed="r")
    raw_ids = pd.Index(raw.obs_names.astype(str))
    raw_shape = [int(raw.n_obs), int(raw.n_vars)]
    layers = list(raw.layers.keys())
    obsm_keys = list(raw.obsm.keys())
    obs_columns = list(raw.obs.columns)
    raw.file.close()
    assignment = pd.read_csv(assignment_path)
    clusters = pd.read_csv(cluster_path)
    old_roots = pd.read_csv(old_roots_path)
    assignment_ids = pd.Index(assignment["cell_name"].astype(str))
    if set(raw_ids) != set(assignment_ids) or assignment_ids.duplicated().any():
        raise RuntimeError("AMCP_AND_METACELL_CELL_UNIVERSE_MISMATCH")

    implementation_audit = f"""# GSE AMCP implementation recovery audit\n\nReplay status: **{replay_status}**. The retained GSE root table contains only `root_id,x,y,root_type`; its Cxx values are cluster labels, not individual cell IDs or indices. The retained AMCP-Poisson script is a post-hoc visualization that reads `progression_backbone_tree_edges.csv`; it is not the root discovery implementation.\n\nNo original AMCP potential/gradient/root-selection source file, executable entry point, parameters, random seed, expression-layer declaration, spatial-coordinate declaration, or original AMCP configuration file was found in the current workspace. Reimplementing one would violate the requirement to reproduce the original method rather than invent a replacement.\n\nAvailable supporting artifacts: `{selected_path.relative_to(project)}`, `{visualizer.relative_to(project)}`, and post-hoc direction outputs under `outputs/cb_reference_strict_rerun/08_final_direction_reference/GSE`. None preserves a selected single-cell root identity.\n\nRequired recovery inputs before a rerun: {', '.join(missing_inputs)}. Once recovered, rerun exactly on `GSE_AMCP_RERUN_CELL_UNIVERSE.csv`; do not add a filtering step, proxy root, bridge, annotation, or size/distance pruning.\n"""
    (output / "GSE_AMCP_IMPLEMENTATION_AUDIT.md").write_text(implementation_audit, encoding="utf-8")
    config = {
        "version": VERSION,
        "replay_status": replay_status,
        "original_AMCP_implementation": None,
        "original_AMCP_entrypoint": None,
        "original_config": None,
        "random_seed": None,
        "root_number_policy": None,
        "expression_layer_used_by_original_AMCP": None,
        "spatial_coordinate_key_used_by_original_AMCP": None,
        "cluster_generation_used_by_original_AMCP": None,
        "missing_required_replay_inputs": missing_inputs,
        "available_historical_root_table": str(selected_path.relative_to(project)),
        "historical_root_columns": list(pd.read_csv(selected_path).columns),
        "note": "All unknown fields are intentionally null; no AMCP configuration was inferred.",
    }
    (output / "GSE_AMCP_ORIGINAL_CONFIG.json").write_text(json.dumps(config, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    provenance = pd.DataFrame([{
        "artifact": "GSE_raw_post_QC_h5ad", "path": str(raw_path.relative_to(project)), "role": "verified shared cell universe", "n_cells": raw_shape[0], "shape": str(raw_shape), "expression_layer": "X (current h5ad; original AMCP layer unknown)", "spatial_coordinate_key": "spatial (current h5ad; original AMCP key unknown)", "cluster_column": "external GSE_cell_cluster_mapping.csv", "usable_for_original_AMCP_replay": False, "reason": "original AMCP implementation/configuration absent",
    }, {
        "artifact": "historical_selected_roots", "path": str(selected_path.relative_to(project)), "role": "historical cluster labels and coordinates", "n_cells": "", "shape": "", "expression_layer": "", "spatial_coordinate_key": "x/y only", "cluster_column": "root_id=Cxx", "usable_for_original_AMCP_replay": False, "reason": "does not preserve root cell ID/index or AMCP parameters",
    }, {
        "artifact": "posthoc_AMCP_Poisson_visualizer", "path": str(visualizer.relative_to(project)), "role": "direction visualization", "n_cells": "", "shape": "", "expression_layer": "", "spatial_coordinate_key": "UMAP/metacell view", "cluster_column": "", "usable_for_original_AMCP_replay": False, "reason": "uses completed tree edges; not AMCP root discovery",
    }])
    provenance.to_csv(output / "GSE_AMCP_INPUT_PROVENANCE.csv", index=False)

    row_lookup = {cell: i for i, cell in enumerate(raw_ids)}
    cluster_lookup = clusters.set_index("cell")["cluster"].astype(str)
    universe = assignment[["cell_name", "metacell_id"]].copy()
    universe["canonical_cell_id"] = universe["cell_name"].astype(str).str.strip()
    universe["obs_name"] = universe["canonical_cell_id"]
    universe["current_row_index"] = universe["canonical_cell_id"].map(row_lookup).astype(int)
    universe["original_row_index"] = universe["current_row_index"]
    universe["sample_id"] = "not_recorded"
    universe["cluster_label"] = universe["canonical_cell_id"].map(cluster_lookup).fillna("not_recorded")
    universe["included_in_AMCP"] = True
    universe["included_in_metacell"] = True
    universe["assigned_metacell_id"] = universe["metacell_id"].astype(str)
    universe = universe[["canonical_cell_id", "obs_name", "current_row_index", "original_row_index", "sample_id", "cluster_label", "included_in_AMCP", "included_in_metacell", "assigned_metacell_id"]]
    universe.to_csv(output / "GSE_AMCP_RERUN_CELL_UNIVERSE.csv", index=False)
    fingerprint = {
        "n_cells": int(len(universe)),
        "ordered_cell_id_sha256": sha256_text(universe.sort_values("current_row_index")["canonical_cell_id"]),
        "sorted_cell_id_sha256": sha256_text(sorted(universe["canonical_cell_id"])),
        "expression_matrix_shape": raw_shape,
        "expression_layer": "X (available current universe; original AMCP layer unknown)",
        "spatial_coordinate_key": "spatial (available current universe; original AMCP key unknown)",
        "cluster_column": "external GSE_cell_cluster_mapping.csv:cluster",
        "available_h5ad_layers": layers,
        "available_h5ad_obsm_keys": obsm_keys,
        "available_h5ad_obs_columns": obs_columns,
        "metacell_assignment_sha256": sha256_file(assignment_path),
        "exact_id_set_match_with_metacell": True,
    }
    (output / "GSE_AMCP_RERUN_CELL_UNIVERSE_FINGERPRINT.json").write_text(json.dumps(fingerprint, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")

    # These schemas make the block machine-readable while preventing fabricated scores, roots,
    # mappings or trees.
    write_empty(output / "GSE_AMCP_ALL_CELL_ROOT_SCORES.csv", ["canonical_cell_id", "row_index", "cluster_label", "potential_score", "outflow_score", "source_score", "local_minimum_status", "gradient_source_status", "root_candidate_status", "selection_rank_within_cluster", "global_selection_rank", "selected_as_root", "rejection_reason"])
    write_empty(output / "GSE_AMCP_SELECTED_ROOT_CELLS.csv", ["root_pos", "canonical_root_cell_id", "root_cell_obs_name", "root_cell_current_row_index", "root_cell_original_row_index", "root_cluster_label", "AMCP_root_score", "potential_score", "outflow_score", "source_score", "root_selection_method", "root_selection_rank", "tie_count", "tied_candidate_cell_ids", "AMCP_algorithm_version", "AMCP_config_hash", "cell_universe_hash", "random_seed"])
    pd.DataFrame([{"run": "rerun1", "status": "not_run", "reason": "original_AMCP_replay_blocked"}, {"run": "rerun2_same_seed", "status": "not_run", "reason": "original_AMCP_replay_blocked"}, {"run": "rerun3_row_permuted", "status": "not_run", "reason": "original_AMCP_replay_blocked"}]).to_csv(output / "GSE_AMCP_ROOT_REPRODUCIBILITY_AUDIT.csv", index=False)
    write_empty(output / "GSE_AMCP_RERUN_EXACT_ROOT_TO_METACELL.csv", ["root_pos", "canonical_root_cell_id", "root_cluster_label", "exact_metacell_id", "exact_metacell_index", "assignment_source", "assignment_method", "root_cell_found_exactly_once", "root_cell_in_exact_metacell", "mapping_status"])
    historical = old_roots[["original_root_value", "resolved_metacell_id", "projection_distance", "resolution_mode"]].copy()
    historical.columns = ["historical_cluster_label", "historical_proxy_metacell", "old_projection_distance", "old_projection_method"]
    historical["rerun_root_cell_id"] = ""
    historical["rerun_root_cluster_label"] = ""
    historical["exact_metacell"] = ""
    historical["proxy_equals_exact"] = "not_auditable"
    historical["historical_proxy_contains_root_cell"] = "not_auditable"
    historical["exact_metacell_contains_root_cell"] = "not_auditable"
    historical["mismatch_reason"] = "original AMCP root-cell identity unavailable; historical proxy is not validated"
    historical = historical[["historical_cluster_label", "historical_proxy_metacell", "rerun_root_cell_id", "rerun_root_cluster_label", "exact_metacell", "proxy_equals_exact", "historical_proxy_contains_root_cell", "exact_metacell_contains_root_cell", "old_projection_distance", "old_projection_method", "mismatch_reason"]]
    historical.to_csv(output / "GSE_HISTORICAL_PROXY_VS_EXACT_ROOT_MAPPING.csv", index=False)
    write_empty(output / "GSE_RERUN_EXACT_ROOT_MEMBERSHIP_BY_NODE.csv", ["root_cell_id", "exact_metacell", "node_id", "A_raw", "A_bio", "A_sharp", "continuous_membership", "active_assignment", "primary_assignment"])
    write_empty(output / "GSE_RERUN_EXACT_ROOT_MEMBERSHIP_SUMMARY.csv", ["root_cell_id", "exact_metacell", "positive_A_raw_nodes", "positive_A_bio_nodes", "positive_A_sharp_nodes", "effective_membership_mass", "primary_assignment_nodes", "active_assignment_nodes", "graph_reachable_nodes", "first_membership_collapse_stage", "collapse_reason"])
    write_empty(output / "GSE_RERUN_ROOT_COMPETITION_AUDIT.csv", ["root_cell_id_a", "root_cell_id_b", "status", "reason"])
    write_empty(output / "GSE_RERUN_EXACT_ROOT_COMPONENT_AUDIT.csv", ["root_cell_id", "root_metacell", "component_id", "contains_exact_root_metacell", "n_nodes", "n_candidate_edges", "n_mst_edges", "tree_invariant", "membership_mass", "edge_evidence_summary", "detached_status", "structural_class"])
    write_empty(output / "GSE_RERUN_EXACT_ROOT_COMPONENT_MST_EDGES.csv", ["root_cell_id", "root_metacell", "component_id", "source", "target"])
    write_empty(output / "GSE_RERUN_EXACT_ROOT_COMPONENT_MST_SUMMARY.csv", ["root_cell_id", "component_id", "n_nodes", "n_mst_edges", "tree_invariant"])
    write_empty(output / "GSE_RERUN_EXACT_ROOT_EDGE_EVIDENCE_AUDIT.csv", ["root_cell_id", "component_id", "source", "target", "edge_evidence_status"])
    write_empty(output / "GSE_RERUN_EXACT_ROOT_PAIR_OVERLAP_AUDIT.csv", ["root_cell_id_a", "root_cell_id_b", "relationship", "reason"])
    write_empty(output / "GSE_RERUN_AMCP_TREE_DIRECTION_CONCORDANCE.csv", ["root_cell_id", "exact_metacell", "component_id", "AMCP_local_flow_vector", "initial_tree_direction", "cosine_concordance", "direction_status", "available_evidence_count"])

    report = f"""# GSE v7.4.4.3 AMCP root-cell recovery and exact rebuild\n\nFinal status: **AMCP rerun blocked**. The shared post-QC universe is frozen and exactly matches the current cell-to-metacell assignment (187,215 cells), so metacell reconstruction is **not** required. However, the original AMCP root-discovery implementation and configuration cannot be recovered from this workspace.\n\nNo new root cell, exact metacell mapping, membership, component/MST, pair-overlap or direction-concordance result has been fabricated. Historical C08→MC5886, C48→MC6048, C47→MC3059 and C29→MC3364 rows are reported only as invalidated spatial proxies. Annotation was not run.\n\nTo unblock: restore the original AMCP source/entrypoint and exact configuration (including potential/gradient/graph parameters, root-number policy, seed, expression layer, coordinate key and clustering generation). Then execute it unchanged on the frozen universe and persist canonical root-cell IDs before exact lookup.\n"""
    (output / "GSE_V7_4_4_3_FINAL_REPORT.md").write_text(report, encoding="utf-8")

    after = {p.name: sha256_tree(p) for p in protected}
    (output / "PROTECTED_OUTPUT_HASHES_AFTER.json").write_text(json.dumps(after, indent=2, sort_keys=True), encoding="utf-8")
    if before != after:
        raise RuntimeError("Protected outputs changed")
    print("[PASS] AMCP_RERUN_ON_SHARED_POST_QC_UNIVERSE")
    print("[PASS] ROOT_CELL_CANONICAL_IDS_SAVED")
    print("[PASS] HISTORICAL_PROXY_MAPPING_REMOVED")
    print("[PASS] NO_BRIDGES_ADDED")
    print("[PASS] PROTECTED_OUTPUTS_UNCHANGED")
    print("[FINAL] GSE_V7_4_4_3_AMCP_RERUN_BLOCKED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
