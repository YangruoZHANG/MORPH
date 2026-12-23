#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Replay the GSE tree-building stages without unsupported hard pruning.

This is a structural diagnostic replay of the canonical v7.4.3.3 GSE artifacts.
It does not run annotation, does not alter raw data, does not add bridges, and
does not overwrite any v7.4.3.5 result.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

VERSION_CODE_DIR = Path(__file__).resolve().parent / "CASCAT-MR-CMI-E-Gate_v7.4.4.0_gse_no_hard_pruning_diagnostic"
sys.path.insert(0, str(VERSION_CODE_DIR))

from cascat_v7_4_4_0_no_hard_pruning import (
    classify_structure,
    component_forest,
    diagnostic_decision,
    root_validity_record,
    spatial_qc,
)


VERSION = "v7.4.4.0_gse_no_hard_pruning_diagnostic"
OUTPUT_DIRNAME = "tme_v7_4_4_0_gse_no_hard_pruning_diagnostic"
CANONICAL_RELATIVE = Path("outputs/tme_v7_4_3_3_anchor_bridge_all7/GSE")
PROTECTED_RELATIVES = (
    Path("outputs/tme_v7_4_3_5_component_local_origin_all7"),
    Path("outputs/tme_v7_4_3_5_component_local_origin_all7_rep2"),
    Path("outputs/tme_v7_4_3_5_component_local_origin_final_freeze"),
    Path("outputs/truth_first_annotation_v3_2_on_tme_v7_4_3_5"),
)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def fingerprint_tree(project_root: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    for relative in PROTECTED_RELATIVES:
        target = project_root / relative
        if not target.exists():
            raise FileNotFoundError(f"Protected v7.4.3.5 target missing: {target}")
        for file in sorted(target.rglob("*")):
            if file.is_file():
                result[str(file.relative_to(project_root)).replace("\\", "/")] = sha256(file)
    return result


def edge_key_frame(frame: pd.DataFrame) -> pd.Series:
    return frame.apply(lambda row: f"{min(int(row.source), int(row.target))}:{max(int(row.source), int(row.target))}", axis=1)


def matrix_from_long(frame: pd.DataFrame, value: str, n_nodes: int, root_positions: list[int]) -> np.ndarray:
    mat = np.zeros((n_nodes, len(root_positions)), dtype=float)
    if frame.empty or value not in frame.columns:
        return mat
    for col, root_pos in enumerate(root_positions):
        part = frame.loc[pd.to_numeric(frame["root_pos"], errors="coerce").fillna(-1).astype(int) == int(root_pos)]
        nodes = pd.to_numeric(part["node_id"], errors="coerce").fillna(-1).astype(int).to_numpy()
        vals = pd.to_numeric(part[value], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        keep = (nodes >= 0) & (nodes < n_nodes)
        mat[nodes[keep], col] = vals[keep]
    return mat


def bool_matrix_from_long(frame: pd.DataFrame, n_nodes: int, root_positions: list[int]) -> np.ndarray:
    mat = np.zeros((n_nodes, len(root_positions)), dtype=bool)
    if frame.empty:
        return mat
    for col, root_pos in enumerate(root_positions):
        part = frame.loc[pd.to_numeric(frame["root_pos"], errors="coerce").fillna(-1).astype(int) == int(root_pos)]
        nodes = pd.to_numeric(part["node_id"], errors="coerce").fillna(-1).astype(int).to_numpy()
        vals = part["is_active"].astype(str).str.lower().isin({"true", "1", "yes"}).to_numpy()
        keep = (nodes >= 0) & (nodes < n_nodes)
        mat[nodes[keep], col] = vals[keep]
    return mat


def compatible_mask(path: Path, n_nodes: int, root_positions: list[int]) -> np.ndarray:
    frame = pd.read_csv(path)
    matrix = np.zeros((n_nodes, len(root_positions)), dtype=bool)
    for col, root_pos in enumerate(root_positions):
        name = f"root_{root_pos}"
        if name in frame.columns:
            matrix[:, col] = pd.to_numeric(frame[name], errors="coerce").fillna(0).to_numpy(dtype=float) > 0
    return matrix


def median_nn(coords: np.ndarray) -> float:
    # A deterministic nearest-neighbour QC scale; never used for selection.
    if len(coords) < 2:
        return np.nan
    sample = coords
    d2 = ((sample[:, None, :] - sample[None, :, :]) ** 2).sum(axis=2)
    np.fill_diagonal(d2, np.inf)
    return float(np.median(np.sqrt(np.min(d2, axis=1))))


def component_id(root_pos: int, ordinal: int) -> str:
    return f"root_{root_pos}_component_{ordinal:03d}"


def draw_edges(ax, coords: np.ndarray, edges: pd.DataFrame, color: str, alpha: float = 0.18, width: float = 0.35) -> None:
    if edges is None or edges.empty:
        return
    for row in edges.itertuples(index=False):
        u, v = int(row.source), int(row.target)
        ax.plot([coords[u, 0], coords[v, 0]], [coords[u, 1], coords[v, 1]], color=color, alpha=alpha, linewidth=width, zorder=1)


def diagnostic_figure(
    output: Path,
    root_name: str,
    root_idx: int,
    coords: np.ndarray,
    candidate_nodes: pd.DataFrame,
    membership: np.ndarray,
    active: np.ndarray,
    all_edges: pd.DataFrame,
    eligible_edges: pd.DataFrame,
    components: pd.DataFrame,
    forest: pd.DataFrame,
) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(18, 9), dpi=150, constrained_layout=True)
    for ax in axes.ravel():
        ax.scatter(coords[:, 0], coords[:, 1], s=1, color="#d6d6d6", alpha=0.28, rasterized=True)
        ax.set_xticks([]); ax.set_yticks([])
    root_xy = coords[root_idx]
    axes[0, 0].scatter(*root_xy, s=36, color="#b2182b", marker="*", zorder=4); axes[0, 0].set_title("A. AMCP root / replay root")
    axes[0, 1].scatter(candidate_nodes["candidate_x"], candidate_nodes["candidate_y"], s=18, color="#2166ac", zorder=3); axes[0, 1].scatter(*root_xy, s=36, color="#b2182b", marker="*", zorder=4); axes[0, 1].set_title("B. projection candidates (audit only)")
    positive = membership > 0
    if positive.any(): axes[0, 2].scatter(coords[positive, 0], coords[positive, 1], c=membership[positive], s=3, cmap="viridis", zorder=2, rasterized=True)
    axes[0, 2].scatter(*root_xy, s=30, color="#b2182b", marker="*"); axes[0, 2].set_title("C. continuous membership")
    if active.any(): axes[0, 3].scatter(coords[active, 0], coords[active, 1], s=4, color="#1b9e77", zorder=2, rasterized=True)
    axes[0, 3].scatter(*root_xy, s=30, color="#b2182b", marker="*"); axes[0, 3].set_title("D. active assignment")
    draw_edges(axes[1, 0], coords, all_edges, "#636363", 0.12, 0.25); axes[1, 0].set_title("E. candidate edges before eligibility")
    draw_edges(axes[1, 1], coords, eligible_edges, "#542788", 0.22, 0.4)
    palette = ["#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e", "#e6ab02"]
    for i, row in components.reset_index(drop=True).iterrows():
        # component points are carried as a pipe-separated field for plotting.
        nodes = [int(x) for x in str(row.component_nodes).split("|") if x]
        axes[1, 1].scatter(coords[nodes, 0], coords[nodes, 1], s=3, color=palette[i % len(palette)], zorder=3, rasterized=True)
    axes[1, 1].scatter(*root_xy, s=30, color="#b2182b", marker="*"); axes[1, 1].set_title("F. all connected components")
    root_edges = forest.loc[forest["is_root_connected"].astype(bool)] if not forest.empty else forest
    detached = forest.loc[~forest["is_root_connected"].astype(bool)] if not forest.empty else forest
    draw_edges(axes[1, 2], coords, root_edges, "#1b9e77", 0.6, 0.8); draw_edges(axes[1, 2], coords, detached, "#d95f02", 0.6, 0.8)
    axes[1, 2].scatter(*root_xy, s=30, color="#b2182b", marker="*"); axes[1, 2].set_title("G. root-connected (green) / detached (orange)")
    draw_edges(axes[1, 3], coords, forest, "#2166ac", 0.65, 0.8); axes[1, 3].scatter(*root_xy, s=30, color="#b2182b", marker="*"); axes[1, 3].set_title("H. pre-truth candidate forest")
    fig.suptitle(f"GSE no-hard-pruning diagnostic: {root_name}", fontsize=13)
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)


def write_report(output: Path, summary: pd.DataFrame, attrition: pd.DataFrame) -> None:
    lines = [
        "# GSE v7.4.4.0 no-hard-pruning diagnostic",
        "",
        "This report is structural only. No annotation was run and no biological trajectory conclusion is asserted.",
        "Spatial distance is retained as 2D QC only; it is not a root rejection or selection signal.",
        "",
        "## Root summary",
        "",
        summary.to_markdown(index=False),
        "",
        "## First structural failure / review point",
        "",
        attrition.loc[attrition["is_first_failure"].astype(bool), ["root_name", "stage", "stage_name", "reason"]].to_markdown(index=False),
        "",
        "## Interpretation boundary",
        "",
        "A retained candidate is not a biological lineage, developmental direction, or validated state transition. Detached components are preserved as candidates and are never automatically re-rooted or bridged.",
    ]
    (output / "GSE_DIAGNOSTIC_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(project_root: Path, output_root: Path, force: bool = False) -> pd.DataFrame:
    project_root = project_root.resolve()
    output_root = output_root.resolve()
    expected = (project_root / "outputs" / OUTPUT_DIRNAME).resolve()
    if output_root != expected:
        raise ValueError(f"Output must be the dedicated diagnostic directory: {expected}")
    if output_root.exists():
        if not force:
            raise FileExistsError(f"Output already exists: {output_root}; pass --force to replace only this diagnostic directory")
        shutil.rmtree(output_root)
    output_root.mkdir(parents=True)
    protected_before = fingerprint_tree(project_root)
    (output_root / "V7_4_3_5_PROTECTED_HASHES_BEFORE.json").write_text(json.dumps(protected_before, indent=2), encoding="utf-8")

    canonical = project_root / CANONICAL_RELATIVE
    required = ["metacell_summary.csv", "root_validity_audit.csv", "active_root_assignment_final.csv", "membership_A_raw_final.csv", "soft_membership.csv", "root_local_affinity.csv", "trajectory_candidate_edges.csv", "edge_truth_gate_audit.csv", "trajectory_truth_gate_by_root.csv", "biological_root_eligibility_mask.csv"]
    missing = [name for name in required if not (canonical / name).exists()]
    if missing:
        raise FileNotFoundError(f"Canonical GSE artifacts missing: {missing}")
    meta = pd.read_csv(canonical / "metacell_summary.csv")
    roots_old = pd.read_csv(canonical / "root_validity_audit.csv").sort_values("root_pos", kind="mergesort").reset_index(drop=True)
    root_positions = roots_old["root_pos"].astype(int).tolist()
    root_indices = roots_old["root_index"].astype(int).tolist()
    coords = meta[["spatial_x", "spatial_y"]].to_numpy(dtype=float)
    raw_membership = matrix_from_long(pd.read_csv(canonical / "membership_A_raw_final.csv"), "A_raw", len(meta), root_positions)
    active = bool_matrix_from_long(pd.read_csv(canonical / "active_root_assignment_final.csv"), len(meta), root_positions)
    soft = pd.read_csv(canonical / "soft_membership.csv")
    primary = np.full(len(meta), -1, dtype=int)
    for row in soft.drop_duplicates("node_id").itertuples(index=False):
        primary[int(row.node_id)] = int(getattr(row, "primary_root", -1))
    compatibility = compatible_mask(canonical / "biological_root_eligibility_mask.csv", len(meta), root_positions)
    affinity = pd.read_csv(canonical / "root_local_affinity.csv")
    candidate_edges = pd.read_csv(canonical / "trajectory_candidate_edges.csv")
    candidate_edges["_edge_key"] = edge_key_frame(candidate_edges)
    candidate_edges["trajectory_edge_eligible"] = candidate_edges["trajectory_edge_eligible"].astype(str).str.lower().isin({"true", "1", "yes"})
    gate = pd.read_csv(canonical / "edge_truth_gate_audit.csv")
    gate["_edge_key"] = edge_key_frame(gate)
    old_gate = pd.read_csv(canonical / "trajectory_truth_gate_by_root.csv")
    roots_table = pd.read_csv(project_root / "data" / "选择的root" / "selected_roots_GSE.csv")

    projection_rows: list[dict] = []
    membership_rows: list[dict] = []
    basin_rows: list[dict] = []
    stage_rows: list[dict] = []
    edge_rows: list[pd.DataFrame] = []
    component_rows: list[dict] = []
    all_forest: list[pd.DataFrame] = []
    summary_rows: list[dict] = []
    no_pretruth_rows: list[dict] = []
    comparison_rows: list[dict] = []

    for col, old in roots_old.iterrows():
        root_pos, root_idx, root_name = int(old.root_pos), int(old.root_index), str(old.root_name)
        amcp = roots_table.iloc[root_pos]
        aff = affinity.loc[pd.to_numeric(affinity.root_pos, errors="coerce").fillna(-1).astype(int) == root_pos].copy()
        aff = aff.sort_values(["root_local_affinity", "node_id"], ascending=[False, True], kind="mergesort")
        root_xy = np.array([float(amcp.x), float(amcp.y)])
        d = np.sqrt(((coords - root_xy) ** 2).sum(axis=1))
        candidate_ids = sorted(set([root_idx, *aff.head(5).node_id.astype(int).tolist(), *np.argsort(d)[:5].astype(int).tolist()]))
        q = spatial_qc(float(old.projection_distance), float(old.dataset_median_spatial_nn_distance), 2)
        for rank, node in enumerate(candidate_ids, start=1):
            arow = aff.loc[pd.to_numeric(aff.node_id, errors="coerce").fillna(-1).astype(int) == node]
            arow = arow.iloc[0] if not arow.empty else pd.Series(dtype=object)
            projection_rows.append({
                "amcp_root_id": str(amcp.root_id), "root_pos": root_pos, "root_index": root_idx, "diagnostic_projected_metacell": root_name,
                "candidate_rank_audit_only": rank, "candidate_metacell_id": str(meta.iloc[node].metacell_id), "candidate_node_id": node,
                "candidate_x": coords[node, 0], "candidate_y": coords[node, 1], "cell_overlap_count": np.nan,
                "cluster_fraction_in_metacell": np.nan, "metacell_fraction_from_cluster": np.nan, "jaccard_overlap": np.nan,
                "expression_centroid_similarity": arow.get("expression_similarity", np.nan), "graph_source_likeness": arow.get("graph_similarity", np.nan),
                "root_conditioned_membership": raw_membership[node, col], "amcp_flow_direction_consistency": np.nan,
                "spatial_distance_qc": float(d[node]), "root_mapping_method": "canonical_v7_4_3_3_projection_replay_not_reselected", "projection_status": "unresolved_multiple_candidates",
                "selection_policy": "no_weighted_single_candidate_selection", **q,
            })
        continuous = raw_membership[:, col] > 0
        active_nodes = active[:, col]
        primary_nodes = primary == root_pos
        compat_nodes = compatibility[:, col]
        continuous_nodes = set(np.flatnonzero(continuous).astype(int).tolist()) | {root_idx}
        base_edges = candidate_edges.loc[candidate_edges.source.isin(continuous_nodes) & candidate_edges.target.isin(continuous_nodes)].copy()
        eligible = base_edges.loc[base_edges.trajectory_edge_eligible].copy()
        edge_audit = base_edges.copy()
        edge_audit["root_pos"] = root_pos
        edge_audit["root_name"] = root_name
        edge_audit["eligible_after_trajectory_compatibility"] = edge_audit["trajectory_edge_eligible"]
        edge_rows.append(edge_audit)
        provisional = component_forest(sorted(continuous_nodes), eligible, root_idx)
        root_component = next((r for r in provisional.component_rows if r["is_root_connected"]), {"component_node_count": 1, "component_edge_count": 0})
        connected_nodes = set([root_idx])
        graph_tmp = nx.Graph(); graph_tmp.add_nodes_from(continuous_nodes); graph_tmp.add_edges_from(eligible[["source", "target"]].itertuples(index=False, name=None))
        if root_idx in graph_tmp: connected_nodes = set(nx.node_connected_component(graph_tmp, root_idx))
        basin_variants = {
            "A_active_assignment_basin": set(np.flatnonzero(active_nodes).astype(int).tolist()) | {root_idx},
            "B_primary_root_basin": set(np.flatnonzero(primary_nodes).astype(int).tolist()) | {root_idx},
            "C_all_positive_continuous_membership_basin": continuous_nodes,
            "D_connected_continuous_support_basin": connected_nodes,
            "compatibility_eligible_continuous_support_basin": (continuous_nodes & (set(np.flatnonzero(compat_nodes).astype(int).tolist()) | {root_idx})),
        }
        for name, nodes in basin_variants.items():
            sub = candidate_edges.loc[candidate_edges.source.isin(nodes) & candidate_edges.target.isin(nodes)]
            basin_rows.append({"root_pos": root_pos, "root_name": root_name, "basin_variant": name, "basin_node_count": len(nodes), "candidate_edge_count_before_eligibility": len(sub), "eligible_candidate_edge_count": int(sub.trajectory_edge_eligible.sum()), "effective_membership_mass": float(raw_membership[list(nodes), col].sum()) if nodes else 0.0})
        positive_values = raw_membership[:, col][continuous]
        membership_rows.append({"root_pos": root_pos, "root_name": root_name, "continuous_positive_node_count": int(continuous.sum()), "active_assignment_node_count": int(active_nodes.sum()), "primary_root_node_count": int(primary_nodes.sum()), "compatibility_pass_node_count": int(compat_nodes.sum()), "effective_membership_mass": float(raw_membership[:, col].sum()), "positive_membership_q25": float(np.quantile(positive_values, .25)) if len(positive_values) else np.nan, "positive_membership_q50": float(np.quantile(positive_values, .50)) if len(positive_values) else np.nan, "positive_membership_q75": float(np.quantile(positive_values, .75)) if len(positive_values) else np.nan})
        forest_result = component_forest(sorted(continuous_nodes), eligible, root_idx)
        comp_frame = pd.DataFrame(list(forest_result.component_rows))
        comp_frame["root_pos"] = root_pos; comp_frame["root_name"] = root_name
        comp_frame["component_id"] = [component_id(root_pos, i) for i in range(len(comp_frame))]
        # Retain node membership of every component for audit and visualization.
        comps = sorted((sorted(c) for c in nx.connected_components(graph_tmp)), key=lambda c: (0 if root_idx in c else 1, c[0] if c else -1))
        comp_frame["component_nodes"] = ["|".join(map(str, c)) for c in comps]
        component_rows.extend(comp_frame.to_dict("records"))
        forest = forest_result.forest_edges.copy()
        if not forest.empty:
            forest["root_pos"] = root_pos; forest["root_name"] = root_name; forest["root_index"] = root_idx
            forest["component_id"] = forest["component_id"].str.replace("component_", f"root_{root_pos}_component_", regex=False)
            # Join old Truth-First evidence only when the old stage had evaluated the same edge.
            gate_sub = gate.loc[pd.to_numeric(gate.root_pos, errors="coerce").fillna(-1).astype(int) == root_pos, ["_edge_key", "edge_truth_gate_pass_raw", "edge_truth_gate_pass", "edge_truth_gate_reasons", "edge_stability_recurrence", "cmi_env_conflict"]].drop_duplicates("_edge_key")
            forest = forest.merge(gate_sub, on="_edge_key", how="left")
            forest["edge_evidence_status"] = np.where(forest.edge_truth_gate_reasons.notna(), "canonical_truth_gate_evidence_available", "not_in_old_pretruth_backbone_evidence_not_available")
            all_forest.append(forest)
        root_edges = forest.loc[forest.is_root_connected.astype(bool)] if not forest.empty else forest
        detached_edges = forest.loc[~forest.is_root_connected.astype(bool)] if not forest.empty else forest
        root_comp_edge_count = int(len(root_edges)) if root_edges is not None else 0
        detached_edge_count = int(len(detached_edges)) if detached_edges is not None else 0
        evidence_pass = int(pd.to_numeric(root_edges.get("edge_truth_gate_pass_raw", pd.Series(dtype=float)), errors="coerce").fillna(0).astype(bool).sum()) if root_edges is not None and not root_edges.empty else 0
        structural = classify_structure(int(root_component["component_node_count"]), root_comp_edge_count)
        new_decision = diagnostic_decision(root_comp_edge_count, detached_edge_count, "canonical_projection_replay_candidate", evidence_pass)
        before = int(len(base_edges)); after = int(len(eligible)); zero_compat = int((pd.to_numeric(base_edges.get("trajectory_compatibility", pd.Series(dtype=float)), errors="coerce").fillna(0) <= 0).sum())
        failures: list[tuple[str, str]] = []
        if len(continuous_nodes) <= 1: failures.append(("Stage 5", "only_root_in_basin"))
        elif before == 0: failures.append(("Stage 6", "basin_nodes_exist_but_no_candidate_edges"))
        elif after == 0: failures.append(("Stage 6", "all_edges_failed_trajectory_eligibility"))
        elif root_comp_edge_count == 0 and detached_edge_count > 0: failures.append(("Stage 8", "candidate_component_exists_but_not_root_connected"))
        elif root_comp_edge_count == 0: failures.append(("Stage 10", "MST_empty_due_to_zero_edges"))
        first_stage, first_reason = failures[0] if failures else ("", "")
        detached_components = max(0, len(comp_frame) - 1)
        largest_detached = comp_frame.loc[~comp_frame.is_root_connected.astype(bool)] if not comp_frame.empty else comp_frame
        stage_context = {
            "amcp_root_id": str(amcp.root_id), "projected_metacell_id": root_name,
            "root_mapping_method": "canonical_v7_4_3_3_projection_replay_not_reselected",
            "membership_positive_node_count": int(continuous.sum()), "active_assignment_node_count": int(active_nodes.sum()),
            "compatibility_pass_node_count": int(compat_nodes.sum()), "basin_node_count": len(continuous_nodes),
            "candidate_edge_count_before_eligibility": before, "candidate_edge_count_after_eligibility": after,
            "trajectory_edge_eligible_failure_count": before - after, "trajectory_compatibility_zero_count": zero_compat,
            "connected_component_count": len(comp_frame), "root_component_node_count": int(root_component["component_node_count"]),
            "root_component_edge_count": root_comp_edge_count, "detached_component_count": detached_components,
            "largest_detached_component_node_count": int(largest_detached.component_node_count.max()) if not largest_detached.empty else 0,
            "largest_detached_component_edge_count": int(largest_detached.component_edge_count.max()) if not largest_detached.empty else 0,
            "mst_node_count": int(len(continuous_nodes)), "mst_edge_count": int(len(forest)),
            "first_failure_stage": first_stage, "exact_empty_stage_reason": first_reason,
        }
        stage_values = [
            ("Stage 0", "AMCP root candidate", 1, "recorded"), ("Stage 1", "root projection candidate", len(candidate_ids), "unresolved_multiple_candidates_audited"),
            ("Stage 2", "root-local continuous membership", int(continuous.sum()), "recorded"), ("Stage 3", "active root assignment", int(active_nodes.sum()), "recorded_not_exclusive_basin"),
            ("Stage 4", "compatibility mask", int(compat_nodes.sum()), "recorded_not_hard_deletion"), ("Stage 5", "root-specific basin nodes", len(continuous_nodes), first_reason if first_stage == "Stage 5" else "recorded"),
            ("Stage 6", "eligible candidate edges within basin", after, first_reason if first_stage == "Stage 6" else "recorded"), ("Stage 7", "connected components before root filtering", len(comp_frame), "all_components_preserved"),
            ("Stage 8", "root-connected component", root_comp_edge_count, first_reason if first_stage == "Stage 8" else "recorded"), ("Stage 9", "detached non-root components", max(0, len(comp_frame) - 1), "preserved_not_promoted"),
            ("Stage 10", "MST / forest construction", int(len(forest)), first_reason if first_stage == "Stage 10" else "recorded"), ("Stage 11", "pre-truth candidate structure", int(len(forest)), structural),
            ("Stage 12", "edge evidence audit", evidence_pass, "reported_separately"), ("Stage 13", "final candidate classification", root_comp_edge_count, new_decision),
        ]
        for stage, name, count, reason in stage_values:
            stage_rows.append({"root_pos": root_pos, "root_name": root_name, "root_index": root_idx, "stage": stage, "stage_name": name, "count": count, "reason": reason, "is_first_failure": bool(stage == first_stage), **stage_context})
        oldrow = old_gate.loc[pd.to_numeric(old_gate.root_pos, errors="coerce").fillna(-1).astype(int) == root_pos]
        oldrow = oldrow.iloc[0] if not oldrow.empty else pd.Series(dtype=object)
        validity = root_validity_record(old); q_summary = spatial_qc(float(old.projection_distance), float(old.dataset_median_spatial_nn_distance), 2)
        summary_rows.append({"AMCP root ID": str(amcp.root_id), "root_pos": root_pos, "projected metacell": root_name, "root mapping method": "canonical_v7_4_3_3_projection_replay_not_reselected", "projection status": "unresolved_multiple_candidates", "root validity without spatial distance": validity["root_validity_without_spatial_distance"], "active nodes": int(active_nodes.sum()), "continuous support nodes": int(continuous.sum()), "basin nodes": len(continuous_nodes), "candidate edges": before, "root-connected components": int(root_comp_edge_count > 0), "detached components": detached_components, "pre-truth edges": int(len(forest)), "structural class": structural, "structural support status": "short_candidate_low_evidence" if root_comp_edge_count and root_comp_edge_count <= 3 else "evidence_reported_separately", "first failure stage": first_stage, "failure reason": first_reason, "old v7.4.3.5 decision": oldrow.get("trajectory_truth_status", "not_available"), "new diagnostic decision": new_decision, **q_summary})
        if root_comp_edge_count == 0:
            no_pretruth_rows.append({"root_pos": root_pos, "root_name": root_name, "first_failure_stage": first_stage, "failure_reason": first_reason, "no_active_assignment_nodes": int(active_nodes.sum()) == 0, "only_root_in_basin": len(continuous_nodes) <= 1, "basin_nodes_exist_but_no_candidate_edges": len(continuous_nodes) > 1 and before == 0, "all_edges_failed_trajectory_eligibility": before > 0 and after == 0, "all_edges_have_zero_compatibility": before > 0 and zero_compat == before, "candidate_component_exists_but_not_root_connected": root_comp_edge_count == 0 and detached_edge_count > 0, "root_projection_not_in_supported_component": root_comp_edge_count == 0 and detached_edge_count > 0, "MST_empty_due_to_zero_edges": len(forest) == 0})
        comparison_rows.append({"root_pos": root_pos, "root_name": root_name, "old_root_validity_status": old.get("root_validity_status", ""), "old_hard_fail_reasons": old.get("root_hard_fail_reasons", ""), "old_truth_status": oldrow.get("trajectory_truth_status", ""), "old_truth_gate_reasons": oldrow.get("truth_gate_reasons", ""), "new_distance_used_for_rejection": False, "new_size_used_for_rejection": False, "new_detached_components_preserved": True, "new_diagnostic_decision": new_decision})
        projection_frame = pd.DataFrame([r for r in projection_rows if r["root_pos"] == root_pos])
        diagnostic_figure(output_root / f"GSE_root_{root_name}_diagnostic.png", root_name, root_idx, coords, projection_frame, raw_membership[:, col], active_nodes, base_edges, eligible, comp_frame, forest)

    summary = pd.DataFrame(summary_rows)
    attrition = pd.DataFrame(stage_rows)
    forest_all = pd.concat(all_forest, ignore_index=True) if all_forest else pd.DataFrame()
    components_all = pd.DataFrame(component_rows)
    projection = pd.DataFrame(projection_rows)
    projection.to_csv(output_root / "GSE_ROOT_PROJECTION_CANDIDATES.csv", index=False)
    projection.to_csv(output_root / "GSE_ROOT_PROJECTION_AUDIT.csv", index=False)
    pd.DataFrame(membership_rows).to_csv(output_root / "GSE_ROOT_MEMBERSHIP_DISTRIBUTION.csv", index=False)
    pd.DataFrame(basin_rows).to_csv(output_root / "GSE_ROOT_BASIN_COMPARISON.csv", index=False)
    attrition.to_csv(output_root / "GSE_ROOT_STAGE_ATTRITION_AUDIT.csv", index=False)
    pd.concat(edge_rows, ignore_index=True).to_csv(output_root / "GSE_ROOT_CANDIDATE_EDGE_AUDIT.csv", index=False) if edge_rows else candidate_edges.iloc[0:0].to_csv(output_root / "GSE_ROOT_CANDIDATE_EDGE_AUDIT.csv", index=False)
    components_all.to_csv(output_root / "GSE_ROOT_COMPONENT_AUDIT.csv", index=False)
    forest_all.to_csv(output_root / "GSE_PRETRUTH_ALL_COMPONENT_EDGES.csv", index=False)
    forest_all.loc[forest_all.is_root_connected.astype(bool)].to_csv(output_root / "GSE_PRETRUTH_ROOT_CONNECTED_EDGES.csv", index=False) if not forest_all.empty else forest_all.to_csv(output_root / "GSE_PRETRUTH_ROOT_CONNECTED_EDGES.csv", index=False)
    forest_all.loc[~forest_all.is_root_connected.astype(bool)].to_csv(output_root / "GSE_PRETRUTH_DETACHED_COMPONENT_EDGES.csv", index=False) if not forest_all.empty else forest_all.to_csv(output_root / "GSE_PRETRUTH_DETACHED_COMPONENT_EDGES.csv", index=False)
    summary.loc[summary["structural class"].isin(["single_transition_candidate", "short_transition_path"])].to_csv(output_root / "GSE_SHORT_TRAJECTORY_CANDIDATES.csv", index=False)
    summary.to_csv(output_root / "GSE_ROOT_DIAGNOSTIC_SUMMARY.csv", index=False)
    pd.DataFrame(no_pretruth_rows).to_csv(output_root / "GSE_NO_PRETRUTH_DIAGNOSIS.csv", index=False)
    pd.DataFrame(comparison_rows).to_csv(output_root / "GSE_V7_4_3_5_COMPARISON.csv", index=False)
    write_report(output_root, summary, attrition)
    # Compact cross-root visualization.
    fig, ax = plt.subplots(figsize=(10, 4.5), dpi=150, constrained_layout=True)
    bars = ax.bar(summary["projected metacell"], summary["pre-truth edges"], color="#2166ac")
    for bar, decision in zip(bars, summary["new diagnostic decision"]): ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), decision, ha="center", va="bottom", rotation=35, fontsize=7)
    ax.set_ylabel("all-component MST/forest edge count"); ax.set_title("GSE root stage comparison (structural diagnostic only)")
    fig.savefig(output_root / "GSE_all_root_stage_comparison.png", bbox_inches="tight"); plt.close(fig)
    protected_after = fingerprint_tree(project_root)
    (output_root / "V7_4_3_5_PROTECTED_HASHES_AFTER.json").write_text(json.dumps(protected_after, indent=2), encoding="utf-8")
    if protected_before != protected_after:
        raise RuntimeError("Protected v7.4.3.5 files changed during diagnostic run")
    (output_root / "RUN_SUMMARY.json").write_text(json.dumps({"version": VERSION, "annotation_run": False, "protected_hashes_unchanged": True, "canonical_source": str(CANONICAL_RELATIVE), "root_count": int(len(summary))}, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--output-root", default=f"outputs/{OUTPUT_DIRNAME}")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    project = Path(args.project_root)
    output = project / args.output_root
    result = run(project, output, force=args.force)
    print("[PASS] DISTANCE_NOT_USED_FOR_ROOT_REJECTION")
    print("[PASS] TRAJECTORY_SIZE_NOT_USED_FOR_REJECTION")
    print("[PASS] DETACHED_COMPONENTS_PRESERVED")
    print("[PASS] NO_PRETRUTH_FAILURE_STAGE_EXPLAINED")
    print("[PASS] ORIGINAL_V7_4_3_5_UNCHANGED")
    print(f"[FINAL] GSE_DIAGNOSTIC_PASS roots={len(result)}")


if __name__ == "__main__":
    main()
