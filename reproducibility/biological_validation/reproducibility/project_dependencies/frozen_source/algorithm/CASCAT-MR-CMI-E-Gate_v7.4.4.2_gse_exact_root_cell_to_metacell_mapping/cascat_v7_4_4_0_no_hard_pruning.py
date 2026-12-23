"""Policy helpers for the v7.4.4.0 GSE structural diagnostic.

This module intentionally separates structural existence from root-mapping
confidence and biological interpretation.  It contains no annotation logic and
never uses spatial distance or trajectory size to delete a candidate.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import networkx as nx
import numpy as np
import pandas as pd


STRUCTURAL_CLASSES = (
    "isolated_root_state",
    "single_transition_candidate",
    "short_transition_path",
    "extended_trajectory_candidate",
)


def classify_structure(node_count: int, edge_count: int) -> str:
    """Describe scale without using it as a rejection rule."""
    if int(edge_count) <= 0:
        return "isolated_root_state"
    if int(edge_count) == 1:
        return "single_transition_candidate"
    if int(edge_count) <= 3:
        return "short_transition_path"
    return "extended_trajectory_candidate"


def diagnostic_decision(
    root_component_edges: int,
    detached_edges: int,
    projection_status: str,
    evidence_pass_edges: int,
) -> str:
    """Return one of the seven permitted diagnostic decisions."""
    if projection_status == "unresolved_multiple_candidates":
        return "projection_unresolved"
    if root_component_edges <= 0 and detached_edges > 0:
        return "detached_component_candidate"
    if root_component_edges <= 0:
        return "isolated_root_state_candidate"
    if root_component_edges <= 3:
        return "short_transition_candidate"
    if evidence_pass_edges <= 0:
        return "structurally_unsupported_after_full_audit"
    return "substantial_candidate"


def spatial_qc(distance: float, nn_scale: float, coordinate_dimension: int) -> dict[str, object]:
    factor = float(distance) / max(float(nn_scale), 1e-12) if np.isfinite(distance) else np.nan
    is_2d = int(coordinate_dimension) == 2
    return {
        "projection_distance": float(distance) if np.isfinite(distance) else np.nan,
        "dataset_median_spatial_nn_distance": float(nn_scale) if np.isfinite(nn_scale) else np.nan,
        "projection_distance_nn_factor": factor,
        "spatial_coordinate_dimension": int(coordinate_dimension),
        "z_coordinate_available": bool(coordinate_dimension >= 3),
        "three_dimensional_adjacency": "unobserved" if is_2d else "not_assessed",
        "projection_spatial_qc_status": (
            "large_observed_2d_separation_review_only"
            if is_2d and np.isfinite(factor) and factor > 6.0
            else "observed_spatial_distance_qc_only"
        ),
    }


def root_validity_record(row: pd.Series) -> dict[str, object]:
    """Record evidence channels without composite scoring or hard rejection."""
    type_value = float(pd.to_numeric(pd.Series([row.get("root_type_compatibility", np.nan)]), errors="coerce").iloc[0])
    anchor_count = int(pd.to_numeric(pd.Series([row.get("anchor_count", 0)]), errors="coerce").fillna(0).iloc[0])
    degree = int(pd.to_numeric(pd.Series([row.get("root_graph_degree", 0)]), errors="coerce").fillna(0).iloc[0])
    scope_size = int(pd.to_numeric(pd.Series([row.get("root_scope_size", 0)]), errors="coerce").fillna(0).iloc[0])
    return {
        "type_compatibility_status": "incompatible_review_only" if np.isfinite(type_value) and type_value < 0.5 else "recorded",
        "anchor_support_status": "no_anchor_support_report_only" if anchor_count == 0 else "recorded",
        "graph_degree_status": "isolated_in_current_candidate_graph_report_only" if degree == 0 else "recorded",
        "process_scope_status": "empty_process_scope_report_only" if scope_size == 0 else "recorded",
        "root_validity_without_spatial_distance": "evidence_recorded_no_hard_root_rejection",
        "root_quality_score_used_for_decision": False,
    }


@dataclass(frozen=True)
class ComponentResult:
    component_rows: tuple[dict[str, object], ...]
    forest_edges: pd.DataFrame


def component_forest(
    nodes: Iterable[int],
    edges: pd.DataFrame,
    root_idx: int,
    weight_column: str = "d_global",
) -> ComponentResult:
    """Keep every connected component and build a deterministic MST forest.

    No bridges are added.  Every output edge is an input edge, which makes this
    helper suitable for the no-artificial-bridge regression test.
    """
    graph = nx.Graph()
    graph.add_nodes_from(sorted({int(n) for n in nodes}))
    if edges is not None and not edges.empty:
        for row in edges.sort_values(["source", "target"], kind="mergesort").itertuples(index=False):
            u, v = int(row.source), int(row.target)
            w = float(getattr(row, weight_column, 1.0))
            if not np.isfinite(w):
                w = 1.0
            graph.add_edge(u, v, weight=w)
    components = sorted((sorted(c) for c in nx.connected_components(graph)), key=lambda c: (0 if int(root_idx) in c else 1, c[0] if c else -1))
    records: list[dict[str, object]] = []
    forest_parts: list[pd.DataFrame] = []
    for ordinal, comp_nodes in enumerate(components):
        comp = graph.subgraph(comp_nodes).copy()
        component_id = f"component_{ordinal:03d}"
        is_root = int(root_idx) in comp
        tree = nx.minimum_spanning_tree(comp, weight="weight") if comp.number_of_edges() else comp
        records.append({
            "component_id": component_id,
            "is_root_connected": bool(is_root),
            "contains_projected_root": bool(is_root),
            "component_node_count": int(comp.number_of_nodes()),
            "component_edge_count": int(comp.number_of_edges()),
            "mst_node_count": int(tree.number_of_nodes()),
            "mst_edge_count": int(tree.number_of_edges()),
            "component_min_node": int(min(comp_nodes)) if comp_nodes else np.nan,
        })
        if tree.number_of_edges() and edges is not None and not edges.empty:
            keys = {tuple(sorted((int(u), int(v)))) for u, v in tree.edges()}
            part = edges.loc[edges.apply(lambda r: tuple(sorted((int(r.source), int(r.target)))) in keys, axis=1)].copy()
            part["component_id"] = component_id
            part["is_root_connected"] = bool(is_root)
            part["contains_projected_root"] = bool(is_root)
            forest_parts.append(part)
    forest = pd.concat(forest_parts, ignore_index=True) if forest_parts else pd.DataFrame(columns=list(edges.columns) + ["component_id", "is_root_connected", "contains_projected_root"] if edges is not None else [])
    return ComponentResult(tuple(records), forest)
