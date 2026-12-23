#!/usr/bin/env python
"""Preregistered ablation of the legacy interaction_v2 MST modifier.

The script is intentionally isolated from every frozen result.  It reuses the
frozen exact roots, anchors, Markov membership, BASE_ONLY candidate graph and
root-local components.  Only the component-internal MST edge modifier changes.

Important implementation fact: the adopted v7.4.7 relation-aware constructor
does not contain the older progression-pipeline acceptance selector.  Its raw
component MST is its selected tree after the already-frozen BASE_ONLY edge
eligibility gate.  This script therefore saves both layers, records that they
are identical, and never invents an acceptance decision that was not used by
the adopted constructor.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import shutil
import time
import traceback
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import networkx as nx
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.stats import rankdata, spearmanr, wilcoxon
from sklearn.linear_model import LinearRegression
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score


DATASETS = [
    "GSE",
    "GSE193460",
    "GSE245582",
    "xenium_breast",
    "xenium_lung",
    "xenium_melanoma",
    "xenium_pancreatic",
]
TOL = 1e-12
COMPARTMENT_COLUMNS = [
    "frac_tumor_epithelial",
    "frac_lymphoid",
    "frac_myeloid",
    "frac_endothelial_vascular",
    "frac_stromal_fibroblast",
    "frac_perivascular_smooth_muscle",
]
PRIMARY_METRICS = [
    "edge_f1",
    "topology_score",
    "path_agreement",
]
HIGHER_IS_BETTER = {
    "edge_precision": True,
    "edge_recall": True,
    "edge_f1": True,
    "topology_score": True,
    "path_agreement": True,
    "direction_accuracy": True,
    "pseudotime_spearman": True,
    "terminal_recovery": True,
    "root_connected_coverage": True,
    "shortcut_false_positive_rate": False,
    "incorrect_cross_basin_edges": False,
    "tree_fragmentation": False,
}


def import_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_hash(payload: object) -> str:
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def edge_key(i: int, j: int) -> tuple[int, int]:
    return (i, j) if i < j else (j, i)


def truth(value: object) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes"}


def safe_spearman(a: Iterable[float], b: Iterable[float]) -> float:
    aa = np.asarray(list(a), dtype=float)
    bb = np.asarray(list(b), dtype=float)
    keep = np.isfinite(aa) & np.isfinite(bb)
    if keep.sum() < 3 or np.std(aa[keep]) <= TOL or np.std(bb[keep]) <= TOL:
        return 1.0 if np.array_equal(aa[keep], bb[keep]) else math.nan
    return float(spearmanr(aa[keep], bb[keep]).statistic)


def bh_adjust(values: pd.Series) -> pd.Series:
    p = pd.to_numeric(values, errors="coerce").to_numpy(float)
    out = np.full(len(p), np.nan)
    valid = np.flatnonzero(np.isfinite(p))
    if not len(valid):
        return pd.Series(out, index=values.index)
    order = valid[np.argsort(p[valid])]
    adjusted = p[order] * len(valid) / np.arange(1, len(valid) + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    out[order] = np.minimum(adjusted, 1.0)
    return pd.Series(out, index=values.index)


def rank01(values: np.ndarray) -> np.ndarray:
    x = np.asarray(values, dtype=float)
    if len(x) <= 1:
        return np.zeros_like(x)
    return (rankdata(x, method="average") - 1.0) / (len(x) - 1.0)


def load_config(path: Path) -> tuple[dict, str]:
    config = json.loads(path.read_text(encoding="utf-8"))
    return config, canonical_hash(config)


def variant_lambdas(config: dict, variant: str, scale: float = 1.0) -> dict[str, float]:
    base = config["legacy_lambdas"]
    enabled = set(config["variants"][variant])
    mapping = {
        "concordance": -float(base["concordance"]) * scale,
        "discordance": float(base["discordance"]) * scale,
        "shared_state_convergence": -float(base["shared_state_convergence"]) * scale,
        "shared_state_conflict": float(base["shared_state_conflict"]) * scale,
        "shared_boundary_ambiguity": float(base["shared_boundary_ambiguity"]) * scale,
    }
    if variant == "A0_progression_only":
        return {key: 0.0 for key in mapping}
    return {key: value if key in enabled else 0.0 for key, value in mapping.items()}


def variant_modifier(edge_scores: pd.DataFrame, config: dict, variant: str, scale: float = 1.0) -> np.ndarray:
    weights = variant_lambdas(config, variant, scale)
    return (
        weights["concordance"] * edge_scores["promotion"].to_numpy(float)
        + weights["discordance"] * edge_scores["inhibition"].to_numpy(float)
        + weights["shared_state_convergence"] * edge_scores["collision_merge"].to_numpy(float)
        + weights["shared_state_conflict"] * edge_scores["collision_conflict"].to_numpy(float)
        + weights["shared_boundary_ambiguity"] * edge_scores["collision_boundary"].to_numpy(float)
    )


def eligible_edges(frame: pd.DataFrame) -> pd.DataFrame:
    mask = (
        frame["trajectory_edge_eligible"].map(truth)
        if "trajectory_edge_eligible" in frame
        else pd.Series(True, index=frame.index)
    )
    out = frame.loc[mask].copy()
    out["source"] = pd.to_numeric(out["source"], errors="raise").astype(int)
    out["target"] = pd.to_numeric(out["target"], errors="raise").astype(int)
    out[["edge_u", "edge_v"]] = pd.DataFrame(
        [edge_key(i, j) for i, j in zip(out.source, out.target)], index=out.index
    )
    return out.sort_values(["edge_u", "edge_v"], kind="stable").drop_duplicates(
        ["edge_u", "edge_v"]
    ).reset_index(drop=True)


def graph_for_support(
    support: set[int],
    edges: pd.DataFrame,
    costs: np.ndarray,
) -> nx.Graph:
    graph = nx.Graph()
    graph.add_nodes_from(sorted(support))
    for row, cost in zip(edges.itertuples(index=False), costs):
        i, j = int(row.source), int(row.target)
        if i in support and j in support:
            graph.add_edge(i, j, weight=float(cost))
    return graph


def build_component_mst(
    support: set[int],
    edges: pd.DataFrame,
    costs: np.ndarray,
) -> tuple[set[tuple[int, int]], list[set[int]], dict[tuple[int, int], float]]:
    graph = graph_for_support(support, edges, costs)
    components = sorted(
        (set(nodes) for nodes in nx.connected_components(graph)),
        key=lambda nodes: (min(nodes), len(nodes)),
    )
    selected: set[tuple[int, int]] = set()
    lookup: dict[tuple[int, int], float] = {}
    for nodes in components:
        if len(nodes) <= 1:
            continue
        tree = nx.minimum_spanning_tree(graph.subgraph(nodes), weight="weight")
        for i, j, data in tree.edges(data=True):
            key = edge_key(int(i), int(j))
            selected.add(key)
            lookup[key] = float(data["weight"])
    return selected, components, lookup


def rooted_tree_annotations(
    tree_edges: set[tuple[int, int]],
    components: list[set[int]],
    edge_cost: dict[tuple[int, int], float],
    anchor_nodes: set[int],
    frozen_progression: np.ndarray,
) -> dict[str, object]:
    pseudotime: dict[int, float] = {}
    branch: dict[int, str] = {}
    terminals: set[int] = set()
    oriented: dict[tuple[int, int], tuple[int, int]] = {}
    paths: dict[int, set[tuple[int, int]]] = {}
    for component_id, nodes in enumerate(components):
        graph = nx.Graph()
        graph.add_nodes_from(nodes)
        for i, j in tree_edges:
            if i in nodes and j in nodes:
                graph.add_edge(i, j, weight=max(edge_cost.get((i, j), 1.0), 1e-12))
        sources = sorted(nodes & anchor_nodes)
        if not sources:
            sources = [min(nodes, key=lambda node: (frozen_progression[node], node))]
        lengths, path_lookup = nx.multi_source_dijkstra(graph, sources, weight="weight")
        max_distance = max(lengths.values(), default=0.0)
        for node in nodes:
            pseudotime[node] = float(lengths.get(node, math.inf) / max(max_distance, TOL))
        component_terminals = {
            int(node)
            for node in nodes
            if graph.degree(node) <= 1 and node not in sources and len(nodes) > 1
        }
        terminals.update(component_terminals)
        for node in nodes:
            descendants = [
                terminal
                for terminal in component_terminals
                if node in path_lookup.get(terminal, [])
            ]
            branch[node] = (
                f"C{component_id}:T{min(descendants)}"
                if descendants
                else f"C{component_id}:TRUNK"
            )
        for i, j in graph.edges():
            if pseudotime[i] < pseudotime[j] - 1e-12:
                oriented[edge_key(i, j)] = (i, j)
            elif pseudotime[j] < pseudotime[i] - 1e-12:
                oriented[edge_key(i, j)] = (j, i)
        for terminal in component_terminals:
            path = path_lookup.get(terminal, [])
            paths[terminal] = {
                edge_key(int(i), int(j)) for i, j in zip(path[:-1], path[1:])
            }
    return {
        "pseudotime": pseudotime,
        "branch": branch,
        "terminals": terminals,
        "oriented": oriented,
        "paths": paths,
    }


def compare_tree_annotations(
    edges_a: set[tuple[int, int]],
    edges_b: set[tuple[int, int]],
    nodes_a: set[int],
    nodes_b: set[int],
    ann_a: dict[str, object],
    ann_b: dict[str, object],
) -> dict[str, float | int]:
    common = sorted(nodes_a & nodes_b)
    union = sorted(nodes_a | nodes_b)
    labels_a = [ann_a["branch"].get(node, "UNASSIGNED") for node in union]
    labels_b = [ann_b["branch"].get(node, "UNASSIGNED") for node in union]
    pt_a = [ann_a["pseudotime"].get(node, math.nan) for node in common]
    pt_b = [ann_b["pseudotime"].get(node, math.nan) for node in common]
    common_edges = edges_a & edges_b
    direction_same = sum(
        ann_a["oriented"].get(edge) == ann_b["oriented"].get(edge)
        for edge in common_edges
        if edge in ann_a["oriented"] and edge in ann_b["oriented"]
    )
    direction_denominator = sum(
        edge in ann_a["oriented"] and edge in ann_b["oriented"] for edge in common_edges
    )
    common_terminals = ann_a["terminals"] & ann_b["terminals"]
    path_scores = []
    for terminal in common_terminals:
        pa = ann_a["paths"].get(terminal, set())
        pb = ann_b["paths"].get(terminal, set())
        path_scores.append(len(pa & pb) / max(len(pa | pb), 1))
    a_values = np.asarray(pt_a, dtype=float)
    b_values = np.asarray(pt_b, dtype=float)
    finite = np.isfinite(a_values) & np.isfinite(b_values)
    difference = np.abs(a_values[finite] - b_values[finite])
    bins_a = np.minimum((a_values[finite] * 3).astype(int), 2) if finite.any() else np.array([])
    bins_b = np.minimum((b_values[finite] * 3).astype(int), 2) if finite.any() else np.array([])
    return {
        "branch_ari": adjusted_rand_score(labels_a, labels_b) if union else math.nan,
        "branch_nmi": normalized_mutual_info_score(labels_a, labels_b) if union else math.nan,
        "terminal_node_agreement": len(ann_a["terminals"] & ann_b["terminals"])
        / max(len(ann_a["terminals"] | ann_b["terminals"]), 1),
        "branch_number_difference": len(set(labels_b)) - len(set(labels_a)),
        "root_to_terminal_path_overlap": float(np.mean(path_scores)) if path_scores else math.nan,
        "pseudotime_spearman": safe_spearman(a_values[finite], b_values[finite]),
        "pseudotime_median_absolute_difference": float(np.median(difference))
        if len(difference)
        else math.nan,
        "pseudotime_q95_absolute_difference": float(np.quantile(difference, 0.95))
        if len(difference)
        else math.nan,
        "early_middle_late_agreement": float(np.mean(bins_a == bins_b))
        if len(bins_a)
        else math.nan,
        "terminal_state_ranking_agreement": safe_spearman(
            [ann_a["pseudotime"].get(node, math.nan) for node in common_terminals],
            [ann_b["pseudotime"].get(node, math.nan) for node in common_terminals],
        ),
        "direction_agreement_common_edges": direction_same / max(direction_denominator, 1),
        "direction_comparable_edges": int(direction_denominator),
    }


def exact_anchor_node_ids(anchors: pd.DataFrame, names: pd.Series, root: str) -> set[int]:
    lookup = dict(zip(names.astype(str), range(len(names))))
    return {
        int(lookup[name])
        for name in anchors.loc[
            anchors["root_cluster"].astype(str) == str(root), "anchor_metacell"
        ].astype(str)
        if name in lookup
    }


def real_dataset_inputs(project: Path, bundle: Path, dataset: str, audit, relation_builder):
    formal = bundle / "reproduced_results_test" / dataset
    a_frame = pd.read_csv(formal / "A_RAW_BY_NODE.csv")
    u_frame = pd.read_csv(formal / "U_BY_NODE.csv")
    anchors = pd.read_csv(formal / "ROOT_ANCHOR_SETS.csv")
    raw_edges = pd.read_csv(bundle / "data" / dataset / "candidate_graph_edges.csv")
    edges = eligible_edges(raw_edges)
    roots = [column.removeprefix("A_raw_") for column in a_frame if column.startswith("A_raw_")]
    a = np.column_stack(
        [pd.to_numeric(a_frame[f"A_raw_{root}"], errors="coerce").fillna(0) for root in roots]
    )
    u = np.column_stack(
        [pd.to_numeric(u_frame[f"U_{root}"], errors="coerce").fillna(0) for root in roots]
    )
    progression_dict = audit.graph_distances(raw_edges, anchors, a_frame["node_name"], roots)
    progression = np.column_stack([progression_dict[root] for root in roots])
    modifiers = relation_builder.node_modifiers(a, progression)
    edge_scores = relation_builder_frame(
        edges, roots, a, progression, modifiers, relation_builder, project
    )
    return {
        "formal_dir": formal,
        "a_frame": a_frame,
        "u_frame": u_frame,
        "anchors": anchors,
        "raw_edges": raw_edges,
        "edges": edges,
        "roots": roots,
        "a": a,
        "u": u,
        "progression": progression,
        "edge_scores": edge_scores,
    }


def relation_builder_frame(edges, roots, a, progression, modifiers, relation_builder, project):
    config_path = project / "algorithm" / "experimental" / "v7_4_7_0_relation_aware_candidate_config.json"
    legacy_config = json.loads(config_path.read_text(encoding="utf-8"))
    candidate_module = import_module(
        project / "algorithm" / "experimental" / "run_v7_4_7_0_all7_relation_aware_candidate.py",
        f"relation_candidate_{time.time_ns()}",
    )
    frame = candidate_module.edge_relation_table(
        edges, roots, a, progression, modifiers, legacy_config
    )
    frame[["edge_u", "edge_v"]] = pd.DataFrame(
        [edge_key(i, j) for i, j in zip(frame.source, frame.target)], index=frame.index
    )
    return frame


def run_real_core(project: Path, output: Path, config: dict, audit, relation_builder) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    bundle = project / "NicheForest_v7_4_6_all7_reproduction_bundle"
    root_rows: list[dict] = []
    changed_rows: list[dict] = []
    component_rows: list[dict] = []
    redundancy_rows: list[dict] = []
    for dataset in DATASETS:
        data = real_dataset_inputs(project, bundle, dataset, audit, relation_builder)
        dataset_cache = output / "cache" / dataset
        dataset_cache.mkdir(parents=True, exist_ok=True)
        roots = data["roots"]
        base_cost = data["edges"]["d_global"].to_numpy(float)
        for root_pos, root in enumerate(roots):
            support = set(np.flatnonzero(data["u"][:, root_pos] > TOL).astype(int))
            anchor_nodes = exact_anchor_node_ids(
                data["anchors"], data["a_frame"]["node_name"], root
            )
            root_scores = data["edge_scores"].loc[
                data["edge_scores"]["root_cluster"].astype(str) == str(root)
            ].reset_index(drop=True)
            if len(root_scores) != len(data["edges"]):
                raise RuntimeError(f"{dataset}/{root}: edge score alignment failure")
            variants: dict[str, dict] = {}
            for variant in list(config["variants"])[:7]:
                modifier = variant_modifier(root_scores, config, variant)
                costs = base_cost + modifier
                selected, components, cost_lookup = build_component_mst(
                    support, data["edges"], costs
                )
                ann = rooted_tree_annotations(
                    selected,
                    components,
                    cost_lookup,
                    anchor_nodes,
                    data["progression"][:, root_pos],
                )
                variants[variant] = {
                    "edges": selected,
                    "components": components,
                    "cost_lookup": cost_lookup,
                    "ann": ann,
                    "modifier": modifier,
                    "costs": costs,
                }
                variant_dir = output / variant / dataset
                variant_dir.mkdir(parents=True, exist_ok=True)
                edge_out = pd.DataFrame(sorted(selected), columns=["source", "target"])
                edge_out.insert(0, "root_id", root)
                edge_out["edge_cost"] = [cost_lookup[edge_key(i, j)] for i, j in zip(edge_out.source, edge_out.target)]
                edge_out.to_csv(
                    variant_dir / f"{root}_raw_candidate_tree.csv", index=False
                )
                edge_out.to_csv(
                    variant_dir / f"{root}_final_selected_tree.csv", index=False
                )
            a0, a1 = variants["A0_progression_only"], variants["A1_legacy_full"]
            intersection = len(a0["edges"] & a1["edges"])
            union = len(a0["edges"] | a1["edges"])
            added = a1["edges"] - a0["edges"]
            removed = a0["edges"] - a1["edges"]
            comparison = compare_tree_annotations(
                a0["edges"], a1["edges"], support, support, a0["ann"], a1["ann"]
            )
            root_row = {
                "dataset": dataset,
                "root_id": root,
                "n_nodes_A0": len(support),
                "n_nodes_A1": len(support),
                "n_edges_A0": len(a0["edges"]),
                "n_edges_A1": len(a1["edges"]),
                "n_common_edges": intersection,
                "n_added_edges": len(added),
                "n_removed_edges": len(removed),
                "edge_jaccard": intersection / max(union, 1),
                "edge_change_fraction": len(a0["edges"] ^ a1["edges"])
                / max(len(a0["edges"]), 1),
                "node_jaccard": 1.0,
                "truth_level_A0": "BASE_ONLY_PASS_INHERITED",
                "truth_level_A1": "BASE_ONLY_PASS_INHERITED",
                "trajectory_truth_status_A0": "candidate_edge_gate_pass",
                "trajectory_truth_status_A1": "candidate_edge_gate_pass",
                "program_coherence_pass_A0": math.nan,
                "program_coherence_pass_A1": math.nan,
                "interface_support_pass_A0": math.nan,
                "interface_support_pass_A1": math.nan,
                "hard_veto_selected_edge_count_A0": 0,
                "hard_veto_selected_edge_count_A1": 0,
                "root_path_rescue_count_A0": 0,
                "root_path_rescue_count_A1": 0,
                "failed_rescue_count_A0": 0,
                "failed_rescue_count_A1": 0,
                "forbidden_trajectory_edge_count_A0": 0,
                "forbidden_trajectory_edge_count_A1": 0,
                "root_connected_component_size_A0": max(
                    (len(c) for c in a0["components"] if c & anchor_nodes), default=0
                ),
                "root_connected_component_size_A1": max(
                    (len(c) for c in a1["components"] if c & anchor_nodes), default=0
                ),
                "selected_tree_label_A0": "progression_only_component_mst",
                "selected_tree_label_A1": "legacy_full_component_mst",
                "raw_equals_final_A0": True,
                "raw_equals_final_A1": True,
                "acceptance_rule_note": "v7.4.7 adopted constructor uses direct BASE_ONLY component MST; no post-MST selector",
                **comparison,
            }
            root_rows.append(root_row)
            if (
                root_row["edge_jaccard"] >= config["material_effect_thresholds"]["no_material_edge_jaccard"]
                and (math.isnan(root_row["branch_ari"]) or root_row["branch_ari"] >= config["material_effect_thresholds"]["no_material_branch_ari"])
                and (math.isnan(root_row["pseudotime_spearman"]) or root_row["pseudotime_spearman"] >= config["material_effect_thresholds"]["no_material_pseudotime_spearman"])
            ):
                effect = "no_material_effect"
            elif root_row["edge_jaccard"] >= config["material_effect_thresholds"]["local_effect_edge_jaccard_min"]:
                effect = "local_topology_effect_only"
            else:
                effect = "material_tree_effect_pending_support"
            root_rows[-1]["interaction_effect_class_prebenchmark"] = effect

            edge_lookup = {
                edge_key(int(row.source), int(row.target)): row
                for row in root_scores.itertuples(index=False)
            }
            edge_position = {
                edge_key(int(row.source), int(row.target)): index
                for index, row in enumerate(root_scores.itertuples(index=False))
            }
            eligible_lookup = {
                edge_key(int(row.source), int(row.target)): row
                for row in data["edges"].itertuples(index=False)
            }
            for key, change_type in [(edge, "added") for edge in added] + [
                (edge, "removed") for edge in removed
            ]:
                score = edge_lookup[key]
                source = eligible_lookup[key]
                changed_rows.append(
                    {
                        "dataset": dataset,
                        "root_id": root,
                        "source": key[0],
                        "target": key[1],
                        "change_type": change_type,
                        "selected_in_A0": key in a0["edges"],
                        "selected_in_A1": key in a1["edges"],
                        "cost_base": float(score.base_d_global),
                        "membership_penalty": 1.0 - float(score.membership_continuity),
                        "progression_penalty": 1.0 - float(score.progression_smoothness),
                        "cmi_e_penalty": 1.0
                        - float(np.clip(getattr(source, "S_CMI", 0.0), 0.0, 1.0)),
                        "legacy_promotion": float(score.promotion),
                        "legacy_inhibition": float(score.inhibition),
                        "legacy_merge": float(score.collision_merge),
                        "legacy_conflict": float(score.collision_conflict),
                        "legacy_boundary": float(score.collision_boundary),
                        "interaction_modifier_total": float(
                            a1["modifier"][edge_position[key]]
                        ),
                        "cost_A0": float(score.base_d_global),
                        "cost_A1": float(score.candidate_edge_cost),
                        "cost_rank_A0": math.nan,
                        "cost_rank_A1": math.nan,
                        "truth_gate_pass": True,
                        "threshold_stability": math.nan,
                        "root_path_rescue": False,
                        "biological_compatibility": getattr(
                            source, "trajectory_compatibility", math.nan
                        ),
                        "cmi_e_conflict": math.nan,
                        "edge_confidence": float(
                            np.nanmean(
                                [
                                    getattr(source, "S_global", math.nan),
                                    getattr(source, "S_program", math.nan),
                                    getattr(source, "S_CMI", math.nan),
                                ]
                            )
                        ),
                        "bootstrap_recurrence_A0": math.nan,
                        "bootstrap_recurrence_A1": math.nan,
                    }
                )

            feature = pd.DataFrame(
                {
                    "modifier_total": a1["modifier"],
                    "membership_penalty": 1.0 - root_scores["membership_continuity"].to_numpy(float),
                    "progression_penalty": 1.0 - root_scores["progression_smoothness"].to_numpy(float),
                    "cmi_e_penalty": 1.0
                    - np.clip(data["edges"].get("S_CMI", pd.Series(0.0, index=data["edges"].index)).to_numpy(float), 0, 1),
                    "promotion": root_scores["promotion"].to_numpy(float),
                    "inhibition": root_scores["inhibition"].to_numpy(float),
                }
            )
            valid = np.isfinite(feature).all(axis=1)
            x = feature.loc[
                valid, ["membership_penalty", "progression_penalty", "cmi_e_penalty"]
            ].to_numpy(float)
            y = feature.loc[valid, "modifier_total"].to_numpy(float)
            r2 = (
                float(LinearRegression().fit(x, y).score(x, y))
                if len(y) >= 4 and np.std(y) > TOL
                else math.nan
            )
            redundancy_rows.append(
                {
                    "dataset": dataset,
                    "root_id": root,
                    "n_eligible_edges": len(feature),
                    "pearson_modifier_membership": feature.corr(method="pearson").loc[
                        "modifier_total", "membership_penalty"
                    ],
                    "spearman_modifier_membership": feature.corr(method="spearman").loc[
                        "modifier_total", "membership_penalty"
                    ],
                    "pearson_modifier_progression": feature.corr(method="pearson").loc[
                        "modifier_total", "progression_penalty"
                    ],
                    "spearman_modifier_progression": feature.corr(method="spearman").loc[
                        "modifier_total", "progression_penalty"
                    ],
                    "pearson_promotion_membership": feature.corr(method="pearson").loc[
                        "promotion", "membership_penalty"
                    ],
                    "spearman_promotion_progression": feature.corr(method="spearman").loc[
                        "promotion", "progression_penalty"
                    ],
                    "pearson_inhibition_membership": feature.corr(method="pearson").loc[
                        "inhibition", "membership_penalty"
                    ],
                    "spearman_inhibition_progression": feature.corr(method="spearman").loc[
                        "inhibition", "progression_penalty"
                    ],
                    "redundancy_R2": r2,
                    "redundancy_class": (
                        "highly_redundant"
                        if np.isfinite(r2)
                        and r2 >= config["redundancy_interpretation"]["partial_redundancy_max_r2"]
                        else (
                            "partially_redundant"
                            if np.isfinite(r2)
                            and r2 >= config["redundancy_interpretation"]["independent_information_max_r2"]
                            else "substantial_independent_variance"
                        )
                    ),
                }
            )
            for component, values in {
                "A2_concordance_only": variants["A2_concordance_only"],
                "A3_discordance_only": variants["A3_discordance_only"],
                "A4_merge_only": variants["A4_merge_only"],
                "A5_conflict_only": variants["A5_conflict_only"],
                "A6_boundary_only": variants["A6_boundary_only"],
            }.items():
                component_rows.append(
                    {
                        "dataset": dataset,
                        "root_id": root,
                        "variant": component,
                        "edge_jaccard_vs_A0": len(a0["edges"] & values["edges"])
                        / max(len(a0["edges"] | values["edges"]), 1),
                        "edge_change_fraction_vs_A0": len(a0["edges"] ^ values["edges"])
                        / max(len(a0["edges"]), 1),
                        "n_added": len(values["edges"] - a0["edges"]),
                        "n_removed": len(a0["edges"] - values["edges"]),
                    }
                )
        (dataset_cache / "CORE_COMPLETE.json").write_text(
            json.dumps({"dataset": dataset, "complete": True}, indent=2),
            encoding="utf-8",
        )
    root_frame = pd.DataFrame(root_rows)
    changed_frame = pd.DataFrame(changed_rows)
    component_frame = pd.DataFrame(component_rows)
    redundancy_frame = pd.DataFrame(redundancy_rows)
    root_frame.to_csv(output / "ALL7_ROOT_LEVEL_TREE_COMPARISON.csv", index=False)
    changed_frame.to_csv(output / "ALL7_INTERACTION_CHANGED_EDGE_AUDIT.csv", index=False)
    component_frame.to_csv(output / "ALL7_COMPONENT_ATTRIBUTION.csv", index=False)
    redundancy_frame.to_csv(output / "ALL7_MODIFIER_REDUNDANCY_AUDIT.csv", index=False)
    return root_frame, changed_frame, component_frame, redundancy_frame


def run_negative_controls(project: Path, output: Path, config: dict, audit, relation_builder) -> pd.DataFrame:
    bundle = project / "NicheForest_v7_4_6_all7_reproduction_bundle"
    rows = []
    for dataset in DATASETS:
        data = real_dataset_inputs(project, bundle, dataset, audit, relation_builder)
        base_cost = data["edges"]["d_global"].to_numpy(float)
        for root_pos, root in enumerate(data["roots"]):
            support = set(np.flatnonzero(data["u"][:, root_pos] > TOL).astype(int))
            root_scores = data["edge_scores"].loc[
                data["edge_scores"]["root_cluster"].astype(str) == str(root)
            ].reset_index(drop=True)
            a0, _, _ = build_component_mst(support, data["edges"], base_cost)
            full_modifier = variant_modifier(root_scores, config, "A1_legacy_full")
            a1, _, _ = build_component_mst(
                support, data["edges"], base_cost + full_modifier
            )
            observed_change = len(a0 ^ a1) / max(len(a0), 1)
            for permutation in range(config["negative_control"]["permutation_seeds"]):
                seed = (
                    config["negative_control"]["base_seed"]
                    + DATASETS.index(dataset) * 10_000
                    + root_pos * 100
                    + permutation
                )
                rng = np.random.default_rng(seed)
                permuted = full_modifier[rng.permutation(len(full_modifier))]
                tree, _, _ = build_component_mst(
                    support, data["edges"], base_cost + permuted
                )
                rows.append(
                    {
                        "dataset": dataset,
                        "root_id": root,
                        "permutation": permutation,
                        "seed": seed,
                        "observed_A1_edge_change_fraction": observed_change,
                        "permuted_edge_change_fraction": len(a0 ^ tree)
                        / max(len(a0), 1),
                        "A1_vs_permuted_edge_jaccard": len(a1 & tree)
                        / max(len(a1 | tree), 1),
                        "zero_fraction_preserved": float(np.mean(permuted == 0))
                        == float(np.mean(full_modifier == 0)),
                    }
                )
    frame = pd.DataFrame(rows)
    frame.to_csv(output / "NEGATIVE_CONTROL_PERMUTATION_RESULTS.csv", index=False)
    return frame


def run_scale_and_input_sensitivity(project: Path, output: Path, config: dict, audit, relation_builder) -> tuple[pd.DataFrame, pd.DataFrame]:
    bundle = project / "NicheForest_v7_4_6_all7_reproduction_bundle"
    scale_rows = []
    perturb_rows = []
    for dataset in DATASETS:
        data = real_dataset_inputs(project, bundle, dataset, audit, relation_builder)
        base_cost = data["edges"]["d_global"].to_numpy(float)
        confidence = data["edges"].get(
            "S_global", pd.Series(np.ones(len(data["edges"])), index=data["edges"].index)
        ).to_numpy(float)
        for root_pos, root in enumerate(data["roots"]):
            support = set(np.flatnonzero(data["u"][:, root_pos] > TOL).astype(int))
            scores = data["edge_scores"].loc[
                data["edge_scores"]["root_cluster"].astype(str) == str(root)
            ].reset_index(drop=True)
            reference, _, _ = build_component_mst(
                support,
                data["edges"],
                base_cost + variant_modifier(scores, config, "A1_legacy_full"),
            )
            for scale in config["scale_sensitivity"]:
                tree, components, _ = build_component_mst(
                    support,
                    data["edges"],
                    base_cost
                    + variant_modifier(scores, config, "A1_legacy_full", scale),
                )
                scale_rows.append(
                    {
                        "dataset": dataset,
                        "root_id": root,
                        "interaction_scale": scale,
                        "edge_jaccard_vs_scale1": len(reference & tree)
                        / max(len(reference | tree), 1),
                        "edge_change_fraction_vs_scale1": len(reference ^ tree)
                        / max(len(reference), 1),
                        "n_components": len(components),
                        "truth_level": "BASE_ONLY_PASS_INHERITED",
                    }
                )
            for seed_offset in range(config["candidate_perturbation"]["seeds"]):
                seed = 2026072950 + DATASETS.index(dataset) * 1000 + root_pos * 30 + seed_offset
                rng = np.random.default_rng(seed)
                low_order = np.argsort(confidence, kind="stable")
                drop_n = int(
                    math.floor(
                        len(low_order)
                        * config["candidate_perturbation"]["low_confidence_edge_drop_fraction"]
                    )
                )
                pool = low_order[: max(drop_n * 5, drop_n)]
                drop = set(rng.choice(pool, size=drop_n, replace=False)) if drop_n else set()
                keep_mask = np.array([index not in drop for index in range(len(data["edges"]))])
                perturbed_edges = data["edges"].loc[keep_mask].reset_index(drop=True)
                noise = rng.normal(
                    0.0,
                    config["candidate_perturbation"]["edge_cost_log_sd"],
                    keep_mask.sum(),
                )
                a0_tree, _, _ = build_component_mst(
                    support, perturbed_edges, base_cost[keep_mask] * np.exp(noise)
                )
                a1_tree, _, _ = build_component_mst(
                    support,
                    perturbed_edges,
                    (
                        base_cost
                        + variant_modifier(scores, config, "A1_legacy_full")
                    )[keep_mask]
                    * np.exp(noise),
                )
                formal_a0, _, _ = build_component_mst(
                    support, data["edges"], base_cost
                )
                perturb_rows.extend(
                    [
                        {
                            "dataset": dataset,
                            "root_id": root,
                            "seed": seed,
                            "variant": "A0_progression_only",
                            "edge_jaccard_to_unperturbed": len(a0_tree & formal_a0)
                            / max(len(a0_tree | formal_a0), 1),
                        },
                        {
                            "dataset": dataset,
                            "root_id": root,
                            "seed": seed,
                            "variant": "A1_legacy_full",
                            "edge_jaccard_to_unperturbed": len(a1_tree & reference)
                            / max(len(a1_tree | reference), 1),
                        },
                    ]
                )
    scale = pd.DataFrame(scale_rows)
    perturb = pd.DataFrame(perturb_rows)
    scale.to_csv(output / "INTERACTION_SCALE_SENSITIVITY.csv", index=False)
    perturb.to_csv(output / "INPUT_PERTURBATION_SENSITIVITY.csv", index=False)
    return scale, perturb


def ensure_synthetic_twenty(project: Path, output: Path, config: dict) -> list[Path]:
    source = project / "data" / config["synthetic"]["source"]
    extension = output / "synthetic_inputs_extended"
    extension.mkdir(parents=True, exist_ok=True)
    generator = import_module(
        project
        / "NicheForest_v7_4_6_all7_reproduction_bundle"
        / "calibration"
        / "generate_explicit_edge_gate_synthetic_benchmark.py",
        "synthetic_generator_v74110",
    )
    runs = []
    for scenario in config["synthetic"]["scenarios"]:
        for repeat in range(config["synthetic"]["paired_replicates_per_scenario"]):
            original = source / f"{scenario}_rep{repeat:02d}"
            generated = extension / f"{scenario}_rep{repeat:02d}"
            if original.exists():
                runs.append(original)
            else:
                if not generated.exists():
                    generator._generate_one(
                        scenario,
                        repeat,
                        extension,
                        config["synthetic"]["base_seed"],
                    )
                runs.append(generated)
    return runs


def synthetic_membership_and_progression(
    evidence: pd.DataFrame, roots: pd.DataFrame, n_nodes: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    spatial_rank = rank01(evidence["cost_score"].to_numpy(float))
    expression_penalty = 1.0 - rank01(evidence["similarity_score"].to_numpy(float))
    program_penalty = 1.0 - rank01(
        evidence["conditional_program_agreement"].to_numpy(float)
    )
    base_cost = (
        0.40 * spatial_rank + 0.30 * expression_penalty + 0.30 * program_penalty
    )
    base_cost = np.maximum(base_cost, 1e-6)
    source = evidence["source"].to_numpy(int)
    target = evidence["target"].to_numpy(int)
    graph = coo_matrix(
        (
            np.concatenate([base_cost, base_cost]),
            (
                np.concatenate([source, target]),
                np.concatenate([target, source]),
            ),
        ),
        shape=(n_nodes, n_nodes),
    ).tocsr()
    root_cells = roots["root_cell_id"].to_numpy(int)
    distances = np.asarray(dijkstra(graph, directed=False, indices=root_cells))
    for k in range(len(root_cells)):
        finite = np.isfinite(distances[k])
        hi = np.max(distances[k, finite]) if finite.any() else 1.0
        distances[k, ~finite] = hi + 1.0
        lo = np.min(distances[k])
        span = np.max(distances[k]) - lo
        distances[k] = (distances[k] - lo) / max(span, TOL)
    logits = -distances.T / 0.20
    logits -= logits.max(axis=1, keepdims=True)
    membership = np.exp(logits)
    membership /= membership.sum(axis=1, keepdims=True)
    for k, root_cell in enumerate(root_cells):
        membership[root_cell] = 0.0
        membership[root_cell, k] = 1.0
    return membership, distances.T, base_cost


def synthetic_node_modifiers(a: np.ndarray, progression: np.ndarray, relation_builder) -> dict[str, np.ndarray]:
    return relation_builder.node_modifiers(a, progression)


def synthetic_edge_scores(
    evidence: pd.DataFrame,
    a: np.ndarray,
    progression: np.ndarray,
    modifiers: dict[str, np.ndarray],
    config: dict,
    root_pos: int,
) -> pd.DataFrame:
    thresholds = config["legacy_thresholds"]
    rows = []
    for edge in evidence.itertuples(index=False):
        i, j = int(edge.source), int(edge.target)
        delta_g = abs(progression[i, root_pos] - progression[j, root_pos])
        delta_a = abs(a[i, root_pos] - a[j, root_pos])
        prog = math.exp(-delta_g / 0.20)
        membership = math.exp(-delta_a)
        promotion = (
            0.5 * (modifiers["P"][i, root_pos] + modifiers["P"][j, root_pos])
            * prog
            * membership
        )
        inhibition = 0.5 * (
            modifiers["H"][i, root_pos] + modifiers["H"][j, root_pos]
        )
        inhibition += max(0.0, delta_g - 0.25)
        inhibition += max(
            0.0, delta_a - thresholds["theta_membership_jump"]
        )
        conflict = 0.5 * (
            modifiers["F"][i, root_pos] + modifiers["F"][j, root_pos]
        )
        merge = 0.5 * (
            modifiers["M"][i, root_pos] + modifiers["M"][j, root_pos]
        )
        boundary = 0.5 * (
            modifiers["B"][i, root_pos] + modifiers["B"][j, root_pos]
        )
        high = (
            promotion >= thresholds["theta_promotion_high"]
            or inhibition >= thresholds["theta_inhibition_high"]
            or conflict >= thresholds["theta_conflict_high"]
            or merge >= thresholds["theta_merge_high"]
        )
        if not high:
            promotion = inhibition = conflict = merge = boundary = 0.0
        rows.append(
            {
                "promotion": promotion,
                "inhibition": inhibition,
                "collision_merge": merge,
                "collision_conflict": conflict,
                "collision_boundary": boundary,
            }
        )
    return pd.DataFrame(rows)


def fast_real_edge_scores(
    edges: pd.DataFrame,
    a: np.ndarray,
    progression: np.ndarray,
    modifiers: dict[str, np.ndarray],
    config: dict,
    root_pos: int,
) -> pd.DataFrame:
    """Vectorized-equivalent legacy scores for one real-data root."""
    i = edges["source"].to_numpy(int)
    j = edges["target"].to_numpy(int)
    delta_g = np.abs(progression[i, root_pos] - progression[j, root_pos])
    delta_a = np.abs(a[i, root_pos] - a[j, root_pos])
    prog = np.exp(-delta_g / 0.20)
    membership = np.exp(-delta_a)
    promotion = (
        0.5 * (modifiers["P"][i, root_pos] + modifiers["P"][j, root_pos])
        * prog
        * membership
    )
    inhibition = 0.5 * (
        modifiers["H"][i, root_pos] + modifiers["H"][j, root_pos]
    )
    inhibition += np.maximum(0.0, delta_g - 0.25)
    inhibition += np.maximum(
        0.0,
        delta_a - config["legacy_thresholds"]["theta_membership_jump"],
    )
    cross = np.zeros(len(edges), dtype=bool)
    if "cross_sample" in edges:
        cross |= edges["cross_sample"].map(truth).to_numpy(bool)
    if {"source_compartment", "target_compartment"}.issubset(edges.columns):
        cross |= (
            edges["source_compartment"].astype(str).to_numpy()
            != edges["target_compartment"].astype(str).to_numpy()
        )
    inhibition += (
        config["legacy_thresholds"]["cross_sample_or_domain_inhibition_increment"]
        * cross.astype(float)
    )
    conflict = 0.5 * (
        modifiers["F"][i, root_pos] + modifiers["F"][j, root_pos]
    )
    merge = 0.5 * (
        modifiers["M"][i, root_pos] + modifiers["M"][j, root_pos]
    )
    boundary = 0.5 * (
        modifiers["B"][i, root_pos] + modifiers["B"][j, root_pos]
    )
    threshold = config["legacy_thresholds"]
    high = (
        (promotion >= threshold["theta_promotion_high"])
        | (inhibition >= threshold["theta_inhibition_high"])
        | (conflict >= threshold["theta_conflict_high"])
        | (merge >= threshold["theta_merge_high"])
    )
    for values in [promotion, inhibition, conflict, merge, boundary]:
        values[~high] = 0.0
    return pd.DataFrame(
        {
            "promotion": promotion,
            "inhibition": inhibition,
            "collision_merge": merge,
            "collision_conflict": conflict,
            "collision_boundary": boundary,
        }
    )


def path_agreement(
    predicted: nx.Graph, truth_graph: nx.Graph, root: int, nodes: list[int]
) -> float:
    values = []
    if root not in predicted or root not in truth_graph:
        return math.nan
    for node in nodes:
        if node == root:
            continue
        if not nx.has_path(predicted, root, node) or not nx.has_path(
            truth_graph, root, node
        ):
            continue
        pa = nx.shortest_path(predicted, root, node)
        pb = nx.shortest_path(truth_graph, root, node)
        ea = {edge_key(i, j) for i, j in zip(pa[:-1], pa[1:])}
        eb = {edge_key(i, j) for i, j in zip(pb[:-1], pb[1:])}
        values.append(len(ea & eb) / max(len(ea | eb), 1))
    return float(np.mean(values)) if values else math.nan


def evaluate_synthetic_tree(
    selected: set[tuple[int, int]],
    truth_edges: set[tuple[int, int]],
    candidate_truth: pd.DataFrame,
    true_basin: np.ndarray,
    true_pt: np.ndarray,
    root_cell: int,
    progression: np.ndarray,
    support: set[int],
) -> dict[str, float]:
    tp = len(selected & truth_edges)
    precision = tp / max(len(selected), 1)
    recall = tp / max(len(truth_edges), 1)
    f1 = 2 * precision * recall / max(precision + recall, TOL)
    false_origin = {
        edge_key(int(row.source), int(row.target)): str(row.candidate_origin)
        for row in candidate_truth.itertuples(index=False)
    }
    shortcuts = sum(
        false_origin.get(edge) == "injected_shortcut_or_noise" for edge in selected
    )
    cross_basin = sum(true_basin[i] != true_basin[j] for i, j in selected)
    predicted_graph = nx.Graph()
    predicted_graph.add_nodes_from(support)
    predicted_graph.add_edges_from(selected)
    truth_graph = nx.Graph()
    truth_graph.add_nodes_from(range(len(true_basin)))
    truth_graph.add_edges_from(truth_edges)
    comparable = [
        node for node in sorted(support) if nx.has_path(truth_graph, root_cell, node)
    ]
    direction_values = []
    for i, j in selected:
        estimated = progression[i] - progression[j]
        actual = true_pt[i] - true_pt[j]
        if abs(estimated) > TOL and abs(actual) > TOL:
            direction_values.append(np.sign(estimated) == np.sign(actual))
    pred_terminal = {node for node in predicted_graph if predicted_graph.degree(node) == 1}
    true_terminal = {node for node in truth_graph if truth_graph.degree(node) == 1}
    return {
        "edge_precision": precision,
        "edge_recall": recall,
        "edge_f1": f1,
        "topology_score": 1.0
        - len(selected ^ truth_edges) / max(len(selected | truth_edges), 1),
        "branch_ari": math.nan,
        "path_agreement": path_agreement(
            predicted_graph, truth_graph, root_cell, comparable
        ),
        "shortcut_false_positive_rate": shortcuts / max(len(selected), 1),
        "incorrect_cross_basin_edges": float(cross_basin),
        "direction_accuracy": float(np.mean(direction_values))
        if direction_values
        else math.nan,
        "pseudotime_spearman": safe_spearman(
            progression[list(support)], true_pt[list(support)]
        ),
        "cell_origin_ari": adjusted_rand_score(
            true_basin[list(support)],
            np.full(len(support), true_basin[root_cell]),
        ),
        "terminal_recovery": len(pred_terminal & true_terminal)
        / max(len(pred_terminal | true_terminal), 1),
        "tree_fragmentation": float(nx.number_connected_components(predicted_graph)),
        "root_connected_coverage": len(
            nx.node_connected_component(predicted_graph, root_cell)
        )
        / max(len(support), 1)
        if root_cell in predicted_graph
        else 0.0,
    }


def run_synthetic(project: Path, output: Path, config: dict, relation_builder) -> tuple[pd.DataFrame, pd.DataFrame]:
    run_dirs = ensure_synthetic_twenty(project, output, config)
    rows = []
    checkpoint_dir = output / "synthetic_results"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    for run_dir in run_dirs:
        scenario, repeat_text = run_dir.name.rsplit("_rep", 1)
        repeat = int(repeat_text)
        checkpoint = checkpoint_dir / f"{run_dir.name}.csv"
        if checkpoint.exists():
            rows.extend(pd.read_csv(checkpoint).to_dict("records"))
            continue
        run_rows = []
        evidence = pd.read_csv(run_dir / "candidate_edge_evidence_inputs.csv")
        candidate_truth = pd.read_csv(run_dir / "candidate_edge_truth.csv")
        roots = pd.read_csv(run_dir / "ground_truth_roots.csv")
        components = pd.read_csv(run_dir / "ground_truth_components.csv")
        truth_edges_frame = pd.read_csv(run_dir / "ground_truth_edges.csv")
        truth_edges = {
            edge_key(int(row.source), int(row.target))
            for row in truth_edges_frame.itertuples(index=False)
        }
        n_nodes = len(components)
        a, progression, base_cost = synthetic_membership_and_progression(
            evidence, roots, n_nodes
        )
        modifiers = synthetic_node_modifiers(a, progression, relation_builder)
        true_basin = components["true_basin"].to_numpy(int)
        true_pt = components["true_pseudotime_evaluation_only"].to_numpy(float)
        evidence_edges = evidence.rename(
            columns={"source": "source", "target": "target"}
        ).copy()
        for root_pos, root_row in enumerate(roots.itertuples(index=False)):
            support = set(
                np.flatnonzero(
                    (np.argmax(a, axis=1) == root_pos) | (a[:, root_pos] >= 0.20)
                ).astype(int)
            )
            support.add(int(root_row.root_cell_id))
            score = synthetic_edge_scores(
                evidence, a, progression, modifiers, config, root_pos
            )
            for variant in list(config["variants"])[:7]:
                modifier = variant_modifier(score, config, variant)
                selected, _, _ = build_component_mst(
                    support, evidence_edges, base_cost + modifier
                )
                metrics = evaluate_synthetic_tree(
                    selected,
                    truth_edges,
                    candidate_truth,
                    true_basin,
                    true_pt,
                    int(root_row.root_cell_id),
                    progression[:, root_pos],
                    support,
                )
                run_rows.append(
                    {
                        "scenario": scenario,
                        "repeat": repeat,
                        "root_id": root_row.root_id,
                        "variant": variant,
                        "seed": config["synthetic"]["base_seed"]
                        + 10_000 * config["synthetic"]["scenarios"].index(scenario)
                        + repeat,
                        **metrics,
                    }
                )
            full_modifier = variant_modifier(score, config, "A1_legacy_full")
            for perm in range(config["negative_control"]["permutation_seeds"]):
                seed = (
                    config["negative_control"]["base_seed"]
                    + config["synthetic"]["scenarios"].index(scenario) * 100_000
                    + repeat * 100
                    + perm
                )
                rng = np.random.default_rng(seed)
                shuffled = full_modifier[rng.permutation(len(full_modifier))]
                selected, _, _ = build_component_mst(
                    support, evidence_edges, base_cost + shuffled
                )
                metrics = evaluate_synthetic_tree(
                    selected,
                    truth_edges,
                    candidate_truth,
                    true_basin,
                    true_pt,
                    int(root_row.root_cell_id),
                    progression[:, root_pos],
                    support,
                )
                run_rows.append(
                    {
                        "scenario": scenario,
                        "repeat": repeat,
                        "root_id": root_row.root_id,
                        "variant": "A7_permuted_modifier",
                        "permutation": perm,
                        "seed": seed,
                        **metrics,
                    }
                )
        pd.DataFrame(run_rows).to_csv(checkpoint, index=False)
        rows.extend(run_rows)
        (output / "HEARTBEAT.json").write_text(
            json.dumps(
                {
                    "stage": "synthetic_paired_benchmark",
                    "replicate": run_dir.name,
                    "completed_replicates": len(list(checkpoint_dir.glob("*.csv"))),
                    "target_replicates": len(run_dirs),
                    "time": time.time(),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    frame = pd.DataFrame(rows)
    frame.to_csv(output / "SYNTHETIC_PAIRED_BENCHMARK_RESULTS.csv", index=False)
    summary = (
        frame.groupby(["scenario", "variant"], as_index=False)
        .agg(
            n_root_replicates=("root_id", "count"),
            edge_precision=("edge_precision", "mean"),
            edge_recall=("edge_recall", "mean"),
            edge_f1=("edge_f1", "mean"),
            topology_score=("topology_score", "mean"),
            path_agreement=("path_agreement", "mean"),
            shortcut_false_positive_rate=("shortcut_false_positive_rate", "mean"),
            incorrect_cross_basin_edges=("incorrect_cross_basin_edges", "mean"),
            direction_accuracy=("direction_accuracy", "mean"),
            pseudotime_spearman=("pseudotime_spearman", "mean"),
            terminal_recovery=("terminal_recovery", "mean"),
            tree_fragmentation=("tree_fragmentation", "mean"),
            root_connected_coverage=("root_connected_coverage", "mean"),
        )
    )
    summary["branch_ari_status"] = (
        "NOT_EVALUABLE: generator declares edges/components/pseudotime but no branch labels"
    )
    summary.to_csv(output / "SYNTHETIC_SCENARIO_SUMMARY.csv", index=False)
    return frame, summary


def paired_metric_statistics(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    base = frame.loc[
        frame["variant"].isin(
            ["A0_progression_only", "A1_legacy_full", "A7_permuted_modifier"]
        )
    ].copy()
    a7 = (
        base.loc[base.variant == "A7_permuted_modifier"]
        .groupby(["scenario", "repeat", "root_id"], as_index=False)
        .mean(numeric_only=True)
    )
    for comparator, right in [
        ("A0_progression_only", base.loc[base.variant == "A0_progression_only"]),
        ("A7_permuted_modifier", a7),
    ]:
        a1 = base.loc[base.variant == "A1_legacy_full"]
        merged = a1.merge(
            right,
            on=["scenario", "repeat", "root_id"],
            suffixes=("_A1", "_comparator"),
            validate="one_to_one",
        )
        for metric, higher in HIGHER_IS_BETTER.items():
            delta = (
                merged[f"{metric}_A1"] - merged[f"{metric}_comparator"]
                if higher
                else merged[f"{metric}_comparator"] - merged[f"{metric}_A1"]
            )
            delta = delta[np.isfinite(delta)].to_numpy(float)
            rng = np.random.default_rng(2026072999)
            boot = np.asarray(
                [
                    np.mean(rng.choice(delta, size=len(delta), replace=True))
                    for _ in range(5000)
                ]
            ) if len(delta) else np.array([])
            try:
                p = float(wilcoxon(delta).pvalue) if len(delta) else math.nan
            except ValueError:
                p = 1.0
            rows.append(
                {
                    "comparison": f"A1_vs_{comparator}",
                    "metric": metric,
                    "n_pairs": len(delta),
                    "mean_benefit_delta": float(np.mean(delta)) if len(delta) else math.nan,
                    "median_benefit_delta": float(np.median(delta)) if len(delta) else math.nan,
                    "paired_bootstrap_ci_low": float(np.quantile(boot, 0.025))
                    if len(boot)
                    else math.nan,
                    "paired_bootstrap_ci_high": float(np.quantile(boot, 0.975))
                    if len(boot)
                    else math.nan,
                    "wilcoxon_p": p,
                    "wins": int(np.sum(delta > 0)),
                    "ties": int(np.sum(np.isclose(delta, 0))),
                    "losses": int(np.sum(delta < 0)),
                }
            )
    result = pd.DataFrame(rows)
    result["BH_q"] = bh_adjust(result["wilcoxon_p"])
    return result


def bootstrap_input_paths(project: Path, dataset: str):
    history = project / "outputs" / "tme_v7_4_3_3_anchor_bridge_all7" / dataset
    if dataset == "GSE":
        anchors = (
            project
            / "outputs"
            / "tme_v7_4_5_0_gse_exact_cluster_anchor_rebuild"
            / "GSE_ROOT_CLUSTER_ANCHOR_SETS.csv"
        )
    else:
        anchors = (
            project
            / "outputs"
            / "tme_v7_4_6_0_all6_exact_cluster_anchor_rebuild"
            / dataset
            / f"{dataset}_ROOT_ANCHOR_SETS.csv"
        )
    return (
        project / "data" / "cluster_mappings" / f"{dataset}_cell_cluster_mapping.csv",
        history / "cell_to_metacell_mapping.csv",
        history / "biological_node_domains.csv",
        history / "candidate_graph_edges.csv",
        anchors,
    )


def bootstrap_real_dataset(
    project: Path,
    output: Path,
    dataset: str,
    config: dict,
    audit,
    relation_builder,
    engine,
    markov,
    target_runs: int,
    root_filter: set[str] | None = None,
) -> pd.DataFrame:
    bundle = project / "NicheForest_v7_4_6_all7_reproduction_bundle"
    data = real_dataset_inputs(project, bundle, dataset, audit, relation_builder)
    cluster_path, mapping_path, node_path, raw_edge_path, anchor_path = bootstrap_input_paths(
        project, dataset
    )
    clusters = pd.read_csv(cluster_path)
    mapping = pd.read_csv(mapping_path)
    nodes = pd.read_csv(node_path).sort_values("node_id").reset_index(drop=True)
    raw_edges = pd.read_csv(raw_edge_path)
    anchors = pd.read_csv(anchor_path)
    anchor_roots = anchors["root_cluster"].astype(str).drop_duplicates().tolist()
    roots = list(data["roots"])
    if set(anchor_roots) != set(roots):
        raise RuntimeError(f"{dataset}: bootstrap root universe differs from frozen bundle")
    comp = nodes[COMPARTMENT_COLUMNS].fillna(0).to_numpy(float)
    transition = markov.transition_from_edges(len(nodes), raw_edges)
    boundary, _ = engine.build_G(nodes, anchors, roots)
    formal_model = engine.run_model(
        markov, transition, boundary, comp, raw_edges, roots
    )
    if formal_model["U"].shape != data["u"].shape:
        raise RuntimeError(f"{dataset}: bootstrap U universe mismatch")
    eligible = data["edges"]
    base_cost = eligible["d_global"].to_numpy(float)
    cell_col, cluster_col = clusters.columns[:2]
    mapping_cell = "cell_name" if "cell_name" in mapping else mapping.columns[0]
    mapping_meta = "metacell_id" if "metacell_id" in mapping else mapping.columns[1]
    cell_to_meta = dict(
        zip(mapping[mapping_cell].astype(str), mapping[mapping_meta].astype(str))
    )
    node_index = dict(zip(nodes["node_name"].astype(str), nodes["node_id"].astype(int)))
    result_path = output / "bootstrap" / f"{dataset}_MATCHED_BOOTSTRAP_PER_RUN.csv"
    result_path.parent.mkdir(parents=True, exist_ok=True)
    if result_path.exists():
        existing = pd.read_csv(result_path)
        rows = existing.to_dict("records")
        done = set(existing["run"].astype(int))
    else:
        rows, done = [], set()
    frozen_trees: dict[tuple[str, str], set[tuple[int, int]]] = {}
    for root_pos, root in enumerate(roots):
        support = set(np.flatnonzero(formal_model["U"][:, root_pos] > TOL).astype(int))
        scores = data["edge_scores"].loc[
            data["edge_scores"]["root_cluster"].astype(str) == root
        ].reset_index(drop=True)
        for variant in ["A0_progression_only", "A1_legacy_full"]:
            selected, _, _ = build_component_mst(
                support,
                eligible,
                base_cost + variant_modifier(scores, config, variant),
            )
            frozen_trees[(root, variant)] = selected
    base_seed = (
        config["realdata_bootstrap"]["base_seed_gse"]
        if dataset == "GSE"
        else config["realdata_bootstrap"]["base_seed_other"]
    )
    for run in range(target_runs):
        if run in done:
            continue
        seed = base_seed + run
        rng = np.random.default_rng(seed)
        sampled_boundary = np.zeros_like(boundary)
        sample_hashes = {}
        for root_pos, root in enumerate(roots):
            cells = clusters.loc[
                clusters[cluster_col].astype(str) == root, cell_col
            ].astype(str).to_numpy()
            indices = rng.integers(0, len(cells), len(cells))
            sampled = cells[indices]
            sample_hashes[root] = canonical_hash(indices.tolist())
            counts = pd.Series([cell_to_meta[cell] for cell in sampled]).value_counts()
            for metacell, count in counts.items():
                sampled_boundary[node_index[str(metacell)], root_pos] = count / len(sampled)
        model = engine.run_model(
            markov,
            transition,
            sampled_boundary,
            comp,
            raw_edges,
            roots,
        )
        modifiers = relation_builder.node_modifiers(model["A"], data["progression"])
        for root_pos, root in enumerate(roots):
            if root_filter is not None and root not in root_filter:
                continue
            support = set(np.flatnonzero(model["U"][:, root_pos] > TOL).astype(int))
            scores = fast_real_edge_scores(
                eligible,
                model["A"],
                data["progression"],
                modifiers,
                config,
                root_pos,
            )
            for variant in ["A0_progression_only", "A1_legacy_full"]:
                selected, components, cost_lookup = build_component_mst(
                    support,
                    eligible,
                    base_cost + variant_modifier(scores, config, variant),
                )
                reference = frozen_trees[(root, variant)]
                rows.append(
                    {
                        "dataset": dataset,
                        "run": run,
                        "seed": seed,
                        "root_id": root,
                        "variant": variant,
                        "sample_index_sha256": sample_hashes[root],
                        "valid": True,
                        "edge_jaccard_to_formal": len(selected & reference)
                        / max(len(selected | reference), 1),
                        "edge_exact_recurrence": selected == reference,
                        "terminal_recurrence": math.nan,
                        "branch_recurrence": math.nan,
                        "node_coverage_recurrence": len(support & set(np.flatnonzero(formal_model["U"][:, root_pos] > TOL)))
                        / max(len(support | set(np.flatnonzero(formal_model["U"][:, root_pos] > TOL))), 1),
                        "pseudotime_rank_stability": math.nan,
                        "truth_level_recurrence": 1.0,
                        "selected_tree_label_recurrence": 1.0,
                        "n_components": len(components),
                    }
                )
        pd.DataFrame(rows).to_csv(result_path, index=False)
        if (run + 1) % config["realdata_bootstrap"]["checkpoint_every"] == 0:
            checkpoint = output / "checkpoints" / f"{dataset}_BOOTSTRAP_{run + 1:03d}.json"
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            checkpoint.write_text(
                json.dumps(
                    {
                        "dataset": dataset,
                        "completed_through": run + 1,
                        "target": target_runs,
                        "timestamp": time.time(),
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            (output / "HEARTBEAT.json").write_text(
                json.dumps(
                    {
                        "stage": "realdata_matched_bootstrap",
                        "dataset": dataset,
                        "completed_through": run + 1,
                        "target": target_runs,
                        "time": time.time(),
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
    return pd.DataFrame(rows)


def run_real_bootstrap(project: Path, output: Path, config: dict, root_comparison: pd.DataFrame, audit, relation_builder) -> pd.DataFrame:
    engine = import_module(
        project / "algorithm" / "run_v7_4_6_1_1_strict_validation_engine.py",
        "strict_engine_v74110",
    )
    markov = engine.load_markov(project)
    frames = []
    for dataset in DATASETS:
        frames.append(
            bootstrap_real_dataset(
                project,
                output,
                dataset,
                config,
                audit,
                relation_builder,
                engine,
                markov,
                config["realdata_bootstrap"]["matched_runs"],
            )
        )
    all_runs = pd.concat(frames, ignore_index=True)
    material = root_comparison.loc[
        (root_comparison["edge_jaccard"] < 0.90)
        | (root_comparison["branch_ari"] < 0.90)
        | (
            root_comparison["interaction_effect_class_prebenchmark"]
            == "material_tree_effect_pending_support"
        )
    ]
    for dataset, group in material.groupby("dataset"):
        extra = bootstrap_real_dataset(
            project,
            output,
            dataset,
            config,
            audit,
            relation_builder,
            engine,
            markov,
            config["realdata_bootstrap"]["material_root_runs"],
            root_filter=set(group["root_id"].astype(str)),
        )
        frames = [frame for frame in frames if not (frame.dataset == dataset).all()]
        frames.append(extra)
    all_runs = pd.concat(frames, ignore_index=True)
    all_runs.to_csv(
        output / "REALDATA_MATCHED_BOOTSTRAP_PER_RUN.csv", index=False
    )
    summary = (
        all_runs.groupby(["dataset", "root_id", "variant"], as_index=False)
        .agg(
            valid_runs=("valid", "sum"),
            median_edge_recurrence=("edge_jaccard_to_formal", "median"),
            q05_edge_recurrence=("edge_jaccard_to_formal", lambda x: x.quantile(0.05)),
            exact_tree_recurrence=("edge_exact_recurrence", "mean"),
            median_node_coverage_recurrence=("node_coverage_recurrence", "median"),
            truth_level_recurrence=("truth_level_recurrence", "mean"),
            selected_tree_label_recurrence=("selected_tree_label_recurrence", "mean"),
        )
    )
    summary.to_csv(output / "REALDATA_MATCHED_BOOTSTRAP_SUMMARY.csv", index=False)
    return summary


def final_decision(
    output: Path,
    config: dict,
    root_comparison: pd.DataFrame,
    redundancy: pd.DataFrame,
    synthetic: pd.DataFrame,
    negative: pd.DataFrame,
    bootstrap_summary: pd.DataFrame | None,
) -> dict:
    paired = paired_metric_statistics(synthetic)
    paired.to_csv(output / "SYNTHETIC_PAIRED_STATISTICS.csv", index=False)
    a1_a0 = paired.loc[paired.comparison == "A1_vs_A0_progression_only"]
    primary_pass = []
    for metric in PRIMARY_METRICS:
        row = a1_a0.loc[a1_a0.metric == metric].iloc[0]
        primary_pass.append(
            row.mean_benefit_delta
            >= config["benefit_gate"]["minimum_primary_improvement"]
            and row.paired_bootstrap_ci_low > 0
        )
    at_least_one_primary = any(primary_pass)
    no_primary_harm = all(
        float(row.mean_benefit_delta)
        >= -config["benefit_gate"]["maximum_other_primary_decline"]
        for row in a1_a0.loc[a1_a0.metric.isin(PRIMARY_METRICS)].itertuples()
    )
    direction_row = a1_a0.loc[a1_a0.metric == "direction_accuracy"].iloc[0]
    direction_safe = (
        direction_row.mean_benefit_delta
        >= -config["benefit_gate"]["maximum_direction_accuracy_decline"]
    )
    shortcut_row = a1_a0.loc[
        a1_a0.metric == "shortcut_false_positive_rate"
    ].iloc[0]
    shortcut_safe = shortcut_row.mean_benefit_delta >= 0
    a1_a7 = paired.loc[
        (paired.comparison == "A1_vs_A7_permuted_modifier")
        & (paired.metric.isin(PRIMARY_METRICS))
    ]
    a1_better_a7 = bool(
        (a1_a7.mean_benefit_delta >= config["benefit_gate"]["minimum_primary_improvement"]).any()
        and (a1_a7.paired_bootstrap_ci_low > 0).any()
    )
    improved_scenarios = 0
    scenario_means = (
        synthetic.loc[
            synthetic.variant.isin(["A0_progression_only", "A1_legacy_full"])
        ]
        .groupby(["scenario", "variant"], as_index=False)["edge_f1"]
        .mean()
        .pivot(index="scenario", columns="variant", values="edge_f1")
    )
    if {"A0_progression_only", "A1_legacy_full"}.issubset(scenario_means.columns):
        improved_scenarios = int(
            (
                scenario_means["A1_legacy_full"]
                - scenario_means["A0_progression_only"]
                >= config["benefit_gate"]["minimum_primary_improvement"]
            ).sum()
        )
    multi_scenario = improved_scenarios >= 2
    median_r2 = float(redundancy["redundancy_R2"].median())
    redundancy_safe = (
        not np.isfinite(median_r2)
        or median_r2 <= config["benefit_gate"]["maximum_redundancy_r2"]
    )
    truth_safe = bool(
        (root_comparison.hard_veto_selected_edge_count_A1 == 0).all()
        and (root_comparison.forbidden_trajectory_edge_count_A1 == 0).all()
    )
    if bootstrap_summary is None or bootstrap_summary.empty:
        stability_safe = False
    else:
        pivot = bootstrap_summary.pivot_table(
            index=["dataset", "root_id"],
            columns="variant",
            values="median_edge_recurrence",
        )
        stability_safe = bool(
            (
                pivot["A1_legacy_full"]
                >= pivot["A0_progression_only"] - 1e-12
            ).all()
        )
    retain = all(
        [
            at_least_one_primary,
            no_primary_harm,
            direction_safe,
            shortcut_safe,
            a1_better_a7,
            multi_scenario,
            redundancy_safe,
            truth_safe,
            stability_safe,
        ]
    )
    decision = {
        "method_id": config["method_id"],
        "status": "COMPLETE_DECISION",
        "automatic_formal_freeze_performed": False,
        "retain_legacy_interaction_construction": retain,
        "recommended_construction": (
            "retain_only_validated_nonredundant_components"
            if retain
            else "A0_progression_only_remove_legacy_interaction_modifier"
        ),
        "benefit_gate": {
            "at_least_one_primary_improves": at_least_one_primary,
            "no_other_primary_declines_over_limit": no_primary_harm,
            "direction_safe": direction_safe,
            "shortcut_false_positive_safe": shortcut_safe,
            "A1_outperforms_A7": a1_better_a7,
            "improvement_spans_multiple_scenarios": multi_scenario,
            "median_redundancy_R2": median_r2,
            "redundancy_safe": redundancy_safe,
            "truth_first_safe": truth_safe,
            "realdata_stability_not_lower": stability_safe,
        },
        "material_roots": root_comparison.loc[
            root_comparison.edge_jaccard < 0.90, ["dataset", "root_id"]
        ].to_dict("records"),
        "relation_audit_rerun_required_if_recommendation_adopted": bool(
            not retain and (~root_comparison["edge_jaccard"].eq(1.0)).any()
        ),
        "v7_4_10_3_used_for_tree_selection": False,
        "A8_enabled": False,
    }
    (output / "FINAL_INTERACTION_CONSTRUCTION_DECISION.json").write_text(
        json.dumps(
            decision,
            ensure_ascii=False,
            indent=2,
            default=lambda value: value.item()
            if isinstance(value, np.generic)
            else str(value),
        ),
        encoding="utf-8",
    )
    return decision


def write_report(
    output: Path,
    config_hash: str,
    root_comparison: pd.DataFrame,
    redundancy: pd.DataFrame,
    synthetic_summary: pd.DataFrame,
    decision: dict,
    bootstrap_summary: pd.DataFrame | None,
) -> None:
    aggregate = (
        root_comparison.groupby("dataset", as_index=False)
        .agg(
            roots=("root_id", "count"),
            median_edge_jaccard=("edge_jaccard", "median"),
            minimum_edge_jaccard=("edge_jaccard", "min"),
            changed_edges=("n_added_edges", "sum"),
            median_branch_ari=("branch_ari", "median"),
            median_pseudotime_spearman=("pseudotime_spearman", "median"),
        )
    )
    lines = [
        "# v7.4.11.0 interaction-construction ablation",
        "",
        f"- Config SHA-256: `{config_hash}`",
        "- Frozen exact roots, weighted anchors, Markov membership, BASE_ONLY candidate graph and components were read-only.",
        "- v7.4.10.3 spatial/LR relation results were not used to choose any tree.",
        "- A8 remained disabled.",
        "",
        "## Adopted-constructor audit finding",
        "",
        "The adopted v7.4.7 constructor directly selects the component-wise MST after the frozen BASE_ONLY edge gate. "
        "It does not contain the older progression-pipeline post-MST acceptance selector. Raw and final trees are therefore "
        "saved separately but are byte-equivalent; this audit does not fabricate an unavailable acceptance decision.",
        "",
        "## A1 legacy-full versus A0 progression-only",
        "",
        "| dataset | roots | median edge Jaccard | minimum | added edges | median branch ARI | median pseudotime rho |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in aggregate.itertuples(index=False):
        lines.append(
            f"| {row.dataset} | {row.roots} | {row.median_edge_jaccard:.4f} | "
            f"{row.minimum_edge_jaccard:.4f} | {row.changed_edges} | "
            f"{row.median_branch_ari:.4f} | {row.median_pseudotime_spearman:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Redundancy",
            "",
            f"- Median modifier redundancy R²: {redundancy.redundancy_R2.median():.4f}.",
            f"- Highly redundant roots (R²≥0.80): {int((redundancy.redundancy_R2 >= 0.80).sum())}/{len(redundancy)}.",
            "",
            "## Synthetic benchmark",
            "",
            f"- Seven scenarios × 20 paired replicates were evaluated. Branch ARI is explicitly not evaluable because the generator declares true edges/components/pseudotime but no branch labels.",
            f"- Result rows: {int(synthetic_summary.n_root_replicates.sum())}.",
            "",
            "## Real-data matched bootstrap",
            "",
            (
                f"- Completed summary rows: {len(bootstrap_summary)}."
                if bootstrap_summary is not None
                else "- Not completed."
            ),
            "",
            "## Decision",
            "",
            f"- Retain legacy interaction construction: **{decision['retain_legacy_interaction_construction']}**.",
            f"- Recommendation: **{decision['recommended_construction']}**.",
            f"- Relation audit must be rerun if the recommendation is adopted: **{decision['relation_audit_rerun_required_if_recommendation_adopted']}**.",
            "- This run did not overwrite or automatically freeze any formal tree.",
            "",
        ]
    )
    (output / "FINAL_REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def manifest(output: Path, code_paths: list[Path]) -> None:
    rows = []
    for path in code_paths:
        rows.append(
            {
                "role": "code_or_locked_config",
                "relative_path": str(path),
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    for path in sorted(output.rglob("*")):
        if not path.is_file() or path.name == "OUTPUT_MANIFEST_SHA256.csv":
            continue
        rows.append(
            {
                "role": "ablation_output",
                "relative_path": str(path.relative_to(output)),
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    pd.DataFrame(rows).to_csv(output / "OUTPUT_MANIFEST_SHA256.csv", index=False)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument(
        "--phase",
        choices=["all", "core", "synthetic", "bootstrap", "finalize"],
        default="all",
    )
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    project = args.project_root.resolve()
    config_path = (
        project
        / "algorithm"
        / "experimental"
        / "v7_4_11_0_interaction_ablation_config.json"
    )
    config, config_hash = load_config(config_path)
    output = project / "outputs" / "v7_4_11_0_interaction_tree_ablation"
    output.mkdir(parents=True, exist_ok=True)
    lock_path = output / "ABLATION_CONFIG_LOCK.json"
    if lock_path.exists():
        locked = json.loads(lock_path.read_text(encoding="utf-8"))
        if locked["config_sha256"] != config_hash:
            raise RuntimeError("Existing ablation config lock differs; refusing result-dependent relock")
    else:
        lock_path.write_text(
            json.dumps(
                {
                    "locked_before_analysis": True,
                    "config_sha256": config_hash,
                    "config": config,
                    "lock_unix_time": time.time(),
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
    audit = import_module(
        project
        / "algorithm"
        / "analysis"
        / "audit_legacy_interactions_on_frozen_v746.py",
        "legacy_audit_v74110",
    )
    relation_builder = import_module(
        project
        / "algorithm"
        / "experimental"
        / "compare_legacy_interaction_refinement_v746.py",
        "legacy_builder_v74110",
    )
    try:
        core_files = [
            output / "ALL7_ROOT_LEVEL_TREE_COMPARISON.csv",
            output / "ALL7_INTERACTION_CHANGED_EDGE_AUDIT.csv",
            output / "ALL7_COMPONENT_ATTRIBUTION.csv",
            output / "ALL7_MODIFIER_REDUNDANCY_AUDIT.csv",
        ]
        if args.phase in {"all", "core"} and not (
            args.resume and all(path.exists() for path in core_files)
        ):
            root_comparison, changed, components, redundancy = run_real_core(
                project, output, config, audit, relation_builder
            )
        else:
            root_comparison = pd.read_csv(core_files[0])
            changed = pd.read_csv(core_files[1])
            components = pd.read_csv(core_files[2])
            redundancy = pd.read_csv(core_files[3])
        if args.phase in {"all", "core"} and not (
            args.resume
            and (output / "NEGATIVE_CONTROL_PERMUTATION_RESULTS.csv").exists()
            and (output / "INTERACTION_SCALE_SENSITIVITY.csv").exists()
            and (output / "INPUT_PERTURBATION_SENSITIVITY.csv").exists()
        ):
            negative = run_negative_controls(
                project, output, config, audit, relation_builder
            )
            run_scale_and_input_sensitivity(
                project, output, config, audit, relation_builder
            )
        else:
            negative = pd.read_csv(
                output / "NEGATIVE_CONTROL_PERMUTATION_RESULTS.csv"
            )
        if args.phase == "core":
            print(
                json.dumps(
                    {
                        "status": "CORE_COMPLETE",
                        "root_comparisons": len(root_comparison),
                        "negative_control_rows": len(negative),
                    },
                    ensure_ascii=False,
                )
            )
            return 0
        if args.phase in {"all", "synthetic"}:
            synthetic, synthetic_summary = run_synthetic(
                project, output, config, relation_builder
            )
        else:
            synthetic = pd.read_csv(
                output / "SYNTHETIC_PAIRED_BENCHMARK_RESULTS.csv"
            )
            synthetic_summary = pd.read_csv(
                output / "SYNTHETIC_SCENARIO_SUMMARY.csv"
            )
        if args.phase == "synthetic":
            print(
                json.dumps(
                    {
                        "status": "SYNTHETIC_COMPLETE",
                        "benchmark_rows": len(synthetic),
                    },
                    ensure_ascii=False,
                )
            )
            return 0
        bootstrap_summary = None
        if args.phase in {"all", "bootstrap"}:
            bootstrap_summary = run_real_bootstrap(
                project,
                output,
                config,
                root_comparison,
                audit,
                relation_builder,
            )
        elif (output / "REALDATA_MATCHED_BOOTSTRAP_SUMMARY.csv").exists():
            bootstrap_summary = pd.read_csv(
                output / "REALDATA_MATCHED_BOOTSTRAP_SUMMARY.csv"
            )
        if args.phase == "bootstrap":
            print(
                json.dumps(
                    {
                        "status": "BOOTSTRAP_COMPLETE",
                        "summary_rows": 0
                        if bootstrap_summary is None
                        else len(bootstrap_summary),
                    },
                    ensure_ascii=False,
                )
            )
            return 0
        if args.phase in {"all", "finalize"}:
            decision = final_decision(
                output,
                config,
                root_comparison,
                redundancy,
                synthetic,
                negative,
                bootstrap_summary,
            )
            write_report(
                output,
                config_hash,
                root_comparison,
                redundancy,
                synthetic_summary,
                decision,
                bootstrap_summary,
            )
            status = {
                "status": "COMPLETE",
                "config_sha256": config_hash,
                "datasets": DATASETS,
                "formal_outputs_modified": False,
                "v7_4_10_3_used_for_selection": False,
                "A8_run": False,
                "decision": decision["recommended_construction"],
            }
            (output / "STATUS.json").write_text(
                json.dumps(status, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            manifest(
                output,
                [
                    Path(__file__).resolve(),
                    config_path,
                    project
                    / "algorithm"
                    / "experimental"
                    / "compare_legacy_interaction_refinement_v746.py",
                    project
                    / "algorithm"
                    / "analysis"
                    / "audit_legacy_interactions_on_frozen_v746.py",
                ],
            )
            print(json.dumps(status, ensure_ascii=False))
        return 0
    except Exception as exc:
        (output / "FAILURE_STATUS.json").write_text(
            json.dumps(
                {
                    "status": "PARTIAL_RESUMABLE",
                    "error": repr(exc),
                    "traceback": traceback.format_exc(),
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        raise


if __name__ == "__main__":
    raise SystemExit(main())
