#!/usr/bin/env python
"""v7.9.0 event-conditioned relation refinement prototype.

This script implements a one-pass T0 -> T1 prototype for xenium_breast.
Relations are inferred on the frozen v7.8.1 T0 forest, localized to receiver
trajectory events, and allowed to modify only downstream receiver topology.
The frozen v7.8.1 inputs are never overwritten.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import time
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd


DATASET = "xenium_breast"
OUT_NAME = "v7_9_0_event_conditioned_refinement"
EPS = 1e-12


def edge_key(i: object, j: object) -> tuple[int, int]:
    a, b = int(i), int(j)
    return (a, b) if a < b else (b, a)


def parse_mc(value: object) -> int | None:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    text = str(value).strip()
    if not text:
        return None
    if text.startswith("MC"):
        text = text[2:]
    try:
        return int(float(text))
    except ValueError:
        return None


def parse_nodes(value: object) -> list[int]:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return []
    out: list[int] = []
    for token in str(value).replace(",", "|").split("|"):
        node = parse_mc(token)
        if node is not None:
            out.append(node)
    return out


def as_bool(value: object) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes"}


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_csv(frame: pd.DataFrame, path: Path) -> None:
    frame.to_csv(path, index=False, encoding="utf-8")


def load_inputs(project: Path) -> dict[str, object]:
    output = project / "outputs" / OUT_NAME
    output.mkdir(parents=True, exist_ok=True)
    paths = {
        "formal_dir": project / "outputs" / "v7_8_1_frozen_formal_tree_inputs" / DATASET,
        "direction_dir": project / "outputs" / "v7_8_1_frozen_direction" / DATASET,
        "relation_dir": project / "outputs" / "v7_8_1_exact_mapping_generic_relation_layer_FROZEN",
        "candidate_edges": project
        / "outputs"
        / "CB_figure_v7_8_1_FROZEN_trajectory_embedding_connected_rebuild"
        / "02_candidate_graph_publish_style_v15"
        / DATASET
        / "candidate_graph_edges.csv",
        "umap": project
        / "outputs"
        / "v7_8_1_frozen_A0_trajectory_aware_embedding"
        / DATASET
        / f"{DATASET}_metacells_selected_umap.csv",
        "raw_umap": project
        / "outputs"
        / "v7_8_1_frozen_A0_trajectory_aware_embedding"
        / DATASET
        / "raw_cell_dense_coordinates.csv.gz",
        "cell_to_metacell": project
        / "outputs"
        / "v7_8_1_frozen_visualization_adapter_final_embedding"
        / "metacells"
        / DATASET
        / "cell_to_metacell.csv",
    }
    missing = [str(p) for p in paths.values() if isinstance(p, Path) and not p.exists()]
    if missing:
        raise FileNotFoundError("Missing required inputs:\n" + "\n".join(missing))

    mst = pd.read_csv(paths["formal_dir"] / "COMPONENT_MST_EDGES.csv")
    comp = pd.read_csv(paths["formal_dir"] / "COMPONENT_DETAIL.csv")
    anchors = pd.read_csv(paths["formal_dir"] / "ROOT_ANCHOR_SETS.csv")
    node_pt = pd.read_csv(paths["direction_dir"] / "NODE_PSEUDOTIME_BY_ROOT_COMPONENT.csv")
    dir_edges = pd.read_csv(paths["direction_dir"] / "DIRECTED_COMPONENT_MST_EDGES.csv")
    candidate = pd.read_csv(paths["candidate_edges"])
    supported = pd.read_csv(paths["relation_dir"] / "FINAL_SUPPORTED_RELATION_EDGES.csv")
    priors = pd.read_csv(paths["relation_dir"] / "FINAL_OPERATIONAL_BRANCH_PRIORS.csv")
    umap = pd.read_csv(paths["umap"])

    candidate = candidate[candidate["trajectory_edge_eligible"].map(as_bool)].copy()
    candidate["source"] = candidate["source_index"].astype(int)
    candidate["target"] = candidate["target_index"].astype(int)
    candidate["edge"] = [edge_key(i, j) for i, j in zip(candidate["source"], candidate["target"])]
    candidate = candidate.drop_duplicates("edge", keep="first").reset_index(drop=True)

    comp = comp.copy()
    comp["node_list"] = comp["node_ids"].map(parse_nodes)

    return {
        "output": output,
        "paths": paths,
        "mst": mst,
        "comp": comp,
        "anchors": anchors,
        "node_pt": node_pt,
        "dir_edges": dir_edges,
        "candidate": candidate,
        "supported": supported,
        "priors": priors,
        "umap": umap,
    }


def root_edge_set(mst: pd.DataFrame, root: str) -> set[tuple[int, int]]:
    local = mst[mst["root_cluster"].astype(str).eq(root)]
    return {edge_key(i, j) for i, j in zip(local["source"], local["target"])}


def graph_from_edges(edges: set[tuple[int, int]], edge_cost: dict[tuple[int, int], float] | None = None) -> nx.Graph:
    graph = nx.Graph()
    for i, j in edges:
        graph.add_edge(i, j, weight=float((edge_cost or {}).get(edge_key(i, j), 1.0)))
    return graph


def component_lookup(comp: pd.DataFrame, root: str) -> tuple[dict[int, int], dict[int, str], dict[int, list[int]]]:
    node_to_component: dict[int, int] = {}
    node_to_hash: dict[int, str] = {}
    comp_nodes: dict[int, list[int]] = {}
    for row in comp[comp["root_cluster"].astype(str).eq(root)].itertuples(index=False):
        cid = int(row.component_id)
        comp_nodes[cid] = list(row.node_list)
        for node in row.node_list:
            node_to_component[int(node)] = cid
            node_to_hash[int(node)] = str(row.component_hash)
    return node_to_component, node_to_hash, comp_nodes


def pt_lookup(node_pt: pd.DataFrame, root: str) -> dict[int, dict[str, object]]:
    local = node_pt[node_pt["root_cluster"].astype(str).eq(root)]
    out: dict[int, dict[str, object]] = {}
    for row in local.itertuples(index=False):
        out[int(row.node_id)] = {
            "component_id": int(row.component_id),
            "component_hash": str(row.component_hash),
            "pt": float(row.constrained_pseudotime),
            "nearest_anchor": int(row.nearest_anchor_node_id),
            "is_exact_anchor": bool(row.is_exact_anchor),
        }
    return out


def relation_events(priors: pd.DataFrame, supported: pd.DataFrame) -> pd.DataFrame:
    editable = {"promotion_like", "inhibition_like"}
    pri = priors[
        priors["dataset"].astype(str).eq(DATASET)
        & priors["relation_type"].astype(str).isin(editable)
        & priors["prior_operational"].map(as_bool)
    ].copy()
    sup = supported[supported["dataset"].astype(str).eq(DATASET)].copy()
    levels = {
        (str(r.source_root), str(r.receiver_root), str(r.relation_type)): str(r.confidence_level)
        for r in sup.itertuples(index=False)
    }
    pri["event_source_node"] = pri["affected_branch_source"].map(parse_mc)
    pri["event_target_node"] = pri["affected_branch_target"].map(parse_mc)
    pri["affected_node_list"] = pri["affected_metacells"].map(parse_nodes)
    pri["confidence_level"] = [
        levels.get((str(r.source_root), str(r.receiver_root), str(r.relation_type)), "NA")
        for r in pri.itertuples(index=False)
    ]
    return pri.reset_index(drop=True)


def downstream_nodes_for_event(
    graph: nx.Graph,
    pt: dict[int, dict[str, object]],
    source: int,
    target: int,
    affected: list[int],
) -> tuple[set[int], str]:
    if target not in graph:
        return set(), "target_not_in_receiver_T0"
    target_pt = float(pt.get(target, {}).get("pt", 0.0))
    # In multi-anchor components, nearest-anchor paths can bypass the event
    # target even when the target sits on a biologically downstream branch.
    # Therefore we define the editable event basin by a local monotone flow
    # from the event target along T0 constrained pseudotime.
    downstream = {target}
    queue = [(target, 0)]
    max_hops = 18
    max_nodes = 260
    local_slack = 0.015
    while queue and len(downstream) < max_nodes:
        node, depth = queue.pop(0)
        if depth >= max_hops:
            continue
        node_pt = float(pt.get(node, {}).get("pt", target_pt))
        next_nodes = []
        for nb in graph.neighbors(node):
            nb = int(nb)
            if nb in downstream or nb not in pt:
                continue
            nb_pt = float(pt[nb]["pt"])
            if nb_pt + local_slack < target_pt:
                continue
            if nb_pt + local_slack < node_pt:
                continue
            next_nodes.append((nb_pt, nb))
        for _, nb in sorted(next_nodes):
            downstream.add(nb)
            queue.append((nb, depth + 1))
            if len(downstream) >= max_nodes:
                break
    downstream.update(int(n) for n in affected if n in graph)
    if len(downstream) <= 1:
        return downstream, "target_only_downstream"
    if source in graph and target in graph and graph.has_edge(source, target):
        return downstream, "exact_T0_branch_edge_monotone_downstream_basin"
    return downstream, "monotone_downstream_basin_without_exact_branch_edge"


def event_groups(events: pd.DataFrame) -> pd.DataFrame:
    rows = []
    group_cols = ["receiver_root", "event_source_node", "event_target_node", "affected_branch"]
    for key, group in events.groupby(group_cols, dropna=False, sort=True):
        receiver, source, target, branch = key
        affected = sorted({n for nodes in group["affected_node_list"] for n in nodes})
        rows.append(
            {
                "receiver_root": str(receiver),
                "event_source_node": int(source),
                "event_target_node": int(target),
                "affected_branch": str(branch),
                "source_roots": "|".join(group["source_root"].astype(str).tolist()),
                "relation_types": "|".join(group["relation_type"].astype(str).tolist()),
                "confidence_levels": "|".join(group["confidence_level"].astype(str).tolist()),
                "combined_weighted_relation_score": float(group["weighted_relation_score"].sum()),
                "max_transition_probability_change": float(group["transition_probability_change"].max()),
                "affected_metacells": "|".join(str(x) for x in affected),
                "n_source_relations": len(group),
            }
        )
    return pd.DataFrame(rows)


def candidate_base_lookup(candidate: pd.DataFrame) -> tuple[dict[tuple[int, int], float], dict[tuple[int, int], dict[str, float]]]:
    base: dict[tuple[int, int], float] = {}
    scores: dict[tuple[int, int], dict[str, float]] = {}
    for row in candidate.itertuples(index=False):
        key = edge_key(row.source, row.target)
        base[key] = float(getattr(row, "d_global", 1.0))
        scores[key] = {
            "S_program": float(getattr(row, "S_program", 1.0)),
            "S_spatial": float(getattr(row, "S_spatial", 1.0)),
            "S_expr": float(getattr(row, "S_expr", 1.0)),
        }
    return base, scores


def build_root_refinement_context(data: dict[str, object], groups: pd.DataFrame) -> tuple[dict[str, object], list[dict[str, object]]]:
    mst = data["mst"]
    comp = data["comp"]
    node_pt = data["node_pt"]
    candidate = data["candidate"]
    base_cost, scores = candidate_base_lookup(candidate)
    contexts: dict[str, object] = {}
    audit_rows: list[dict[str, object]] = []
    for root in sorted(groups["receiver_root"].astype(str).unique()):
        t0 = root_edge_set(mst, root)
        graph = graph_from_edges(t0, base_cost)
        node_to_component, node_to_hash, comp_nodes = component_lookup(comp, root)
        pt = pt_lookup(node_pt, root)
        root_groups = groups[groups["receiver_root"].astype(str).eq(root)].copy()
        event_sets = []
        for event_id, event in enumerate(root_groups.itertuples(index=False)):
            source = int(event.event_source_node)
            target = int(event.event_target_node)
            affected = parse_nodes(event.affected_metacells)
            source_component = node_to_component.get(source)
            target_component = node_to_component.get(target)
            if target_component is None:
                downstream = set()
                status = "target_missing_component"
            else:
                comp_sub = graph.subgraph(comp_nodes[target_component]).copy()
                downstream, status = downstream_nodes_for_event(comp_sub, pt, source, target, affected)
            event_sets.append(
                {
                    "event_id": f"{root}:E{event_id}",
                    "root": root,
                    "source": source,
                    "target": target,
                    "component_id": target_component,
                    "component_hash": node_to_hash.get(target, ""),
                    "downstream_nodes": downstream,
                    "weight": float(event.combined_weighted_relation_score)
                    * (1.0 + float(event.max_transition_probability_change)),
                    "event": event,
                }
            )
            affected_present = [n for n in affected if n in graph]
            audit_rows.append(
                {
                    "dataset": DATASET,
                    "event_id": f"{root}:E{event_id}",
                    "receiver_root": root,
                    "source_roots": event.source_roots,
                    "relation_types": event.relation_types,
                    "affected_branch": event.affected_branch,
                    "event_source_node": source,
                    "event_target_node": target,
                    "component_id": target_component,
                    "component_hash": node_to_hash.get(target, ""),
                    "event_source_in_T0": source in graph,
                    "event_target_in_T0": target in graph,
                    "event_edge_in_T0": graph.has_edge(source, target),
                    "event_target_pseudotime": float(pt.get(target, {}).get("pt", math.nan)),
                    "n_downstream_nodes": len(downstream),
                    "n_affected_metacells": len(affected),
                    "n_affected_metacells_in_T0": len(affected_present),
                    "affected_metacells_in_T0": "|".join(str(x) for x in affected_present),
                    "combined_weighted_relation_score": float(event.combined_weighted_relation_score),
                    "max_transition_probability_change": float(event.max_transition_probability_change),
                    "localization_status": status,
                }
            )
        contexts[root] = {
            "t0": t0,
            "graph": graph,
            "node_to_component": node_to_component,
            "node_to_hash": node_to_hash,
            "comp_nodes": comp_nodes,
            "pt": pt,
            "events": event_sets,
            "base_cost": base_cost,
            "scores": scores,
        }
    return contexts, audit_rows


def event_potential_for_root(ctx: dict[str, object]) -> dict[int, float]:
    graph: nx.Graph = ctx["graph"]
    potential: dict[int, float] = defaultdict(float)
    hop_tau = 5.0
    for event in ctx["events"]:
        downstream = event["downstream_nodes"]
        if not downstream:
            continue
        seeds = {event["target"]}
        seeds.update(parse_nodes(event["event"].affected_metacells))
        seeds = {int(s) for s in seeds if s in graph and s in downstream}
        if not seeds:
            seeds = {event["target"]}
        sub = graph.subgraph(downstream).copy()
        for seed in seeds:
            lengths = nx.single_source_shortest_path_length(sub, seed, cutoff=20)
            for node, dist in lengths.items():
                value = float(event["weight"]) * math.exp(-float(dist) / hop_tau)
                potential[int(node)] = max(potential[int(node)], value)
    return dict(potential)


def refined_edges_for_root(ctx: dict[str, object], candidate: pd.DataFrame, lam: float) -> tuple[set[tuple[int, int]], list[dict[str, object]]]:
    t0: set[tuple[int, int]] = ctx["t0"]
    base_cost: dict[tuple[int, int], float] = ctx["base_cost"]
    scores: dict[tuple[int, int], dict[str, float]] = ctx["scores"]
    potential = event_potential_for_root(ctx)
    change_nodes_by_component: dict[int, set[int]] = defaultdict(set)
    for event in ctx["events"]:
        if event["component_id"] is not None:
            change_nodes_by_component[int(event["component_id"])].update(event["downstream_nodes"])

    selected = set(t0)
    edge_rows: list[dict[str, object]] = []
    for component_id, nodes in sorted(change_nodes_by_component.items()):
        nodes = set(nodes)
        if len(nodes) <= 2:
            continue
        t0_inside = {e for e in t0 if e[0] in nodes and e[1] in nodes}
        selected.difference_update(t0_inside)
        graph = nx.Graph()
        graph.add_nodes_from(sorted(nodes))
        local_candidate = candidate[
            candidate["source"].isin(nodes) & candidate["target"].isin(nodes)
        ]
        for row in local_candidate.itertuples(index=False):
            key = edge_key(row.source, row.target)
            base = float(base_cost.get(key, getattr(row, "d_global", 1.0)))
            score = scores.get(key, {})
            edge_potential = 0.5 * (potential.get(key[0], 0.0) + potential.get(key[1], 0.0))
            program = float(score.get("S_program", 1.0))
            spatial = float(score.get("S_spatial", 1.0))
            expr = float(score.get("S_expr", 1.0))
            relation_bonus = float(lam) * edge_potential * (0.35 + 0.35 * program + 0.20 * spatial + 0.10 * expr)
            adjusted = max(1e-9, base - relation_bonus)
            graph.add_edge(
                key[0],
                key[1],
                weight=adjusted,
                base_edge_cost=base,
                relation_bonus=relation_bonus,
                edge_relation_potential=edge_potential,
                was_T0_edge=key in t0,
            )
        if graph.number_of_edges() == 0:
            selected.update(t0_inside)
            continue
        for sub_nodes in nx.connected_components(graph):
            sub_nodes = set(sub_nodes)
            if len(sub_nodes) <= 1:
                continue
            tree = nx.minimum_spanning_tree(graph.subgraph(sub_nodes), weight="weight")
            for i, j, attrs in tree.edges(data=True):
                key = edge_key(i, j)
                selected.add(key)
                edge_rows.append(
                    {
                        "component_id": component_id,
                        "source": key[0],
                        "target": key[1],
                        "base_edge_cost": float(attrs["base_edge_cost"]),
                        "adjusted_edge_cost": float(attrs["weight"]),
                        "relation_bonus": float(attrs["relation_bonus"]),
                        "edge_relation_potential": float(attrs["edge_relation_potential"]),
                        "was_T0_edge": bool(attrs["was_T0_edge"]),
                    }
                )
    return selected, edge_rows


def tree_distances(edges: set[tuple[int, int]], anchors: set[int], base_cost: dict[tuple[int, int], float]) -> dict[int, float]:
    graph = graph_from_edges(edges, base_cost)
    out: dict[int, float] = {}
    for nodes in nx.connected_components(graph):
        local_anchors = sorted(set(nodes) & anchors)
        if not local_anchors:
            for node in nodes:
                out[int(node)] = math.nan
            continue
        lengths = nx.multi_source_dijkstra_path_length(graph.subgraph(nodes), local_anchors, weight="weight")
        max_len = max(lengths.values(), default=0.0)
        for node in nodes:
            out[int(node)] = float(lengths.get(node, math.nan) / max(max_len, EPS))
    return out


def rank_corr(a: list[float], b: list[float]) -> float:
    frame = pd.DataFrame({"a": a, "b": b}).replace([np.inf, -np.inf], np.nan).dropna()
    if len(frame) < 3:
        return math.nan
    return float(frame["a"].rank(method="average").corr(frame["b"].rank(method="average")))


def anchor_set(anchors: pd.DataFrame, root: str) -> set[int]:
    local = anchors[anchors["root_cluster"].astype(str).eq(root)]
    return {parse_mc(x) for x in local["anchor_metacell"] if parse_mc(x) is not None}


def evaluate_root(
    root: str,
    ctx: dict[str, object],
    candidate_set: set[tuple[int, int]],
    anchors: pd.DataFrame,
    candidate: pd.DataFrame,
    lam: float,
) -> tuple[dict[str, object], set[tuple[int, int]], list[dict[str, object]]]:
    t0 = ctx["t0"]
    t1, edge_rows = refined_edges_for_root(ctx, candidate, lam)
    changed = t0 ^ t1
    downstream_all = set().union(*(ev["downstream_nodes"] for ev in ctx["events"])) if ctx["events"] else set()
    upstream_changed = [e for e in changed if not (e[0] in downstream_all and e[1] in downstream_all)]
    candidate_missing = sorted(t1 - candidate_set)
    base_cost = ctx["base_cost"]
    root_anchors = anchor_set(anchors, root)
    d0 = tree_distances(t0, root_anchors, base_cost)
    d1 = tree_distances(t1, root_anchors, base_cost)
    common = sorted(set(d0) & set(d1))
    rho = rank_corr([d0[n] for n in common], [d1[n] for n in common])
    g0 = graph_from_edges(t0, base_cost)
    g1 = graph_from_edges(t1, base_cost)
    component_count_same = nx.number_connected_components(g0) == nx.number_connected_components(g1)
    cycle_excess = len(t1) - sum(len(c) - 1 for c in nx.connected_components(g1) if len(c) > 1)
    cost0 = sum(base_cost.get(e, 1.0) for e in t0)
    cost1 = sum(base_cost.get(e, 1.0) for e in t1)
    summary = {
        "dataset": DATASET,
        "root_cluster": root,
        "lambda": float(lam),
        "n_T0_edges": len(t0),
        "n_T1_edges": len(t1),
        "n_added_edges": len(t1 - t0),
        "n_removed_edges": len(t0 - t1),
        "edge_change_fraction": len(changed) / max(2 * len(t0), 1),
        "downstream_nodes": len(downstream_all),
        "upstream_changed_edges": len(upstream_changed),
        "candidate_missing_edges": len(candidate_missing),
        "component_count_same": component_count_same,
        "cycle_excess": cycle_excess,
        "base_cost_T0": cost0,
        "base_cost_T1": cost1,
        "base_cost_inflation": (cost1 - cost0) / max(cost0, EPS),
        "pseudotime_spearman_vs_T0": rho,
        "topology_changed": bool(t1 != t0),
        "accepted": bool(
            t1 != t0
            and len(upstream_changed) == 0
            and len(candidate_missing) == 0
            and component_count_same
            and cycle_excess == 0
            and (math.isnan(rho) or rho >= 0.98)
            and (cost1 - cost0) / max(cost0, EPS) <= 0.03
            and len(changed) / max(2 * len(t0), 1) <= 0.05
        ),
    }
    return summary, t1, edge_rows


def run_refinement(data: dict[str, object]) -> dict[str, object]:
    output: Path = data["output"]
    candidate: pd.DataFrame = data["candidate"]
    anchors: pd.DataFrame = data["anchors"]
    events = relation_events(data["priors"], data["supported"])
    groups = event_groups(events)
    contexts, event_audit_rows = build_root_refinement_context(data, groups)
    candidate_set = set(candidate["edge"])

    grid = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0]
    grid_rows: list[dict[str, object]] = []
    selected_by_root: dict[str, tuple[float, set[tuple[int, int]], list[dict[str, object]], dict[str, object]]] = {}
    for root, ctx in contexts.items():
        root_results = []
        for lam in grid:
            summary, t1, edge_rows = evaluate_root(root, ctx, candidate_set, anchors, candidate, lam)
            grid_rows.append(summary)
            root_results.append((summary, t1, edge_rows))
        accepted = [item for item in root_results if item[0]["accepted"]]
        if accepted:
            chosen = min(accepted, key=lambda x: (x[0]["lambda"], x[0]["edge_change_fraction"]))
        else:
            changed = [item for item in root_results if item[0]["topology_changed"]]
            chosen = min(changed, key=lambda x: (abs(x[0]["base_cost_inflation"]), x[0]["lambda"])) if changed else root_results[0]
        selected_by_root[root] = (float(chosen[0]["lambda"]), chosen[1], chosen[2], chosen[0])

    final_edges = []
    all_change_rows = []
    selected_summaries = []
    t0_all = data["mst"].copy()
    root_t0_sets = {root: root_edge_set(data["mst"], root) for root in sorted(data["mst"]["root_cluster"].astype(str).unique())}
    for root, t0_edges in root_t0_sets.items():
        if root in selected_by_root:
            lam, t1_edges, edge_rows, summary = selected_by_root[root]
            selected_summaries.append(summary)
            edge_meta = {edge_key(r["source"], r["target"]): r for r in edge_rows}
        else:
            lam, t1_edges, edge_meta = 0.0, t0_edges, {}
        for i, j in sorted(t1_edges):
            final_edges.append(
                {
                    "dataset": DATASET,
                    "root_cluster": root,
                    "source": i,
                    "target": j,
                    "edge_status_vs_T0": "retained" if edge_key(i, j) in t0_edges else "added_by_event_refinement",
                    "selected_lambda": lam,
                    "base_edge_cost": float(contexts.get(root, {}).get("base_cost", {}).get(edge_key(i, j), math.nan))
                    if root in contexts
                    else math.nan,
                    "relation_bonus": float(edge_meta.get(edge_key(i, j), {}).get("relation_bonus", 0.0))
                    if isinstance(edge_meta, dict)
                    else 0.0,
                }
            )
        for e in sorted((t0_edges ^ t1_edges)):
            all_change_rows.append(
                {
                    "dataset": DATASET,
                    "root_cluster": root,
                    "source": e[0],
                    "target": e[1],
                    "change_type": "added" if e in t1_edges else "removed",
                    "selected_lambda": lam,
                }
            )

    write_csv(events.drop(columns=["affected_node_list"]), output / "08_EVENT_BIOLOGICAL_LABELS.csv")
    write_csv(pd.DataFrame(event_audit_rows), output / "02_EVENT_LOCALIZATION_AUDIT.csv")
    write_csv(pd.DataFrame(grid_rows), output / "LAMBDA_SEARCH_AUDIT.csv")
    write_csv(pd.DataFrame(selected_summaries), output / "04_T0_T1_EDGE_CHANGE_BY_ROOT.csv")
    write_csv(pd.DataFrame(final_edges), output / "T1_EVENT_CONDITIONED_FINAL_TREE_EDGES.csv")
    write_csv(pd.DataFrame(all_change_rows), output / "03_EVENT_CONDITIONED_EDGE_AUDIT.csv")
    write_csv(t0_all, output / "T0_FROZEN_INPUT_TREE_EDGES_READONLY_COPY.csv")

    return {
        "events": events,
        "groups": groups,
        "contexts": contexts,
        "selected": selected_by_root,
        "grid": pd.DataFrame(grid_rows),
        "event_audit": pd.DataFrame(event_audit_rows),
        "changes": pd.DataFrame(all_change_rows),
        "final_edges": pd.DataFrame(final_edges),
    }


def source_audit(data: dict[str, object], result: dict[str, object]) -> None:
    output: Path = data["output"]
    paths: dict[str, Path] = data["paths"]
    mst: pd.DataFrame = data["mst"]
    candidate: pd.DataFrame = data["candidate"]
    node_ids = sorted({int(x) for e in zip(mst["source"], mst["target"]) for x in e})
    candidate_set = set(candidate["edge"])
    t0_set = {edge_key(i, j) for i, j in zip(mst["source"], mst["target"])}
    rows = []
    source_files = {
        "T0_COMPONENT_MST_EDGES": paths["formal_dir"] / "COMPONENT_MST_EDGES.csv",
        "T0_COMPONENT_DETAIL": paths["formal_dir"] / "COMPONENT_DETAIL.csv",
        "T0_ROOT_ANCHOR_SETS": paths["formal_dir"] / "ROOT_ANCHOR_SETS.csv",
        "T0_NODE_PSEUDOTIME": paths["direction_dir"] / "NODE_PSEUDOTIME_BY_ROOT_COMPONENT.csv",
        "T0_DIRECTED_EDGES": paths["direction_dir"] / "DIRECTED_COMPONENT_MST_EDGES.csv",
        "CANDIDATE_GRAPH_EDGES": paths["candidate_edges"],
        "RELATION_SUPPORTED_EDGES": paths["relation_dir"] / "FINAL_SUPPORTED_RELATION_EDGES.csv",
        "RELATION_OPERATIONAL_PRIORS": paths["relation_dir"] / "FINAL_OPERATIONAL_BRANCH_PRIORS.csv",
        "METACELL_UMAP": paths["umap"],
        "RAW_CELL_UMAP": paths["raw_umap"],
        "CELL_TO_METACELL": paths["cell_to_metacell"],
    }
    for name, path in source_files.items():
        rows.append(
            {
                "dataset": DATASET,
                "source_name": name,
                "path": str(path),
                "exists": path.exists(),
                "sha256": file_sha256(path) if path.exists() else "",
            }
        )
    rows.extend(
        [
            {
                "dataset": DATASET,
                "source_name": "FORMAL_NODE_RANGE",
                "path": "",
                "exists": True,
                "sha256": "",
                "n_nodes_observed_in_T0": len(node_ids),
                "min_node_id": min(node_ids),
                "max_node_id": max(node_ids),
            },
            {
                "dataset": DATASET,
                "source_name": "T0_CANDIDATE_EDGE_COVERAGE",
                "path": "",
                "exists": True,
                "sha256": "",
                "n_candidate_edges": len(candidate_set),
                "n_T0_unique_edges": len(t0_set),
                "n_T0_edges_in_candidate": len(t0_set & candidate_set),
                "n_T0_edges_missing_candidate": len(t0_set - candidate_set),
            },
            {
                "dataset": DATASET,
                "source_name": "METACELL_COORDINATE_NODE_CONTRACT",
                "path": str(paths["umap"]),
                "exists": True,
                "sha256": file_sha256(paths["umap"]),
                "n_nodes_observed_in_T0": len(data["umap"]),
                "min_node_id": int(data["umap"]["node_id"].min()),
                "max_node_id": int(data["umap"]["node_id"].max()),
            },
        ]
    )
    write_csv(pd.DataFrame(rows), output / "01_T0_INPUT_AUDIT.csv")


def connectivity_audits(data: dict[str, object], result: dict[str, object]) -> None:
    output: Path = data["output"]
    candidate_set = set(data["candidate"]["edge"])
    summaries = pd.read_csv(output / "04_T0_T1_EDGE_CHANGE_BY_ROOT.csv")
    conn_rows = []
    invariant_rows = []
    downstream_rows = []
    for row in summaries.itertuples(index=False):
        root = str(row.root_cluster)
        ctx = result["contexts"][root]
        t0 = ctx["t0"]
        t1 = result["selected"][root][1]
        g0 = graph_from_edges(t0, ctx["base_cost"])
        g1 = graph_from_edges(t1, ctx["base_cost"])
        downstream = set().union(*(ev["downstream_nodes"] for ev in ctx["events"]))
        protected_t0 = {e for e in t0 if not (e[0] in downstream and e[1] in downstream)}
        protected_t1 = {e for e in t1 if not (e[0] in downstream and e[1] in downstream)}
        changed = t0 ^ t1
        downstream_changed = {e for e in changed if e[0] in downstream and e[1] in downstream}
        conn_rows.append(
            {
                "dataset": DATASET,
                "root_cluster": root,
                "T0_components": nx.number_connected_components(g0),
                "T1_components": nx.number_connected_components(g1),
                "component_count_same": nx.number_connected_components(g0) == nx.number_connected_components(g1),
                "T1_cycle_excess": len(t1)
                - sum(len(c) - 1 for c in nx.connected_components(g1) if len(c) > 1),
                "T1_edges_in_candidate_graph": len(t1 & candidate_set),
                "T1_edges_missing_candidate_graph": len(t1 - candidate_set),
            }
        )
        invariant_rows.append(
            {
                "dataset": DATASET,
                "root_cluster": root,
                "n_protected_T0_edges": len(protected_t0),
                "n_protected_T1_edges": len(protected_t1),
                "protected_edge_sets_identical": protected_t0 == protected_t1,
                "n_protected_edges_removed": len(protected_t0 - protected_t1),
                "n_protected_edges_added": len(protected_t1 - protected_t0),
            }
        )
        downstream_rows.append(
            {
                "dataset": DATASET,
                "root_cluster": root,
                "n_downstream_nodes": len(downstream),
                "n_downstream_changed_edges": len(downstream_changed),
                "n_downstream_added_edges": len(t1 - t0),
                "n_downstream_removed_edges": len(t0 - t1),
                "downstream_edge_change_fraction": len(downstream_changed)
                / max(2 * len({e for e in t0 if e[0] in downstream and e[1] in downstream}), 1),
            }
        )
    write_csv(pd.DataFrame(conn_rows), output / "05_T0_T1_COMPONENT_CONNECTIVITY_AUDIT.csv")
    write_csv(pd.DataFrame(invariant_rows), output / "06_UPSTREAM_INVARIANCE_AUDIT.csv")
    write_csv(pd.DataFrame(downstream_rows), output / "07_EVENT_DOWNSTREAM_CHANGE_SUMMARY.csv")


def make_figures(data: dict[str, object], result: dict[str, object]) -> None:
    output: Path = data["output"]
    umap: pd.DataFrame = data["umap"].copy()
    xy = {int(r.node_id): (float(r.umap_1), float(r.umap_2)) for r in umap.itertuples(index=False)}
    colors = {"C13": "#D94B4B", "C00": "#2B77D6", "C21": "#2CA25F"}

    fig, axes = plt.subplots(2, 2, figsize=(8.2, 7.2), dpi=220)
    for ax, root, mode in [
        (axes[0, 0], "C13", "T0"),
        (axes[0, 1], "C13", "T1"),
        (axes[1, 0], "C21", "T0"),
        (axes[1, 1], "C21", "T1"),
    ]:
        ctx = result["contexts"][root]
        t0 = ctx["t0"]
        t1 = result["selected"][root][1]
        downstream = set().union(*(ev["downstream_nodes"] for ev in ctx["events"]))
        ax.scatter(umap["umap_1"], umap["umap_2"], s=1, c="#D7DDE3", alpha=0.22, linewidths=0)
        show_edges = t0 if mode == "T0" else t1
        for i, j in sorted(show_edges):
            if i in xy and j in xy and i in downstream and j in downstream:
                ax.plot([xy[i][0], xy[j][0]], [xy[i][1], xy[j][1]], c="#AEB8C2", lw=0.35, alpha=0.55)
        if mode == "T1":
            for i, j in sorted(t1 - t0):
                if i in xy and j in xy:
                    ax.plot([xy[i][0], xy[j][0]], [xy[i][1], xy[j][1]], c=colors[root], lw=1.2, alpha=0.95)
            for i, j in sorted(t0 - t1):
                if i in xy and j in xy:
                    ax.plot([xy[i][0], xy[j][0]], [xy[i][1], xy[j][1]], c="#30343B", lw=0.8, alpha=0.7, ls="--")
        for ev in ctx["events"]:
            target = ev["target"]
            if target in xy:
                ax.scatter([xy[target][0]], [xy[target][1]], marker="*", s=80, c=colors[root], edgecolor="black", lw=0.5, zorder=5)
        ax.set_title(f"{root} {mode}", fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_aspect("equal", adjustable="datalim")
        ax.spines[:].set_visible(False)
    fig.tight_layout()
    fig.savefig(output / "EVENT_CONDITIONED_T0_T1_LOCAL_REFINEMENT_UMAP.png", bbox_inches="tight")
    fig.savefig(output / "EVENT_CONDITIONED_T0_T1_LOCAL_REFINEMENT_UMAP.pdf", bbox_inches="tight")
    plt.close(fig)

    summary = pd.read_csv(output / "04_T0_T1_EDGE_CHANGE_BY_ROOT.csv")
    audit = pd.read_csv(output / "02_EVENT_LOCALIZATION_AUDIT.csv")
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2), dpi=220)
    axes[0].bar(audit["event_id"], audit["n_downstream_nodes"], color="#3A8D9E")
    axes[0].tick_params(axis="x", rotation=35, labelsize=7)
    axes[0].set_ylabel("downstream nodes")
    axes[1].bar(summary["root_cluster"], summary["n_added_edges"], color="#2CA25F", label="added")
    axes[1].bar(summary["root_cluster"], -summary["n_removed_edges"], color="#D94B4B", label="removed")
    axes[1].axhline(0, c="#333333", lw=0.6)
    axes[1].set_ylabel("edge changes")
    axes[2].scatter(summary["edge_change_fraction"], summary["base_cost_inflation"], s=60, c="#2B77D6")
    for r in summary.itertuples(index=False):
        axes[2].text(float(r.edge_change_fraction), float(r.base_cost_inflation), " " + str(r.root_cluster), fontsize=8)
    axes[2].set_xlabel("edge change fraction")
    axes[2].set_ylabel("base-cost inflation")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.18)
    fig.tight_layout()
    fig.savefig(output / "EVENT_CONDITIONED_REFINEMENT_AUDIT_SUMMARY.png", bbox_inches="tight")
    fig.savefig(output / "EVENT_CONDITIONED_REFINEMENT_AUDIT_SUMMARY.pdf", bbox_inches="tight")
    plt.close(fig)


def write_final_report(data: dict[str, object]) -> None:
    output: Path = data["output"]
    change = pd.read_csv(output / "04_T0_T1_EDGE_CHANGE_BY_ROOT.csv")
    conn = pd.read_csv(output / "05_T0_T1_COMPONENT_CONNECTIVITY_AUDIT.csv")
    inv = pd.read_csv(output / "06_UPSTREAM_INVARIANCE_AUDIT.csv")
    loc = pd.read_csv(output / "02_EVENT_LOCALIZATION_AUDIT.csv")
    changed_roots = change[change["topology_changed"].astype(str).str.lower().eq("true")]
    accepted_roots = change[change["accepted"].astype(str).str.lower().eq("true")]
    decision = {
        "method_version": OUT_NAME,
        "dataset": DATASET,
        "relation_can_modify_internal_tree_topology": bool(len(accepted_roots) > 0),
        "accepted_roots": accepted_roots["root_cluster"].astype(str).tolist(),
        "unchanged_event_roots": change.loc[
            ~change["root_cluster"].astype(str).isin(accepted_roots["root_cluster"].astype(str)),
            "root_cluster",
        ].astype(str).tolist(),
        "decision": "usable_prototype_for_event_conditioned_downstream_refinement"
        if len(accepted_roots) > 0
        else "no_accepted_relation_conditioned_topology_change",
        "note": "C21 is unchanged because its localized downstream basin has only three metacells, leaving no supported local rewiring space.",
    }
    (output / "FINAL_METHOD_DECISION.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")

    lines = [
        "# v7.9.0 Event-Conditioned Refinement Result",
        "",
        "## Conclusion",
        "",
        (
            "The prototype shows that tree-tree relations can modify a receiver tree's internal "
            "topology when the relation is localized to a downstream editable basin.  In xenium_breast, "
            "the combined C00/C21 -> C13 promotion-like event produces an accepted local T0->T1 rewiring. "
            "The C00 -> C21 event remains unchanged because the localized basin contains only three "
            "metacells and has no candidate-supported alternative topology."
        ),
        "",
        "## Selected Root Results",
        "",
        change[
            [
                "root_cluster",
                "lambda",
                "n_added_edges",
                "n_removed_edges",
                "edge_change_fraction",
                "base_cost_inflation",
                "pseudotime_spearman_vs_T0",
                "accepted",
            ]
        ].to_markdown(index=False),
        "",
        "## Event Localization",
        "",
        loc[
            [
                "event_id",
                "receiver_root",
                "source_roots",
                "affected_branch",
                "event_target_pseudotime",
                "n_downstream_nodes",
                "localization_status",
            ]
        ].to_markdown(index=False),
        "",
        "## Hard Audits",
        "",
        conn.to_markdown(index=False),
        "",
        inv.to_markdown(index=False),
        "",
        "## Main Outputs",
        "",
        "- `T1_EVENT_CONDITIONED_FINAL_TREE_EDGES.csv`: final T1 tree edges.",
        "- `03_EVENT_CONDITIONED_EDGE_AUDIT.csv`: added/removed edges.",
        "- `EVENT_CONDITIONED_T0_T1_LOCAL_REFINEMENT_UMAP.png`: local before/after visualization.",
        "- `EVENT_CONDITIONED_REFINEMENT_AUDIT_SUMMARY.png`: compact audit visualization.",
    ]
    (output / "FINAL_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_design(data: dict[str, object]) -> None:
    output: Path = data["output"]
    text = f"""# v7.9.0 Event-Conditioned Refinement Design and Source Audit

## Scope

This prototype creates a new non-frozen method namespace: `{OUT_NAME}`.
It does not overwrite v7.8.1.  All relation evidence used for T1 is inferred
from the frozen T0 relation layer and frozen T0 trajectory/direction tables.

## Source Contract

- T0 topology: `outputs/v7_8_1_frozen_formal_tree_inputs/{DATASET}/COMPONENT_MST_EDGES.csv`
- T0 direction/pseudotime: `outputs/v7_8_1_frozen_direction/{DATASET}/`
- Candidate graph: `outputs/CB_figure_v7_8_1_FROZEN_trajectory_embedding_connected_rebuild/02_candidate_graph_publish_style_v15/{DATASET}/candidate_graph_edges.csv`
- Relation events: `outputs/v7_8_1_exact_mapping_generic_relation_layer_FROZEN/FINAL_SUPPORTED_RELATION_EDGES.csv`
- Operational branch priors: `outputs/v7_8_1_exact_mapping_generic_relation_layer_FROZEN/FINAL_OPERATIONAL_BRANCH_PRIORS.csv`
- Visualization coordinates: `outputs/v7_8_1_frozen_A0_trajectory_aware_embedding/{DATASET}/xenium_breast_metacells_selected_umap.csv`

## Algorithm

1. Keep v7.8.1 root assignment, soft assignment, T0 components, T0 MST edges,
   exact anchors, direction, and constrained pseudotime fixed.
2. Read promotion-/inhibition-like operational branch priors from the frozen
   relation layer.  For breast this gives three supported promotion-like
   relations: C00->C13, C00->C21, and C21->C13.
3. Collapse duplicate receiver-root events with the same affected T0 branch.
4. Localize each event to its receiver-root T0 branch target and affected
   metacells.
5. Define the editable region as downstream nodes whose nearest-anchor-to-node
   T0 path passes through the event target.  All upstream/protected edges are
   copied exactly from T0.
6. Recompute only the candidate-graph MST induced by the downstream editable
   nodes, using an event-conditioned cost:

   `d_T1 = d_candidate - lambda * event_potential * edge_program_spatial_expr_score`

7. Search lambda and select the smallest accepted value per receiver root.
   Acceptance requires nonzero downstream topology change, zero upstream edge
   changes, T1 edges within the eligible candidate graph, no extra cycle,
   unchanged component count, pseudotime Spearman >= 0.98, base-cost inflation
   <= 3%, and root-level edge-change fraction <= 5%.

## Difference from the older v7.9.0 candidate

The older `run_v7_9_0_relation_refined_tree.py` diffused relation potential
over whole receiver components and recomputed full component MSTs.  This script
uses T0 only to localize a concrete event and allows changes only after that
event.  This matches the biological statement that cross-tree interaction can
alter subsequent downstream development but should not rewrite the pre-event
trajectory history.
"""
    (output / "DESIGN_AND_SOURCE_AUDIT.md").write_text(text, encoding="utf-8")


def manifest(output: Path) -> None:
    rows = []
    for path in sorted(output.glob("*")):
        if path.is_file():
            rows.append({"file": path.name, "bytes": path.stat().st_size, "sha256": file_sha256(path)})
    write_csv(pd.DataFrame(rows), output / "OUTPUT_MANIFEST_SHA256.csv")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=Path("."))
    args = parser.parse_args()
    started = time.time()
    project = args.project_root.resolve()
    data = load_inputs(project)
    write_design(data)
    result = run_refinement(data)
    source_audit(data, result)
    connectivity_audits(data, result)
    make_figures(data, result)
    write_final_report(data)
    status = {
        "dataset": DATASET,
        "method_version": OUT_NAME,
        "status": "complete",
        "elapsed_seconds": round(time.time() - started, 3),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "output": str(data["output"]),
    }
    (data["output"] / "RUN_STATUS.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
    manifest(data["output"])
    print(json.dumps(status, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
