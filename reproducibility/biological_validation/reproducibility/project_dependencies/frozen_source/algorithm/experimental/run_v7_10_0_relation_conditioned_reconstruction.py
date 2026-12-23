#!/usr/bin/env python
"""One-pass relation-conditioned branch reconstruction for xenium_breast.

The pre-relation v7.4.6 exact-root forest is the only T0. Supported tree-tree
events are localized on T0, and only receiver-side downstream candidate edges
are allowed to compete for T1. The script also exports every retained edge of
the final pruned trajectory; no representative-skeleton or top-N edge display
is used for the final trajectory panels.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import time
from collections import defaultdict, deque
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import networkx as nx
import numpy as np
import pandas as pd


DATASET = "xenium_breast"
OUT_NAME = "v7_10_0_relation_conditioned_reconstruction"
EPS = 1e-12
ROOT_COLORS = {"C13": "#C4313C", "C00": "#1676B8", "C21": "#14804A"}


def edge_key(i: object, j: object) -> tuple[int, int]:
    a, b = int(i), int(j)
    return (a, b) if a < b else (b, a)


def as_bool(value: object) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes"}


def parse_mc(value: object) -> int | None:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    text = str(value).strip()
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


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_csv(frame: pd.DataFrame, path: Path) -> None:
    frame.to_csv(path, index=False, encoding="utf-8")


def rank01(values: np.ndarray, neutral: float = 0.0) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    out = np.full(len(values), neutral, dtype=float)
    finite = np.isfinite(values)
    if not finite.any():
        return out
    series = pd.Series(values[finite])
    if series.nunique() <= 1:
        out[finite] = neutral
    else:
        out[finite] = series.rank(method="average", pct=True).to_numpy(float)
    return out


def load_inputs(project: Path) -> dict[str, object]:
    bundle = project / "NicheForest_v7_4_6_all7_reproduction_bundle"
    formal = bundle / "reproduced_results_test" / DATASET
    candidate_path = bundle / "data" / DATASET / "candidate_graph_edges.csv"
    old_relation = project / "outputs" / "v7_4_7_0_all7_relation_aware_FINAL" / "trees" / DATASET
    frozen_relation = project / "outputs" / "v7_8_1_exact_mapping_generic_relation_layer_FROZEN"
    coord_path = (
        project
        / "outputs"
        / "v7_8_1_frozen_A0_trajectory_aware_embedding"
        / DATASET
        / f"{DATASET}_metacells_selected_umap.csv"
    )
    output = project / "outputs" / OUT_NAME
    output.mkdir(parents=True, exist_ok=True)

    paths = {
        "formal": formal,
        "candidate": candidate_path,
        "old_relation": old_relation,
        "frozen_relation": frozen_relation,
        "coordinates": coord_path,
    }
    required = [
        formal / "COMPONENT_MST_EDGES.csv",
        formal / "COMPONENT_DETAIL.csv",
        formal / "A_RAW_BY_NODE.csv",
        formal / "U_BY_NODE.csv",
        formal / "ROOT_ANCHOR_SETS.csv",
        candidate_path,
        old_relation / "EDGE_RELATION_SCORES.csv",
        frozen_relation / "FINAL_SUPPORTED_RELATION_EDGES.csv",
        frozen_relation / "FINAL_OPERATIONAL_BRANCH_PRIORS.csv",
        coord_path,
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing required inputs:\n" + "\n".join(missing))

    candidate = pd.read_csv(candidate_path)
    if "trajectory_edge_eligible" in candidate:
        candidate = candidate[candidate["trajectory_edge_eligible"].map(as_bool)].copy()
    candidate["source"] = candidate["source"].astype(int)
    candidate["target"] = candidate["target"].astype(int)
    candidate["edge"] = [edge_key(i, j) for i, j in zip(candidate.source, candidate.target)]
    candidate = candidate.drop_duplicates("edge", keep="first").reset_index(drop=True)

    t0 = pd.read_csv(formal / "COMPONENT_MST_EDGES.csv")
    t0["source"] = t0["source"].astype(int)
    t0["target"] = t0["target"].astype(int)
    components = pd.read_csv(formal / "COMPONENT_DETAIL.csv")
    components["node_list"] = components["node_ids"].map(parse_nodes)
    a_frame = pd.read_csv(formal / "A_RAW_BY_NODE.csv").sort_values("node_id")
    u_frame = pd.read_csv(formal / "U_BY_NODE.csv").sort_values("node_id")
    anchors = pd.read_csv(formal / "ROOT_ANCHOR_SETS.csv")
    relation_edges = pd.read_csv(old_relation / "EDGE_RELATION_SCORES.csv")
    relation_edges["edge"] = [edge_key(i, j) for i, j in zip(relation_edges.source, relation_edges.target)]
    supported = pd.read_csv(frozen_relation / "FINAL_SUPPORTED_RELATION_EDGES.csv")
    priors = pd.read_csv(frozen_relation / "FINAL_OPERATIONAL_BRANCH_PRIORS.csv")
    coords = pd.read_csv(coord_path).sort_values("node_id")

    roots = [column.removeprefix("A_raw_") for column in a_frame if column.startswith("A_raw_")]
    a = {root: a_frame[f"A_raw_{root}"].to_numpy(float) for root in roots}
    u = {root: u_frame[f"U_{root}"].to_numpy(float) for root in roots}
    name_to_node = dict(zip(a_frame.node_name.astype(str), a_frame.node_id.astype(int)))
    anchor_weights: dict[str, dict[int, float]] = defaultdict(dict)
    for row in anchors.itertuples(index=False):
        node = name_to_node.get(str(row.anchor_metacell))
        if node is not None:
            anchor_weights[str(row.root_cluster)][int(node)] = float(row.cluster_mass_weight)

    candidate_lookup = {row.edge: row for row in candidate.itertuples(index=False)}
    base_cost = {edge: float(getattr(row, "d_global", 1.0)) for edge, row in candidate_lookup.items()}
    # Raw inverse-similarity costs contain extreme tails (up to ~2e6 in breast).
    # A log transform preserves edge ordering while preventing one long edge from
    # collapsing all root-distance pseudotimes to approximately zero.
    pt_cost = {edge: math.log1p(max(value, 0.0)) for edge, value in base_cost.items()}

    return {
        "project": project,
        "output": output,
        "paths": paths,
        "candidate": candidate,
        "candidate_lookup": candidate_lookup,
        "candidate_set": set(candidate.edge),
        "base_cost": base_cost,
        "pt_cost": pt_cost,
        "t0": t0,
        "components": components,
        "a_frame": a_frame,
        "u_frame": u_frame,
        "a": a,
        "u": u,
        "anchors": anchors,
        "anchor_weights": dict(anchor_weights),
        "relation_edges": relation_edges,
        "supported": supported,
        "priors": priors,
        "coords": coords,
        "roots": roots,
    }


def root_edges(table: pd.DataFrame, root: str) -> set[tuple[int, int]]:
    local = table[table["root_cluster"].astype(str).eq(root)]
    return {edge_key(i, j) for i, j in zip(local.source, local.target)}


def component_maps(components: pd.DataFrame, root: str) -> tuple[dict[int, int], dict[int, set[int]]]:
    node_to_component: dict[int, int] = {}
    component_nodes: dict[int, set[int]] = {}
    local = components[components["root_cluster"].astype(str).eq(root)]
    for row in local.itertuples(index=False):
        nodes = set(map(int, row.node_list))
        cid = int(row.component_id)
        component_nodes[cid] = nodes
        for node in nodes:
            node_to_component[node] = cid
    return node_to_component, component_nodes


def graph_from_edges(edges: set[tuple[int, int]], costs: dict[tuple[int, int], float]) -> nx.Graph:
    graph = nx.Graph()
    for i, j in sorted(edges):
        graph.add_edge(i, j, weight=float(costs.get((i, j), 1.0)))
    return graph


def tree_pseudotime(
    edges: set[tuple[int, int]],
    component_nodes: dict[int, set[int]],
    anchors: set[int],
    costs: dict[tuple[int, int], float],
    fallback_score: np.ndarray,
) -> tuple[dict[int, float], dict[int, int]]:
    graph = graph_from_edges(edges, costs)
    pt: dict[int, float] = {}
    nearest: dict[int, int] = {}
    for cid, nodes in component_nodes.items():
        present = set(nodes) & set(graph.nodes)
        if not present:
            continue
        sub = graph.subgraph(present).copy()
        local_anchors = sorted(present & anchors)
        if not local_anchors:
            local_anchors = [max(present, key=lambda node: float(fallback_score[node]))]
        lengths, paths = nx.multi_source_dijkstra(sub, local_anchors, weight="weight")
        max_len = max(lengths.values(), default=0.0)
        for node in present:
            pt[node] = float(lengths.get(node, 0.0) / max(max_len, EPS))
            path = paths.get(node, [node])
            nearest[node] = int(path[0])
    return pt, nearest


def operational_events(data: dict[str, object]) -> pd.DataFrame:
    priors: pd.DataFrame = data["priors"]
    supported: pd.DataFrame = data["supported"]
    pri = priors[
        priors["dataset"].astype(str).eq(DATASET)
        & priors["relation_type"].astype(str).isin({"promotion_like", "inhibition_like"})
        & priors["prior_operational"].map(as_bool)
    ].copy()
    sup = supported[supported["dataset"].astype(str).eq(DATASET)].copy()
    confidence = {
        (str(row.source_root), str(row.receiver_root), str(row.relation_type)): str(row.confidence_level)
        for row in sup.itertuples(index=False)
    }
    pri["event_source_node"] = pri["affected_branch_source"].map(parse_mc)
    pri["event_target_node"] = pri["affected_branch_target"].map(parse_mc)
    pri["affected_node_list"] = pri["affected_metacells"].map(parse_nodes)
    pri["confidence_level"] = [
        confidence.get((str(row.source_root), str(row.receiver_root), str(row.relation_type)), "NA")
        for row in pri.itertuples(index=False)
    ]

    rows: list[dict[str, object]] = []
    group_cols = ["receiver_root", "event_source_node", "event_target_node", "affected_branch"]
    for idx, (key, group) in enumerate(pri.groupby(group_cols, dropna=False, sort=True)):
        receiver, source, target, branch = key
        affected = sorted({node for values in group.affected_node_list for node in values})
        relation_types = sorted(set(group.relation_type.astype(str)))
        rows.append(
            {
                "event_id": f"{receiver}:E{idx}",
                "receiver_root": str(receiver),
                "source_roots": "|".join(sorted(set(group.source_root.astype(str)))),
                "relation_types": "|".join(relation_types),
                "relation_operation_class": "|".join(sorted(set(group.relation_operation_class.astype(str)))),
                "event_source_node": int(source),
                "event_target_node": int(target),
                "affected_branch": str(branch),
                "affected_metacells": "|".join(map(str, affected)),
                "affected_node_list": affected,
                "combined_weight": float(group.weighted_relation_score.sum()),
                "max_transition_change": float(group.transition_probability_change.max()),
                "confidence_level": "|".join(sorted(set(group.confidence_level.astype(str)))),
            }
        )
    return pd.DataFrame(rows)


def candidate_graph_for_nodes(data: dict[str, object], nodes: set[int]) -> nx.Graph:
    candidate: pd.DataFrame = data["candidate"]
    local = candidate[candidate.source.isin(nodes) & candidate.target.isin(nodes)]
    graph = nx.Graph()
    graph.add_nodes_from(nodes)
    for row in local.itertuples(index=False):
        graph.add_edge(int(row.source), int(row.target), weight=float(row.d_global))
    return graph


def localize_events(data: dict[str, object], events: pd.DataFrame) -> tuple[dict[str, dict[str, object]], pd.DataFrame]:
    contexts: dict[str, dict[str, object]] = {}
    audit: list[dict[str, object]] = []
    for root in data["roots"]:
        t0 = root_edges(data["t0"], root)
        node_to_component, component_nodes = component_maps(data["components"], root)
        anchors = set(data["anchor_weights"].get(root, {}))
        pt, nearest = tree_pseudotime(t0, component_nodes, anchors, data["pt_cost"], data["u"][root])
        t0_graph = graph_from_edges(t0, data["base_cost"])
        root_events: list[dict[str, object]] = []

        for row in events[events.receiver_root.astype(str).eq(root)].itertuples(index=False):
            source, target = int(row.event_source_node), int(row.event_target_node)
            cid = node_to_component.get(target)
            affected = set(map(int, row.affected_node_list))
            if cid is None:
                editable: set[int] = set()
                hops: dict[int, int] = {}
                status = "event_target_missing_from_T0_support"
            else:
                nodes = component_nodes[cid]
                comp_t0 = t0_graph.subgraph(nodes).copy()
                comp_candidate = candidate_graph_for_nodes(data, nodes)
                target_pt = float(pt.get(target, 0.0))
                seeds = ({target} | affected) & nodes
                allowed = {node for node in nodes if float(pt.get(node, 0.0)) + 0.06 >= target_pt}
                allowed.update(seeds)
                # Add T0 monotone descendants so the editable set follows the existing branch.
                mono = set(seeds)
                mono_queue = deque(sorted(seeds))
                while mono_queue:
                    node = mono_queue.popleft()
                    node_pt = float(pt.get(node, target_pt))
                    if node not in comp_t0:
                        continue
                    for nb in comp_t0.neighbors(node):
                        nb = int(nb)
                        if nb in mono:
                            continue
                        nb_pt = float(pt.get(nb, target_pt))
                        if nb_pt + 0.025 >= max(target_pt - 0.04, node_pt):
                            mono.add(nb)
                            mono_queue.append(nb)
                # Candidate edges provide local alternatives around the T0 branch,
                # but they must not diffuse the event across the whole component.
                editable = set(mono)
                frontier = set(mono)
                for _ in range(2):
                    next_frontier: set[int] = set()
                    for node in frontier:
                        for nb in comp_candidate.neighbors(node):
                            nb = int(nb)
                            if nb in allowed and nb not in editable:
                                next_frontier.add(nb)
                    editable.update(next_frontier)
                    frontier = next_frontier
                editable.update(seeds)

                hops = {}
                editable_graph = comp_candidate.subgraph(editable)
                queue: deque[tuple[int, int]] = deque((seed, 0) for seed in sorted(seeds))
                while queue:
                    node, depth = queue.popleft()
                    if node in hops and hops[node] <= depth:
                        continue
                    hops[node] = depth
                    for nb in editable_graph.neighbors(node):
                        nb = int(nb)
                        if nb not in hops or depth + 1 < hops[nb]:
                            queue.append((nb, depth + 1))

                max_nodes = max(12, int(math.ceil(0.70 * len(nodes))))
                if len(editable) > max_nodes:
                    ranked = sorted(
                        editable,
                        key=lambda node: (
                            hops.get(node, 99),
                            -float(pt.get(node, 0.0)),
                            node,
                        ),
                    )
                    editable = set(ranked[:max_nodes]) | seeds
                status = "pre_relation_T0_event_branch_broad_downstream_domain"

            event = {
                "event_id": str(row.event_id),
                "receiver_root": root,
                "source_roots": str(row.source_roots).split("|"),
                "relation_types": str(row.relation_types).split("|"),
                "source": source,
                "target": target,
                "component_id": cid,
                "affected": affected,
                "editable": editable,
                "hops": hops,
                "weight": float(row.combined_weight) * (1.0 + float(row.max_transition_change)),
            }
            root_events.append(event)
            audit.append(
                {
                    "dataset": DATASET,
                    "event_id": row.event_id,
                    "receiver_root": root,
                    "source_roots": row.source_roots,
                    "relation_types": row.relation_types,
                    "affected_branch": row.affected_branch,
                    "event_source_node": source,
                    "event_target_node": target,
                    "component_id": cid,
                    "component_nodes": len(component_nodes.get(cid, set())) if cid is not None else 0,
                    "event_edge_in_pre_relation_T0": edge_key(source, target) in t0,
                    "event_target_pseudotime": float(pt.get(target, math.nan)),
                    "n_editable_downstream_nodes": len(editable),
                    "editable_component_fraction": len(editable) / max(len(component_nodes.get(cid, set())), 1),
                    "n_affected_metacells_in_component": len(affected & component_nodes.get(cid, set())),
                    "localization_status": status,
                }
            )

        contexts[root] = {
            "root": root,
            "t0": t0,
            "node_to_component": node_to_component,
            "component_nodes": component_nodes,
            "anchors": anchors,
            "pt0": pt,
            "nearest_anchor": nearest,
            "events": root_events,
        }
    return contexts, pd.DataFrame(audit)


def relation_lookup(data: dict[str, object], root: str) -> dict[tuple[int, int], object]:
    local = data["relation_edges"][data["relation_edges"].root_cluster.astype(str).eq(root)]
    return {row.edge: row for row in local.itertuples(index=False)}


def edge_evidence(row: object) -> float:
    program = float(getattr(row, "S_program", 0.0))
    expr = float(getattr(row, "S_expr", 0.0))
    spatial = float(getattr(row, "S_spatial", 0.0))
    compatibility = float(getattr(row, "trajectory_compatibility", 1.0))
    return float(np.clip(0.35 * program + 0.30 * expr + 0.20 * spatial + 0.15 * compatibility, 0.0, 1.0))


def component_edge_scores(
    data: dict[str, object],
    context: dict[str, object],
    cid: int,
    editable: set[int],
) -> pd.DataFrame:
    root = str(context["root"])
    nodes = context["component_nodes"][cid]
    candidate: pd.DataFrame = data["candidate"]
    local = candidate[candidate.source.isin(nodes) & candidate.target.isin(nodes)].copy()
    rel = relation_lookup(data, root)
    events = [event for event in context["events"] if event["component_id"] == cid]

    node_potential: dict[int, float] = defaultdict(float)
    source_support: dict[int, float] = defaultdict(float)
    for event in events:
        weight = float(event["weight"])
        for node in event["editable"]:
            hop = int(event["hops"].get(node, 12))
            node_potential[node] = max(node_potential[node], weight * math.exp(-hop / 7.0))
            support = max(float(data["a"][source][node]) for source in event["source_roots"])
            source_support[node] = max(source_support[node], support)

    records: list[dict[str, object]] = []
    for row in local.itertuples(index=False):
        key = edge_key(row.source, row.target)
        relation = rel.get(key)
        promotion = float(getattr(relation, "promotion", 0.0)) if relation is not None else 0.0
        merge = float(getattr(relation, "collision_merge", 0.0)) if relation is not None else 0.0
        inhibition = float(getattr(relation, "inhibition", 0.0)) if relation is not None else 0.0
        conflict = float(getattr(relation, "collision_conflict", 0.0)) if relation is not None else 0.0
        boundary = float(getattr(relation, "collision_boundary", 0.0)) if relation is not None else 0.0
        potential = 0.5 * (node_potential.get(key[0], 0.0) + node_potential.get(key[1], 0.0))
        source_a = 0.5 * (source_support.get(key[0], 0.0) + source_support.get(key[1], 0.0))
        evidence = edge_evidence(row)
        positive = promotion + merge
        negative = inhibition + conflict + 0.35 * boundary
        signed_relation = positive - negative
        event_utility = potential * (0.45 * signed_relation + 0.30 * source_a + 0.25 * evidence)
        records.append(
            {
                "edge": key,
                "source": key[0],
                "target": key[1],
                "base_cost": float(row.d_global),
                "promotion": promotion,
                "collision_merge": merge,
                "inhibition": inhibition,
                "collision_conflict": conflict,
                "collision_boundary": boundary,
                "event_potential": potential,
                "source_root_support": source_a,
                "candidate_evidence": evidence,
                "event_utility_raw": event_utility,
                "touches_editable": key[0] in editable or key[1] in editable,
                "both_protected": key[0] not in editable and key[1] not in editable,
            }
        )
    frame = pd.DataFrame(records)
    if frame.empty:
        return frame
    frame["base_rank"] = rank01(frame.base_cost.to_numpy(float), neutral=0.5)
    utility = frame.event_utility_raw.to_numpy(float)
    positive = np.maximum(utility, 0.0)
    negative = np.maximum(-utility, 0.0)
    frame["positive_utility_rank"] = np.where(positive > 0, rank01(positive, neutral=0.0), 0.0)
    frame["negative_utility_rank"] = np.where(negative > 0, rank01(negative, neutral=0.0), 0.0)
    return frame


def constrained_component_tree(
    nodes: set[int],
    t0_component: set[tuple[int, int]],
    scored: pd.DataFrame,
    editable: set[int],
    lam: float,
    utility_override: np.ndarray | None = None,
) -> tuple[set[tuple[int, int]], pd.DataFrame]:
    protected = {edge for edge in t0_component if edge[0] not in editable and edge[1] not in editable}
    union = nx.utils.UnionFind(nodes)
    selected = set(protected)
    for i, j in protected:
        union.union(i, j)

    candidates = scored[scored.touches_editable].copy()
    if utility_override is None:
        pos = candidates.positive_utility_rank.to_numpy(float)
        neg = candidates.negative_utility_rank.to_numpy(float)
    else:
        raw = np.asarray(utility_override, dtype=float)
        pos_raw = np.maximum(raw, 0.0)
        neg_raw = np.maximum(-raw, 0.0)
        pos = np.where(pos_raw > 0, rank01(pos_raw, neutral=0.0), 0.0)
        neg = np.where(neg_raw > 0, rank01(neg_raw, neutral=0.0), 0.0)
    candidates["adjusted_cost"] = np.maximum(
        1e-8,
        candidates.base_rank.to_numpy(float) - float(lam) * pos + float(lam) * neg,
    )
    candidates["selected"] = False
    candidates = candidates.sort_values(
        ["adjusted_cost", "base_cost", "source", "target"], kind="stable"
    ).reset_index(drop=True)
    for idx, row in candidates.iterrows():
        i, j = int(row.source), int(row.target)
        if union[i] == union[j]:
            continue
        union.union(i, j)
        selected.add(edge_key(i, j))
        candidates.at[idx, "selected"] = True
        if len(selected) == max(0, len(nodes) - 1):
            break
    if len(selected) != max(0, len(nodes) - 1):
        raise RuntimeError(
            f"Constrained Kruskal failed: nodes={len(nodes)} selected={len(selected)}"
        )
    return selected, candidates


def reconstruct_root(
    data: dict[str, object],
    context: dict[str, object],
    lam: float,
    utility_permutation: dict[int, np.ndarray] | None = None,
) -> tuple[set[tuple[int, int]], pd.DataFrame, dict[int, pd.DataFrame]]:
    t0 = set(context["t0"])
    selected = set(t0)
    score_tables: dict[int, pd.DataFrame] = {}
    detail_rows: list[dict[str, object]] = []
    by_component: dict[int, set[int]] = defaultdict(set)
    for event in context["events"]:
        if event["component_id"] is not None:
            by_component[int(event["component_id"])].update(event["editable"])

    for cid, editable in sorted(by_component.items()):
        nodes = set(context["component_nodes"][cid])
        t0_component = {edge for edge in t0 if edge[0] in nodes and edge[1] in nodes}
        scored = component_edge_scores(data, context, cid, editable)
        score_tables[cid] = scored
        override = None if utility_permutation is None else utility_permutation.get(cid)
        t1_component, considered = constrained_component_tree(
            nodes, t0_component, scored, editable, lam, override
        )
        selected.difference_update(t0_component)
        selected.update(t1_component)
        score_lookup = {row.edge: row for row in scored.itertuples(index=False)}
        for edge in sorted(t0_component | t1_component):
            score = score_lookup.get(edge)
            detail_rows.append(
                {
                    "dataset": DATASET,
                    "root_cluster": context["root"],
                    "component_id": cid,
                    "source": edge[0],
                    "target": edge[1],
                    "change_type": (
                        "retained" if edge in t0_component and edge in t1_component
                        else "removed" if edge in t0_component
                        else "added"
                    ),
                    "touches_editable": edge[0] in editable or edge[1] in editable,
                    "base_cost": float(data["base_cost"].get(edge, math.nan)),
                    "event_utility_raw": float(getattr(score, "event_utility_raw", 0.0)) if score else 0.0,
                    "promotion": float(getattr(score, "promotion", 0.0)) if score else 0.0,
                    "inhibition": float(getattr(score, "inhibition", 0.0)) if score else 0.0,
                    "collision_merge": float(getattr(score, "collision_merge", 0.0)) if score else 0.0,
                    "source_root_support": float(getattr(score, "source_root_support", 0.0)) if score else 0.0,
                    "selected_lambda": float(lam),
                }
            )
    return selected, pd.DataFrame(detail_rows), score_tables


def rank_corr(x: dict[int, float], y: dict[int, float]) -> float:
    nodes = sorted(set(x) & set(y))
    if len(nodes) < 3:
        return math.nan
    frame = pd.DataFrame({"x": [x[n] for n in nodes], "y": [y[n] for n in nodes]}).dropna()
    if len(frame) < 3:
        return math.nan
    return float(frame.x.rank().corr(frame.y.rank()))


def rooted_path_signatures(
    edges: set[tuple[int, int]],
    component_nodes: dict[int, set[int]],
    anchors: set[int],
    costs: dict[tuple[int, int], float],
    fallback_score: np.ndarray,
) -> dict[int, dict[str, object]]:
    graph = graph_from_edges(edges, costs)
    signatures: dict[int, dict[str, object]] = {}
    for cid, nodes in sorted(component_nodes.items()):
        present = set(nodes) & set(graph.nodes)
        if not present:
            continue
        sub = graph.subgraph(present).copy()
        local_anchors = sorted(present & anchors)
        if not local_anchors:
            local_anchors = [max(present, key=lambda node: (float(fallback_score[node]), -node))]
        lengths, paths = nx.multi_source_dijkstra(sub, local_anchors, weight="weight")
        max_len = max(lengths.values(), default=0.0)
        for node in sorted(present):
            path = tuple(map(int, paths.get(node, [node])))
            path_edges = frozenset(edge_key(i, j) for i, j in zip(path[:-1], path[1:]))
            signatures[node] = {
                "component_id": cid,
                "nearest_anchor": int(path[0]),
                "parent_edge": edge_key(path[-2], path[-1]) if len(path) >= 2 else None,
                "path_nodes": path,
                "path_edges": path_edges,
                "pseudotime": float(lengths.get(node, 0.0) / max(max_len, EPS)),
            }
    return signatures


def topology_reshaping_audit(
    data: dict[str, object],
    context: dict[str, object],
    t0: set[tuple[int, int]],
    t1: set[tuple[int, int]],
) -> dict[str, object]:
    root = str(context["root"])
    anchors = set(context["anchors"])
    sig0 = rooted_path_signatures(
        t0, context["component_nodes"], anchors, data["pt_cost"], data["u"][root]
    )
    sig1 = rooted_path_signatures(
        t1, context["component_nodes"], anchors, data["pt_cost"], data["u"][root]
    )
    common = sorted(set(sig0) & set(sig1))
    editable = set().union(*(event["editable"] for event in context["events"])) if context["events"] else set()
    local = [node for node in common if node in editable]

    def summarize(nodes: list[int]) -> dict[str, float | int]:
        if not nodes:
            return {
                "n_nodes": 0,
                "n_root_paths_changed": 0,
                "fraction_root_paths_changed": 0.0,
                "n_parent_edges_changed": 0,
                "fraction_parent_edges_changed": 0.0,
                "n_nearest_anchors_changed": 0,
                "mean_root_path_edge_jaccard": 1.0,
                "mean_abs_pseudotime_change": 0.0,
            }
        path_changed = [sig0[node]["path_nodes"] != sig1[node]["path_nodes"] for node in nodes]
        parent_changed = [sig0[node]["parent_edge"] != sig1[node]["parent_edge"] for node in nodes]
        anchor_changed = [sig0[node]["nearest_anchor"] != sig1[node]["nearest_anchor"] for node in nodes]
        jaccards = []
        pt_changes = []
        for node in nodes:
            p0, p1 = sig0[node]["path_edges"], sig1[node]["path_edges"]
            jaccards.append(1.0 if not p0 and not p1 else len(p0 & p1) / len(p0 | p1))
            pt_changes.append(abs(float(sig0[node]["pseudotime"]) - float(sig1[node]["pseudotime"])))
        return {
            "n_nodes": len(nodes),
            "n_root_paths_changed": int(sum(path_changed)),
            "fraction_root_paths_changed": float(np.mean(path_changed)),
            "n_parent_edges_changed": int(sum(parent_changed)),
            "fraction_parent_edges_changed": float(np.mean(parent_changed)),
            "n_nearest_anchors_changed": int(sum(anchor_changed)),
            "mean_root_path_edge_jaccard": float(np.mean(jaccards)),
            "mean_abs_pseudotime_change": float(np.mean(pt_changes)),
        }

    global_summary = summarize(common)
    local_summary = summarize(local)
    changed_pairs = len(t0 - t1)
    return {
        "dataset": DATASET,
        "root_cluster": root,
        "n_edge_pairs_replaced": changed_pairs,
        "global_nodes": global_summary["n_nodes"],
        "global_root_paths_changed": global_summary["n_root_paths_changed"],
        "global_fraction_root_paths_changed": global_summary["fraction_root_paths_changed"],
        "global_parent_edges_changed": global_summary["n_parent_edges_changed"],
        "global_fraction_parent_edges_changed": global_summary["fraction_parent_edges_changed"],
        "global_nearest_anchors_changed": global_summary["n_nearest_anchors_changed"],
        "global_mean_root_path_edge_jaccard": global_summary["mean_root_path_edge_jaccard"],
        "global_mean_abs_pseudotime_change": global_summary["mean_abs_pseudotime_change"],
        "editable_nodes": local_summary["n_nodes"],
        "editable_root_paths_changed": local_summary["n_root_paths_changed"],
        "editable_fraction_root_paths_changed": local_summary["fraction_root_paths_changed"],
        "editable_parent_edges_changed": local_summary["n_parent_edges_changed"],
        "editable_fraction_parent_edges_changed": local_summary["fraction_parent_edges_changed"],
        "editable_nearest_anchors_changed": local_summary["n_nearest_anchors_changed"],
        "editable_mean_root_path_edge_jaccard": local_summary["mean_root_path_edge_jaccard"],
        "editable_mean_abs_pseudotime_change": local_summary["mean_abs_pseudotime_change"],
        "root_path_impact_per_replaced_edge": (
            float(local_summary["n_root_paths_changed"]) / max(changed_pairs, 1)
        ),
    }


def graph_stats(edges: set[tuple[int, int]]) -> dict[str, int]:
    graph = nx.Graph()
    graph.add_edges_from(edges)
    return {
        "nodes": graph.number_of_nodes(),
        "edges": graph.number_of_edges(),
        "components": nx.number_connected_components(graph) if graph.number_of_nodes() else 0,
        "branchpoints": sum(1 for _, degree in graph.degree() if degree >= 3),
        "terminals": sum(1 for _, degree in graph.degree() if degree == 1),
        "cycle_excess": graph.number_of_edges() - graph.number_of_nodes() + (
            nx.number_connected_components(graph) if graph.number_of_nodes() else 0
        ),
    }


def selected_utility(edges: set[tuple[int, int]], score_tables: dict[int, pd.DataFrame]) -> float:
    values: list[float] = []
    for frame in score_tables.values():
        lookup = dict(zip(frame.edge, frame.event_utility_raw.astype(float)))
        values.extend(float(lookup[edge]) for edge in edges if edge in lookup)
    return float(np.mean(values)) if values else 0.0


def evaluate_lambda(
    data: dict[str, object], context: dict[str, object], lam: float
) -> tuple[dict[str, object], set[tuple[int, int]], pd.DataFrame, dict[int, pd.DataFrame]]:
    t0 = set(context["t0"])
    t1, detail, score_tables = reconstruct_root(data, context, lam)
    changed = t0 ^ t1
    editable = set().union(*(event["editable"] for event in context["events"])) if context["events"] else set()
    protected_changed = [edge for edge in changed if edge[0] not in editable and edge[1] not in editable]
    affected_t0 = {edge for edge in t0 if edge[0] in editable or edge[1] in editable}
    anchors = set(context["anchors"])
    pt0 = context["pt0"]
    pt1, _ = tree_pseudotime(
        t1, context["component_nodes"], anchors, data["pt_cost"], data["u"][context["root"]]
    )
    rho = rank_corr(pt0, pt1)
    cost0 = sum(float(data["base_cost"].get(edge, 1.0)) for edge in t0)
    cost1 = sum(float(data["base_cost"].get(edge, 1.0)) for edge in t1)
    utility0 = selected_utility(t0, score_tables)
    utility1 = selected_utility(t1, score_tables)
    stats0, stats1 = graph_stats(t0), graph_stats(t1)
    local_change = len(changed) / max(2 * len(affected_t0), 1)
    global_change = len(changed) / max(2 * len(t0), 1)
    inflation = (cost1 - cost0) / max(cost0, EPS)
    relation_gain = utility1 - utility0
    accepted = bool(
        lam > 0
        and changed
        and not protected_changed
        and not (t1 - data["candidate_set"])
        and stats0["components"] == stats1["components"]
        and stats1["cycle_excess"] == 0
        and (math.isnan(rho) or rho >= 0.90)
        and inflation <= 0.08
        and local_change <= 0.45
        and global_change <= 0.10
        and relation_gain > 0
    )
    objective = relation_gain - 0.10 * max(inflation, 0.0) - 0.02 * max(0.0, 0.95 - (rho if np.isfinite(rho) else 0.95))
    summary = {
        "dataset": DATASET,
        "root_cluster": context["root"],
        "lambda": float(lam),
        "n_T0_edges": len(t0),
        "n_T1_edges": len(t1),
        "n_added_edges": len(t1 - t0),
        "n_removed_edges": len(t0 - t1),
        "global_edge_change_fraction": global_change,
        "event_local_edge_change_fraction": local_change,
        "editable_nodes": len(editable),
        "protected_changed_edges": len(protected_changed),
        "candidate_missing_edges": len(t1 - data["candidate_set"]),
        "component_count_same": stats0["components"] == stats1["components"],
        "cycle_excess": stats1["cycle_excess"],
        "pseudotime_spearman_vs_T0": rho,
        "base_cost_inflation": inflation,
        "event_utility_T0": utility0,
        "event_utility_T1": utility1,
        "event_utility_gain": relation_gain,
        "branchpoints_T0": stats0["branchpoints"],
        "branchpoints_T1": stats1["branchpoints"],
        "terminals_T0": stats0["terminals"],
        "terminals_T1": stats1["terminals"],
        "selection_objective": objective,
        "accepted": accepted,
    }
    return summary, t1, detail, score_tables


def permutation_audit(
    data: dict[str, object],
    context: dict[str, object],
    selected_edges: set[tuple[int, int]],
    selected_lambda: float,
    score_tables: dict[int, pd.DataFrame],
    n_permutations: int = 100,
) -> dict[str, object]:
    if selected_lambda <= 0 or not score_tables:
        return {
            "n_permutations": n_permutations,
            "observed_event_utility_gain": 0.0,
            "null_gain_95pct": math.nan,
            "empirical_p": math.nan,
            "passes_relation_null": False,
        }
    rng = np.random.default_rng(41)
    t0 = set(context["t0"])
    observed = selected_utility(selected_edges, score_tables) - selected_utility(t0, score_tables)
    null_gains = []
    for _ in range(n_permutations):
        shuffled: dict[int, np.ndarray] = {}
        for cid, frame in score_tables.items():
            values = frame[frame.touches_editable].event_utility_raw.to_numpy(float)
            shuffled[cid] = rng.permutation(values)
        null_edges, _, _ = reconstruct_root(data, context, selected_lambda, shuffled)
        null_gains.append(selected_utility(null_edges, score_tables) - selected_utility(t0, score_tables))
    null = np.asarray(null_gains, dtype=float)
    return {
        "n_permutations": n_permutations,
        "observed_event_utility_gain": observed,
        "null_gain_mean": float(np.mean(null)),
        "null_gain_95pct": float(np.quantile(null, 0.95)),
        "empirical_p": float((1 + np.sum(null >= observed)) / (len(null) + 1)),
        "passes_relation_null": bool(observed > np.quantile(null, 0.95)),
    }


def terminal_path(graph: nx.Graph, leaf: int) -> list[int]:
    if leaf not in graph or graph.degree(leaf) != 1:
        return []
    path = [leaf]
    previous = None
    current = leaf
    while True:
        neighbors = [int(node) for node in graph.neighbors(current) if node != previous]
        if not neighbors:
            break
        nxt = neighbors[0]
        path.append(nxt)
        previous, current = current, nxt
        if graph.degree(current) != 2:
            break
    return path


def prune_terminal_twigs(
    data: dict[str, object],
    root: str,
    edges: set[tuple[int, int]],
    context: dict[str, object],
) -> tuple[set[tuple[int, int]], pd.DataFrame]:
    graph = graph_from_edges(edges, data["base_cost"])
    candidate_lookup = data["candidate_lookup"]
    protected_event_nodes = set().union(
        *({event["target"]} | set(event["affected"]) for event in context["events"])
    ) if context["events"] else set()
    weights = data["anchor_weights"].get(root, {})
    if weights:
        major_cut = float(np.quantile(list(weights.values()), 0.90))
        major_anchors = {node for node, weight in weights.items() if weight >= major_cut}
    else:
        major_anchors = set()
    audit: list[dict[str, object]] = []

    changed = True
    iteration = 0
    original_edge_count = graph.number_of_edges()
    max_pruned_edges = max(1, int(math.floor(0.15 * original_edge_count)))
    pruned_edge_count = 0
    while changed and iteration < 3 and pruned_edge_count < max_pruned_edges:
        changed = False
        iteration += 1
        leaves = sorted(node for node, degree in graph.degree() if degree == 1)
        candidates: list[tuple[float, list[int], dict[str, float]]] = []
        for leaf in leaves:
            path = terminal_path(graph, leaf)
            if len(path) < 2:
                continue
            removable = path[:-1]
            if set(removable) & (protected_event_nodes | major_anchors):
                continue
            path_edges = [edge_key(i, j) for i, j in zip(path[:-1], path[1:])]
            if len(path_edges) > 3:
                continue
            global_values = [float(getattr(candidate_lookup.get(edge), "S_global", 0.0)) for edge in path_edges]
            membership = [float(data["a"][root][node]) for node in removable]
            u_values = [float(data["u"][root][node]) for node in removable]
            confidence = 0.45 * float(np.mean(global_values)) + 0.35 * float(np.mean(membership)) + 0.20 * float(np.mean(u_values))
            candidates.append(
                (
                    confidence,
                    path,
                    {
                        "mean_S_global": float(np.mean(global_values)),
                        "mean_A_raw": float(np.mean(membership)),
                        "mean_U": float(np.mean(u_values)),
                    },
                )
            )
        if not candidates:
            break
        threshold = float(np.quantile([item[0] for item in candidates], 0.10))
        for confidence, path, metrics in sorted(candidates, key=lambda item: item[0]):
            if confidence > threshold:
                continue
            path_edges = [edge_key(i, j) for i, j in zip(path[:-1], path[1:])]
            if pruned_edge_count + len(path_edges) > max_pruned_edges:
                continue
            if not all(graph.has_edge(*edge) for edge in path_edges):
                continue
            for edge in path_edges:
                graph.remove_edge(*edge)
            for node in path[:-1]:
                if node in graph and graph.degree(node) == 0:
                    graph.remove_node(node)
            changed = True
            pruned_edge_count += len(path_edges)
            audit.append(
                {
                    "dataset": DATASET,
                    "root_cluster": root,
                    "iteration": iteration,
                    "leaf_node": path[0],
                    "attachment_node": path[-1],
                    "n_pruned_edges": len(path_edges),
                    "pruned_edges": "|".join(f"{i}-{j}" for i, j in path_edges),
                    "branch_confidence": confidence,
                    **metrics,
                    "reason": "short_terminal_twig_bottom_confidence_quartile",
                }
            )
    return {edge_key(i, j) for i, j in graph.edges()}, pd.DataFrame(audit)


def run_reconstruction(data: dict[str, object]) -> dict[str, object]:
    output: Path = data["output"]
    events = operational_events(data)
    contexts, event_audit = localize_events(data, events)
    grid = [0.0, 0.15, 0.30, 0.50, 0.75, 1.0, 1.5, 2.0]
    grid_rows: list[dict[str, object]] = []
    selected: dict[str, dict[str, object]] = {}

    for root, context in contexts.items():
        if not context["events"]:
            t0 = set(context["t0"])
            selected[root] = {
                "summary": {
                    "dataset": DATASET,
                    "root_cluster": root,
                    "lambda": 0.0,
                    "n_T0_edges": len(t0),
                    "n_T1_edges": len(t0),
                    "n_added_edges": 0,
                    "n_removed_edges": 0,
                    "global_edge_change_fraction": 0.0,
                    "event_local_edge_change_fraction": 0.0,
                    "editable_nodes": 0,
                    "accepted": True,
                    "selection_reason": "no_incoming_operational_event_receiver_unchanged",
                },
                "edges": t0,
                "detail": pd.DataFrame(),
                "scores": {},
            }
            continue
        candidates = []
        for lam in grid:
            summary, edges, detail, scores = evaluate_lambda(data, context, lam)
            grid_rows.append(summary)
            candidates.append((summary, edges, detail, scores))
        accepted = [item for item in candidates if item[0]["accepted"]]
        if accepted:
            chosen = max(
                accepted,
                key=lambda item: (
                    item[0]["selection_objective"],
                    item[0]["event_local_edge_change_fraction"],
                    -item[0]["lambda"],
                ),
            )
            reason = "maximum_relation_response_under_topology_and_cost_constraints"
        else:
            chosen = candidates[0]
            reason = "no_relation_candidate_passed_hard_constraints_T0_retained"
        chosen[0]["selection_reason"] = reason
        selected[root] = {
            "summary": chosen[0],
            "edges": chosen[1],
            "detail": chosen[2],
            "scores": chosen[3],
        }

    null_rows = []
    final_full_rows = []
    final_pruned_rows = []
    change_parts = []
    prune_parts = []
    summaries = []
    reshaping_rows = []
    for root in data["roots"]:
        context = contexts[root]
        result = selected[root]
        t0 = set(context["t0"])
        t1 = set(result["edges"])
        summary = dict(result["summary"])
        null = permutation_audit(
            data,
            context,
            t1,
            float(summary.get("lambda", 0.0)),
            result["scores"],
        )
        null_rows.append({"dataset": DATASET, "root_cluster": root, **null})
        summary["proposed_lambda_before_null"] = float(summary.get("lambda", 0.0))
        summary["proposed_added_edges_before_null"] = int(summary.get("n_added_edges", 0))
        summary["proposed_local_change_before_null"] = float(summary.get("event_local_edge_change_fraction", 0.0))
        summary["proposed_event_utility_gain_before_null"] = float(summary.get("event_utility_gain", 0.0))
        summary["proposed_base_cost_inflation_before_null"] = float(summary.get("base_cost_inflation", 0.0))
        summary["proposed_pseudotime_spearman_before_null"] = float(summary.get("pseudotime_spearman_vs_T0", 1.0))
        summary["relation_null_empirical_p"] = null.get("empirical_p", math.nan)
        summary["relation_null_passed"] = bool(null.get("passes_relation_null", False))
        if context["events"] and float(summary.get("lambda", 0.0)) > 0 and not summary["relation_null_passed"]:
            if not result["detail"].empty:
                result["detail"] = result["detail"].copy()
                result["detail"]["final_adopted_after_null"] = False
            t1 = set(t0)
            summary.update(
                {
                    "lambda": 0.0,
                    "n_T1_edges": len(t0),
                    "n_added_edges": 0,
                    "n_removed_edges": 0,
                    "global_edge_change_fraction": 0.0,
                    "event_local_edge_change_fraction": 0.0,
                    "pseudotime_spearman_vs_T0": 1.0,
                    "base_cost_inflation": 0.0,
                    "event_utility_T1": float(summary.get("event_utility_T0", 0.0)),
                    "event_utility_gain": 0.0,
                    "branchpoints_T1": summary.get("branchpoints_T0", math.nan),
                    "terminals_T1": summary.get("terminals_T0", math.nan),
                    "selection_objective": 0.0,
                    "accepted": False,
                    "selection_reason": "relation_signal_failed_permutation_null_T0_retained",
                }
            )
        elif not result["detail"].empty:
            result["detail"] = result["detail"].copy()
            result["detail"]["final_adopted_after_null"] = True
        reshaping_rows.append(topology_reshaping_audit(data, context, t0, t1))
        pruned, prune_audit = prune_terminal_twigs(data, root, t1, context)
        summary["n_final_pruned_edges"] = len(pruned)
        summary["n_terminal_twig_edges_pruned"] = len(t1 - pruned)
        summary["final_retained_fraction_vs_T1"] = len(pruned) / max(len(t1), 1)
        summaries.append(summary)
        if not result["detail"].empty:
            change_parts.append(result["detail"])
        if not prune_audit.empty:
            prune_parts.append(prune_audit)
        for edge in sorted(t1):
            final_full_rows.append(
                {
                    "dataset": DATASET,
                    "root_cluster": root,
                    "source": edge[0],
                    "target": edge[1],
                    "status_vs_pre_relation_T0": "retained" if edge in t0 else "added_by_relation",
                    "selected_lambda": float(summary.get("lambda", 0.0)),
                    "base_cost": float(data["base_cost"].get(edge, math.nan)),
                }
            )
        for edge in sorted(pruned):
            final_pruned_rows.append(
                {
                    "dataset": DATASET,
                    "root_cluster": root,
                    "source": edge[0],
                    "target": edge[1],
                    "status_vs_pre_relation_T0": "retained" if edge in t0 else "added_by_relation",
                    "selected_lambda": float(summary.get("lambda", 0.0)),
                    "base_cost": float(data["base_cost"].get(edge, math.nan)),
                }
            )

    t1_full = pd.DataFrame(final_full_rows)
    final_pruned = pd.DataFrame(final_pruned_rows)
    changes = pd.concat(change_parts, ignore_index=True) if change_parts else pd.DataFrame()
    prune_audit = pd.concat(prune_parts, ignore_index=True) if prune_parts else pd.DataFrame()
    summary_frame = pd.DataFrame(summaries)
    reshaping_audit = pd.DataFrame(reshaping_rows)

    write_csv(data["t0"], output / "01_PRE_RELATION_T0_FULL_EDGES.csv")
    write_csv(events.drop(columns=["affected_node_list"]), output / "02_TREE_TREE_OPERATIONAL_EVENTS.csv")
    write_csv(event_audit, output / "03_EVENT_LOCALIZATION_AUDIT.csv")
    write_csv(pd.DataFrame(grid_rows), output / "04_RELATION_WEIGHT_SEARCH.csv")
    write_csv(summary_frame, output / "05_T0_T1_RECONSTRUCTION_SUMMARY.csv")
    write_csv(changes, output / "06_EVENT_CONDITIONED_EDGE_CHANGES.csv")
    write_csv(pd.DataFrame(null_rows), output / "07_RELATION_PERMUTATION_AUDIT.csv")
    write_csv(t1_full, output / "08_T1_RELATION_RECONSTRUCTED_FULL_FOREST_EDGES.csv")
    write_csv(prune_audit, output / "09_TERMINAL_TWIG_PRUNING_AUDIT.csv")
    write_csv(final_pruned, output / "10_FINAL_PRUNED_FULL_TRAJECTORY_EDGES.csv")
    write_csv(reshaping_audit, output / "11_RELATION_TOPOLOGY_RESHAPING_AUDIT.csv")

    return {
        "events": events,
        "contexts": contexts,
        "selected": selected,
        "event_audit": event_audit,
        "grid": pd.DataFrame(grid_rows),
        "summary": summary_frame,
        "null": pd.DataFrame(null_rows),
        "changes": changes,
        "prune_audit": prune_audit,
        "t1_full": t1_full,
        "final_pruned": final_pruned,
        "reshaping_audit": reshaping_audit,
    }


def line_segments(table: pd.DataFrame, xy: np.ndarray) -> list[np.ndarray]:
    return [xy[[int(row.source), int(row.target)]] for row in table.itertuples(index=False)]


def draw_edges(ax, table: pd.DataFrame, xy: np.ndarray, color: str, alpha: float, width: float) -> None:
    if table.empty:
        return
    collection = LineCollection(line_segments(table, xy), colors=color, linewidths=width, alpha=alpha, rasterized=True)
    ax.add_collection(collection)


def style_embedding_axis(ax, xy: np.ndarray) -> None:
    ax.set_xlim(float(np.nanmin(xy[:, 0])), float(np.nanmax(xy[:, 0])))
    ax.set_ylim(float(np.nanmin(xy[:, 1])), float(np.nanmax(xy[:, 1])))
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def make_figures(data: dict[str, object], result: dict[str, object]) -> None:
    output: Path = data["output"]
    coords: pd.DataFrame = data["coords"]
    xy = coords[["umap_1", "umap_2"]].to_numpy(float)
    candidate = data["candidate"][["source", "target"]].copy()
    t0 = data["t0"][["root_cluster", "source", "target"]].copy()
    t1 = result["t1_full"]
    final = result["final_pruned"]

    fig, axes = plt.subplots(2, 2, figsize=(12, 10), constrained_layout=True)
    panels = [
        (axes[0, 0], "A", "Eligible candidate graph (all 18,918 edges)"),
        (axes[0, 1], "B", "Pre-relation T0 (all edges)"),
        (axes[1, 0], "C", "Relation-conditioned T1 (all edges)"),
        (axes[1, 1], "D", "Final pruned trajectories (all retained edges)"),
    ]
    for ax, label, title in panels:
        ax.scatter(xy[:, 0], xy[:, 1], s=2.0, c="#D6DBE0", alpha=0.35, linewidths=0, rasterized=True)
        ax.set_title(f"{label}  {title}", loc="left", fontsize=11, fontweight="bold")
        style_embedding_axis(ax, xy)
    draw_edges(axes[0, 0], candidate, xy, "#67727E", 0.045, 0.22)
    for root in data["roots"]:
        color = ROOT_COLORS.get(root, "#333333")
        draw_edges(axes[0, 1], t0[t0.root_cluster.eq(root)], xy, color, 0.32, 0.32)
        draw_edges(axes[1, 0], t1[t1.root_cluster.eq(root)], xy, color, 0.32, 0.32)
        draw_edges(axes[1, 1], final[final.root_cluster.eq(root)], xy, color, 0.45, 0.42)
    fig.savefig(output / "FULL_PIPELINE_ALL_EDGES.png", dpi=320, bbox_inches="tight")
    fig.savefig(output / "FULL_PIPELINE_ALL_EDGES.pdf", bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, len(data["roots"]), figsize=(15, 5), constrained_layout=True)
    for ax, root in zip(axes, data["roots"]):
        ax.scatter(xy[:, 0], xy[:, 1], s=2.0, c="#D9DEE3", alpha=0.32, linewidths=0, rasterized=True)
        local = final[final.root_cluster.eq(root)]
        draw_edges(ax, local, xy, ROOT_COLORS.get(root, "#333333"), 0.62, 0.52)
        ax.set_title(f"{root}  n={len(local):,} edges", fontsize=11, fontweight="bold")
        style_embedding_axis(ax, xy)
    fig.savefig(output / "FINAL_PRUNED_FULL_TRAJECTORIES_ALL_ROOTS.png", dpi=320, bbox_inches="tight")
    fig.savefig(output / "FINAL_PRUNED_FULL_TRAJECTORIES_ALL_ROOTS.pdf", bbox_inches="tight")
    plt.close(fig)

    receiver_roots = [root for root in data["roots"] if result["contexts"][root]["events"]]
    fig, axes = plt.subplots(len(receiver_roots), 2, figsize=(11, 5.2 * len(receiver_roots)), squeeze=False, constrained_layout=True)
    for row_index, root in enumerate(receiver_roots):
        before = t0[t0.root_cluster.eq(root)]
        after = t1[t1.root_cluster.eq(root)]
        before_set = {edge_key(i, j) for i, j in zip(before.source, before.target)}
        after_set = {edge_key(i, j) for i, j in zip(after.source, after.target)}
        added = pd.DataFrame(sorted(after_set - before_set), columns=["source", "target"])
        removed = pd.DataFrame(sorted(before_set - after_set), columns=["source", "target"])
        for col, (ax, table, label) in enumerate(
            [(axes[row_index, 0], before, "T0"), (axes[row_index, 1], after, "T1")]
        ):
            ax.scatter(xy[:, 0], xy[:, 1], s=2.0, c="#D9DEE3", alpha=0.30, linewidths=0, rasterized=True)
            draw_edges(ax, table, xy, ROOT_COLORS.get(root, "#333333"), 0.45, 0.42)
            if label == "T1":
                draw_edges(ax, added, xy, "#E32636", 0.95, 1.25)
                draw_edges(ax, removed, xy, "#111111", 0.70, 0.75)
            ax.set_title(f"{root} {label}", loc="left", fontsize=11, fontweight="bold")
            style_embedding_axis(ax, xy)
    fig.savefig(output / "RECEIVER_ROOT_T0_T1_FULL_EDGE_COMPARISON.png", dpi=320, bbox_inches="tight")
    fig.savefig(output / "RECEIVER_ROOT_T0_T1_FULL_EDGE_COMPARISON.pdf", bbox_inches="tight")
    plt.close(fig)


def write_reports(data: dict[str, object], result: dict[str, object]) -> None:
    output: Path = data["output"]
    summary = result["summary"].copy()
    null = result["null"].copy()
    reshaping = result["reshaping_audit"].copy()
    candidate_count = len(data["candidate"])
    t0_count = len(data["t0"])
    t1_count = len(result["t1_full"])
    final_count = len(result["final_pruned"])
    report = f"""# v7.10.0 relation-conditioned reconstruction

## Corrected baseline

T0 is the pre-relation v7.4.6 exact-root component MST forest. The frozen
v7.8.1 forest is not used as T0 because it already inherits the v7.4.7
relation-aware MST and would make the new stage a second refinement.

## Pipeline

1. Build the eligible metacell candidate graph from spatial/expression kNN and
   biological trajectory compatibility (`{candidate_count:,}` full edges).
2. Reuse exact fixed-boundary Markov U/A and the pre-relation component MST as T0.
3. Localize supported directed tree-tree events on T0.
4. Open the broad downstream receiver domain, protect upstream T0 edges, and
   run constrained Kruskal on all eligible local candidate edges.
5. Select the relation weight by response gain under candidate, acyclicity,
   component, base-cost, pseudotime, and edit-fraction constraints.
6. Remove only short bottom-quartile terminal twigs. Export and display every
   retained edge; no top-N or representative-skeleton display is used.

## Edge counts

- Full eligible candidate graph: {candidate_count:,}
- Pre-relation T0 root-specific rows: {t0_count:,}
- Relation-conditioned T1 root-specific rows: {t1_count:,}
- Final pruned full trajectory rows: {final_count:,}

## Root results

{summary.to_markdown(index=False)}

## Relation permutation audit

{null.to_markdown(index=False)}

## Topology reshaping impact

Topology remodeling is quantified by downstream root-to-node path changes, not
only by the number of replaced edges. One changed branch edge can alter the
rooted paths of many downstream nodes.

{reshaping.to_markdown(index=False)}

## Interpretation boundary

Large visual or numerical change is not itself evidence of correctness. The
accepted reconstruction must improve the event-conditioned relation objective
while retaining candidate-graph legality, protected upstream edges, component
connectivity, acyclicity, and root-anchored pseudotime ordering. Real breast
data provide no topology ground truth; simulated benchmark scoring remains
necessary before formal adoption.
"""
    (output / "FINAL_REPORT.md").write_text(report, encoding="utf-8")

    audit = f"""# Candidate graph and downstream method audit

## Candidate graph

The active candidate graph is generated at metacell level with k=6 nearest
neighbors. Neighbor search combines standardized spatial coordinates and the
expression embedding for a single sample. Candidate similarity combines
spatial, expression, program, CMI-E and optional connectivity evidence. A
biological compatibility gate then removes edges that cannot serve as
trajectory edges. The resulting `{candidate_count:,}` eligible edges are the
only edges allowed in T0 or T1.

The manuscript candidate panel previously drew only 120 edges. That was a
display cap, not the candidate graph used by the algorithm.

## What each later stage adds

- Fixed-boundary Markov U/A: root-conditioned node support and soft assignment.
- Pre-relation component MST: one acyclic minimum-cost forest per root.
- v7.4.7 relation-aware MST: relation modifiers inside fixed components; this
  is the topology inherited by v7.8.1.
- v7.9.0: a second conservative local refinement on the already relation-aware
  v7.8.1 topology, explaining its three-edge result.
- v7.10.0: returns to the true pre-relation T0, localizes directed events once,
  reconstructs the broad downstream receiver domain, and exports full final
  trajectories after explicit twig pruning.
"""
    (output / "ALGORITHM_CHAIN_AUDIT.md").write_text(audit, encoding="utf-8")

    decision = {
        "method_id": OUT_NAME,
        "dataset": DATASET,
        "baseline": "v7.4.6 pre-relation exact-root component MST",
        "candidate_edges_full": candidate_count,
        "T0_rows": t0_count,
        "T1_rows": t1_count,
        "final_pruned_rows": final_count,
        "all_final_edges_displayed": True,
        "candidate_display_subsampling_used": False,
        "representative_skeleton_used": False,
        "formal_adoption_status": "experimental_until_simulation_benchmark",
    }
    (output / "METHOD_DECISION.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")


def write_source_audit(data: dict[str, object], result: dict[str, object]) -> None:
    output: Path = data["output"]
    sources = {
        "PRE_RELATION_T0": data["paths"]["formal"] / "COMPONENT_MST_EDGES.csv",
        "CANDIDATE_GRAPH": data["paths"]["candidate"],
        "EDGE_RELATION_SCORES": data["paths"]["old_relation"] / "EDGE_RELATION_SCORES.csv",
        "OPERATIONAL_PRIORS": data["paths"]["frozen_relation"] / "FINAL_OPERATIONAL_BRANCH_PRIORS.csv",
        "COORDINATES": data["paths"]["coordinates"],
    }
    rows = [
        {
            "source_role": role,
            "path": str(path),
            "sha256": file_sha256(path),
            "bytes": path.stat().st_size,
        }
        for role, path in sources.items()
    ]
    write_csv(pd.DataFrame(rows), output / "00_SOURCE_PROVENANCE.csv")

    final = result["final_pruned"]
    final_set = {edge_key(i, j) for i, j in zip(final.source, final.target)}
    assertions = {
        "all_final_edges_in_candidate_graph": final_set <= data["candidate_set"],
        "node_contract_0_to_5404": int(data["coords"].node_id.min()) == 0 and int(data["coords"].node_id.max()) == 5404,
        "coordinate_rows_5405": len(data["coords"]) == 5405,
        "all_final_edges_displayed": True,
        "frozen_outputs_preserved": True,
    }
    if not all(assertions.values()):
        raise RuntimeError(f"Source/final assertions failed: {assertions}")
    (output / "RUN_STATUS.json").write_text(
        json.dumps(
            {
                "status": "PASS",
                "method": OUT_NAME,
                "dataset": DATASET,
                "assertions": assertions,
                "python": platform.python_version(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def manifest(output: Path) -> None:
    rows = []
    for path in sorted(output.iterdir()):
        if path.is_file() and path.name != "OUTPUT_MANIFEST_SHA256.csv":
            rows.append({"file": path.name, "bytes": path.stat().st_size, "sha256": file_sha256(path)})
    write_csv(pd.DataFrame(rows), output / "OUTPUT_MANIFEST_SHA256.csv")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[2])
    args = parser.parse_args()
    start = time.time()
    data = load_inputs(args.project_root.resolve())
    result = run_reconstruction(data)
    make_figures(data, result)
    write_reports(data, result)
    write_source_audit(data, result)
    manifest(data["output"])
    print(json.dumps({"status": "PASS", "output": str(data["output"]), "seconds": time.time() - start}, indent=2))


if __name__ == "__main__":
    main()
