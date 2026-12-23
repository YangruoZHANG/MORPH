#!/usr/bin/env python
"""v7.9.0 relation-refined tree candidate experiment.

This runner asks a deliberately narrow question: can frozen cross-tree
relations modify receiver-root internal MST topology without changing roots,
membership, candidate graph, or components?  It performs one non-iterative
A0 -> relation-cost -> T1 pass and writes an audit bundle.  It never overwrites
the frozen A0 or v7.8.1 relation-layer outputs.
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

import networkx as nx
import numpy as np
import pandas as pd


TOL = 1e-12


def canonical_hash(value: object) -> str:
    payload = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def edge_key(i: object, j: object) -> tuple[int, int]:
    a, b = int(i), int(j)
    return (a, b) if a < b else (b, a)


def edge_set(frame: pd.DataFrame) -> set[tuple[int, int]]:
    if frame.empty:
        return set()
    return {edge_key(i, j) for i, j in zip(frame["source"], frame["target"])}


def parse_nodes(value: object) -> list[int]:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return []
    nodes: list[int] = []
    for token in str(value).replace(",", "|").split("|"):
        token = token.strip()
        if not token:
            continue
        if token.startswith("MC"):
            token = token[2:]
        try:
            nodes.append(int(token))
        except ValueError:
            continue
    return nodes


def parse_branch(value: object) -> tuple[int | None, int | None]:
    text = str(value or "")
    if "->" not in text:
        return None, None
    left, right = text.split("->", 1)
    src = parse_nodes(left)
    dst = parse_nodes(right)
    return (src[0] if src else None, dst[0] if dst else None)


def as_bool(value: object) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes"}


def load_config(project: Path, output: Path) -> tuple[dict, str, Path]:
    path = project / "algorithm" / "experimental" / "v7_9_0_relation_refined_tree_config.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    digest = canonical_hash(config)
    output.mkdir(parents=True, exist_ok=True)
    lock = output / "V790_CONFIG_LOCK.json"
    if lock.exists():
        old = json.loads(lock.read_text(encoding="utf-8"))
        if old.get("config_sha256") != digest:
            raise RuntimeError("Existing v7.9.0 output has a different config lock")
    else:
        lock.write_text(
            json.dumps(
                {
                    "locked_before_results": True,
                    "config_sha256": digest,
                    "config": config,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
    return config, digest, path


def stable_tiebreak(i: int, j: int, epsilon: float) -> float:
    payload = f"{min(i, j)}:{max(i, j)}".encode("utf-8")
    raw = int(hashlib.sha256(payload).hexdigest()[:12], 16)
    return (raw % 1_000_000) * epsilon


def component_table(path: Path) -> pd.DataFrame:
    comp = pd.read_csv(path).copy()
    comp["node_list"] = comp["node_ids"].map(parse_nodes)
    return comp


def candidate_edges(path: Path) -> pd.DataFrame:
    edges = pd.read_csv(path).copy()
    if "trajectory_edge_eligible" in edges:
        edges = edges.loc[edges["trajectory_edge_eligible"].map(as_bool)].copy()
    edges["source"] = edges["source"].astype(int)
    edges["target"] = edges["target"].astype(int)
    edges["edge_u"] = np.minimum(edges["source"], edges["target"])
    edges["edge_v"] = np.maximum(edges["source"], edges["target"])
    edges["edge_key"] = list(zip(edges["edge_u"], edges["edge_v"]))
    edges = edges.sort_values(["edge_u", "edge_v"], kind="stable").reset_index(drop=True)
    return edges


def build_a0_graph(a0_edges: set[tuple[int, int]]) -> nx.Graph:
    graph = nx.Graph()
    graph.add_edges_from(a0_edges)
    return graph


def relation_potential(
    a0_graph: nx.Graph,
    priors: pd.DataFrame,
    config: dict,
    random_nodes: list[int] | None = None,
) -> tuple[dict[int, float], list[dict[str, object]]]:
    cost = config["cost_model"]
    radius = int(cost["local_hop_radius"])
    tau = float(cost["local_decay_tau"])
    potential: dict[int, float] = defaultdict(float)
    seed_audit: list[dict[str, object]] = []
    rng_nodes = list(random_nodes or [])
    rng_pos = 0
    for prior in priors.itertuples(index=False):
        strength = float(prior.weighted_relation_score) * (
            1.0 + float(getattr(prior, "transition_probability_change", 0.0) or 0.0)
        )
        branch_source, branch_target = parse_branch(getattr(prior, "affected_branch", ""))
        affected = parse_nodes(getattr(prior, "affected_metacells", ""))
        if random_nodes is not None:
            n = max(1, len(set(affected)) + int(branch_source is not None) + int(branch_target is not None))
            replacement = rng_nodes[rng_pos : rng_pos + n]
            rng_pos += n
            affected = replacement[: max(1, len(set(affected)))]
            branch_source = replacement[-2] if n >= 2 else None
            branch_target = replacement[-1] if n >= 1 else None
        seeds: dict[int, float] = {}
        for node in affected:
            seeds[int(node)] = max(seeds.get(int(node), 0.0), float(cost["affected_node_seed_weight"]))
        if branch_target is not None:
            seeds[int(branch_target)] = max(
                seeds.get(int(branch_target), 0.0), float(cost["branch_target_seed_weight"])
            )
        if branch_source is not None:
            seeds[int(branch_source)] = max(
                seeds.get(int(branch_source), 0.0), float(cost["branch_source_seed_weight"])
            )
        queue: deque[tuple[int, int, float]] = deque()
        seen: dict[int, float] = {}
        for node, weight in seeds.items():
            if node in a0_graph:
                queue.append((node, 0, weight))
        while queue:
            node, depth, seed_weight = queue.popleft()
            contribution = strength * seed_weight * math.exp(-depth / tau)
            if contribution <= seen.get(node, -1.0):
                continue
            seen[node] = contribution
            if depth >= radius:
                continue
            for nb in a0_graph.neighbors(node):
                queue.append((int(nb), depth + 1, seed_weight))
        for node, value in seen.items():
            potential[node] = max(potential[node], value)
        seed_audit.append(
            {
                "dataset": getattr(prior, "dataset"),
                "source_root": getattr(prior, "source_root"),
                "receiver_root": getattr(prior, "receiver_root"),
                "weighted_relation_score": float(prior.weighted_relation_score),
                "affected_branch": getattr(prior, "affected_branch"),
                "affected_metacells": getattr(prior, "affected_metacells"),
                "n_seed_nodes": len(seeds),
                "n_nodes_with_local_potential": len(seen),
                "randomized_null": random_nodes is not None,
            }
        )
    return dict(potential), seed_audit


def adjusted_costs(
    edges: pd.DataFrame,
    a0_edges: set[tuple[int, int]],
    potential: dict[int, float],
    config: dict,
    lam: float,
) -> dict[tuple[int, int], tuple[float, float, float, float]]:
    cost = config["cost_model"]
    out: dict[tuple[int, int], tuple[float, float, float, float]] = {}
    program_floor = float(cost["program_score_floor"])
    non_a0_penalty = float(cost["non_A0_edge_penalty"])
    floor = float(cost["cost_floor"])
    eps = float(cost["stable_tiebreak_epsilon"])
    for row in edges.itertuples(index=False):
        key = edge_key(row.source, row.target)
        base = float(getattr(row, "d_global", getattr(row, "base_edge_cost", 1.0)))
        program = float(getattr(row, "S_program", 1.0))
        if not math.isfinite(program):
            program = 1.0
        edge_potential = 0.5 * (
            float(potential.get(int(row.source), 0.0))
            + float(potential.get(int(row.target), 0.0))
        )
        relation_bonus = float(lam) * edge_potential * (program_floor + (1 - program_floor) * program)
        penalty = 0.0 if key in a0_edges else non_a0_penalty
        adjusted = max(floor, base - relation_bonus + penalty)
        adjusted += stable_tiebreak(int(row.source), int(row.target), eps)
        out[key] = (adjusted, base, relation_bonus, edge_potential)
    return out


def mst_for_root(
    comp: pd.DataFrame,
    edges: pd.DataFrame,
    cost_lookup: dict[tuple[int, int], tuple[float, float, float, float]],
    reverse: bool = False,
) -> tuple[set[tuple[int, int]], list[dict[str, object]]]:
    node_to_component: dict[int, int] = {}
    for row in comp.itertuples(index=False):
        for node in row.node_list:
            node_to_component[int(node)] = int(row.component_id)
    local = edges.copy()
    local["component_source"] = local["source"].map(node_to_component)
    local["component_target"] = local["target"].map(node_to_component)
    local = local.loc[
        local["component_source"].notna()
        & (local["component_source"] == local["component_target"])
    ].copy()
    if reverse:
        local = local.iloc[::-1].copy()

    selected: set[tuple[int, int]] = set()
    rows: list[dict[str, object]] = []
    for component_id, group in local.groupby("component_source", sort=True):
        nodes = set(comp.loc[comp["component_id"] == int(component_id), "node_list"].iloc[0])
        if len(nodes) <= 1:
            continue
        graph = nx.Graph()
        graph.add_nodes_from(nodes)
        for edge in group.itertuples(index=False):
            key = edge_key(edge.source, edge.target)
            if key in cost_lookup:
                adjusted, base, relation_bonus, edge_potential = cost_lookup[key]
                graph.add_edge(
                    int(edge.source),
                    int(edge.target),
                    weight=adjusted,
                    base_cost=base,
                    relation_bonus=relation_bonus,
                    edge_potential=edge_potential,
                )
        if graph.number_of_edges() == 0:
            continue
        tree = nx.minimum_spanning_tree(graph, weight="weight")
        for i, j, attrs in tree.edges(data=True):
            key = edge_key(i, j)
            selected.add(key)
            rows.append(
                {
                    "component_id": int(component_id),
                    "source": key[0],
                    "target": key[1],
                    "adjusted_edge_cost": float(attrs["weight"]),
                    "base_edge_cost": float(attrs["base_cost"]),
                    "relation_bonus": float(attrs["relation_bonus"]),
                    "edge_relation_potential": float(attrs["edge_potential"]),
                }
            )
    return selected, rows


def tree_distances(edges: set[tuple[int, int]], anchors: list[int], base_cost: dict[tuple[int, int], float]) -> dict[int, float]:
    graph = nx.Graph()
    for i, j in edges:
        graph.add_edge(i, j, weight=float(base_cost.get(edge_key(i, j), 1.0)))
    distances: dict[int, float] = {}
    for component in nx.connected_components(graph):
        local_anchors = [a for a in anchors if a in component]
        if not local_anchors:
            for node in component:
                distances[int(node)] = math.nan
            continue
        lengths = nx.multi_source_dijkstra_path_length(graph.subgraph(component), local_anchors, weight="weight")
        for node in component:
            distances[int(node)] = float(lengths.get(node, math.nan))
    return distances


def rank_spearman(a: list[float], b: list[float]) -> float:
    frame = pd.DataFrame({"a": a, "b": b}).replace([np.inf, -np.inf], np.nan).dropna()
    if len(frame) < 3:
        return math.nan
    return float(frame["a"].rank(method="average").corr(frame["b"].rank(method="average")))


def objective(edges: set[tuple[int, int]], potential: dict[int, float], edge_program: dict[tuple[int, int], float]) -> float:
    if not edges:
        return 0.0
    vals = []
    for i, j in edges:
        vals.append(0.5 * (potential.get(i, 0.0) + potential.get(j, 0.0)) * edge_program.get(edge_key(i, j), 1.0))
    return float(np.mean(vals)) if vals else 0.0


def summarize_root(
    dataset: str,
    root: str,
    lam: float,
    a0: set[tuple[int, int]],
    selected: set[tuple[int, int]],
    potential: dict[int, float],
    edge_program: dict[tuple[int, int], float],
    base_cost: dict[tuple[int, int], float],
    anchors: list[int],
    relation_level: str,
) -> dict[str, object]:
    union = len(a0 | selected)
    inter = len(a0 & selected)
    added = selected - a0
    removed = a0 - selected
    a0_cost = sum(base_cost.get(e, 1.0) for e in a0)
    t1_cost = sum(base_cost.get(e, 1.0) for e in selected)
    a0_dist = tree_distances(a0, anchors, base_cost)
    t1_dist = tree_distances(selected, anchors, base_cost)
    common_nodes = sorted(set(a0_dist) & set(t1_dist))
    rho = rank_spearman([a0_dist[x] for x in common_nodes], [t1_dist[x] for x in common_nodes])
    return {
        "dataset": dataset,
        "root_id": root,
        "lambda": lam,
        "relation_confidence_max": relation_level,
        "n_A0_edges": len(a0),
        "n_T1_edges": len(selected),
        "added_edges": len(added),
        "removed_edges": len(removed),
        "edge_jaccard": inter / max(union, 1),
        "edge_change_fraction": len(added | removed) / max(len(a0), 1),
        "base_cost_A0": a0_cost,
        "base_cost_T1": t1_cost,
        "base_cost_inflation": (t1_cost - a0_cost) / max(a0_cost, TOL),
        "relation_objective_A0": objective(a0, potential, edge_program),
        "relation_objective_T1": objective(selected, potential, edge_program),
        "relation_objective_gain": objective(selected, potential, edge_program) - objective(a0, potential, edge_program),
        "pseudotime_spearman_vs_A0": rho,
        "topology_changed": selected != a0,
    }


def root_anchors(anchor_frame: pd.DataFrame, root: str) -> list[int]:
    local = anchor_frame[anchor_frame["root_cluster"].astype(str) == str(root)]
    return parse_nodes("|".join(local["anchor_metacell"].astype(str).tolist()))


def confidence_rank(levels: list[str]) -> str:
    order = {"R0": 0, "R1": 1, "R2": 2, "R3": 3}
    if not levels:
        return "none"
    return max((str(x) for x in levels), key=lambda x: order.get(x, -1))


def run_lambda_grid(
    dataset: str,
    root: str,
    comp: pd.DataFrame,
    edges: pd.DataFrame,
    a0_edges: set[tuple[int, int]],
    potential: dict[int, float],
    config: dict,
    anchors: list[int],
    relation_level: str,
) -> tuple[list[dict[str, object]], dict[float, tuple[set[tuple[int, int]], list[dict[str, object]]]]]:
    edge_program = {
        edge_key(row.source, row.target): float(getattr(row, "S_program", 1.0))
        for row in edges.itertuples(index=False)
    }
    base_cost = {
        edge_key(row.source, row.target): float(getattr(row, "d_global", 1.0))
        for row in edges.itertuples(index=False)
    }
    summaries: list[dict[str, object]] = []
    selected_by_lambda: dict[float, tuple[set[tuple[int, int]], list[dict[str, object]]]] = {}
    for lam in config["cost_model"]["lambda_grid"]:
        cost_lookup = adjusted_costs(edges, a0_edges, potential, config, float(lam))
        selected, rows = mst_for_root(comp, edges, cost_lookup)
        summaries.append(
            summarize_root(
                dataset,
                root,
                float(lam),
                a0_edges,
                selected,
                potential,
                edge_program,
                base_cost,
                anchors,
                relation_level,
            )
        )
        selected_by_lambda[float(lam)] = (selected, rows)
    return summaries, selected_by_lambda


def empirical_null(
    rng: np.random.Generator,
    dataset: str,
    root: str,
    comp: pd.DataFrame,
    edges: pd.DataFrame,
    a0_edges: set[tuple[int, int]],
    priors: pd.DataFrame,
    config: dict,
    anchors: list[int],
    observed_gain: float,
    relation_level: str,
) -> tuple[pd.DataFrame, float]:
    n_perm = int(config["experiments"]["null_permutations"])
    if priors.empty or n_perm <= 0:
        return pd.DataFrame(), math.nan
    support_nodes = sorted({node for nodes in comp["node_list"] for node in nodes})
    need = 0
    for prior in priors.itertuples(index=False):
        need += max(1, len(set(parse_nodes(getattr(prior, "affected_metacells", "")))) + 2)
    if len(support_nodes) < need:
        return pd.DataFrame(), math.nan
    edge_program = {
        edge_key(row.source, row.target): float(getattr(row, "S_program", 1.0))
        for row in edges.itertuples(index=False)
    }
    base_cost = {
        edge_key(row.source, row.target): float(getattr(row, "d_global", 1.0))
        for row in edges.itertuples(index=False)
    }
    rows: list[dict[str, object]] = []
    a0_graph = build_a0_graph(a0_edges)
    lam = float(config["cost_model"]["selected_lambda"])
    for perm in range(n_perm):
        random_nodes = rng.choice(support_nodes, size=need, replace=False).astype(int).tolist()
        potential, _ = relation_potential(a0_graph, priors, config, random_nodes=random_nodes)
        selected, _ = mst_for_root(comp, edges, adjusted_costs(edges, a0_edges, potential, config, lam))
        summary = summarize_root(
            dataset,
            root,
            lam,
            a0_edges,
            selected,
            potential,
            edge_program,
            base_cost,
            anchors,
            relation_level,
        )
        summary["permutation"] = perm
        rows.append(summary)
    frame = pd.DataFrame(rows)
    percentile = float((frame["relation_objective_gain"] < observed_gain).mean())
    return frame, percentile


def acceptance(summary: pd.Series, null_percentile: float, order_invariant: bool, config: dict) -> tuple[bool, str]:
    gate = config["acceptance_gate"]
    level = str(summary["relation_confidence_max"])
    max_change = (
        float(gate["maximum_R2_edge_change_fraction"])
        if level in {"R2", "R3"}
        else float(gate["maximum_R1_edge_change_fraction"])
    )
    checks = {
        "topology_changed": bool(summary["topology_changed"]),
        "base_cost_inflation": float(summary["base_cost_inflation"]) <= float(gate["maximum_base_cost_inflation"]),
        "pseudotime_spearman": (
            math.isnan(float(summary["pseudotime_spearman_vs_A0"]))
            or float(summary["pseudotime_spearman_vs_A0"]) >= float(gate["minimum_pseudotime_spearman"])
        ),
        "edge_change_fraction": float(summary["edge_change_fraction"]) <= max_change,
        "relation_objective_gain": float(summary["relation_objective_gain"]) >= float(gate["minimum_relation_objective_gain"]),
        "null_percentile": (
            math.isnan(null_percentile)
            or null_percentile >= float(gate["minimum_null_percentile"])
        ),
        "order_invariance": (order_invariant or not bool(gate["require_order_invariance"])),
    }
    ok = all(checks.values())
    failed = [name for name, value in checks.items() if not value]
    return ok, "pass" if ok else "failed:" + "|".join(failed)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=Path("."))
    args = parser.parse_args()
    project = args.project_root.resolve()
    output = project / "outputs" / "v7_9_0_relation_refined_tree_candidate"
    started = time.time()
    config, config_hash, config_path = load_config(project, output)
    bundle = project / "NicheForest_v7_4_6_all7_reproduction_bundle"
    relation_dir = bundle / "formal_relation_layer_v7_8_1_FROZEN"
    supported = pd.read_csv(relation_dir / "FINAL_SUPPORTED_RELATION_EDGES.csv")
    priors = pd.read_csv(relation_dir / "FINAL_OPERATIONAL_BRANCH_PRIORS.csv")
    editable_relation_types = {"promotion_like", "inhibition_like"}
    priors = priors[priors["relation_type"].isin(editable_relation_types)].copy()
    rng = np.random.default_rng(int(config["random_seed"]))

    all_final_rows: list[dict[str, object]] = []
    all_change_rows: list[dict[str, object]] = []
    all_grid_rows: list[dict[str, object]] = []
    all_seed_rows: list[dict[str, object]] = []
    all_order_rows: list[dict[str, object]] = []
    all_null_frames: list[pd.DataFrame] = []
    selected_lambda = float(config["cost_model"]["selected_lambda"])

    for dataset in config["datasets"]:
        formal = bundle / "reproduced_results_test" / dataset
        data_dir = bundle / "data" / dataset
        edges = candidate_edges(data_dir / "candidate_graph_edges.csv")
        comp = component_table(formal / "COMPONENT_DETAIL.csv")
        a0_frame = pd.read_csv(formal / "COMPONENT_MST_EDGES.csv")
        anchors = pd.read_csv(formal / "ROOT_ANCHOR_SETS.csv")
        roots = list(comp["root_cluster"].astype(str).drop_duplicates())
        base_cost = {
            edge_key(row.source, row.target): float(getattr(row, "d_global", 1.0))
            for row in edges.itertuples(index=False)
        }
        edge_program = {
            edge_key(row.source, row.target): float(getattr(row, "S_program", 1.0))
            for row in edges.itertuples(index=False)
        }
        for root in roots:
            local_comp = comp[comp["root_cluster"].astype(str) == root].copy()
            a0_edges = edge_set(a0_frame[a0_frame["root_cluster"].astype(str) == root])
            local_priors = priors[
                (priors["dataset"].astype(str) == dataset)
                & (priors["receiver_root"].astype(str) == root)
            ].copy()
            local_supported = supported[
                (supported["dataset"].astype(str) == dataset)
                & (
                    (supported["receiver_root"].astype(str) == root)
                    | (supported["source_root"].astype(str) == root)
                )
            ]
            relation_level = confidence_rank(local_supported["confidence_level"].astype(str).tolist())
            a0_graph = build_a0_graph(a0_edges)
            potential, seed_rows = relation_potential(a0_graph, local_priors, config)
            all_seed_rows.extend(seed_rows)
            root_anchor_nodes = root_anchors(anchors, root)
            grid_rows, selected_by_lambda = run_lambda_grid(
                dataset,
                root,
                local_comp,
                edges,
                a0_edges,
                potential,
                config,
                root_anchor_nodes,
                relation_level,
            )
            all_grid_rows.extend(grid_rows)
            selected, edge_rows = selected_by_lambda[selected_lambda]
            reverse_selected, _ = mst_for_root(
                local_comp,
                edges,
                adjusted_costs(edges, a0_edges, potential, config, selected_lambda),
                reverse=True,
            )
            order_invariant = selected == reverse_selected
            all_order_rows.append(
                {
                    "dataset": dataset,
                    "root_id": root,
                    "order_invariant": order_invariant,
                    "forward_edges": len(selected),
                    "reverse_edges": len(reverse_selected),
                    "edge_jaccard": len(selected & reverse_selected) / max(len(selected | reverse_selected), 1),
                }
            )
            selected_summary = pd.DataFrame(grid_rows)
            selected_summary = selected_summary[selected_summary["lambda"] == selected_lambda].iloc[0]
            null_frame, null_percentile = empirical_null(
                rng,
                dataset,
                root,
                local_comp,
                edges,
                a0_edges,
                local_priors,
                config,
                root_anchor_nodes,
                float(selected_summary["relation_objective_gain"]),
                relation_level,
            )
            if len(null_frame):
                all_null_frames.append(null_frame)
            accept, reason = acceptance(selected_summary, null_percentile, order_invariant, config)
            added = selected - a0_edges
            removed = a0_edges - selected
            for row in edge_rows:
                key = edge_key(row["source"], row["target"])
                all_final_rows.append(
                    {
                        "dataset": dataset,
                        "root_id": root,
                        "source": key[0],
                        "target": key[1],
                        "edge_origin": "retained_A0" if key in a0_edges else "relation_refined_added",
                        "selected_lambda": selected_lambda,
                        **row,
                    }
                )
            all_change_rows.append(
                {
                    **selected_summary.to_dict(),
                    "null_relation_objective_gain_percentile": null_percentile,
                    "order_invariant": order_invariant,
                    "accepted_candidate_tree": accept,
                    "acceptance_reason": reason,
                    "n_relation_priors": len(local_priors),
                    "n_supported_relations_touching_root": len(local_supported),
                    "added_edge_list": "|".join(f"{i}->{j}" for i, j in sorted(added)[:100]),
                    "removed_edge_list": "|".join(f"{i}->{j}" for i, j in sorted(removed)[:100]),
                }
            )
            print(
                f"[v7.9.0] {dataset}/{root}: changed={selected != a0_edges} "
                f"added={len(added)} removed={len(removed)} accept={accept}",
                flush=True,
            )

    final_edges = pd.DataFrame(all_final_rows)
    changes = pd.DataFrame(all_change_rows)
    grid = pd.DataFrame(all_grid_rows)
    seeds = pd.DataFrame(all_seed_rows)
    order = pd.DataFrame(all_order_rows)
    null = pd.concat(all_null_frames, ignore_index=True) if all_null_frames else pd.DataFrame()

    final_edges.to_csv(output / "RELATION_REFINED_FINAL_TREE_EDGES.csv", index=False)
    changes.to_csv(output / "A0_TO_RELATION_REFINED_TOPOLOGY_CHANGES.csv", index=False)
    grid.to_csv(output / "LAMBDA_SENSITIVITY_BY_ROOT.csv", index=False)
    seeds.to_csv(output / "RELATION_LOCAL_POTENTIAL_SEED_AUDIT.csv", index=False)
    order.to_csv(output / "ORDER_INVARIANCE_AUDIT.csv", index=False)
    null.to_csv(output / "NULL_RELATION_LOCALIZATION_AUDIT.csv", index=False)

    active = changes[changes["n_relation_priors"].astype(int) > 0].copy()
    accepted = changes[changes["accepted_candidate_tree"].astype(bool)].copy()
    summary = {
        "final_status": (
            "V790_EXPERIMENTAL_RELATION_REFINED_TREES_SUPPORTED"
            if len(accepted)
            else "V790_NO_ACCEPTED_INTERNAL_TOPOLOGY_CHANGES_RETURN_TO_A0"
        ),
        "config_sha256": config_hash,
        "roots_total": int(len(changes)),
        "relation_active_receiver_roots": int(len(active)),
        "roots_with_any_internal_change": int(changes["topology_changed"].astype(bool).sum()),
        "accepted_relation_refined_roots": int(len(accepted)),
        "total_added_edges_selected_lambda": int(changes["added_edges"].astype(int).sum()),
        "total_removed_edges_selected_lambda": int(changes["removed_edges"].astype(int).sum()),
        "formal_outputs_modified": False,
        "automatic_freeze": False,
        "runtime_seconds": time.time() - started,
    }
    (output / "FINAL_METHOD_DECISION.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    report_lines = [
        "# v7.9.0 Relation-Refined Tree Candidate",
        "",
        f"- Status: `{summary['final_status']}`",
        f"- Config SHA-256: `{config_hash}`",
        "- One-pass update: frozen A0 + frozen v7.8.1 relation priors -> receiver-root MST cost perturbation.",
        "- Roots, membership, candidate graph, components, and frozen relation evidence were read-only.",
        "- Collision-like relations were kept as typed cross-tree edges only; only promotion/inhibition priors could alter receiver topology.",
        "",
        "## Selected-lambda summary",
        "",
        changes[
            [
                "dataset",
                "root_id",
                "n_relation_priors",
                "topology_changed",
                "accepted_candidate_tree",
                "added_edges",
                "removed_edges",
                "edge_change_fraction",
                "base_cost_inflation",
                "relation_objective_gain",
                "null_relation_objective_gain_percentile",
                "pseudotime_spearman_vs_A0",
                "acceptance_reason",
            ]
        ].to_markdown(index=False),
        "",
        "## Decision",
        "",
        (
            "At least one relation-refined receiver tree passed the pre-registered guardrails."
            if len(accepted)
            else "No relation-refined internal topology change passed all guardrails; retain A0 as final topology and use relations as coupled edges/branch priors."
        ),
    ]
    (output / "FINAL_REPORT.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    files = [
        p for p in output.rglob("*") if p.is_file() and p.name != "OUTPUT_MANIFEST_SHA256.csv"
    ] + [Path(__file__).resolve(), config_path.resolve()]
    pd.DataFrame(
        [
            {
                "path": str(path),
                "relative_to_output": str(path.relative_to(output)) if output in path.parents else "",
                "bytes": path.stat().st_size,
                "sha256": file_hash(path),
            }
            for path in sorted(files, key=str)
        ]
    ).to_csv(output / "OUTPUT_MANIFEST_SHA256.csv", index=False)
    (output / "RUN_STATUS.json").write_text(
        json.dumps(
            {
                "status": "COMPLETE",
                "runtime_seconds": time.time() - started,
                "python": platform.python_version(),
                "platform": platform.platform(),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print("[FINAL]", summary["final_status"], flush=True)


if __name__ == "__main__":
    main()
