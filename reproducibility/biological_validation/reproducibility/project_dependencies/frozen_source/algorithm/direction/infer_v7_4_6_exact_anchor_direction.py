#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Add a direction-only layer to the frozen v7.4.6 NicheForest forest.

This adapter ports the non-oracle constrained-pseudotime formulation used in
BASE_CASCAT to the current exact cluster-anchor representation.

Frozen inputs are read-only:
  * U_BY_NODE.csv
  * ROOT_ANCHOR_SETS.csv
  * COMPONENT_DETAIL.csv
  * COMPONENT_MST_EDGES.csv

The frozen undirected edge set is never changed.  Every exact anchor metacell in
each component is fixed to pseudotime zero.  Existing MST edges are oriented
within a deterministic nearest-anchor basin.  Edges crossing two exact-anchor
basins are retained but marked ``multi_anchor_boundary_not_inferred``.

No truth, sample time, old pseudotime, historical tree, RNA velocity, spatial
projection, or biological label is read by this script.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Iterable

import networkx as nx
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix, diags, eye
from scipy.sparse.linalg import spsolve


DATASETS = [
    "GSE",
    "GSE193460",
    "GSE245582",
    "xenium_breast",
    "xenium_lung",
    "xenium_melanoma",
    "xenium_pancreatic",
]


def canonical_hash(payload: object) -> str:
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def normalize(values: Iterable[float]) -> np.ndarray:
    arr = np.asarray(list(values), dtype=float)
    out = np.zeros_like(arr, dtype=float)
    finite = np.isfinite(arr)
    if not np.any(finite):
        return out
    lo = float(np.min(arr[finite]))
    hi = float(np.max(arr[finite]))
    if hi > lo:
        out[finite] = (arr[finite] - lo) / (hi - lo)
    return out


def edge_key(u: int, v: int) -> tuple[int, int]:
    return (min(int(u), int(v)), max(int(u), int(v)))


def component_edge_hash(edges: Iterable[tuple[int, int, float]]) -> str:
    rows = [
        (min(int(u), int(v)), max(int(u), int(v)), format(float(w), ".17g"))
        for u, v, w in edges
    ]
    return canonical_hash(sorted(rows))


def load_config(path: Path) -> tuple[dict, str]:
    config = json.loads(path.read_text(encoding="utf-8"))
    required = {
        "tree_distance_weight",
        "membership_distance_weight",
        "constrained_mu",
        "constrained_eta",
        "constrained_laplacian",
        "constrained_root_anchor",
        "constrained_monotone_eps",
        "direction_tie_tolerance",
    }
    missing = sorted(required - set(config))
    if missing:
        raise ValueError(f"Direction config is missing keys: {missing}")
    if bool(config.get("truth_or_time_columns_allowed", True)):
        raise ValueError("Direction config must prohibit truth/time construction")
    if bool(config.get("historical_proxy_allowed", True)):
        raise ValueError("Direction config must prohibit historical proxies")
    if bool(config.get("topology_changes_allowed", True)):
        raise ValueError("Direction config must prohibit topology changes")
    weights = (
        float(config["tree_distance_weight"]),
        float(config["membership_distance_weight"]),
    )
    if not math.isclose(sum(weights), 1.0, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError("Hybrid pseudotime weights must sum to one")
    return config, canonical_hash(config)


def build_graph(nodes: list[int], edges: pd.DataFrame) -> nx.Graph:
    graph = nx.Graph()
    graph.add_nodes_from(nodes)
    for row in edges.itertuples(index=False):
        u, v = int(row.source), int(row.target)
        cost = float(row.edge_cost)
        if not np.isfinite(cost) or cost <= 0:
            raise ValueError(f"Invalid edge cost for {u}-{v}: {cost}")
        graph.add_edge(u, v, weight=cost)
    if len(nodes) == 1:
        if graph.number_of_edges() != 0:
            raise AssertionError("Singleton component contains an edge")
    elif not nx.is_tree(graph):
        raise AssertionError(
            f"Formal component is not a tree: nodes={graph.number_of_nodes()} "
            f"edges={graph.number_of_edges()} connected={nx.is_connected(graph)}"
        )
    return graph


def nearest_anchor_field(
    graph: nx.Graph,
    anchor_nodes: list[int],
    anchor_weights: dict[int, float],
) -> tuple[dict[int, float], dict[int, int]]:
    """Return weighted graph distance and a deterministic nearest exact anchor."""
    if not anchor_nodes:
        return {}, {}
    # Anchor weights are used only for deterministic equal-distance ownership.
    # Every exact anchor remains an equal early boundary fixed at tau=0.
    ordered_sources = sorted(
        set(map(int, anchor_nodes)),
        key=lambda node: (-float(anchor_weights.get(node, 0.0)), int(node)),
    )
    lengths, paths = nx.multi_source_dijkstra(
        graph,
        sources=ordered_sources,
        weight="weight",
    )
    owner = {int(node): int(path[0]) for node, path in paths.items()}
    return {int(node): float(value) for node, value in lengths.items()}, owner


def weighted_laplacian(graph: nx.Graph, nodes: list[int]):
    index = {node: pos for pos, node in enumerate(nodes)}
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    diagonal = np.zeros(len(nodes), dtype=float)
    for u, v, data in graph.edges(data=True):
        iu, iv = index[int(u)], index[int(v)]
        conductance = 1.0 / max(float(data["weight"]), 1e-12)
        diagonal[iu] += conductance
        diagonal[iv] += conductance
        rows.extend([iu, iv])
        cols.extend([iv, iu])
        vals.extend([-conductance, -conductance])
    rows.extend(range(len(nodes)))
    cols.extend(range(len(nodes)))
    vals.extend(diagonal.tolist())
    return coo_matrix((vals, (rows, cols)), shape=(len(nodes), len(nodes))).tocsr()


def monotone_within_anchor_basins(
    tau: np.ndarray,
    nodes: list[int],
    graph: nx.Graph,
    distances: dict[int, float],
    owners: dict[int, int],
    anchor_nodes: set[int],
    eps: float,
    tolerance: float,
) -> np.ndarray:
    out = np.asarray(tau, dtype=float).copy()
    index = {node: pos for pos, node in enumerate(nodes)}
    for anchor in anchor_nodes:
        if anchor in index:
            out[index[anchor]] = 0.0
    order = sorted(nodes, key=lambda node: (float(distances[node]), int(node)))
    for u in order:
        iu = index[u]
        for v in sorted(map(int, graph.neighbors(u))):
            if owners[u] != owners[v]:
                continue
            du, dv = float(distances[u]), float(distances[v])
            if dv > du + tolerance:
                iv = index[v]
                out[iv] = max(out[iv], out[iu] + eps)
    out = normalize(out)
    for anchor in anchor_nodes:
        if anchor in index:
            out[index[anchor]] = 0.0
    return out


def solve_component(
    graph: nx.Graph,
    nodes: list[int],
    anchor_nodes: list[int],
    anchor_weights: dict[int, float],
    membership: dict[int, float],
    config: dict,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    if not anchor_nodes:
        node_rows = pd.DataFrame(
            {
                "node_id": nodes,
                "root_membership_U": [membership.get(n, 0.0) for n in nodes],
                "is_exact_anchor": False,
                "direction_status": "unanchored_component_not_inferred",
            }
        )
        edge_rows = [
            {
                "node_u": int(u),
                "node_v": int(v),
                "edge_cost": float(data["weight"]),
                "oriented_source": np.nan,
                "oriented_target": np.nan,
                "direction_status": "unanchored_component_not_inferred",
                "topology_edge_preserved": True,
            }
            for u, v, data in graph.edges(data=True)
        ]
        return node_rows, pd.DataFrame(edge_rows), {
            "direction_status": "unanchored_component_not_inferred",
            "n_direction_inferred": 0,
            "n_direction_not_inferred": graph.number_of_edges(),
        }

    distances, owners = nearest_anchor_field(graph, anchor_nodes, anchor_weights)
    if set(distances) != set(nodes) or set(owners) != set(nodes):
        raise AssertionError("Exact anchors do not reach every node in a formal component")

    d_raw = np.asarray([distances[n] for n in nodes], dtype=float)
    d_norm = normalize(d_raw)
    u_values = np.asarray([float(membership.get(n, 0.0)) for n in nodes], dtype=float)
    membership_distance = normalize(1.0 - u_values)
    hybrid = (
        float(config["tree_distance_weight"]) * d_norm
        + float(config["membership_distance_weight"]) * membership_distance
    )
    index = {node: pos for pos, node in enumerate(nodes)}
    anchor_set = set(map(int, anchor_nodes))
    for anchor in anchor_set:
        hybrid[index[anchor]] = 0.0

    laplacian = weighted_laplacian(graph, nodes)
    mu = float(config["constrained_mu"])
    eta = float(config["constrained_eta"])
    lap_weight = float(config["constrained_laplacian"])
    anchor_penalty = float(config["constrained_root_anchor"])
    anchor_diag = np.zeros(len(nodes), dtype=float)
    for anchor in anchor_set:
        anchor_diag[index[anchor]] = anchor_penalty
    matrix = (
        lap_weight * laplacian
        + (mu + eta + 1e-8) * eye(len(nodes), format="csr")
        + diags(anchor_diag, format="csr")
    )
    rhs = mu * hybrid + eta * d_norm
    tau = np.asarray(spsolve(matrix, rhs), dtype=float)
    if not np.all(np.isfinite(tau)):
        raise FloatingPointError("Non-finite constrained pseudotime")
    tau = normalize(tau)
    tau = monotone_within_anchor_basins(
        tau,
        nodes,
        graph,
        distances,
        owners,
        anchor_set,
        eps=float(config["constrained_monotone_eps"]),
        tolerance=float(config["direction_tie_tolerance"]),
    )

    node_rows = []
    for pos, node in enumerate(nodes):
        owner = owners[node]
        node_rows.append(
            {
                "node_id": int(node),
                "root_membership_U": float(u_values[pos]),
                "is_exact_anchor": bool(node in anchor_set),
                "anchor_cluster_mass_weight": float(anchor_weights.get(node, 0.0)),
                "nearest_anchor_node_id": int(owner),
                "nearest_anchor_cluster_mass_weight": float(anchor_weights.get(owner, 0.0)),
                "tree_distance_from_exact_anchor": float(d_raw[pos]),
                "normalized_tree_distance": float(d_norm[pos]),
                "membership_distance": float(membership_distance[pos]),
                "initial_hybrid_pseudotime": float(hybrid[pos]),
                "constrained_pseudotime": float(tau[pos]),
                "direction_status": "exact_anchor_constrained",
            }
        )

    tolerance = float(config["direction_tie_tolerance"])
    edge_rows = []
    n_inferred = 0
    status_counts: dict[str, int] = {}
    for u, v, data in sorted(
        graph.edges(data=True),
        key=lambda item: edge_key(item[0], item[1]),
    ):
        u, v = int(u), int(v)
        iu, iv = index[u], index[v]
        if owners[u] != owners[v]:
            source = target = np.nan
            status = "multi_anchor_boundary_not_inferred"
        elif abs(float(tau[iu]) - float(tau[iv])) <= tolerance:
            source = target = np.nan
            status = "pseudotime_tie_not_inferred"
        elif tau[iu] < tau[iv]:
            source, target = u, v
            status = "exact_anchor_outward"
        else:
            source, target = v, u
            status = "exact_anchor_outward"
        if status == "exact_anchor_outward":
            n_inferred += 1
        status_counts[status] = status_counts.get(status, 0) + 1
        edge_rows.append(
            {
                "node_u": min(u, v),
                "node_v": max(u, v),
                "edge_cost": float(data["weight"]),
                "oriented_source": source,
                "oriented_target": target,
                "node_u_pseudotime": float(tau[index[min(u, v)]]),
                "node_v_pseudotime": float(tau[index[max(u, v)]]),
                "node_u_nearest_anchor": int(owners[min(u, v)]),
                "node_v_nearest_anchor": int(owners[max(u, v)]),
                "direction_status": status,
                "topology_edge_preserved": True,
            }
        )

    if any(abs(float(tau[index[a]])) > tolerance for a in anchor_set):
        raise AssertionError("An exact anchor was not fixed to pseudotime zero")
    return pd.DataFrame(node_rows), pd.DataFrame(edge_rows), {
        "direction_status": "exact_anchor_constrained",
        "n_direction_inferred": int(n_inferred),
        "n_direction_not_inferred": int(graph.number_of_edges() - n_inferred),
        "direction_status_counts": status_counts,
        "pseudotime_min": float(np.min(tau)) if len(tau) else 0.0,
        "pseudotime_max": float(np.max(tau)) if len(tau) else 0.0,
    }


def run_dataset(
    dataset: str,
    tree_dir: Path,
    output_dir: Path,
    config: dict,
    config_hash: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    required = [
        "U_BY_NODE.csv",
        "ROOT_ANCHOR_SETS.csv",
        "COMPONENT_DETAIL.csv",
        "COMPONENT_MST_EDGES.csv",
    ]
    missing = [name for name in required if not (tree_dir / name).exists()]
    if missing:
        raise FileNotFoundError(f"{dataset}: missing formal inputs {missing}")

    u = pd.read_csv(tree_dir / "U_BY_NODE.csv")
    anchors = pd.read_csv(tree_dir / "ROOT_ANCHOR_SETS.csv")
    components = pd.read_csv(tree_dir / "COMPONENT_DETAIL.csv")
    mst = pd.read_csv(tree_dir / "COMPONENT_MST_EDGES.csv")
    u["node_id"] = u["node_id"].astype(int)
    u["node_name"] = u["node_name"].astype(str)
    anchors["anchor_metacell"] = anchors["anchor_metacell"].astype(str)
    node_name_to_id = dict(zip(u.node_name, u.node_id))
    node_id_to_name = dict(zip(u.node_id, u.node_name))
    anchors["node_id"] = anchors.anchor_metacell.map(node_name_to_id)
    if anchors.node_id.isna().any():
        bad = sorted(anchors.loc[anchors.node_id.isna(), "anchor_metacell"].unique())
        raise ValueError(f"{dataset}: exact anchors outside node universe: {bad[:10]}")
    anchors["node_id"] = anchors["node_id"].astype(int)

    output_dir.mkdir(parents=True, exist_ok=True)
    node_tables = []
    edge_tables = []
    summaries = []

    for row in components.sort_values(
        ["root_cluster", "component_id"],
        kind="mergesort",
    ).itertuples(index=False):
        root = str(row.root_cluster)
        component_id = int(row.component_id)
        component_hash = str(row.component_hash)
        nodes = sorted(int(value) for value in str(row.node_ids).split("|") if value != "")
        sub_edges = mst[
            (mst.root_cluster.astype(str) == root)
            & (mst.component_id.astype(int) == component_id)
            & (mst.component_hash.astype(str) == component_hash)
        ].copy()
        graph = build_graph(nodes, sub_edges)
        root_anchor_frame = anchors[anchors.root_cluster.astype(str) == root].copy()
        grouped_anchor_weight = (
            root_anchor_frame.groupby("node_id", sort=True)["cluster_mass_weight"]
            .sum()
            .astype(float)
            .to_dict()
        )
        component_anchor_nodes = sorted(
            int(node) for node in grouped_anchor_weight if int(node) in graph
        )
        u_col = f"U_{root}"
        if u_col not in u:
            raise KeyError(f"{dataset}: missing {u_col}")
        membership = dict(zip(u.node_id.astype(int), pd.to_numeric(u[u_col], errors="coerce").fillna(0.0)))

        node_table, edge_table, audit = solve_component(
            graph,
            nodes,
            component_anchor_nodes,
            grouped_anchor_weight,
            membership,
            config,
        )
        common = {
            "dataset": dataset,
            "root_cluster": root,
            "component_id": component_id,
            "component_hash": component_hash,
            "direction_method_id": config["method_id"],
            "direction_config_hash": config_hash,
        }
        for key, value in reversed(list(common.items())):
            node_table.insert(0, key, value)
            edge_table.insert(0, key, value)
        node_table["node_name"] = node_table.node_id.map(node_id_to_name)
        if "nearest_anchor_node_id" in node_table:
            node_table["nearest_anchor_node_name"] = node_table.nearest_anchor_node_id.map(node_id_to_name)

        input_edges = [
            (int(e.source), int(e.target), float(e.edge_cost))
            for e in sub_edges.itertuples(index=False)
        ]
        output_edge_set = {
            edge_key(int(e.node_u), int(e.node_v))
            for e in edge_table.itertuples(index=False)
        }
        input_edge_set = {edge_key(a, b) for a, b, _ in input_edges}
        if output_edge_set != input_edge_set:
            raise AssertionError(f"{dataset} {root} component {component_id}: topology changed")

        summary = {
            **common,
            "n_nodes": len(nodes),
            "n_edges": graph.number_of_edges(),
            "n_exact_anchor_nodes": len(component_anchor_nodes),
            "exact_anchor_weight_sum": float(
                sum(grouped_anchor_weight[node] for node in component_anchor_nodes)
            ),
            "formal_mst_invariant": bool(row.mst_invariant),
            "input_edge_hash": component_edge_hash(input_edges),
            "output_undirected_edge_hash": component_edge_hash(input_edges),
            "topology_unchanged": True,
            "all_exact_anchors_fixed_to_zero": bool(
                node_table.loc[node_table.get("is_exact_anchor", False).astype(bool), "constrained_pseudotime"].eq(0).all()
                if "constrained_pseudotime" in node_table
                else False
            ),
            **audit,
        }
        summaries.append(summary)
        node_tables.append(node_table)
        edge_tables.append(edge_table)

    nodes_out = pd.concat(node_tables, ignore_index=True) if node_tables else pd.DataFrame()
    edges_out = pd.concat(edge_tables, ignore_index=True) if edge_tables else pd.DataFrame()
    summary_out = pd.DataFrame(summaries)
    nodes_out.to_csv(output_dir / "NODE_PSEUDOTIME_BY_ROOT_COMPONENT.csv", index=False)
    edges_out.to_csv(output_dir / "DIRECTED_COMPONENT_MST_EDGES.csv", index=False)
    summary_out.to_csv(output_dir / "COMPONENT_DIRECTION_SUMMARY.csv", index=False)

    audit = {
        "dataset": dataset,
        "direction_method_id": config["method_id"],
        "direction_config_hash": config_hash,
        "frozen_tree_dir": str(tree_dir),
        "formal_input_hashes": {
            name: file_sha256(tree_dir / name) for name in required
        },
        "n_components": int(len(summary_out)),
        "n_components_direction_inferred": int(
            (summary_out.direction_status == "exact_anchor_constrained").sum()
        ),
        "n_formal_edges": int(summary_out.n_edges.sum()),
        "n_edges_direction_inferred": int(summary_out.n_direction_inferred.sum()),
        "n_edges_direction_not_inferred": int(summary_out.n_direction_not_inferred.sum()),
        "all_components_have_exact_anchor": bool(
            (summary_out.n_exact_anchor_nodes > 0).all()
        ),
        "all_topologies_unchanged": bool(summary_out.topology_unchanged.all()),
        "all_formal_mst_invariants": bool(summary_out.formal_mst_invariant.all()),
        "truth_or_time_used": False,
        "historical_proxy_used": False,
        "frozen_input_modified": False,
    }
    (output_dir / "DIRECTION_AUDIT.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        f"[PASS] {dataset}: components={audit['n_components']} "
        f"directed_edges={audit['n_edges_direction_inferred']}/"
        f"{audit['n_formal_edges']}"
    )
    return nodes_out, edges_out, summary_out


def self_test(config: dict) -> None:
    """Synthetic invariants: single-root line, branch, and multi-anchor path."""
    def graph_from_edges(edges):
        graph = nx.Graph()
        for u, v, weight in edges:
            graph.add_edge(u, v, weight=float(weight))
        return graph

    cases = [
        (
            "single_anchor_line",
            graph_from_edges([(0, 1, 1), (1, 2, 1), (2, 3, 1)]),
            [0],
            {0: 1.0},
            {0: 1.0, 1: 0.8, 2: 0.5, 3: 0.2},
            3,
            0,
        ),
        (
            "single_anchor_branch",
            graph_from_edges([(0, 1, 1), (1, 2, 1), (1, 3, 1)]),
            [0],
            {0: 1.0},
            {0: 1.0, 1: 0.8, 2: 0.3, 3: 0.4},
            3,
            0,
        ),
        (
            "two_anchor_path",
            graph_from_edges([(0, 1, 1), (1, 2, 1), (2, 3, 1), (3, 4, 1)]),
            [0, 4],
            {0: 0.6, 4: 0.4},
            {0: 1.0, 1: 0.8, 2: 0.5, 3: 0.8, 4: 1.0},
            3,
            1,
        ),
    ]
    for name, graph, anchors, weights, membership, expected_directed, expected_boundary in cases:
        nodes = sorted(graph.nodes())
        node_table, edge_table, audit = solve_component(
            graph, nodes, anchors, weights, membership, config
        )
        directed = int((edge_table.direction_status == "exact_anchor_outward").sum())
        boundary = int(
            (edge_table.direction_status == "multi_anchor_boundary_not_inferred").sum()
        )
        if directed != expected_directed or boundary != expected_boundary:
            raise AssertionError(
                f"{name}: directed={directed}, boundary={boundary}, "
                f"expected={expected_directed}/{expected_boundary}"
            )
        anchor_tau = node_table.loc[node_table.is_exact_anchor, "constrained_pseudotime"]
        if not anchor_tau.eq(0.0).all():
            raise AssertionError(f"{name}: anchor pseudotime is not zero")
        if not bool(edge_table.topology_edge_preserved.all()):
            raise AssertionError(f"{name}: topology preservation flag failed")
    print("[PASS] synthetic direction invariants")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Infer exact-anchor constrained direction on frozen v7.4.6 MST components."
    )
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument(
        "--bundle",
        type=Path,
        default=Path("NicheForest_v7_4_6_all7_reproduction_bundle"),
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("algorithm/direction/v7_4_6_exact_anchor_direction_config.json"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/v7_4_6_direction_candidate"),
    )
    parser.add_argument("--datasets", nargs="+", default=DATASETS)
    parser.add_argument("--self-test-only", action="store_true")
    args = parser.parse_args()

    project = args.project_root.resolve()
    config_path = args.config if args.config.is_absolute() else project / args.config
    config, config_hash = load_config(config_path)
    self_test(config)
    if args.self_test_only:
        return 0

    bundle = args.bundle if args.bundle.is_absolute() else project / args.bundle
    frozen_root = bundle / "reproduced_results_test"
    output_root = args.output_dir if args.output_dir.is_absolute() else project / args.output_dir
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "EFFECTIVE_DIRECTION_CONFIG.json").write_text(
        json.dumps(
            {
                **config,
                "direction_config_hash": config_hash,
                "source_config_file_sha256": file_sha256(config_path),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    unknown = sorted(set(args.datasets) - set(DATASETS))
    if unknown:
        raise ValueError(f"Unknown datasets: {unknown}")

    master_nodes = []
    master_edges = []
    master_summaries = []
    failures = []
    for dataset in args.datasets:
        try:
            nodes, edges, summaries = run_dataset(
                dataset,
                frozen_root / dataset,
                output_root / dataset,
                config,
                config_hash,
            )
            master_nodes.append(nodes)
            master_edges.append(edges)
            master_summaries.append(summaries)
        except Exception as exc:
            failures.append({"dataset": dataset, "error": repr(exc)})
            print(f"[FAIL] {dataset}: {exc}")

    nodes_all = pd.concat(master_nodes, ignore_index=True) if master_nodes else pd.DataFrame()
    edges_all = pd.concat(master_edges, ignore_index=True) if master_edges else pd.DataFrame()
    summaries_all = (
        pd.concat(master_summaries, ignore_index=True) if master_summaries else pd.DataFrame()
    )
    nodes_all.to_csv(output_root / "ALL7_NODE_PSEUDOTIME.csv", index=False)
    edges_all.to_csv(output_root / "ALL7_DIRECTED_COMPONENT_MST_EDGES.csv", index=False)
    summaries_all.to_csv(output_root / "ALL7_COMPONENT_DIRECTION_SUMMARY.csv", index=False)
    pd.DataFrame(failures, columns=["dataset", "error"]).to_csv(
        output_root / "DIRECTION_FAILURES.csv", index=False
    )

    run_status = {
        "method_id": config["method_id"],
        "method_status": config["method_status"],
        "direction_config_hash": config_hash,
        "datasets_requested": args.datasets,
        "datasets_completed": sorted(nodes_all.dataset.unique().tolist()) if not nodes_all.empty else [],
        "failures": failures,
        "formal_direction_added": not bool(failures),
        "frozen_topology_modified": False,
        "truth_or_time_used": False,
        "historical_proxy_used": False,
        "cross_anchor_boundary_policy": config["cross_anchor_boundary_policy"],
    }
    (output_root / "RUN_STATUS.json").write_text(
        json.dumps(run_status, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    if failures:
        print("[FINAL] PARTIAL_DIRECTION_RESUMABLE")
        return 2
    print("[FINAL] ALL7_EXACT_ANCHOR_DIRECTION_PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
