from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from sklearn.metrics import pairwise_distances

try:
    from .build_msf_trees_from_roots import msf_paths, plot_tree, score_msf_tree, write_csv, write_tree_edges
    from .root_discovery_benchmark import (
        ClusterData,
        RootResult,
        load_cluster_data,
        local_minima,
        mixed_root_distance,
        normalize01,
        root_metrics,
        solve_hodge_potential,
        solve_poisson_potential,
    )
except ImportError:  # Direct script execution from this folder.
    from build_msf_trees_from_roots import msf_paths, plot_tree, score_msf_tree, write_csv, write_tree_edges
    from root_discovery_benchmark import (
    ClusterData,
    RootResult,
    load_cluster_data,
    local_minima,
    mixed_root_distance,
    normalize01,
    root_metrics,
    solve_hodge_potential,
    solve_poisson_potential,
)


SPATIAL_INTERNAL_WEIGHTS = {"root": 0.4375, "tree": 0.5625}
ALGORITHM_NAME = "AMCP-Root + MSF"
ALGORITHM_VERSION = "2.1-multiscale-basin-coarse-coverage"


def rank01(values: np.ndarray, smaller_is_better: bool) -> np.ndarray:
    x = np.asarray(values, dtype=float)
    order = np.argsort(x if smaller_is_better else -x)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.linspace(0.0, 1.0, len(order))
    return ranks


def prior_like_score(data: ClusterData) -> np.ndarray:
    parts = [
        0.30 * data.low_indegree,
        0.30 * (1.0 - data.local_progression),
        0.20 * data.boundary,
        0.20 * normalize01(data.root_marker),
    ]
    if data.time_prior is not None:
        parts.append(0.20 * (1.0 - normalize01(data.time_prior)))
    return normalize01(sum(parts))


def consensus_source_potential(data: ClusterData) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    poisson = solve_poisson_potential(data)
    hodge, gradient_fraction, residual_fraction = solve_hodge_potential(data)
    poisson_rank = rank01(poisson, smaller_is_better=True)
    hodge_rank = rank01(hodge, smaller_is_better=True)
    hodge_weight = 0.65 * float(np.clip(gradient_fraction, 0.0, 1.0))
    consensus = (1.0 - hodge_weight) * poisson_rank + hodge_weight * hodge_rank
    return consensus, poisson, hodge, float(gradient_fraction), float(residual_fraction)


def candidate_scores(data: ClusterData, consensus: np.ndarray) -> dict[str, np.ndarray]:
    early = 1.0 - data.local_progression
    source = normalize01(
        0.45 * normalize01(data.outflow)
        + 0.35 * normalize01(data.divergence)
        + 0.20 * data.low_indegree
    )
    potential = 1.0 - normalize01(consensus)
    prior = prior_like_score(data)
    density = data.density
    pool = normalize01(0.30 * source + 0.30 * potential + 0.25 * early + 0.15 * prior)
    return {
        "early_score": normalize01(early),
        "source_score": source,
        "potential_score": normalize01(potential),
        "prior_score": prior,
        "density_score": normalize01(density),
        "candidate_pool_score": pool,
    }


def candidate_pool(data: ClusterData, scores: dict[str, np.ndarray], consensus: np.ndarray) -> list[int]:
    pool_score = scores["candidate_pool_score"]
    source = scores["source_score"]
    potential = scores["potential_score"]
    early = scores["early_score"]
    candidate = (
        (pool_score >= np.quantile(pool_score, 0.70))
        | (source >= np.quantile(source, 0.75))
        | (potential >= np.quantile(potential, 0.75))
        | ((early >= np.quantile(early, 0.75)) & local_minima(data, data.local_progression, smaller_is_better=True))
        | local_minima(data, consensus, smaller_is_better=True)
    )


def smooth_graph_field(data: ClusterData, values: np.ndarray, steps: int) -> np.ndarray:
    smoothed = np.asarray(values, dtype=float).copy()
    for _ in range(steps):
        updated = smoothed.copy()
        for node in data.node_names:
            i = int(node[1:])
            neighbors = [int(n[1:]) for n in data.graph.neighbors(node)]
            if neighbors:
                updated[i] = 0.60 * smoothed[i] + 0.40 * float(np.mean(smoothed[neighbors]))
        smoothed = updated
    return normalize01(smoothed)


def graph_watershed(
    data: ClusterData,
    field: np.ndarray,
    seed_quantile: float,
    seed_fields: tuple[np.ndarray, ...] | None = None,
) -> dict[int, list[int]]:
    seeds: set[int] = set()
    for seed_field in seed_fields or (field,):
        threshold = float(np.quantile(seed_field, seed_quantile))
        for node in data.node_names:
            i = int(node[1:])
            neighbors = [int(n[1:]) for n in data.graph.neighbors(node)]
            if seed_field[i] >= threshold and all(seed_field[i] >= seed_field[j] for j in neighbors):
                seeds.add(i)
    if not seeds:
        seeds = {int(np.argmax(field))}
    seed_list = sorted(seeds)

    assignment: dict[int, int] = {}
    for start in range(len(data.node_names)):
        current = start
        visited: list[int] = []
        while current not in seeds and current not in visited:
            visited.append(current)
            neighbors = [int(n[1:]) for n in data.graph.neighbors(data.node_names[current])]
            uphill = [j for j in neighbors if field[j] > field[current] + 1e-12]
            if not uphill:
                break
            current = max(uphill, key=lambda j: (field[j], -j))
        if current not in seeds:
            current = min(seed_list, key=lambda seed: nx.shortest_path_length(data.graph, data.node_names[start], data.node_names[seed]))
        assignment[start] = current

    basins = {seed: [] for seed in seed_list}
    for node, seed in assignment.items():
        basins[seed].append(node)
    return basins


def basin_metrics(
    data: ClusterData,
    nodes: list[int],
    scores: dict[str, np.ndarray],
    consensus: np.ndarray,
) -> dict[str, float]:
    node_set = set(nodes)
    boundary = {
        int(neighbor[1:])
        for node in nodes
        for neighbor in data.graph.neighbors(data.node_names[node])
        if int(neighbor[1:]) not in node_set
    }
    boundary_potential = float(np.mean(consensus[list(boundary)])) if boundary else float(np.mean(consensus[nodes]))
    basin_potential = float(np.mean(consensus[nodes]))
    potential_depth = max(0.0, boundary_potential - basin_potential) / (float(np.std(consensus)) + 1e-8)
    program_dist = pairwise_distances(data.node_programs[nodes]) if len(nodes) > 1 else np.zeros((1, 1))
    positive = program_dist[program_dist > 0]
    coherence = 1.0 / (1.0 + (float(np.mean(positive)) if positive.size else 0.0))
    return {
        "basin_size": float(len(nodes)),
        "basin_source": float(np.mean(scores["source_score"][nodes])),
        "basin_potential_depth": potential_depth,
        "basin_coherence": coherence,
        "basin_field_mean": float(np.mean(scores["candidate_pool_score"][nodes])),
    }


def detect_multiscale_source_basins(
    data: ClusterData,
    scores: dict[str, np.ndarray],
    consensus: np.ndarray,
    quantiles: tuple[float, ...] = (0.70, 0.80, 0.90, 0.95),
    smoothing_steps: tuple[int, ...] = (0, 1, 2),
) -> tuple[list[int], list[dict[str, object]], np.ndarray]:
    records: list[dict[str, object]] = []
    setting_count = len(quantiles) * len(smoothing_steps)
    for steps in smoothing_steps:
        field = smooth_graph_field(data, scores["candidate_pool_score"], steps)
        seed_fields = tuple(
            smooth_graph_field(data, scores[name], steps)
            for name in ("candidate_pool_score", "source_score", "potential_score", "early_score")
        )
        for quantile in quantiles:
            setting = f"smooth={steps}|q={quantile:.2f}"
            for seed, nodes in graph_watershed(data, field, quantile, seed_fields).items():
                records.append(
                    {
                        "setting": setting,
                        "seed": seed,
                        "nodes": nodes,
                        "field_at_seed": float(scores["candidate_pool_score"][seed]),
                        **basin_metrics(data, nodes, scores, consensus),
                    }
                )

    distance = mixed_root_distance(data)
    positive = distance[distance > 0]
    match_threshold = 0.35 * (float(np.median(positive)) if positive.size else 1.0)
    groups: list[list[dict[str, object]]] = []
    for record in sorted(records, key=lambda row: -float(row["field_at_seed"])):
        matching = [
            group
            for group in groups
            if distance[int(record["seed"]), int(group[0]["seed"])] <= match_threshold
        ]
        if matching:
            matching[0].append(record)
        else:
            groups.append([record])

    stability = np.zeros(len(data.node_names), dtype=float)
    summaries: list[dict[str, object]] = []
    for basin_id, group in enumerate(groups):
        settings = {str(item["setting"]) for item in group}
        recurrence = len(settings) / setting_count
        seeds = sorted({int(item["seed"]) for item in group})
        representative = max(
            seeds,
            key=lambda seed: (
                scores["candidate_pool_score"][seed],
                scores["source_score"][seed],
                -data.local_progression[seed],
            ),
        )
        best_record = max(group, key=lambda row: float(row["basin_field_mean"]))
        stability[representative] = recurrence
        summaries.append(
            {
                "basin_id": basin_id,
                "representative": representative,
                "representative_node": data.node_names[representative],
                "recurrence": recurrence,
                "n_settings": len(settings),
                "matched_seeds": "|".join(data.node_names[seed] for seed in seeds),
                "nodes": best_record["nodes"],
                **{key: best_record[key] for key in (
                    "basin_size", "basin_source", "basin_potential_depth", "basin_coherence", "basin_field_mean"
                )},
            }
        )

    summaries.sort(key=lambda row: (-float(row["recurrence"]), -float(row["basin_field_mean"])))
    stable = [row for row in summaries if float(row["recurrence"]) >= 0.50]
    selected_summaries = stable if len(stable) >= 2 else summaries[: max(2, len(stable))]
    pool = [int(row["representative"]) for row in selected_summaries]
    for node in np.argsort(-scores["candidate_pool_score"]):
        if len(pool) >= 2:
            break
        if int(node) not in pool:
            pool.append(int(node))

    # v2.1: Spatial diversity injection — add top-scoring clusters from
    # under-represented spatial quadrants to ensure the pool covers the tissue.
    # This prevents all candidates from clustering on one side.
    # v2.1.1 fix: only supplement with clusters that have recurrence > 0,
    # i.e. appeared as a stable basin in at least one multiscale setting.
    # Clusters with recurrence=0 are not natural sources and should not be
    # promoted into the candidate pool even for spatial diversity.
    node_recurrence = {int(row["representative"]): float(row["recurrence"]) for row in summaries}
    tissue_center = data.centroids.mean(axis=0)
    tissue_diameter = float(np.max(np.linalg.norm(data.centroids - tissue_center, axis=1))) + 1e-8
    min_pool_size = max(6, int(math.sqrt(len(data.node_names))))
    spatial_radius = 0.25 * tissue_diameter
    dist_mat = mixed_root_distance(data)
    added = 0
    for node in np.argsort(-scores["candidate_pool_score"]):
        if len(pool) >= min_pool_size:
            break
        if int(node) in pool:
            continue
        # Skip clusters with zero recurrence — they are not natural sources
        if node_recurrence.get(int(node), 0.0) <= 0.0:
            continue
        # Check if this node is spatially separated from all existing pool members
        spatial_dist = np.linalg.norm(data.centroids[int(node)] - data.centroids[np.array(pool)], axis=1)
        # Add if it opens a new spatial region (far from all existing pool members)
        if len(pool) == 0 or float(np.min(spatial_dist)) > spatial_radius * 0.3:
            pool.append(int(node))
            added += 1
        # Also add if pool is still small and this node has decent score
        elif float(scores["candidate_pool_score"][int(node)]) > 0.3 and len(pool) < min_pool_size:
            too_close = float(np.min(spatial_dist)) < spatial_radius * 0.15
            if not too_close:
                pool.append(int(node))
                added += 1
    return pool, summaries, stability
    idx = [int(i) for i in np.where(candidate)[0]]
    return sorted(
        idx,
        key=lambda i: (
            -pool_score[i],
            data.local_progression[i],
            -source[i],
            consensus[i],
        ),
    )


def separation_score(data: ClusterData, roots: list[int]) -> float:
    if len(roots) <= 1:
        return 0.5
    dist = mixed_root_distance(data)
    positive = dist[dist > 0]
    median = float(np.median(positive)) if positive.size else 1.0
    vals = [dist[a, b] for idx, a in enumerate(roots) for b in roots[idx + 1 :]]
    return min(1.0, float(np.mean(vals)) / (median + 1e-8))


def top_k_separated_roots(data: ClusterData, pool: list[int], k: int, score: np.ndarray, min_roots: int = 2) -> list[int]:
    dist = mixed_root_distance(data)
    positive = dist[dist > 0]
    min_sep = 0.35 * (float(np.median(positive)) if positive.size else 1.0)

    selected: list[int] = []
    for cand in pool:
        if selected and min(dist[cand, s] for s in selected) < min_sep:
            continue
        selected.append(int(cand))

        if len(selected) >= k:
            break

    if len(selected) < min(k, min_roots):
        fallback = sorted(
            [int(i) for i in range(len(data.node_names)) if int(i) not in selected],
            key=lambda i: (
                -score[i],
                data.local_progression[i],
                -data.divergence[i],
                -data.outflow[i],
            ),
        )
        for cand in fallback:
            if selected and min(dist[cand, s] for s in selected) < min_sep:
                continue
            selected.append(int(cand))
            if len(selected) >= min(k, min_roots):
                break

    if len(selected) < min(k, min_roots):
        for cand in np.argsort(-score):
            if int(cand) not in selected:
                selected.append(int(cand))
            if len(selected) >= min(k, min_roots):
                break
    return selected[:k]


def root_result_for_assignment(
    data: ClusterData,
    roots: list[str],
    assignment: dict[str, str],
    root_score: np.ndarray,
    confidence: np.ndarray,
) -> RootResult:
    region = np.full(len(data.node_names), -1, dtype=int)
    root_to_region = {root: rid for rid, root in enumerate(roots)}
    for node, root in assignment.items():
        if root in root_to_region:
            region[int(node[1:])] = root_to_region[root]
    candidate = np.zeros(len(data.node_names), dtype=bool)
    for root in roots:
        candidate[int(root[1:])] = True
        region[int(root[1:])] = root_to_region[root]
    return RootResult(
        dataset=data.name,
        method="adaptive_sequential_causal_potential_msf",
        root_score=root_score,
        candidate=candidate,
        region=region,
        confidence=confidence,
        roots=roots,
        diagnostics={},
    )


def adaptive_root_number_search(
    data: ClusterData,
    pool: list[int],
    scores: dict[str, np.ndarray],
    potential_reliability: float,
    min_roots: int = 2,
    lambda_k: float = 0.0,
    lambda_h: float = 0.03,
    seed: int = 7100,
) -> tuple[list[str], list[dict[str, object]], dict[str, float]]:
    pool_score = scores["candidate_pool_score"]
    confidence = np.asarray(scores.get("basin_stability_score", normalize01(pool_score)), dtype=float)
    # Evaluate every stable source-basin candidate.  Root count is selected by
    # evidence, with no hard maximum and no sqrt(n)/10 cap.
    kmax = len(pool)
    kmax = max(min_roots, kmax)
    rows: list[dict[str, object]] = []
    best: tuple[float, list[str], dict[str, float]] | None = None
    seen_root_sets: set[tuple[str, ...]] = set()
    for k in range(min_roots, kmax + 1):
        root_idx = top_k_separated_roots(data, pool, k, pool_score, min_roots=min_roots)
        roots = [data.node_names[i] for i in root_idx]
        key = tuple(roots)
        if key in seen_root_sets or len(roots) < min_roots:
            continue
        seen_root_sets.add(key)
        edges, distances, assignment, _ = msf_paths(data, roots)
        tree_scores, _ = score_msf_tree(data, roots, edges, distances, assignment, seed=seed + k)
        root_result = root_result_for_assignment(data, roots, assignment, pool_score, confidence)
        root_eval = root_metrics(data, root_result)
        q_root = float(root_eval["root_discovery_score"])
        q_cvtme = float(tree_scores["cvTME_score"])
        k_penalty = lambda_k * len(roots) / math.sqrt(max(1, len(data.node_names)))
        potential_residual_penalty = lambda_h * (1.0 - potential_reliability)
        # Spatial coverage penalty: roots should not all cluster on one side
        root_idx_arr = np.asarray([int(r[1:]) for r in roots], dtype=int)
        root_center = data.centroids[root_idx_arr].mean(axis=0)
        tissue_center = data.centroids.mean(axis=0)
        tissue_diameter = float(np.max(np.linalg.norm(data.centroids - tissue_center, axis=1))) + 1e-8
        spatial_bias = float(np.linalg.norm(root_center - tissue_center)) / tissue_diameter
        # v2.1: Pairwise spatial spread — penalize roots that are too close together
        pairwise_spread = 0.0
        if len(root_idx_arr) > 1:
            pw_dist = np.linalg.norm(
                data.centroids[root_idx_arr][:, None] - data.centroids[root_idx_arr][None, :], axis=2
            )
            min_dist = float(np.min(pw_dist[pw_dist > 0])) if pw_dist.size > 1 else 0.0
            pairwise_spread = 1.0 - min(min_dist / tissue_diameter, 1.0)
        lambda_coverage = 0.25  # v2.1: increased from 0.06 to make spatial bias matter
        lambda_spread = 0.20    # v2.1: pairwise spread penalty weight
        coverage_penalty = lambda_coverage * spatial_bias + lambda_spread * pairwise_spread

        objective = (
            SPATIAL_INTERNAL_WEIGHTS["root"] * q_root
            + SPATIAL_INTERNAL_WEIGHTS["tree"] * q_cvtme
            - k_penalty
            - potential_residual_penalty
            - coverage_penalty
        )
        row = {
            "K": len(roots),
            "roots": "|".join(roots),
            "Q_root": q_root,
            "Q_cvTME": q_cvtme,
            "objective_scope": "internal_root_tree_only",
            "K_penalty": k_penalty,
            "potential_residual_penalty": potential_residual_penalty,
            "spatial_bias": spatial_bias,
            "pairwise_spread": pairwise_spread,
            "coverage_penalty": coverage_penalty,
            "objective_J": objective,
            "tree_quality_score": tree_scores["tree_quality_score"],
            "cvTME_edge": tree_scores["cvTME_edge"],
            "cvTME_direction": tree_scores["cvTME_direction"],
            "cvTME_absorption": tree_scores["cvTME_absorption"],
            "cvTME_convergence": tree_scores["cvTME_convergence"],
            "cvTME_topology": tree_scores["cvTME_topology"],
        }
        rows.append(row)
        if best is None or objective > best[0]:
            best = (objective, roots, row)
    if best is None:
        fallback = [data.node_names[i] for i in top_k_separated_roots(data, pool or list(range(len(data.node_names))), min_roots, pool_score, min_roots=min_roots)]
        return fallback, rows, {"objective_J": 0.0}
    return best[1], rows, best[2]


def assign_potential_basins(data: ClusterData, roots: list[str], consensus: np.ndarray) -> dict[str, str]:
    root_idx = [int(r[1:]) for r in roots]
    assignment: dict[str, str] = {}
    for node in data.node_names:
        cur = int(node[1:])
        visited = set()
        while cur not in root_idx and cur not in visited:
            visited.add(cur)
            neigh = [int(n[1:]) for n in data.graph.neighbors(data.node_names[cur])]
            downhill = [
                j
                for j in neigh
                if consensus[j] <= consensus[cur]
                and data.local_progression[j] <= data.local_progression[cur] + 0.20
            ]
            if not downhill:
                break
            cur = min(downhill, key=lambda j: (consensus[j], data.local_progression[j]))
        if cur in root_idx:
            assignment[node] = data.node_names[cur]
        else:
            nearest = min(root_idx, key=lambda r: np.linalg.norm(data.centroids[int(node[1:])] - data.centroids[r]))
            assignment[node] = data.node_names[nearest]
    return assignment


def summarize_final_basins(
    data: ClusterData,
    roots: list[str],
    assignment: dict[str, str],
    scores: dict[str, np.ndarray],
    consensus: np.ndarray,
    stability: np.ndarray,
) -> tuple[list[dict[str, object]], dict[str, str]]:
    program_names = ["Metabolic", "Immune", "Stromal", "Angiogenic"]
    rows: list[dict[str, object]] = []
    root_types: dict[str, str] = {}
    for root in roots:
        nodes = [int(node[1:]) for node, assigned in assignment.items() if assigned == root]
        if not nodes:
            nodes = [int(root[1:])]
        programs = np.mean(data.node_programs[nodes], axis=0)

        # Data-driven root typing: prefer coarse composition if available
        if data.coarse_composition is not None and data.coarse_composition.shape[1] > 0:
            coarse_avg = np.mean(data.coarse_composition[nodes], axis=0)
            coarse_order = np.argsort(-coarse_avg)
            top_frac = float(coarse_avg[coarse_order[0]])
            second_frac = float(coarse_avg[coarse_order[1]]) if len(coarse_order) > 1 else 0.0
            if top_frac - second_frac < 0.15 and len(coarse_order) > 1:
                root_type = f"{data.coarse_names[coarse_order[0]]}+{data.coarse_names[coarse_order[1]]}"
            else:
                root_type = data.coarse_names[coarse_order[0]]
            root_type = f"{root_type}-like"
        else:
            # Fallback to program-based typing
            order = np.argsort(-programs)
            spread = float(np.max(programs) - np.min(programs)) + 1e-8
            if len(order) > 1 and float(programs[order[0]] - programs[order[1]]) / spread < 0.20:
                root_type = f"Mixed:{program_names[order[0]]}+{program_names[order[1]]}"
            else:
                root_type = program_names[order[0]]
        root_types[root] = root_type
        metrics = basin_metrics(data, nodes, scores, consensus)
        rows.append(
            {
                "root": root,
                "root_type": root_type,
                "basin_nodes": "|".join(data.node_names[node] for node in nodes),
                "root_recurrence": float(stability[int(root[1:])]),
                "progression_uncertainty": float(np.mean(data.progression_uncertainty[nodes])),
                **metrics,
                **{f"program_{name.lower()}": float(programs[i]) for i, name in enumerate(program_names)},
                **({f"coarse_{data.coarse_names[j]}": float(coarse_avg[j]) for j in range(len(data.coarse_names))} if data.coarse_composition is not None and data.coarse_composition.shape[1] > 0 else {}),
            }
        )
    return rows, root_types


def plot_root_map(
    path: Path,
    data: ClusterData,
    roots: list[str],
    consensus: np.ndarray,
    root_types: dict[str, str] | None = None,
) -> None:
    rng = np.random.default_rng(17)
    max_points = 30000
    idx = rng.choice(data.spatial.shape[0], size=max_points, replace=False) if data.spatial.shape[0] > max_points else np.arange(data.spatial.shape[0])
    root_idx = [int(root[1:]) for root in roots]
    fig, ax = plt.subplots(figsize=(8.2, 7.0))
    ax.scatter(data.spatial[idx, 0], data.spatial[idx, 1], s=0.12, c="#D8DEE6", alpha=0.30, linewidths=0)
    ax.scatter(
        data.centroids[:, 0],
        data.centroids[:, 1],
        c=1.0 - consensus,
        cmap="viridis",
        s=42,
        edgecolors="white",
        linewidths=0.35,
        zorder=3,
    )
    ax.scatter(data.centroids[root_idx, 0], data.centroids[root_idx, 1], marker="*", s=230, c="#D55E00", edgecolors="black", linewidths=0.6, zorder=5)
    for root in roots:
        i = int(root[1:])
        label = root if not root_types else f"{root}\n{root_types.get(root, '')}"
        ax.text(data.centroids[i, 0], data.centroids[i, 1], label, fontsize=7, weight="bold", color="#1B1B1B", zorder=6)
    ax.set_aspect("equal", adjustable="box")
    ax.invert_yaxis()
    ax.axis("off")
    ax.set_title(data.name + " / Multi-scale source-basin roots")
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def run(configs: list[dict[str, object]], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_rows: list[dict[str, object]] = []
    for idx, config in enumerate(configs):
        data, _ = load_cluster_data(config)
        consensus, poisson, hodge, potential_reliability, potential_residual = consensus_source_potential(data)
        score_parts = candidate_scores(data, consensus)
        pool, basin_summaries, basin_stability = detect_multiscale_source_basins(
            data, score_parts, consensus
        )
        score_parts["basin_stability_score"] = basin_stability
        roots, search_rows, best_search = adaptive_root_number_search(
            data,
            pool,
            score_parts,
            potential_reliability,
            seed=7100 + 100 * idx,
        )
        basin_assignment = assign_potential_basins(data, roots, consensus)
        basin_rows, root_types = summarize_final_basins(
            data, roots, basin_assignment, score_parts, consensus, basin_stability
        )
        edges, distances, assignment, _ = msf_paths(data, roots)
        scores, tree = score_msf_tree(data, roots, edges, distances, assignment, seed=7100 + idx)

        dataset_dir = output_dir / data.name / "sequential_causal_potential_msf"
        dataset_dir.mkdir(parents=True, exist_ok=True)
        candidate_rows = []
        basin_by_representative = {
            int(row["representative"]): row for row in basin_summaries
        }
        for i, node in enumerate(data.node_names):
            basin = basin_by_representative.get(i, {})
            candidate_rows.append(
                {
                    "cluster": node,
                    "x": float(data.centroids[i, 0]),
                    "y": float(data.centroids[i, 1]),
                    "early_score": float(score_parts["early_score"][i]),
                    "source_score": float(score_parts["source_score"][i]),
                    "poisson_potential_score": float(1.0 - normalize01(poisson)[i]),
                    "hodge_potential_score": float(1.0 - normalize01(hodge)[i]),
                    "consensus_potential_score": float(score_parts["potential_score"][i]),
                    "potential_reliability": potential_reliability,
                    "prior_score": float(score_parts["prior_score"][i]),
                    "density_score": float(score_parts["density_score"][i]),
                    "candidate_pool_score": float(score_parts["candidate_pool_score"][i]),
                    "basin_stability_score": float(basin_stability[i]),
                    "progression_uncertainty": float(data.progression_uncertainty[i]),
                    **{
                        f"progression_{name}": float(values[i])
                        for name, values in data.progression_components.items()
                    },
                    "basin_potential_depth": basin.get("basin_potential_depth", np.nan),
                    "basin_coherence": basin.get("basin_coherence", np.nan),
                    "in_candidate_pool": int(i in set(pool)),
                    "selected_root": int(node in roots),
                }
            )
        write_csv(dataset_dir / "candidate_roots.csv", candidate_rows)
        write_csv(
            dataset_dir / "multiscale_source_basins.csv",
            [
                {
                    **{key: value for key, value in row.items() if key != "nodes"},
                    "nodes": "|".join(data.node_names[int(node)] for node in row["nodes"]),
                }
                for row in basin_summaries
            ],
        )
        write_csv(dataset_dir / "root_basin_summary.csv", basin_rows)
        write_csv(dataset_dir / "adaptive_root_number_search.csv", search_rows)
        write_tree_edges(dataset_dir / "msf_tree_edges.csv", data, edges, assignment, tree)
        plot_tree(dataset_dir / "msf_tree.png", data, roots, edges, tree)
        plot_root_map(dataset_dir / "root_map.png", data, roots, consensus, root_types)
        write_csv(
            dataset_dir / "selected_roots.csv",
            [
                {
                    "root_id": root,
                    "x": float(data.centroids[int(root[1:]), 0]),
                    "y": float(data.centroids[int(root[1:]), 1]),
                    "root_type": root_types.get(root, ""),
                }
                for root in roots
            ],
        )
        (dataset_dir / "method_metadata.json").write_text(
            json.dumps(
                {
                    "method_name": "adaptive_sequential_causal_potential_msf",
                    "algorithm_name": ALGORITHM_NAME,
                    "algorithm_version": ALGORITHM_VERSION,
                    "root_source": "method_native",
                    "root_source_confirmed": True,
                    "tree_source": "evaluator_constructed_msf",
                    "output_level": "cluster",
                    "source_h5ad": str(Path(config["h5ad"]).resolve()),
                    "cluster_count_mode": "unbounded_data_adaptive",
                    "cluster_threshold": float(config.get("cluster_threshold", 1.5)),
                    "roots": roots,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        root_idx = [int(root[1:]) for root in roots]
        confidence = basin_stability
        final_result = root_result_for_assignment(data, roots, basin_assignment, score_parts["candidate_pool_score"], confidence)
        root_eval = root_metrics(data, final_result)
        root_discovery_score = root_eval["root_discovery_score"]
        legacy_combined = 0.40 * root_discovery_score + 0.60 * scores["cvTME_score"]
        root_count_penalty = 0.0
        combined = (
            0.4375 * root_discovery_score
            + 0.5625 * scores["cvTME_score"]
            - root_count_penalty
        )

        node_rows = []
        for i, node in enumerate(data.node_names):
            node_rows.append(
                {
                    "node": node,
                    "x": float(data.centroids[i, 0]),
                    "y": float(data.centroids[i, 1]),
                    "consensus_source_potential": float(consensus[i]),
                    "source_score": float(1.0 - consensus[i]),
                    "candidate_pool_score": float(score_parts["candidate_pool_score"][i]),
                    "poisson_potential": float(poisson[i]),
                    "hodge_potential": float(hodge[i]),
                    "potential_reliability": potential_reliability,
                    "potential_residual": potential_residual,
                    "local_progression": float(data.local_progression[i]),
                    "progression_uncertainty": float(data.progression_uncertainty[i]),
                    "basin_stability_score": float(basin_stability[i]),
                    "outflow": float(data.outflow[i]),
                    "inflow": float(data.inflow[i]),
                    "divergence": float(data.divergence[i]),
                    "basin_root": basin_assignment[node],
                    "selected_root": int(node in roots),
                }
            )
        write_csv(dataset_dir / "sequential_root_scores.csv", node_rows)

        row = {
            "dataset": data.name,
            "method": "adaptive_sequential_causal_potential_msf",
            "algorithm_name": ALGORITHM_NAME,
            "algorithm_version": ALGORITHM_VERSION,
            "roots": "|".join(roots),
            "n_nodes": len(data.node_names),
            "n_edges": len(edges),
            "adaptive_objective_J": best_search.get("objective_J", np.nan),
            "adaptive_K_penalty": best_search.get("K_penalty", np.nan),
            "potential_reliability": potential_reliability,
            "potential_residual": potential_residual,
            **root_eval,
            "combined_root_cvTME_score": combined,
            "Q_spatial_root_tree_custom": combined,
            "root_count_penalty": root_count_penalty,
            "legacy_combined_40_60": legacy_combined,
            **scores,
        }
        summary_rows.append(row)
        write_csv(dataset_dir / "sequential_tree_scores.csv", [row])
    write_csv(output_dir / "sequential_method_summary.csv", summary_rows)


def configs_from_args(args) -> list[dict[str, object]]:
    """Build dataset configs from explicit --h5ad arguments (no preset paths)."""
    return [{"name": path.stem, "h5ad": path, "cluster_threshold": args.cluster_threshold} for path in args.h5ad]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="AMCP-Root Finder v2.1 Sequential — all input paths must be specified explicitly."
    )
    parser.add_argument("--h5ad", type=Path, nargs="+", required=True,
                        help="One or more H5AD files to process.")
    parser.add_argument("--output_dir", type=Path, required=True,
                        help="Output directory for results.")
    parser.add_argument("--cluster-threshold", type=float, default=1.5,
                        help="BIRCH feature-radius threshold; cluster count is not specified.")
    args = parser.parse_args()
    run(configs_from_args(args), args.output_dir)
    print(f"Wrote sequential causal-potential MSF outputs to {args.output_dir}")


if __name__ == "__main__":
    main()
