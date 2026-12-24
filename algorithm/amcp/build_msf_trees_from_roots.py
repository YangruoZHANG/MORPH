from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

try:
    from .cvtme_tree_score import DEFAULT_COMPONENT_WEIGHTS, TreeResult, evaluate_tree, random_null_trees
    from .root_discovery_benchmark import (
        DATASETS,
        XENIUM_CANCER_DATASETS,
        ClusterData,
        build_msf_tree,
        load_cluster_data,
        score_tree,
    )
except ImportError:  # Direct script execution from this folder.
    from cvtme_tree_score import DEFAULT_COMPONENT_WEIGHTS, TreeResult, evaluate_tree, random_null_trees
    from root_discovery_benchmark import (
    DATASETS,
    XENIUM_CANCER_DATASETS,
    ClusterData,
    build_msf_tree,
    load_cluster_data,
    score_tree,
)


METHODS = ["prior", "local", "outflow", "potential", "hodge", "ensemble"]


def cvtme_component_weights(evaluation_mode: str) -> dict[str, float]:
    weights = dict(DEFAULT_COMPONENT_WEIGHTS)
    if evaluation_mode == "build_coupled_internal":
        weights["edge"] = 0.0
    return weights


def read_csv_dicts(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys())
    with path.open("w", encoding="utf-8-sig", newline="",) as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            out = {}
            for key in fields:
                value = row.get(key, "")
                out[key] = f"{value:.6f}" if isinstance(value, float) else value
            writer.writerow(out)


def load_roots(root_dir: Path) -> dict[tuple[str, str], list[str]]:
    rows = read_csv_dicts(root_dir / "selected_root_nodes.csv")
    grouped: dict[tuple[str, str], list[str]] = {}
    for row in rows:
        key = (row["dataset"], row["method"])
        grouped.setdefault(key, []).append(row["root"])
    return grouped


def load_root_summary(root_dir: Path) -> dict[tuple[str, str], dict[str, str]]:
    return {(row["dataset"], row["method"]): row for row in read_csv_dicts(root_dir / "method_summary.csv")}


def normalize01(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=float).copy()
    finite = np.isfinite(arr)
    if not np.any(finite):
        return np.zeros_like(arr)
    arr[~finite] = np.max(arr[finite])
    lo = float(np.min(arr))
    hi = float(np.max(arr))
    if hi <= lo:
        return np.zeros_like(arr)
    return (arr - lo) / (hi - lo)


def msf_paths(data: ClusterData, roots: list[str]) -> tuple[list[tuple[str, str]], dict[str, float], dict[str, str], dict[str, list[str]]]:
    mst = nx.minimum_spanning_tree(data.graph, weight="weight")
    best_dist: dict[str, float] = {}
    best_path: dict[str, list[str]] = {}
    assignment: dict[str, str] = {}
    for root in roots:
        lengths, paths = nx.single_source_dijkstra(mst, root, weight="weight")
        for node, dist in lengths.items():
            if node not in best_dist or dist < best_dist[node]:
                best_dist[node] = float(dist)
                best_path[node] = paths[node]
                assignment[node] = root
    edges: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for path in best_path.values():
        for src, dst in zip(path[:-1], path[1:]):
            if (src, dst) not in seen:
                edges.append((src, dst))
                seen.add((src, dst))
    return edges, best_dist, assignment, best_path


def candidate_edges(data: ClusterData) -> list[tuple[int, int]]:
    out: set[tuple[int, int]] = set()
    for src, dst in data.graph.edges:
        i = int(src[1:])
        j = int(dst[1:])
        out.add((i, j))
        out.add((j, i))
    return sorted(out)


def to_tree_result(data: ClusterData, roots: list[str], edges: list[tuple[str, str]], distances: dict[str, float], assignment: dict[str, str]) -> TreeResult:
    n = len(data.node_names)
    root_idx = [int(root[1:]) for root in roots]
    edge_idx = sorted({(int(src[1:]), int(dst[1:])) for src, dst in edges})
    root_assignment = {int(node[1:]): int(root[1:]) for node, root in assignment.items()}
    for root in root_idx:
        root_assignment[root] = root
    pseudotime = np.asarray([distances.get(node, np.inf) for node in data.node_names], dtype=float)
    return TreeResult(n, edge_idx, root_idx, root_assignment, normalize01(pseudotime))


def score_msf_tree(
    data: ClusterData,
    roots: list[str],
    edges: list[tuple[str, str]],
    distances: dict[str, float],
    assignment: dict[str, str],
    seed: int,
    s_eval: np.ndarray | None = None,
    edge_evaluation_mode: str | None = None,
) -> tuple[dict[str, float], TreeResult]:
    simple = score_tree(data, roots)
    tree = to_tree_result(data, roots, edges, distances, assignment)
    candidates = candidate_edges(data)
    nulls = random_null_trees(candidates, n_edges=len(tree.edges), n_null=250, seed=seed)
    evaluation_strength = data.strength if s_eval is None else np.asarray(s_eval, dtype=float)
    evaluation_mode = edge_evaluation_mode or (
        "build_coupled_internal" if s_eval is None else "external_or_held_out"
    )
    component_weights = cvtme_component_weights(evaluation_mode)
    cv = evaluate_tree(
        tree,
        evaluation_strength,
        candidate_edges=candidates,
        null_trees=nulls,
        positions=data.centroids,
        direction_pseudotime=data.local_progression,
        component_weights=component_weights,
    )
    scored = {
        **simple,
        "Q_MSF_lite": simple["tree_quality_score"],
        "cvTME_score": cv.total,
        "Q_cvTME_internal": cv.total,
        "cvTME_edge": cv.components.get("edge", np.nan),
        "cvTME_direction": cv.components.get("direction", np.nan),
        "cvTME_absorption": cv.components.get("absorption", np.nan),
        "cvTME_convergence": cv.components.get("convergence", np.nan),
        "cvTME_topology": cv.components.get("topology", np.nan),
        "edge_evaluation_mode": evaluation_mode,
        "edge_in_internal_score": int(component_weights["edge"] > 0.0),
        "direction_evaluation_mode": "local_progression_internal",
    }
    return scored, tree


def write_tree_edges(path: Path, data: ClusterData, edges: list[tuple[str, str]], assignment: dict[str, str], tree: TreeResult) -> None:
    rows: list[dict[str, object]] = []
    for src, dst in edges:
        i = int(src[1:])
        j = int(dst[1:])
        rows.append(
            {
                "source": src,
                "target": dst,
                "source_root": assignment.get(src, src),
                "target_root": assignment.get(dst, dst),
                "source_x": float(data.centroids[i, 0]),
                "source_y": float(data.centroids[i, 1]),
                "target_x": float(data.centroids[j, 0]),
                "target_y": float(data.centroids[j, 1]),
                "edge_strength": float(data.strength[i, j]),
                "source_progression": float(data.local_progression[i]),
                "target_progression": float(data.local_progression[j]),
                "source_pseudotime": float(tree.pseudotime[i]),
                "target_pseudotime": float(tree.pseudotime[j]),
            }
        )
    write_csv(path, rows)


def plot_tree(path: Path, data: ClusterData, roots: list[str], edges: list[tuple[str, str]], tree: TreeResult, random_state: int = 17) -> None:
    rng = np.random.default_rng(random_state)
    max_points = 30000
    idx = rng.choice(data.spatial.shape[0], size=max_points, replace=False) if data.spatial.shape[0] > max_points else np.arange(data.spatial.shape[0])
    root_idx = [int(root[1:]) for root in roots]

    fig, ax = plt.subplots(figsize=(8.2, 7.0))
    ax.scatter(data.spatial[idx, 0], data.spatial[idx, 1], s=0.12, c="#D8DEE6", alpha=0.30, linewidths=0)
    node_colors = tree.pseudotime
    ax.scatter(data.centroids[:, 0], data.centroids[:, 1], c=node_colors, cmap="viridis", s=38, edgecolors="white", linewidths=0.35, zorder=3)
    for src, dst in edges:
        i = int(src[1:])
        j = int(dst[1:])
        ax.plot(
            [data.centroids[i, 0], data.centroids[j, 0]],
            [data.centroids[i, 1], data.centroids[j, 1]],
            color="#263238",
            alpha=0.58,
            linewidth=0.7 + 1.8 * float(data.strength[i, j]),
            zorder=2,
        )
    ax.scatter(data.centroids[root_idx, 0], data.centroids[root_idx, 1], marker="*", s=210, c="#D55E00", edgecolors="black", linewidths=0.6, zorder=5)
    for root in roots:
        i = int(root[1:])
        ax.text(data.centroids[i, 0], data.centroids[i, 1], root, fontsize=8, weight="bold", color="#1B1B1B", zorder=6)
    ax.set_aspect("equal", adjustable="box")
    ax.invert_yaxis()
    ax.axis("off")
    ax.set_title(path.parent.parent.name + " / " + path.parent.name + " MSF tree")
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def compose_dataset_tree_maps(dataset_dir: Path) -> None:
    images = []
    labels = []
    for method in METHODS:
        image_path = dataset_dir / method / "msf_tree.png"
        if image_path.exists():
            images.append(plt.imread(image_path))
            labels.append(method)
    if not images:
        return
    ncols = 3
    nrows = (len(images) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 4.8 * nrows))
    axes = axes.ravel() if hasattr(axes, "ravel") else [axes]
    for ax, image, label in zip(axes, images, labels):
        ax.imshow(image)
        ax.set_title(label)
        ax.axis("off")
    for ax in axes[len(images):]:
        ax.axis("off")
    fig.suptitle(dataset_dir.name + " MSF trees", fontsize=16)
    fig.tight_layout()
    fig.savefig(dataset_dir / "compare_all_method_msf_trees.png", dpi=180)
    fig.savefig(dataset_dir / "compare_all_method_msf_trees.pdf")
    plt.close(fig)


def run_root_dir(root_dir: Path, output_dir: Path, configs: list[dict[str, object]]) -> None:
    roots_by_method = load_roots(root_dir)
    root_summary = load_root_summary(root_dir)
    all_scores: list[dict[str, object]] = []

    for dataset_idx, config in enumerate(configs):
        data, _ = load_cluster_data(config)
        dataset_dir = output_dir / data.name
        dataset_dir.mkdir(parents=True, exist_ok=True)
        for method_idx, method in enumerate(METHODS):
            roots = roots_by_method.get((data.name, method), [])
            if not roots:
                continue
            edges, distances, assignment, _ = msf_paths(data, roots)
            scores, tree = score_msf_tree(data, roots, edges, distances, assignment, seed=3100 + dataset_idx * 100 + method_idx)
            method_dir = dataset_dir / method
            method_dir.mkdir(parents=True, exist_ok=True)
            write_tree_edges(method_dir / "msf_tree_edges.csv", data, edges, assignment, tree)
            plot_tree(method_dir / "msf_tree.png", data, roots, edges, tree)

            root_row = root_summary.get((data.name, method), {})
            root_discovery_score = float(root_row.get("root_discovery_score", "nan"))
            legacy_combined = (
                0.40 * root_discovery_score + 0.60 * scores["cvTME_score"]
                if np.isfinite(root_discovery_score)
                else scores["cvTME_score"]
            )
            root_count_penalty = 0.04 * len(roots) / math.sqrt(max(1, len(data.node_names)))
            spatial_score = (
                0.4375 * root_discovery_score
                + 0.5625 * scores["cvTME_score"]
                - root_count_penalty
                if np.isfinite(root_discovery_score)
                else scores["cvTME_score"] - root_count_penalty
            )
            row: dict[str, object] = {
                "dataset": data.name,
                "method": method,
                "roots": "|".join(roots),
                "n_nodes": len(data.node_names),
                "n_edges": len(edges),
                "root_final_benchmark_score": float(root_row.get("final_benchmark_score", "nan")),
                "root_discovery_score": root_discovery_score,
                "root_internal_tree_quality_score": float(root_row.get("tree_quality_score", "nan")),
                "combined_root_cvTME_score": float(np.clip(spatial_score, 0.0, 1.0)),
                "Q_spatial_root_tree_custom": float(np.clip(spatial_score, 0.0, 1.0)),
                "root_count_penalty": root_count_penalty,
                "legacy_combined_40_60": float(legacy_combined),
                **scores,
            }
            all_scores.append(row)
            write_csv(method_dir / "msf_tree_scores.csv", [row])
        compose_dataset_tree_maps(dataset_dir)

    all_scores.sort(key=lambda row: (str(row["dataset"]), -float(row["combined_root_cvTME_score"])))
    write_csv(output_dir / "all_msf_tree_scores.csv", all_scores)

    summary_rows: list[dict[str, object]] = []
    for dataset in sorted({str(row["dataset"]) for row in all_scores}):
        rows = [row for row in all_scores if row["dataset"] == dataset]
        best = max(rows, key=lambda row: float(row["combined_root_cvTME_score"]))
        summary_rows.append(
            {
                "dataset": dataset,
                "best_method": best["method"],
                "best_roots": best["roots"],
                "best_combined_root_cvTME_score": best["combined_root_cvTME_score"],
                "best_cvTME_score": best["cvTME_score"],
                "best_root_discovery_score": best["root_discovery_score"],
            }
        )
    write_csv(output_dir / "best_msf_tree_by_dataset.csv", summary_rows)


def configs_for_preset(preset: str) -> list[dict[str, object]]:
    if preset == "gse":
        return DATASETS
    if preset == "xenium_cancer":
        return XENIUM_CANCER_DATASETS
    raise ValueError(preset)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--preset", choices=["gse", "xenium_cancer"], required=True)
    args = parser.parse_args()
    run_root_dir(args.root_dir, args.output_dir, configs_for_preset(args.preset))
    print(f"Wrote MSF trees and scores to {args.output_dir}")


if __name__ == "__main__":
    main()
