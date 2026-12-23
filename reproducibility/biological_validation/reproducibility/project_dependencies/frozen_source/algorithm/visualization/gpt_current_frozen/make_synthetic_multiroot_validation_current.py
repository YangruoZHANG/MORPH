#!/usr/bin/env python3
"""Current frozen synthetic multiroot validation figure for sim_K2_sep.

The visual grammar matches the previous a-e synthetic figure, but the prediction is
read from the current P4 frozen branch-scale T0 rather than a superseded final tree.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import networkx as nx

from nicheforest_viz_common import (
    RED, BLUE, GREEN, ORANGE, TEAL, PURPLE, GRAY, LIGHT, INK,
    ROOT_COLORS, setup_style, locate_package_root, ensure_output, save_figure,
    read_h5ad, clean_axis, panel_title,
)


def dominant_assignment(nodes: pd.DataFrame, n_nodes: int) -> pd.DataFrame:
    frame = nodes.sort_values(["node_id", "membership", "root_id"], ascending=[True, False, True], kind="mergesort")
    frame = frame.drop_duplicates("node_id").set_index("node_id").reindex(np.arange(n_nodes))
    return frame


def layered_layout(graph: nx.DiGraph, roots: list[str]) -> dict[str, tuple[float, float]]:
    if graph.number_of_nodes() == 0:
        return {}
    roots = [r for r in roots if r in graph]
    if not roots:
        roots = [next(iter(graph.nodes))]
    depth = {r: 0 for r in roots}
    queue = list(roots)
    while queue:
        u = queue.pop(0)
        for v in graph.successors(u):
            if v not in depth or depth[v] > depth[u] + 1:
                depth[v] = depth[u] + 1
                queue.append(v)
    for node in graph.nodes:
        depth.setdefault(node, max(depth.values(), default=0) + 1)
    by_depth: dict[int, list[str]] = {}
    for node, d in depth.items():
        by_depth.setdefault(d, []).append(node)
    pos = {}
    for d, nodes in sorted(by_depth.items()):
        nodes = sorted(nodes)
        ys = np.linspace(1, -1, len(nodes)) if len(nodes) > 1 else [0]
        for node, y in zip(nodes, ys):
            pos[node] = (float(d), float(y))
    return pos


def truth_graph(truth: pd.DataFrame) -> nx.DiGraph:
    g = nx.DiGraph()
    if "from" not in truth.columns or "to" not in truth.columns:
        raise ValueError(f"milestone_network must contain from/to columns, got {list(truth.columns)}")
    for _, row in truth.iterrows():
        g.add_edge(str(row["from"]), str(row["to"]))
    return g


def predicted_state_graph(state_edges: pd.DataFrame) -> tuple[nx.DiGraph, list[str]]:
    g = nx.DiGraph()
    roots = []
    for root_id, part in state_edges.groupby("root_id", sort=True):
        rid = str(root_id)
        root_node = f"{rid}:root"
        roots.append(root_node)
        g.add_node(root_node)
        for row in part.itertuples(index=False):
            u = f"{rid}:{row.source_state}"
            v = f"{rid}:{row.target_state}"
            g.add_edge(u, v)
    return g, roots


def make_figure(package_root: Path, output: Path) -> Path:
    run = package_root / "results/NicheForest_paper_frozen_candidate/P4_root_conditioned_benchmark/runs/sim_K2_sep"
    source = read_h5ad(
        run / "nicheforest_inputs/metacell_adata.h5ad",
        obs_columns=["origin", "branch", "source_cell_id"],
        uns_keys=["milestone_network", "roots", "start_ids", "sim_name"],
    )
    coords = np.asarray(source["obsm"]["spatial"], dtype=float)
    obs = source["obs"].reset_index(drop=True)
    n = len(obs)

    phase_a = run / "nicheforest_run/phase_a"
    nodes = pd.read_csv(phase_a / "T0_STATE_NODE_ASSIGNMENTS.csv")
    state_edges = pd.read_csv(phase_a / "T0_STATE_BACKBONE_EDGES.csv")
    fine_edges = pd.read_csv(phase_a / "T0_FINE_TRAJECTORY_EDGES.csv")
    dom = dominant_assignment(nodes, n)

    fig = plt.figure(figsize=(12.8, 11.0), dpi=300, facecolor="white")
    outer = fig.add_gridspec(3, 2, height_ratios=[1.0, 1.0, 1.05], hspace=0.42, wspace=0.22,
                             left=0.055, right=0.965, top=0.91, bottom=0.055)
    ax_a = fig.add_subplot(outer[0, 0])
    ax_b = fig.add_subplot(outer[0, 1])
    ax_c = fig.add_subplot(outer[1, 0])
    ax_d = fig.add_subplot(outer[1, 1])
    ax_e = fig.add_subplot(outer[2, :])

    # A Ground-truth origins.
    origin_vals = obs["origin"].astype(str)
    origin_palette = {v: c for v, c in zip(sorted(origin_vals.unique()), [ORANGE, BLUE, GREEN, PURPLE])}
    for origin, idx in origin_vals.groupby(origin_vals).groups.items():
        ii = np.asarray(list(idx), dtype=int)
        ax_a.scatter(coords[ii, 0], coords[ii, 1], s=8.5, color=origin_palette[origin], alpha=0.75,
                     linewidths=0, label=f"Origin {origin}")
    clean_axis(ax_a, equal=True)
    ax_a.legend(loc="upper right", frameon=False, markerscale=1.2)
    panel_title(ax_a, "a", "Ground-truth origins", fontsize=9.2)

    # B Predicted branches and roots from current T0.
    branch = dom.branch_id.astype(str).fillna("unassigned")
    branches = sorted(branch.unique())
    cmap = plt.cm.tab20(np.linspace(0, 1, max(2, len(branches))))
    bmap = {b: cmap[i] for i, b in enumerate(branches)}
    for b in branches:
        idx = np.flatnonzero(branch.to_numpy() == b)
        ax_b.scatter(coords[idx, 0], coords[idx, 1], s=8.0, color=bmap[b], alpha=0.68, linewidths=0)
    roots = nodes[nodes.is_root.astype(bool)].drop_duplicates(["root_id", "node_id"])
    for root_id, part in roots.groupby("root_id"):
        idx = int(part.iloc[0].node_id)
        ax_b.scatter(coords[idx, 0], coords[idx, 1], marker="*", s=105,
                     color=ROOT_COLORS.get(str(root_id), RED), edgecolor="white", linewidth=0.8, zorder=6)
        ax_b.text(coords[idx, 0], coords[idx, 1], f"  {root_id}", fontsize=6.4, weight="bold", va="center")
    clean_axis(ax_b, equal=True)
    panel_title(ax_b, "b", "Predicted branches and roots", fontsize=9.2)

    # C Dominant-root current T0 pseudotime.
    pt = pd.to_numeric(dom.pseudotime, errors="coerce").to_numpy(float)
    sc = ax_c.scatter(coords[:, 0], coords[:, 1], s=8.5, c=pt, cmap="viridis", vmin=0, vmax=1,
                      alpha=0.80, linewidths=0)
    for row in roots.itertuples(index=False):
        idx = int(row.node_id)
        ax_c.scatter(coords[idx, 0], coords[idx, 1], marker="*", s=90, color="white",
                     edgecolor=INK, linewidth=0.8, zorder=6)
    cb = fig.colorbar(sc, ax=ax_c, fraction=0.046, pad=0.02)
    cb.set_label("predicted pseudotime")
    clean_axis(ax_c, equal=True)
    panel_title(ax_c, "c", "Cell-level pseudotime", fontsize=9.2)

    # D Directed state-supported current T0 paths.
    ax_d.scatter(coords[:, 0], coords[:, 1], s=6.5, color="#D9DDE1", alpha=0.42, linewidths=0)
    name_to_id = {str(name): i for i, name in enumerate(source["obs"].index.astype(str))}
    # In this packaged benchmark, node ids correspond to MCxxxx positions; support names map directly through T0 node table.
    unit_to_node = dict(zip(nodes.unit_id.astype(str), nodes.node_id.astype(int)))
    for root_id, part in state_edges.groupby("root_id", sort=True):
        color = ROOT_COLORS.get(str(root_id), GRAY)
        for row in part.itertuples(index=False):
            if str(row.support_source) not in unit_to_node or str(row.support_target) not in unit_to_node:
                continue
            u = unit_to_node[str(row.support_source)]
            v = unit_to_node[str(row.support_target)]
            p0, p1 = coords[u], coords[v]
            ax_d.annotate("", xy=p1, xytext=p0,
                          arrowprops=dict(arrowstyle="-|>", color=color, lw=1.6, alpha=0.92,
                                          shrinkA=1.5, shrinkB=1.5, mutation_scale=9))
            ax_d.scatter([p0[0], p1[0]], [p0[1], p1[1]], s=30, color=color,
                         edgecolor="white", linewidth=0.6, zorder=4)
    for row in roots.itertuples(index=False):
        idx = int(row.node_id)
        ax_d.scatter(coords[idx, 0], coords[idx, 1], marker="*", s=105,
                     color=ROOT_COLORS.get(str(row.root_id), RED), edgecolor=INK, linewidth=0.7, zorder=7)
    clean_axis(ax_d, equal=True)
    panel_title(ax_d, "d", "Directed trajectory tree", fontsize=9.2)

    # E Truth versus predicted topology.
    ax_e.axis("off")
    left = ax_e.inset_axes([0.03, 0.03, 0.44, 0.86])
    right = ax_e.inset_axes([0.53, 0.03, 0.44, 0.86])

    truth_df = source["uns"].get("milestone_network")
    if not isinstance(truth_df, pd.DataFrame):
        truth_df = pd.DataFrame(truth_df)
    tg = truth_graph(truth_df)
    truth_roots = [str(x) for x in np.asarray(source["uns"].get("roots", []), dtype=object)]
    pos = layered_layout(tg, truth_roots)
    nx.draw_networkx_edges(tg, pos, ax=left, arrows=True, arrowstyle="-|>", arrowsize=11,
                           edge_color="#535B66", width=1.2)
    node_colors = [ORANGE if node in truth_roots else TEAL for node in tg.nodes]
    nx.draw_networkx_nodes(tg, pos, ax=left, node_color=node_colors, node_size=150,
                           edgecolors="white", linewidths=0.8)
    nx.draw_networkx_labels(tg, pos, ax=left, font_size=5.7)
    left.set_title("Ground truth", fontsize=8.0, fontweight="bold")
    left.axis("off")

    pg, pred_roots = predicted_state_graph(state_edges)
    pos2 = layered_layout(pg, pred_roots)
    nx.draw_networkx_edges(pg, pos2, ax=right, arrows=True, arrowstyle="-|>", arrowsize=10,
                           edge_color="#535B66", width=1.0)
    node_colors2 = []
    for node in pg.nodes:
        rid = node.split(":", 1)[0]
        node_colors2.append(ROOT_COLORS.get(rid, PURPLE) if node in pred_roots else "#8C7BB7")
    nx.draw_networkx_nodes(pg, pos2, ax=right, node_color=node_colors2, node_size=135,
                           edgecolors="white", linewidths=0.7)
    labels2 = {node: node.split(":", 1)[1] for node in pg.nodes}
    nx.draw_networkx_labels(pg, pos2, labels=labels2, ax=right, font_size=5.2)
    right.set_title("Predicted frozen T0 state topology", fontsize=8.0, fontweight="bold")
    right.axis("off")
    panel_title(ax_e, "e", "Ground-truth and predicted topology", fontsize=9.2)

    fig.suptitle("Synthetic validation of multiroot trajectory construction",
                 y=0.975, fontsize=14.0, fontweight="bold")
    fig.text(0.50, 0.016,
             "Current P4 sim_K2_sep frozen T0; roots supplied under the root-conditioned benchmark contract.",
             ha="center", fontsize=6.8, color=GRAY)

    stem = output / "Figure_synthetic_multiroot_validation_current_frozen"
    save_figure(fig, stem, dpi=300)
    plt.close(fig)

    # Reproducible source data.
    nodes.to_csv(output / "SOURCE_DATA_Synthetic_T0_nodes.csv", index=False)
    state_edges.to_csv(output / "SOURCE_DATA_Synthetic_T0_state_edges.csv", index=False)
    fine_edges.to_csv(output / "SOURCE_DATA_Synthetic_T0_fine_edges.csv", index=False)
    truth_df.to_csv(output / "SOURCE_DATA_Synthetic_truth_milestone_network.csv", index=False)
    return stem.with_suffix(".png")


def main() -> None:
    parser = argparse.ArgumentParser(description="Rebuild current frozen synthetic multiroot validation figure.")
    parser.add_argument("--package-root", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    setup_style()
    root = locate_package_root(args.package_root)
    out = ensure_output(root, args.output)
    print(make_figure(root, out))


if __name__ == "__main__":
    main()
