#!/usr/bin/env python3
"""Root-first subway projection of frozen breast representative trees.

This is a topology-preserving display of existing formal paths, not a new
trajectory inference or a 2-D UMAP. Full-component cells are assigned to the
nearest selected representative path node in the frozen component tree.
"""

from __future__ import annotations

from collections import deque
import json

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
import matplotlib.patheffects as pe
import networkx as nx
import numpy as np
import pandas as pd

import preview_angular_all_roots_dualspace_breast as base
import preview_stream_paga_biology_breast as bio


OUT = base.OUTPUT / "root_first_subway"
INK = "#17212b"
LANES = (2.4, .8, -.8, -2.4)
STATE_LABELS = {
    # Each label sits above an observed program-enriched cloud on a displayed
    # route; these are not names assigned to the formal terminal nodes.
    "C13": [
        (.45, 2.4, "CLDN4/CEACAM6-rich", 2),
        (.38, .8, "luminal epithelial", 0),
        (.30, -.8, "cycling epithelial", 1),
        (.32, -2.4, "CLDN4/CEACAM6-rich", 2),
    ],
    "C00": [
        (.37, 2.4, "IL7R/CCR7-rich", 0),
        (.38, .8, "IL7R/CCR7-rich", 0),
        (.56, -.8, "CD8/NKG7-rich", 2),
        (.32, -2.4, "CD8/NKG7-rich", 2),
    ],
    "C21": [
        (.73, 2.4, "IL7R/CCR7-rich", 0),
        (.55, .8, "CD8/NKG7-rich", 2),
        (.63, -.8, "IL7R/CCR7-rich", 0),
        (.52, -2.4, "IL7R/CCR7-rich", 0),
    ],
}


def full_component_graph(root, path, formal):
    edges = formal[(formal.root_cluster == root)
                   & (formal.component_id == path["component"])]
    graph = nx.Graph()
    graph.add_edges_from(zip(edges.node_u.astype(int), edges.node_v.astype(int)))
    if not nx.is_tree(graph) or not set(path["graph"].nodes).issubset(graph.nodes):
        raise ValueError(f"{root}: frozen component graph is not a compatible tree")
    return graph


def subway_layout(path):
    graph = path["graph"]
    root = path["hub"]
    depth = nx.single_source_shortest_path_length(graph, root)
    max_depth = max(depth.values())
    children = {node: [] for node in graph.nodes}
    for parent, child in nx.bfs_edges(graph, root):
        children[parent].append(child)
    leaf_lane = dict(zip(path["terminals"], LANES))
    lane = {}

    def place(node):
        if not children[node]:
            if node not in leaf_lane:
                raise ValueError(f"Unexpected display leaf: {node}")
            lane[node] = leaf_lane[node]
        else:
            lane[node] = float(np.mean([place(child) for child in children[node]]))
        return lane[node]

    place(root)
    return {node: (depth[node] / max_depth, lane[node]) for node in graph.nodes}


def nearest_display_owner(full_graph, display_nodes):
    owner = {int(node): int(node) for node in display_nodes}
    distance = {int(node): 0 for node in display_nodes}
    queue = deque(sorted(owner))
    while queue:
        node = queue.popleft()
        for neighbor in sorted(full_graph.neighbors(node)):
            if neighbor not in owner:
                owner[neighbor] = owner[node]
                distance[neighbor] = distance[node] + 1
                queue.append(neighbor)
    if len(owner) != full_graph.number_of_nodes():
        raise ValueError("Some formal component nodes could not be projected")
    return owner, distance


def draw_one(root, path, full_graph, raw, calls):
    layout = subway_layout(path)
    owner, offset = nearest_display_owner(full_graph, path["graph"].nodes)
    cells = raw[raw.node_id.isin(full_graph.nodes)].copy()
    cells = cells.merge(calls[["node_id", "program_class"]], on="node_id",
                        how="left", validate="many_to_one")
    cells["owner"] = cells.node_id.map(owner)
    rng = np.random.default_rng(20261014 + base.ROOTS.index(root))
    origin = np.asarray([layout[int(node)] for node in cells.owner], dtype=float)
    graph_offset = cells.node_id.map(offset).to_numpy(int)
    xy = origin.copy()
    xy[:, 0] += rng.normal(0, .009, len(cells))
    xy[:, 1] += rng.normal(0, .09 + .018*np.minimum(graph_offset, 5), len(cells))
    xy[:, 0] = np.clip(xy[:, 0], -.025, 1.05)
    cells["x"] = xy[:, 0]
    cells["y"] = xy[:, 1]

    fig = plt.figure(figsize=(10.2, 5.9), facecolor="white")
    ax = fig.add_axes([.065, .14, .85, .72])
    for k in [3, 0, 1, 2]:
        sub = cells[cells.program_class.eq(k)]
        if sub.empty:
            continue
        color = bio.MIXED if k == 3 else bio.PROGRAMS[root][k][3]
        ax.scatter(sub.x, sub.y, s=2.2 if k == 3 else 3.0,
                   c=color, alpha=.18 if k == 3 else .62,
                   linewidths=0, rasterized=True, zorder=1 if k == 3 else 2)
    for parent, child in nx.bfs_edges(path["graph"], path["hub"]):
        a = np.array(layout[parent]); b = np.array(layout[child])
        row = path["lookup"][base.key(parent, child)]
        ax.plot([a[0], b[0]], [a[1], b[1]], color=INK,
                lw=2.1 if row.direction_status == "exact_anchor_outward" else 1.6,
                alpha=.93 if row.direction_status == "exact_anchor_outward" else .68,
                solid_capstyle="round", zorder=5)
    # A small number of filled arrows are enough once the topology is unfolded.
    arrow_candidates = []
    for parent, child in nx.bfs_edges(path["graph"], path["hub"]):
        row = path["lookup"][base.key(parent, child)]
        if row.direction_status == "exact_anchor_outward" and int(row.oriented_source) == parent:
            arrow_candidates.append((parent, child))
    stride = max(1, len(arrow_candidates)//12)
    for parent, child in arrow_candidates[::stride]:
        a = np.array(layout[parent]); b = np.array(layout[child])
        start = a + .15*(b-a); end = a + .88*(b-a)
        ax.add_patch(FancyArrowPatch(tuple(start), tuple(end), arrowstyle="-|>",
                                     mutation_scale=9.5, linewidth=1.5,
                                     facecolor=INK, edgecolor=INK, zorder=7))
    ax.scatter([0], [layout[path["hub"]][1]], marker="*", s=155,
               c=INK, edgecolors="white", linewidths=.75, zorder=10)
    ax.text(.012, layout[path["hub"]][1]+.30, "ROOT", fontsize=10,
            fontweight="bold", color=INK, zorder=11)
    if root in {"C00", "C21"}:
        x0, y0 = layout[path["hub"]]
        ax.text(.09, y0+.34, "IL7R/CCR7-rich T-like", ha="center",
                va="bottom", fontsize=8.7, fontweight="bold", color=INK,
                zorder=12,
                path_effects=[pe.withStroke(linewidth=3.5, foreground="white")])
        ax.plot([.065, .115], [y0+.29, y0+.29], color=bio.PROGRAMS[root][0][3],
                lw=3.2, solid_capstyle="round", zorder=12)
    # Put the biology on the observed coloured clouds, rather than in a
    # detached legend or an unsupported root-to-tip developmental sentence.
    for x, y, label, klass in STATE_LABELS[root]:
        color = bio.PROGRAMS[root][klass][3]
        ax.text(x, y+.31, label, ha="center", va="bottom", fontsize=8.7,
                fontweight="bold", color=INK, zorder=12,
                path_effects=[pe.withStroke(linewidth=3.5, foreground="white")])
        ax.plot([x-.025, x+.025], [y+.27, y+.27], color=color,
                lw=3.2, solid_capstyle="round", zorder=12)
    for i, terminal in enumerate(path["terminals"], 1):
        x, y = layout[terminal]
        ax.scatter([x], [y], s=60, facecolors="white", edgecolors=INK,
                   linewidths=1.5, zorder=10)
        ax.text(x+.015, y, f"tip {i}", va="center", fontsize=8.1,
                fontweight="semibold", color=INK)
    ax.set_xlim(-.07, 1.25); ax.set_ylim(-3.05, 3.05)
    ax.set_yticks([])
    ax.set_xticks([0,.25,.5,.75,1], ["root", ".25", ".50", ".75", "1.0"])
    ax.tick_params(axis="x", labelsize=8, length=0, pad=8, colors="#596775")
    for spine in ax.spines.values(): spine.set_visible(False)
    ax.set_xlabel("Root-to-tip graph distance (rescaled; not UMAP)",
                  fontsize=8.2, color="#596775", labelpad=8)

    fig.text(.065, .97, f"{base.ROOT_LABELS[root]}  |  root-first trajectory map",
             va="top", fontsize=15, fontweight="bold", color=INK)
    fig.text(.065, .915, "Selected frozen formal paths unfolded; component cells projected to nearest path node",
             va="top", fontsize=8.5, color="#526171")
    fig.text(.065, .045, "Labels mark local marker-rich clouds, not proven cell-fate endpoints. "
             "Grey = unresolved; black = formal paths; arrows = inferred direction.",
             fontsize=7.8, color="#596775")
    stem = OUT / f"xenium_breast_{root}_root_first_subway"
    fig.savefig(stem.with_suffix(".png"), dpi=240)
    fig.savefig(stem.with_suffix(".pdf"))
    fig.savefig(stem.with_suffix(".svg"))
    plt.close(fig)

    summary = (cells.groupby("program_class").agg(n_cells=("node_id", "size"),
                                              median_x=("x", "median"),
                                              q25_x=("x", lambda s:s.quantile(.25)),
                                              q75_x=("x", lambda s:s.quantile(.75)))
               .reset_index())
    summary["root"] = root
    print(root, "cells", len(cells), "path nodes", len(layout),
          "full nodes", len(full_graph.nodes))
    print(summary.to_string(index=False, float_format=lambda x:f"{x:.3f}"))
    return summary


def main():
    mpl.use("Agg")
    mpl.rcParams.update({"font.family":"sans-serif", "font.sans-serif":["Arial","DejaVu Sans"],
                         "pdf.fonttype":42, "svg.fonttype":"none"})
    OUT.mkdir(parents=True, exist_ok=True)
    paths, _, all_pt = base.load_formal_paths()
    raw = base.load_cells()
    formal = pd.read_csv(base.DIRECTION / "DIRECTED_COMPONENT_MST_EDGES.csv")
    cache = np.load(bio.EXPR, allow_pickle=True)
    genes = {g:i for i,g in enumerate(cache["genes"].astype(str))}
    summaries=[]
    for root, path in paths.items():
        full_graph = full_component_graph(root, path, formal)
        pt = all_pt.loc[all_pt.root.eq(root)]
        if set(full_graph.nodes) != set(pt.node_id):
            raise ValueError(f"{root}: component and pseudotime nodes disagree")
        calls = bio.call_programs(root, pt.node_id, cache["expression"], genes)
        summaries.append(draw_one(root,path,full_graph,raw,calls))
    pd.concat(summaries).to_csv(OUT/"state_distribution_on_subway.csv",index=False)
    (OUT/"figure_methods.json").write_text(json.dumps({
        "layout":"subway-like graph unfolding by unweighted root-to-node depth",
        "source":"frozen representative paths and formal component trees",
        "cell_projection":"nearest selected path node by tree hop distance; deterministic ties",
        "cell_color":"exploratory marker-program class; unresolved grey",
        "interpretation":"graph distance is display order, not the frozen pseudotime or observed time",
    },indent=2),encoding="utf-8")


if __name__ == "__main__": main()
