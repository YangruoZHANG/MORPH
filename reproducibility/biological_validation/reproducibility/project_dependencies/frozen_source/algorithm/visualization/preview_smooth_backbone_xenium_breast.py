#!/usr/bin/env python3
"""Reproducible display-only preview of frozen breast trajectory backbones.

The formal MST, components, anchors, pseudotime, and direction status are read
unchanged. Curves are a two-dimensional visual summary of selected formal paths.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
import networkx as nx
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import PchipInterpolator


ROOT = Path(__file__).resolve().parents[2]
DATASET = "xenium_breast"
BASE = ROOT / "outputs" / "CB_figure_v7_8_1_FROZEN_trajectory_embedding_connected_rebuild"
EMBED = ROOT / "outputs" / "v7_8_1_frozen_A0_trajectory_aware_embedding" / DATASET
DIRECTION = ROOT / "outputs" / "v7_8_1_frozen_direction" / DATASET
TREE = ROOT / "outputs" / "v7_8_1_frozen_formal_tree_inputs" / DATASET
OUT = ROOT / "outputs" / "trajectory_visualization_preview_xenium_breast"
COLORS = {"C13": "#c73742", "C00": "#2563cf", "C21": "#16804d"}
ROOT_ORDER = ["C13", "C00", "C21"]


def edge_key(u: int, v: int) -> tuple[int, int]:
    return (min(u, v), max(u, v))


def smoothed_xy(nodes: list[int], xy: pd.DataFrame) -> np.ndarray:
    points = xy.loc[nodes, ["umap_1", "umap_2"]].to_numpy(float)
    if len(points) <= 2:
        return points
    smooth = gaussian_filter1d(points, sigma=1.1, axis=0, mode="nearest")
    smooth[0], smooth[-1] = points[0], points[-1]
    # A small geometric tolerance removes pixel-scale zigzags from the 2D
    # projection. The anchor/branch/tip coordinates stay fixed.
    keep = [0]
    for i in range(1, len(smooth) - 1):
        if np.linalg.norm(smooth[i] - smooth[keep[-1]]) >= 0.19:
            keep.append(i)
    keep.append(len(smooth) - 1)
    reduced = smooth[keep]
    if len(reduced) < 3:
        return reduced
    distance = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(reduced, axis=0), axis=1))]
    unique = np.r_[True, np.diff(distance) > 1e-8]
    reduced, distance = reduced[unique], distance[unique]
    if len(reduced) < 3:
        return reduced
    grid = np.linspace(0, distance[-1], max(30, len(reduced) * 4))
    return np.column_stack([
        PchipInterpolator(distance, reduced[:, k])(grid) for k in range(2)
    ])


def compressed_segments(graph: nx.Graph, preserve: set[int]) -> list[list[int]]:
    boundary = {int(v) for v, degree in graph.degree if degree != 2} | preserve
    seen: set[tuple[int, int]] = set()
    paths = []
    for start in sorted(boundary):
        if start not in graph:
            continue
        for neighbor in sorted(graph.neighbors(start)):
            key = edge_key(start, neighbor)
            if key in seen:
                continue
            seen.add(key)
            path = [start, neighbor]
            prev, cur = start, neighbor
            while cur not in boundary and graph.degree(cur) == 2:
                nxt = next(v for v in graph.neighbors(cur) if v != prev)
                key = edge_key(cur, nxt)
                if key in seen:
                    break
                seen.add(key)
                path.append(nxt)
                prev, cur = cur, nxt
            paths.append(path)
    return paths


def direction_of_path(nodes: list[int], lookup: dict) -> int:
    signs = []
    for u, v in zip(nodes[:-1], nodes[1:]):
        row = lookup.get(edge_key(u, v))
        if row is None or row.direction_status != "exact_anchor_outward":
            return 0
        if int(row.oriented_source) == u and int(row.oriented_target) == v:
            signs.append(1)
        elif int(row.oriented_source) == v and int(row.oriented_target) == u:
            signs.append(-1)
        else:
            return 0
    return signs[0] if signs and len(set(signs)) == 1 else 0


def load_data():
    audit = pd.read_csv(
        BASE / "05_tree_refinement_before_after_v6_2" / DATASET
        / "connected_representative_display_audit.csv"
    )
    edges = pd.read_csv(DIRECTION / "DIRECTED_COMPONENT_MST_EDGES.csv")
    xy = pd.read_csv(EMBED / f"{DATASET}_metacells_selected_umap.csv").set_index("node_id")
    cells = pd.read_csv(
        EMBED / "raw_cell_dense_coordinates.csv.gz",
        usecols=["metacell", "umap_1", "umap_2"],
    )
    cells["node_id"] = cells.metacell.str.extract(r"(\d+)").astype(int)
    u = pd.read_csv(TREE / "U_BY_NODE.csv").set_index("node_id")
    winning = u[[f"U_{root}" for root in ROOT_ORDER]].idxmax(axis=1).str[2:]
    cells["root"] = cells.node_id.map(winning)
    # Fixed sampling makes all panels directly comparable and the script reproducible.
    cells = cells.sample(n=min(52000, len(cells)), random_state=42)
    return audit, edges, xy, cells


def build_paths(audit: pd.DataFrame, edges: pd.DataFrame):
    results = {}
    audit_rows = []
    for root in ROOT_ORDER:
        row = audit.loc[audit.root_id.eq(root)].iloc[0]
        component = int(row.component_id)
        hub = int(row.display_hub_node)
        terminals = [int(v) for v in str(row.requested_terminals).split("|")]
        formal = edges.loc[
            edges.root_cluster.eq(root)
            & edges.component_id.eq(component)
            & edges.component_hash.eq(row.component_hash)
        ].copy()
        graph = nx.Graph()
        graph.add_edges_from(zip(formal.node_u.astype(int), formal.node_v.astype(int)))
        if not nx.is_tree(graph):
            raise ValueError(f"{root}: selected formal component is not a tree")
        if hub not in graph or any(t not in graph for t in terminals):
            raise ValueError(f"{root}: hub or selected endpoint absent from formal MST")
        selected = nx.Graph()
        for terminal in terminals:
            selected.add_edges_from(nx.utils.pairwise(nx.shortest_path(graph, hub, terminal)))
        lookup = {edge_key(int(r.node_u), int(r.node_v)): r for r in formal.itertuples()}
        for u, v in selected.edges:
            if edge_key(u, v) not in lookup:
                raise AssertionError("Display edge absent from formal MST")
        segments = compressed_segments(selected, {hub, *terminals})
        results[root] = dict(
            hub=hub, terminals=terminals, selected=selected, segments=segments,
            lookup=lookup, component=component, formal=formal,
        )
        audit_rows.append({
            "root": root, "component_id": component, "exact_anchor": hub,
            "terminal_nodes": "|".join(map(str, terminals)),
            "formal_component_edges": len(formal),
            "display_tree_edges": selected.number_of_edges(),
            "display_curve_segments": len(segments),
            "segments_with_fully_supported_direction": sum(
                direction_of_path(p, lookup) != 0 for p in segments
            ),
            "visualization_only": True,
        })
    return results, pd.DataFrame(audit_rows)


def background(ax, cells: pd.DataFrame, *, zoom=False):
    ax.scatter(cells.umap_1, cells.umap_2, s=1.0, c="#cdd4dc", alpha=0.13,
               linewidths=0, rasterized=True, zorder=0)
    for root in ROOT_ORDER:
        part = cells.loc[cells.root.eq(root)]
        ax.scatter(part.umap_1, part.umap_2, s=1.4 if zoom else 1.1,
                   c=COLORS[root], alpha=0.19 if zoom else 0.15,
                   linewidths=0, rasterized=True, zorder=1)


def background_focus(ax, cells: pd.DataFrame):
    ax.scatter(cells.umap_1, cells.umap_2, s=1.4, c="#c6ced8", alpha=0.19,
               linewidths=0, rasterized=True, zorder=0)
    part = cells.loc[cells.root.eq("C00")]
    ax.scatter(part.umap_1, part.umap_2, s=1.7, c=COLORS["C00"], alpha=0.30,
               linewidths=0, rasterized=True, zorder=1)


def draw_three_lineages(ax, item, xy: pd.DataFrame):
    shades = ["#174a9c", "#2870cc", "#54a0dc"]
    for terminal, color in zip(item["terminals"], shades):
        nodes = nx.shortest_path(item["selected"], item["hub"], terminal)
        points = xy.loc[nodes, ["umap_1", "umap_2"]].to_numpy(float)
        # This stronger smoothing is explicitly a visual pathway abstraction.
        # The displayed anchor, branch topology and distal nodes remain formal.
        smooth = gaussian_filter1d(points, sigma=3.4, axis=0, mode="nearest")
        smooth[0], smooth[-1] = points[0], points[-1]
        distance = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(smooth, axis=0), axis=1))]
        unique = np.r_[True, np.diff(distance) > 1e-8]
        smooth, distance = smooth[unique], distance[unique]
        grid = np.linspace(0, distance[-1], 100)
        curve = np.column_stack([
            PchipInterpolator(distance, smooth[:, k])(grid) for k in range(2)
        ])
        ax.plot(curve[:, 0], curve[:, 1], color="white", lw=5.4,
                alpha=0.95, solid_capstyle="round", zorder=4)
        ax.plot(curve[:, 0], curve[:, 1], color=color, lw=2.7,
                alpha=0.94, solid_capstyle="round", zorder=5)
    adorn(ax, {"C00": item}, xy, zoom=True)


def adorn(ax, paths, xy: pd.DataFrame, *, zoom=False):
    for root in ROOT_ORDER:
        if zoom and root != "C00":
            continue
        item = paths[root]
        hub = item["hub"]
        for node in item["terminals"]:
            x, y = xy.loc[node, ["umap_1", "umap_2"]]
            ax.scatter(x, y, s=29 if zoom else 19, marker="o", facecolor="white",
                       edgecolor=COLORS[root], lw=1.05, zorder=9)
        x, y = xy.loc[hub, ["umap_1", "umap_2"]]
        ax.scatter(x, y, s=115 if zoom else 75, marker="*", color=COLORS[root],
                   edgecolor="white", lw=0.7, zorder=10)


def draw_original(ax, paths, xy: pd.DataFrame):
    for root in ROOT_ORDER:
        item = paths[root]
        for u, v in item["selected"].edges:
            p = xy.loc[[u, v], ["umap_1", "umap_2"]].to_numpy(float)
            ax.plot(p[:, 0], p[:, 1], color=COLORS[root], lw=0.82, alpha=0.68,
                    zorder=4, solid_capstyle="round")
    adorn(ax, paths, xy)


def draw_smooth(ax, paths, xy: pd.DataFrame, *, zoom=False):
    for root in ROOT_ORDER:
        if zoom and root != "C00":
            continue
        item = paths[root]
        for nodes in item["segments"]:
            pts = smoothed_xy(nodes, xy)
            ax.plot(pts[:, 0], pts[:, 1], color="white", lw=3.5 if zoom else 3.1,
                    alpha=0.94, zorder=4, solid_capstyle="round", solid_joinstyle="round")
            ax.plot(pts[:, 0], pts[:, 1], color=COLORS[root], lw=1.75 if zoom else 1.6,
                    alpha=0.91, zorder=5, solid_capstyle="round", solid_joinstyle="round")
            # Local arrow cues use only formal edges with inferred direction.
            # They do not claim a direction for an entire path crossing a
            # multi-anchor boundary with unresolved orientation.
            for u, v in zip(nodes[:-1], nodes[1:]):
                row = item["lookup"].get(edge_key(u, v))
                if row is None or row.direction_status != "exact_anchor_outward":
                    continue
                a = xy.loc[int(row.oriented_source), ["umap_1", "umap_2"]].to_numpy(float)
                b = xy.loc[int(row.oriented_target), ["umap_1", "umap_2"]].to_numpy(float)
                if np.linalg.norm(b - a) < (0.32 if zoom else 0.42):
                    continue
                start = a + 0.41 * (b - a)
                end = a + 0.60 * (b - a)
                ax.add_patch(FancyArrowPatch(
                    tuple(start), tuple(end), arrowstyle="-|>",
                    mutation_scale=8.5 if zoom else 7.5,
                    color=COLORS[root], lw=1.1, zorder=7,
                ))
    adorn(ax, paths, xy, zoom=zoom)


def format_ax(ax, title: str, *, zoom=False):
    ax.set_title(title, loc="left", fontsize=10, fontweight="bold", pad=8)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    if zoom:
        ax.set_xlim(1.0, 5.6)
        ax.set_ylim(12.7, 16.6)
    else:
        ax.set_xlim(0.0, 10.2)
        ax.set_ylim(6.4, 17.2)


def main():
    mpl.use("Agg")
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
        "svg.fonttype": "none", "pdf.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    OUT.mkdir(parents=True, exist_ok=True)
    audit, edges, xy, cells = load_data()
    paths, summary = build_paths(audit, edges)
    fig = plt.figure(figsize=(13.5, 7.2), facecolor="white", layout="constrained")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 0.8], wspace=0.02)
    axes = [fig.add_subplot(gs[0, i]) for i in range(3)]
    for ax in axes:
        background(ax, cells, zoom=ax is axes[2])
    draw_original(axes[0], paths, xy)
    draw_smooth(axes[1], paths, xy)
    draw_smooth(axes[2], paths, xy, zoom=True)
    format_ax(axes[0], "a  Formal representative edges")
    format_ax(axes[1], "b  Smoothed display backbone")
    format_ax(axes[2], "c  Blue root region", zoom=True)
    fig.suptitle("xenium_breast  |  trajectory display preview", x=0.01,
                 ha="left", fontsize=13, fontweight="bold")
    fig.text(0.01, 0.015,
             "Each coloured path follows frozen MST edges. Curves show the 2D projection; arrows mark only segments with formal direction support.",
             fontsize=8, color="#4b5563")
    stem = OUT / "xenium_breast_smooth_backbone_comparison"
    fig.savefig(stem.with_suffix(".png"), dpi=260, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)

    # The focused pair is the main review artifact: three spatially distinct
    # distal paths from the existing C00 exact anchor, shown at readable size.
    blue = dict(paths["C00"])
    blue["terminals"] = [5220, 3669, 2072]
    blue["selected"] = nx.Graph()
    for terminal in blue["terminals"]:
        blue["selected"].add_edges_from(
            nx.utils.pairwise(nx.shortest_path(paths["C00"]["selected"], blue["hub"], terminal))
        )
    blue["segments"] = compressed_segments(
        blue["selected"], {blue["hub"], *blue["terminals"]}
    )
    focused = {"C00": blue}
    focus_fig, focus_axes = plt.subplots(1, 2, figsize=(12.2, 6.4),
                                        facecolor="white", layout="constrained")
    for ax in focus_axes:
        background_focus(ax, cells)
    # Draw only the blue root formal paths in both panels.
    for u, v in blue["selected"].edges:
        p = xy.loc[[u, v], ["umap_1", "umap_2"]].to_numpy(float)
        focus_axes[0].plot(p[:, 0], p[:, 1], color=COLORS["C00"],
                           lw=0.92, alpha=0.71, zorder=4)
    adorn(focus_axes[0], focused, xy, zoom=True)
    draw_three_lineages(focus_axes[1], blue, xy)
    format_ax(focus_axes[0], "a  Selected formal MST edges", zoom=True)
    format_ax(focus_axes[1], "b  Three smoothed display paths", zoom=True)
    focus_fig.suptitle("xenium_breast  |  C00 blue root", x=0.02,
                       ha="left", fontsize=14, fontweight="bold")
    focus_fig.text(0.02, 0.012,
                   "Star: exact anchor. Open circles: selected distal nodes. Curves are smoothed 2D summaries of frozen MST paths; no direction is asserted.",
                   fontsize=8, color="#4b5563")
    focus_stem = OUT / "xenium_breast_C00_focused_backbone"
    focus_fig.savefig(focus_stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    focus_fig.savefig(focus_stem.with_suffix(".pdf"), bbox_inches="tight")
    focus_fig.savefig(focus_stem.with_suffix(".svg"), bbox_inches="tight")
    plt.close(focus_fig)
    summary.to_csv(OUT / "display_backbone_audit.csv", index=False)
    pd.DataFrame([{
        "root": "C00", "component_id": blue["component"],
        "exact_anchor": blue["hub"],
        "terminal_nodes": "|".join(map(str, blue["terminals"])),
        "display_tree_edges": blue["selected"].number_of_edges(),
        "display_curve_segments": len(blue["segments"]),
        "formal_edge_membership_verified": all(
            edge_key(u, v) in blue["lookup"] for u, v in blue["selected"].edges
        ),
    }]).to_csv(OUT / "focused_backbone_audit.csv", index=False)
    (OUT / "figure_note.json").write_text(json.dumps({
        "dataset": DATASET,
        "source": "frozen v7.8.1 formal MST and selected trajectory-aware UMAP",
        "display_only": True,
        "endpoints": "four preselected distal tips per root from connected representative audit",
        "smoothing": "Gaussian smoothing of degree-2 display segments in 2D; endpoints fixed",
        "direction": "overview arrows are local cues on formal exact_anchor_outward edges only",
        "focused_panel": "C00 exact anchor and three distinct preselected distal nodes; no direction arrow because entire root-to-tip paths cross unresolved multi-anchor boundaries",
        "focused_smoothing": "stronger 2D smoothing of three selected formal root-to-tip paths with fixed endpoints",
        "risk": "2D curves may deviate from high-dimensional paths; no biological terminal fate is claimed",
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(stem)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
