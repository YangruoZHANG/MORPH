#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Visualize the formal v7.4.7 direction layer in the biological-report style.

The dual-space layout, root colours, background sampling, high-contrast
pseudotime rank, straight representative skeletons, side summary and colourbar
are reused from the accepted biological report figures.  All memberships,
components, MST edges, anchors, pseudotime and direction statuses are loaded
from the formal v7.4.7 relation-aware output.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
from typing import Iterable

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch
import networkx as nx
import numpy as np
import pandas as pd


DATASETS = [
    "GSE",
    "GSE193460",
    "GSE245582",
    "xenium_breast",
    "xenium_lung",
    "xenium_melanoma",
    "xenium_pancreatic",
]

# High-contrast root families used by the directional figures.  Hue identifies
# the root; luminance within each family identifies formal constrained
# pseudotime.  The fourth family is gold/yellow rather than purple so it
# remains legible against both the blue family and the white background.
ROOT_LINE_COLORS = [
    "#C62828",  # red
    "#1E5BD7",  # blue
    "#15803D",  # green
    "#D09A00",  # gold/yellow
    "#E07A00",  # orange
    "#0097A7",  # cyan
    "#D81B60",  # magenta
    "#4F46E5",  # indigo
]
ROOT_PSEUDOTIME_STOPS = {
    "#C62828": ("#6F0012", "#F2A3AD"),
    "#1E5BD7": ("#003B87", "#9EC5F8"),
    "#15803D": ("#004D2A", "#9ED7AE"),
    "#D09A00": ("#664A00", "#FFD84D"),
    "#E07A00": ("#7A3600", "#FFC27A"),
    "#0097A7": ("#00535D", "#8DD9DF"),
    "#D81B60": ("#72002D", "#F4A0C0"),
    "#4F46E5": ("#25206F", "#AAA7F5"),
    "#2B4C7E": ("#061A40", "#DCEBFA"),
}


def load_base_module(project_root: Path):
    path = (
        project_root
        / "algorithm"
        / "可视化"
        / "visualize_v7_4_6_frozen_cluster_roots_breast_style.py"
    )
    spec = importlib.util.spec_from_file_location("v746_undirected_visual", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load visualization base: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, path


class FigureAPI:
    """Expose the frozen adapter and accepted breast-style helpers together."""

    def __init__(self, base, palette):
        self.base = base
        self.palette = palette

    def __getattr__(self, name):
        if hasattr(self.base, name):
            return getattr(self.base, name)
        return getattr(self.palette, name)


def edge_key(u: int, v: int) -> tuple[int, int]:
    return (min(int(u), int(v)), max(int(u), int(v)))


def load_direction_tables(direction_root: Path, dataset: str):
    dataset_dir = direction_root / dataset
    paths = {
        "nodes": dataset_dir / "NODE_PSEUDOTIME_BY_ROOT_COMPONENT.csv",
        "edges": dataset_dir / "DIRECTED_COMPONENT_MST_EDGES.csv",
        "summary": dataset_dir / "COMPONENT_DIRECTION_SUMMARY.csv",
        "audit": dataset_dir / "DIRECTION_AUDIT.json",
    }
    missing = [str(path) for path in paths.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(f"{dataset}: missing direction outputs: {missing}")
    nodes = pd.read_csv(paths["nodes"])
    edges = pd.read_csv(paths["edges"])
    summary = pd.read_csv(paths["summary"])
    audit = json.loads(paths["audit"].read_text(encoding="utf-8"))
    return nodes, edges, summary, audit


def replace_with_current_formal_tree_tables(
    data: dict,
    tree_root: Path,
    dataset: str,
) -> dict:
    """Keep exact raw coordinates but replace every old tree table with v7.4.7."""
    tree_dir = tree_root / dataset
    required = [
        tree_dir / "U_BY_NODE.csv",
        tree_dir / "COMPONENT_DETAIL.csv",
        tree_dir / "COMPONENT_MST_EDGES.csv",
        tree_dir / "ROOT_ANCHOR_SETS.csv",
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"{dataset}: missing formal v7.4.7 tree tables: {missing}")

    u = pd.read_csv(tree_dir / "U_BY_NODE.csv")
    u["node_name"] = u["node_name"].astype(str)
    u_cols = [column for column in u.columns if column.startswith("U_")]
    roots = [column[2:] for column in u_cols]
    if not roots:
        raise ValueError(f"{dataset}: formal U_BY_NODE.csv has no root columns")

    node_universe = set(data["centroids"]["node_id"].astype(int))
    formal_universe = set(u["node_id"].astype(int))
    if node_universe != formal_universe:
        raise ValueError(
            f"{dataset}: coordinate/formal node universes differ "
            f"({len(node_universe)} versus {len(formal_universe)})"
        )

    u_long = u[["node_id", *u_cols]].melt(
        id_vars="node_id", var_name="root_col", value_name="U"
    )
    u_long["root_cluster"] = u_long["root_col"].str[2:]
    u_long = u_long.drop(columns="root_col")
    node_u_sum = u_long.groupby("node_id")["U"].transform("sum")
    u_long["root_specificity"] = np.divide(
        u_long["U"],
        node_u_sum,
        out=np.zeros(len(u_long), dtype=float),
        where=node_u_sum.to_numpy(float) > 0,
    )

    cells = data["cells"]
    cell_u = cells.merge(u_long, on="node_id", how="left", validate="many_to_many")
    cell_u["root_rank_U"] = cell_u.groupby("root_cluster", sort=False)["U"].transform(
        lambda values: values.rank(method="average", pct=True).fillna(0.0)
    )
    pivot = u.set_index("node_id")[u_cols]
    winner_index = np.argmax(pivot.to_numpy(float), axis=1)
    winner = pd.DataFrame(
        {
            "node_id": pivot.index.astype(int),
            "winner_root": [roots[index] for index in winner_index],
            "winner_U": np.max(pivot.to_numpy(float), axis=1),
        }
    )
    winner_sum = pivot.to_numpy(float).sum(axis=1)
    winner["winner_specificity"] = np.divide(
        winner["winner_U"].to_numpy(float),
        winner_sum,
        out=np.zeros(len(winner), dtype=float),
        where=winner_sum > 0,
    )
    overview_cells = cells.merge(
        winner, on="node_id", how="left", validate="many_to_one"
    )
    overview_cells["winner_intensity"] = overview_cells.groupby(
        "winner_root", sort=False
    )["winner_U"].transform(lambda values: values.rank(method="average", pct=True))

    node_domains = pd.read_csv(data["data_dir"] / "biological_node_domains.csv")
    node_to_id = dict(
        zip(
            node_domains["node_name"].astype(str),
            node_domains["node_id"].astype(int),
        )
    )
    anchors = pd.read_csv(tree_dir / "ROOT_ANCHOR_SETS.csv")
    anchors["anchor_metacell"] = anchors["anchor_metacell"].astype(str)
    anchors["node_id"] = anchors["anchor_metacell"].map(node_to_id)
    if anchors["node_id"].isna().any():
        raise ValueError(f"{dataset}: formal v7.4.7 anchors do not align to nodes")
    anchors["node_id"] = anchors["node_id"].astype(int)

    updated = dict(data)
    updated.update(
        {
            "tree_dir": tree_dir,
            "u": u,
            "roots": roots,
            "cell_u": cell_u,
            "overview_cells": overview_cells,
            "comp": pd.read_csv(tree_dir / "COMPONENT_DETAIL.csv"),
            "mst": pd.read_csv(tree_dir / "COMPONENT_MST_EDGES.csv"),
            "anchors": anchors,
        }
    )
    return updated


def direction_cells(data, node_pt: pd.DataFrame, root: str, structures):
    keys = {
        (int(structure["component_id"]), str(structure["component_hash"]))
        for structure in structures
    }
    sub = node_pt[node_pt.root_cluster.astype(str) == str(root)].copy()
    sub = sub[
        [
            (int(component_id), str(component_hash)) in keys
            for component_id, component_hash in zip(
                sub.component_id, sub.component_hash
            )
        ]
    ]
    keep = sub[
        [
            "node_id",
            "component_id",
            "component_hash",
            "constrained_pseudotime",
            "nearest_anchor_node_id",
            "is_exact_anchor",
        ]
    ].copy()
    keep["node_id"] = keep.node_id.astype(int)
    return data["cells"].merge(keep, on="node_id", how="inner", validate="many_to_one")


def overview_direction_cells(data, node_pt: pd.DataFrame, root: str, structures):
    """Return a non-overplotted root footprint for the multi-root overview.

    The formal model has soft membership, so the same node can occur in several
    root-specific components.  Repainting those cells once per root makes the
    last root obscure every earlier pseudotime gradient.  For the overview only,
    each cell is therefore colored by its maximal formal U root.  Detail panels
    continue to show the complete selected root-specific component.
    """
    active = direction_cells(data, node_pt, root, structures)
    winner = data["overview_cells"][["cell_name", "winner_root"]].drop_duplicates(
        "cell_name"
    )
    active = active.merge(winner, on="cell_name", how="left", validate="one_to_one")
    return active[active.winner_root.astype(str) == str(root)].copy()


def add_display_pseudotime(frame: pd.DataFrame) -> pd.DataFrame:
    """Create a monotone contrast transform without changing formal values.

    Formal constrained pseudotime is retained in ``constrained_pseudotime``.
    Exact anchors remain at display value zero.  Positive values are converted
    to their empirical percentile within each displayed formal component.  This
    expands a numerically compressed but ordered range into a visible
    dark-to-light gradient.
    """
    out = frame.copy()
    out["display_pseudotime"] = 0.0
    group_cols = ["component_id", "component_hash"]
    for _, index in out.groupby(group_cols, sort=False).groups.items():
        values = pd.to_numeric(
            out.loc[index, "constrained_pseudotime"], errors="coerce"
        ).fillna(0.0)
        positive = values > 0
        if not positive.any():
            continue
        ranks = values.loc[positive].rank(method="average", pct=True)
        # Keep the earliest non-anchor cells close to the dark anchor end while
        # still reserving zero exclusively for exact-anchor pseudotime.
        out.loc[ranks.index, "display_pseudotime"] = 0.08 + 0.92 * ranks
    return out


def pseudotime_color(color: str, value: float):
    dark, light = ROOT_PSEUDOTIME_STOPS.get(
        color.upper(),
        (mpl.colors.to_hex(mpl.colors.to_rgb(color)), "#D9D9D9"),
    )
    t = float(np.clip(value, 0.0, 1.0)) ** 0.78
    dark_rgb = np.asarray(mpl.colors.to_rgb(dark))
    light_rgb = np.asarray(mpl.colors.to_rgb(light))
    return tuple((1.0 - t) * dark_rgb + t * light_rgb)


def draw_pseudotime_cells(
    ax,
    frame: pd.DataFrame,
    color: str,
    style,
    xcol: str,
    ycol: str,
    args,
    spatial: bool,
):
    n = args.spatial_max_active_points if spatial else args.max_active_points
    size = args.spatial_active_size if spatial else args.active_size
    frame = add_display_pseudotime(frame)
    if getattr(args, "balance_pseudotime_bins", False):
        work = frame.copy()
        values = work["display_pseudotime"].to_numpy(float)
        work["_display_bin"] = np.where(
            values <= 0,
            0,
            np.clip(np.ceil(values * 5).astype(int), 1, 5),
        )
        present_bins = sorted(work["_display_bin"].unique())
        quota = max(1, int(np.ceil(n / max(1, len(present_bins)))))
        parts = []
        for display_bin in present_bins:
            part = work[work["_display_bin"] == display_bin]
            parts.append(
                style.sample_frame(
                    part,
                    quota,
                    args.random_state + 2107 + int(display_bin),
                )
            )
        sampled = pd.concat(parts, ignore_index=False)
        if len(sampled) > n:
            sampled = style.sample_frame(sampled, n, args.random_state + 3107)
        sampled = sampled.drop(columns="_display_bin")
    else:
        sampled = style.sample_frame(
            frame,
            n,
            args.random_state + 2107,
        )
    # Draw late/light cells first and early/dark cells last so the biologically
    # important root-proximal signal is not hidden in dense regions.
    sampled = sampled.sort_values("display_pseudotime", ascending=False)
    if getattr(args, "balance_pseudotime_bins", False):
        colors = [
            (
                *pseudotime_color(color, value),
                0.54 + 0.42 * float(np.clip(value, 0.0, 1.0)),
            )
            for value in sampled.display_pseudotime
        ]
        scatter_alpha = None
    else:
        colors = [
            pseudotime_color(color, value)
            for value in sampled.display_pseudotime
        ]
        scatter_alpha = 0.88
    ax.scatter(
        sampled[xcol],
        sampled[ycol],
        s=size,
        c=colors,
        alpha=scatter_alpha,
        linewidths=0,
        rasterized=True,
        zorder=2,
    )


def path_segments(
    display_edges: Iterable[tuple[int, int]],
    preserve_nodes: set[int],
) -> list[list[int]]:
    graph = nx.Graph()
    graph.add_edges_from((int(u), int(v)) for u, v in display_edges)
    if graph.number_of_edges() == 0:
        return []
    boundary = {
        int(node)
        for node, degree in graph.degree
        if int(degree) != 2 or int(node) in preserve_nodes
    }
    visited: set[tuple[int, int]] = set()
    paths: list[list[int]] = []
    for start in sorted(boundary):
        for neighbor in sorted(map(int, graph.neighbors(start))):
            key = edge_key(start, neighbor)
            if key in visited:
                continue
            visited.add(key)
            nodes = [int(start), int(neighbor)]
            previous, current = int(start), int(neighbor)
            while current not in boundary and graph.degree(current) == 2:
                following = sorted(
                    int(node)
                    for node in graph.neighbors(current)
                    if int(node) != previous
                )[0]
                next_key = edge_key(current, following)
                if next_key in visited:
                    break
                visited.add(next_key)
                nodes.append(following)
                previous, current = current, following
            paths.append(nodes)
    return paths


def direction_lookup_for_structure(
    direction_edges: pd.DataFrame,
    root: str,
    structure,
) -> dict[tuple[int, int], dict]:
    sub = direction_edges[
        (direction_edges.root_cluster.astype(str) == str(root))
        & (direction_edges.component_id.astype(int) == int(structure["component_id"]))
        & (direction_edges.component_hash.astype(str) == str(structure["component_hash"]))
    ]
    return {
        edge_key(int(row.node_u), int(row.node_v)): row._asdict()
        for row in sub.itertuples(index=False)
    }


def classify_path_direction(nodes: list[int], lookup: dict[tuple[int, int], dict]):
    signs = []
    statuses = []
    for u, v in zip(nodes[:-1], nodes[1:]):
        row = lookup.get(edge_key(u, v))
        if row is None:
            return "missing", None
        status = str(row["direction_status"])
        statuses.append(status)
        if status != "exact_anchor_outward":
            continue
        source = int(float(row["oriented_source"]))
        target = int(float(row["oriented_target"]))
        if source == int(u) and target == int(v):
            signs.append(1)
        elif source == int(v) and target == int(u):
            signs.append(-1)
        else:
            return "invalid", None
    if any(status != "exact_anchor_outward" for status in statuses):
        return "not_inferred", None
    if signs and all(sign == 1 for sign in signs):
        return "directed", 1
    if signs and all(sign == -1 for sign in signs):
        return "directed", -1
    return "mixed_not_inferred", None


def draw_directional_structures(
    ax,
    root: str,
    structures,
    direction_edges: pd.DataFrame,
    positions: dict[int, tuple[float, float]],
    color: str,
):
    audit_rows = []
    for structure in structures:
        lookup = direction_lookup_for_structure(direction_edges, root, structure)
        display_graph = nx.Graph()
        display_graph.add_edges_from(structure["display_edges"])
        unresolved_endpoints = {
            node
            for key, row in lookup.items()
            if key in {edge_key(*edge) for edge in structure["display_edges"]}
            and str(row["direction_status"]) != "exact_anchor_outward"
            for node in key
        }
        preserve = (
            {int(structure["display_hub_node"])}
            | {int(node) for node in structure["anchor_nodes"]}
            | unresolved_endpoints
        )
        paths = path_segments(structure["display_edges"], preserve)
        alpha = 0.98 if structure["rank"] == 1 else 0.58
        linewidth = 2.05 if structure["rank"] == 1 else 1.2
        for nodes in paths:
            start, end = int(nodes[0]), int(nodes[-1])
            if start not in positions or end not in positions:
                continue
            status, sign = classify_path_direction(nodes, lookup)
            x0, y0 = positions[start]
            x1, y1 = positions[end]
            ax.plot(
                [x0, x1],
                [y0, y1],
                color=color,
                lw=linewidth,
                alpha=alpha if status == "directed" else 0.48,
                solid_capstyle="round",
                zorder=5,
            )
            if status == "directed":
                if sign == -1:
                    x0, y0, x1, y1 = x1, y1, x0, y0
                arrow = FancyArrowPatch(
                    (x0 + 0.43 * (x1 - x0), y0 + 0.43 * (y1 - y0)),
                    (x0 + 0.62 * (x1 - x0), y0 + 0.62 * (y1 - y0)),
                    arrowstyle="-|>",
                    mutation_scale=11.5,
                    linewidth=linewidth,
                    color=color,
                    alpha=alpha,
                    shrinkA=0,
                    shrinkB=0,
                    zorder=7,
                )
                ax.add_patch(arrow)
            audit_rows.append(
                {
                    "root_cluster": root,
                    "component_id": int(structure["component_id"]),
                    "segment_start": start,
                    "segment_end": end,
                    "n_formal_edges": len(nodes) - 1,
                    "display_direction_status": status,
                    "arrow_drawn": status == "directed",
                }
            )
    return audit_rows


def display_direction_counts(direction_edges: pd.DataFrame, root: str, structures):
    keys = {
        (int(structure["component_id"]), str(structure["component_hash"]))
        for structure in structures
    }
    sub = direction_edges[direction_edges.root_cluster.astype(str) == str(root)]
    sub = sub[
        [
            (int(component_id), str(component_hash)) in keys
            for component_id, component_hash in zip(
                sub.component_id, sub.component_hash
            )
        ]
    ]
    inferred = int((sub.direction_status == "exact_anchor_outward").sum())
    return inferred, int(len(sub) - inferred), int(len(sub))


def add_pseudotime_colorbar(fig, color: str, style, left: float = 0.36):
    axis = fig.add_axes([left, 0.052, 0.36, 0.018])
    cmap = LinearSegmentedColormap.from_list(
        "root_pt",
        [pseudotime_color(color, value) for value in np.linspace(0, 1, 32)],
    )
    gradient = np.linspace(0, 1, 256)[None, :]
    axis.imshow(gradient, aspect="auto", cmap=cmap, origin="lower")
    axis.set_yticks([])
    axis.set_xticks([0, 255])
    axis.set_xticklabels(["early / exact anchor", "late"], fontsize=8)
    for spine in axis.spines.values():
        spine.set_visible(False)


def add_overview_root_colorbars(fig, roots, root_colors):
    """Show the root hue and its early-to-late luminance range without a legend."""
    total_left = 0.105
    total_right = 0.720
    gap = 0.014
    width = (total_right - total_left - gap * max(len(roots) - 1, 0)) / len(roots)
    gradient = np.linspace(0, 1, 256)[None, :]
    for index, root in enumerate(roots):
        color = root_colors[root]
        axis = fig.add_axes(
            [total_left + index * (width + gap), 0.047, width, 0.018]
        )
        cmap = LinearSegmentedColormap.from_list(
            f"overview_root_pt_{index}",
            [pseudotime_color(color, value) for value in np.linspace(0, 1, 32)],
        )
        axis.imshow(gradient, aspect="auto", cmap=cmap, origin="lower")
        axis.set_yticks([])
        axis.set_xticks([0, 255])
        axis.set_xticklabels(["early", "late"], fontsize=7.0)
        axis.set_title(
            f"{chr(65 + index)}: {root}",
            color=color,
            fontsize=8.4,
            weight="bold",
            pad=2,
        )
        for spine in axis.spines.values():
            spine.set_visible(False)


def build_detail(
    dataset: str,
    root: str,
    letter: str,
    data,
    style,
    args,
    color: str,
    display,
    node_pt: pd.DataFrame,
    direction_edges: pd.DataFrame,
):
    method_id = (
        str(direction_edges.direction_method_id.iloc[0])
        if "direction_method_id" in direction_edges and not direction_edges.empty
        else ""
    )
    relation_aware = "v7.4.7.0" in method_id or "relation_aware" in method_id
    structures, n_components, coverage = display
    active = direction_cells(data, node_pt, root, structures)
    fig = plt.figure(figsize=(15.8, 7.3), facecolor="white")
    grid = GridSpec(
        1,
        3,
        figure=fig,
        width_ratios=[1.12, 1.12, 0.58],
        wspace=0.10,
        left=0.035,
        right=0.985,
        top=0.90,
        bottom=0.12,
    )
    ax_sp, ax_um, ax_info = (
        fig.add_subplot(grid[0, 0]),
        fig.add_subplot(grid[0, 1]),
        fig.add_subplot(grid[0, 2]),
    )
    positions_sp = style.position_map(data["centroids"], "spatial_x", "spatial_y")
    positions_um = style.position_map(data["centroids"], "umap_x", "umap_y")
    segment_audit = []
    for ax, xcol, ycol, spatial, positions, title in [
        (ax_sp, "spatial_x", "spatial_y", True, positions_sp, "A  Spatial exact-anchor direction"),
        (ax_um, "umap_x", "umap_y", False, positions_um, "B  Raw-cell UMAP exact-anchor direction"),
    ]:
        style.draw_context(ax, data["bg"], xcol, ycol, args, spatial)
        draw_pseudotime_cells(ax, active, color, style, xcol, ycol, args, spatial)
        segment_audit.extend(
            draw_directional_structures(
                ax, root, structures, direction_edges, positions, color
            )
        )
        style.draw_anchor_set(ax, data, root, positions, color, structures)
        style.setup_axis(ax, title, spatial, args.invert_spatial_y)
        style.set_zoom(ax, active, xcol, ycol, 0.05 if spatial else 0.08)

    interpretation = style.interpretation_for(data, root, structures)
    anchor_count = int((data["anchors"].root_cluster.astype(str) == root).sum())
    inferred, unresolved, total = display_direction_counts(
        direction_edges, root, structures
    )
    ax_info.axis("off")
    lines = [
        f"FORMAL DIRECTION {letter}",
        "----------------------",
        f"Root cluster: {root}",
        f"Exact anchors: {anchor_count}",
        f"Formal components: {n_components}",
        f"Displayed components: {len(structures)}",
        f"Displayed U-mass: {coverage:.1%}",
        f"Formal MST edges: {total}",
        f"Direction inferred: {inferred}",
        f"Not inferred: {unresolved}",
        "",
        "BIOLOGICAL INTERPRETATION",
        "-------------------------",
        f"Process: {interpretation['program']}",
        f"Status: {interpretation['status']}",
        "",
        "VISUAL GRAMMAR",
        "--------------",
        "dark = early; light = late pseudotime rank",
        "star/dots = exact anchors",
        "arrow = anchor-outward direction",
        "line without arrow = multi-anchor boundary",
        "",
        "CAUTION",
        "-------",
        "Direction is constrained pseudotime,",
        "not RNA velocity.",
        (
            "Formal relation-aware topology is unchanged by direction."
            if relation_aware
            else "Frozen topology is unchanged."
        ),
        "Cross-anchor ambiguity is not forced.",
        "Luminance is a monotone display transform.",
    ]
    ax_info.text(
        0.02,
        0.98,
        "\n".join(lines),
        ha="left",
        va="top",
        family="monospace",
        fontsize=8.0,
        color="#1A1D21",
        linespacing=1.24,
    )
    add_pseudotime_colorbar(fig, color, style)
    fig.suptitle(
        f"{dataset} | Formal direction {letter}: root cluster {root} | exact-anchor constrained pseudotime",
        fontsize=16.0,
        weight="semibold",
        y=0.975,
        color="#1A1D21",
    )
    return fig, segment_audit


def build_overview(
    dataset: str,
    data,
    style,
    args,
    root_colors,
    display_by_root,
    node_pt: pd.DataFrame,
    direction_edges: pd.DataFrame,
):
    method_id = (
        str(direction_edges.direction_method_id.iloc[0])
        if "direction_method_id" in direction_edges and not direction_edges.empty
        else ""
    )
    relation_aware = "v7.4.7.0" in method_id or "relation_aware" in method_id
    fig = plt.figure(figsize=(15.8, 7.3), facecolor="white")
    grid = GridSpec(
        1,
        3,
        figure=fig,
        width_ratios=[1.12, 1.12, 0.58],
        wspace=0.10,
        left=0.035,
        right=0.985,
        top=0.90,
        bottom=0.12,
    )
    ax_sp, ax_um, ax_info = (
        fig.add_subplot(grid[0, 0]),
        fig.add_subplot(grid[0, 1]),
        fig.add_subplot(grid[0, 2]),
    )
    positions_sp = style.position_map(data["centroids"], "spatial_x", "spatial_y")
    positions_um = style.position_map(data["centroids"], "umap_x", "umap_y")
    overview_args = argparse.Namespace(**vars(args))
    overview_args.max_active_points = args.overview_max_active_points
    overview_args.spatial_max_active_points = args.spatial_overview_max_active_points
    overview_args.active_size = args.overview_active_size
    overview_args.spatial_active_size = args.spatial_overview_active_size
    overview_args.balance_pseudotime_bins = True
    segment_audit = []
    for ax, xcol, ycol, spatial, positions, title in [
        (
            ax_sp,
            "spatial_x",
            "spatial_y",
            True,
            positions_sp,
            "A  Spatial pseudotime with root-coloured directional skeletons",
        ),
        (
            ax_um,
            "umap_x",
            "umap_y",
            False,
            positions_um,
            "B  Raw-cell UMAP pseudotime with root-coloured directional skeletons",
        ),
    ]:
        style.draw_context(ax, data["bg"], xcol, ycol, args, spatial)
        for root in data["roots"]:
            structures = display_by_root[root][0]
            active = overview_direction_cells(
                data, node_pt, root, structures
            )
            draw_pseudotime_cells(
                ax,
                active,
                root_colors[root],
                style,
                xcol,
                ycol,
                overview_args,
                spatial,
            )
            segment_audit.extend(
                draw_directional_structures(
                    ax,
                    root,
                    structures,
                    direction_edges,
                    positions,
                    root_colors[root],
                )
            )
            style.draw_anchor_set(
                ax, data, root, positions, root_colors[root], structures
            )
        style.setup_axis(ax, title, spatial, args.invert_spatial_y)
        style.set_zoom(
            ax,
            data["overview_cells"],
            xcol,
            ycol,
            0.035 if spatial else 0.06,
        )

    ax_info.axis("off")
    lines = ["EXACT-ANCHOR DIRECTION", "----------------------"]
    for index, root in enumerate(data["roots"]):
        structures, n_components, coverage = display_by_root[root]
        inferred, unresolved, total = display_direction_counts(
            direction_edges, root, structures
        )
        interpretation = style.interpretation_for(data, root, structures)
        lines.extend(
            [
                f"{chr(65 + index)}  {root:<5} components={n_components}",
                f"   U coverage={coverage:.1%}",
                f"   directed={inferred}/{total}; unresolved={unresolved}",
                f"   {interpretation['program']}",
            ]
        )
    lines.extend(
        [
            "",
            "VISUAL GRAMMAR",
            "--------------",
            "cell hue = maximal-U root",
            "cell luminance = pseudotime rank",
            "dark = early; light = late",
            "skeleton hue = same root",
            "cells are stratified across pseudotime bins for display",
            "star/dots = exact anchors",
            "arrows = inferred anchor-outward edges",
            "plain lines = multi-anchor boundaries",
            "",
            "CAUTION",
            "-------",
            "Exact-anchor constrained direction layer; not RNA velocity.",
            (
                "Direction does not further change formal nodes/edges."
                if relation_aware
                else "No frozen node or edge was changed."
            ),
            "No truth/time or historical proxy was used.",
            "Luminance is a monotone display transform.",
        ]
    )
    ax_info.text(
        0.02,
        0.98,
        "\n".join(lines),
        ha="left",
        va="top",
        family="monospace",
        fontsize=7.7,
        color="#1A1D21",
        linespacing=1.20,
    )
    add_overview_root_colorbars(fig, data["roots"], root_colors)
    fig.suptitle(
        (
            f"{dataset} | Exact-anchor constrained direction on the formal relation-aware forest"
            if relation_aware
            else f"{dataset} | Exact-anchor constrained direction on the frozen forest"
        ),
        fontsize=16.2,
        weight="semibold",
        y=0.975,
        color="#1A1D21",
    )
    return fig, segment_audit


def save_figure(fig, base: Path, dpi: int):
    base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(base.with_suffix(".png"), dpi=dpi, bbox_inches="tight", facecolor="white")
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    fig.savefig(base.with_suffix(".svg"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def run_dataset(
    project: Path,
    tree_root: Path,
    direction_root: Path,
    output_root: Path,
    dataset: str,
    args,
):
    base, base_path = load_base_module(project)
    palette, _ = base.load_breast_style_module(project)
    dense_root = (
        args.dense_root
        if args.dense_root.is_absolute()
        else project / args.dense_root
    )
    selected_bundle = dense_root / dataset
    selected_dense = selected_bundle / "raw_cell_dense_coordinates.csv.gz"
    if not selected_dense.is_file():
        raise FileNotFoundError(
            f"{dataset}: trajectory-aware dense coordinates missing: {selected_dense}"
        )
    # Visualization-only coordinate override.  The accepted plotting grammar
    # and all formal A0/direction tables remain unchanged.
    palette.discover_bundle_dir = lambda _project_root, _dataset: dense_root / _dataset
    style = FigureAPI(base, palette)
    data = base.prepare_dataset(project, dataset, palette)
    data = replace_with_current_formal_tree_tables(data, tree_root, dataset)
    node_pt, direction_edges, direction_summary, direction_audit = load_direction_tables(
        direction_root, dataset
    )
    root_colors = {
        root: ROOT_LINE_COLORS[index % len(ROOT_LINE_COLORS)]
        for index, root in enumerate(data["roots"])
    }
    display_by_root = {
        root: style.build_display_structures(
            data,
            root,
            args.max_display_components,
            args.max_skeleton_terminals,
        )
        for root in data["roots"]
    }

    out_dir = output_root / dataset
    manifest = []
    segment_rows = []
    overview, segment_audit = build_overview(
        dataset,
        data,
        style,
        args,
        root_colors,
        display_by_root,
        node_pt,
        direction_edges,
    )
    overview_base = out_dir / f"{dataset}_exact_anchor_direction_overview_v3"
    save_figure(overview, overview_base, args.dpi)
    segment_rows.extend({"figure": "overview", **row} for row in segment_audit)
    manifest.append(
        {
            "dataset": dataset,
            "figure_type": "overview",
            "root_cluster": "ALL",
            "png": str(overview_base.with_suffix(".png")),
            "pdf": str(overview_base.with_suffix(".pdf")),
            "svg": str(overview_base.with_suffix(".svg")),
        }
    )

    for index, root in enumerate(data["roots"]):
        letter = chr(65 + index)
        figure, segment_audit = build_detail(
            dataset,
            root,
            letter,
            data,
            style,
            args,
            root_colors[root],
            display_by_root[root],
            node_pt,
            direction_edges,
        )
        base = out_dir / f"{dataset}_{letter}_{root}_exact_anchor_direction_v3"
        save_figure(figure, base, args.dpi)
        segment_rows.extend(
            {"figure": f"detail_{root}", **row} for row in segment_audit
        )
        manifest.append(
            {
                "dataset": dataset,
                "figure_type": "detail",
                "root_cluster": root,
                "png": str(base.with_suffix(".png")),
                "pdf": str(base.with_suffix(".pdf")),
                "svg": str(base.with_suffix(".svg")),
            }
        )

    pd.DataFrame(manifest).to_csv(out_dir / "DIRECTION_FIGURE_MANIFEST.csv", index=False)
    pd.DataFrame(segment_rows).to_csv(
        out_dir / "DISPLAY_SEGMENT_DIRECTION_AUDIT.csv", index=False
    )
    audit = {
        "dataset": dataset,
        "n_figures": len(manifest),
        "direction_method_id": str(direction_summary.direction_method_id.iloc[0]),
        "direction_config_hash": str(direction_summary.direction_config_hash.iloc[0]),
        "formal_direction_audit": direction_audit,
        "frozen_topology_modified": False,
        "star_is_exact_anchor": True,
        "pseudotime_used": True,
        "pseudotime_luminance_transform": (
            "within-component monotone rank; exact anchors remain zero"
        ),
        "overview_root_color_assignment": "maximal formal U per node",
        "overview_cell_colour": (
            "root hue from maximal formal U; within-root luminance is "
            "pseudotime rank"
        ),
        "overview_display_sampling": (
            "balanced across six pseudotime bins; formal values unchanged"
        ),
        "overview_colourbars": "one dark-to-light gradient bar per root",
        "direction_arrows_used": True,
        "rna_velocity_claimed": False,
        "visualization_base": str(base_path),
        "dense_coordinate_source": str(selected_dense),
        "trajectory_aware_display_embedding": True,
        "formal_tree_or_direction_modified": False,
    }
    (out_dir / "DIRECTION_FIGURE_AUDIT.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"[PASS] {dataset}: {len(manifest)} directional figures")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Visualize v7.4.6 exact-anchor constrained direction."
    )
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument(
        "--tree-root",
        type=Path,
        default=Path("outputs/v7_4_7_0_all7_relation_aware_FINAL/trees"),
    )
    parser.add_argument(
        "--direction-root",
        type=Path,
        default=Path("outputs/v7_4_6_direction_candidate"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/figures/v7_4_6_exact_anchor_direction_candidate"),
    )
    parser.add_argument(
        "--dense-root",
        type=Path,
        default=Path("outputs/v7_8_1_frozen_A0_trajectory_aware_embedding"),
        help="Per-dataset raw_cell_dense_coordinates.csv.gz root used only for display.",
    )
    parser.add_argument("--datasets", nargs="+", default=DATASETS)
    parser.add_argument("--max-display-components", type=int, default=1)
    parser.add_argument("--max-skeleton-terminals", type=int, default=4)
    parser.add_argument("--max-background-points", type=int, default=55000)
    parser.add_argument("--spatial-max-background-points", type=int, default=65000)
    parser.add_argument("--max-active-points", type=int, default=24000)
    parser.add_argument("--spatial-max-active-points", type=int, default=28000)
    parser.add_argument("--overview-max-active-points", type=int, default=6000)
    parser.add_argument("--spatial-overview-max-active-points", type=int, default=7500)
    parser.add_argument("--background-size", type=float, default=1.4)
    parser.add_argument("--spatial-background-size", type=float, default=1.4)
    parser.add_argument("--active-size", type=float, default=3.4)
    parser.add_argument("--spatial-active-size", type=float, default=3.4)
    parser.add_argument("--overview-active-size", type=float, default=1.6)
    parser.add_argument("--spatial-overview-active-size", type=float, default=1.6)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--dpi", type=int, default=350)
    parser.add_argument("--invert-spatial-y", action="store_true")
    args = parser.parse_args()

    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "axes.spines.right": False,
            "axes.spines.top": False,
        }
    )
    project = args.project_root.resolve()
    tree_root = args.tree_root if args.tree_root.is_absolute() else project / args.tree_root
    direction_root = (
        args.direction_root
        if args.direction_root.is_absolute()
        else project / args.direction_root
    )
    output_root = (
        args.output_dir if args.output_dir.is_absolute() else project / args.output_dir
    )
    output_root.mkdir(parents=True, exist_ok=True)
    failures = []
    manifest = []
    for dataset in args.datasets:
        try:
            manifest.extend(
                run_dataset(
                    project,
                    tree_root,
                    direction_root,
                    output_root,
                    dataset,
                    args,
                )
            )
        except Exception as exc:
            failures.append({"dataset": dataset, "error": repr(exc)})
            print(f"[FAIL] {dataset}: {exc}")
    pd.DataFrame(manifest).to_csv(
        output_root / "ALL7_DIRECTION_FIGURE_MANIFEST.csv", index=False
    )
    pd.DataFrame(failures, columns=["dataset", "error"]).to_csv(
        output_root / "DIRECTION_FIGURE_FAILURES.csv", index=False
    )
    direction_status_path = direction_root / "RUN_STATUS.json"
    direction_status = (
        json.loads(direction_status_path.read_text(encoding="utf-8"))
        if direction_status_path.exists()
        else {}
    )
    status = {
        "datasets_requested": args.datasets,
        "datasets_completed": sorted({row["dataset"] for row in manifest}),
        "n_figures": len(manifest),
        "failures": failures,
        "backend": "python",
        "source_topology_modified_by_visualization": False,
        "pseudotime_layer": direction_status.get(
            "method_id", "v7.4.7.0_relation_aware_exact_anchor_direction"
        ),
        "formal_tree_root": str(tree_root),
        "style_source": "accepted biological interpretation direction figures",
    }
    (output_root / "RUN_STATUS.json").write_text(
        json.dumps(status, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    if failures:
        print("[FINAL] PARTIAL_DIRECTION_VISUALIZATION")
        return 2
    print("[FINAL] ALL7_DIRECTION_VISUALIZATION_PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
