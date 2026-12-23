#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Breast-style visualization adapter for the v7.4.6 frozen cluster-root forest.

The visual grammar is imported from the accepted breast plotting script.  This
adapter changes only the input layer required by the frozen method:

* roots are cell clusters represented by weighted exact-anchor sets;
* every root may own many disconnected components;
* component-wise MSTs are undirected because formal direction evidence is absent;
* dark-to-light intensity represents root-relative graph distance from a real
  exact anchor inside the displayed component; this is display-only structural
  depth, never formal pseudotime;
* the star is that representative exact-root anchor, not a 2D centroid and not
  a claim that the formal cluster root is a single metacell.

No frozen file is modified.  Display skeletons are deterministic readable
summaries of the largest-U components and do not replace the complete topology.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import textwrap
from typing import Dict, Iterable, List, Tuple

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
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


def load_breast_style_module(project_root: Path):
    source = project_root / "algorithm" / "标签" / "visualize_truth_first_pseudotime_skeletons_exact_breast_style.py"
    if not source.exists():
        raise FileNotFoundError(f"Accepted breast-style source script is missing: {source}")
    spec = importlib.util.spec_from_file_location("accepted_breast_style", source)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load breast-style source script: {source}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, source


def sample_frame(frame: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    if len(frame) <= n:
        return frame
    return frame.sample(n=n, random_state=seed)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def normalize_within_group(values: pd.Series) -> pd.Series:
    values = pd.to_numeric(values, errors="coerce").fillna(0.0).clip(lower=0.0)
    positive = values[values > 0]
    if positive.empty:
        return pd.Series(np.zeros(len(values)), index=values.index)
    lo, hi = positive.quantile([0.05, 0.95])
    if not np.isfinite(hi) or hi <= lo:
        return pd.Series(np.where(values > 0, 1.0, 0.0), index=values.index)
    return ((values - lo) / (hi - lo)).clip(0.0, 1.0)


def prepare_dataset(project_root: Path, dataset: str, style):
    formal_bundle = project_root / "NicheForest_v7_4_6_all7_reproduction_bundle"
    tree_dir = formal_bundle / "reproduced_results_test" / dataset
    data_dir = formal_bundle / "data" / dataset
    dense_bundle = style.discover_bundle_dir(project_root, dataset)

    bg = style.load_background_df(dense_bundle, dataset).copy()
    bg["cell_name"] = bg["cell_name"].astype(str)
    mapping = pd.read_csv(data_dir / "cell_to_metacell.csv")
    mapping["cell_name"] = mapping["cell_name"].astype(str)
    mapping["metacell_id"] = mapping["metacell_id"].astype(str)
    mapping = mapping[["cell_name", "metacell_id"]].drop_duplicates()
    node_domains = pd.read_csv(data_dir / "biological_node_domains.csv")
    node_domains["node_name"] = node_domains["node_name"].astype(str)
    node_to_id = dict(zip(node_domains.node_name, node_domains.node_id.astype(int)))
    mapping["node_id"] = mapping.metacell_id.map(node_to_id)
    if mapping.node_id.isna().any():
        raise ValueError(f"{dataset}: formal mapping contains metacells outside the node universe")
    mapping["node_id"] = mapping.node_id.astype(int)

    cells = bg.merge(mapping, on="cell_name", how="inner", validate="one_to_one")
    if len(cells) != len(bg):
        missing = len(bg) - len(cells)
        raise ValueError(f"{dataset}: {missing} coordinate cells do not align to the formal mapping")

    centroids = (
        cells.groupby(["node_id", "metacell_id"], as_index=False)
        .agg(
            spatial_x=("spatial_x", "mean"),
            spatial_y=("spatial_y", "mean"),
            umap_x=("umap_x", "mean"),
            umap_y=("umap_y", "mean"),
            mapped_cells=("cell_name", "size"),
        )
    )

    u = pd.read_csv(tree_dir / "U_BY_NODE.csv")
    u["node_name"] = u.node_name.astype(str)
    u_cols = [c for c in u.columns if c.startswith("U_")]
    roots = [c[2:] for c in u_cols]
    u_long = u[["node_id", *u_cols]].melt(
        id_vars="node_id", var_name="root_col", value_name="U"
    )
    u_long["root_cluster"] = u_long.root_col.str[2:]
    u_long = u_long.drop(columns="root_col")
    node_u_sum = u_long.groupby("node_id")["U"].transform("sum")
    u_long["root_specificity"] = np.divide(
        u_long["U"],
        node_u_sum,
        out=np.zeros(len(u_long), dtype=float),
        where=node_u_sum.to_numpy(float) > 0,
    )

    cell_u = cells.merge(u_long, on="node_id", how="left")
    cell_u["root_rank_U"] = cell_u.groupby("root_cluster", sort=False)["U"].transform(normalize_within_group)
    pivot = u.set_index("node_id")[u_cols]
    winner_index = np.argmax(pivot.to_numpy(float), axis=1)
    winner = pd.DataFrame(
        {
            "node_id": pivot.index.astype(int),
            "winner_root": [roots[i] for i in winner_index],
            "winner_U": np.max(pivot.to_numpy(float), axis=1),
            "winner_specificity": np.divide(
                np.max(pivot.to_numpy(float), axis=1),
                pivot.to_numpy(float).sum(axis=1),
                out=np.zeros(len(pivot), dtype=float),
                where=pivot.to_numpy(float).sum(axis=1) > 0,
            ),
        }
    )
    overview_cells = cells.merge(winner, on="node_id", how="left")
    overview_cells["winner_intensity"] = overview_cells.groupby("winner_root", sort=False)["winner_U"].transform(normalize_within_group)

    comp = pd.read_csv(tree_dir / "COMPONENT_DETAIL.csv")
    mst = pd.read_csv(tree_dir / "COMPONENT_MST_EDGES.csv")
    anchors = pd.read_csv(tree_dir / "ROOT_ANCHOR_SETS.csv")
    anchors["anchor_metacell"] = anchors.anchor_metacell.astype(str)
    anchors["node_id"] = anchors.anchor_metacell.map(node_to_id)
    if anchors.node_id.isna().any():
        raise ValueError(f"{dataset}: exact anchors do not align to the formal node universe")
    anchors["node_id"] = anchors.node_id.astype(int)

    interp_path = formal_bundle / "interpretation_results_all7" / "reports" / "ALL7_COMPONENT_INTERPRETATIONS.csv"
    interpretations = pd.read_csv(interp_path).fillna("") if interp_path.exists() else pd.DataFrame()
    if not interpretations.empty:
        interpretations = interpretations[interpretations.dataset == dataset].copy()

    return {
        "formal_bundle": formal_bundle,
        "tree_dir": tree_dir,
        "data_dir": data_dir,
        "bg": bg,
        "cells": cells,
        "cell_u": cell_u,
        "overview_cells": overview_cells,
        "centroids": centroids,
        "u": u,
        "roots": roots,
        "comp": comp,
        "mst": mst,
        "anchors": anchors,
        "interpretations": interpretations,
    }


def component_graph(dataset_data, root: str, component_id: int) -> Tuple[nx.Graph, pd.Series]:
    comp = dataset_data["comp"]
    mst = dataset_data["mst"]
    row = comp[(comp.root_cluster.astype(str) == root) & (comp.component_id.astype(int) == component_id)].iloc[0]
    nodes = [int(x) for x in str(row.node_ids).split("|") if x != ""]
    graph = nx.Graph()
    graph.add_nodes_from(nodes)
    sub = mst[(mst.root_cluster.astype(str) == root) & (mst.component_id.astype(int) == component_id)]
    for edge in sub.itertuples(index=False):
        graph.add_edge(int(edge.source), int(edge.target), weight=float(edge.edge_cost))
    return graph, row


def representative_subtree(
    graph: nx.Graph,
    anchor_nodes: Iterable[int],
    anchor_weight: Dict[int, float],
    anchor_positions: Dict[int, Tuple[float, float]],
    u_by_node: Dict[int, float],
    max_terminals: int,
) -> Tuple[set[Tuple[int, int]], List[List[int]], str, List[int]]:
    if graph.number_of_nodes() <= 1:
        return set(), [[int(next(iter(graph.nodes)))]], "singleton", list(graph.nodes)
    anchors = sorted(set(int(n) for n in anchor_nodes if n in graph))
    if anchors:
        # Use a real exact-root anchor, selected independently of the plotting
        # projection.  This guarantees that the displayed star is an anchor
        # metacell belonging to the formal root set and to this component.
        hub = max(anchors, key=lambda n: (anchor_weight.get(n, 0.0), -n))
        origin_nodes = [hub]
        origin_type = "max_weight_exact_anchor_display_hub_not_formal_single_root"
    else:
        origin_nodes = [max(graph.nodes, key=lambda n: (u_by_node.get(int(n), 0.0), -int(n)))]
        origin_type = "response_only_visual_origin_not_root"

    lengths, paths = nx.multi_source_dijkstra(graph, origin_nodes, weight="weight")
    tips = [int(n) for n, degree in graph.degree if degree == 1 and int(n) not in origin_nodes]
    if not tips:
        tips = [int(n) for n in graph.nodes if int(n) not in origin_nodes]
    tips = sorted(tips, key=lambda n: (-float(lengths.get(n, -np.inf)), n))[:max_terminals]
    selected: set[Tuple[int, int]] = set()
    selected_paths: List[List[int]] = []
    for tip in tips:
        path = paths.get(tip, [tip])
        selected_paths.append([int(n) for n in path])
        for a, b in zip(path[:-1], path[1:]):
            selected.add((min(int(a), int(b)), max(int(a), int(b))))
    return selected, selected_paths, origin_type, tips


def build_display_structures(dataset_data, root: str, max_components: int, max_terminals: int):
    comp = dataset_data["comp"]
    root_comp = comp[comp.root_cluster.astype(str) == root].sort_values(
        ["U_mass", "component_id"], ascending=[False, True]
    )
    selected = root_comp.head(max_components)
    total_mass = float(root_comp.U_mass.sum())
    u = dataset_data["u"].set_index("node_id")[f"U_{root}"].to_dict()
    anchor_frame = dataset_data["anchors"][dataset_data["anchors"].root_cluster.astype(str) == root]
    anchor_weight = dict(zip(anchor_frame.node_id.astype(int), anchor_frame.cluster_mass_weight.astype(float)))
    anchor_positions = position_map(dataset_data["centroids"], "umap_x", "umap_y")
    structures = []
    for rank, row in enumerate(selected.itertuples(index=False), start=1):
        graph, comp_row = component_graph(dataset_data, root, int(row.component_id))
        in_component = [n for n in anchor_weight if n in graph]
        display_edges, display_paths, origin_type, tips = representative_subtree(
            graph,
            in_component,
            anchor_weight,
            anchor_positions,
            u,
            max_terminals=max_terminals,
        )
        structures.append(
            {
                "rank": rank,
                "component_id": int(row.component_id),
                "component_hash": str(row.component_hash),
                "graph": graph,
                "display_edges": display_edges,
                "display_paths": display_paths,
                "anchor_nodes": in_component,
                "anchor_weight": anchor_weight,
                "display_hub_node": int(display_paths[0][0]),
                "origin_type": origin_type,
                "tips": tips,
                "U_mass": float(row.U_mass),
                "U_mass_fraction": float(row.U_mass / total_mass) if total_mass else 0.0,
                "n_nodes": int(row.n_nodes),
                "n_mst_edges": int(row.n_mst_edges),
            }
        )
    return structures, int(len(root_comp)), float(selected.U_mass.sum() / total_mass) if total_mass else 0.0


def position_map(centroids: pd.DataFrame, xcol: str, ycol: str) -> Dict[int, Tuple[float, float]]:
    return {
        int(r.node_id): (float(getattr(r, xcol)), float(getattr(r, ycol)))
        for r in centroids.dropna(subset=[xcol, ycol]).itertuples(index=False)
    }


def set_zoom(ax, frame: pd.DataFrame, xcol: str, ycol: str, margin: float):
    if frame.empty:
        return
    x0, x1 = frame[xcol].quantile([0.005, 0.995])
    y0, y1 = frame[ycol].quantile([0.005, 0.995])
    dx, dy = max(float(x1 - x0), 1e-9), max(float(y1 - y0), 1e-9)
    ax.set_xlim(float(x0 - margin * dx), float(x1 + margin * dx))
    ax.set_ylim(float(y0 - margin * dy), float(y1 + margin * dy))


def draw_context(ax, bg, xcol, ycol, args, spatial: bool):
    n = args.spatial_max_background_points if spatial else args.max_background_points
    size = args.spatial_background_size if spatial else args.background_size
    sampled = sample_frame(bg, n, args.random_state)
    ax.scatter(sampled[xcol], sampled[ycol], s=size, c="#D8DDE4", alpha=0.25, linewidths=0, rasterized=True, zorder=1)


def draw_root_cells(ax, frame, root: str, color: str, style, xcol: str, ycol: str, args, spatial: bool, intensity_col: str, specificity_col: str):
    n = args.spatial_max_active_points if spatial else args.max_active_points
    size = args.spatial_active_size if spatial else args.active_size
    sampled = sample_frame(frame, n, args.random_state + sum(map(ord, root)))
    colors = []
    neutral = np.asarray(mpl.colors.to_rgb("#D8DDE4"))
    for intensity, specificity in zip(sampled[intensity_col].fillna(0.0), sampled[specificity_col].fillna(0.0)):
        base = np.asarray(style.shade_root_color(color, 1.0 - float(intensity)))
        weight = 0.18 + 0.82 * float(np.clip(specificity, 0.0, 1.0))
        colors.append(tuple((1.0 - weight) * neutral + weight * base))
    ax.scatter(sampled[xcol], sampled[ycol], s=size, c=colors, alpha=0.66, linewidths=0, rasterized=True, zorder=2)


def structural_depth_cells(data, structures):
    """Map frozen component nodes to display-only distance from an exact anchor.

    The result is not formal pseudotime and does not orient or modify any edge.
    It exists only to reproduce the accepted dark-near/light-far visual grammar.
    """
    records = []
    for structure in structures:
        graph = structure["graph"]
        hub = int(structure["display_hub_node"])
        lengths = nx.single_source_dijkstra_path_length(graph, hub, weight="weight")
        node_order = list(lengths)
        values = pd.Series([float(lengths[node]) for node in node_order])
        if len(values) > 1:
            depth_values = (values.rank(method="average") - 1.0) / (len(values) - 1.0)
        else:
            depth_values = pd.Series([0.0])
        for node, depth in zip(node_order, depth_values):
            records.append((int(node), depth, int(structure["rank"])))
    depth = pd.DataFrame(records, columns=["node_id", "structural_depth", "display_component_rank"])
    if depth.empty:
        return data["cells"].iloc[0:0].assign(structural_depth=pd.Series(dtype=float))
    depth = depth.sort_values(["node_id", "display_component_rank"]).drop_duplicates("node_id")
    return data["cells"].merge(depth, on="node_id", how="inner", validate="many_to_one")


def draw_structural_depth_cells(ax, frame, color: str, style, xcol: str, ycol: str, args, spatial: bool):
    n = args.spatial_max_active_points if spatial else args.max_active_points
    size = args.spatial_active_size if spatial else args.active_size
    sampled = sample_frame(frame, n, args.random_state + 1701)
    colors = [style.shade_root_color(color, float(np.clip(depth, 0.0, 1.0))) for depth in sampled.structural_depth]
    ax.scatter(sampled[xcol], sampled[ycol], s=size, c=colors, alpha=0.78, linewidths=0, rasterized=True, zorder=2)


def smooth_polyline(points: np.ndarray, passes: int = 2) -> np.ndarray:
    out = np.asarray(points, dtype=float)
    if len(out) < 3:
        return out
    for _ in range(max(0, passes)):
        expanded = [out[0]]
        for a, b in zip(out[:-1], out[1:]):
            expanded.extend([0.75 * a + 0.25 * b, 0.25 * a + 0.75 * b])
        expanded.append(out[-1])
        out = np.asarray(expanded)
    return out


def collapse_degree_two_segments(
    edges: Iterable[Tuple[int, int]],
    preserve_nodes: Iterable[int] = (),
) -> List[Tuple[int, int]]:
    """Collapse linear degree-2 chains while retaining required display nodes.

    Representative exact-root anchors must remain segment endpoints.  Otherwise
    a degree-2 root can be topologically connected yet appear detached because a
    straight display segment bypasses its projected coordinate.
    """
    graph = nx.Graph()
    graph.add_edges_from((int(a), int(b)) for a, b in edges)
    if graph.number_of_edges() == 0:
        return []
    preserved = {int(n) for n in preserve_nodes if int(n) in graph}
    boundary = sorted(int(n) for n, degree in graph.degree if degree != 2 or int(n) in preserved)
    visited: set[Tuple[int, int]] = set()
    segments: List[Tuple[int, int]] = []
    for start in boundary:
        for neighbor in sorted(int(n) for n in graph.neighbors(start)):
            edge = (min(start, neighbor), max(start, neighbor))
            if edge in visited:
                continue
            visited.add(edge)
            previous, current = start, neighbor
            while graph.degree(current) == 2:
                following = sorted(int(n) for n in graph.neighbors(current) if int(n) != previous)[0]
                next_edge = (min(current, following), max(current, following))
                if next_edge in visited:
                    break
                visited.add(next_edge)
                previous, current = current, following
            if start != current:
                segments.append((start, current))
    return segments


def draw_structures(ax, structures, positions, color: str):
    for structure in structures:
        alpha = 0.96 if structure["rank"] == 1 else 0.55
        lw = 2.0 if structure["rank"] == 1 else 1.15
        hub = int(structure["display_hub_node"])
        for start, end in collapse_degree_two_segments(
            structure["display_edges"], preserve_nodes={hub}
        ):
            if start not in positions or end not in positions:
                continue
            x0, y0 = positions[start]
            x1, y1 = positions[end]
            ax.plot([x0, x1], [y0, y1], color=color, lw=lw, alpha=alpha, solid_capstyle="round", zorder=5)
        if structure["graph"].number_of_nodes() == 1:
            node = next(iter(structure["graph"].nodes))
            if node in positions:
                ax.scatter(*positions[node], s=38, c=[color], edgecolors="black", linewidths=0.5, zorder=6)


def draw_anchor_set(ax, data, root: str, positions, color: str, structures, max_points: int = 70):
    anchors = data["anchors"][data["anchors"].root_cluster.astype(str) == root].copy()
    component_anchor_nodes = {
        int(node)
        for structure in structures
        for node in structure["anchor_nodes"]
    }
    anchors = anchors[
        anchors.node_id.astype(int).isin(positions)
        & anchors.node_id.astype(int).isin(component_anchor_nodes)
    ].sort_values(
        ["cluster_mass_weight", "node_id"], ascending=[False, True]
    )
    if anchors.empty:
        return
    shown = anchors.head(max_points)
    xy = np.asarray([positions[int(n)] for n in shown.node_id])
    ax.scatter(xy[:, 0], xy[:, 1], marker="o", s=9, c=color, alpha=0.30, edgecolors="none", zorder=6)
    hub = int(structures[0]["display_hub_node"])
    if hub not in positions or hub not in component_anchor_nodes:
        raise ValueError(f"{root}: representative star is not an exact in-component anchor")
    ax.scatter(*positions[hub], marker="*", s=150, c=color, edgecolors="black", linewidths=0.75, zorder=8)


def setup_axis(ax, title: str, spatial: bool, invert_spatial_y: bool):
    ax.set_title(title, loc="left", fontsize=13.5, weight="semibold", color="#1A1D21", pad=10)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_aspect("equal", adjustable="box")
    ax.set_anchor("N")
    if spatial and invert_spatial_y:
        ax.invert_yaxis()


def interpretation_for(dataset_data, root: str, structures) -> Dict[str, str]:
    frame = dataset_data["interpretations"]
    empty = {
        "program": "not assessed",
        "meaning": "not assessed",
        "status": "not assessed",
        "why": "not assessed",
        "composition": "not assessed",
        "spatial": "not assessed",
        "limitations": "not assessed",
    }
    if frame.empty:
        return empty
    hashes = {str(s["component_hash"]) for s in structures}
    hit = frame[
        (frame.root_cluster.astype(str) == root)
        & (frame.component_hash.astype(str).isin(hashes))
    ]
    if hit.empty:
        return empty
    programs = list(
        dict.fromkeys(
            hit.candidate_process_code.astype(str)
            .str.replace("_", " ", regex=False)
            .str.strip()
        )
    )
    meanings = list(dict.fromkeys(hit.biological_meaning.astype(str)))
    statuses = list(dict.fromkeys(hit.interpretation_status.astype(str)))
    row = hit.sort_values(["U_mass", "component_id"], ascending=[False, True]).iloc[0]
    return {
        "program": " / ".join(programs),
        "meaning": " / ".join(meanings),
        "status": " / ".join(statuses),
        "why": str(row.get("why_this_process", "not assessed")),
        "composition": str(row.get("composition_evidence", "not assessed")),
        "spatial": str(row.get("spatial_evidence", "not assessed")),
        "limitations": str(row.get("limitations", "not assessed")),
    }


def wrap_info(label: str, value: str, width: int = 43) -> List[str]:
    text = f"{label}: {value}"
    return textwrap.wrap(text, width=width, break_long_words=False, break_on_hyphens=False) or [text]


def build_overview(dataset: str, data, style, args, root_colors, display_by_root, selection_rows):
    fig = plt.figure(figsize=(15.8, 7.3), facecolor="white")
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.12, 1.12, 0.58], wspace=0.10, left=0.035, right=0.985, top=0.90, bottom=0.12)
    ax_sp = fig.add_subplot(gs[0, 0])
    ax_um = fig.add_subplot(gs[0, 1])
    ax_info = fig.add_subplot(gs[0, 2])
    positions_sp = position_map(data["centroids"], "spatial_x", "spatial_y")
    positions_um = position_map(data["centroids"], "umap_x", "umap_y")
    for ax, xcol, ycol, spatial, positions, title in [
        (ax_sp, "spatial_x", "spatial_y", True, positions_sp, "A  Spatial structural skeleton"),
        (ax_um, "umap_x", "umap_y", False, positions_um, "B  Raw-cell UMAP structural skeleton"),
    ]:
        draw_context(ax, data["bg"], xcol, ycol, args, spatial)
        for root in data["roots"]:
            structures = display_by_root[root][0]
            active = structural_depth_cells(data, structures)
            draw_structural_depth_cells(ax, active, root_colors[root], style, xcol, ycol, args, spatial)
            draw_structures(ax, structures, positions, root_colors[root])
            draw_anchor_set(ax, data, root, positions, root_colors[root], structures)
        setup_axis(ax, title, spatial, args.invert_spatial_y)
        set_zoom(ax, data["overview_cells"], xcol, ycol, 0.035 if spatial else 0.06)

    ax_info.axis("off")
    lines = ["FROZEN ROOT STRUCTURES", "----------------------"]
    for index, root in enumerate(data["roots"]):
        structures, n_components, coverage = display_by_root[root]
        interpretation = interpretation_for(data, root, structures)
        lines.extend(
            [
                f"{chr(65 + index)}  {root:<5}  components={n_components}",
                f"   displayed={len(structures)}  U coverage={coverage:.1%}",
                f"   {interpretation['program']}",
            ]
        )
    lines.extend(
        [
            "",
            "VISUAL GRAMMAR",
            "--------------",
            "light gray = all-cell context",
            "root hue = formal root cluster",
            "dark = near anchor; light = far (display depth)",
            "dots = exact anchors in displayed component",
            "star = representative exact-root anchor",
            "lines = undirected representative MST",
            "",
            "INTERPRETATION CAUTION",
            "----------------------",
            "No arrows: formal direction is unavailable.",
            "Display depth is not formal pseudotime.",
            "Displayed components are a visual summary;",
            "the complete frozen forest remains unchanged.",
            "Component count is not trajectory count.",
        ]
    )
    ax_info.text(0.02, 0.98, "\n".join(lines), ha="left", va="top", family="monospace", fontsize=8.1, color="#1A1D21", linespacing=1.28)
    handles = [Line2D([0], [0], color=root_colors[r], marker="o", markersize=6.5, lw=2.0, label=f"{chr(65+i)}: {r}") for i, r in enumerate(data["roots"])]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.45, 0.028), ncol=min(4, len(handles)), frameon=False, fontsize=10, title="Frozen cluster roots", title_fontsize=10.5)
    fig.suptitle(f"{dataset} | Frozen cluster roots and undirected structural-depth skeletons", fontsize=16.2, weight="semibold", y=0.975, color="#1A1D21")
    return fig


def build_detail(dataset: str, root: str, letter: str, data, style, args, color: str, display):
    structures, n_components, coverage = display
    fig = plt.figure(figsize=(15.8, 7.3), facecolor="white")
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.12, 1.12, 0.58], wspace=0.10, left=0.035, right=0.985, top=0.90, bottom=0.12)
    ax_sp, ax_um, ax_info = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 2])
    active = structural_depth_cells(data, structures)
    positions_sp = position_map(data["centroids"], "spatial_x", "spatial_y")
    positions_um = position_map(data["centroids"], "umap_x", "umap_y")
    for ax, xcol, ycol, spatial, positions, title in [
        (ax_sp, "spatial_x", "spatial_y", True, positions_sp, "A  Spatial structural-depth skeleton"),
        (ax_um, "umap_x", "umap_y", False, positions_um, "B  Raw-cell UMAP structural skeleton"),
    ]:
        draw_context(ax, data["bg"], xcol, ycol, args, spatial)
        draw_structural_depth_cells(ax, active, color, style, xcol, ycol, args, spatial)
        draw_structures(ax, structures, positions, color)
        draw_anchor_set(ax, data, root, positions, color, structures)
        setup_axis(ax, title, spatial, args.invert_spatial_y)
        set_zoom(ax, active, xcol, ycol, 0.05 if spatial else 0.08)

    interpretation = interpretation_for(data, root, structures)
    anchor_count = int((data["anchors"].root_cluster.astype(str) == root).sum())
    ax_info.axis("off")
    lines = [
        f"STRUCTURAL CANDIDATE {letter}",
        "----------------------",
        f"Root cluster: {root}",
        f"Exact anchors: {anchor_count}",
        f"Formal components: {n_components}",
        f"Displayed components: {len(structures)}",
        f"Displayed U-mass: {coverage:.1%}",
        "Orientation: undirected",
        "",
        "BIOLOGICAL INTERPRETATION",
        "-------------------",
    ]
    lines.extend(wrap_info("Process", interpretation["program"]))
    lines.extend(wrap_info("Status", interpretation["status"]))
    lines.extend(["", "DISPLAYED COMPONENTS", "--------------------"])
    for structure in structures:
        lines.append(
            f"#{structure['component_id']}  nodes={structure['n_nodes']}  "
            f"U={structure['U_mass_fraction']:.1%}"
        )
        if structure["origin_type"].startswith("response_only"):
            lines.append("   no exact anchor; response-only")
    lines.extend(
        [
            "",
            "CAUTION",
            "-------",
            "No edge direction was inferred.",
            "Dark/light shows display-only structural depth.",
            "Skeleton selection is display-only.",
            "Complete frozen topology is unchanged.",
        ]
    )
    ax_info.text(0.02, 0.98, "\n".join(lines), ha="left", va="top", family="monospace", fontsize=8.2, color="#1A1D21", linespacing=1.30)
    gradient = mpl.colors.LinearSegmentedColormap.from_list("root_depth", [style.shade_root_color(color, 0.0), style.shade_root_color(color, 1.0)])
    sm = mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(0, 1), cmap=gradient)
    cax = fig.add_axes([0.335, 0.055, 0.27, 0.018])
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.set_ticks([0, 1], labels=["near anchor", "far from anchor"])
    cb.set_label("Root-relative graph-distance rank: dark = near, light = far (display only; not formal pseudotime)", fontsize=8.5)
    cb.ax.tick_params(labelsize=8, length=0)
    cb.outline.set_visible(False)
    fig.suptitle(f"{dataset} | Structural candidate {letter}: root cluster {root} | undirected frozen forest", fontsize=16.2, weight="semibold", y=0.975, color="#1A1D21")
    return fig


def run_dataset(project_root: Path, dataset: str, output_root: Path, style, source_script: Path, args):
    print(f"[DATASET] {dataset}")
    data = prepare_dataset(project_root, dataset, style)
    root_colors = {root: style.ROOT_COLORS[i % len(style.ROOT_COLORS)] for i, root in enumerate(data["roots"])}
    display_by_root = {}
    overview_display_by_root = {}
    selection_rows = []
    for root in data["roots"]:
        display = build_display_structures(data, root, args.max_display_components, args.max_skeleton_terminals)
        display_by_root[root] = display
        overview_display_by_root[root] = build_display_structures(
            data,
            root,
            args.overview_display_components,
            args.overview_skeleton_terminals,
        )
        structures, n_components, coverage = display
        for structure in structures:
            hub = int(structure["display_hub_node"])
            display_graph = nx.Graph()
            display_graph.add_edges_from(structure["display_edges"])
            star_display_degree = int(display_graph.degree(hub)) if hub in display_graph else 0
            rendered_segments = collapse_degree_two_segments(
                structure["display_edges"], preserve_nodes={hub}
            )
            star_is_rendered_segment_endpoint = any(
                hub == start or hub == end for start, end in rendered_segments
            )
            if structure["graph"].number_of_nodes() > 1 and (
                star_display_degree == 0 or not star_is_rendered_segment_endpoint
            ):
                raise ValueError(
                    f"{dataset} {root} component {structure['component_id']}: "
                    "representative exact-root anchor is not visibly attached to the displayed MST"
                )
            selection_rows.append(
                {
                    "dataset": dataset,
                    "root_cluster": root,
                    "component_id": structure["component_id"],
                    "component_hash": structure["component_hash"],
                    "display_rank": structure["rank"],
                    "n_nodes": structure["n_nodes"],
                    "n_mst_edges": structure["n_mst_edges"],
                    "display_edges": len(structure["display_edges"]),
                    "U_mass_fraction_within_root": structure["U_mass_fraction"],
                    "cumulative_display_U_mass_fraction": coverage,
                    "origin_type": structure["origin_type"],
                    "representative_exact_root_anchor_node_id": structure["display_hub_node"],
                    "star_is_exact_anchor": True,
                    "star_is_in_displayed_component": True,
                    "star_display_degree": star_display_degree,
                    "star_is_rendered_segment_endpoint": star_is_rendered_segment_endpoint,
                    "tree_modified": False,
                    "selection_is_display_only": True,
                }
            )

    out = output_root / dataset
    out.mkdir(parents=True, exist_ok=True)
    overview = build_overview(dataset, data, style, args, root_colors, overview_display_by_root, selection_rows)
    overview_base = out / f"{dataset}_frozen_cluster_roots_breast_style_overview"
    overview.savefig(overview_base.with_suffix(".png"), dpi=args.dpi, bbox_inches="tight", facecolor="white")
    overview.savefig(overview_base.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(overview)

    manifest = [
        {"dataset": dataset, "root_cluster": "ALL", "figure_type": "overview", "png": str(overview_base.with_suffix('.png').relative_to(output_root)), "pdf": str(overview_base.with_suffix('.pdf').relative_to(output_root))}
    ]
    for i, root in enumerate(data["roots"]):
        letter = chr(65 + i)
        fig = build_detail(dataset, root, letter, data, style, args, root_colors[root], display_by_root[root])
        base = out / f"{dataset}_{letter}_{root}_frozen_structural_candidate_breast_style"
        fig.savefig(base.with_suffix(".png"), dpi=args.dpi, bbox_inches="tight", facecolor="white")
        fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
        plt.close(fig)
        manifest.append({"dataset": dataset, "root_cluster": root, "figure_type": "root_detail", "png": str(base.with_suffix('.png').relative_to(output_root)), "pdf": str(base.with_suffix('.pdf').relative_to(output_root))})

    pd.DataFrame(selection_rows).to_csv(out / "DISPLAYED_STRUCTURE_SELECTION.csv", index=False)
    pd.DataFrame(manifest).to_csv(out / "VISUALIZATION_MANIFEST.csv", index=False)
    audit = {
        "dataset": dataset,
        "formal_source": str(data["formal_bundle"]),
        "accepted_breast_style_source_sha256": file_sha256(source_script),
        "roots": data["roots"],
        "components_modified": False,
        "mst_modified": False,
        "direction_inferred": False,
        "pseudotime_used": False,
        "visual_intensity": "within-component percentile rank of weighted graph distance from the maximum-weight exact anchor; display-only structural depth",
        "star_semantics": "maximum-weight exact-root anchor metacell inside the displayed component; representative member of the formal weighted anchor set",
        "display_rule": f"top {args.max_display_components} components by frozen U_mass; up to {args.max_skeleton_terminals} farthest tips from the representative exact-root anchor",
    }
    (out / "VISUALIZATION_AUDIT.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[PASS] {dataset}: {len(manifest)} figures")
    return manifest, selection_rows


def export_displayed_interpretations(project_root: Path, output_root: Path, selection_rows) -> None:
    """Export exact component-hash-matched interpretation records for displayed structures."""
    selected = pd.DataFrame(selection_rows)
    if selected.empty:
        return
    interpretation_path = (
        project_root
        / "NicheForest_v7_4_6_all7_reproduction_bundle"
        / "interpretation_results_all7"
        / "reports"
        / "ALL7_COMPONENT_INTERPRETATIONS.csv"
    )
    biological = pd.read_csv(interpretation_path).fillna("")
    keys = ["dataset", "root_cluster", "component_id", "component_hash"]
    merged = selected.merge(biological, on=keys, how="left", validate="one_to_one", indicator=True)
    missing = merged[merged["_merge"] != "both"]
    if not missing.empty:
        records = missing[keys].to_dict(orient="records")
        raise ValueError(f"Displayed components lack exact biological interpretation matches: {records}")
    merged = merged.drop(columns="_merge")
    merged["display_letter"] = merged.groupby("dataset", sort=False).cumcount().map(lambda i: chr(65 + i))
    ordered = [
        "dataset",
        "display_letter",
        "root_cluster",
        "component_id",
        "component_hash",
        "U_mass_fraction_within_root",
        "candidate_process_code",
        "candidate_process_chinese",
        "biological_meaning",
        "interpretation_status",
        "why_this_process",
        "spatial_evidence",
        "composition_evidence",
        "candidate_label_2",
        "candidate_score_2",
        "direction_status",
        "limitations",
        "final_human_label",
        "review_status",
        "selection_is_display_only",
        "tree_modified",
    ]
    report = merged[ordered]
    report.to_csv(output_root / "DISPLAYED_STRUCTURES_BIOLOGICAL_INTERPRETATIONS.csv", index=False, encoding="utf-8-sig")

    lines = [
        "# 当前可视化结构的生物学解释",
        "",
        "> 这里逐项解释图中展示的 20 个 root-specific representative components。",
        "> component count 不等于 trajectory count；这些是候选生物过程，正式人工标签仍需双人独立复核。",
        "> 所有记录均按 dataset + root_cluster + component_id + component_hash 与冻结结果精确连接。",
        "",
    ]
    for row in report.itertuples(index=False):
        process = row.candidate_process_chinese or "未解析的结构候选"
        lines.extend(
            [
                f"## {row.dataset} | {row.display_letter}: root {row.root_cluster} | component #{row.component_id}",
                "",
                f"- 候选过程：{process}",
                f"- 生物学含义：{row.biological_meaning}",
                f"- 判定状态：{row.interpretation_status}",
                f"- 判定理由：{row.why_this_process}",
                f"- 空间证据：{row.spatial_evidence}",
                f"- 组成证据：{row.composition_evidence}",
                f"- 方向状态：{row.direction_status}",
                f"- 局限性：{row.limitations}",
                f"- 人工复核：{row.review_status}",
                "",
            ]
        )
    (output_root / "DISPLAYED_STRUCTURES_BIOLOGICAL_INTERPRETATIONS.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Render v7.4.6 frozen cluster-root forests with the accepted breast visual grammar.")
    parser.add_argument("--project-root", required=True)
    parser.add_argument("--datasets", nargs="+", default=DATASETS)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--invert-spatial-y", action="store_true")
    parser.add_argument("--max-display-components", type=int, default=1)
    parser.add_argument("--max-skeleton-terminals", type=int, default=4)
    parser.add_argument("--overview-display-components", type=int, default=1)
    parser.add_argument("--overview-skeleton-terminals", type=int, default=4)
    parser.add_argument("--max-background-points", type=int, default=55000)
    parser.add_argument("--spatial-max-background-points", type=int, default=65000)
    parser.add_argument("--max-active-points", type=int, default=24000)
    parser.add_argument("--spatial-max-active-points", type=int, default=28000)
    parser.add_argument("--background-size", type=float, default=1.4)
    parser.add_argument("--spatial-background-size", type=float, default=1.4)
    parser.add_argument("--active-size", type=float, default=3.4)
    parser.add_argument("--spatial-active-size", type=float, default=3.4)
    parser.add_argument("--dpi", type=int, default=350)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    project_root = Path(args.project_root).resolve()
    output_root = Path(args.output_dir).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    unknown = [d for d in args.datasets if d not in DATASETS]
    if unknown:
        raise ValueError(f"Unknown datasets: {unknown}")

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
    style, source_script = load_breast_style_module(project_root)
    all_manifest, all_selection = [], []
    failures = []
    for dataset in args.datasets:
        try:
            manifest, selection = run_dataset(project_root, dataset, output_root, style, source_script, args)
            all_manifest.extend(manifest)
            all_selection.extend(selection)
        except Exception as exc:
            failures.append({"dataset": dataset, "error": repr(exc)})
            print(f"[FAIL] {dataset}: {exc}")

    pd.DataFrame(all_manifest).to_csv(output_root / "MASTER_VISUALIZATION_MANIFEST.csv", index=False)
    pd.DataFrame(all_selection).to_csv(output_root / "MASTER_DISPLAYED_STRUCTURE_SELECTION.csv", index=False)
    export_displayed_interpretations(project_root, output_root, all_selection)
    pd.DataFrame(failures, columns=["dataset", "error"]).to_csv(output_root / "VISUALIZATION_FAILURES.csv", index=False)
    status = {
        "datasets_requested": args.datasets,
        "datasets_completed": sorted(set(r["dataset"] for r in all_manifest)),
        "failures": failures,
        "backend": "python",
        "accepted_breast_style_reused": True,
        "frozen_structure_modified": False,
        "pseudotime_used": False,
        "direction_inferred": False,
        "visual_intensity": "display-only within-component rank of root-relative weighted graph distance; dark near anchor, light far from anchor",
        "star_is_representative_exact_root_anchor": True,
        "spatial_and_umap_use_same_representative_paths": True,
    }
    (output_root / "RUN_SUMMARY.json").write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")
    if failures:
        print("[FINAL] PARTIAL_VISUALIZATION_FAILURE")
        return 2
    print("[FINAL] ALL7_BREAST_STYLE_VISUALIZATION_PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
