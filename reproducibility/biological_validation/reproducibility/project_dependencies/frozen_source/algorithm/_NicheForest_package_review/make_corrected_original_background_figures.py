#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Corrected post-soft figures drawn on the original cell backgrounds.

This script fixes the earlier lightweight output by using the existing raw-cell
spatial/UMAP coordinates and the accepted CMI-E / tree-tree plotting functions,
then overlays v6.3 biological labels directly on those backgrounds.
"""

from __future__ import annotations

import argparse
import math
import sys
from types import SimpleNamespace
from pathlib import Path

ALGORITHM_ROOT = Path(__file__).resolve().parents[1]
for p in [ALGORITHM_ROOT, ALGORITHM_ROOT / "建树", ALGORITHM_ROOT / "可视化", ALGORITHM_ROOT / "标签"]:
    sp = str(p)
    if sp not in sys.path:
        sys.path.insert(0, sp)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.transforms import Bbox
import h5py
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

import make_cmi_e_visualization as cmiviz
import make_tree_tree_interaction_visualization as inter
import make_tree_tree_interaction_all_true_biolabel as alltrue
from postsoft_biological_explanation_utils import (
    DATASET,
    LABEL_VERSION,
    clean_label,
    common_parser,
    ensure_structure,
    label_for,
    label_map,
    load_v63_labels,
    major_for,
    normalize_path,
    output_root,
    parse_int,
    read_csv,
    run_dir,
    save_fig_all,
    standardize_edges,
    write_md,
)


ROOT_COLORS = {0: "#D1495B", 1: "#2E5EAA", 2: "#3E8E68", 3: "#8A5FA2"}
EVENT_ORDER = ["collision", "promotion", "inhibition"]
EVENT_COLORS = {"collision": "#D9A441", "promotion": "#2E9E44", "inhibition": "#B64342"}
DEFAULT_DATASETS = ["GSE", "GSE193460", "GSE245582", "xenium_breast", "xenium_lung", "xenium_melanoma", "xenium_pancreatic"]
ACTIVE_LABEL_SOURCE = LABEL_VERSION
GRAPH_CLUSTER_FIGURE_ROOT = Path("outputs/CB_figure/all_datasets_graph_constrained_clusters_auto_k_detailed")
GRAPH_CLUSTER_COLORS = [
    "#4477AA",
    "#EE6677",
    "#228833",
    "#CC3311",
    "#AA3377",
    "#66CCEE",
    "#EE7733",
    "#0077BB",
    "#BBBB22",
    "#33BBEE",
    "#EE3377",
    "#009988",
    "#997700",
    "#CC6677",
    "#882255",
    "#44AA99",
    "#DDCC77",
]


def corrected_root(project_root: Path) -> Path:
    return project_root / "outputs" / "CB_figure" / f"trajectory_postsoft_explainability_{DATASET}_v1" / "06_corrected_original_background"


def node_int(value) -> int | None:
    return parse_int(value)


def load_raw_cells(project_root: Path) -> pd.DataFrame:
    path = project_root / "outputs" / "raw_cell_dense_embedding_bundle" / DATASET / "raw_cell_dense_coordinates.csv.gz"
    if not path.is_file():
        raise FileNotFoundError(path)
    cols = ["cell_id", "spatial_1", "spatial_2", "umap_1", "umap_2", "cell_type", "slice", "metacell"]
    df = pd.read_csv(path, usecols=lambda c: c in cols)
    for col, default in [("cell_type", "Unassigned"), ("slice", DATASET)]:
        if col not in df.columns:
            df[col] = default
    df["node_id"] = df["metacell"].map(node_int)
    df = df.dropna(subset=["node_id", "spatial_1", "spatial_2", "umap_1", "umap_2"]).copy()
    df["node_id"] = df["node_id"].astype(int)
    df["cell_type"] = df["cell_type"].fillna("Unassigned").astype(str)
    df["slice"] = df["slice"].fillna("slice").astype(str)
    return df


def output_root_for_dataset(project_root: Path) -> Path:
    return project_root / "outputs" / "CB_figure" / f"trajectory_postsoft_explainability_{DATASET}_v1"


def load_labels_for_dataset(project_root: Path) -> tuple[pd.DataFrame, str]:
    ann = load_v63_labels(project_root, DATASET)
    return ann, LABEL_VERSION


def palette(values: list[str]) -> dict[str, str]:
    fixed = {
        "Tumor": "#E98A2C",
        "Background": "#C9D2DE",
        "T_cell": "#2E5EAA",
        "T cell": "#2E5EAA",
        "T/NK": "#2E5EAA",
        "shared": "#7F8994",
    }
    cmap = plt.get_cmap("tab20")
    vals = list(dict.fromkeys([str(v) for v in values]))
    out = {}
    j = 0
    for v in vals:
        if v in fixed:
            out[v] = fixed[v]
        else:
            out[v] = matplotlib.colors.to_hex(cmap(j % 20))
            j += 1
    return out


def get_graph_cluster_colors(n_clusters: int) -> list[str]:
    n_clusters = int(n_clusters)
    if n_clusters <= len(GRAPH_CLUSTER_COLORS):
        return GRAPH_CLUSTER_COLORS[:n_clusters]
    colors = list(GRAPH_CLUSTER_COLORS)
    seen = {color.lower() for color in colors}
    for cmap_name in ["tab20", "tab20b", "tab20c", "Set3", "Dark2", "Paired"]:
        cmap = plt.get_cmap(cmap_name)
        n = getattr(cmap, "N", 20)
        for index in range(n):
            rgba = cmap(index % n)
            color = "#{:02x}{:02x}{:02x}".format(*[int(round(channel * 255)) for channel in rgba[:3]])
            if color.lower() not in seen:
                colors.append(color)
                seen.add(color.lower())
            if len(colors) >= n_clusters:
                return colors[:n_clusters]
    hsv = plt.get_cmap("hsv")
    while len(colors) < n_clusters:
        index = len(colors) - len(GRAPH_CLUSTER_COLORS)
        rgba = hsv((index * 0.61803398875) % 1.0)
        color = "#{:02x}{:02x}{:02x}".format(*[int(round(channel * 255)) for channel in rgba[:3]])
        if color.lower() not in seen:
            colors.append(color)
            seen.add(color.lower())
    return colors[:n_clusters]


def graph_cluster_summary_path(project_root: Path) -> Path:
    return project_root / GRAPH_CLUSTER_FIGURE_ROOT / DATASET / "stages" / "02A_graph_constrained_cluster_summary.csv"


def graph_cluster_count(project_root: Path) -> int | None:
    path = graph_cluster_summary_path(project_root)
    if not path.is_file():
        return None
    summary = pd.read_csv(path)
    if "cluster" not in summary.columns or summary.empty:
        return None
    return int(summary["cluster"].astype(str).str.extract(r"(\d+)")[0].astype(int).max())


def dense_matrix(matrix) -> np.ndarray:
    if sparse.issparse(matrix):
        return matrix.toarray().astype(float)
    return np.asarray(matrix, dtype=float)


def read_metacell_cluster_arrays(meta_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with h5py.File(meta_path, "r") as h5:
        expression = np.asarray(h5["X"], dtype=float)
        if "obsm" not in h5 or "spatial" not in h5["obsm"]:
            raise ValueError(f"{DATASET}: no obsm/spatial matrix in {meta_path}")
        meta_xy = np.asarray(h5["obsm"]["spatial"], dtype=float)[:, :2]
        if "obs" in h5 and "n_cells" in h5["obs"]:
            weights = np.asarray(h5["obs"]["n_cells"], dtype=float)
        else:
            weights = np.ones(expression.shape[0], dtype=float)
    return expression, meta_xy, weights


def weighted_cluster_centroids(coords: np.ndarray, labels: np.ndarray, weights: np.ndarray) -> np.ndarray:
    n = int(np.nanmax(labels)) + 1
    out = np.full((n, coords.shape[1]), np.nan, dtype=float)
    for group in range(n):
        mask = labels == group
        if mask.any():
            out[group] = np.average(coords[mask], axis=0, weights=np.maximum(weights[mask], 1.0))
    return out


def spatially_order_graph_labels(raw_labels: np.ndarray, meta_xy: np.ndarray, weights: np.ndarray) -> np.ndarray:
    centroids = weighted_cluster_centroids(meta_xy, raw_labels, weights)
    x_rank = (centroids[:, 0] - np.nanmin(centroids[:, 0])) / max(float(np.ptp(centroids[:, 0])), 1e-8)
    y_rank = (centroids[:, 1] - np.nanmin(centroids[:, 1])) / max(float(np.ptp(centroids[:, 1])), 1e-8)
    order = np.argsort(y_rank + 0.35 * x_rank)
    mapping = {int(raw): int(display) for display, raw in enumerate(order)}
    return np.asarray([mapping[int(label)] for label in raw_labels], dtype=int)


def graph_constrained_metacell_labels(project_root: Path, final_root: Path, n_clusters: int) -> np.ndarray:
    meta_path = project_root / "data" / "metacell_inputs" / f"{DATASET}_metacell.h5ad"
    if not meta_path.is_file():
        raise FileNotFoundError(meta_path)
    expression, meta_xy, weights = read_metacell_cluster_arrays(meta_path)
    edges = standardize_edges(read_csv(run_dir(final_root, DATASET) / "final_selected_backbone_tree_edges.csv"))
    n_nodes = int(expression.shape[0])
    target = min(max(8, int(n_clusters)), n_nodes - 1)
    variable = np.nanstd(expression, axis=0) > 1e-7
    if not variable.any():
        variable = np.ones(expression.shape[1], dtype=bool)
    z = expression[:, variable]
    z = (z - np.nanmean(z, axis=0)) / np.maximum(np.nanstd(z, axis=0), 1e-8)
    features = PCA(n_components=min(10, z.shape[0] - 1, z.shape[1]), random_state=7).fit_transform(z)

    connectivity = sparse.lil_matrix((n_nodes, n_nodes), dtype=np.int8)
    if not edges.empty and "root_pos" in edges.columns:
        root_edges = edges.loc[pd.to_numeric(edges["root_pos"], errors="coerce") == 0]
        for row in root_edges.itertuples(index=False):
            u, v = int(row.source), int(row.target)
            if 0 <= u < n_nodes and 0 <= v < n_nodes:
                connectivity[u, v] = 1
                connectivity[v, u] = 1
    neighbours = NearestNeighbors(n_neighbors=min(3, n_nodes)).fit(features).kneighbors(return_distance=False)
    for node, local_neighbours in enumerate(neighbours):
        for neighbour in local_neighbours[1:]:
            connectivity[node, int(neighbour)] = 1
            connectivity[int(neighbour), node] = 1
    connectivity.setdiag(1)
    raw_labels = AgglomerativeClustering(
        n_clusters=target,
        linkage="ward",
        connectivity=connectivity.tocsr(),
    ).fit_predict(features).astype(int)
    return spatially_order_graph_labels(raw_labels, meta_xy, weights)


def load_graph_cluster_background(project_root: Path, final_root: Path, raw: pd.DataFrame) -> SimpleNamespace | None:
    n_clusters = graph_cluster_count(project_root)
    if n_clusters is None:
        print(f"[WARN] {DATASET}: graph-constrained cluster summary not found; falling back to cell_type background", flush=True)
        return None
    labels_by_metacell = graph_constrained_metacell_labels(project_root, final_root, n_clusters)
    raw_labels = np.full(len(raw), -1, dtype=int)
    valid = (raw["node_id"].to_numpy(int) >= 0) & (raw["node_id"].to_numpy(int) < len(labels_by_metacell))
    raw_labels[valid] = labels_by_metacell[raw.loc[valid, "node_id"].to_numpy(int)]
    return SimpleNamespace(
        n_clusters=int(n_clusters),
        labels_by_metacell=labels_by_metacell,
        raw_labels=raw_labels,
        colors=get_graph_cluster_colors(n_clusters),
        source=str(graph_cluster_summary_path(project_root)),
    )


def metacell_coords(raw: pd.DataFrame, x: str = "umap_1", y: str = "umap_2") -> pd.DataFrame:
    return raw.groupby("node_id", as_index=False)[[x, y]].mean().rename(columns={x: "x", y: "y"})


def meta_matrix(coords: pd.DataFrame) -> np.ndarray:
    n = int(coords["node_id"].max()) + 1
    out = np.full((n, 2), np.nan, dtype=float)
    for r in coords.itertuples(index=False):
        out[int(r.node_id), 0] = float(r.x)
        out[int(r.node_id), 1] = float(r.y)
    return out


def projection_from_raw(raw: pd.DataFrame, neutral_background: bool = False) -> tuple[dict, np.ndarray, pd.DataFrame]:
    if neutral_background:
        projection = {
            "coords": raw[["umap_1", "umap_2"]].to_numpy(float),
            "labels": np.zeros(len(raw), dtype=int),
            "_cluster_colors": ["#DDE3EA"],
        }
    else:
        pal = palette(raw["cell_type"].value_counts().index.tolist())
        labels_text = raw["cell_type"].astype(str)
        code_map = {v: i for i, v in enumerate(pal)}
        projection = {
            "coords": raw[["umap_1", "umap_2"]].to_numpy(float),
            "labels": labels_text.map(code_map).to_numpy(int),
            "_cluster_colors": [pal[v] for v in pal],
        }
    coords = metacell_coords(raw, "umap_1", "umap_2")
    return projection, meta_matrix(coords), coords


def roots_meta(rd: Path) -> pd.DataFrame:
    roots = read_csv(rd / "resolved_roots.csv")
    if roots.empty:
        return pd.DataFrame(columns=["root_pos", "root_index", "root_id"])
    if "root_pos" not in roots.columns:
        if "root_rank" in roots.columns:
            roots["root_pos"] = pd.to_numeric(roots["root_rank"], errors="coerce") - 1
        else:
            roots["root_pos"] = np.arange(len(roots), dtype=int)
    if "root_index" not in roots.columns:
        for col in ["resolved_index", "subset_index", "node_id", "root_index"]:
            if col in roots.columns:
                roots["root_index"] = roots[col]
                break
    if "root_index" not in roots.columns:
        roots["root_index"] = np.nan
    if "root_id" not in roots.columns:
        if "resolved_obs_name" in roots.columns:
            roots["root_id"] = roots["resolved_obs_name"].astype(str)
        else:
            roots["root_id"] = roots["root_index"].map(lambda x: f"MC_{int(x):05d}" if pd.notna(x) else "")
    roots["root_pos"] = pd.to_numeric(roots["root_pos"], errors="coerce")
    roots["root_index"] = pd.to_numeric(roots["root_index"], errors="coerce")
    return roots.dropna(subset=["root_pos", "root_index"])[["root_pos", "root_index", "root_id"]].assign(
        root_pos=lambda d: d["root_pos"].astype(int),
        root_index=lambda d: d["root_index"].astype(int),
    )


def draw_tree(ax, edges: pd.DataFrame, coords: np.ndarray, root_filter: int | None = None, lw: float = 1.35, alpha: float = 0.88):
    sub = edges if root_filter is None else edges[edges["root_pos"] == int(root_filter)]
    for r in sub.itertuples(index=False):
        s, t = int(r.source), int(r.target)
        if s >= len(coords) or t >= len(coords) or not np.isfinite(coords[[s, t]]).all():
            continue
        color = ROOT_COLORS.get(int(r.root_pos), "#555555")
        ax.plot([coords[s, 0], coords[t, 0]], [coords[s, 1], coords[t, 1]], color=color, lw=lw, alpha=alpha, zorder=5)


def _bbox_overlaps(box, boxes) -> bool:
    expanded = box.expanded(1.18, 1.30)
    return any(expanded.overlaps(old) for old in boxes)


def add_nonoverlap_labels(
    ax,
    items: list[dict],
    max_labels: int = 12,
    fontsize: float = 5.4,
    box_alpha: float = 0.94,
) -> int:
    """Place labels with fast approximate display-space collision checks."""
    offsets = [
        (8, 8), (-8, 8), (8, -8), (-8, -8),
        (18, 0), (-18, 0), (0, 18), (0, -18),
        (28, 12), (-28, 12), (28, -12), (-28, -12),
        (38, 22), (-38, 22), (38, -22), (-38, -22),
        (55, 0), (-55, 0), (0, 38), (0, -38),
        (68, 30), (-68, 30), (68, -30), (-68, -30),
        (82, 42), (-82, 42), (82, -42), (-82, -42),
        (96, 0), (-96, 0), (0, 54), (0, -54),
    ]
    kept = []
    placed = 0
    fig = ax.figure
    px_per_pt = fig.dpi / 72.0
    for item in items:
        if placed >= max_labels:
            break
        x, y = float(item["x"]), float(item["y"])
        if not np.isfinite([x, y]).all():
            continue
        text = str(item["text"])
        lines = text.splitlines() or [text]
        max_chars = max(len(line) for line in lines)
        width = max(28.0, max_chars * fontsize * px_per_pt * 0.58 + 9.0)
        height = max(14.0, len(lines) * fontsize * px_per_pt * 1.28 + 8.0)
        color = item.get("color", "#1A1D21")
        weight = item.get("weight", "normal")
        anchor = ax.transData.transform((x, y))
        for dx, dy in offsets:
            xytext = anchor + np.asarray([dx * px_per_pt, dy * px_per_pt])
            if dx >= 0:
                x0, x1 = xytext[0], xytext[0] + width
            else:
                x0, x1 = xytext[0] - width, xytext[0]
            y0, y1 = xytext[1] - height / 2.0, xytext[1] + height / 2.0
            box = Bbox.from_extents(x0, y0, x1, y1)
            if _bbox_overlaps(box, kept):
                continue
            ax.annotate(
                text,
                xy=(x, y),
                xytext=(dx, dy),
                textcoords="offset points",
                ha="left" if dx >= 0 else "right",
                va="center",
                fontsize=fontsize,
                color=color,
                weight=weight,
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#C8CED8", lw=0.45, alpha=box_alpha),
                arrowprops=dict(arrowstyle="-", color="#AEB4BD", lw=0.45, shrinkA=0, shrinkB=3),
                zorder=30,
            )
            kept.append(box.expanded(1.12, 1.22))
            placed += 1
            break
    return placed


def draw_root_markers(ax, roots: pd.DataFrame, coords: np.ndarray, ann_map: dict[int, dict], label_items: list[dict] | None = None) -> None:
    if roots is None or roots.empty:
        return
    for r in roots.itertuples(index=False):
        rp = int(r.root_pos)
        node = int(r.root_index)
        if node >= len(coords) or not np.isfinite(coords[node]).all():
            continue
        color = ROOT_COLORS.get(rp, "#555555")
        ax.scatter(
            [coords[node, 0]],
            [coords[node, 1]],
            s=140,
            marker="*",
            c=color,
            edgecolors="black",
            linewidths=0.9,
            zorder=20,
        )
        if label_items is not None:
            label_items.append(
                {
                    "x": coords[node, 0],
                    "y": coords[node, 1],
                    "text": f"Root R{rp}\nN{node}\n{label_for(ann_map, node)}",
                    "color": color,
                    "weight": "bold",
                }
            )


def selected_tree_label_nodes(edges: pd.DataFrame, root_filter: int | None, roots: pd.DataFrame | None, max_nodes: int) -> list[int]:
    sub = edges if root_filter is None else edges[edges["root_pos"] == int(root_filter)]
    nodes = sorted(set(sub["source"].astype(int).tolist()) | set(sub["target"].astype(int).tolist()))
    priority: list[int] = []
    if roots is not None and not roots.empty and root_filter is not None:
        hit = roots[roots["root_pos"].astype(int) == int(root_filter)]
        priority.extend(hit["root_index"].astype(int).tolist())
    sources = set(sub["source"].astype(int).tolist())
    targets = set(sub["target"].astype(int).tolist())
    terminals = sorted(targets - sources)
    starts = sorted(sources - targets)
    degree = {}
    for r in sub.itertuples(index=False):
        degree[int(r.source)] = degree.get(int(r.source), 0) + 1
        degree[int(r.target)] = degree.get(int(r.target), 0) + 1
    hubs = [n for n, _ in sorted(degree.items(), key=lambda x: (-x[1], x[0]))]
    priority.extend(starts + terminals + hubs + nodes)
    return list(dict.fromkeys(priority))[:max_nodes]


def label_tree_nodes(
    ax,
    edges: pd.DataFrame,
    coords: np.ndarray,
    ann_map: dict[int, dict],
    root_filter: int | None = None,
    roots: pd.DataFrame | None = None,
    max_labels: int = 12,
):
    label_items = []
    root_nodes = set()
    if roots is not None and root_filter is not None:
        root_subset = roots[roots["root_pos"].astype(int) == int(root_filter)].copy()
        root_nodes = set(root_subset["root_index"].astype(int).tolist()) if not root_subset.empty else set()
        draw_root_markers(ax, root_subset, coords, ann_map, label_items)
    nodes = selected_tree_label_nodes(edges, root_filter, roots, max_labels)
    for node in nodes:
        if node in root_nodes:
            continue
        if node < len(coords) and np.isfinite(coords[node]).all():
            label_items.append(
                {
                    "x": coords[node, 0],
                    "y": coords[node, 1],
                    "text": f"N{node}\n{label_for(ann_map, node)}",
                    "color": "#1A1D21",
                }
            )
    add_nonoverlap_labels(ax, label_items, max_labels=max_labels, fontsize=5.2)


def draw_cell_background(ax, raw: pd.DataFrame, x: str, y: str, color_by: str = "cell_type", alpha: float = 0.32, s: float = 1.2):
    pal = palette(raw[color_by].astype(str).value_counts().index.tolist())
    order = sorted(raw[color_by].astype(str).unique().tolist(), key=lambda k: {"Background": 0, "Tumor": 1, "T_cell": 2}.get(k, 10))
    for key in order:
        sub = raw[raw[color_by].astype(str) == key]
        local_alpha = 0.22 if str(key) == "Background" else max(alpha, 0.46)
        local_s = s if str(key) == "Background" else max(s, 1.5)
        ax.scatter(sub[x], sub[y], s=local_s, c=pal[str(key)], alpha=local_alpha, linewidths=0, rasterized=True, label=str(key), zorder=0)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal", adjustable="box")
    for spine in ax.spines.values():
        spine.set_color("#D3D8DE")
        spine.set_linewidth(0.8)


def draw_cluster_cell_background(ax, raw: pd.DataFrame, x: str, y: str, color_by: str = "cell_type", alpha: float = 0.20, s: float = 0.85):
    pal = palette(raw[color_by].astype(str).value_counts().index.tolist())
    order = sorted(raw[color_by].astype(str).unique().tolist(), key=lambda k: {"Background": 0, "Tumor": 1, "T_cell": 2}.get(k, 10))
    for key in order:
        sub = raw[raw[color_by].astype(str) == key]
        if sub.empty:
            continue
        ax.scatter(sub[x], sub[y], s=s, c=pal[str(key)], alpha=alpha, linewidths=0, rasterized=True, label=str(key), zorder=0)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal", adjustable="box")
    for spine in ax.spines.values():
        spine.set_color("#D3D8DE")
        spine.set_linewidth(0.8)


def draw_graph_cluster_cell_background(
    ax,
    raw: pd.DataFrame,
    x: str,
    y: str,
    graph_bg: SimpleNamespace | None,
    alpha: float = 0.26,
    s: float = 0.72,
    max_points: int = 12000,
):
    if graph_bg is None:
        draw_cluster_cell_background(ax, raw, x, y, color_by="cell_type", alpha=0.16, s=s)
        return
    labels = np.asarray(graph_bg.raw_labels, dtype=int)
    colors = list(graph_bg.colors)
    valid = np.isfinite(raw[x].to_numpy(float)) & np.isfinite(raw[y].to_numpy(float)) & (labels >= 0)
    if not valid.any():
        draw_cluster_cell_background(ax, raw, x, y, color_by="cell_type", alpha=0.16, s=s)
        return
    valid_idx = np.flatnonzero(valid)
    if valid_idx.size > int(max_points):
        rng = np.random.default_rng(20260710 + int(graph_bg.n_clusters))
        keep = []
        keep_mask = np.zeros(len(raw), dtype=bool)
        min_per_cluster = 24
        for cluster in range(int(graph_bg.n_clusters)):
            idx = np.flatnonzero(valid & (labels == cluster))
            if idx.size == 0:
                continue
            selected = idx if idx.size <= min_per_cluster else rng.choice(idx, size=min_per_cluster, replace=False)
            keep.append(selected)
            keep_mask[selected] = True
        base_idx = np.concatenate(keep) if keep else np.array([], dtype=int)
        remaining = valid_idx[~keep_mask[valid_idx]]
        quota = max(0, int(max_points) - base_idx.size)
        if remaining.size > quota:
            remaining = rng.choice(remaining, size=quota, replace=False)
        valid_idx = np.concatenate([base_idx, remaining])
    point_labels = labels[valid_idx]
    point_colors = np.asarray([colors[int(label)] if 0 <= int(label) < len(colors) else "#D2D6DC" for label in point_labels])
    ax.scatter(
        raw.iloc[valid_idx][x],
        raw.iloc[valid_idx][y],
        s=s,
        c=point_colors,
        alpha=alpha,
        linewidths=0,
        rasterized=True,
        zorder=0,
    )
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal", adjustable="box")
    for spine in ax.spines.values():
        spine.set_color("#D3D8DE")
        spine.set_linewidth(0.8)


def root_subset_for_edges(roots: pd.DataFrame, edges: pd.DataFrame, root_filter: int | None = None) -> pd.DataFrame:
    if roots is None or roots.empty:
        return roots
    if root_filter is not None:
        return roots[roots["root_pos"].astype(int) == int(root_filter)].copy()
    if edges is None or edges.empty or "root_pos" not in edges.columns:
        return roots.copy()
    rps = sorted(set(edges["root_pos"].astype(int).tolist()))
    return roots[roots["root_pos"].astype(int).isin(rps)].copy()


def label_tree_nodes_dense(
    ax,
    edges: pd.DataFrame,
    coords: np.ndarray,
    ann_map: dict[int, dict],
    root_filter: int | None = None,
    roots: pd.DataFrame | None = None,
    max_labels: int = 30,
    fontsize: float = 4.7,
) -> int:
    label_items = []
    root_subset = root_subset_for_edges(roots, edges, root_filter) if roots is not None else pd.DataFrame()
    root_nodes = set()
    if root_subset is not None and not root_subset.empty:
        root_nodes = set(root_subset["root_index"].astype(int).tolist())
        draw_root_markers(ax, root_subset, coords, ann_map, label_items)
    nodes = selected_tree_label_nodes(edges, root_filter, roots, max_nodes=max_labels)
    for node in nodes:
        if node in root_nodes:
            continue
        if node < len(coords) and np.isfinite(coords[node]).all():
            label_items.append(
                {
                    "x": coords[node, 0],
                    "y": coords[node, 1],
                    "text": f"N{node}\n{label_for(ann_map, node)}",
                    "color": "#1A1D21",
                }
            )
    return add_nonoverlap_labels(ax, label_items, max_labels=max_labels, fontsize=fontsize)


def draw_tree_panel_on_background(
    ax,
    raw: pd.DataFrame,
    x: str,
    y: str,
    graph_bg: SimpleNamespace | None,
    coords: np.ndarray,
    edges: pd.DataFrame,
    ann_map: dict[int, dict],
    roots: pd.DataFrame,
    title: str,
    root_filter: int | None = None,
    invert_y: bool = False,
    lw: float = 1.45,
    alpha: float = 0.88,
    max_labels: int = 30,
) -> int:
    draw_graph_cluster_cell_background(ax, raw, x, y, graph_bg, alpha=0.25, s=0.68)
    draw_tree(ax, edges, coords, root_filter=root_filter, lw=lw, alpha=alpha)
    placed = label_tree_nodes_dense(ax, edges, coords, ann_map, root_filter=root_filter, roots=roots, max_labels=max_labels)
    if invert_y:
        ax.invert_yaxis()
    ax.set_title(title, loc="left")
    return placed


def make_refinement_labeled_corrected(
    project_root: Path,
    final_root: Path,
    raw: pd.DataFrame,
    ann_map: dict[int, dict],
    out: Path,
    graph_bg: SimpleNamespace | None = None,
) -> None:
    rd = run_dir(final_root, DATASET)
    before = standardize_edges(read_csv(rd / "initial_backbone_root_specific_tree_edges.csv"))
    if before.empty:
        before = standardize_edges(read_csv(rd / "progression_backbone_tree_edges.csv"))
    after = standardize_edges(read_csv(rd / "final_selected_backbone_tree_edges.csv"))
    if after.empty:
        after = standardize_edges(read_csv(rd / "refined_root_specific_tree_edges.csv"))
    if before.empty or after.empty:
        raise FileNotFoundError(f"{DATASET}: missing refinement before/after backbone edge tables")

    umap_coords = meta_matrix(metacell_coords(raw, "umap_1", "umap_2"))
    spatial_coords = meta_matrix(metacell_coords(raw, "spatial_1", "spatial_2"))
    roots = roots_meta(rd)
    rdir = out / "03_tree_refinement_original_background_labeled"
    rdir.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(13.8, 12.0), facecolor="white")
    gs = GridSpec(2, 2, figure=fig, left=0.055, right=0.985, top=0.91, bottom=0.06, hspace=0.18, wspace=0.12)
    ax = fig.add_subplot(gs[0, 0])
    draw_tree_panel_on_background(ax, raw, "spatial_1", "spatial_2", graph_bg, spatial_coords, before, ann_map, roots, "A  Before refinement: original spatial slice, merged trees", invert_y=True, max_labels=34)
    ax = fig.add_subplot(gs[0, 1])
    draw_tree_panel_on_background(ax, raw, "umap_1", "umap_2", graph_bg, umap_coords, before, ann_map, roots, "B  Before refinement: UMAP slice, merged trees", max_labels=34)
    ax = fig.add_subplot(gs[1, 0])
    draw_tree_panel_on_background(ax, raw, "spatial_1", "spatial_2", graph_bg, spatial_coords, after, ann_map, roots, "C  After refinement: original spatial slice, merged trees", invert_y=True, max_labels=34, lw=1.6)
    ax = fig.add_subplot(gs[1, 1])
    draw_tree_panel_on_background(ax, raw, "umap_1", "umap_2", graph_bg, umap_coords, after, ann_map, roots, "D  After refinement: UMAP slice, merged trees", max_labels=34, lw=1.6)
    fig.suptitle(f"{DATASET}: labeled tree-refinement before/after on spatial and UMAP backgrounds", fontsize=13.2, weight="semibold")
    save_fig_all(fig, rdir / f"{DATASET}_refinement_before_after_merged_spatial_umap_original_background_labeled_v2", dpi=300)

    rows = []
    for rp in sorted(set(before["root_pos"].astype(int).tolist()) | set(after["root_pos"].astype(int).tolist())):
        fig = plt.figure(figsize=(13.8, 12.0), facecolor="white")
        gs = GridSpec(2, 2, figure=fig, left=0.055, right=0.985, top=0.91, bottom=0.06, hspace=0.18, wspace=0.12)
        ax = fig.add_subplot(gs[0, 0])
        p1 = draw_tree_panel_on_background(ax, raw, "spatial_1", "spatial_2", graph_bg, spatial_coords, before, ann_map, roots, f"A  Before refinement: original spatial slice, R{rp}", root_filter=rp, invert_y=True, max_labels=28)
        ax = fig.add_subplot(gs[0, 1])
        p2 = draw_tree_panel_on_background(ax, raw, "umap_1", "umap_2", graph_bg, umap_coords, before, ann_map, roots, f"B  Before refinement: UMAP slice, R{rp}", root_filter=rp, max_labels=28)
        ax = fig.add_subplot(gs[1, 0])
        p3 = draw_tree_panel_on_background(ax, raw, "spatial_1", "spatial_2", graph_bg, spatial_coords, after, ann_map, roots, f"C  After refinement: original spatial slice, R{rp}", root_filter=rp, invert_y=True, max_labels=28, lw=1.6)
        ax = fig.add_subplot(gs[1, 1])
        p4 = draw_tree_panel_on_background(ax, raw, "umap_1", "umap_2", graph_bg, umap_coords, after, ann_map, roots, f"D  After refinement: UMAP slice, R{rp}", root_filter=rp, max_labels=28, lw=1.6)
        fig.suptitle(f"{DATASET}: labeled tree-refinement before/after for R{rp}", fontsize=13.2, weight="semibold")
        save_fig_all(fig, rdir / f"{DATASET}_refinement_before_after_R{rp}_spatial_umap_original_background_labeled_v2", dpi=300)
        rows.append({"dataset": DATASET, "root_pos": rp, "before_edges": int((before["root_pos"].astype(int) == rp).sum()), "after_edges": int((after["root_pos"].astype(int) == rp).sum()), "labels_spatial_before": p1, "labels_umap_before": p2, "labels_spatial_after": p3, "labels_umap_after": p4})

    pd.DataFrame(rows).to_csv(rdir / f"{DATASET}_refinement_labeled_figure_manifest_v2.csv", index=False, encoding="utf-8-sig")


def make_cmi_corrected(project_root: Path, final_root: Path, raw: pd.DataFrame, ann_map: dict[int, dict], out: Path) -> None:
    rd = run_dir(final_root, DATASET)
    projection, meta_coords, _ = projection_from_raw(raw)
    cmi = cmiviz.load_cmi_table(rd)
    roots = cmiviz.load_roots_meta(rd, cmi)
    summary = cmiviz.compute_label_summary(cmi, read_csv(rd / "cmi_e_label_summary.csv"))
    args = argparse.Namespace(
        dpi=300,
        random_state=20260709,
        overlay_stable_per_root=12,
        overlay_confounded_per_root=8,
        overlay_conflict_per_root=8,
        show_neutral=False,
        overlay_neutral_edges=20,
        scatter_max_points=2200,
        heatmap_top_edges=28,
        base_edge_max_draw=900,
        lambda_drop=0.08,
        lambda_trust=0.02,
    )
    overlay = cmiviz.build_overlay_subset(cmi, args)
    top_edges = cmiviz.select_top_edges_for_heatmap(cmi, 28)
    cmi_dir = out / "01_cmi_e_original_background"
    cmi_dir.mkdir(parents=True, exist_ok=True)
    top_edges.to_csv(cmi_dir / f"{DATASET}_cmi_e_labeled_edges_on_original_background_v2.csv", index=False, encoding="utf-8-sig")

    fig = plt.figure(figsize=(13.2, 8.6), facecolor="white")
    gs = GridSpec(2, 2, figure=fig, left=0.055, right=0.985, top=0.88, bottom=0.08, hspace=0.30, wspace=0.25)
    ax_a = fig.add_subplot(gs[0, 0])
    cmiviz.plot_combined_candidate_overlay(
        ax_a,
        projection,
        meta_coords,
        roots,
        cmi,
        overlay,
        title="A  Original CMI-E overlay with v6.3 biological labels",
        show_legend=True,
        max_base_edges=900,
    )
    label_items = []
    draw_root_markers(ax_a, roots, meta_coords, ann_map, label_items)
    label_nodes = []
    for r in overlay.sort_values(["_class", "cmi_env_trust"], ascending=[True, False]).head(18).itertuples(index=False):
        label_nodes.extend([int(r.source), int(r.target)])
    root_node_ids = set(pd.to_numeric(roots.get("root_index", pd.Series(dtype=float)), errors="coerce").dropna().astype(int).tolist())
    for node in list(dict.fromkeys(label_nodes)):
        if node in root_node_ids:
            continue
        if node < len(meta_coords) and np.isfinite(meta_coords[node]).all():
            label_items.append(
                {
                    "x": meta_coords[node, 0],
                    "y": meta_coords[node, 1],
                    "text": f"N{node}\n{label_for(ann_map, node)}",
                    "color": "#1A1D21",
                }
            )
    add_nonoverlap_labels(ax_a, label_items, max_labels=12, fontsize=5.1)
    ax_b = fig.add_subplot(gs[0, 1])
    cmiviz.plot_raw_vs_env(ax_b, cmi, max_points=2200, seed=20260709, title_prefix="B")
    ax_c = fig.add_subplot(gs[1, 0])
    cmiviz.plot_drop_distribution(ax_c, cmi, title_prefix="C")
    ax_d = fig.add_subplot(gs[1, 1])
    cmiviz.plot_root_summary(ax_d, summary, roots, title_prefix="D")
    fig.suptitle(f"{DATASET}: CMI-E evidence on original background with biological labels", fontsize=14, weight="semibold")
    save_fig_all(fig, cmi_dir / f"{DATASET}_cmi_e_original_background_labeled_overview_v2", dpi=300)


def build_true_events(project_root: Path, final_root: Path, raw: pd.DataFrame, ann_map: dict[int, dict], out: Path):
    rd = run_dir(final_root, DATASET)
    projection, meta_coords, _ = projection_from_raw(raw, neutral_background=True)
    alltrue.DATASET = DATASET
    args = alltrue.make_args(project_root, final_root, out)
    tree_edges, _ = inter.load_tree_edges(rd)
    node_scores, _ = inter.load_node_scores(rd)
    collision_decisions, _ = inter.load_collision_decisions(rd)
    edge_mod, _ = inter.load_edge_modifiers(rd)
    pair_rel, _ = inter.load_pair_relations(rd)
    roots = inter.load_roots_meta(rd, tree_edges, tree_edges, node_scores, collision_decisions, edge_mod, pair_rel)
    soft_A, _ = inter.load_soft_membership(rd, len(meta_coords))
    primary = np.argmax(soft_A, axis=1) if soft_A is not None else None
    manifest, events = alltrue.true_event_records(project_root, final_root, meta_coords, primary, ann_map)
    return args, projection, meta_coords, tree_edges, roots, manifest, events


def representative_events(events: list[dict]) -> list[dict]:
    reps = []
    for kind in EVENT_ORDER:
        sub = [e for e in events if e.get("kind") == kind]
        if not sub:
            continue
        best = sorted(sub, key=lambda e: float(e.get("score", 0.0)), reverse=True)[0].copy()
        best["event_rank"] = len(reps) + 1
        best["event_code"] = f"{kind}_{len(reps)+1}"
        best["panel_label"] = chr(ord("A") + len(reps))
        reps.append(best)
    return reps


def raw_cells_for_roots(raw: pd.DataFrame, tree_edges: pd.DataFrame, roots: list[int]) -> pd.DataFrame:
    root_nodes = {}
    for rp in roots:
        sub = tree_edges[tree_edges["root_pos"] == int(rp)]
        root_nodes[int(rp)] = set(sub["source"].astype(int).tolist()) | set(sub["target"].astype(int).tolist())
    def cls(node):
        hits = [rp for rp, nodes in root_nodes.items() if int(node) in nodes]
        if len(hits) == 1:
            return f"R{hits[0]}"
        if len(hits) > 1:
            return "shared"
        return "background"
    out = raw.copy()
    out["tree_membership"] = out["node_id"].map(cls)
    return out


def roots_from_events(events: list[dict]) -> list[int]:
    roots = []
    for event in events:
        for rp in inter.event_pair_roots(event):
            if rp not in roots:
                roots.append(rp)
    return sorted(roots) if roots else [0, 1]


def event_for_coords(event: dict, coords: np.ndarray) -> dict:
    out = event.copy()
    nodes = []
    for key in ["source", "target", "node_id"]:
        val = event.get(key, None)
        if val is None or pd.isna(val):
            continue
        node = int(val)
        if 0 <= node < len(coords) and np.isfinite(coords[node]).all():
            nodes.append(node)
    if nodes:
        pts = coords[list(dict.fromkeys(nodes))]
        out["center_x"] = float(np.nanmean(pts[:, 0]))
        out["center_y"] = float(np.nanmean(pts[:, 1]))
    return out


def draw_tree_context_unique(ax, tree_edges: pd.DataFrame, coords: np.ndarray, roots_to_show: list[int]):
    if tree_edges.empty:
        return
    sub = tree_edges[tree_edges["root_pos"].astype(int).isin([int(r) for r in roots_to_show])].copy()
    if sub.empty:
        return
    sub["edge_a"] = sub[["source", "target"]].min(axis=1).astype(int)
    sub["edge_b"] = sub[["source", "target"]].max(axis=1).astype(int)
    counts = sub.groupby(["edge_a", "edge_b"])["root_pos"].nunique().rename("n_roots").reset_index()
    sub = sub.merge(counts, on=["edge_a", "edge_b"], how="left")
    drawn_shared = set()
    for rp in roots_to_show:
        one = sub[sub["root_pos"].astype(int) == int(rp)]
        for row in one.itertuples(index=False):
            key = (int(row.edge_a), int(row.edge_b))
            if int(row.n_roots) > 1:
                if key in drawn_shared:
                    continue
                drawn_shared.add(key)
                color, lw, alpha, z = "#858C95", 1.15, 0.62, 3
            else:
                color, lw, alpha, z = ROOT_COLORS.get(int(rp), "#555555"), 1.25, 0.78, 4
            inter.draw_edge(
                ax,
                coords,
                int(row.source),
                int(row.target),
                color=color,
                lw=lw,
                alpha=alpha,
                linestyle="-",
                solid_capstyle="round",
                zorder=z,
            )


def draw_tree_membership_background(ax, raw: pd.DataFrame, x: str, y: str):
    colors = {"background": "#AEB7C2", "shared": "#E3B33E", "R0": ROOT_COLORS[0], "R1": ROOT_COLORS[1], "R2": ROOT_COLORS[2]}
    sizes = {"background": 0.95, "shared": 2.8, "R0": 2.6, "R1": 2.6, "R2": 2.6}
    alphas = {"background": 0.28, "shared": 0.70, "R0": 0.52, "R1": 0.52, "R2": 0.52}
    for key in ["background", "shared", "R0", "R1", "R2"]:
        sub = raw[raw["tree_membership"] == key]
        if sub.empty:
            continue
        ax.scatter(sub[x], sub[y], s=sizes[key], c=colors[key], alpha=alphas[key], linewidths=0, rasterized=True, label=key, zorder=0)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal", adjustable="box")
    for spine in ax.spines.values():
        spine.set_color("#D3D8DE")
        spine.set_linewidth(0.8)


def tree_membership_legend(roots_to_show: list[int]) -> list[Line2D]:
    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#AEB7C2", markersize=4, label="other cells"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#E3B33E", markersize=4, label="shared cells"),
    ]
    for rp in roots_to_show:
        handles.append(Line2D([0], [0], marker="o", color="none", markerfacecolor=ROOT_COLORS.get(rp, "#777777"), markersize=4.5, label=f"cells in R{rp}"))
    handles.append(Line2D([0], [0], color="#858C95", lw=1.4, label="shared tree edge"))
    for rp in roots_to_show:
        handles.append(Line2D([0], [0], color=ROOT_COLORS.get(rp, "#777777"), lw=1.6, label=f"R{rp} tree edge"))
    return handles


def draw_event_roi_outline(ax, event: dict, coords: np.ndarray, args) -> None:
    color = EVENT_COLORS.get(event["kind"], "#5E6670")
    xlim, ylim = inter.roi_limits(event, coords, float(args.zoom_frac))
    ax.add_patch(
        Rectangle(
            (xlim[0], ylim[0]),
            xlim[1] - xlim[0],
            ylim[1] - ylim[0],
            fill=False,
            edgecolor=color,
            linewidth=1.2,
            linestyle="--",
            alpha=0.92,
            zorder=8,
        )
    )
    cx, cy = float(event["center_x"]), float(event["center_y"])
    ax.scatter([cx], [cy], s=30, c=color, edgecolors="white", linewidths=0.7, zorder=9)


def draw_interaction_overview_panel(
    ax,
    raw_membership: pd.DataFrame,
    x: str,
    y: str,
    coords: np.ndarray,
    roots: pd.DataFrame,
    tree_edges: pd.DataFrame,
    reps: list[dict],
    args,
    ann_map: dict[int, dict],
    title: str,
    invert_y: bool = False,
):
    roots_to_show = roots_from_events(reps)
    draw_tree_membership_background(ax, raw_membership, x, y)
    draw_tree_context_unique(ax, tree_edges, coords, roots_to_show)
    label_items = []
    root_subset = roots[roots["root_pos"].astype(int).isin(roots_to_show)] if roots is not None and not roots.empty else roots
    draw_root_markers(ax, root_subset, coords, ann_map, label_items)
    for e in reps:
        ec = event_for_coords(e, coords)
        draw_event_roi_outline(ax, ec, coords, args)
        node = e.get("node_id", e.get("source", None))
        if node is not None and pd.notna(node) and int(node) < len(coords) and np.isfinite(coords[int(node)]).all():
            label_items.append(
                {
                    "x": coords[int(node), 0],
                    "y": coords[int(node), 1],
                    "text": f"{e.get('event_code', e['kind'])}\nN{int(node)}\n{label_for(ann_map, int(node))}",
                    "color": EVENT_COLORS.get(e["kind"], "#222222"),
                    "weight": "bold",
                }
            )
    ax.legend(handles=tree_membership_legend(roots_to_show), loc="upper right", fontsize=5.4, frameon=True, facecolor="white", edgecolor="#D6DADF", framealpha=0.96)
    add_nonoverlap_labels(ax, label_items, max_labels=6, fontsize=5.6)
    ax.set_title(title, loc="left")
    if invert_y:
        ax.invert_yaxis()


def draw_local_relation_panel(
    ax,
    raw_membership: pd.DataFrame,
    x: str,
    y: str,
    coords: np.ndarray,
    tree_edges: pd.DataFrame,
    event: dict,
    args,
    ann_map: dict[int, dict],
    title: str,
    invert_y: bool = False,
    include_event_code: bool = False,
):
    ec = event_for_coords(event, coords)
    roots_here = roots_from_events([event])
    xlim, ylim = inter.roi_limits(ec, coords, max(float(args.zoom_frac), 0.28))
    draw_tree_membership_background(ax, raw_membership, x, y)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    draw_tree_context_unique(ax, tree_edges, coords, roots_here)
    inter.draw_event_mechanism(ax, ec, tree_edges, coords, xlim, ylim)
    node = event.get("node_id", event.get("source", None))
    if node is not None and pd.notna(node) and int(node) < len(coords) and np.isfinite(coords[int(node)]).all():
        prefix = f"{event.get('event_code', event.get('event_id', event['kind']))}\n" if include_event_code else ""
        add_nonoverlap_labels(
            ax,
            [
                {
                    "x": coords[int(node), 0],
                    "y": coords[int(node), 1],
                    "text": f"{prefix}N{int(node)}\n{label_for(ann_map, int(node))}",
                    "color": EVENT_COLORS.get(event["kind"], "#222222"),
                    "weight": "bold",
                }
            ],
            max_labels=1,
            fontsize=6.0,
        )
    if invert_y:
        ax.invert_yaxis()
    ax.set_title(title, loc="left")


def event_sort_key(event: dict) -> tuple[int, str, int]:
    kind = str(event.get("kind", ""))
    code = str(event.get("event_id", event.get("event_code", "")))
    rank = int(event.get("event_rank", 999999))
    return (EVENT_ORDER.index(kind) if kind in EVENT_ORDER else 99, code, rank)


def write_all_true_local_figures(
    idir: Path,
    raw: pd.DataFrame,
    spatial_coords: np.ndarray,
    meta_coords: np.ndarray,
    tree_edges: pd.DataFrame,
    events: list[dict],
    manifest: pd.DataFrame,
    args,
    ann_map: dict[int, dict],
) -> None:
    all_dir = idir / "all_true_events_spatial_umap_tree_colored_cells"
    (all_dir / "tables").mkdir(parents=True, exist_ok=True)
    manifest.to_csv(all_dir / f"{DATASET}_all_TRUE_events_spatial_umap_tree_colored_cells_manifest_v2.csv", index=False, encoding="utf-8-sig")
    for kind in EVENT_ORDER:
        (all_dir / kind / "figures").mkdir(parents=True, exist_ok=True)
    for event in sorted(events, key=event_sort_key):
        kind = str(event["kind"])
        event_id = str(event.get("event_id", event.get("event_code", f"{kind}_{int(event.get('event_rank', 0)):04d}")))
        roots_here = roots_from_events([event])
        raw_local = raw_cells_for_roots(raw, tree_edges, roots_here)
        fig = plt.figure(figsize=(13.0, 5.8), facecolor="white")
        gs = GridSpec(1, 2, figure=fig, left=0.055, right=0.985, top=0.84, bottom=0.08, wspace=0.13)
        ax_s = fig.add_subplot(gs[0, 0])
        draw_local_relation_panel(
            ax_s,
            raw_local,
            "spatial_1",
            "spatial_2",
            spatial_coords,
            tree_edges,
            event,
            args,
            ann_map,
            f"A  {event_id}: original spatial local relation",
            invert_y=True,
            include_event_code=True,
        )
        ax_u = fig.add_subplot(gs[0, 1])
        ax_u.legend(handles=tree_membership_legend(roots_here), loc="upper right", fontsize=5.8, frameon=True)
        draw_local_relation_panel(
            ax_u,
            raw_local,
            "umap_1",
            "umap_2",
            meta_coords,
            tree_edges,
            event,
            args,
            ann_map,
            f"B  {event_id}: UMAP local relation",
            include_event_code=True,
        )
        fig.suptitle(f"{DATASET} {kind} TRUE event {event_id}: spatial and UMAP tree-colored cells", fontsize=12.0, weight="semibold")
        save_fig_all(fig, all_dir / kind / "figures" / f"{DATASET}_{kind}_{event_id}_local_spatial_umap_tree_colored_cells_v2", dpi=300)


def make_interaction_corrected(project_root: Path, final_root: Path, raw: pd.DataFrame, ann_map: dict[int, dict], out: Path) -> None:
    args, projection, meta_coords, tree_edges, roots, manifest, events = build_true_events(project_root, final_root, raw, ann_map, out)
    reps = representative_events(events)
    idir = out / "02_tree_tree_original_background"
    idir.mkdir(parents=True, exist_ok=True)
    rep_manifest = pd.DataFrame([{k: v for k, v in e.items() if not isinstance(v, (list, dict))} for e in reps])
    rep_manifest.to_csv(idir / f"{DATASET}_representative_TRUE_interactions_v2.csv", index=False, encoding="utf-8-sig")

    roots_to_show = roots_from_events(reps)
    raw_global = raw_cells_for_roots(raw, tree_edges, roots_to_show)
    spatial_coords = meta_matrix(metacell_coords(raw, "spatial_1", "spatial_2"))

    fig = plt.figure(figsize=(14.0, 6.6), facecolor="white")
    gs = GridSpec(1, 2, figure=fig, left=0.055, right=0.985, top=0.88, bottom=0.08, wspace=0.12)
    ax_s = fig.add_subplot(gs[0, 0])
    draw_interaction_overview_panel(
        ax_s,
        raw_global,
        "spatial_1",
        "spatial_2",
        spatial_coords,
        roots,
        tree_edges,
        reps,
        args,
        ann_map,
        "A  Original spatial slice: representative TRUE tree-tree relations",
        invert_y=True,
    )
    ax_u = fig.add_subplot(gs[0, 1])
    draw_interaction_overview_panel(
        ax_u,
        raw_global,
        "umap_1",
        "umap_2",
        meta_coords,
        roots,
        tree_edges,
        reps,
        args,
        ann_map,
        "B  UMAP slice: representative TRUE tree-tree relations",
    )
    fig.suptitle(f"{DATASET}: representative tree-tree relations on spatial and UMAP backgrounds", fontsize=13.0, weight="semibold")
    save_fig_all(fig, idir / f"{DATASET}_tree_tree_representative_overview_original_background_v2", dpi=300)
    save_fig_all(fig, idir / f"{DATASET}_tree_tree_representative_overview_spatial_umap_tree_colored_cells_v2", dpi=300)

    for coord_name, x, y, coords, invert_y in [
        ("spatial", "spatial_1", "spatial_2", spatial_coords, True),
        ("umap", "umap_1", "umap_2", meta_coords, False),
    ]:
        fig = plt.figure(figsize=(8.5, 7.0), facecolor="white")
        ax = fig.add_subplot(1, 1, 1)
        draw_interaction_overview_panel(
            ax,
            raw_global,
            x,
            y,
            coords,
            roots,
            tree_edges,
            reps,
            args,
            ann_map,
            f"{DATASET}: representative TRUE tree-tree relations on {coord_name} background",
            invert_y=invert_y,
        )
        save_fig_all(fig, idir / f"{DATASET}_tree_tree_representative_overview_{coord_name}_tree_colored_cells_v2", dpi=300)

    for e in reps:
        kind = e["kind"]
        roots_here = [r for r in [e.get("pair_a"), e.get("pair_b"), e.get("root_pos"), e.get("tree_k"), e.get("tree_l")] if r is not None and pd.notna(r)]
        roots_here = sorted(set(int(r) for r in roots_here))
        raw_local = raw_cells_for_roots(raw, tree_edges, roots_here if roots_here else [0, 1])
        fig = plt.figure(figsize=(7.2, 6.2), facecolor="white")
        ax = fig.add_subplot(1, 1, 1)
        draw_local_relation_panel(
            ax,
            raw_local,
            "umap_1",
            "umap_2",
            meta_coords,
            tree_edges,
            e,
            args,
            ann_map,
            f"{DATASET} {kind}: local UMAP relation with tree-colored cells",
        )
        ax.legend(handles=tree_membership_legend(roots_here if roots_here else [0, 1]), loc="upper right", fontsize=6, frameon=True)
        save_fig_all(fig, idir / f"{DATASET}_{kind}_representative_local_tree_colored_cells_v2", dpi=300)

        fig = plt.figure(figsize=(13.0, 5.8), facecolor="white")
        gs = GridSpec(1, 2, figure=fig, left=0.055, right=0.985, top=0.84, bottom=0.08, wspace=0.13)
        ax_s = fig.add_subplot(gs[0, 0])
        draw_local_relation_panel(
            ax_s,
            raw_local,
            "spatial_1",
            "spatial_2",
            spatial_coords,
            tree_edges,
            e,
            args,
            ann_map,
            f"A  {kind}: original spatial local relation",
            invert_y=True,
        )
        ax_u = fig.add_subplot(gs[0, 1])
        draw_local_relation_panel(
            ax_u,
            raw_local,
            "umap_1",
            "umap_2",
            meta_coords,
            tree_edges,
            e,
            args,
            ann_map,
            f"B  {kind}: UMAP local relation",
        )
        ax_u.legend(handles=tree_membership_legend(roots_here if roots_here else [0, 1]), loc="upper right", fontsize=5.8, frameon=True)
        fig.suptitle(f"{DATASET} {kind}: representative local relation on spatial and UMAP backgrounds", fontsize=12.0, weight="semibold")
        save_fig_all(fig, idir / f"{DATASET}_{kind}_representative_local_spatial_umap_tree_colored_cells_v2", dpi=300)

    write_all_true_local_figures(idir, raw, spatial_coords, meta_coords, tree_edges, events, manifest, args, ann_map)


def make_final_corrected(
    project_root: Path,
    final_root: Path,
    raw: pd.DataFrame,
    ann_map: dict[int, dict],
    out: Path,
    graph_bg: SimpleNamespace | None = None,
) -> None:
    rd = run_dir(final_root, DATASET)
    edges = standardize_edges(read_csv(rd / "final_selected_backbone_tree_edges.csv"))
    umap_coords = meta_matrix(metacell_coords(raw, "umap_1", "umap_2"))
    spatial_coords = meta_matrix(metacell_coords(raw, "spatial_1", "spatial_2"))
    fdir = out / "04_final_trajectory_original_background"
    fdir.mkdir(parents=True, exist_ok=True)
    roots = roots_meta(rd)

    fig = plt.figure(figsize=(14.0, 6.6), facecolor="white")
    gs = GridSpec(1, 2, figure=fig, left=0.055, right=0.985, top=0.88, bottom=0.08, wspace=0.14)
    ax_s = fig.add_subplot(gs[0, 0])
    draw_tree_panel_on_background(
        ax_s,
        raw,
        "spatial_1",
        "spatial_2",
        graph_bg,
        spatial_coords,
        edges,
        ann_map,
        roots,
        "A  Original spatial slice with merged final trees and v6.3 labels",
        invert_y=True,
        lw=1.55,
        alpha=0.90,
        max_labels=34,
    )
    ax_u = fig.add_subplot(gs[0, 1])
    draw_tree_panel_on_background(
        ax_u,
        raw,
        "umap_1",
        "umap_2",
        graph_bg,
        umap_coords,
        edges,
        ann_map,
        roots,
        "B  UMAP slice with merged final trees and v6.3 labels",
        lw=1.55,
        alpha=0.90,
        max_labels=34,
    )
    fig.suptitle(f"{DATASET} final trajectory: merged trees on original spatial and dimensional-reduction backgrounds", fontsize=13.0, weight="semibold")
    save_fig_all(fig, fdir / f"{DATASET}_final_tree_merged_spatial_umap_original_background_labeled_v2", dpi=300)

    for rp in sorted(edges["root_pos"].astype(int).unique().tolist()):
        fig = plt.figure(figsize=(14.0, 6.6), facecolor="white")
        gs = GridSpec(1, 2, figure=fig, left=0.055, right=0.985, top=0.88, bottom=0.08, wspace=0.14)
        ax_s = fig.add_subplot(gs[0, 0])
        draw_tree_panel_on_background(
            ax_s,
            raw,
            "spatial_1",
            "spatial_2",
            graph_bg,
            spatial_coords,
            edges,
            ann_map,
            roots,
            f"A  Original spatial slice with final R{rp} tree and v6.3 labels",
            root_filter=rp,
            invert_y=True,
            lw=1.55,
            alpha=0.92,
            max_labels=28,
        )

        ax_u = fig.add_subplot(gs[0, 1])
        draw_tree_panel_on_background(
            ax_u,
            raw,
            "umap_1",
            "umap_2",
            graph_bg,
            umap_coords,
            edges,
            ann_map,
            roots,
            f"B  UMAP slice with final R{rp} tree and v6.3 labels",
            root_filter=rp,
            lw=1.55,
            alpha=0.92,
            max_labels=28,
        )

        fig.suptitle(f"{DATASET} final trajectory R{rp}: tree on original spatial and dimensional-reduction backgrounds", fontsize=13.0, weight="semibold")
        save_fig_all(fig, fdir / f"{DATASET}_final_tree_R{rp}_spatial_umap_original_background_labeled_v2", dpi=300)
    edges.to_csv(fdir / f"{DATASET}_final_tree_edges_used_for_original_background_v2.csv", index=False, encoding="utf-8-sig")


def parse_dataset_arg(value: str) -> list[str]:
    if str(value).strip().lower() in {"all", "*"}:
        return DEFAULT_DATASETS
    out = []
    for token in str(value).replace(";", ",").split(","):
        token = token.strip()
        if token and token not in out:
            out.append(token)
    return out or [DATASET]


def run_dataset(dataset: str, project_root: Path, final_root: Path) -> None:
    global DATASET, ACTIVE_LABEL_SOURCE
    DATASET = dataset
    alltrue.DATASET = DATASET
    out = corrected_root(project_root)
    out.mkdir(parents=True, exist_ok=True)
    ensure_structure(output_root_for_dataset(project_root))
    ann, ACTIVE_LABEL_SOURCE = load_labels_for_dataset(project_root)
    ann_map = label_map(ann)
    raw = load_raw_cells(project_root)
    print(f"[CORRECTED] {DATASET}: raw cells={len(raw)}; metacells={raw['node_id'].nunique()}; labels={ACTIVE_LABEL_SOURCE}", flush=True)
    graph_bg = load_graph_cluster_background(project_root, final_root, raw)
    if graph_bg is not None:
        print(f"[CORRECTED] {DATASET}: graph-constrained cluster background C1-C{graph_bg.n_clusters}", flush=True)
    make_cmi_corrected(project_root, final_root, raw, ann_map, out)
    print(f"[CORRECTED] {DATASET}: CMI-E original-background labeled overview saved", flush=True)
    make_interaction_corrected(project_root, final_root, raw, ann_map, out)
    print(f"[CORRECTED] {DATASET}: representative/all TRUE tree-tree figures saved", flush=True)
    make_refinement_labeled_corrected(project_root, final_root, raw, ann_map, out, graph_bg)
    print(f"[CORRECTED] {DATASET}: refinement before/after spatial+UMAP labeled figures saved", flush=True)
    make_final_corrected(project_root, final_root, raw, ann_map, out, graph_bg)
    print(f"[CORRECTED] {DATASET}: final spatial+UMAP tree figures saved", flush=True)
    write_md(
        out / f"{DATASET}_corrected_original_background_README_v2.md",
        f"""
        # {DATASET} corrected original-background figures v2

        These figures replace the earlier lightweight figures. CMI-E and tree-tree
        relation panels are drawn on raw-cell backgrounds in both original spatial
        coordinates and UMAP coordinates. Tree-tree overview and local relation
        panels color raw cells by R0/R1 tree membership; cells not assigned to
        either representative tree are grey. Shared tree edges are drawn once in
        grey instead of overplotting root colors. Final trajectory panels are
        drawn on both original spatial coordinates and UMAP coordinates.

        All TRUE tree-tree local events are exported under
        `02_tree_tree_original_background/all_true_events_spatial_umap_tree_colored_cells/`.
        Each event has one spatial+UMAP two-panel figure; tree-owned cells use
        root colors, shared cells use yellow, and other cells use visible grey.

        Biological labels are `{ACTIVE_LABEL_SOURCE}` `display_label` values from the
        same CellMarker detailed v6.3 workflow used for GSE245582.
        Tree-refinement and final-tree figures are exported with both merged-tree
        and per-root spatial+UMAP panels under
        `03_tree_refinement_original_background_labeled/` and
        `04_final_trajectory_original_background/`.
        Tree-refinement and final-tree background colors use the frozen
        graph-constrained cluster palette (`C1-Ck`) from
        `all_datasets_graph_constrained_clusters_auto_k_detailed`, drawn softly
        so the trajectory remains the foreground signal.
        """,
    )


def main() -> None:
    parser = common_parser("Correct post-soft figures on original backgrounds")
    args = parser.parse_args()
    project_root = normalize_path(args.project_root, "project")
    final_root = normalize_path(args.final_root, "final")
    datasets = parse_dataset_arg(args.dataset)
    failures = []
    for dataset in datasets:
        try:
            run_dataset(dataset, project_root, final_root)
        except Exception as exc:
            failures.append((dataset, type(exc).__name__, str(exc)))
            print(f"[FAILED] {dataset}: {type(exc).__name__}: {exc}", flush=True)
    if failures:
        details = "; ".join(f"{d}: {t}: {m}" for d, t, m in failures)
        raise SystemExit(f"Failed datasets: {details}")


if __name__ == "__main__":
    main()
