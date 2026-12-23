#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Rebuild and visualize the pancreatic Truth-First pipeline stage by stage.

This is a compatibility/orchestration layer for the current v7.4.3.2 output.  It
does not alter roots, assignments, tree topology, interaction decisions, CMI-E
evidence, Truth-First gates, or V3.2 labels.  A new multi-dimensional UMAP is
fitted and a two-dimensional component pair is selected only by geometric and
neighbourhood-preservation criteria.  Biological labels are never used for UMAP
selection.

The figure sequence mirrors the project's established visualization modules:

00 UMAP selection
01 root projection / anchors
02 candidate trees
03 soft assignment
04 tree-tree relations
05 CMI-E evidence
06 refinement before/after
07 Truth-First gate
08 structure-only biological endpoint context
09 full-sequence summary

Every biological panel is explicitly structure-only because the pancreatic
backbone has zero Truth-First-passed edges.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import anndata as ad
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgb
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch
import networkx as nx
import numpy as np
import pandas as pd
from scipy import sparse as sp
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.manifold import trustworthiness
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


# Runtime dataset name.  The original implementation targeted pancreatic; the
# same engine is now intentionally parameterised for every current dataset.
DATASET = "xenium_pancreatic"
INK = "#1A1D21"
MUTED = "#5E6670"
BORDER = "#D6DADF"
BACKGROUND = "#DDE2E8"
TREE_BG = "#AEB6C2"
ROOT_COLORS = ["#D1495B", "#2E5EAA", "#3E8E68"]
STABLE = "#2F7F5F"
CONFOUNDED = "#C4543C"
WEAK = "#9AA3AF"
ADDED = "#2F7F5F"
REMOVED = "#C4543C"
PASS = "#2F7F5F"
FAIL = "#C4543C"
DISCONNECTED = "#D39B3B"
ROOT_NAMES: dict[int, str] = {}

COMPARTMENT_COLORS = {
    "Epithelial": "#C98245",
    "T_NK": "#3F78B5",
    "Myeloid": "#7A5AA6",
    "B_PLASMA": "#D45C8A",
    "Endothelial": "#2F8C87",
    "Perivascular": "#8B6F47",
    "Stromal": "#6B9C52",
    "Mast": "#C65A4B",
    "Mixed": "#757575",
    "Unresolved": "#C9CDD2",
}

STATE_COLORS = {
    "baseline-like": "#BEC4CB",
    "proliferating": "#D1495B",
    "cytotoxic": "#2E5EAA",
    "memory-like": "#3E8E68",
    "checkpoint-associated": "#8A5FA2",
    "exhausted-like": "#B05A77",
    "regulatory-like": "#3C8FA8",
    "angiogenesis-associated": "#D9843B",
    "macrophage-repair-like": "#7E6B52",
}


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "font.size": 8,
            "axes.titlesize": 10,
            "axes.labelsize": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.7,
            "legend.frameon": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def root_color(root_pos: int) -> str:
    return ROOT_COLORS[int(root_pos) % len(ROOT_COLORS)]


def node_int(value: Any) -> int | None:
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return None
    text = str(value)
    match = re.search(r"(\d+)$", text)
    return int(match.group(1)) if match else None


def bool_series(values: pd.Series) -> pd.Series:
    return values.astype(str).str.strip().str.lower().isin({"true", "1", "yes", "y", "t"})


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.is_file() else pd.DataFrame()


def normalize_log1p(x: np.ndarray | sp.spmatrix, target_sum: float = 1e4) -> np.ndarray | sp.spmatrix:
    if sp.issparse(x):
        out = x.astype(np.float32).tocsr(copy=True)
        sums = np.asarray(out.sum(axis=1)).ravel().astype(np.float32)
        factors = np.divide(target_sum, sums, out=np.zeros_like(sums), where=sums > 0)
        out = out.multiply(factors[:, None]).tocsr()
        out.data = np.log1p(out.data)
        return out
    out = np.asarray(x, dtype=np.float32).copy()
    sums = out.sum(axis=1, dtype=np.float64).astype(np.float32)
    factors = np.divide(target_sum, sums, out=np.zeros_like(sums), where=sums > 0)
    out *= factors[:, None]
    np.log1p(out, out=out)
    return out


def take_rows(matrix: Any, rows: np.ndarray) -> np.ndarray | sp.spmatrix:
    rows = np.asarray(rows, dtype=int)
    order = np.argsort(rows)
    sorted_rows = rows[order]
    block = matrix[sorted_rows, :]
    inv = np.empty_like(order)
    inv[order] = np.arange(len(order))
    return block[inv]


def robust_rank(series: pd.Series, higher_better: bool = True) -> pd.Series:
    rank = series.rank(method="average", pct=True)
    return rank if higher_better else 1.0 - rank


def build_display_partition(
    meta_pcs: np.ndarray,
    full_edges: pd.DataFrame,
    meta_spatial: np.ndarray,
    requested_clusters: int,
) -> np.ndarray:
    """Build the graph-constrained display partition used by the CB figures.

    The inferred metacell tree is never changed.  This partition only contracts
    it to the tens-of-nodes visual scale used throughout ``CB_figure``.
    """
    n_meta = len(meta_pcs)
    n_clusters = max(2, min(int(requested_clusters), n_meta - 1))
    edges = full_edges[["source", "target"]].apply(pd.to_numeric, errors="coerce").dropna().astype(int)
    edges = edges.loc[
        edges["source"].between(0, n_meta - 1) & edges["target"].between(0, n_meta - 1)
    ]
    row = np.r_[edges["source"].to_numpy(), edges["target"].to_numpy()]
    col = np.r_[edges["target"].to_numpy(), edges["source"].to_numpy()]
    tree_connectivity = sp.csr_matrix((np.ones(len(row)), (row, col)), shape=(n_meta, n_meta))
    # Modern trees intentionally omit many low-evidence metacells.  Add the same
    # expression/spatial neighbourhood support used by graph-constrained
    # supernodes so omitted cells do not become thousands of disconnected
    # components during display-only contraction.
    expr_nn = NearestNeighbors(n_neighbors=min(16, n_meta)).fit(meta_pcs)
    expr_connectivity = expr_nn.kneighbors_graph(mode="connectivity")
    spatial_values = StandardScaler().fit_transform(meta_spatial)
    spatial_nn = NearestNeighbors(n_neighbors=min(9, n_meta)).fit(spatial_values)
    spatial_connectivity = spatial_nn.kneighbors_graph(mode="connectivity")
    connectivity = tree_connectivity.maximum(expr_connectivity).maximum(expr_connectivity.T)
    connectivity = connectivity.maximum(spatial_connectivity).maximum(spatial_connectivity.T).tocsr()
    model = AgglomerativeClustering(n_clusters=n_clusters, linkage="ward", connectivity=connectivity)
    raw_labels = model.fit_predict(meta_pcs)
    centroids = np.vstack([
        np.nanmedian(meta_spatial[raw_labels == label], axis=0) for label in range(n_clusters)
    ])
    x = (centroids[:, 0] - np.nanmin(centroids[:, 0])) / max(float(np.ptp(centroids[:, 0])), 1e-8)
    y = (centroids[:, 1] - np.nanmin(centroids[:, 1])) / max(float(np.ptp(centroids[:, 1])), 1e-8)
    order = np.argsort(y + 0.35 * x)
    remap = {int(raw): int(display) for display, raw in enumerate(order)}
    return np.asarray([remap[int(label)] for label in raw_labels], dtype=np.int32)


def aggregate_display_graph(
    coords: np.ndarray,
    labels: np.ndarray,
    edges: pd.DataFrame,
) -> tuple[np.ndarray, pd.DataFrame]:
    n_clusters = int(labels.max()) + 1
    centroids = np.vstack([np.nanmedian(coords[labels == k], axis=0) for k in range(n_clusters)])
    use = edges.copy()
    use["source"] = pd.to_numeric(use["source"], errors="coerce")
    use["target"] = pd.to_numeric(use["target"], errors="coerce")
    use = use.dropna(subset=["source", "target"])
    use["source"] = use["source"].astype(int)
    use["target"] = use["target"].astype(int)
    use = use.loc[
        use["source"].between(0, len(labels) - 1) & use["target"].between(0, len(labels) - 1)
    ].copy()
    use["source"] = labels[use["source"].to_numpy()]
    use["target"] = labels[use["target"].to_numpy()]
    use = use.loc[use["source"] != use["target"]].copy()
    lo = np.minimum(use["source"].to_numpy(), use["target"].to_numpy())
    hi = np.maximum(use["source"].to_numpy(), use["target"].to_numpy())
    use["display_lo"] = lo
    use["display_hi"] = hi
    group = [column for column in ["root_pos", "display_lo", "display_hi"] if column in use]
    use = use.sort_values(group).drop_duplicates(group, keep="first")
    use["source"] = use.pop("display_lo")
    use["target"] = use.pop("display_hi")
    return centroids, use


def segment_bundle_rate(coords: np.ndarray, edges: pd.DataFrame) -> float:
    """Penalize exact and near-parallel edge bundles in the display graph."""
    if len(edges) < 2:
        return 0.0
    e = edges[["source", "target"]].apply(pd.to_numeric, errors="coerce").dropna().astype(int)
    e = e.loc[e["source"].between(0, len(coords) - 1) & e["target"].between(0, len(coords) - 1)]
    if len(e) < 2:
        return 0.0
    a = coords[e["source"].to_numpy()]
    b = coords[e["target"].to_numpy()]
    vec = b - a
    length = np.linalg.norm(vec, axis=1)
    keep = length > 1e-10
    a, b, vec, length = a[keep], b[keep], vec[keep], length[keep]
    if len(length) < 2:
        return 0.0
    unit = vec / length[:, None]
    mid = 0.5 * (a + b)
    low, high = np.nanpercentile(coords, [1, 99], axis=0)
    diag = max(float(np.linalg.norm(high - low)), 1e-8)
    i, j = np.triu_indices(len(length), 1)
    angle_similarity = np.abs(np.sum(unit[i] * unit[j], axis=1))
    midpoint_distance = np.linalg.norm(mid[i] - mid[j], axis=1) / diag
    length_ratio = np.minimum(length[i], length[j]) / np.maximum(length[i], length[j])
    bundled = (angle_similarity > 0.94) & (midpoint_distance < 0.045) & (length_ratio > 0.35)
    return float(np.mean(bundled))


def segment_crossing_rate(coords: np.ndarray, edges: pd.DataFrame, seed: int, max_pairs: int = 30000) -> float:
    if edges.empty:
        return 1.0
    valid = edges[["source", "target", "root_pos"]].copy()
    valid["source"] = pd.to_numeric(valid["source"], errors="coerce")
    valid["target"] = pd.to_numeric(valid["target"], errors="coerce")
    valid = valid.dropna().astype({"source": int, "target": int, "root_pos": int})
    valid = valid.loc[
        valid["source"].between(0, len(coords) - 1) & valid["target"].between(0, len(coords) - 1)
    ]
    rng = np.random.default_rng(seed)
    crossings = 0
    tested = 0
    for _, sub in valid.groupby("root_pos"):
        arr = sub[["source", "target"]].to_numpy(int)
        m = len(arr)
        if m < 2:
            continue
        total = m * (m - 1) // 2
        n = min(max_pairs, total)
        if total <= max_pairs:
            pairs = np.array([(i, j) for i in range(m) for j in range(i + 1, m)], dtype=int)
        else:
            i = rng.integers(0, m, size=n * 2)
            j = rng.integers(0, m, size=n * 2)
            mask = i != j
            pairs = np.column_stack([np.minimum(i[mask], j[mask]), np.maximum(i[mask], j[mask])])
            pairs = np.unique(pairs, axis=0)[:n]
        e1 = arr[pairs[:, 0]]
        e2 = arr[pairs[:, 1]]
        nonadj = (
            (e1[:, 0] != e2[:, 0])
            & (e1[:, 0] != e2[:, 1])
            & (e1[:, 1] != e2[:, 0])
            & (e1[:, 1] != e2[:, 1])
        )
        if not np.any(nonadj):
            continue
        e1 = e1[nonadj]
        e2 = e2[nonadj]
        a, b = coords[e1[:, 0]], coords[e1[:, 1]]
        c, d = coords[e2[:, 0]], coords[e2[:, 1]]

        def orient(p: np.ndarray, q: np.ndarray, r: np.ndarray) -> np.ndarray:
            return (q[:, 0] - p[:, 0]) * (r[:, 1] - p[:, 1]) - (q[:, 1] - p[:, 1]) * (r[:, 0] - p[:, 0])

        o1 = orient(a, b, c)
        o2 = orient(a, b, d)
        o3 = orient(c, d, a)
        o4 = orient(c, d, b)
        hit = (o1 * o2 < 0) & (o3 * o4 < 0)
        crossings += int(hit.sum())
        tested += int(len(hit))
    return float(crossings / max(tested, 1))


def all_tree_crossing_rate(coords: np.ndarray, edges: pd.DataFrame, seed: int, max_pairs: int = 50000) -> float:
    """Crossing rate across the full multi-root display, including tree-tree crossings."""
    if len(edges) < 2:
        return 0.0
    valid = edges[["source", "target"]].apply(pd.to_numeric, errors="coerce").dropna().astype(int)
    valid = valid.loc[
        valid["source"].between(0, len(coords) - 1) & valid["target"].between(0, len(coords) - 1)
    ]
    arr = valid.to_numpy(int)
    m = len(arr)
    if m < 2:
        return 0.0
    total = m * (m - 1) // 2
    rng = np.random.default_rng(seed)
    if total <= max_pairs:
        pairs = np.array([(i, j) for i in range(m) for j in range(i + 1, m)], dtype=int)
    else:
        i = rng.integers(0, m, size=max_pairs * 3)
        j = rng.integers(0, m, size=max_pairs * 3)
        keep = i != j
        pairs = np.unique(
            np.column_stack([np.minimum(i[keep], j[keep]), np.maximum(i[keep], j[keep])]), axis=0
        )[:max_pairs]
    e1, e2 = arr[pairs[:, 0]], arr[pairs[:, 1]]
    nonadj = (
        (e1[:, 0] != e2[:, 0])
        & (e1[:, 0] != e2[:, 1])
        & (e1[:, 1] != e2[:, 0])
        & (e1[:, 1] != e2[:, 1])
    )
    e1, e2 = e1[nonadj], e2[nonadj]
    if len(e1) == 0:
        return 0.0
    a, b = coords[e1[:, 0]], coords[e1[:, 1]]
    c, d = coords[e2[:, 0]], coords[e2[:, 1]]

    def orient(p: np.ndarray, q: np.ndarray, r: np.ndarray) -> np.ndarray:
        return (q[:, 0] - p[:, 0]) * (r[:, 1] - p[:, 1]) - (q[:, 1] - p[:, 1]) * (r[:, 0] - p[:, 0])

    hit = (orient(a, b, c) * orient(a, b, d) < 0) & (orient(c, d, a) * orient(c, d, b) < 0)
    return float(np.mean(hit))


def score_embedding(
    coords: np.ndarray,
    meta_pcs: np.ndarray,
    edges: pd.DataFrame,
    roots: pd.DataFrame,
    seed: int,
    display_labels: np.ndarray | None = None,
) -> dict[str, float]:
    finite = np.isfinite(coords).all(axis=1)
    if finite.sum() < 20:
        return {
            "trustworthiness": 0.0,
            "edge_crossing_rate": 1.0,
            "node_collision_rate": 1.0,
            "root_separation": 0.0,
            "edge_length_median_scaled": 0.0,
            "display_occupancy": 0.0,
            "edge_bundle_rate": 1.0,
        }
    rng = np.random.default_rng(seed)
    sample = np.flatnonzero(finite)
    if len(sample) > 1200:
        sample = np.sort(rng.choice(sample, 1200, replace=False))
    trust_k = min(12, max(2, (len(sample) - 1) // 3))
    trust = float(trustworthiness(meta_pcs[sample], coords[sample], n_neighbors=trust_k))
    low = np.nanpercentile(coords[finite], 1, axis=0)
    high = np.nanpercentile(coords[finite], 99, axis=0)
    diag = float(np.linalg.norm(high - low))
    diag = max(diag, 1e-8)
    # A candidate can have good neighbourhood preservation and few crossings while
    # one extreme branch stretches an axis so far that the biologically relevant
    # body is crushed into a corner.  Quantify how much of the full plotting span
    # is occupied by the central 90% on both axes; this is label-free and only
    # affects display-space selection, never the inferred tree.
    full_low = np.nanmin(coords[finite], axis=0)
    full_high = np.nanmax(coords[finite], axis=0)
    central_low = np.nanpercentile(coords[finite], 5, axis=0)
    central_high = np.nanpercentile(coords[finite], 95, axis=0)
    span_ratio = (central_high - central_low) / np.maximum(full_high - full_low, 1e-8)
    display_occupancy = float(np.sqrt(np.prod(np.clip(span_ratio, 0.0, 1.0))))
    nn = NearestNeighbors(n_neighbors=2).fit(coords[finite])
    distances, _ = nn.kneighbors(coords[finite])
    collision = float(np.mean(distances[:, 1] < 0.0025 * diag))
    root_idx = pd.to_numeric(roots["root_index"], errors="coerce").dropna().astype(int).to_numpy()
    root_idx = root_idx[(root_idx >= 0) & (root_idx < len(coords))]
    if len(root_idx) >= 2:
        root_points = coords[root_idx]
        d = np.linalg.norm(root_points[:, None, :] - root_points[None, :, :], axis=2)
        root_sep = float(d[np.triu_indices_from(d, 1)].mean() / diag)
    else:
        root_sep = 0.0
    display_coords, display_edges = (
        aggregate_display_graph(coords, display_labels, edges)
        if display_labels is not None
        else (coords, edges)
    )
    e = display_edges[["source", "target"]].apply(pd.to_numeric, errors="coerce").dropna().astype(int)
    e = e.loc[
        e["source"].between(0, len(display_coords) - 1)
        & e["target"].between(0, len(display_coords) - 1)
    ]
    display_low = np.nanpercentile(display_coords, 1, axis=0)
    display_high = np.nanpercentile(display_coords, 99, axis=0)
    display_diag = max(float(np.linalg.norm(display_high - display_low)), 1e-8)
    lengths = np.linalg.norm(
        display_coords[e["target"].to_numpy()] - display_coords[e["source"].to_numpy()], axis=1
    )
    edge_median = float(np.nanmedian(lengths) / display_diag) if len(lengths) else 0.0
    return {
        "trustworthiness": trust,
        "edge_crossing_rate": all_tree_crossing_rate(display_coords, display_edges, seed),
        "node_collision_rate": collision,
        "root_separation": root_sep,
        "edge_length_median_scaled": edge_median,
        "display_occupancy": display_occupancy,
        "edge_bundle_rate": segment_bundle_rate(display_coords, display_edges),
    }


def build_mapping(mapping: pd.DataFrame, n_cells: int, n_meta: int) -> np.ndarray:
    out = np.full(n_cells, -1, dtype=np.int32)
    cell_idx = pd.to_numeric(mapping["cell_index"], errors="coerce")
    meta_idx = pd.to_numeric(mapping["metacell_index"], errors="coerce")
    valid = cell_idx.notna() & meta_idx.notna()
    ci = cell_idx[valid].astype(int).to_numpy()
    mi = meta_idx[valid].astype(int).to_numpy()
    keep = (ci >= 0) & (ci < n_cells) & (mi >= 0) & (mi < n_meta)
    out[ci[keep]] = mi[keep]
    if int((out >= 0).sum()) != n_cells:
        raise RuntimeError(f"mapping covers {(out >= 0).sum():,}/{n_cells:,} raw cells")
    return out


@dataclass
class FigureRecord:
    stage: str
    figure_id: str
    scope: str
    root_or_pair: str
    png: str
    pdf: str
    inputs: str
    warning: str


@dataclass
class Context:
    project_root: Path
    run_dir: Path
    annotation_dir: Path
    output_root: Path
    raw_path: Path
    meta_path: Path
    mapping: pd.DataFrame
    cell_to_meta: np.ndarray
    raw_names: np.ndarray
    raw_spatial: np.ndarray
    raw_umap: np.ndarray
    meta_spatial: np.ndarray
    meta_umap: np.ndarray
    roots: pd.DataFrame
    anchors: pd.DataFrame
    full_edges: pd.DataFrame
    pre_edges: pd.DataFrame
    final_backbone: pd.DataFrame
    gate_audit: pd.DataFrame
    base_edges: pd.DataFrame
    refined_edges: pd.DataFrame
    soft: pd.DataFrame
    A: np.ndarray
    primary: np.ndarray
    entropy: np.ndarray
    pair_relations: pd.DataFrame
    annotations: pd.DataFrame
    annotation_source: str
    records: list[FigureRecord] = field(default_factory=list)


def prepare_roots(run_dir: Path) -> pd.DataFrame:
    roots = read_csv(run_dir / "resolved_roots.csv").copy()
    if roots.empty:
        raise FileNotFoundError("resolved_roots.csv is required")
    if "root_pos" not in roots.columns:
        roots["root_pos"] = np.arange(len(roots), dtype=int)
    if "root_index" not in roots.columns:
        for col in ["resolved_index", "subset_index", "node_index"]:
            if col in roots.columns:
                roots["root_index"] = pd.to_numeric(roots[col], errors="coerce")
                break
    roots["root_pos"] = pd.to_numeric(roots["root_pos"], errors="coerce").astype(int)
    roots["root_index"] = pd.to_numeric(roots["root_index"], errors="coerce").astype(int)
    roots["root_name"] = roots["root_index"].map(lambda x: f"MC{x:04d}")
    return roots


def build_soft_matrix(soft: pd.DataFrame, n_meta: int, n_roots: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    A = np.zeros((n_meta, n_roots), dtype=np.float32)
    for row in soft.itertuples(index=False):
        i = int(getattr(row, "node_id"))
        k = int(getattr(row, "root_pos"))
        if 0 <= i < n_meta and 0 <= k < n_roots:
            A[i, k] = float(getattr(row, "A_ik"))
    primary = np.argmax(A, axis=1).astype(int)
    mass = A.sum(axis=1)
    primary[mass <= 1e-12] = -1
    if n_roots <= 1:
        entropy = np.zeros(n_meta, dtype=float)
    else:
        P = np.divide(A, mass[:, None], out=np.zeros_like(A), where=mass[:, None] > 0)
        entropy = -np.sum(P * np.log(P + 1e-12), axis=1) / math.log(n_roots)
    return A, primary, entropy


def compute_or_load_umap(args: argparse.Namespace, run_dir: Path, output_root: Path) -> tuple[np.ndarray, np.ndarray, pd.DataFrame, dict[str, Any]]:
    umap_dir = output_root / "00_umap_selection"
    umap_dir.mkdir(parents=True, exist_ok=True)
    raw_cache = umap_dir / f"{DATASET}_raw_cells_selected_umap.csv.gz"
    meta_cache = umap_dir / f"{DATASET}_metacells_selected_umap.csv"
    score_cache = umap_dir / "UMAP_CANDIDATE_SCORES.csv"
    selection_cache = umap_dir / "UMAP_SELECTION.json"
    if args.reuse_umap and raw_cache.is_file() and meta_cache.is_file() and selection_cache.is_file():
        raw = pd.read_csv(raw_cache)
        meta = pd.read_csv(meta_cache)
        selection = json.loads(selection_cache.read_text(encoding="utf-8"))
        return raw[["umap_1", "umap_2"]].to_numpy(float), meta[["umap_1", "umap_2"]].to_numpy(float), read_csv(score_cache), selection

    raw_path = args.raw_h5ad
    meta_path = run_dir / "metacell_adata.h5ad"
    mapping = pd.read_csv(run_dir / "cell_to_metacell_mapping.csv")
    raw = ad.read_h5ad(raw_path, backed="r")
    meta = ad.read_h5ad(meta_path, backed="r")
    try:
        n_cells, n_genes = raw.shape
        n_meta = meta.n_obs
        cell_to_meta = build_mapping(mapping, n_cells, n_meta)
        rng = np.random.default_rng(args.random_state)
        fit_n = min(args.pca_fit_cells, n_cells)
        fit_idx = np.sort(rng.choice(n_cells, fit_n, replace=False))
        x_fit = normalize_log1p(take_rows(raw.X, fit_idx))
        if sp.issparse(x_fit):
            var = np.asarray(x_fit.multiply(x_fit).mean(axis=0)).ravel() - np.asarray(x_fit.mean(axis=0)).ravel() ** 2
        else:
            var = np.nanvar(np.asarray(x_fit), axis=0)
        n_top = min(args.n_top_features, n_genes)
        features = np.sort(np.argsort(var)[::-1][:n_top])
        x_fit = x_fit[:, features]
        n_pcs = min(args.n_pcs, x_fit.shape[1] - 1, x_fit.shape[0] - 1)
        if sp.issparse(x_fit):
            pca: Any = TruncatedSVD(n_components=n_pcs, random_state=args.random_state)
        else:
            pca = PCA(n_components=n_pcs, svd_solver="randomized", random_state=args.random_state)
        fit_pcs = pca.fit_transform(x_fit).astype(np.float32)
        scaler = StandardScaler().fit(fit_pcs)
        fit_pcs = scaler.transform(fit_pcs).astype(np.float32)

        pcs = np.empty((n_cells, n_pcs), dtype=np.float32)
        for start in range(0, n_cells, args.expression_chunk_size):
            end = min(start + args.expression_chunk_size, n_cells)
            block = normalize_log1p(raw.X[start:end, :])[:, features]
            pcs[start:end] = scaler.transform(pca.transform(block)).astype(np.float32)
            print(f"[PCA] transformed raw cells {start:,}:{end:,}", flush=True)

        meta_pcs = np.zeros((n_meta, n_pcs), dtype=np.float64)
        counts = np.bincount(cell_to_meta, minlength=n_meta).astype(np.float64)
        np.add.at(meta_pcs, cell_to_meta, pcs)
        meta_pcs = np.divide(meta_pcs, counts[:, None], out=np.zeros_like(meta_pcs), where=counts[:, None] > 0).astype(np.float32)
        del fit_pcs, x_fit

        full_edges = pd.read_csv(run_dir / "final_selected_full_tree_edges.csv")
        roots = prepare_roots(run_dir)
        if "spatial" not in meta.obsm:
            raise KeyError(f"{DATASET}: metacell_adata.h5ad lacks obsm['spatial']")
        meta_spatial = np.asarray(meta.obsm["spatial"][:, :2], dtype=np.float32)
        display_labels = build_display_partition(
            meta_pcs, full_edges, meta_spatial, args.display_n_clusters
        )
        pd.DataFrame(
            {
                "metacell_index": np.arange(n_meta, dtype=int),
                "display_cluster": display_labels,
            }
        ).to_csv(umap_dir / "DISPLAY_CLUSTER_LABELS.csv", index=False, encoding="utf-8-sig")

        # Delayed import because pynndescent/numba initialization is expensive on Windows.
        from umap import UMAP
        configs: list[tuple[int, float]] = []
        for nn in args.umap_neighbors:
            for md in args.umap_min_dist:
                configs.append((min(int(nn), max(2, n_meta - 1)), float(md)))
        configs = list(dict.fromkeys(configs))
        candidate_rows: list[dict[str, Any]] = []
        models: dict[str, Any] = {}
        embeddings: dict[str, np.ndarray] = {}
        for ci, (nn, md) in enumerate(configs):
            key = f"nn{nn}_md{md:g}"
            print(f"[UMAP] fit {key} on {n_meta:,} metacells", flush=True)
            reducer = UMAP(
                n_components=args.umap_components,
                n_neighbors=nn,
                min_dist=md,
                metric="euclidean",
                random_state=args.random_state + ci,
                low_memory=True,
                verbose=False,
            )
            embedding = np.asarray(reducer.fit_transform(meta_pcs), dtype=np.float32)
            models[key] = reducer
            embeddings[key] = embedding
            for d1 in range(args.umap_components):
                for d2 in range(d1 + 1, args.umap_components):
                    coords = embedding[:, [d1, d2]]
                    metrics = score_embedding(
                        coords,
                        meta_pcs,
                        full_edges,
                        roots,
                        args.random_state + 101 * ci + 7 * d1 + d2,
                        display_labels=display_labels,
                    )
                    candidate_rows.append(
                        {
                            "config": key,
                            "n_neighbors": nn,
                            "min_dist": md,
                            "dim_1": d1 + 1,
                            "dim_2": d2 + 1,
                            **metrics,
                        }
                    )
        scores = pd.DataFrame(candidate_rows)
        scores["rank_trust"] = robust_rank(scores["trustworthiness"], True)
        scores["rank_crossing"] = robust_rank(scores["edge_crossing_rate"], False)
        scores["rank_collision"] = robust_rank(scores["node_collision_rate"], False)
        scores["rank_root_sep"] = robust_rank(scores["root_separation"], True)
        scores["rank_edge_length"] = robust_rank(scores["edge_length_median_scaled"], True)
        scores["rank_display_occupancy"] = robust_rank(scores["display_occupancy"], True)
        scores["rank_bundle"] = robust_rank(scores["edge_bundle_rate"], False)
        scores["selection_score"] = (
            0.16 * scores["rank_trust"]
            + 0.29 * scores["rank_crossing"]
            + 0.25 * scores["rank_bundle"]
            + 0.08 * scores["rank_collision"]
            + 0.07 * scores["rank_root_sep"]
            + 0.03 * scores["rank_edge_length"]
            + 0.12 * scores["rank_display_occupancy"]
        )
        scores = scores.sort_values(["selection_score", "trustworthiness"], ascending=False).reset_index(drop=True)
        best = scores.iloc[0]
        best_key = str(best["config"])
        dims = [int(best["dim_1"]) - 1, int(best["dim_2"]) - 1]
        meta_umap = embeddings[best_key][:, dims]
        reducer = models[best_key]
        raw_umap = np.empty((n_cells, 2), dtype=np.float32)
        for start in range(0, n_cells, args.umap_transform_chunk_size):
            end = min(start + args.umap_transform_chunk_size, n_cells)
            transformed = np.asarray(reducer.transform(pcs[start:end]), dtype=np.float32)
            raw_umap[start:end] = transformed[:, dims]
            print(f"[UMAP] transformed raw cells {start:,}:{end:,}", flush=True)

        raw_frame = pd.DataFrame(
            {
                "cell_index": np.arange(n_cells, dtype=int),
                "cell_id": raw.obs_names.astype(str).to_numpy(),
                "metacell_index": cell_to_meta,
                "umap_1": raw_umap[:, 0],
                "umap_2": raw_umap[:, 1],
            }
        )
        meta_frame = pd.DataFrame(
            {
                "metacell_index": np.arange(n_meta, dtype=int),
                "metacell_id": [f"MC{x:04d}" for x in range(n_meta)],
                "umap_1": meta_umap[:, 0],
                "umap_2": meta_umap[:, 1],
            }
        )
        raw_frame.to_csv(raw_cache, index=False, compression={"method": "gzip", "compresslevel": 4, "mtime": 0})
        meta_frame.to_csv(meta_cache, index=False, encoding="utf-8-sig")
        scores.to_csv(score_cache, index=False, encoding="utf-8-sig")
        selection = {
            "dataset": DATASET,
            "selection_uses_biological_labels": False,
            "candidate_parameter_sets": len(configs),
            "candidate_dimension_pairs": int(len(scores)),
            "selected_config": best_key,
            "selected_components_one_based": [int(best["dim_1"]), int(best["dim_2"])],
            "selection_score": float(best["selection_score"]),
            "trustworthiness": float(best["trustworthiness"]),
            "edge_crossing_rate": float(best["edge_crossing_rate"]),
            "edge_bundle_rate": float(best["edge_bundle_rate"]),
            "node_collision_rate": float(best["node_collision_rate"]),
            "root_separation": float(best["root_separation"]),
            "display_occupancy": float(best["display_occupancy"]),
            "display_clusters": int(display_labels.max()) + 1,
            "method": "multi-dimensional UMAP on all metacell PC centroids; raw cells transformed into the selected model; 2D pair chosen on a graph-constrained CB display graph with strong penalties for edge crossing and near-parallel edge bundling",
        }
        selection_cache.write_text(json.dumps(selection, indent=2, ensure_ascii=False), encoding="utf-8")
        return raw_umap, meta_umap, scores, selection
    finally:
        raw.file.close()
        meta.file.close()


def axis_coords(ctx: Context, space: str, raw: bool = False) -> np.ndarray:
    if space == "spatial":
        return ctx.raw_spatial if raw else ctx.meta_spatial
    return ctx.raw_umap if raw else ctx.meta_umap


def style_axis(ax: plt.Axes, space: str, title: str) -> None:
    ax.set_title(title, loc="left", weight="semibold", fontsize=10)
    if space == "spatial":
        ax.set_xlabel("spatial x")
        ax.set_ylabel("spatial y")
        ax.invert_yaxis()
        ax.set_aspect("equal", adjustable="datalim")
    else:
        ax.set_xlabel("selected UMAP component 1")
        ax.set_ylabel("selected UMAP component 2")
    ax.tick_params(labelsize=6, length=2)
    for spine in ax.spines.values():
        spine.set_color(BORDER)


def draw_background(ax: plt.Axes, coords: np.ndarray, color: str = BACKGROUND, alpha: float = 0.28, size: float = 0.35) -> None:
    finite = np.isfinite(coords).all(axis=1)
    ax.scatter(coords[finite, 0], coords[finite, 1], s=size, c=color, alpha=alpha, linewidths=0, rasterized=True, zorder=0)


def draw_raw_categories(
    ax: plt.Axes,
    coords: np.ndarray,
    categories: np.ndarray,
    palette: dict[Any, str],
    alpha: float = 0.42,
    size: float = 0.45,
    max_points_per_category: int = 70000,
    seed: int = 7,
) -> None:
    rng = np.random.default_rng(seed)
    for cat in pd.unique(categories):
        idx = np.flatnonzero(categories == cat)
        idx = idx[np.isfinite(coords[idx]).all(axis=1)]
        if len(idx) > max_points_per_category:
            idx = np.sort(rng.choice(idx, max_points_per_category, replace=False))
        ax.scatter(coords[idx, 0], coords[idx, 1], s=size, c=palette.get(cat, "#AEB6C2"), alpha=alpha, linewidths=0, rasterized=True, zorder=1)


def standardize_edges(edges: pd.DataFrame) -> pd.DataFrame:
    if edges.empty:
        return pd.DataFrame(columns=["root_pos", "source", "target"])
    out = edges.copy()
    for col in ["root_pos", "source", "target"]:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    return out.dropna(subset=["root_pos", "source", "target"]).astype({"root_pos": int, "source": int, "target": int})


def draw_edges(
    ax: plt.Axes,
    edges: pd.DataFrame,
    coords: np.ndarray,
    root_filter: int | None = None,
    color_mode: str = "root",
    color_column: str | None = None,
    color_map: dict[str, str] | None = None,
    lw: float = 0.75,
    alpha: float = 0.72,
    arrows: bool = False,
    max_arrows: int = 28,
) -> None:
    edges = standardize_edges(edges)
    if root_filter is not None:
        edges = edges.loc[edges["root_pos"] == int(root_filter)]
    edges = edges.loc[
        edges["source"].between(0, len(coords) - 1) & edges["target"].between(0, len(coords) - 1)
    ]
    if edges.empty:
        return
    if color_column and color_column in edges.columns:
        groups = edges.groupby(edges[color_column].astype(str), sort=False)
        for label, sub in groups:
            segments = np.stack([coords[sub["source"].to_numpy()], coords[sub["target"].to_numpy()]], axis=1)
            ax.add_collection(LineCollection(segments, colors=(color_map or {}).get(label, WEAK), linewidths=lw, alpha=alpha, zorder=3))
    else:
        groups = edges.groupby("root_pos", sort=True)
        for rp, sub in groups:
            segments = np.stack([coords[sub["source"].to_numpy()], coords[sub["target"].to_numpy()]], axis=1)
            color = root_color(int(rp)) if color_mode == "root" else TREE_BG
            ax.add_collection(LineCollection(segments, colors=color, linewidths=lw, alpha=alpha, zorder=3))
    nodes = np.unique(edges[["source", "target"]].to_numpy())
    ax.scatter(coords[nodes, 0], coords[nodes, 1], s=4.0, facecolors="white", edgecolors=INK, linewidths=0.25, alpha=0.78, zorder=4)
    if arrows:
        sampled = edges.iloc[np.linspace(0, len(edges) - 1, min(max_arrows, len(edges))).astype(int)]
        for row in sampled.itertuples(index=False):
            p0, p1 = coords[int(row.source)], coords[int(row.target)]
            q0 = p0 + 0.44 * (p1 - p0)
            q1 = p0 + 0.60 * (p1 - p0)
            color = root_color(int(row.root_pos)) if color_mode == "root" else INK
            ax.add_patch(FancyArrowPatch(q0, q1, arrowstyle="-|>", mutation_scale=5, lw=0.55, color=color, alpha=0.75, zorder=5))


def draw_roots(ax: plt.Axes, roots: pd.DataFrame, coords: np.ndarray, root_filter: int | None = None, annotate: bool = True) -> None:
    for row in roots.itertuples(index=False):
        rp = int(row.root_pos)
        if root_filter is not None and rp != int(root_filter):
            continue
        idx = int(row.root_index)
        if not 0 <= idx < len(coords):
            continue
        ax.scatter(coords[idx, 0], coords[idx, 1], marker="*", s=135, c=root_color(rp), edgecolors="black", linewidths=0.8, zorder=7)
        if annotate:
            ax.annotate(f"R{rp} {row.root_name}", coords[idx], xytext=(5, 5), textcoords="offset points", fontsize=7, weight="bold", color=INK, zorder=8)


def save_figure(ctx: Context, fig: plt.Figure, stage: str, figure_id: str, scope: str, root_or_pair: str, inputs: str, warning: str, dpi: int) -> None:
    outdir = ctx.output_root / stage
    outdir.mkdir(parents=True, exist_ok=True)
    stem = outdir / figure_id
    # Reserve a real bottom margin for the evidence/interpretation footnote.
    # Without this pad, constrained_layout can place long UMAP axis labels on
    # top of the figure-level caution text in dense multi-panel sheets.
    if fig.get_constrained_layout():
        fig.set_constrained_layout_pads(w_pad=0.08, h_pad=0.42, wspace=0.04, hspace=0.05)
    fig.savefig(stem.with_suffix(".png"), dpi=dpi, bbox_inches="tight", facecolor="white")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    ctx.records.append(
        FigureRecord(stage, figure_id, scope, root_or_pair, str(stem.with_suffix(".png")), str(stem.with_suffix(".pdf")), inputs, warning)
    )


def plot_dualspace_tree(
    ctx: Context,
    edges: pd.DataFrame,
    title: str,
    stage: str,
    figure_id: str,
    root_filter: int | None,
    dpi: int,
    warning: str,
    color_column: str | None = None,
    color_map: dict[str, str] | None = None,
    raw_categories: np.ndarray | None = None,
    raw_palette: dict[Any, str] | None = None,
    arrows: bool = False,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 6.1), constrained_layout=True)
    for ax, space, label in zip(axes, ["spatial", "umap"], ["A", "B"]):
        raw_coords = axis_coords(ctx, space, raw=True)
        meta_coords = axis_coords(ctx, space, raw=False)
        if raw_categories is None:
            draw_background(ax, raw_coords)
        else:
            draw_background(ax, raw_coords, alpha=0.10)
            draw_raw_categories(ax, raw_coords, raw_categories, raw_palette or {})
        draw_edges(ax, edges, meta_coords, root_filter=root_filter, color_column=color_column, color_map=color_map, arrows=arrows)
        draw_roots(ax, ctx.roots, meta_coords, root_filter=root_filter)
        style_axis(ax, space, f"{label}  {'Raw spatial slice' if space == 'spatial' else 'Selected new UMAP'}")
    fig.suptitle(title, fontsize=14, weight="bold")
    fig.text(0.5, 0.005, warning, ha="center", fontsize=7.5, color=MUTED)
    save_figure(ctx, fig, stage, figure_id, "overall" if root_filter is None else "single_root", "all" if root_filter is None else f"R{root_filter}", "current v7.4.3.2 tables + newly selected UMAP", warning, dpi)


def stage_umap_atlas(ctx: Context, scores: pd.DataFrame, selection: dict[str, Any], dpi: int) -> None:
    top = scores.head(12).copy()
    fig = plt.figure(figsize=(13.8, 7.8), constrained_layout=True)
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.6, 1.0])
    ax = fig.add_subplot(gs[:, 0])
    draw_background(ax, ctx.raw_umap, alpha=0.20, size=0.35)
    draw_edges(ax, ctx.full_edges, ctx.meta_umap, arrows=False, lw=0.7)
    draw_roots(ax, ctx.roots, ctx.meta_umap)
    style_axis(ax, "umap", "A  Selected UMAP with all candidate trees")
    ax2 = fig.add_subplot(gs[0, 1])
    y = np.arange(len(top))[::-1]
    ax2.barh(y, top["selection_score"], color="#6E97BF")
    ax2.set_yticks(y, [f"{r.config} · U{int(r.dim_1)}/U{int(r.dim_2)}" for r in top.itertuples(index=False)], fontsize=6)
    ax2.set_xlabel("selection score")
    ax2.set_title("B  Top geometric candidates", loc="left", weight="semibold")
    ax3 = fig.add_subplot(gs[1, 1])
    metrics = ["trustworthiness", "edge_crossing_rate", "node_collision_rate", "root_separation", "display_occupancy"]
    vals = [float(selection[x]) for x in metrics]
    colors = ["#2F7F5F", "#C4543C", "#D39B3B", "#2E5EAA", "#7B61A8"]
    ax3.bar(np.arange(len(metrics)), vals, color=colors)
    ax3.set_xticks(np.arange(len(metrics)), ["trust", "crossing", "collision", "root sep.", "occupancy"], rotation=20, ha="right")
    ax3.set_title("C  Selected-space diagnostics", loc="left", weight="semibold")
    fig.suptitle(
        f"{DATASET} | New UMAP selection: {selection['selected_config']} · components {selection['selected_components_one_based']}",
        fontsize=14,
        weight="bold",
    )
    note = "Selection excludes biological labels; optimized for neighbourhood preservation and reduced candidate-edge overlap/crossing."
    fig.text(0.5, 0.006, note, ha="center", fontsize=7.5, color=MUTED)
    save_figure(ctx, fig, "00_umap_selection", "00_selected_umap_and_objective", "overall", "all", "raw expression + mapping + candidate full tree", note, dpi)


def stage_roots(ctx: Context, dpi: int) -> None:
    stage = "01_root_projection_and_anchors"
    for root_filter in [None, *ctx.roots["root_pos"].tolist()]:
        fig, axes = plt.subplots(1, 2, figsize=(14.4, 6.1), constrained_layout=True)
        for ax, space, label in zip(axes, ["spatial", "umap"], ["A", "B"]):
            raw_coords = axis_coords(ctx, space, True)
            meta_coords = axis_coords(ctx, space, False)
            draw_background(ax, raw_coords)
            anchors = ctx.anchors.copy()
            if root_filter is not None:
                anchors = anchors.loc[pd.to_numeric(anchors["root_pos"], errors="coerce") == int(root_filter)]
            for rp, sub in anchors.groupby(pd.to_numeric(anchors["root_pos"], errors="coerce").astype(int)):
                ids = pd.to_numeric(sub["anchor_node"], errors="coerce").dropna().astype(int).to_numpy()
                ids = ids[(ids >= 0) & (ids < len(meta_coords))]
                scores = pd.to_numeric(sub.loc[sub["anchor_node"].notna(), "anchor_score"], errors="coerce").fillna(0.0).to_numpy()[: len(ids)]
                ax.scatter(meta_coords[ids, 0], meta_coords[ids, 1], s=30 + 55 * scores, c=root_color(int(rp)), alpha=0.62, edgecolors="white", linewidths=0.5, zorder=4)
            draw_roots(ax, ctx.roots, meta_coords, root_filter=root_filter)
            style_axis(ax, space, f"{label}  Root projections and local anchor sets")
        title = f"{DATASET} | Root projection and AMCP/source-like anchor support"
        if root_filter is not None:
            title += f" | R{root_filter} {ROOT_NAMES.get(int(root_filter), '')}"
        warning = "Root validity shown here is pre-gate structural support; it does not establish a biological starting state."
        fig.suptitle(title, fontsize=14, weight="bold")
        fig.text(0.5, 0.005, warning, ha="center", fontsize=7.5, color=MUTED)
        fid = "01_root_anchor_overview" if root_filter is None else f"01_root_R{root_filter}_anchors_dualspace"
        save_figure(ctx, fig, stage, fid, "overall" if root_filter is None else "single_root", "all" if root_filter is None else f"R{root_filter}", "resolved_roots.csv + root_anchor_sets.csv", warning, dpi)


def stage_candidates(ctx: Context, dpi: int) -> None:
    warning = "Full candidate structures are graph hypotheses; arrows indicate graph orientation only, not biological time."
    plot_dualspace_tree(ctx, ctx.full_edges, f"{DATASET} | Full candidate tree structures", "02_candidate_trees", "02_candidate_tree_overview_dualspace", None, dpi, warning, arrows=True)
    for rp in ctx.roots["root_pos"].tolist():
        sub = ctx.full_edges.loc[pd.to_numeric(ctx.full_edges["root_pos"], errors="coerce") == int(rp)]
        title = f"{DATASET} | Candidate structure R{rp} {ROOT_NAMES.get(int(rp), '')} | {len(sub) + 1} nodes / {len(sub)} edges"
        plot_dualspace_tree(ctx, sub, title, "02_candidate_trees", f"02_candidate_tree_R{rp}_dualspace", int(rp), dpi, warning, arrows=True)


def stage_soft_assignment(ctx: Context, dpi: int) -> None:
    stage = "03_soft_assignment"
    n_roots = ctx.A.shape[1]
    fig, axes = plt.subplots(2, 2 + n_roots, figsize=(18.5, 8.0), constrained_layout=True)
    entropy_cmap = LinearSegmentedColormap.from_list("entropy", ["#F7F7F7", "#D7B56D", "#7F3B08"])
    for row, space in enumerate(["spatial", "umap"]):
        raw_coords = axis_coords(ctx, space, True)
        meta_coords = axis_coords(ctx, space, False)
        raw_primary = ctx.primary[ctx.cell_to_meta]
        palette = {-1: "#D8DDE3", **{k: root_color(k) for k in range(n_roots)}}
        draw_background(axes[row, 0], raw_coords, alpha=0.08)
        draw_raw_categories(axes[row, 0], raw_coords, raw_primary, palette, alpha=0.40)
        draw_roots(axes[row, 0], ctx.roots, meta_coords)
        style_axis(axes[row, 0], space, f"{'A' if row == 0 else 'F'}  Primary assignment")
        draw_background(axes[row, 1], raw_coords, alpha=0.08)
        sc = axes[row, 1].scatter(meta_coords[:, 0], meta_coords[:, 1], c=ctx.entropy, cmap=entropy_cmap, vmin=0, vmax=1, s=8, linewidths=0, rasterized=True)
        draw_roots(axes[row, 1], ctx.roots, meta_coords)
        style_axis(axes[row, 1], space, f"{'B' if row == 0 else 'G'}  Normalized entropy")
        if row == 0:
            fig.colorbar(sc, ax=axes[row, 1], fraction=0.045, label="entropy")
        for k in range(n_roots):
            ax = axes[row, 2 + k]
            draw_background(ax, raw_coords, alpha=0.08)
            vals = ctx.A[:, k]
            sc2 = ax.scatter(meta_coords[:, 0], meta_coords[:, 1], c=vals, cmap="Blues", vmin=0, vmax=1, s=8, linewidths=0, rasterized=True)
            draw_roots(ax, ctx.roots, meta_coords, root_filter=k)
            style_axis(ax, space, f"R{k} absorption probability")
            if row == 0:
                fig.colorbar(sc2, ax=ax, fraction=0.045)
    warning = "Soft assignment is probabilistic root affinity; it is not lineage fate probability."
    fig.suptitle(f"{DATASET} | Absorbing-Markov soft root assignment", fontsize=14, weight="bold")
    fig.text(0.5, 0.003, warning, ha="center", fontsize=7.5, color=MUTED)
    save_figure(ctx, fig, stage, "03_soft_assignment_overview_dualspace", "overall", "all", "soft_membership.csv", warning, dpi)

    for k in range(n_roots):
        fig, axes = plt.subplots(1, 2, figsize=(14.4, 6.1), constrained_layout=True)
        for ax, space, label in zip(axes, ["spatial", "umap"], ["A", "B"]):
            raw_coords = axis_coords(ctx, space, True)
            meta_coords = axis_coords(ctx, space, False)
            draw_background(ax, raw_coords, alpha=0.12)
            sc = ax.scatter(meta_coords[:, 0], meta_coords[:, 1], c=ctx.A[:, k], cmap="Blues", vmin=0, vmax=1, s=10, linewidths=0, rasterized=True)
            draw_roots(ax, ctx.roots, meta_coords, root_filter=k)
            style_axis(ax, space, f"{label}  R{k} absorption probability")
        fig.colorbar(sc, ax=axes, fraction=0.025, label="A_ik")
        fig.suptitle(f"{DATASET} | Soft assignment to R{k} {ROOT_NAMES.get(k, '')}", fontsize=14, weight="bold")
        fig.text(0.5, 0.005, warning, ha="center", fontsize=7.5, color=MUTED)
        save_figure(ctx, fig, stage, f"03_soft_assignment_R{k}_dualspace", "single_root", f"R{k}", "soft_membership.csv", warning, dpi)


def stage_tree_relations(ctx: Context, dpi: int) -> None:
    stage = "04_tree_tree_relations"
    fig = plt.figure(figsize=(15.2, 6.6), constrained_layout=True)
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.25, 1.25, 0.8])
    for col, space in enumerate(["spatial", "umap"]):
        ax = fig.add_subplot(gs[0, col])
        raw_coords = axis_coords(ctx, space, True)
        meta_coords = axis_coords(ctx, space, False)
        raw_primary = ctx.primary[ctx.cell_to_meta]
        palette = {-1: "#D8DDE3", **{k: root_color(k) for k in range(ctx.A.shape[1])}}
        draw_background(ax, raw_coords, alpha=0.08)
        draw_raw_categories(ax, raw_coords, raw_primary, palette, alpha=0.25)
        draw_edges(ax, ctx.full_edges, meta_coords, arrows=False, lw=0.55)
        draw_roots(ax, ctx.roots, meta_coords)
        style_axis(ax, space, f"{'A' if col == 0 else 'B'}  Candidate tree footprints")
    axm = fig.add_subplot(gs[0, 2])
    n = ctx.A.shape[1]
    matrix = np.zeros((n, n), dtype=float)
    for row in ctx.pair_relations.itertuples(index=False):
        k, l = int(row.tree_k), int(row.tree_l)
        val = float(getattr(row, "convergence_relation_score", 0.0))
        matrix[k, l] = matrix[l, k] = val
    im = axm.imshow(matrix, cmap="Blues", vmin=0, vmax=max(0.3, float(matrix.max())))
    axm.set_xticks(range(n), [f"R{k}" for k in range(n)])
    axm.set_yticks(range(n), [f"R{k}" for k in range(n)])
    axm.set_title("C  Pair relation score", loc="left", weight="semibold")
    for i in range(n):
        for j in range(n):
            axm.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=axm, fraction=0.045)
    warning = "All three pair relations are weak_or_independent and relation_active=False; no tree-tree mechanism is claimed."
    fig.suptitle(f"{DATASET} | Tree–tree relationship audit", fontsize=14, weight="bold")
    fig.text(0.5, 0.005, warning, ha="center", fontsize=7.5, color=MUTED)
    save_figure(ctx, fig, stage, "04_tree_tree_relation_overview", "overall", "all", "tree_pair_relation_matrix_detailed.csv + soft_membership.csv", warning, dpi)

    for row in ctx.pair_relations.itertuples(index=False):
        k, l = int(row.tree_k), int(row.tree_l)
        pair_edges = ctx.full_edges.loc[pd.to_numeric(ctx.full_edges["root_pos"], errors="coerce").isin([k, l])]
        title = f"{DATASET} | Candidate relation R{k}–R{l}: {getattr(row, 'dominant_tree_pair_relation', 'weak_or_independent')}"
        local_warning = f"relation_active={getattr(row, 'relation_active', False)}; evidence channels={getattr(row, 'evidence_channel_count', 0)}; structure-only pair context."
        plot_dualspace_tree(ctx, pair_edges, title, stage, f"04_tree_pair_R{k}_R{l}_dualspace", None, dpi, local_warning)
        ctx.records[-1].scope = "tree_pair"
        ctx.records[-1].root_or_pair = f"R{k}-R{l}"


def stage_cmi(ctx: Context, dpi: int) -> None:
    cmi_colors = {
        "environment_stable_support": STABLE,
        "environment_confounded": CONFOUNDED,
        "weak_or_ambiguous": WEAK,
    }
    warning = "CMI-E is internal environment-adjusted edge evidence; it is not independent experimental validation."
    plot_dualspace_tree(ctx, ctx.full_edges, f"{DATASET} | CMI-E evidence across full candidate structures", "05_cmi_e_evidence", "05_cmi_e_overview_dualspace", None, dpi, warning, color_column="cmi_e_edge_label", color_map=cmi_colors)
    for rp in ctx.roots["root_pos"].tolist():
        sub = ctx.full_edges.loc[pd.to_numeric(ctx.full_edges["root_pos"], errors="coerce") == int(rp)]
        plot_dualspace_tree(ctx, sub, f"{DATASET} | CMI-E evidence R{rp} {ROOT_NAMES.get(int(rp), '')}", "05_cmi_e_evidence", f"05_cmi_e_R{rp}_dualspace", int(rp), dpi, warning, color_column="cmi_e_edge_label", color_map=cmi_colors)


def edge_key_frame(edges: pd.DataFrame) -> set[tuple[int, int, int]]:
    out = standardize_edges(edges)
    return {(int(r.root_pos), min(int(r.source), int(r.target)), max(int(r.source), int(r.target))) for r in out.itertuples(index=False)}


def stage_refinement(ctx: Context, dpi: int) -> None:
    stage = "06_refinement_before_after"
    before_keys = edge_key_frame(ctx.base_edges)
    after_keys = edge_key_frame(ctx.refined_edges)
    added = after_keys - before_keys
    removed = before_keys - after_keys
    for root_filter in [None, *ctx.roots["root_pos"].tolist()]:
        fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.1), constrained_layout=True)
        for row, space in enumerate(["spatial", "umap"]):
            raw_coords = axis_coords(ctx, space, True)
            meta_coords = axis_coords(ctx, space, False)
            for col in range(3):
                draw_background(axes[row, col], raw_coords)
            draw_edges(axes[row, 0], ctx.base_edges, meta_coords, root_filter=root_filter, arrows=False)
            draw_edges(axes[row, 1], ctx.refined_edges, meta_coords, root_filter=root_filter, arrows=False)
            change_rows = []
            for rp, s, t in sorted(added):
                if root_filter is None or rp == int(root_filter):
                    change_rows.append({"root_pos": rp, "source": s, "target": t, "change": "added"})
            for rp, s, t in sorted(removed):
                if root_filter is None or rp == int(root_filter):
                    change_rows.append({"root_pos": rp, "source": s, "target": t, "change": "removed"})
            change = pd.DataFrame(change_rows)
            if not change.empty:
                draw_edges(axes[row, 2], change, meta_coords, color_column="change", color_map={"added": ADDED, "removed": REMOVED}, lw=1.2)
            else:
                axes[row, 2].text(0.5, 0.5, "No topology change\n(cost/modifier audit only)", transform=axes[row, 2].transAxes, ha="center", va="center", color=MUTED, fontsize=10)
            for col, ttl in enumerate(["Before: base candidate", "After: interaction-refined candidate", "Topology changes"]):
                draw_roots(axes[row, col], ctx.roots, meta_coords, root_filter=root_filter)
                style_axis(axes[row, col], space, f"{ttl} · {space}")
        scope = "all roots" if root_filter is None else f"R{root_filter}"
        warning = f"{scope}: added={len([x for x in added if root_filter is None or x[0] == int(root_filter)])}, removed={len([x for x in removed if root_filter is None or x[0] == int(root_filter)])}; refinement does not create Truth-First support."
        fig.suptitle(f"{DATASET} | Tree refinement before/after | {scope}", fontsize=14, weight="bold")
        fig.text(0.5, 0.003, warning, ha="center", fontsize=7.5, color=MUTED)
        fid = "06_refinement_overview_dualspace" if root_filter is None else f"06_refinement_R{root_filter}_dualspace"
        save_figure(ctx, fig, stage, fid, "overall" if root_filter is None else "single_root", scope, "base_full_tree_edges.csv + interaction_v2_full_tree_edges.csv", warning, dpi)


def gate_category(audit: pd.DataFrame) -> pd.Series:
    raw_pass = bool_series(audit["edge_truth_gate_pass_raw"])
    connected = bool_series(audit["edge_truth_gate_root_connected"])
    return pd.Series(np.where(~raw_pass, "hard-veto failure", np.where(~connected, "disconnected after veto", "passed")), index=audit.index)


def stage_truth_gate(ctx: Context, dpi: int) -> None:
    stage = "07_truth_first_gate"
    audit = ctx.gate_audit.copy()
    audit["gate_category"] = gate_category(audit)
    gate_colors = {"hard-veto failure": FAIL, "disconnected after veto": DISCONNECTED, "passed": PASS}
    for root_filter in [None, *ctx.roots["root_pos"].tolist()]:
        sub = audit if root_filter is None else audit.loc[pd.to_numeric(audit["root_pos"], errors="coerce") == int(root_filter)]
        fig = plt.figure(figsize=(16.0, 7.0), constrained_layout=True)
        gs = GridSpec(1, 3, figure=fig, width_ratios=[1.2, 1.2, 0.75])
        for col, space in enumerate(["spatial", "umap"]):
            ax = fig.add_subplot(gs[0, col])
            raw_coords = axis_coords(ctx, space, True)
            meta_coords = axis_coords(ctx, space, False)
            draw_background(ax, raw_coords)
            draw_edges(ax, sub, meta_coords, root_filter=root_filter, color_column="gate_category", color_map=gate_colors, lw=0.85)
            draw_roots(ax, ctx.roots, meta_coords, root_filter=root_filter)
            style_axis(ax, space, f"{'A' if col == 0 else 'B'}  Pre-gate backbone outcomes")
        axb = fig.add_subplot(gs[0, 2])
        counts = sub["gate_category"].value_counts().reindex(["hard-veto failure", "disconnected after veto", "passed"], fill_value=0)
        axb.bar(np.arange(3), counts.values, color=[gate_colors[x] for x in counts.index])
        axb.set_xticks(np.arange(3), ["hard veto", "disconnected", "passed"], rotation=25, ha="right")
        axb.set_ylabel("edges")
        axb.set_title("C  Truth-gate attrition", loc="left", weight="semibold")
        for i, value in enumerate(counts.values):
            axb.text(i, value, str(int(value)), ha="center", va="bottom", fontsize=8)
        scope = "all roots" if root_filter is None else f"R{root_filter}"
        warning = "Final Truth-First backbone has 0 edges; no trajectory, differentiation, migration, or causal process is supported."
        fig.suptitle(f"{DATASET} | Truth-First gate | {scope}", fontsize=14, weight="bold")
        fig.text(0.5, 0.003, warning, ha="center", fontsize=7.5, color=MUTED)
        fid = "07_truth_gate_overview_dualspace" if root_filter is None else f"07_truth_gate_R{root_filter}_dualspace"
        save_figure(ctx, fig, stage, fid, "overall" if root_filter is None else "single_root", scope, "edge_truth_gate_audit.csv + trajectory_truth_gate_by_root.csv", warning, dpi)


def annotation_arrays(ctx: Context) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n_meta = len(ctx.meta_umap)
    major = np.full(n_meta, "Not in candidate annotation", dtype=object)
    state = np.full(n_meta, "Not in candidate annotation", dtype=object)
    id_vis = np.zeros(n_meta, dtype=bool)
    state_vis = np.zeros(n_meta, dtype=bool)
    if ctx.annotations.empty:
        return major, state, id_vis, state_vis
    state_col = next((c for c in ["functional_state", "functional_state_v2", "functional_state_v1"] if c in ctx.annotations.columns), None)
    compartment_alias = {
        "lymphoid": "T_NK",
        "t/nk-like": "T_NK",
        "tumor_epithelial": "Epithelial",
        "tumor epithelial-like": "Epithelial",
        "myeloid": "Myeloid",
        "endothelial_vascular": "Endothelial",
        "stromal_fibroblast": "Stromal",
        "perivascular_smooth_muscle": "Perivascular",
    }
    for row in ctx.annotations.itertuples(index=False):
        idx = node_int(getattr(row, "node"))
        if idx is None or not 0 <= idx < n_meta:
            continue
        raw_major = str(getattr(row, "major_compartment", "Unresolved"))
        major[idx] = compartment_alias.get(raw_major.strip().lower(), raw_major)
        state[idx] = str(getattr(row, state_col, "baseline-like")) if state_col else "baseline-like"
        if "identity_visualizable" in ctx.annotations.columns:
            id_vis[idx] = str(getattr(row, "identity_visualizable")).lower() == "true"
        else:
            conf = str(getattr(row, "identity_confidence_resolved", getattr(row, "identity_confidence", "low"))).lower()
            id_vis[idx] = conf in {"high", "medium"} and str(major[idx]).lower() not in {"mixed", "unresolved"}
        if "state_visualizable" in ctx.annotations.columns:
            state_vis[idx] = str(getattr(row, "state_visualizable")).lower() == "true"
        else:
            conf = str(getattr(row, "state_confidence", "low")).lower()
            state_vis[idx] = conf in {"high", "medium"}
    return major, state, id_vis, state_vis


def stage_biology(ctx: Context, dpi: int) -> None:
    stage = "08_structure_only_biology"
    if ctx.annotations.empty:
        edges = ctx.final_backbone if not ctx.final_backbone.empty else ctx.full_edges
        fig, axes = plt.subplots(1, 2, figsize=(14.4, 6.1), constrained_layout=True)
        for ax, space, panel in zip(axes, ["spatial", "umap"], ["A", "B"]):
            raw_coords = axis_coords(ctx, space, True)
            meta_coords = axis_coords(ctx, space, False)
            draw_background(ax, raw_coords)
            draw_edges(ax, edges, meta_coords, lw=0.55, alpha=0.55)
            draw_roots(ax, ctx.roots, meta_coords)
            ax.text(0.5, 0.08, "No frozen biological annotation\n(structural diagnostic only)", transform=ax.transAxes, ha="center", va="bottom", fontsize=9, color=MUTED, bbox={"facecolor": "white", "edgecolor": BORDER, "alpha": 0.9})
            style_axis(ax, space, f"{panel}  Biological annotation unavailable")
        warning = "No biological labels were generated for this negative-case dataset; no identity or transition was imputed."
        fig.suptitle(f"{DATASET} | Biological explanation status", fontsize=14, weight="bold")
        fig.text(0.5, 0.005, warning, ha="center", fontsize=7.5, color=MUTED)
        save_figure(ctx, fig, stage, "08_biology_not_available_dualspace", "overall", "all", "structural outputs only", warning, dpi)
        return

    major, state, id_vis, state_vis = annotation_arrays(ctx)
    biology_edges = ctx.final_backbone if not ctx.final_backbone.empty else ctx.full_edges
    validated_biology = not ctx.final_backbone.empty
    raw_major = major[ctx.cell_to_meta]
    raw_state = state[ctx.cell_to_meta]
    identity_palette = {**COMPARTMENT_COLORS, "Not in candidate annotation": "#E5E8EC"}
    state_palette = {**STATE_COLORS, "Not in candidate annotation": "#E5E8EC"}
    for mode, categories, palette, visualizable, label in [
        ("identity", raw_major, identity_palette, id_vis, "major compartment endpoint context"),
        ("state", raw_state, state_palette, state_vis, "functional-state endpoint context"),
    ]:
        fig, axes = plt.subplots(1, 2, figsize=(14.8, 6.2), constrained_layout=True)
        for ax, space, panel in zip(axes, ["spatial", "umap"], ["A", "B"]):
            raw_coords = axis_coords(ctx, space, True)
            meta_coords = axis_coords(ctx, space, False)
            draw_background(ax, raw_coords, alpha=0.06)
            draw_raw_categories(ax, raw_coords, categories, palette, alpha=0.38, size=0.42)
            draw_edges(ax, biology_edges, meta_coords, color_mode="neutral", lw=0.42, alpha=0.42)
            ids = np.flatnonzero(visualizable)
            ax.scatter(meta_coords[ids, 0], meta_coords[ids, 1], s=9, facecolors="none", edgecolors=INK, linewidths=0.4, zorder=5)
            draw_roots(ax, ctx.roots, meta_coords)
            style_axis(ax, space, f"{panel}  {label}")
        warning = (
            "Labels are shown on the Truth-First-passed backbone; transition claims remain limited by endpoint and edge reliability."
            if validated_biology
            else "Labels describe endpoint context only; candidate edges and graph orientation have no biological transition interpretation."
        )
        fig.suptitle(f"{DATASET} | Biological endpoint {mode} context", fontsize=14, weight="bold")
        fig.text(0.5, 0.003, warning, ha="center", fontsize=7.5, color=MUTED)
        save_figure(ctx, fig, stage, f"08_structure_only_{mode}_overview_dualspace", "overall", "all", f"{ctx.annotation_source} + tree outputs", warning, dpi)

    warning = "Single-root panels show endpoint labels within each candidate footprint; no transition is visualizable."
    for rp in ctx.roots["root_pos"].tolist():
        passed_sub = ctx.final_backbone.loc[pd.to_numeric(ctx.final_backbone.get("root_pos", pd.Series(dtype=float)), errors="coerce") == int(rp)] if not ctx.final_backbone.empty else pd.DataFrame()
        sub = passed_sub if not passed_sub.empty else ctx.full_edges.loc[pd.to_numeric(ctx.full_edges["root_pos"], errors="coerce") == int(rp)]
        nodes = np.unique(sub[["source", "target"]].apply(pd.to_numeric, errors="coerce").dropna().astype(int).to_numpy())
        raw_cat = np.full(len(ctx.cell_to_meta), "Outside candidate root", dtype=object)
        in_root = np.isin(ctx.cell_to_meta, nodes)
        raw_cat[in_root] = major[ctx.cell_to_meta[in_root]]
        palette = {**COMPARTMENT_COLORS, "Outside candidate root": "#E5E8EC"}
        plot_dualspace_tree(ctx, sub, f"{DATASET} | Endpoint identities R{rp} {ROOT_NAMES.get(int(rp), '')}", stage, f"08_structure_only_biology_R{rp}_dualspace", int(rp), dpi, warning, raw_categories=raw_cat, raw_palette=palette)


def stage_summary(ctx: Context, dpi: int) -> None:
    stage = "09_full_sequence_summary"
    biology_edges = ctx.final_backbone if not ctx.final_backbone.empty else ctx.full_edges
    fig = plt.figure(figsize=(18.0, 10.5), constrained_layout=True)
    gs = GridSpec(2, 4, figure=fig)
    panels = [
        ("Root anchors", ctx.full_edges.iloc[0:0], None),
        ("Candidate trees", ctx.full_edges, None),
        ("Soft assignment", ctx.full_edges.iloc[0:0], "soft"),
        ("Tree relations", ctx.full_edges, None),
        ("CMI-E evidence", ctx.full_edges, "cmi"),
        ("Interaction refinement", ctx.refined_edges, None),
        ("Truth gate", ctx.gate_audit.assign(gate_category=gate_category(ctx.gate_audit)), "gate"),
        ("Endpoint biology", biology_edges, "biology"),
    ]
    major, _, _, _ = annotation_arrays(ctx)
    for i, (title, edges, mode) in enumerate(panels):
        ax = fig.add_subplot(gs[i // 4, i % 4])
        draw_background(ax, ctx.raw_umap, alpha=0.16, size=0.28)
        if title == "Root anchors":
            for rp, sub in ctx.anchors.groupby(pd.to_numeric(ctx.anchors["root_pos"], errors="coerce").astype(int)):
                ids = pd.to_numeric(sub["anchor_node"], errors="coerce").dropna().astype(int).to_numpy()
                ax.scatter(ctx.meta_umap[ids, 0], ctx.meta_umap[ids, 1], s=16, c=root_color(int(rp)), alpha=0.7)
        elif mode == "soft":
            ax.scatter(ctx.meta_umap[:, 0], ctx.meta_umap[:, 1], c=ctx.entropy, cmap="YlOrBr", s=4, linewidths=0, rasterized=True)
        elif mode == "cmi":
            draw_edges(ax, edges, ctx.meta_umap, color_column="cmi_e_edge_label", color_map={"environment_stable_support": STABLE, "environment_confounded": CONFOUNDED, "weak_or_ambiguous": WEAK}, lw=0.45)
        elif mode == "gate":
            draw_edges(ax, edges, ctx.meta_umap, color_column="gate_category", color_map={"hard-veto failure": FAIL, "disconnected after veto": DISCONNECTED, "passed": PASS}, lw=0.55)
        elif mode == "biology":
            nodes = np.unique(edges[["source", "target"]].apply(pd.to_numeric, errors="coerce").dropna().astype(int).to_numpy())
            for cat in pd.unique(major[nodes]):
                ids = nodes[major[nodes] == cat]
                ax.scatter(ctx.meta_umap[ids, 0], ctx.meta_umap[ids, 1], s=5, c=COMPARTMENT_COLORS.get(str(cat), "#BFC4CA"), alpha=0.8)
            draw_edges(ax, edges, ctx.meta_umap, color_mode="neutral", lw=0.30, alpha=0.3)
        else:
            draw_edges(ax, edges, ctx.meta_umap, lw=0.42)
        draw_roots(ax, ctx.roots, ctx.meta_umap, annotate=False)
        style_axis(ax, "umap", f"{chr(65 + i)}  {title}")
        ax.set_xticks([])
        ax.set_yticks([])
    warning = (
        f"Sequence reaches a Truth-First backbone with {len(ctx.final_backbone)} edges; biological panels retain annotation reliability limits."
        if not ctx.final_backbone.empty
        else "Sequence ends at structure-only endpoint context: final Truth-First backbone=0 and no trajectory claim is allowed."
    )
    fig.suptitle(f"{DATASET} | Full candidate-to-Truth-First visualization sequence", fontsize=16, weight="bold")
    fig.text(0.5, 0.003, warning, ha="center", fontsize=8, color=MUTED)
    save_figure(ctx, fig, stage, "09_full_visualization_sequence_summary", "overall", "all", "all stage tables", warning, dpi)


def write_reports(ctx: Context, scores: pd.DataFrame, selection: dict[str, Any]) -> None:
    manifest = pd.DataFrame([r.__dict__ for r in ctx.records])
    manifest.to_csv(ctx.output_root / "VISUALIZATION_MANIFEST.csv", index=False, encoding="utf-8-sig")
    stage_summary = manifest.groupby("stage", as_index=False).agg(n_figures=("figure_id", "count"), n_png=("png", "count"), n_pdf=("pdf", "count"))
    stage_summary.to_csv(ctx.output_root / "VISUALIZATION_STAGE_SUMMARY.csv", index=False, encoding="utf-8-sig")
    gate = ctx.gate_audit.copy()
    gate["gate_category"] = gate_category(gate)
    gate_counts = gate["gate_category"].value_counts().to_dict()
    cmi_counts = ctx.full_edges.get("cmi_e_edge_label", pd.Series(dtype=str)).value_counts().to_dict()
    pair_active = int(bool_series(ctx.pair_relations.get("relation_active", pd.Series(dtype=str))).sum())
    base_keys = edge_key_frame(ctx.base_edges)
    refined_keys = edge_key_frame(ctx.refined_edges)
    refinement_added = len(refined_keys - base_keys)
    refinement_removed = len(base_keys - refined_keys)
    old_dense = ctx.project_root / "data" / "raw_cell_dense_embedding_bundle" / DATASET / "raw_cell_dense_coordinates.csv.gz"
    old_umap_metacells = 0
    if old_dense.is_file():
        old_frame = pd.read_csv(old_dense, usecols=lambda c: c in {"metacell", "umap_1", "umap_2"})
        if "metacell" in old_frame.columns:
            old_umap_metacells = int(old_frame["metacell"].astype(str).nunique())
    trajectory_status = "VALIDATED_BACKBONE_AVAILABLE" if not ctx.final_backbone.empty else "NO_VALID_TRUTH_FIRST_BACKBONE"
    text = f"""# {DATASET} 全流程可视化报告

## 结论

已按照项目原有的候选树 → root/anchor → soft assignment → tree–tree relation → CMI-E → refinement → Truth-First gate → biological endpoint context 顺序重新可视化。所有阶段同时提供原始空间切片和新选择的 UMAP；主要阶段同时提供总体图与单 root 图。

最终状态为 `{trajectory_status}`，Truth-First backbone 包含 {len(ctx.final_backbone)} 条边。本图集展示算法证据如何从候选结构逐步收缩到最终结果，不将 candidate arrow、UMAP 方向或 graph distance 自动解释为生物学时间。

## 新 UMAP

- 参数候选数：{selection['candidate_parameter_sets']}
- 二维 component 候选数：{selection['candidate_dimension_pairs']}
- 选中参数：`{selection['selected_config']}`
- 选中 component：{selection['selected_components_one_based']}
- trustworthiness：{selection['trustworthiness']:.4f}
- edge crossing rate：{selection['edge_crossing_rate']:.6f}
- node collision rate：{selection['node_collision_rate']:.6f}
- central display occupancy：{selection.get('display_occupancy', float('nan')):.6f}
- UMAP 选择使用生物学标签：False

UMAP 在全部 metacell 的表达 PC centroid 上拟合，原始细胞随后变换到同一模型。二维 component 仅根据 neighbourhood preservation、候选边交叉/重叠、节点碰撞、root 可分辨性和主体占屏率选择。

旧 dense UMAP 只包含 {old_umap_metacells} 个旧 metacell，而当前建树使用 {len(ctx.meta_umap)} 个 metacell，因此旧坐标与当前树节点体系不兼容；新坐标完整覆盖当前 {len(ctx.meta_umap)} 个 metacell 和 {len(ctx.raw_umap)} 个原始细胞。

## 各阶段状态

1. **Root/anchor**：共 {len(ctx.roots)} 个 candidate roots；root validity 与最终 biological starting-state reliability 分开解释。
2. **Candidate trees**：{len(ctx.roots)} 棵 full candidate structures，共 {len(ctx.full_edges)} 条边。
3. **Soft assignment**：保留全部 A_ik、primary assignment 和 entropy；仅表示吸收/归属亲和性。
4. **Tree–tree relation**：共 {len(ctx.pair_relations)} 个 tree pairs，active relation 数为 {pair_active}。
5. **CMI-E**：{json.dumps(cmi_counts, ensure_ascii=False)}。
6. **Refinement**：interaction refinement 相对 base candidate 新增 {refinement_added} 条边、移除 {refinement_removed} 条边；这是候选 topology refinement，不等于获得 trajectory truth。
7. **Truth-First gate**：{json.dumps(gate_counts, ensure_ascii=False)}；最终 backbone edges={len(ctx.final_backbone)}。
8. **Biology**：annotation source=`{ctx.annotation_source or 'none'}`；无冻结标签的数据集仅生成结构状态页，不补造 identity/state。

## 输出

- 图形数量：{len(manifest)} 套 PNG/PDF
- Manifest：`VISUALIZATION_MANIFEST.csv`
- UMAP 候选评分：`00_umap_selection/UMAP_CANDIDATE_SCORES.csv`
- UMAP 选择记录：`00_umap_selection/UMAP_SELECTION.json`
- 新 raw-cell UMAP：`00_umap_selection/{DATASET}_raw_cells_selected_umap.csv.gz`
- 新 metacell UMAP：`00_umap_selection/{DATASET}_metacells_selected_umap.csv`

## 解释限制

- candidate tree 不等于 validated trajectory；
- soft assignment 不等于 fate probability；
- tree contact 不等于细胞相互作用；
- CMI-E 不等于独立实验验证；
- refinement 后的 candidate edge 不等于真实转变；
- graph orientation、UMAP 轴和空间邻近均不得解释为发育、耗竭、迁移或肿瘤演化方向。
"""
    (ctx.output_root / "FULL_VISUALIZATION_REPORT.md").write_text(text, encoding="utf-8")


def load_context(args: argparse.Namespace, raw_umap: np.ndarray, meta_umap: np.ndarray) -> Context:
    run_dir = args.run_dir
    annotation_dir = args.annotation_dir if args.annotation_dir is not None else Path()
    raw = ad.read_h5ad(args.raw_h5ad, backed="r")
    meta = ad.read_h5ad(run_dir / "metacell_adata.h5ad", backed="r")
    try:
        mapping = pd.read_csv(run_dir / "cell_to_metacell_mapping.csv")
        cell_to_meta = build_mapping(mapping, raw.n_obs, meta.n_obs)
        raw_spatial = np.asarray(raw.obsm["spatial"][:, :2], dtype=np.float32)
        meta_spatial = np.asarray(meta.obsm["spatial"][:, :2], dtype=np.float32)
        raw_names = raw.obs_names.astype(str).to_numpy()
    finally:
        raw.file.close()
        meta.file.close()
    roots = prepare_roots(run_dir)
    anchors = pd.read_csv(run_dir / "root_anchor_sets.csv")
    full_edges = pd.read_csv(run_dir / "final_selected_full_tree_edges.csv")
    pre_edges = pd.read_csv(run_dir / "pre_truth_gate_backbone_tree_edges.csv")
    final_backbone = read_csv(run_dir / "final_selected_backbone_tree_edges.csv")
    gate_audit = pd.read_csv(run_dir / "edge_truth_gate_audit.csv")
    base_edges = pd.read_csv(run_dir / "base_full_tree_edges.csv")
    refined_edges = pd.read_csv(run_dir / "interaction_v2_full_tree_edges.csv")
    soft = pd.read_csv(run_dir / "soft_membership.csv")
    A, primary, entropy = build_soft_matrix(soft, len(meta_umap), len(roots))
    pair_relations = pd.read_csv(run_dir / "tree_pair_relation_matrix_detailed.csv")
    annotation_candidates: list[Path] = []
    if args.annotation_file is not None:
        annotation_candidates.append(args.annotation_file)
    if args.annotation_dir is not None:
        annotation_candidates.extend(
            [
                annotation_dir / f"{DATASET}_node_annotations_v3_2.csv",
                annotation_dir / f"{DATASET}_node_annotations_v2_3_1.csv",
            ]
        )
    annotation_path = next((p for p in annotation_candidates if p.is_file()), None)
    annotations = pd.read_csv(annotation_path) if annotation_path is not None else pd.DataFrame()
    annotation_source = str(annotation_path) if annotation_path is not None else ""
    return Context(
        project_root=args.project_root,
        run_dir=run_dir,
        annotation_dir=annotation_dir,
        output_root=args.output_root,
        raw_path=args.raw_h5ad,
        meta_path=run_dir / "metacell_adata.h5ad",
        mapping=mapping,
        cell_to_meta=cell_to_meta,
        raw_names=raw_names,
        raw_spatial=raw_spatial,
        raw_umap=raw_umap,
        meta_spatial=meta_spatial,
        meta_umap=meta_umap,
        roots=roots,
        anchors=anchors,
        full_edges=full_edges,
        pre_edges=pre_edges,
        final_backbone=final_backbone,
        gate_audit=gate_audit,
        base_edges=base_edges,
        refined_edges=refined_edges,
        soft=soft,
        A=A,
        primary=primary,
        entropy=entropy,
        pair_relations=pair_relations,
        annotations=annotations,
        annotation_source=annotation_source,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Visualize a complete Truth-First candidate sequence with a newly selected UMAP.")
    parser.add_argument("--dataset", default="xenium_pancreatic")
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--annotation-dir", type=Path, default=None)
    parser.add_argument("--annotation-file", type=Path, default=None)
    parser.add_argument("--raw-h5ad", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--reuse-umap", action="store_true")
    parser.add_argument("--n-top-features", type=int, default=474)
    parser.add_argument("--n-pcs", type=int, default=30)
    parser.add_argument("--pca-fit-cells", type=int, default=50000)
    parser.add_argument("--expression-chunk-size", type=int, default=12000)
    parser.add_argument("--umap-components", type=int, default=6)
    parser.add_argument("--umap-neighbors", type=int, nargs="+", default=[15, 30, 50])
    parser.add_argument("--umap-min-dist", type=float, nargs="+", default=[0.05, 0.20, 0.40])
    parser.add_argument("--display-n-clusters", type=int, default=35)
    parser.add_argument("--umap-transform-chunk-size", type=int, default=20000)
    parser.add_argument("--umap-only", action="store_true")
    parser.add_argument("--random-state", type=int, default=20260716)
    parser.add_argument("--dpi", type=int, default=300)
    return parser


def main() -> int:
    global DATASET, ROOT_NAMES
    configure_style()
    args = build_parser().parse_args()
    DATASET = str(args.dataset)
    args.project_root = args.project_root.resolve()
    args.run_dir = args.run_dir.resolve()
    if args.annotation_dir is not None:
        args.annotation_dir = args.annotation_dir.resolve()
    if args.annotation_file is not None:
        args.annotation_file = args.annotation_file.resolve()
    args.raw_h5ad = args.raw_h5ad.resolve()
    args.output_root = args.output_root.resolve()
    args.output_root.mkdir(parents=True, exist_ok=True)
    raw_umap, meta_umap, scores, selection = compute_or_load_umap(args, args.run_dir, args.output_root)
    if args.umap_only:
        print(f"[DONE] UMAP-only output={args.output_root / '00_umap_selection'}", flush=True)
        return 0
    ctx = load_context(args, raw_umap, meta_umap)
    ROOT_NAMES = {int(r.root_pos): str(r.root_name) for r in ctx.roots.itertuples(index=False)}
    stage_umap_atlas(ctx, scores, selection, args.dpi)
    stage_roots(ctx, args.dpi)
    stage_candidates(ctx, args.dpi)
    stage_soft_assignment(ctx, args.dpi)
    stage_tree_relations(ctx, args.dpi)
    stage_cmi(ctx, args.dpi)
    stage_refinement(ctx, args.dpi)
    stage_truth_gate(ctx, args.dpi)
    stage_biology(ctx, args.dpi)
    stage_summary(ctx, args.dpi)
    write_reports(ctx, scores, selection)
    print(f"[DONE] figures={len(ctx.records)} output={ctx.output_root}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
