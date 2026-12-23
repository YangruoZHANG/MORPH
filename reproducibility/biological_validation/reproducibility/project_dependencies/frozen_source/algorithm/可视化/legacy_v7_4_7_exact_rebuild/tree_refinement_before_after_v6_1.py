#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
Before-vs-after tree refinement visualization for CASCAT-MR-CMI-E-Gate, with root-wise UMAP + initial-space slices.

Main design:
- The same dataset uses exactly the same UMAP background and cluster colors across panels A-C.
- Background raw cells are deliberately visible, matching the previous cluster/candidate-graph style.
- Panel A: before-refinement tree.
- Panel B: after-refinement tree.
- Panel C: edge-level changes on the same UMAP.
- Panel D: compact refinement audit.

Example:
python algorithms\tree_refinement_before_after_v6.py `
  --project-root D:\桌面\BASE_CASCAT `
  --final-root D:\桌面\BASE_CASCAT\outputs\outputs `
  --datasets GSE245582
"""

from __future__ import annotations

import argparse
import importlib
import math
import re
import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


DEFAULT_DATASETS = [
    "GSE",
    "GSE193460",
    "GSE245582",
    "xenium_breast",
    "xenium_lung",
    "xenium_melanoma",
    "xenium_pancreatic",
]

INK = "#1A1D21"
BORDER = "#D3D8DE"
TEXT_GREY = "#5E6670"
SHARED_GREY = "#9CA3AF"
INITIAL_GREY = "#B7C0CC"
BEFORE_COLOR = "#C65A6C"
AFTER_COLOR = "#2E86C1"
KEPT = "#4B5563"
REMOVED = "#C65A6C"
ADDED = "#2F7F5F"
PENALIZED = "#E67E22"
ROOT_COLORS = [
    "#D1495B", "#2E5EAA", "#3E8E68", "#8A5FA2", "#D9843B",
    "#3C8FA8", "#C06C84", "#6C757D", "#B08900", "#8B5E3C",
]


def root_color(root_pos: int) -> str:
    return ROOT_COLORS[int(root_pos) % len(ROOT_COLORS)]


def parse_datasets(values: list[str]) -> list[str]:
    out: list[str] = []
    for v in values:
        if str(v).lower() == "all":
            return DEFAULT_DATASETS.copy()
        for part in str(v).split(","):
            part = part.strip()
            if part and part not in out:
                out.append(part)
    return out


def setup_imports(project_root: Path) -> tuple[Any, Any]:
    for p in [project_root, project_root / "algorithms"]:
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    latent_mod = importlib.import_module("make_spatial_latent_case_series")
    cluster_mod = importlib.import_module("run_all_cb_cluster_umap_and_visualization_all7_auto_k_detailed_v2")
    return latent_mod, cluster_mod


def resolve_run_dir(project_root: Path, final_root: Path, dirname: str, dataset: str) -> Path:
    """Resolve before/after run directory.

    Prioritize the explicit --final-root. This prevents helper modules from
    falling back to older outputs/final_all7_metacell_trees_20260628.
    """
    bases = []
    for base in [
        final_root,
        project_root / "outputs" / "outputs",
        project_root / "outputs" / "final_all7_metacell_trees_20260628",
        final_root.parent if final_root.parent else final_root,
    ]:
        if base not in bases:
            bases.append(base)

    candidates = []
    for base in bases:
        candidates.extend([
            base / dirname / f"{dataset}_metacell",
            base / f"{dataset}_metacell",
        ])

    for p in candidates:
        if p.is_dir():
            return p
    raise FileNotFoundError("No run directory found: " + " | ".join(str(x) for x in candidates))


def read_csv(path: Path) -> pd.DataFrame:
    if path.is_file():
        try:
            return pd.read_csv(path)
        except Exception:
            return pd.DataFrame()
    return pd.DataFrame()


def first_csv(run_dir: Path, names: list[str]) -> tuple[pd.DataFrame, str]:
    for name in names:
        p = run_dir / name
        if p.is_file():
            try:
                df = pd.read_csv(p)
                if not df.empty:
                    return df, name
            except Exception:
                pass
    return pd.DataFrame(), ""


def standardize_edges(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame(columns=["source", "target", "root_pos"])
    out = df.copy()
    source_aliases = ["source", "source_index", "source_idx", "edge_source", "u", "from", "from_index", "src", "src_index", "i", "node_i"]
    target_aliases = ["target", "target_index", "target_idx", "edge_target", "v", "to", "to_index", "dst", "dst_index", "j", "node_j"]
    root_aliases = ["root_pos", "tree_pos", "root", "tree", "root_index"]

    if "source" not in out.columns:
        for c in source_aliases:
            if c in out.columns:
                out["source"] = out[c]
                break
    if "target" not in out.columns:
        for c in target_aliases:
            if c in out.columns:
                out["target"] = out[c]
                break
    if "root_pos" not in out.columns:
        for c in root_aliases:
            if c in out.columns:
                out["root_pos"] = out[c]
                break
    if "root_pos" not in out.columns:
        out["root_pos"] = 0

    if "source" not in out.columns or "target" not in out.columns:
        return pd.DataFrame(columns=["source", "target", "root_pos"])

    for c in ["source", "target", "root_pos"]:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    out = out.dropna(subset=["source", "target", "root_pos"]).copy()
    if out.empty:
        return pd.DataFrame(columns=["source", "target", "root_pos"])
    out["source"] = out["source"].astype(int)
    out["target"] = out["target"].astype(int)
    out["root_pos"] = out["root_pos"].astype(int)
    out["edge_a"] = np.minimum(out["source"], out["target"])
    out["edge_b"] = np.maximum(out["source"], out["target"])
    return out


def load_tree_edges(run_dir: Path) -> tuple[pd.DataFrame, str]:
    df, name = first_csv(run_dir, [
        "final_selected_backbone_tree_edges.csv",
        "interaction_v2_backbone_tree_edges.csv",
        "interaction_v2_tree_edges.csv",
        "progression_tree_edges.csv",
        "progression_full_tree_edges.csv",
        "final_selected_tree_edges.csv",
        "tree_edges.csv",
    ])
    return standardize_edges(df), name



def prune_edges_for_display(df: pd.DataFrame, max_edges: int = 28, score_quantile: float = 0.55) -> pd.DataFrame:
    """Visual pruning for the before-refinement candidate tree.

    This does not change the algorithmic result; it only keeps a readable subset
    of the strongest candidate-tree edges for Panel A.
    """
    if df is None or df.empty:
        return pd.DataFrame(columns=["source", "target", "root_pos"])
    out = standardize_edges(df)
    if out.empty:
        return out

    score_cols = [
        "s_global", "score", "weight", "edge_score", "similarity",
        "s_spatial", "s_expr", "root_score"
    ]
    score_col = next((c for c in score_cols if c in out.columns), None)
    if score_col is not None:
        scores = pd.to_numeric(out[score_col], errors="coerce").fillna(0.0)
        if len(out) > 3:
            cutoff = float(np.nanquantile(scores.to_numpy(float), float(score_quantile)))
            kept = out.loc[scores >= cutoff].copy()
            if not kept.empty:
                out = kept
                scores = pd.to_numeric(out[score_col], errors="coerce").fillna(0.0)
        out = out.assign(_score=scores.to_numpy(float)).sort_values("_score", ascending=False).drop(columns=["_score"], errors="ignore")
    if max_edges > 0 and len(out) > max_edges:
        out = out.head(int(max_edges)).copy()
    return out.reset_index(drop=True)


def candidate_dir_rank(d: Path) -> tuple[int, int, int, str]:
    parent = d.parent.name
    version = 0
    for token in re.findall(r"v(\d+)", parent):
        try:
            version = max(version, int(token))
        except Exception:
            pass
    has_overview = int(any(d.glob("*candidate_graph*overview*.png")))
    n_root = len(list(d.glob("root_R*_tree_edges.csv")))
    has_display = int((d / "candidate_graph_display_edges.csv").is_file())
    return (has_overview, version, n_root * 10 + has_display, str(d))


def load_candidate_before_edges(project_root: Path, dataset: str, max_root_edges: int, max_shared_edges: int, score_quantile: float) -> tuple[pd.DataFrame, str]:
    """Load the pre-refinement candidate/root-specific tree used by the candidate-graph figure.

    This is the correct source for Panel A. It reads root_R*_tree_edges.csv from
    the best candidate_graph_* output directory and prunes it for readability.
    """
    search_roots = [
        project_root / "outputs" / "CB_figure",
        project_root / "outputs",
    ]
    dirs = set()
    for root in search_roots:
        if not root.is_dir():
            continue
        for pat in [
            f"**/{dataset}/root_R*_tree_edges.csv",
            f"**/{dataset}/candidate_graph_display_edges.csv",
        ]:
            for p in root.glob(pat):
                s = str(p).replace("\\", "/").lower()
                if any(bad in s for bad in ["tree_refinement_before_after", "tree_tree_interaction", "soft_assignment", "cmi_e"]):
                    continue
                dirs.add(p.parent)
    if not dirs:
        return pd.DataFrame(columns=["source", "target", "root_pos"]), ""

    best_dir = sorted(dirs, key=candidate_dir_rank, reverse=True)[0]
    frames = []
    sources = []

    # Shared candidate display edges as grey context, pruned independently.
    display_file = best_dir / "candidate_graph_display_edges.csv"
    if display_file.is_file():
        raw = read_csv(display_file)
        if not raw.empty:
            raw["root_pos"] = -1
            shared = prune_edges_for_display(raw, max_edges=max_shared_edges, score_quantile=max(0.0, score_quantile - 0.15))
            if not shared.empty:
                frames.append(shared)
                sources.append(display_file.name)

    # Root-specific candidate tree edges, pruned per root.
    for f in sorted(best_dir.glob("root_R*_tree_edges.csv")):
        m = re.search(r"root_R(\d+)_tree_edges", f.name)
        rp = int(m.group(1)) if m else 0
        raw = read_csv(f)
        if raw.empty:
            continue
        raw["root_pos"] = rp
        pruned = prune_edges_for_display(raw, max_edges=max_root_edges, score_quantile=score_quantile)
        if not pruned.empty:
            frames.append(pruned)
            sources.append(f"{f.name}:kept={len(pruned)}")

    if not frames:
        return pd.DataFrame(columns=["source", "target", "root_pos"]), str(best_dir)

    out = pd.concat(frames, ignore_index=True, sort=False)
    out = standardize_edges(out)
    return out.reset_index(drop=True), f"{best_dir} :: " + ", ".join(sources)

def load_roots(run_dir: Path, edges: pd.DataFrame) -> pd.DataFrame:
    df, _ = first_csv(run_dir, ["resolved_roots.csv", "selected_roots.csv", "final_selected_roots.csv", "roots.csv", "root_basin_summary.csv"])
    if df.empty:
        roots = sorted([int(x) for x in pd.unique(edges["root_pos"]) if int(x) >= 0]) if not edges.empty else []
        return pd.DataFrame({"root_pos": roots, "root_index": np.nan, "root_id": [f"R{x}" for x in roots]})
    out = df.copy()
    if "root_pos" not in out.columns:
        for c in ["tree_pos", "root", "root_index"]:
            if c in out.columns:
                out["root_pos"] = out[c]
                break
    if "root_pos" not in out.columns:
        out["root_pos"] = np.arange(len(out))
    out["root_pos"] = pd.to_numeric(out["root_pos"], errors="coerce")

    if "root_index" not in out.columns:
        for c in ["node_index", "node_id", "metacell", "metacell_index", "root_node", "root_id"]:
            if c in out.columns:
                out["root_index"] = out[c]
                break
    if "root_index" not in out.columns:
        out["root_index"] = np.nan
    out["root_index"] = pd.to_numeric(out["root_index"], errors="coerce")

    if "root_id" not in out.columns:
        out["root_id"] = out["root_pos"].map(lambda x: f"R{int(x)}" if pd.notna(x) else "R?")
    out = out.dropna(subset=["root_pos"]).copy()
    out["root_pos"] = out["root_pos"].astype(int)
    out["root_id"] = out["root_id"].astype(str)
    return out[["root_pos", "root_index", "root_id"]].drop_duplicates("root_pos").sort_values("root_pos")


def load_cluster_data(project_root: Path, final_root: Path, dataset: str, random_state: int, min_clusters: int, max_clusters: int):
    latent_mod, cluster_mod = setup_imports(project_root)

    # Critical fix: the clustering helper's tree_run_dir() otherwise uses its
    # built-in old default output root. Force it to use the explicit --final-root.
    try:
        cluster_mod.FINAL_ROOT_OVERRIDE = final_root
    except Exception:
        pass

    cluster_data = cluster_mod.load_cluster_inputs(
        project_root,
        dataset,
        None,
        latent_mod,
        int(min_clusters),
        int(max_clusters),
        int(random_state),
    )
    return cluster_mod, cluster_data

def load_umap_projection(cluster_mod, project_root: Path, dense_root: Path, dataset: str, labels_by_metacell: np.ndarray):
    return cluster_mod.load_umap_projection_for_dataset(project_root, dense_root, dataset, labels_by_metacell)


def load_metacell_umap(cluster_mod, dense_root: Path, dataset: str, labels_by_metacell: np.ndarray) -> np.ndarray | None:
    dense_path = dense_root / dataset / "raw_cell_dense_coordinates.csv.gz"
    if not dense_path.is_file():
        return None
    try:
        df = pd.read_csv(dense_path, usecols=lambda c: c in {"metacell", "umap_1", "umap_2"})
    except Exception:
        return None
    if not {"metacell", "umap_1", "umap_2"}.issubset(df.columns):
        return None
    idx = cluster_mod.normalize_metacell_indices(df["metacell"], len(labels_by_metacell))
    if idx is None:
        return None
    df = df.copy()
    df["meta_index"] = idx
    df = df[(df["meta_index"] >= 0) & np.isfinite(df["umap_1"]) & np.isfinite(df["umap_2"])]
    if df.empty:
        return None
    g = df.groupby("meta_index")[["umap_1", "umap_2"]].mean()
    coords = np.full((len(labels_by_metacell), 2), np.nan, dtype=float)
    coords[g.index.to_numpy(int), :] = g.to_numpy(float)
    return coords




def _fallback_normalize_metacell_indices(values: pd.Series | np.ndarray | list[Any], n_metacells: int) -> np.ndarray:
    """Normalize metacell ids to integer indices as a fallback when helper normalization fails."""
    out = np.full(len(values), -1, dtype=int)
    for i, v in enumerate(values):
        if pd.isna(v):
            continue
        s = str(v)
        try:
            j = int(float(s))
        except Exception:
            m = re.search(r"(\d+)", s)
            j = int(m.group(1)) if m else -1
        if 0 <= j < n_metacells:
            out[i] = j
    return out


def _normalize_metacell_indices_safe(cluster_mod, values: pd.Series | np.ndarray | list[Any], n_metacells: int) -> np.ndarray:
    try:
        idx = cluster_mod.normalize_metacell_indices(values, n_metacells)
        if idx is not None:
            idx = np.asarray(idx, dtype=int)
            if len(idx) == len(values):
                return idx
    except Exception:
        pass
    return _fallback_normalize_metacell_indices(values, n_metacells)


def _read_raw_spatial_h5ad(raw_h5ad: Path) -> tuple[pd.Index, np.ndarray, str]:
    """Read cell ids and spatial coordinates from raw_cells.h5ad without requiring scanpy."""
    try:
        import anndata as ad
    except Exception as exc:
        raise ImportError("anndata is required to read raw_cells.h5ad. Install with: pip install anndata") from exc

    adata = ad.read_h5ad(raw_h5ad, backed="r")
    obs_ids = pd.Index(adata.obs_names.astype(str), name="cell_id")

    if "spatial" in adata.obsm:
        xy = np.asarray(adata.obsm["spatial"], dtype=float)
        return obs_ids, xy[:, :2], "raw_cells.h5ad:obsm['spatial']"
    for key in ["X_spatial", "spatial_coords", "coords"]:
        if key in adata.obsm:
            xy = np.asarray(adata.obsm[key], dtype=float)
            if xy.ndim == 2 and xy.shape[1] >= 2:
                return obs_ids, xy[:, :2], f"raw_cells.h5ad:obsm['{key}']"

    obs = adata.obs
    for cx, cy in [
        ("x", "y"), ("X", "Y"), ("spatial_x", "spatial_y"), ("coord_x", "coord_y"),
        ("array_row", "array_col"), ("pxl_col_in_fullres", "pxl_row_in_fullres"),
    ]:
        if cx in obs.columns and cy in obs.columns:
            xy = obs[[cx, cy]].to_numpy(dtype=float)
            return obs_ids, xy[:, :2], f"raw_cells.h5ad:obs[{cx},{cy}]"

    raise KeyError(f"No spatial coordinates found in {raw_h5ad}. Expected obsm['spatial'] or obs x/y columns.")


def _read_spatial_from_dense_csv(dense_dir: Path, labels_by_metacell: np.ndarray, cluster_mod) -> tuple[np.ndarray, np.ndarray, np.ndarray, str] | None:
    """Fallback: read spatial-like coordinates from dense coordinate CSV if present."""
    for fname in ["raw_cell_dense_coordinates.csv.gz", "raw_cell_dense_coordinates.csv"]:
        p = dense_dir / fname
        if not p.is_file():
            continue
        try:
            df = pd.read_csv(p)
        except Exception:
            continue
        mc_col = next((c for c in ["metacell", "metacell_id", "metacell_name", "meta_index"] if c in df.columns), None)
        pair = None
        for cx, cy in [("spatial_x", "spatial_y"), ("x", "y"), ("X", "Y"), ("coord_x", "coord_y")]:
            if cx in df.columns and cy in df.columns:
                pair = (cx, cy)
                break
        if mc_col is None or pair is None:
            continue
        idx = _normalize_metacell_indices_safe(cluster_mod, df[mc_col], len(labels_by_metacell))
        xy = df[list(pair)].to_numpy(dtype=float)
        valid = (idx >= 0) & np.isfinite(xy).all(axis=1)
        if valid.sum() == 0:
            continue
        raw_xy = xy[valid]
        meta_index = idx[valid]
        labels = labels_by_metacell[meta_index]
        tmp = pd.DataFrame({"meta_index": meta_index, "x": raw_xy[:, 0], "y": raw_xy[:, 1]})
        g = tmp.groupby("meta_index")[["x", "y"]].mean()
        meta_xy = np.full((len(labels_by_metacell), 2), np.nan, dtype=float)
        meta_xy[g.index.to_numpy(int), :] = g.to_numpy(float)
        return raw_xy, labels, meta_xy, f"{fname}:{pair[0]},{pair[1]}"
    return None


def load_initial_space_projection(cluster_mod, project_root: Path, dense_root: Path, dataset: str,
                                  labels_by_metacell: np.ndarray, cluster_data: dict[str, Any]) -> dict[str, Any]:
    """Load raw-cell initial-space / spatial slice coordinates and metacell centroids.

    Preferred source:
      dense_root/<dataset>/raw_cells.h5ad with obsm['spatial'] + cell_to_metacell.csv.
    Fallbacks:
      dense coordinate CSV spatial columns, then cluster_data['meta_xy'] as metacell-only initial space.
    """
    dense_dir = dense_root / dataset
    raw_h5ad = dense_dir / "raw_cells.h5ad"
    map_csv = dense_dir / "cell_to_metacell.csv"
    n_meta = len(labels_by_metacell)

    if raw_h5ad.is_file() and map_csv.is_file():
        obs_ids, raw_xy_all, source = _read_raw_spatial_h5ad(raw_h5ad)
        mp = pd.read_csv(map_csv)
        cell_col = next((c for c in ["cell_id", "cell", "barcode", "obs_name"] if c in mp.columns), None)
        meta_col = next((c for c in ["metacell", "metacell_id", "metacell_index", "meta_index"] if c in mp.columns), None)
        if cell_col is None or meta_col is None:
            raise KeyError(f"{map_csv} must contain cell_id/cell/barcode and metacell/metacell_id columns")
        mp = mp.copy()
        mp[cell_col] = mp[cell_col].astype(str)
        if set(obs_ids).issubset(set(mp[cell_col].astype(str))):
            aligned = mp.set_index(cell_col).reindex(obs_ids)
            meta_values = aligned[meta_col]
        elif len(mp) == len(obs_ids):
            # Last resort: same row order.
            meta_values = mp[meta_col]
        else:
            raise ValueError(f"Cannot align {map_csv.name} to raw_cells.h5ad obs_names for {dataset}")

        meta_idx = _normalize_metacell_indices_safe(cluster_mod, meta_values, n_meta)
        valid = (meta_idx >= 0) & np.isfinite(raw_xy_all).all(axis=1)
        if valid.sum() == 0:
            raise ValueError(f"No valid spatial cells after cell_to_metacell mapping for {dataset}")
        raw_xy = raw_xy_all[valid]
        meta_idx_valid = meta_idx[valid]
        raw_labels = labels_by_metacell[meta_idx_valid]

        tmp = pd.DataFrame({"meta_index": meta_idx_valid, "x": raw_xy[:, 0], "y": raw_xy[:, 1]})
        g = tmp.groupby("meta_index")[["x", "y"]].mean()
        meta_xy = np.full((n_meta, 2), np.nan, dtype=float)
        meta_xy[g.index.to_numpy(int), :] = g.to_numpy(float)
        return {"coords": raw_xy, "labels": raw_labels, "meta_coords": meta_xy, "source": source, "fallback": False}

    csv_fallback = _read_spatial_from_dense_csv(dense_dir, labels_by_metacell, cluster_mod)
    if csv_fallback is not None:
        raw_xy, raw_labels, meta_xy, source = csv_fallback
        return {"coords": raw_xy, "labels": raw_labels, "meta_coords": meta_xy, "source": source, "fallback": False}

    # Last-resort fallback: metacell-only initial space from cluster helper. It is not raw-cell background.
    if "meta_xy" in cluster_data:
        meta_xy = np.asarray(cluster_data["meta_xy"], dtype=float)
        valid = np.isfinite(meta_xy).all(axis=1) & (np.arange(len(meta_xy)) < len(labels_by_metacell))
        coords = meta_xy[valid]
        labels = labels_by_metacell[np.arange(len(meta_xy))[valid]]
        return {"coords": coords, "labels": labels, "meta_coords": meta_xy, "source": "cluster_data['meta_xy'] fallback", "fallback": True}

    raise FileNotFoundError(f"No initial-space / spatial coordinates found for {dataset} under {dense_dir}")

def get_cluster_colors(cluster_mod, n_clusters: int):
    try:
        return list(cluster_mod.get_cluster_colors(n_clusters))
    except Exception:
        cmap = plt.get_cmap("tab20")
        return [cmap(i % 20) for i in range(max(1, n_clusters))]


def draw_background(ax: plt.Axes, coords: np.ndarray, labels: np.ndarray, colors: list[Any], *, alpha: float, size: float, max_per_cluster: int, seed: int):
    ax.set_facecolor("white")
    for sp in ax.spines.values():
        sp.set_color(BORDER)
        sp.set_linewidth(0.8)
    ax.set_xticks([])
    ax.set_yticks([])
    coords = np.asarray(coords, float)
    labels = np.asarray(labels, int)
    valid = np.isfinite(coords).all(axis=1) & (labels >= 0)
    coords = coords[valid]
    labels = labels[valid]
    if len(coords) == 0:
        return
    x, y = coords[:, 0], coords[:, 1]
    dx = np.nanpercentile(x, 98) - np.nanpercentile(x, 2)
    dy = np.nanpercentile(y, 98) - np.nanpercentile(y, 2)
    ax.set_xlim(np.nanpercentile(x, 2) - 0.08 * dx, np.nanpercentile(x, 98) + 0.08 * dx)
    ax.set_ylim(np.nanpercentile(y, 2) - 0.08 * dy, np.nanpercentile(y, 98) + 0.08 * dy)
    ax.set_aspect("equal", adjustable="box")
    rng = np.random.default_rng(seed)
    for k in range(max(0, int(labels.max())) + 1):
        ids = np.flatnonzero(labels == k)
        if len(ids) == 0:
            continue
        if len(ids) > max_per_cluster:
            ids = rng.choice(ids, size=max_per_cluster, replace=False)
        ax.scatter(coords[ids, 0], coords[ids, 1], s=size, c=[colors[k % len(colors)]], alpha=alpha, linewidths=0, rasterized=True, zorder=0)


def draw_edges(ax: plt.Axes, edges: pd.DataFrame, node_xy: np.ndarray, *, lw: float = 1.45, alpha: float = 0.78, nodes: bool = True, root_filter: int | None = None, color_override: str | None = None, zorder: int = 2):
    if edges is None or edges.empty:
        return
    e = edges.copy()
    if root_filter is not None:
        e = e[(e["root_pos"] == root_filter) | (e["root_pos"] < 0)].copy()
    n = len(node_xy)
    touched: dict[int, set[int]] = {}
    for _, r in e.iterrows():
        s, t, rp = int(r["source"]), int(r["target"]), int(r["root_pos"])
        if not (0 <= s < n and 0 <= t < n):
            continue
        if not np.isfinite(node_xy[[s, t]]).all():
            continue
        if color_override:
            col = color_override
        elif rp < 0:
            col = SHARED_GREY
        else:
            col = root_color(rp)
        ax.plot([node_xy[s, 0], node_xy[t, 0]], [node_xy[s, 1], node_xy[t, 1]], color=col, lw=lw if rp >= 0 else max(0.8, lw * 0.65), alpha=alpha if rp >= 0 else alpha * 0.55, zorder=zorder)
        if rp >= 0:
            touched.setdefault(rp, set()).update([s, t])
    if nodes:
        for rp, ids in touched.items():
            arr = np.array(sorted(ids), dtype=int)
            ax.scatter(node_xy[arr, 0], node_xy[arr, 1], s=19, c=root_color(rp), edgecolors="white", linewidths=0.45, alpha=0.95, zorder=zorder + 1)


def draw_roots(ax: plt.Axes, roots: pd.DataFrame, node_xy: np.ndarray):
    if roots is None or roots.empty:
        return
    n = len(node_xy)
    for _, row in roots.iterrows():
        rp = int(row["root_pos"])
        idx = row.get("root_index", np.nan)
        if pd.isna(idx):
            # last-resort parse from root_id
            m = re.search(r"(\d+)", str(row.get("root_id", "")))
            idx = int(m.group(1)) if m else -1
        idx = int(idx)
        if not (0 <= idx < n) or not np.isfinite(node_xy[idx]).all():
            continue
        ax.scatter(node_xy[idx, 0], node_xy[idx, 1], s=150, marker="*", c=root_color(rp), edgecolors=INK, linewidths=0.75, zorder=8)
        ax.text(node_xy[idx, 0], node_xy[idx, 1], f"R{rp}", ha="center", va="center", fontsize=7.2, color="white", weight="bold", zorder=9)


def edge_key_frame(edges: pd.DataFrame) -> pd.DataFrame:
    if edges is None or edges.empty:
        return pd.DataFrame(columns=["root_pos", "edge_a", "edge_b"])
    out = edges[["root_pos", "edge_a", "edge_b", "source", "target"]].drop_duplicates(["root_pos", "edge_a", "edge_b"]).copy()
    return out


def compute_edge_changes(before: pd.DataFrame, after: pd.DataFrame) -> dict[str, pd.DataFrame]:
    b = edge_key_frame(before)
    a = edge_key_frame(after)
    if b.empty and a.empty:
        return {"kept": b, "removed": b, "added": a}
    b_keys = set(map(tuple, b[["root_pos", "edge_a", "edge_b"]].to_numpy()))
    a_keys = set(map(tuple, a[["root_pos", "edge_a", "edge_b"]].to_numpy()))
    kept_keys = b_keys & a_keys
    removed_keys = b_keys - a_keys
    added_keys = a_keys - b_keys
    def sel(df, keys):
        if df.empty:
            return df
        mask = [tuple(x) in keys for x in df[["root_pos", "edge_a", "edge_b"]].to_numpy()]
        return df.loc[mask].copy()
    return {"kept": sel(b, kept_keys), "removed": sel(b, removed_keys), "added": sel(a, added_keys)}


def draw_change_panel(ax: plt.Axes, changes: dict[str, pd.DataFrame], node_xy: np.ndarray):
    draw_edges(ax, changes.get("removed", pd.DataFrame()), node_xy, lw=0.95, alpha=0.42, nodes=False, color_override=REMOVED, zorder=2)
    draw_edges(ax, changes.get("kept", pd.DataFrame()), node_xy, lw=1.15, alpha=0.70, nodes=False, color_override=KEPT, zorder=3)
    draw_edges(ax, changes.get("added", pd.DataFrame()), node_xy, lw=1.55, alpha=0.82, nodes=False, color_override=ADDED, zorder=4)


def audit_table(before: pd.DataFrame, after: pd.DataFrame, changes: dict[str, pd.DataFrame]) -> pd.DataFrame:
    roots = sorted(set(before.get("root_pos", pd.Series(dtype=int)).tolist()) | set(after.get("root_pos", pd.Series(dtype=int)).tolist()))
    roots = [int(r) for r in roots if int(r) >= 0]
    rows = []
    for rp in roots:
        rows.append({
            "root": f"R{rp}",
            "before": int((before["root_pos"] == rp).sum()) if not before.empty else 0,
            "after": int((after["root_pos"] == rp).sum()) if not after.empty else 0,
            "kept": int((changes["kept"]["root_pos"] == rp).sum()) if not changes["kept"].empty else 0,
            "removed": int((changes["removed"]["root_pos"] == rp).sum()) if not changes["removed"].empty else 0,
            "added": int((changes["added"]["root_pos"] == rp).sum()) if not changes["added"].empty else 0,
        })
    return pd.DataFrame(rows)


def draw_audit(ax: plt.Axes, audit: pd.DataFrame):
    ax.set_facecolor("white")
    for sp in ax.spines.values():
        sp.set_color(BORDER)
        sp.set_linewidth(0.8)
    if audit.empty:
        ax.text(0.5, 0.5, "No edge audit available", ha="center", va="center", transform=ax.transAxes)
        return
    x = np.arange(len(audit))
    width = 0.36
    ax.bar(x - width/2, audit["before"], width, label="Before", color=BEFORE_COLOR, alpha=0.82)
    ax.bar(x + width/2, audit["after"], width, label="After", color=AFTER_COLOR, alpha=0.82)
    for i, row in audit.iterrows():
        ax.text(i - width/2, row["before"], str(int(row["before"])), ha="center", va="bottom", fontsize=7)
        ax.text(i + width/2, row["after"], str(int(row["after"])), ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(audit["root"].tolist(), fontsize=8)
    ax.set_ylabel("Edges", fontsize=9)
    ax.set_title("D  Refinement audit", loc="left", fontsize=11.8, weight="semibold")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.grid(axis="y", color="#ECEFF3", linewidth=0.7)
    total_before = int(audit["before"].sum())
    total_after = int(audit["after"].sum())
    removed = int(audit["removed"].sum())
    added = int(audit["added"].sum())
    txt = f"Total before: {total_before}\nTotal after: {total_after}\nRemoved: {removed}\nNew/added: {added}"
    ax.text(0.98, 0.04, txt, transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color=TEXT_GREY,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor=BORDER, alpha=0.95))




def filter_edges_by_root(edges: pd.DataFrame, root_pos: int | None = None, include_shared: bool = True) -> pd.DataFrame:
    if edges is None or edges.empty:
        return pd.DataFrame(columns=["source", "target", "root_pos", "edge_a", "edge_b"])
    out = edges.copy()
    if root_pos is None:
        return out
    mask = out["root_pos"].eq(int(root_pos))
    if include_shared:
        mask = mask | out["root_pos"].lt(0)
    return out.loc[mask].copy()


def filter_changes_by_root(changes: dict[str, pd.DataFrame], root_pos: int) -> dict[str, pd.DataFrame]:
    out = {}
    for key, df in changes.items():
        if df is None or df.empty:
            out[key] = pd.DataFrame(columns=["source", "target", "root_pos", "edge_a", "edge_b"])
        else:
            out[key] = df.loc[df["root_pos"].eq(int(root_pos))].copy()
    return out


def root_name_map(roots: pd.DataFrame) -> dict[int, str]:
    mp = {}
    if roots is None or roots.empty:
        return mp
    for _, row in roots.iterrows():
        rp = int(row["root_pos"])
        rid = str(row.get("root_id", f"R{rp}"))
        mp[rp] = rid
    return mp


def draw_rootwise_row(ax_before: plt.Axes, ax_after: plt.Axes, ax_change: plt.Axes,
                      bg_coords: np.ndarray, bg_labels: np.ndarray, colors: list[Any],
                      meta_umap: np.ndarray, roots: pd.DataFrame,
                      before: pd.DataFrame, after: pd.DataFrame, changes: dict[str, pd.DataFrame],
                      root_pos: int, root_label: str, args: argparse.Namespace):
    common_kwargs = dict(alpha=args.bg_alpha, size=args.bg_size, max_per_cluster=args.max_cells_per_cluster, seed=args.random_state)
    # Before
    draw_background(ax_before, bg_coords, bg_labels, colors, **common_kwargs)
    draw_edges(ax_before, before, meta_umap, lw=1.1, alpha=0.18, nodes=False, root_filter=None, color_override="#D6DBE3", zorder=1)
    draw_edges(ax_before, filter_edges_by_root(before, root_pos, include_shared=True), meta_umap, lw=1.65, alpha=0.90, nodes=False, root_filter=None, zorder=3)
    draw_roots(ax_before, roots, meta_umap)
    ax_before.set_title(f"Before · R{int(root_pos)} ({root_label})", fontsize=10.5, loc='left', weight='semibold')
    ax_before.set_xlabel('UMAP 1', fontsize=8.5)
    ax_before.set_ylabel('UMAP 2', fontsize=8.5)

    # After
    draw_background(ax_after, bg_coords, bg_labels, colors, **common_kwargs)
    draw_edges(ax_after, after, meta_umap, lw=1.1, alpha=0.18, nodes=False, root_filter=None, color_override="#D6DBE3", zorder=1)
    draw_edges(ax_after, filter_edges_by_root(after, root_pos, include_shared=True), meta_umap, lw=1.70, alpha=0.92, nodes=False, root_filter=None, zorder=3)
    draw_roots(ax_after, roots, meta_umap)
    ax_after.set_title(f"After · R{int(root_pos)} ({root_label})", fontsize=10.5, loc='left', weight='semibold')
    ax_after.set_xlabel('UMAP 1', fontsize=8.5)
    ax_after.set_ylabel('UMAP 2', fontsize=8.5)

    # Change
    draw_background(ax_change, bg_coords, bg_labels, colors, **common_kwargs)
    draw_edges(ax_change, filter_edges_by_root(after, root_pos, include_shared=True), meta_umap, lw=1.0, alpha=0.12, nodes=False, root_filter=None, color_override="#D6DBE3", zorder=1)
    root_changes = filter_changes_by_root(changes, root_pos)
    draw_change_panel(ax_change, root_changes, meta_umap)
    draw_roots(ax_change, roots, meta_umap)
    ax_change.set_title(f"Change · R{int(root_pos)} ({root_label})", fontsize=10.5, loc='left', weight='semibold')
    ax_change.set_xlabel('UMAP 1', fontsize=8.5)
    ax_change.set_ylabel('UMAP 2', fontsize=8.5)


def build_rootwise_sheet(dataset: str, bg_coords: np.ndarray, bg_labels: np.ndarray, colors: list[Any], meta_umap: np.ndarray,
                         roots: pd.DataFrame, before: pd.DataFrame, after: pd.DataFrame, changes: dict[str, pd.DataFrame],
                         args: argparse.Namespace) -> plt.Figure:
    roots_unique = sorted(set(before.get('root_pos', pd.Series(dtype=int)).tolist()) | set(after.get('root_pos', pd.Series(dtype=int)).tolist()))
    roots_unique = [int(r) for r in roots_unique if int(r) >= 0]
    name_map = root_name_map(roots)
    n = max(1, len(roots_unique))
    fig_h = max(4.2 * n + 1.2, 5.8)
    fig = plt.figure(figsize=(14.8, fig_h), facecolor='white')
    gs = GridSpec(n, 3, figure=fig, hspace=0.18, wspace=0.14)

    axes_first = []
    for i, rp in enumerate(roots_unique):
        ax1 = fig.add_subplot(gs[i, 0])
        ax2 = fig.add_subplot(gs[i, 1])
        ax3 = fig.add_subplot(gs[i, 2])
        draw_rootwise_row(ax1, ax2, ax3, bg_coords, bg_labels, colors, meta_umap, roots, before, after, changes, rp, name_map.get(rp, f'R{rp}'), args)
        axes_first.append((ax1, ax2, ax3))

    # synchronize limits across all rootwise panels using the first panel
    if axes_first:
        base_xlim = axes_first[0][0].get_xlim(); base_ylim = axes_first[0][0].get_ylim()
        for triple in axes_first:
            for ax in triple:
                ax.set_xlim(*base_xlim); ax.set_ylim(*base_ylim); ax.set_aspect('equal', adjustable='box')

    handles = [
        Line2D([0],[0], color='#D6DBE3', lw=1.2, label='Other branches / context'),
        Line2D([0],[0], color=KEPT, lw=1.4, label='Kept'),
        Line2D([0],[0], color=ADDED, lw=1.8, label='Added after refinement'),
        Line2D([0],[0], color=REMOVED, lw=1.4, label='Removed after refinement'),
    ]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, 0.985), ncol=4, frameon=False, fontsize=9)
    fig.suptitle(f"{dataset}: root-wise tree refinement before-vs-after", y=0.998, fontsize=16, weight='semibold')
    return fig


def build_single_root_figure(dataset: str, root_pos: int, root_label: str,
                             bg_coords: np.ndarray, bg_labels: np.ndarray, colors: list[Any], meta_umap: np.ndarray,
                             roots: pd.DataFrame, before: pd.DataFrame, after: pd.DataFrame, changes: dict[str, pd.DataFrame],
                             args: argparse.Namespace) -> plt.Figure:
    fig = plt.figure(figsize=(14.5, 4.8), facecolor='white')
    gs = GridSpec(1, 3, figure=fig, wspace=0.14)
    ax1 = fig.add_subplot(gs[0,0]); ax2 = fig.add_subplot(gs[0,1]); ax3 = fig.add_subplot(gs[0,2])
    draw_rootwise_row(ax1, ax2, ax3, bg_coords, bg_labels, colors, meta_umap, roots, before, after, changes, root_pos, root_label, args)
    xlim = ax1.get_xlim(); ylim = ax1.get_ylim()
    for ax in [ax2, ax3]:
        ax.set_xlim(*xlim); ax.set_ylim(*ylim); ax.set_aspect('equal', adjustable='box')
    fig.suptitle(f"{dataset}: root-wise refinement detail for R{int(root_pos)} ({root_label})", y=0.99, fontsize=14.5, weight='semibold')
    return fig



def _axis_labels(ax: plt.Axes, xlabel: str, ylabel: str):
    ax.set_xlabel(xlabel, fontsize=8.5)
    ax.set_ylabel(ylabel, fontsize=8.5)


def _sync_row_limits(axes: list[plt.Axes]):
    if not axes:
        return
    xlim = axes[0].get_xlim()
    ylim = axes[0].get_ylim()
    for ax in axes[1:]:
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_aspect('equal', adjustable='box')


def build_single_root_dualspace_figure(dataset: str, root_pos: int, root_label: str,
                                       bg_coords_umap: np.ndarray, bg_labels_umap: np.ndarray, meta_umap: np.ndarray,
                                       bg_coords_initial: np.ndarray, bg_labels_initial: np.ndarray, meta_initial: np.ndarray,
                                       colors: list[Any], roots: pd.DataFrame,
                                       before: pd.DataFrame, after: pd.DataFrame, changes: dict[str, pd.DataFrame],
                                       initial_source: str, args: argparse.Namespace) -> plt.Figure:
    """Build one root-specific 2x3 figure: UMAP row + initial-space/spatial row."""
    fig = plt.figure(figsize=(15.2, 9.1), facecolor='white')
    gs = GridSpec(2, 3, figure=fig, hspace=0.19, wspace=0.14)

    # Row 1: UMAP space.
    ax_u1 = fig.add_subplot(gs[0, 0])
    ax_u2 = fig.add_subplot(gs[0, 1])
    ax_u3 = fig.add_subplot(gs[0, 2])
    draw_rootwise_row(ax_u1, ax_u2, ax_u3, bg_coords_umap, bg_labels_umap, colors, meta_umap,
                      roots, before, after, changes, root_pos, root_label, args)
    ax_u1.set_title(f"UMAP · Before · R{int(root_pos)}", fontsize=10.5, loc='left', weight='semibold')
    ax_u2.set_title(f"UMAP · After · R{int(root_pos)}", fontsize=10.5, loc='left', weight='semibold')
    ax_u3.set_title(f"UMAP · Change · R{int(root_pos)}", fontsize=10.5, loc='left', weight='semibold')
    for ax in [ax_u1, ax_u2, ax_u3]:
        _axis_labels(ax, 'UMAP 1', 'UMAP 2')
    _sync_row_limits([ax_u1, ax_u2, ax_u3])

    # Row 2: initial-space / raw spatial slice.
    ax_s1 = fig.add_subplot(gs[1, 0])
    ax_s2 = fig.add_subplot(gs[1, 1])
    ax_s3 = fig.add_subplot(gs[1, 2])

    # Spatial row usually needs a slightly lighter background and stronger tree lines.
    spatial_args = argparse.Namespace(**vars(args))
    spatial_args.bg_alpha = float(args.spatial_bg_alpha)
    spatial_args.bg_size = float(args.spatial_bg_size)
    spatial_args.max_cells_per_cluster = int(args.spatial_max_cells_per_cluster)
    draw_rootwise_row(ax_s1, ax_s2, ax_s3, bg_coords_initial, bg_labels_initial, colors, meta_initial,
                      roots, before, after, changes, root_pos, root_label, spatial_args)
    ax_s1.set_title(f"Initial space · Before · R{int(root_pos)}", fontsize=10.5, loc='left', weight='semibold')
    ax_s2.set_title(f"Initial space · After · R{int(root_pos)}", fontsize=10.5, loc='left', weight='semibold')
    ax_s3.set_title(f"Initial space · Change · R{int(root_pos)}", fontsize=10.5, loc='left', weight='semibold')
    for ax in [ax_s1, ax_s2, ax_s3]:
        _axis_labels(ax, 'Initial x / spatial x', 'Initial y / spatial y')
        if bool(args.spatial_invert_y):
            ax.invert_yaxis()
    _sync_row_limits([ax_s1, ax_s2, ax_s3])

    handles = [
        Line2D([0], [0], color='#D6DBE3', lw=1.2, label='Other branches / context'),
        Line2D([0], [0], color=KEPT, lw=1.4, label='Kept'),
        Line2D([0], [0], color=ADDED, lw=1.8, label='Added after refinement'),
        Line2D([0], [0], color=REMOVED, lw=1.4, label='Removed after refinement'),
        Line2D([0], [0], color=root_color(root_pos), lw=2.0, label=f'Current root R{int(root_pos)}'),
    ]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, 0.965), ncol=5, frameon=False, fontsize=8.8)
    fig.suptitle(f"{dataset}: UMAP and initial-space tree refinement for R{int(root_pos)} ({root_label})", y=0.995, fontsize=14.8, weight='semibold')
    fig.text(0.012, 0.012, f"Row 1: low-dimensional UMAP view. Row 2: initial-space / raw spatial slice view. Initial-space source: {initial_source}", fontsize=7.4, color=TEXT_GREY)
    return fig

def build_one(project_root: Path, final_root: Path, dataset: str, args: argparse.Namespace):
    cluster_mod, cluster_data = load_cluster_data(project_root, final_root, dataset, args.random_state, args.cluster_min_clusters, args.cluster_max_clusters)
    labels_meta = np.asarray(cluster_data["labels"], int)
    n_clusters = int(np.nanmax(labels_meta)) + 1 if len(labels_meta) else 0
    colors = get_cluster_colors(cluster_mod, n_clusters)

    dense_root = args.dense_root if args.dense_root.is_absolute() else project_root / args.dense_root

    # ---- Low-dimensional UMAP view, same as v5 ----
    proj = load_umap_projection(cluster_mod, project_root, dense_root, dataset, labels_meta)
    if proj is None:
        raise FileNotFoundError(f"No raw-cell UMAP projection found for {dataset}: {dense_root / dataset}")
    bg_coords = np.asarray(proj["coords"], float)
    bg_labels = np.asarray(proj["labels"], int)
    meta_umap = load_metacell_umap(cluster_mod, dense_root, dataset, labels_meta)
    if meta_umap is None:
        # fallback to helper meta coordinates; UMAP row still uses one shared coordinate basis
        meta_umap = np.asarray(cluster_data["meta_xy"], float)

    # ---- Initial-space / raw spatial slice view ----
    initial_proj = load_initial_space_projection(cluster_mod, project_root, dense_root, dataset, labels_meta, cluster_data)
    bg_coords_initial = np.asarray(initial_proj["coords"], float)
    bg_labels_initial = np.asarray(initial_proj["labels"], int)
    meta_initial = np.asarray(initial_proj["meta_coords"], float)
    initial_source = str(initial_proj.get("source", "unknown"))
    if bool(initial_proj.get("fallback", False)):
        print(f"[WARN] {dataset}: using fallback initial coordinates: {initial_source}", flush=True)
    else:
        print(f"[INFO] {dataset}: initial-space source={initial_source}; raw points={len(bg_coords_initial)}", flush=True)

    after_dir = resolve_run_dir(project_root, final_root, args.after_dirname, dataset)
    after, after_name = load_tree_edges(after_dir)
    after = standardize_edges(after)

    # Panel A should show the actual pre-refinement candidate/root-specific tree,
    # not an empty older run folder. By default we load the same root_R*_tree_edges
    # used by the candidate-graph construction figure and visually prune them.
    if str(args.before_source).lower() == "candidate":
        before, before_name = load_candidate_before_edges(
            project_root,
            dataset,
            max_root_edges=int(args.before_max_root_edges),
            max_shared_edges=int(args.before_max_shared_edges),
            score_quantile=float(args.before_score_quantile),
        )
        before_dir = Path(before_name.split(" :: ")[0]) if before_name else project_root
    else:
        before_dir = resolve_run_dir(project_root, final_root, args.before_dirname, dataset)
        before, before_name = load_tree_edges(before_dir)
        before = standardize_edges(before)

    roots = pd.concat([load_roots(before_dir, before), load_roots(after_dir, after)], ignore_index=True)
    if not roots.empty:
        roots = roots.drop_duplicates("root_pos").sort_values("root_pos")

    changes = compute_edge_changes(before, after)
    audit = audit_table(before, after, changes)

    fig = plt.figure(figsize=(15.8, 11.0), facecolor="white")
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1.0, 1.0], width_ratios=[1.18, 1.0], hspace=0.22, wspace=0.14)

    axA = fig.add_subplot(gs[0, 0])
    draw_background(axA, bg_coords, bg_labels, colors, alpha=args.bg_alpha, size=args.bg_size, max_per_cluster=args.max_cells_per_cluster, seed=args.random_state)
    draw_edges(axA, before, meta_umap, lw=1.35, alpha=0.77, nodes=True, zorder=3)
    draw_roots(axA, roots, meta_umap)
    axA.set_title("A  Before refinement: pruned candidate tree", loc="left", fontsize=12.5, weight="semibold")
    axA.set_xlabel("UMAP 1", fontsize=9)
    axA.set_ylabel("UMAP 2", fontsize=9)

    axB = fig.add_subplot(gs[0, 1])
    draw_background(axB, bg_coords, bg_labels, colors, alpha=args.bg_alpha, size=args.bg_size, max_per_cluster=args.max_cells_per_cluster, seed=args.random_state)
    draw_edges(axB, after, meta_umap, lw=1.55, alpha=0.84, nodes=True, zorder=3)
    draw_roots(axB, roots, meta_umap)
    axB.set_title("B  After refinement: final accepted tree", loc="left", fontsize=12.5, weight="semibold")
    axB.set_xlabel("UMAP 1", fontsize=9)
    axB.set_ylabel("UMAP 2", fontsize=9)

    axC = fig.add_subplot(gs[1, 0])
    draw_background(axC, bg_coords, bg_labels, colors, alpha=args.bg_alpha, size=args.bg_size, max_per_cluster=args.max_cells_per_cluster, seed=args.random_state)
    draw_change_panel(axC, changes, meta_umap)
    draw_roots(axC, roots, meta_umap)
    axC.set_title("C  Edge changes during refinement", loc="left", fontsize=12.5, weight="semibold")
    axC.set_xlabel("UMAP 1", fontsize=9)
    axC.set_ylabel("UMAP 2", fontsize=9)
    axC.legend(handles=[
        Line2D([0], [0], color=KEPT, lw=1.4, label="Kept edges"),
        Line2D([0], [0], color=ADDED, lw=1.8, label="New / accepted after refinement"),
        Line2D([0], [0], color=REMOVED, lw=1.4, label="Removed after refinement"),
    ], loc="lower right", fontsize=8, frameon=True, facecolor="white", edgecolor=BORDER)

    axD = fig.add_subplot(gs[1, 1])
    draw_audit(axD, audit)

    # Synchronize UMAP limits across A-C.
    xlim = axA.get_xlim(); ylim = axA.get_ylim()
    for ax in [axB, axC]:
        ax.set_xlim(*xlim); ax.set_ylim(*ylim); ax.set_aspect("equal", adjustable="box")

    root_handles = [Line2D([0], [0], color=SHARED_GREY, lw=1.4, label="Shared / overlap context")]
    roots_unique = sorted(set(before.get("root_pos", pd.Series(dtype=int)).tolist()) | set(after.get("root_pos", pd.Series(dtype=int)).tolist()))
    for rp in roots_unique:
        if int(rp) >= 0:
            root_handles.append(Line2D([0], [0], color=root_color(int(rp)), lw=2.0, label=f"Root-specific R{int(rp)}"))
    fig.legend(handles=root_handles, loc="upper center", bbox_to_anchor=(0.5, 0.942), ncol=min(5, len(root_handles)), frameon=False, fontsize=9)

    fig.suptitle(f"{dataset}: tree refinement before-vs-after comparison", y=0.985, fontsize=16, weight="semibold")
    footer = f"before={before_dir.name}/{before_name or 'NA'} | after={after_dir.name}/{after_name or 'NA'} | same UMAP background plus initial-space / raw spatial slice within dataset"
    fig.text(0.012, 0.012, footer, fontsize=7.5, color=TEXT_GREY)

    context = {
        # Backward-compatible UMAP keys used by overview and rootwise contact sheet.
        'bg_coords': bg_coords,
        'bg_labels': bg_labels,
        'colors': colors,
        'meta_umap': meta_umap,
        # Explicit dual-space keys for per-root individual figures.
        'bg_coords_umap': bg_coords,
        'bg_labels_umap': bg_labels,
        'meta_umap_dual': meta_umap,
        'bg_coords_initial': bg_coords_initial,
        'bg_labels_initial': bg_labels_initial,
        'meta_initial': meta_initial,
        'initial_source': initial_source,
        'roots': roots,
        'before': before,
        'after': after,
        'changes': changes,
    }
    return fig, audit.assign(dataset=dataset), context


def save_fig(fig: plt.Figure, out_base: Path, dpi: int):
    out_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_base.with_suffix(".png"), dpi=dpi, bbox_inches="tight", facecolor="white")
    fig.savefig(out_base.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")


def main():
    parser = argparse.ArgumentParser(description="Before-vs-after tree refinement visualization with automatic root-wise panels")
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--final-root", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+", required=True)
    parser.add_argument("--before-dirname", default="trees", help="Before-refinement tree folder under final-root")
    parser.add_argument("--after-dirname", default="trees_v6_cmi_e", help="After-refinement tree folder under final-root")
    parser.add_argument("--before-source", default="candidate", choices=["candidate", "run"], help="Use candidate-graph root_R*_tree_edges as Panel A by default, or use --before-dirname run folder.")
    parser.add_argument("--before-max-root-edges", type=int, default=28, help="Max pruned candidate root-specific edges per root for Panel A.")
    parser.add_argument("--before-max-shared-edges", type=int, default=20, help="Max grey candidate context edges for Panel A.")
    parser.add_argument("--before-score-quantile", type=float, default=0.52, help="Visual pruning quantile for candidate-tree edges in Panel A.")
    parser.add_argument("--dense-root", type=Path, default=Path("outputs/raw_cell_dense_embedding_bundle"))
    parser.add_argument("--out-root", type=Path, default=Path("outputs/CB_figure/tree_refinement_before_after_v6"))
    parser.add_argument("--cluster-min-clusters", type=int, default=14)
    parser.add_argument("--cluster-max-clusters", type=int, default=35)
    parser.add_argument("--random-state", type=int, default=20260706)
    parser.add_argument("--bg-alpha", type=float, default=0.46)
    parser.add_argument("--bg-size", type=float, default=0.42)
    parser.add_argument("--max-cells-per-cluster", type=int, default=26000)
    parser.add_argument("--spatial-bg-alpha", type=float, default=0.32, help="Background opacity for initial-space / spatial row.")
    parser.add_argument("--spatial-bg-size", type=float, default=0.35, help="Background point size for initial-space / spatial row.")
    parser.add_argument("--spatial-max-cells-per-cluster", type=int, default=22000, help="Max background points per cluster in initial-space / spatial row.")
    parser.add_argument("--spatial-invert-y", action="store_true", help="Invert y-axis for raw spatial slice if image coordinates are top-left-origin.")
    parser.add_argument("--dpi", type=int, default=320)
    args = parser.parse_args()

    project_root = args.project_root.resolve()
    final_root = args.final_root.resolve()
    out_root = args.out_root if args.out_root.is_absolute() else project_root / args.out_root
    datasets = parse_datasets(args.datasets)

    print("[RUN] tree refinement before-after visualization v6", flush=True)
    print(f"[RUN] project_root={project_root}", flush=True)
    print(f"[RUN] final_root={final_root}", flush=True)
    print(f"[RUN] datasets={', '.join(datasets)}", flush=True)

    rows = []
    failures = []
    for dataset in datasets:
        try:
            fig, audit, context = build_one(project_root, final_root, dataset, args)
            dataset_dir = out_root / dataset
            out_base = dataset_dir / f"{dataset}_tree_refinement_before_after_v6"
            save_fig(fig, out_base, args.dpi)
            plt.close(fig)

            audit.to_csv(dataset_dir / "refinement_audit_v2.csv", index=False, encoding="utf-8-sig")

            # Root-wise contact sheet (auto-adapts to root count)
            root_sheet = build_rootwise_sheet(dataset, context['bg_coords'], context['bg_labels'], context['colors'], context['meta_umap'],
                                             context['roots'], context['before'], context['after'], context['changes'], args)
            root_sheet_base = dataset_dir / f"{dataset}_tree_refinement_rootwise_umap_v2"
            save_fig(root_sheet, root_sheet_base, args.dpi)
            plt.close(root_sheet)

            # Per-root individual figures
            root_dir = dataset_dir / 'rootwise_panels'
            root_dir.mkdir(parents=True, exist_ok=True)
            name_map = root_name_map(context['roots'])
            root_positions = sorted(set(context['before'].get('root_pos', pd.Series(dtype=int)).tolist()) | set(context['after'].get('root_pos', pd.Series(dtype=int)).tolist()))
            root_positions = [int(r) for r in root_positions if int(r) >= 0]
            manifest_rows = []
            for rp in root_positions:
                label = name_map.get(rp, f'R{rp}')
                rfig = build_single_root_dualspace_figure(
                    dataset, rp, label,
                    context['bg_coords_umap'], context['bg_labels_umap'], context['meta_umap_dual'],
                    context['bg_coords_initial'], context['bg_labels_initial'], context['meta_initial'],
                    context['colors'], context['roots'], context['before'], context['after'], context['changes'],
                    context['initial_source'], args,
                )
                rbase = root_dir / f"{dataset}_root_R{rp}_before_after_dualspace_v1"
                save_fig(rfig, rbase, args.dpi)
                plt.close(rfig)
                manifest_rows.append({'dataset': dataset, 'root_pos': rp, 'root_label': label, 'png': str(rbase.with_suffix('.png')), 'pdf': str(rbase.with_suffix('.pdf'))})
            if manifest_rows:
                pd.DataFrame(manifest_rows).to_csv(dataset_dir / 'rootwise_dualspace_panel_manifest_v1.csv', index=False, encoding='utf-8-sig')

            rows.append({"dataset": dataset, "status": "ok", "output": str(out_base.with_suffix('.png')), 'root_sheet': str(root_sheet_base.with_suffix('.png')), 'n_roots': len(root_positions)})
            print(f"[DONE] {dataset}: overview={out_base.with_suffix('.png')} | rootwise={root_sheet_base.with_suffix('.png')} | n_roots={len(root_positions)}", flush=True)
        except Exception as exc:
            failures.append((dataset, type(exc).__name__, str(exc)))
            rows.append({"dataset": dataset, "status": "failed", "message": str(exc)})
            print(f"[FAIL] {dataset}: {type(exc).__name__}: {exc}", flush=True)

    out_root.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_root / "run_manifest_tree_refinement_before_after_v6.csv", index=False, encoding="utf-8-sig")
    if failures:
        print("\n[FAILURES]", flush=True)
        for f in failures:
            print(f, flush=True)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
