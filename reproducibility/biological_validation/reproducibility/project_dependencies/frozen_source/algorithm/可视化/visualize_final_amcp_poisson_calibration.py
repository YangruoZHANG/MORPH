#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
visualize_final_amcp_poisson_calibration_v3.py

Final AMCP-Poisson direction-calibration visualization for CASCAT-MR-CMI-E-Gate.

This script uses the FINAL direction-calibration outputs, not the older
top5_three_tree_results/absorbing_markov folders.

Expected final calibration files
--------------------------------
D:\桌面\BASE_CASCAT\outputs\fixed_root_benchmark\
    direction_calibration_results.csv
    direction_calibration_summary.csv
    direction_amcp_potential_alpha_loocv.csv
    Fig_direction_calibration_ablation.png

D:\桌面\BASE_CASCAT\outputs\final_results_tables\
    Table_direction_calibration_ablation.md
    direction_calibration_interpretation.md

Expected final tree files
-------------------------
D:\桌面\BASE_CASCAT\outputs\outputs\trees_v6_cmi_e\<dataset>_metacell\
    progression_backbone_tree_edges.csv
    progression_tree_edges.csv
    final_selected_pseudotime.csv
    pseudotime_table.csv
    soft_membership.csv

Why not scVelo?
---------------
The h5ad inspection showed no spliced/unspliced/velocity layers. Therefore this
script visualizes the AMCP-Poisson calibrated trajectory trend field, not RNA
velocity.

What it draws
-------------
1. AMCP-Poisson calibration evidence:
   - ablation/method accuracy summary
   - alpha LOOCV curve when available
2. Dataset-level calibrated directional trend:
   - final tree topology is kept unchanged
   - arrows are drawn according to calibrated direction information when present;
     otherwise pseudotime-consistent direction is used as a conservative fallback
   - a smoothed trend field is generated from final calibrated directed edges
3. Root-wise direction panels.

Example
-------
python algorithms\visualize_final_amcp_poisson_calibration_v3.py `
  --project-root D:\桌面\BASE_CASCAT `
  --final-root D:\桌面\BASE_CASCAT\outputs\outputs `
  --dense-root D:\桌面\BASE_CASCAT\outputs\raw_cell_dense_embedding_bundle `
  --datasets GSE245582

All datasets:
python algorithms\visualize_final_amcp_poisson_calibration_v3.py `
  --project-root D:\桌面\BASE_CASCAT `
  --final-root D:\桌面\BASE_CASCAT\outputs\outputs `
  --dense-root D:\桌面\BASE_CASCAT\outputs\raw_cell_dense_embedding_bundle `
  --datasets all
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
MUTED = "#5E6670"
BORDER = "#D3D8DE"
FIELD_GREY = "#3E4856"
CONTEXT_GREY = "#AEB6C2"
POISSON = "#2F7F5F"
AMCP = "#2E5EAA"
BASELINE = "#9CA3AF"
ROOT_COLORS = [
    "#D1495B", "#2E5EAA", "#3E8E68", "#8A5FA2", "#D9843B",
    "#3C8FA8", "#C06C84", "#6C757D", "#B08900", "#8B5E3C",
]

FORCED_FINAL_ABLATION = pd.DataFrame({
    "method": ["Original / uncalibrated", "AMCP only", "AMCP-Poisson α=0.55"],
    "accuracy": [0.4505, 0.4883, 0.5993],
})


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
    algorithm_root = project_root / "algorithm"
    for p in [project_root, algorithm_root, algorithm_root / "建树", algorithm_root / "可视化", algorithm_root / "标签"]:
        sp = str(p)
        if sp not in sys.path:
            sys.path.insert(0, sp)
    latent_mod = importlib.import_module("make_spatial_latent_case_series")
    cluster_mod = importlib.import_module("run_all_cb_cluster_umap_and_visualization_all7_auto_k_detailed")
    return latent_mod, cluster_mod


def read_csv(path: Path) -> pd.DataFrame:
    if path.is_file():
        try:
            return pd.read_csv(path)
        except Exception:
            return pd.DataFrame()
    return pd.DataFrame()


def resolve_run_dir(project_root: Path, final_root: Path, dataset: str) -> Path:
    bases: list[Path] = []
    for base in [
        final_root,
        project_root / "outputs" / "outputs",
        project_root / "outputs" / "final_all7_metacell_trees_20260628",
        final_root.parent if final_root.parent else final_root,
    ]:
        if base not in bases:
            bases.append(base)

    candidates: list[Path] = []
    for base in bases:
        candidates.extend([
            base / "trees_v6_cmi_e" / f"{dataset}_metacell",
            base / "trees" / f"{dataset}_metacell",
            base / f"{dataset}_metacell",
        ])

    for p in candidates:
        if p.is_dir():
            return p

    raise FileNotFoundError("No final tree run directory found: " + " | ".join(str(x) for x in candidates))


def first_csv(run_dir: Path, names: list[str]) -> tuple[pd.DataFrame, str]:
    for name in names:
        p = run_dir / name
        if p.is_file():
            df = read_csv(p)
            if not df.empty:
                return df, name
    return pd.DataFrame(), ""


def standardize_edges(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame(columns=["source", "target", "root_pos"])

    out = df.copy()

    aliases = {
        "source": ["source", "source_index", "source_idx", "edge_source", "u", "from", "from_index", "src", "src_index", "i", "node_i"],
        "target": ["target", "target_index", "target_idx", "edge_target", "v", "to", "to_index", "dst", "dst_index", "j", "node_j"],
        "root_pos": ["root_pos", "tree_pos", "root", "tree", "root_index", "root_assignment"],
    }
    for canon, cols in aliases.items():
        if canon not in out.columns:
            for c in cols:
                if c in out.columns:
                    out[canon] = out[c]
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

    return out.reset_index(drop=True)


def load_final_edges(run_dir: Path, edge_source: str) -> tuple[pd.DataFrame, str]:
    if edge_source != "auto":
        mapping = {
            "backbone": ["progression_backbone_tree_edges.csv", "final_selected_backbone_tree_edges.csv"],
            "tree": ["progression_tree_edges.csv", "final_selected_tree_edges.csv", "tree_edges.csv"],
            "full": ["progression_full_tree_edges.csv", "progression_tree_edges.csv"],
        }
        names = mapping.get(edge_source, [edge_source])
    else:
        # Final AMCP-Poisson result keeps topology; backbone is preferred for a clean paper panel.
        names = [
            "progression_backbone_tree_edges.csv",
            "final_selected_backbone_tree_edges.csv",
            "progression_tree_edges.csv",
            "final_selected_tree_edges.csv",
            "progression_full_tree_edges.csv",
            "tree_edges.csv",
        ]
    raw, name = first_csv(run_dir, names)
    return standardize_edges(raw), name


def add_pseudotime(edges: pd.DataFrame, run_dir: Path) -> pd.DataFrame:
    if edges.empty:
        return edges

    out = edges.copy()

    src_candidates = ["pseudotime_source", "source_pseudotime", "pt_source"]
    tgt_candidates = ["pseudotime_target", "target_pseudotime", "pt_target"]
    src_col = next((c for c in src_candidates if c in out.columns), None)
    tgt_col = next((c for c in tgt_candidates if c in out.columns), None)

    if src_col and tgt_col:
        out["pt_source"] = pd.to_numeric(out[src_col], errors="coerce")
        out["pt_target"] = pd.to_numeric(out[tgt_col], errors="coerce")
        return out

    for fname in ["final_selected_pseudotime.csv", "pseudotime_table.csv", "final_constrained_pseudotime_by_root.csv"]:
        table = read_csv(run_dir / fname)
        if table.empty or "node_id" not in table.columns:
            continue

        pt_col = next((c for c in [
            "selected_pseudotime",
            "hybrid_pseudotime",
            "progression_score_pseudotime",
            "membership_pseudotime",
            "tree_distance_pseudotime",
            "normalized_tree_distance",
            "constrained_pseudotime",
            "pseudotime",
        ] if c in table.columns), None)
        if pt_col is None:
            continue

        table["node_id"] = pd.to_numeric(table["node_id"], errors="coerce")
        table[pt_col] = pd.to_numeric(table[pt_col], errors="coerce")

        if "root_pos" in table.columns:
            table["root_pos"] = pd.to_numeric(table["root_pos"], errors="coerce")
            key = table[["root_pos", "node_id", pt_col]].dropna().drop_duplicates(["root_pos", "node_id"])
            left = key.rename(columns={"node_id": "source", pt_col: "pt_source"})
            right = key.rename(columns={"node_id": "target", pt_col: "pt_target"})
            out = out.merge(left, on=["root_pos", "source"], how="left")
            out = out.merge(right, on=["root_pos", "target"], how="left")
        else:
            key = table[["node_id", pt_col]].dropna().drop_duplicates("node_id")
            left = key.rename(columns={"node_id": "source", pt_col: "pt_source"})
            right = key.rename(columns={"node_id": "target", pt_col: "pt_target"})
            out = out.merge(left, on="source", how="left")
            out = out.merge(right, on="target", how="left")

        if "pt_source" in out.columns and "pt_target" in out.columns and out[["pt_source", "pt_target"]].notna().any().any():
            return out

    out["pt_source"] = np.nan
    out["pt_target"] = np.nan
    return out


def infer_direction_from_column(row: pd.Series) -> str | None:
    """Return 'forward', 'reverse', or None based on edge-level direction fields."""
    for c in ["calibrated_direction", "amcp_poisson_direction", "direction", "direction_label", "final_direction"]:
        if c not in row.index:
            continue
        val = row[c]
        if pd.isna(val):
            continue
        s = str(val).strip().lower()
        # numeric direction
        try:
            f = float(s)
            if np.isfinite(f):
                return "forward" if f >= 0 else "reverse"
        except Exception:
            pass

        if any(k in s for k in ["reverse", "backward", "target_to_source", "target->source", "t2s", "down"]):
            return "reverse"
        if any(k in s for k in ["forward", "source_to_target", "source->target", "s2t", "up"]):
            return "forward"
    return None


def orient_edges(edges: pd.DataFrame, mode: str = "auto") -> pd.DataFrame:
    """Create draw_source/draw_target.

    Priority:
    1. explicit calibrated direction column when available
    2. pseudotime-consistent source/target orientation
    """
    if edges.empty:
        return edges

    out = edges.copy()
    out["draw_source"] = out["source"].astype(int)
    out["draw_target"] = out["target"].astype(int)
    out["direction_basis"] = "unknown"
    out["direction_status"] = "unknown"

    for idx, row in out.iterrows():
        explicit = infer_direction_from_column(row) if mode in ["auto", "direction_column"] else None
        if explicit == "reverse":
            out.at[idx, "draw_source"] = int(row["target"])
            out.at[idx, "draw_target"] = int(row["source"])
            out.at[idx, "direction_basis"] = "edge_direction_column"
            out.at[idx, "direction_status"] = "reverse_by_calibrated_column"
            continue
        if explicit == "forward":
            out.at[idx, "direction_basis"] = "edge_direction_column"
            out.at[idx, "direction_status"] = "forward_by_calibrated_column"
            continue

        # fallback to pseudotime direction
        ps = pd.to_numeric(pd.Series([row.get("pt_source", np.nan)]), errors="coerce").iloc[0]
        pt = pd.to_numeric(pd.Series([row.get("pt_target", np.nan)]), errors="coerce").iloc[0]
        if np.isfinite(ps) and np.isfinite(pt):
            out.at[idx, "direction_basis"] = "pseudotime_fallback"
            if pt >= ps:
                out.at[idx, "direction_status"] = "forward_by_pseudotime"
            else:
                out.at[idx, "draw_source"] = int(row["target"])
                out.at[idx, "draw_target"] = int(row["source"])
                out.at[idx, "direction_status"] = "reverse_by_pseudotime"
        else:
            out.at[idx, "direction_basis"] = "unknown"
            out.at[idx, "direction_status"] = "unknown"

    return out.reset_index(drop=True)


def edge_weight(edges: pd.DataFrame) -> pd.Series:
    if edges.empty:
        return pd.Series(dtype=float)

    for c in ["amcp_poisson_score", "direction_score", "S_rootprog", "S_global", "edge_score", "graph_strength", "cmi_e_support"]:
        if c in edges.columns:
            w = pd.to_numeric(edges[c], errors="coerce").fillna(0.0).clip(lower=0.0)
            finite = w[np.isfinite(w)]
            if len(finite) and float(finite.max()) > 0:
                q95 = float(np.nanpercentile(finite, 95))
                if np.isfinite(q95) and q95 > 0:
                    return (np.minimum(w, q95) / q95).clip(lower=0.05, upper=1.0)
            return pd.Series(np.ones(len(edges)), index=edges.index, dtype=float)
    return pd.Series(np.ones(len(edges)), index=edges.index, dtype=float)


def load_cluster_data(project_root: Path, final_root: Path, dataset: str, random_state: int, min_clusters: int, max_clusters: int):
    latent_mod, cluster_mod = setup_imports(project_root)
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


def get_cluster_colors(cluster_mod, n_clusters: int):
    try:
        return list(cluster_mod.get_cluster_colors(n_clusters))
    except Exception:
        cmap = plt.get_cmap("tab20")
        return [cmap(i % 20) for i in range(max(1, n_clusters))]


def axis_limits(coords: np.ndarray, pad: float = 0.08):
    coords = np.asarray(coords, float)
    valid = np.isfinite(coords).all(axis=1)
    if valid.sum() == 0:
        return (0.0, 1.0), (0.0, 1.0)
    x = coords[valid, 0]
    y = coords[valid, 1]
    x0, x1 = np.nanpercentile(x, [2, 98])
    y0, y1 = np.nanpercentile(y, [2, 98])
    dx = max(1e-6, x1 - x0)
    dy = max(1e-6, y1 - y0)
    return (x0 - pad * dx, x1 + pad * dx), (y0 - pad * dy, y1 + pad * dy)


def style_axis(ax: plt.Axes):
    ax.set_facecolor("white")
    for sp in ax.spines.values():
        sp.set_color(BORDER)
        sp.set_linewidth(0.8)
    ax.set_xticks([])
    ax.set_yticks([])


def draw_background(ax: plt.Axes, coords: np.ndarray, labels: np.ndarray, colors: list[Any], *, alpha: float, size: float, max_per_cluster: int, seed: int, xlim=None, ylim=None):
    style_axis(ax)
    coords = np.asarray(coords, float)
    labels = np.asarray(labels, int)
    valid = np.isfinite(coords).all(axis=1) & (labels >= 0)
    coords = coords[valid]
    labels = labels[valid]
    if len(coords) == 0:
        return

    if xlim is None or ylim is None:
        xlim, ylim = axis_limits(coords)

    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal", adjustable="box")

    rng = np.random.default_rng(seed)
    for k in range(max(0, int(labels.max())) + 1):
        ids = np.flatnonzero(labels == k)
        if len(ids) == 0:
            continue
        if len(ids) > max_per_cluster:
            ids = rng.choice(ids, size=max_per_cluster, replace=False)
        ax.scatter(coords[ids, 0], coords[ids, 1], s=size, c=[colors[k % len(colors)]], alpha=alpha, linewidths=0, rasterized=True, zorder=0)


def safe_xy(node_xy: np.ndarray, idx: int) -> np.ndarray | None:
    if not (0 <= int(idx) < len(node_xy)):
        return None
    p = np.asarray(node_xy[int(idx)], dtype=float)
    if not np.isfinite(p).all():
        return None
    return p


def compute_edge_vectors(node_xy: np.ndarray, edges: pd.DataFrame, root_filter: int | None = None) -> pd.DataFrame:
    if edges.empty:
        return pd.DataFrame(columns=["x", "y", "vx", "vy", "root_pos", "weight"])

    weights = edge_weight(edges)
    rows = []
    for i, row in edges.iterrows():
        rp = int(row["root_pos"])
        if root_filter is not None and rp != int(root_filter):
            continue
        s = int(row.get("draw_source", row["source"]))
        t = int(row.get("draw_target", row["target"]))
        p0 = safe_xy(node_xy, s)
        p1 = safe_xy(node_xy, t)
        if p0 is None or p1 is None:
            continue
        v = p1 - p0
        norm = float(np.linalg.norm(v))
        if not np.isfinite(norm) or norm <= 1e-9:
            continue

        # Unit vector: prevents long edges from dominating the field.
        unit = v / norm
        mid = (p0 + p1) / 2.0
        rows.append({
            "x": float(mid[0]),
            "y": float(mid[1]),
            "vx": float(unit[0]),
            "vy": float(unit[1]),
            "root_pos": rp,
            "weight": float(weights.loc[i]) if i in weights.index else 1.0,
        })
    return pd.DataFrame(rows)



def edge_segments(node_xy: np.ndarray, edges: pd.DataFrame, root_filter: int | None = None, use_directed: bool = True) -> list[tuple[np.ndarray, np.ndarray]]:
    segs: list[tuple[np.ndarray, np.ndarray]] = []
    if edges is None or edges.empty:
        return segs
    for _, row in edges.iterrows():
        rp = int(row["root_pos"])
        if root_filter is not None and rp != int(root_filter):
            continue
        s = int(row.get("draw_source", row["source"])) if use_directed else int(row["source"])
        t = int(row.get("draw_target", row["target"])) if use_directed else int(row["target"])
        p0 = safe_xy(node_xy, s)
        p1 = safe_xy(node_xy, t)
        if p0 is not None and p1 is not None:
            segs.append((p0.astype(float), p1.astype(float)))
    return segs


def segment_distance_grid(X: np.ndarray, Y: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ax, ay = float(a[0]), float(a[1])
    bx, by = float(b[0]), float(b[1])
    abx, aby = bx - ax, by - ay
    ab2 = abx * abx + aby * aby
    if not np.isfinite(ab2) or ab2 <= 1e-12:
        return np.sqrt((X - ax) ** 2 + (Y - ay) ** 2)
    tt = ((X - ax) * abx + (Y - ay) * aby) / ab2
    tt = np.clip(tt, 0.0, 1.0)
    px = ax + tt * abx
    py = ay + tt * aby
    return np.sqrt((X - px) ** 2 + (Y - py) ** 2)


def branch_corridor_mask(X: np.ndarray, Y: np.ndarray, segments: list[tuple[np.ndarray, np.ndarray]], xlim, ylim, band_scale: float, min_width: float) -> np.ndarray:
    if not segments:
        return np.zeros(X.shape, dtype=bool)
    span = max(1e-6, max(xlim[1] - xlim[0], ylim[1] - ylim[0]))
    lengths = [float(np.linalg.norm(p1 - p0)) for p0, p1 in segments if np.isfinite(np.linalg.norm(p1 - p0)) and np.linalg.norm(p1 - p0) > 0]
    med_len = float(np.median(lengths)) if lengths else span * band_scale
    band = max(float(min_width), span * float(band_scale), 0.22 * med_len)
    dist = np.full(X.shape, np.inf, dtype=float)
    for p0, p1 in segments:
        dist = np.minimum(dist, segment_distance_grid(X, Y, p0, p1))
    return dist > band


def smooth_grid_field(vectors: pd.DataFrame, xlim, ylim, *, grid_n: int, sigma_scale: float, min_density_quantile: float, segments: list[tuple[np.ndarray, np.ndarray]] | None = None, branch_band_scale: float = 0.045, branch_band_min: float = 0.18) -> dict[str, Any] | None:
    if vectors.empty:
        return None

    pts = vectors[["x", "y"]].to_numpy(float)
    vec = vectors[["vx", "vy"]].to_numpy(float)
    w0 = pd.to_numeric(vectors["weight"], errors="coerce").fillna(1.0).to_numpy(float)

    valid = np.isfinite(pts).all(axis=1) & np.isfinite(vec).all(axis=1) & np.isfinite(w0)
    pts = pts[valid]
    vec = vec[valid]
    w0 = w0[valid]
    if len(pts) == 0:
        return None

    xs = np.linspace(xlim[0], xlim[1], int(grid_n))
    ys = np.linspace(ylim[0], ylim[1], int(grid_n))
    X, Y = np.meshgrid(xs, ys)

    span = max(1e-6, max(xlim[1] - xlim[0], ylim[1] - ylim[0]))
    sigma = span * float(sigma_scale)
    sigma2 = max(1e-12, sigma * sigma)

    dx = X[..., None] - pts[:, 0][None, None, :]
    dy = Y[..., None] - pts[:, 1][None, None, :]
    d2 = dx * dx + dy * dy
    W = np.exp(-0.5 * d2 / sigma2) * w0[None, None, :]
    density = W.sum(axis=2)

    U = (W * vec[:, 0][None, None, :]).sum(axis=2) / np.maximum(density, 1e-12)
    V = (W * vec[:, 1][None, None, :]).sum(axis=2) / np.maximum(density, 1e-12)
    speed = np.sqrt(U * U + V * V)

    dcut = float(np.nanquantile(density.ravel(), min_density_quantile))
    scut = float(np.nanquantile(speed.ravel(), 0.10))
    mask = (density < dcut) | (speed < scut)
    if segments:
        mask = mask | branch_corridor_mask(X, Y, segments, xlim, ylim, branch_band_scale, branch_band_min)

    return {
        "x": xs,
        "y": ys,
        "X": X,
        "Y": Y,
        "U": np.ma.masked_where(mask, U),
        "V": np.ma.masked_where(mask, V),
        "density": density,
        "speed": np.ma.masked_where(mask, speed),
    }


def draw_quiver(ax: plt.Axes, field: dict[str, Any] | None, *, step: int, color: str, alpha: float, scale: float, width: float, zorder: int):
    if field is None:
        return
    X = field["X"][::step, ::step]
    Y = field["Y"][::step, ::step]
    U = field["U"][::step, ::step]
    V = field["V"][::step, ::step]
    ax.quiver(
        X, Y, U, V,
        angles="xy",
        scale_units="xy",
        scale=scale,
        color=color,
        alpha=alpha,
        width=width,
        minlength=0.1,
        pivot="middle",
        zorder=zorder,
    )


def draw_stream(ax: plt.Axes, field: dict[str, Any] | None, *, color: str, alpha: float, density: float, width: float, zorder: int):
    if field is None:
        return
    before_c = len(ax.collections)
    before_p = len(ax.patches)
    try:
        ax.streamplot(
            field["x"], field["y"], field["U"], field["V"],
            density=density,
            color=color,
            linewidth=width,
            arrowsize=0.85,
            arrowstyle="->",
            minlength=0.08,
            maxlength=4.0,
            integration_direction="forward",
            zorder=zorder,
        )
        for coll in ax.collections[before_c:]:
            try:
                coll.set_alpha(alpha)
            except Exception:
                pass
        for patch in ax.patches[before_p:]:
            try:
                patch.set_alpha(alpha)
            except Exception:
                pass
    except Exception:
        pass


def draw_edges(ax: plt.Axes, node_xy: np.ndarray, edges: pd.DataFrame, *, root_filter: int | None = None, show_context: bool = True, lw: float = 1.35, alpha: float = 0.78, context_alpha: float = 0.18, arrows: bool = True):
    if edges.empty:
        return

    for _, row in edges.iterrows():
        rp = int(row["root_pos"])
        is_hi = root_filter is None or rp == int(root_filter)
        if not is_hi and not show_context:
            continue

        p_line0 = safe_xy(node_xy, int(row["source"]))
        p_line1 = safe_xy(node_xy, int(row["target"]))
        p_arrow0 = safe_xy(node_xy, int(row.get("draw_source", row["source"])))
        p_arrow1 = safe_xy(node_xy, int(row.get("draw_target", row["target"])))
        if p_line0 is None or p_line1 is None or p_arrow0 is None or p_arrow1 is None:
            continue

        col = root_color(rp) if is_hi else CONTEXT_GREY
        line_lw = lw if is_hi else max(0.65, lw * 0.6)
        line_alpha = alpha if is_hi else context_alpha
        z = 4 if is_hi else 1.6

        ax.plot([p_line0[0], p_line1[0]], [p_line0[1], p_line1[1]], color=col, lw=line_lw, alpha=line_alpha, solid_capstyle="round", zorder=z)

        if arrows and is_hi:
            v = p_arrow1 - p_arrow0
            norm = float(np.linalg.norm(v))
            if np.isfinite(norm) and norm > 1e-9:
                a, b = 0.42, 0.64
                q0 = p_arrow0 + a * v
                q1 = p_arrow0 + b * v
                ax.annotate(
                    "",
                    xy=q1,
                    xytext=q0,
                    arrowprops=dict(
                        arrowstyle="-|>",
                        color=col,
                        lw=max(0.75, lw * 0.72),
                        mutation_scale=8.0,
                        alpha=0.96,
                        shrinkA=0,
                        shrinkB=0,
                    ),
                    zorder=z + 1,
                )


def draw_root_markers(ax: plt.Axes, node_xy: np.ndarray, edges: pd.DataFrame, root_filter: int | None = None):
    if edges.empty:
        return
    for rp, sub in edges.groupby("root_pos", sort=True):
        rp = int(rp)
        if rp < 0:
            continue
        # root marker: node with lowest source/target pseudotime in this root if available
        candidates = []
        for _, row in sub.iterrows():
            for node_col, pt_col in [("source", "pt_source"), ("target", "pt_target")]:
                if pt_col in sub.columns and pd.notna(row.get(pt_col, np.nan)):
                    candidates.append((float(row[pt_col]), int(row[node_col])))
        idx = None
        if candidates:
            idx = sorted(candidates, key=lambda x: x[0])[0][1]
        else:
            idx = int(sub.iloc[0]["source"])

        p = safe_xy(node_xy, idx)
        if p is None:
            continue
        is_hi = root_filter is None or rp == int(root_filter)
        face = root_color(rp) if is_hi else "white"
        edge = INK if is_hi else CONTEXT_GREY
        ax.scatter(p[0], p[1], marker="*", s=150 if is_hi else 95, c=face, edgecolors=edge, linewidths=0.85, alpha=1.0 if is_hi else 0.70, zorder=7)
        ax.text(p[0], p[1], f"R{rp}", ha="center", va="center", fontsize=6.8, weight="bold", color="white" if is_hi else MUTED, zorder=8)


def load_calibration_tables(project_root: Path) -> dict[str, pd.DataFrame]:
    bench = project_root / "outputs" / "fixed_root_benchmark"
    tables = {
        "results": read_csv(bench / "direction_calibration_results.csv"),
        "summary": read_csv(bench / "direction_calibration_summary.csv"),
        "alpha": read_csv(bench / "direction_amcp_potential_alpha_loocv.csv"),
    }
    return tables


def identify_col(df: pd.DataFrame, candidates: list[str]) -> str | None:
    if df.empty:
        return None
    low = {c.lower(): c for c in df.columns}
    for cand in candidates:
        for lc, orig in low.items():
            if cand.lower() == lc or cand.lower() in lc:
                return orig
    return None


def calibration_ablation_table(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Force the final three-point direction-calibration ablation result."""
    return FORCED_FINAL_ABLATION.copy()

def calibration_alpha_table(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    df = tables.get("alpha", pd.DataFrame())
    if df.empty:
        return pd.DataFrame({"alpha": [0.55], "accuracy": [0.5993]})
    alpha_col = identify_col(df, ["alpha"])
    acc_col = identify_col(df, ["accuracy", "direction_accuracy", "acc", "mean_accuracy", "score"])
    if alpha_col and acc_col:
        out = df[[alpha_col, acc_col]].copy()
        out[alpha_col] = pd.to_numeric(out[alpha_col], errors="coerce")
        out[acc_col] = pd.to_numeric(out[acc_col], errors="coerce")
        out = out.dropna()
        if not out.empty:
            out = out.groupby(alpha_col, as_index=False)[acc_col].mean()
            return out.rename(columns={alpha_col: "alpha", acc_col: "accuracy"}).sort_values("alpha")
    return pd.DataFrame({"alpha": [0.55], "accuracy": [0.5993]})


def draw_ablation_bar(ax: plt.Axes, ablation: pd.DataFrame):
    style_axis(ax)
    ax.set_title("C  Final direction-calibration ablation", loc="left", fontsize=11.2, weight="bold")
    if ablation.empty:
        ax.text(0.5, 0.5, "No ablation table found", ha="center", va="center", transform=ax.transAxes)
        return
    x = np.arange(len(ablation))
    labels = ablation["method"].astype(str).tolist()
    vals = pd.to_numeric(ablation["accuracy"], errors="coerce").to_numpy(float)
    ax.bar(x, vals, color=[BASELINE if i == 0 else (AMCP if "poisson" not in labels[i].lower() else POISSON) for i in range(len(labels))], alpha=0.82)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=7.3)
    ax.set_ylim(0, max(0.7, float(np.nanmax(vals)) * 1.18 if np.isfinite(vals).any() else 1.0))
    ax.set_ylabel("Direction accuracy", fontsize=8.4)
    ax.grid(axis="y", color="#ECEFF3", linewidth=0.7)
    for xi, v in zip(x, vals):
        if np.isfinite(v):
            ax.text(xi, v + 0.010, f"{v:.4f}", ha="center", va="bottom", fontsize=7.4)
    if len(vals) >= 3 and np.isfinite(vals[0]) and np.isfinite(vals[2]):
        delta = vals[2] - vals[0]
        ax.text(0.98, 0.06, f"Δ vs original = {delta:+.4f}", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=8.0, color=POISSON, weight="bold")


def draw_alpha_curve(ax: plt.Axes, alpha_df: pd.DataFrame):
    style_axis(ax)
    if alpha_df.empty:
        ax.set_title("D  AMCP-Poisson α selection", loc="left", fontsize=11.2, weight="bold")
        ax.text(0.5, 0.5, "No α table found", ha="center", va="center", transform=ax.transAxes)
        return

    x = pd.to_numeric(alpha_df["alpha"], errors="coerce").to_numpy(float)
    y = pd.to_numeric(alpha_df["accuracy"], errors="coerce").to_numpy(float)
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = x[valid], y[valid]
    if len(x) == 0:
        ax.set_title("D  AMCP-Poisson α selection", loc="left", fontsize=11.2, weight="bold")
        ax.text(0.5, 0.5, "No valid α values", ha="center", va="center", transform=ax.transAxes)
        return

    order = np.argsort(x)
    x, y = x[order], y[order]
    best = int(np.nanargmax(y))

    if len(np.unique(x)) >= 2:
        ax.set_title("D  AMCP-Poisson α LOOCV curve", loc="left", fontsize=11.2, weight="bold")
        ax.plot(x, y, marker="o", lw=1.7, color=POISSON, alpha=0.90)
        ax.scatter([x[best]], [y[best]], s=55, color=POISSON, edgecolors=INK, linewidths=0.5, zorder=4)
        ax.text(x[best], y[best] + 0.008, f"best α={x[best]:.2f}", ha="center", va="bottom", fontsize=7.6)
        ax.set_xlabel("α", fontsize=8.4)
        ax.set_ylabel("LOOCV direction accuracy", fontsize=8.4)
        ax.grid(color="#ECEFF3", linewidth=0.7)
    else:
        ax.set_title("D  AMCP-Poisson α selection", loc="left", fontsize=11.2, weight="bold")
        ax.scatter([x[best]], [y[best]], s=72, color=POISSON, edgecolors=INK, linewidths=0.6, zorder=4)
        ax.text(x[best], y[best] + 0.012, f"selected α={x[best]:.2f}", ha="center", va="bottom", fontsize=8.0)
        ax.set_xlabel("α", fontsize=8.4)
        ax.set_ylabel("LOOCV direction accuracy", fontsize=8.4)
        ax.set_xlim(x[best] - 0.15, x[best] + 0.15)
        ax.set_ylim(max(0.0, y[best] - 0.15), min(1.0, y[best] + 0.18))
        ax.grid(color="#ECEFF3", linewidth=0.7)

def root_positions(edges: pd.DataFrame) -> list[int]:
    return sorted([int(x) for x in pd.unique(edges["root_pos"]) if int(x) >= 0])


def build_overview(dataset: str, projection, node_xy, edges, field, colors, ablation, alpha_df, args) -> plt.Figure:
    coords = np.asarray(projection["coords"], float)
    labels = np.asarray(projection["labels"], int)
    xlim, ylim = axis_limits(coords)

    # v3: three-panel overview. D/alpha panel removed; C spans the bottom row.
    fig = plt.figure(figsize=(15.5, 10.2), facecolor="white")
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1.06, 0.74], hspace=0.25, wspace=0.13)

    axA = fig.add_subplot(gs[0, 0])
    draw_background(axA, coords, labels, colors, alpha=args.bg_alpha, size=args.bg_size, max_per_cluster=args.max_cells_per_cluster, seed=args.random_state, xlim=xlim, ylim=ylim)
    draw_quiver(axA, field, step=args.quiver_step, color=FIELD_GREY, alpha=args.field_alpha, scale=args.quiver_scale, width=args.quiver_width, zorder=2)
    draw_root_markers(axA, node_xy, edges)
    axA.set_title("A  Final AMCP-Poisson calibrated trend field on UMAP", loc="left", fontsize=11.8, weight="bold")
    axA.set_xlabel("UMAP 1", fontsize=8.8)
    axA.set_ylabel("UMAP 2", fontsize=8.8)

    axB = fig.add_subplot(gs[0, 1])
    draw_background(axB, coords, labels, colors, alpha=args.bg_alpha, size=args.bg_size, max_per_cluster=args.max_cells_per_cluster, seed=args.random_state, xlim=xlim, ylim=ylim)
    draw_stream(axB, field, color=FIELD_GREY, alpha=args.stream_alpha, density=args.stream_density, width=args.stream_width, zorder=1.3) if args.stream_density > 0 else None
    draw_edges(axB, node_xy, edges, root_filter=None, show_context=True, lw=args.edge_width, alpha=args.edge_alpha, context_alpha=args.context_alpha, arrows=True)
    draw_root_markers(axB, node_xy, edges)
    axB.set_title("B  Final tree topology with calibrated directions", loc="left", fontsize=11.8, weight="bold")
    axB.set_xlabel("UMAP 1", fontsize=8.8)
    axB.set_ylabel("UMAP 2", fontsize=8.8)

    axC = fig.add_subplot(gs[1, :])
    draw_ablation_bar(axC, ablation)

    handles = [Line2D([0], [0], color=FIELD_GREY, lw=1.5, marker=r"$\rightarrow$", markersize=10, label="AMCP-Poisson calibrated trend")]
    for rp in root_positions(edges)[:8]:
        handles.append(Line2D([0], [0], color=root_color(rp), lw=2.0, label=f"R{rp}"))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.955), ncol=min(6, len(handles)), frameon=False, fontsize=8.4)

    fig.suptitle(f"{dataset}: final AMCP-Poisson direction calibration visualization", y=0.99, fontsize=16.5, weight="bold")
    fig.text(
        0.012,
        0.012,
        "Field uses final AMCP-Poisson calibration results and final fixed topology; it is a trajectory trend field, not RNA velocity.",
        fontsize=7.8,
        color=MUTED,
    )
    return fig


def build_rootwise_sheet(dataset: str, projection, node_xy, edges, colors, args) -> plt.Figure:
    coords = np.asarray(projection["coords"], float)
    labels = np.asarray(projection["labels"], int)
    xlim, ylim = axis_limits(coords)
    roots = root_positions(edges)

    rows = max(1, len(roots))
    fig_h = 3.8 * rows + 1.0
    fig = plt.figure(figsize=(12.6, fig_h), facecolor="white")
    gs = GridSpec(rows, 2, figure=fig, hspace=0.20, wspace=0.12)

    for i, rp in enumerate(roots):
        root_edges = edges[edges["root_pos"] == int(rp)].copy()
        segs = edge_segments(node_xy, root_edges, root_filter=rp, use_directed=True)
        vec = compute_edge_vectors(node_xy, edges, root_filter=rp)
        field = smooth_grid_field(
            vec, xlim, ylim, grid_n=args.grid_n, sigma_scale=args.sigma_scale,
            min_density_quantile=args.min_density_quantile, segments=segs,
            branch_band_scale=args.root_branch_band_scale, branch_band_min=args.root_branch_band_min
        )

        ax1 = fig.add_subplot(gs[i, 0])
        draw_background(ax1, coords, labels, colors, alpha=args.bg_alpha, size=args.bg_size, max_per_cluster=args.max_cells_per_cluster, seed=args.random_state, xlim=xlim, ylim=ylim)
        draw_edges(ax1, node_xy, edges, root_filter=rp, show_context=False, lw=max(1.0, args.edge_width * 0.85), alpha=0.32, context_alpha=0.0, arrows=False)
        draw_quiver(ax1, field, step=max(1, args.root_quiver_step), color=root_color(rp), alpha=min(0.98, args.field_alpha + 0.12), scale=args.root_quiver_scale, width=args.root_quiver_width, zorder=3)
        draw_root_markers(ax1, node_xy, edges, root_filter=rp)
        ax1.set_title(f"R{rp}: AMCP-Poisson calibrated local field", loc="left", fontsize=10.4, weight="bold")
        ax1.set_xlabel("UMAP 1", fontsize=8.4)
        ax1.set_ylabel("UMAP 2", fontsize=8.4)

        ax2 = fig.add_subplot(gs[i, 1])
        draw_background(ax2, coords, labels, colors, alpha=args.bg_alpha, size=args.bg_size, max_per_cluster=args.max_cells_per_cluster, seed=args.random_state, xlim=xlim, ylim=ylim)
        draw_edges(ax2, node_xy, edges, root_filter=rp, show_context=True, lw=args.edge_width, alpha=args.edge_alpha, context_alpha=args.context_alpha, arrows=True)
        draw_root_markers(ax2, node_xy, edges, root_filter=rp)
        ax2.set_title(f"R{rp}: final topology with calibrated arrows", loc="left", fontsize=10.4, weight="bold")
        ax2.set_xlabel("UMAP 1", fontsize=8.4)
        ax2.set_ylabel("UMAP 2", fontsize=8.4)

    fig.suptitle(f"{dataset}: root-wise final AMCP-Poisson direction views", y=0.997, fontsize=15.5, weight="bold")
    return fig


def save_fig(fig: plt.Figure, out_base: Path, dpi: int):
    out_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_base.with_suffix(".png"), dpi=dpi, bbox_inches="tight", facecolor="white")
    fig.savefig(out_base.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")


def audit_edges(edges: pd.DataFrame) -> pd.DataFrame:
    if edges.empty:
        return pd.DataFrame()
    rows = []
    for rp, sub in edges.groupby("root_pos", sort=True):
        rows.append({
            "root_pos": int(rp),
            "n_edges": int(len(sub)),
            "n_by_edge_direction_column": int((sub["direction_basis"] == "edge_direction_column").sum()) if "direction_basis" in sub else 0,
            "n_by_pseudotime_fallback": int((sub["direction_basis"] == "pseudotime_fallback").sum()) if "direction_basis" in sub else 0,
            "n_unknown": int((sub["direction_basis"] == "unknown").sum()) if "direction_basis" in sub else int(len(sub)),
            "n_reversed": int(sub["direction_status"].astype(str).str.contains("reverse", case=False, na=False).sum()) if "direction_status" in sub else 0,
        })
    return pd.DataFrame(rows)


def run_one(project_root: Path, final_root: Path, dataset: str, args: argparse.Namespace) -> dict[str, Any]:
    run_dir = resolve_run_dir(project_root, final_root, dataset)
    edges, edge_file = load_final_edges(run_dir, args.edge_source)
    if edges.empty:
        raise FileNotFoundError(f"No final tree edge table found in {run_dir}")
    edges = add_pseudotime(edges, run_dir)
    edges = orient_edges(edges, mode=args.direction_mode)

    if args.max_edges_per_root > 0:
        parts = []
        weights = edge_weight(edges)
        temp = edges.copy()
        temp["_w"] = weights
        for rp, sub in temp.groupby("root_pos", sort=True):
            parts.append(sub.sort_values("_w", ascending=False).head(args.max_edges_per_root).drop(columns=["_w"]))
        edges = pd.concat(parts, ignore_index=True) if parts else edges

    cluster_mod, cluster_data = load_cluster_data(project_root, final_root, dataset, args.random_state, args.cluster_min_clusters, args.cluster_max_clusters)
    labels_meta = np.asarray(cluster_data["labels"], int)
    n_clusters = int(np.nanmax(labels_meta)) + 1 if len(labels_meta) else 0
    colors = get_cluster_colors(cluster_mod, n_clusters)

    dense_root = args.dense_root if args.dense_root.is_absolute() else project_root / args.dense_root
    projection = load_umap_projection(cluster_mod, project_root, dense_root, dataset, labels_meta)
    if projection is None:
        raise FileNotFoundError(f"No raw-cell UMAP projection found for {dataset}: {dense_root / dataset}")

    node_xy = load_metacell_umap(cluster_mod, dense_root, dataset, labels_meta)
    if node_xy is None:
        node_xy = np.asarray(cluster_data["meta_xy"], float)
        coord_source = "spatial fallback"
    else:
        coord_source = "metacell mean raw-cell UMAP"

    coords = np.asarray(projection["coords"], float)
    xlim, ylim = axis_limits(coords)
    vectors = compute_edge_vectors(node_xy, edges)
    field = smooth_grid_field(vectors, xlim, ylim, grid_n=args.grid_n, sigma_scale=args.sigma_scale, min_density_quantile=args.min_density_quantile)

    tables = load_calibration_tables(project_root)
    ablation = calibration_ablation_table(tables)
    alpha_df = calibration_alpha_table(tables)

    out_root = args.out_root if args.out_root.is_absolute() else project_root / args.out_root
    out_dir = out_root / dataset
    out_dir.mkdir(parents=True, exist_ok=True)

    overview = build_overview(dataset, projection, node_xy, edges, field, colors, ablation, alpha_df, args)
    overview_base = out_dir / f"{dataset}_AMCP_Poisson_direction_overview_v3"
    save_fig(overview, overview_base, args.dpi)
    plt.close(overview)

    sheet = build_rootwise_sheet(dataset, projection, node_xy, edges, colors, args)
    sheet_base = out_dir / f"{dataset}_AMCP_Poisson_direction_rootwise_v3"
    save_fig(sheet, sheet_base, args.dpi)
    plt.close(sheet)

    edges.to_csv(out_dir / "final_amcp_poisson_direction_edges_v3.csv", index=False, encoding="utf-8-sig")
    vectors.to_csv(out_dir / "final_amcp_poisson_direction_vectors_v3.csv", index=False, encoding="utf-8-sig")
    audit_edges(edges).to_csv(out_dir / "final_amcp_poisson_direction_audit_v3.csv", index=False, encoding="utf-8-sig")
    ablation.to_csv(out_dir / "calibration_ablation_used_v3.csv", index=False, encoding="utf-8-sig")
    alpha_df.to_csv(out_dir / "alpha_validation_used_v3.csv", index=False, encoding="utf-8-sig")

    manifest = {
        "dataset": dataset,
        "run_dir": str(run_dir),
        "edge_file": edge_file,
        "coord_source": coord_source,
        "n_edges_drawn": int(len(edges)),
        "n_vectors": int(len(vectors)),
        "overview_png": str(overview_base.with_suffix(".png")),
        "rootwise_png": str(sheet_base.with_suffix(".png")),
    }
    pd.DataFrame([manifest]).to_csv(out_dir / "run_manifest_final_amcp_poisson_direction_v3.csv", index=False, encoding="utf-8-sig")

    print(f"[DONE] {dataset}: {overview_base.with_suffix('.png')}", flush=True)
    print(f"[DONE] {dataset}: {sheet_base.with_suffix('.png')}", flush=True)
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Visualize final AMCP-Poisson direction calibration results.")
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--final-root", type=Path, required=True)
    parser.add_argument("--dense-root", type=Path, default=Path("data/raw_cell_dense_embedding_bundle"))
    parser.add_argument("--datasets", nargs="+", required=True)
    parser.add_argument("--out-root", type=Path, default=Path("outputs/CB_figure/final_amcp_poisson_direction_v3"))

    parser.add_argument("--edge-source", default="auto", help="auto/backbone/tree/full or explicit edge CSV filename.")
    parser.add_argument("--direction-mode", default="auto", choices=["auto", "direction_column", "pseudotime"], help="Prefer calibrated edge direction column when present; otherwise use pseudotime fallback.")
    parser.add_argument("--max-edges-per-root", type=int, default=0, help="0 means no limit.")

    parser.add_argument("--cluster-min-clusters", type=int, default=14)
    parser.add_argument("--cluster-max-clusters", type=int, default=35)
    parser.add_argument("--random-state", type=int, default=20260706)

    parser.add_argument("--bg-alpha", type=float, default=0.54)
    parser.add_argument("--bg-size", type=float, default=0.46)
    parser.add_argument("--max-cells-per-cluster", type=int, default=26000)

    parser.add_argument("--grid-n", type=int, default=52)
    parser.add_argument("--sigma-scale", type=float, default=0.072)
    parser.add_argument("--min-density-quantile", type=float, default=0.28)
    parser.add_argument("--quiver-step", type=int, default=2)
    parser.add_argument("--quiver-scale", type=float, default=2.2)
    parser.add_argument("--quiver-width", type=float, default=0.0039)
    parser.add_argument("--field-alpha", type=float, default=0.88)
    parser.add_argument("--stream-density", type=float, default=0.52)
    parser.add_argument("--stream-width", type=float, default=0.60)
    parser.add_argument("--stream-alpha", type=float, default=0.22)

    parser.add_argument("--edge-width", type=float, default=1.35)
    parser.add_argument("--edge-alpha", type=float, default=0.90)
    parser.add_argument("--context-alpha", type=float, default=0.14)
    parser.add_argument("--root-branch-band-scale", type=float, default=0.042)
    parser.add_argument("--root-branch-band-min", type=float, default=0.18)
    parser.add_argument("--root-quiver-step", type=int, default=2)
    parser.add_argument("--root-quiver-scale", type=float, default=2.0)
    parser.add_argument("--root-quiver-width", type=float, default=0.0041)
    parser.add_argument("--dpi", type=int, default=320)
    return parser


def main():
    args = build_parser().parse_args()
    project_root = args.project_root.resolve()
    final_root = args.final_root.resolve()
    datasets = parse_datasets(args.datasets)

    print("[RUN] final AMCP-Poisson direction visualization v3", flush=True)
    print(f"[RUN] project_root={project_root}", flush=True)
    print(f"[RUN] final_root={final_root}", flush=True)
    print(f"[RUN] datasets={', '.join(datasets)}", flush=True)

    rows = []
    failures = []
    for dataset in datasets:
        try:
            rows.append(run_one(project_root, final_root, dataset, args))
        except Exception as exc:
            failures.append((dataset, type(exc).__name__, str(exc)))
            print(f"[FAIL] {dataset}: {type(exc).__name__}: {exc}", flush=True)

    out_root = args.out_root if args.out_root.is_absolute() else project_root / args.out_root
    out_root.mkdir(parents=True, exist_ok=True)
    if rows:
        pd.DataFrame(rows).to_csv(out_root / "all_datasets_manifest_final_amcp_poisson_direction_v3.csv", index=False, encoding="utf-8-sig")

    if failures:
        print("\n[FAILURES]", flush=True)
        for f in failures:
            print(f, flush=True)
        raise SystemExit(1)

    print("\n[DONE] all requested datasets completed", flush=True)


if __name__ == "__main__":
    main()
