#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Soft-assignment visualization (v3) for CASCAT-MR-CMI-E-Gate.

Design goals
------------
1. Reuse the same cluster UMAP background used by the accepted cluster figures.
2. Show soft assignment explicitly rather than collapsing everything to hard labels.
3. Provide a publication-style overview plus per-root panels.
4. Work on one dataset or all datasets in one command.

Main outputs per dataset
------------------------
- soft_assignment_overview_v3.png / .pdf
- per_root_membership_maps_v3.png / .pdf
- soft_membership_heatmap_v3.png / .pdf
- root_primary_assignment_summary_v3.csv
- soft_assignment_visualization_manifest_v3.csv

Recommended usage
-----------------
python algorithms\\make_soft_assignment_visualization_v3.py ^
  --project-root D:\\桌面\\BASE_CASCAT ^
  --final-root D:\\桌面\\BASE_CASCAT\\outputs\\outputs ^
  --datasets GSE

python algorithms\\make_soft_assignment_visualization_v3.py ^
  --project-root D:\\桌面\\BASE_CASCAT ^
  --final-root D:\\桌面\\BASE_CASCAT\\outputs\\outputs ^
  --datasets all
"""
from __future__ import annotations

import argparse
import importlib
import math
import sys
import traceback
from pathlib import Path
from types import ModuleType
from typing import Any

import anndata as ad
import matplotlib.pyplot as plt

# --- PAPER_FONT_STYLE_PATCH ---
plt.rcParams.update(
    {
        "font.family": "Arial",
        "font.size": 8.0,
        "axes.titlesize": 9.4,
        "axes.titleweight": "semibold",
        "axes.labelsize": 7.0,
        "xtick.labelsize": 6.0,
        "ytick.labelsize": 6.0,
        "legend.fontsize": 6.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    }
)
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D


DISPLAY_NAMES = {
    "GSE": "GSE",
    "GSE193460": "GSE193460",
    "GSE245582": "GSE245582",
    "xenium_breast": "Xenium Breast",
    "xenium_lung": "Xenium Lung",
    "xenium_melanoma": "Xenium Melanoma",
    "xenium_pancreatic": "Xenium Pancreatic",
}
DEFAULT_DATASETS = list(DISPLAY_NAMES.keys())

INK = "#1A1D21"
MUTED = "#5E6670"
LIGHT_BORDER = "#D6DADF"

ROOT_COLORS = [
    "#D1495B",  # muted red
    "#2E5EAA",  # muted blue
    "#3E8E68",  # muted green
    "#8A5FA2",  # muted purple
    "#D9843B",  # muted orange
    "#3C8FA8",  # teal
    "#C06C84",  # rose
    "#6C757D",  # gray
]


def root_color(k: int) -> str:
    return ROOT_COLORS[int(k) % len(ROOT_COLORS)]


def soft_cmap() -> LinearSegmentedColormap:
    return LinearSegmentedColormap.from_list(
        "softassign_blues",
        ["#F7FBFF", "#D7EAF8", "#A9D0F2", "#6EA8DC", "#2E6FB1", "#123E73"],
    )


def entropy_cmap() -> LinearSegmentedColormap:
    return LinearSegmentedColormap.from_list(
        "softassign_entropy",
        ["#F7F7F7", "#EDE4C9", "#D7B56D", "#B76E3C", "#7F3B08"],
    )


def final_root_dir(root: Path) -> Path:
    candidates = [
        root,
        root / "outputs" / "final_all7_metacell_trees_20260628",
        root / "outputs" / "outputs",
        root / "final_all7_metacell_trees_20260628",
    ]
    for cand in candidates:
        if (cand / "metacell_inputs").is_dir() and ((cand / "trees_v6_cmi_e").is_dir() or (cand / "trees").is_dir()):
            return cand
    raise FileNotFoundError("No final tree root found. Tried: " + ", ".join(str(x) for x in candidates))


def run_dir_path(root: Path, dataset: str) -> Path:
    base = final_root_dir(root)
    primary = base / "trees_v6_cmi_e" / f"{dataset}_metacell"
    fallback = base / "trees" / f"{dataset}_metacell"
    if primary.is_dir():
        return primary
    if fallback.is_dir():
        return fallback
    raise FileNotFoundError(f"No run directory found for {dataset}")


def metacell_input_path(root: Path, dataset: str) -> Path:
    return final_root_dir(root) / "metacell_inputs" / f"{dataset}_metacell.h5ad"


def setup_project_imports(project_root: Path) -> None:
    algorithms = project_root / "algorithms"
    if str(algorithms) not in sys.path:
        sys.path.insert(0, str(algorithms))
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))


def load_cluster_modules(project_root: Path) -> tuple[ModuleType, ModuleType]:
    setup_project_imports(project_root)
    latent_mod = importlib.import_module("make_spatial_latent_case_series")
    cluster_mod = importlib.import_module("run_all_cb_cluster_umap_and_visualization_all7_auto_k_detailed_v2")
    return latent_mod, cluster_mod


def parse_dataset_arg(values: list[str]) -> list[str]:
    tokens: list[str] = []
    for value in values:
        if value.lower() == "all":
            return DEFAULT_DATASETS.copy()
        for part in str(value).split(","):
            part = part.strip()
            if part:
                tokens.append(part)
    out: list[str] = []
    for x in tokens:
        if x not in out:
            out.append(x)
    return out


def read_csv_if_exists(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.is_file() else pd.DataFrame()


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def compute_entropy(A: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    K = A.shape[1]
    if K <= 1:
        return np.zeros(A.shape[0], dtype=float)
    H = -np.sum(A * np.log(A + eps), axis=1)
    return H / max(math.log(K), eps)


def build_wide_soft_membership(soft: pd.DataFrame, n_nodes: int) -> tuple[np.ndarray, pd.DataFrame]:
    need = {"node_id", "node_name", "root_pos", "A_ik"}
    if not need.issubset(soft.columns):
        raise ValueError(f"soft_membership.csv missing columns: {sorted(need - set(soft.columns))}")
    tmp = soft.copy()
    tmp["node_id"] = pd.to_numeric(tmp["node_id"], errors="coerce").astype("Int64")
    tmp["root_pos"] = pd.to_numeric(tmp["root_pos"], errors="coerce").astype("Int64")
    tmp["A_ik"] = pd.to_numeric(tmp["A_ik"], errors="coerce")
    tmp = tmp.dropna(subset=["node_id", "root_pos", "A_ik"]).copy()
    tmp["node_id"] = tmp["node_id"].astype(int)
    tmp["root_pos"] = tmp["root_pos"].astype(int)

    root_positions = sorted(tmp["root_pos"].unique().tolist())
    node_meta = (
        tmp[["node_id", "node_name"]]
        .drop_duplicates("node_id")
        .set_index("node_id")
        .reindex(range(n_nodes))
        .reset_index()
        .rename(columns={"index": "node_id"})
    )
    wide = (
        tmp.pivot_table(index="node_id", columns="root_pos", values="A_ik", aggfunc="first")
        .reindex(index=range(n_nodes), columns=root_positions)
        .fillna(0.0)
    )
    A = wide.to_numpy(float)
    row_sum = A.sum(axis=1, keepdims=True)
    valid = row_sum[:, 0] > 0
    A[valid] = A[valid] / row_sum[valid]
    return A, node_meta


def compute_diag_from_A(
    A: np.ndarray,
    node_meta: pd.DataFrame,
    roots_meta: pd.DataFrame,
    theta_A: float,
) -> pd.DataFrame:
    """Compute node-level soft-assignment diagnostics from the membership matrix.

    Important: columns of ``A`` follow sorted root positions, which are not
    guaranteed to be contiguous integers starting at zero. Therefore the
    arg-sort column indices must be mapped back to the actual ``root_pos``
    values before diagnostics are written.
    """
    n, k_count = A.shape
    root_positions = (
        roots_meta["root_pos"].astype(int).sort_values().to_numpy()
        if not roots_meta.empty and "root_pos" in roots_meta.columns
        else np.arange(k_count, dtype=int)
    )
    if len(root_positions) != k_count:
        root_positions = np.arange(k_count, dtype=int)

    order = np.argsort(-A, axis=1)
    primary_col = order[:, 0]
    secondary_col = order[:, 1] if k_count > 1 else order[:, 0]
    primary = root_positions[primary_col]
    secondary = root_positions[secondary_col]
    primary_val = A[np.arange(n), primary_col]
    secondary_val = A[np.arange(n), secondary_col] if k_count > 1 else np.zeros(n)
    margin = primary_val - secondary_val
    shared_score = secondary_val / (primary_val + 1e-12)
    entropy_norm = compute_entropy(A)
    significant = A > float(theta_A)
    n_sig = significant.sum(axis=1)
    root_lookup = roots_meta.set_index("root_pos") if not roots_meta.empty and "root_pos" in roots_meta.columns else pd.DataFrame()

    rows: list[dict[str, Any]] = []
    for i in range(n):
        if n_sig[i] >= 2 and entropy_norm[i] >= 0.70:
            label = "high_entropy_multi_root"
        elif n_sig[i] >= 2:
            label = "multi_root_shared"
        elif shared_score[i] >= 0.70:
            label = "soft_boundary"
        elif margin[i] <= 0.20:
            label = "ambiguous_primary"
        else:
            label = "root_specific"

        p = int(primary[i])
        s = int(secondary[i])
        p_root = root_lookup.loc[p] if p in root_lookup.index else None
        s_root = root_lookup.loc[s] if s in root_lookup.index else None
        rows.append(
            {
                "node_id": int(i),
                "node_name": str(node_meta.loc[i, "node_name"]) if i < len(node_meta) else str(i),
                "primary_root": p,
                "primary_root_name": str(p_root.get("root_id", f"R{p}")) if p_root is not None else f"R{p}",
                "primary_membership": float(primary_val[i]),
                "secondary_root": s,
                "secondary_root_name": str(s_root.get("root_id", f"R{s}")) if s_root is not None else f"R{s}",
                "secondary_membership": float(secondary_val[i]),
                "membership_margin": float(margin[i]),
                "root_entropy_norm": float(entropy_norm[i]),
                "shared_score": float(shared_score[i]),
                "n_significant_roots": int(n_sig[i]),
                "is_multi_root": bool(n_sig[i] >= 2),
                "multi_root_label": label,
            }
        )
    return pd.DataFrame(rows)



def load_roots_meta(run_dir: Path, soft: pd.DataFrame) -> pd.DataFrame:
    roots = read_csv_if_exists(run_dir / "resolved_roots.csv")
    if roots.empty and {"root_pos", "root_id", "root_index"}.issubset(soft.columns):
        roots = soft[["root_pos", "root_id", "root_index"]].drop_duplicates("root_pos").sort_values("root_pos").copy()
    if not roots.empty:
        if "root_pos" not in roots.columns:
            roots["root_pos"] = np.arange(len(roots), dtype=int)
        if "root_id" not in roots.columns:
            for col in ["root_name", "resolved_obs_name", "node_name", "metacell_name"]:
                if col in roots.columns:
                    roots["root_id"] = roots[col].astype(str)
                    break
        if "root_index" not in roots.columns:
            for col in ["node_id", "obs_index", "root_obs_index"]:
                if col in roots.columns:
                    roots["root_index"] = pd.to_numeric(roots[col], errors="coerce")
                    break
    keep = [c for c in ["root_pos", "root_id", "root_index"] if c in roots.columns]
    if not keep:
        return pd.DataFrame(columns=["root_pos", "root_id", "root_index"])
    roots = roots[keep].drop_duplicates("root_pos").sort_values("root_pos").copy()
    roots["root_pos"] = pd.to_numeric(roots["root_pos"], errors="coerce").astype(int)
    if "root_index" in roots.columns:
        roots["root_index"] = pd.to_numeric(roots["root_index"], errors="coerce")
    else:
        roots["root_index"] = np.nan
    if "root_id" not in roots.columns:
        roots["root_id"] = roots["root_pos"].map(lambda x: f"R{x}")
    return roots.reset_index(drop=True)


def load_umap_background_and_meta(
    project_root: Path,
    dataset: str,
    cluster_labels: np.ndarray,
    cluster_mod: ModuleType,
    dense_root_arg: str,
) -> tuple[dict[str, Any] | None, np.ndarray | None]:
    dense_root = Path(dense_root_arg)
    projection = cluster_mod.load_umap_projection_for_dataset(project_root, dense_root, dataset, cluster_labels)

    meta_coords = None
    if projection is not None and "source" in projection:
        source = Path(projection["source"])
        frame = pd.read_csv(source, usecols=lambda c: c in {"metacell", "umap_1", "umap_2"})
        n_meta = len(cluster_labels)
        meta_index = cluster_mod.normalize_metacell_indices(frame["metacell"], n_meta)
        coords = frame[["umap_1", "umap_2"]].apply(pd.to_numeric, errors="coerce").to_numpy(float)
        valid = (meta_index >= 0) & (meta_index < n_meta) & np.isfinite(coords).all(axis=1)
        temp = pd.DataFrame(
            {
                "meta_index": meta_index[valid],
                "umap_1": coords[valid, 0],
                "umap_2": coords[valid, 1],
            }
        )
        meta_coords = (
            temp.groupby("meta_index", as_index=True)[["umap_1", "umap_2"]]
            .mean()
            .reindex(range(n_meta))
            .to_numpy(float)
        )
    return projection, meta_coords


def load_fast_dense_background_and_meta(project_root: Path, dataset: str, dense_root_arg: str, n_nodes: int) -> tuple[dict[str, Any] | None, np.ndarray | None, list[str]]:
    path = project_root / dense_root_arg / dataset / "raw_cell_dense_coordinates.csv.gz"
    if not path.is_file():
        return None, None, []
    frame = pd.read_csv(path, usecols=lambda c: c in {"metacell", "umap_1", "umap_2", "cell_type"})
    coords = frame[["umap_1", "umap_2"]].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    labels_raw = frame["cell_type"].astype(str).fillna("Background") if "cell_type" in frame.columns else pd.Series(["Background"] * len(frame))
    codes, uniques = pd.factorize(labels_raw, sort=True)
    cmap = plt.get_cmap("tab20")
    colors = [cmap(i % 20) for i in range(max(1, len(uniques)))]
    projection = {"coords": coords, "labels": codes.astype(int), "source": str(path), "_cluster_colors": colors}

    meta_index = frame["metacell"].astype(str).str.extract(r"(\d+)")[0]
    meta_index = pd.to_numeric(meta_index, errors="coerce")
    valid = meta_index.notna() & np.isfinite(coords).all(axis=1)
    temp = pd.DataFrame(
        {
            "meta_index": meta_index[valid].astype(int).to_numpy(),
            "umap_1": coords[valid.to_numpy(), 0],
            "umap_2": coords[valid.to_numpy(), 1],
        }
    )
    meta_coords = (
        temp.groupby("meta_index", as_index=True)[["umap_1", "umap_2"]]
        .mean()
        .reindex(range(n_nodes))
        .to_numpy(float)
    )
    return projection, meta_coords, colors


def draw_cluster_background(ax: plt.Axes, projection: dict[str, Any] | None, cluster_colors: list[str], alpha: float = 0.28) -> None:
    ax.set_facecolor("white")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color(LIGHT_BORDER)
        spine.set_linewidth(0.75)

    if projection is None:
        ax.text(0.5, 0.5, "No UMAP background found", ha="center", va="center", transform=ax.transAxes, fontsize=8, color=MUTED)
        return

    coords = np.asarray(projection["coords"], dtype=float)
    labels = np.asarray(projection["labels"], dtype=int)
    valid = np.isfinite(coords).all(axis=1) & (labels >= 0) & (labels < len(cluster_colors))
    coords = coords[valid]
    labels = labels[valid]
    if len(coords) == 0:
        return

    x = coords[:, 0]
    y = coords[:, 1]
    dx = np.nanpercentile(x, 98) - np.nanpercentile(x, 2)
    dy = np.nanpercentile(y, 98) - np.nanpercentile(y, 2)
    ax.set_xlim(np.nanpercentile(x, 2) - 0.08 * dx, np.nanpercentile(x, 98) + 0.08 * dx)
    ax.set_ylim(np.nanpercentile(y, 2) - 0.08 * dy, np.nanpercentile(y, 98) + 0.08 * dy)
    ax.set_aspect("equal", adjustable="box")

    rng = np.random.default_rng(20260706)
    max_per_cluster = 6500
    for cluster in range(len(cluster_colors)):
        idx = np.flatnonzero(labels == cluster)
        if len(idx) > max_per_cluster:
            idx = rng.choice(idx, size=max_per_cluster, replace=False)
        if len(idx) == 0:
            continue
        ax.scatter(
            coords[idx, 0],
            coords[idx, 1],
            s=0.18,
            c=cluster_colors[cluster],
            alpha=alpha,
            linewidths=0,
            rasterized=True,
            zorder=0,
        )


def draw_roots(ax: plt.Axes, meta_coords: np.ndarray | None, roots_meta: pd.DataFrame) -> None:
    if meta_coords is None or roots_meta.empty or "root_index" not in roots_meta.columns:
        return
    for _, row in roots_meta.iterrows():
        idx = int(row["root_index"]) if pd.notna(row["root_index"]) else -1
        if idx < 0 or idx >= len(meta_coords) or not np.isfinite(meta_coords[idx]).all():
            continue
        ax.scatter(
            meta_coords[idx, 0],
            meta_coords[idx, 1],
            s=80,
            marker="*",
            c=root_color(int(row["root_pos"])),
            edgecolors="black",
            linewidths=0.7,
            zorder=5,
        )


def overlay_metacells_discrete(
    ax: plt.Axes,
    meta_coords: np.ndarray,
    values: np.ndarray,
    color_lookup: dict[int, str],
    size: float = 22.0,
    alpha: float = 0.92,
) -> None:
    for root_pos in sorted(np.unique(values).tolist()):
        idx = np.flatnonzero(values == root_pos)
        if len(idx) == 0:
            continue
        finite = np.isfinite(meta_coords[idx]).all(axis=1)
        idx = idx[finite]
        if len(idx) == 0:
            continue
        ax.scatter(
            meta_coords[idx, 0],
            meta_coords[idx, 1],
            s=size,
            c=color_lookup[int(root_pos)],
            edgecolors="white",
            linewidths=0.45,
            alpha=alpha,
            zorder=3,
        )


def soft_status_categories_v3(diag: pd.DataFrame) -> tuple[np.ndarray, dict[int, str], dict[int, str]]:
    """Classify nodes into root-specific / boundary / shared states for display."""
    primary = diag["primary_root"].to_numpy(int)
    entropy = diag["root_entropy_norm"].to_numpy(float) if "root_entropy_norm" in diag.columns else np.zeros(len(diag))
    shared = diag["shared_score"].to_numpy(float) if "shared_score" in diag.columns else np.zeros(len(diag))
    margin = diag["membership_margin"].to_numpy(float) if "membership_margin" in diag.columns else np.ones(len(diag))
    n_sig = diag["n_significant_roots"].to_numpy(int) if "n_significant_roots" in diag.columns else np.ones(len(diag), dtype=int)

    # Codes:
    # 0 = root-specific, colored by primary root in a separate primary panel
    # 1 = ambiguous / soft boundary
    # 2 = multi-root shared
    # 3 = high-entropy multi-root
    status = np.zeros(len(diag), dtype=int)
    status[(shared >= 0.70) | (margin <= 0.20)] = 1
    status[n_sig >= 2] = 2
    status[(n_sig >= 2) & (entropy >= 0.70)] = 3

    colors = {
        0: "#B8C2CC",  # root-specific / low ambiguity
        1: "#D9A441",  # soft boundary
        2: "#9A6BB5",  # multi-root shared
        3: "#8C3B2E",  # high-entropy multi-root
    }
    labels = {
        0: "root-specific",
        1: "soft boundary",
        2: "multi-root shared",
        3: "high-entropy shared",
    }
    return status, colors, labels


def overlay_status_categories_v3(
    ax: plt.Axes,
    meta_coords: np.ndarray,
    status: np.ndarray,
    color_lookup: dict[int, str],
    size: float = 23.0,
    alpha: float = 0.92,
) -> None:
    for code in [0, 1, 2, 3]:
        idx = np.flatnonzero(status == code)
        if len(idx) == 0:
            continue
        finite = np.isfinite(meta_coords[idx]).all(axis=1)
        idx = idx[finite]
        if len(idx) == 0:
            continue
        ax.scatter(
            meta_coords[idx, 0],
            meta_coords[idx, 1],
            s=size if code else size * 0.82,
            c=color_lookup[code],
            edgecolors="white",
            linewidths=0.45,
            alpha=alpha if code else 0.70,
            zorder=3 + code,
        )


def make_status_legend_v3(ax: plt.Axes, status: np.ndarray, colors: dict[int, str], labels: dict[int, str]) -> None:
    handles = []
    for code in [0, 1, 2, 3]:
        if np.sum(status == code) == 0:
            continue
        handles.append(
            Line2D(
                [0], [0],
                marker="o",
                color="none",
                markerfacecolor=colors[code],
                markeredgecolor="white",
                markeredgewidth=0.6,
                markersize=6.2,
                label=labels[code],
            )
        )
    if handles:
        ax.legend(
            handles=handles,
            loc="upper right",
            frameon=True,
            framealpha=0.96,
            facecolor="white",
            edgecolor=LIGHT_BORDER,
            fontsize=6.4,
            borderpad=0.35,
        )


def projection_cluster_colors_v3(projection: dict[str, Any] | None) -> list[str]:
    if projection is None:
        return []
    return list(projection.get("_cluster_colors", []))


def overlay_metacells_continuous(
    ax: plt.Axes,
    meta_coords: np.ndarray,
    values: np.ndarray,
    cmap: Any,
    vmin: float,
    vmax: float,
    size: float = 20.0,
    alpha: float = 0.92,
) -> Any:
    finite_nodes = np.isfinite(meta_coords).all(axis=1) & np.isfinite(values)
    sc = ax.scatter(
        meta_coords[finite_nodes, 0],
        meta_coords[finite_nodes, 1],
        s=size,
        c=values[finite_nodes],
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        edgecolors="white",
        linewidths=0.40,
        alpha=alpha,
        zorder=3,
    )
    return sc


def make_primary_legend(ax: plt.Axes, roots_meta: pd.DataFrame) -> None:
    handles = []
    for _, row in roots_meta.iterrows():
        root_pos = int(row["root_pos"])
        rid = str(row["root_id"]) if "root_id" in row and pd.notna(row["root_id"]) else f"R{root_pos}"
        handles.append(
            Line2D(
                [0], [0],
                marker="o",
                color="none",
                markerfacecolor=root_color(root_pos),
                markeredgecolor="white",
                markeredgewidth=0.6,
                markersize=6.5,
                label=f"R{root_pos}: {rid}",
            )
        )
    if handles:
        ax.legend(
            handles=handles,
            loc="upper right",
            frameon=True,
            framealpha=0.96,
            facecolor="white",
            edgecolor=LIGHT_BORDER,
            fontsize=6.6,
            borderpad=0.35,
        )


TME_SHORT_LABELS = {
    "Tumor/epithelial-like": "Tumor/epi",
    "Tumor/Epithelial": "Tumor/epi",
    "T/NK-like": "T/NK",
    "B/plasma-like": "B/plasma",
    "Macrophage/monocyte-like": "Macrophage",
    "Pro-inflammatory macrophage-like": "Inflam macrophage",
    "M2-like macrophage": "M2 macrophage",
    "Dendritic-like": "DC",
    "Fibroblast/CAF-like": "CAF",
    "Matrix fibroblast/CAF-like": "Matrix CAF",
    "Activated CAF-like": "Activated CAF",
    "Endothelial-like": "Endothelial",
    "Pericyte/smooth muscle-like": "Pericyte/SMC",
    "Contractile pericyte/smooth muscle-like": "Contractile pericyte",
    "Granulocyte/neutrophil-like": "Granulocyte",
    "Inflammatory granulocyte/neutrophil-like": "Inflam neut",
    "LTF+ granulocyte/neutrophil-like": "LTF+ neut",
    "Microenvironment-associated": "TME-associated",
    "Proliferative tumor-like": "Prolif tumor",
    "Regulatory T-like": "Treg",
    "Cytotoxic T/NK-like": "Cytotoxic T/NK",
    "CD4+ T-like": "CD4 T",
    "Mixed / other": "Mixed/other",
}


def short_tme_label(value: Any) -> str:
    s = str(value).strip()
    return TME_SHORT_LABELS.get(s, s.replace("-like", ""))


def load_v5_tme_labels(project_root: Path, dataset: str, n_nodes: int) -> pd.DataFrame:
    path = project_root / "outputs" / "CB_figure" / "trajectory_marker_table_annotation_v5" / dataset / f"{dataset}_node_marker_annotation_v5.csv"
    empty = pd.DataFrame({"node_id": np.arange(n_nodes), "bio_label": [""] * n_nodes})
    if not path.is_file():
        return empty
    ann = pd.read_csv(path)
    node_col = next((c for c in ["node", "node_id", "metacell", "metacell_id"] if c in ann.columns), None)
    label_col = next((c for c in ["tme_detailed_label", "tme_major_label", "marker_label"] if c in ann.columns), None)
    if node_col is None or label_col is None:
        return empty
    out = ann[[node_col, label_col]].copy()
    out.columns = ["node_id", "bio_label"]
    out["node_id"] = pd.to_numeric(out["node_id"], errors="coerce")
    out = out.dropna(subset=["node_id"]).copy()
    out["node_id"] = out["node_id"].astype(int)
    out["bio_label"] = out["bio_label"].where(out["bio_label"].notna(), "").map(short_tme_label)
    out = out.drop_duplicates("node_id", keep="first")
    return out



def add_biolabel_callout(ax: plt.Axes, x: float, y: float, text: str, color: str = "#343A40",
                         dx: float = 9, dy: float = 9, fontsize: float = 5.8) -> Any:
    return ax.annotate(
        text,
        xy=(x, y),
        xytext=(dx, dy),
        textcoords="offset points",
        ha="left" if dx >= 0 else "right",
        va="bottom" if dy >= 0 else "top",
        fontsize=fontsize,
        color="#1F2328",
        bbox=dict(boxstyle="round,pad=0.16", fc="white", ec=color, lw=0.65, alpha=0.92),
        arrowprops=dict(arrowstyle="-", color=color, lw=0.55, alpha=0.85),
        zorder=80,
    )


def _annotation_bbox(label: Any, renderer: Any) -> Any:
    """Bounding box of the text box only, excluding the leader line/arrow."""
    patch = label.get_bbox_patch() if hasattr(label, "get_bbox_patch") else None
    if patch is not None:
        return patch.get_window_extent(renderer=renderer)
    return label.get_window_extent(renderer=renderer)


def _bbox_overlap_area(a: Any, b: Any) -> float:
    x0 = max(float(a.x0), float(b.x0))
    x1 = min(float(a.x1), float(b.x1))
    y0 = max(float(a.y0), float(b.y0))
    y1 = min(float(a.y1), float(b.y1))
    return max(0.0, x1 - x0) * max(0.0, y1 - y0)


def _bbox_outside_area(box: Any, bounds: Any) -> float:
    area = max(0.0, float(box.width)) * max(0.0, float(box.height))
    inside_w = max(0.0, min(float(box.x1), float(bounds.x1)) - max(float(box.x0), float(bounds.x0)))
    inside_h = max(0.0, min(float(box.y1), float(bounds.y1)) - max(float(box.y0), float(bounds.y0)))
    return max(0.0, area - inside_w * inside_h)


def _candidate_offsets(anchor_x: float, anchor_y: float, xmid: float, ymid: float) -> list[tuple[float, float]]:
    """Candidate callout offsets, preferring directions away from the plot centre."""
    sx = -1.0 if anchor_x >= xmid else 1.0
    sy = -1.0 if anchor_y >= ymid else 1.0
    raw = [
        (14 * sx, 14 * sy),
        (22 * sx, 12 * sy),
        (14 * sx, 24 * sy),
        (30 * sx, 18 * sy),
        (18 * sx, 32 * sy),
        (38 * sx, 10 * sy),
        (10 * sx, 40 * sy),
        (48 * sx, 18 * sy),
        (18 * sx, 50 * sy),
        (58 * sx, 28 * sy),
        (28 * sx, 60 * sy),
        (72 * sx, 16 * sy),
        (16 * sx, 72 * sy),
        (-14 * sx, 18 * sy),
        (18 * sx, -14 * sy),
        (-24 * sx, -18 * sy),
        (-42 * sx, 26 * sy),
        (26 * sx, -42 * sy),
        (0, 34 * sy),
        (0, 54 * sy),
        (34 * sx, 0),
        (54 * sx, 0),
    ]
    out: list[tuple[float, float]] = []
    for dx, dy in raw:
        pair = (float(dx), float(dy))
        if pair not in out:
            out.append(pair)
    return out


def repel_biolabels(ax: plt.Axes, labels: list[Any], max_iter: int = 2) -> None:
    """Deterministically place annotation boxes with minimal screen-space overlap.

    The old implementation only pushed labels vertically and clipped the offset
    to a narrow range. This version searches two-dimensional candidate offsets,
    penalizes label-label overlap and boxes leaving the axes, then performs a
    small second pass to resolve residual collisions.
    """
    if len(labels) < 2:
        return
    fig = ax.figure
    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    xmid = (xlim[0] + xlim[1]) / 2
    ymid = (ylim[0] + ylim[1]) / 2
    placed_boxes: list[Any] = []
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    legend = ax.get_legend()
    if legend is not None:
        placed_boxes.append(legend.get_window_extent(renderer=renderer).expanded(1.04, 1.06))

    # Place more central anchors first because they have fewer clean directions.
    labels_sorted = sorted(
        labels,
        key=lambda lab: (abs(float(lab.xy[0]) - xmid) + abs(float(lab.xy[1]) - ymid)),
    )

    for lab in labels_sorted:
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        axes_box = ax.get_window_extent(renderer=renderer)
        best_pos = lab.get_position()
        best_cost = float("inf")
        for rank, pos in enumerate(_candidate_offsets(float(lab.xy[0]), float(lab.xy[1]), xmid, ymid)):
            lab.set_position(pos)
            fig.canvas.draw()
            box = _annotation_bbox(lab, renderer).expanded(1.08, 1.16)
            overlap = sum(_bbox_overlap_area(box, other) for other in placed_boxes)
            outside = _bbox_outside_area(box, axes_box)
            # Overlap dominates; leaving the panel is strongly discouraged;
            # distance/rank only breaks near-ties.
            distance = (pos[0] ** 2 + pos[1] ** 2) ** 0.5
            cost = overlap * 1_000.0 + outside * 40.0 + distance * 0.04 + rank * 0.001
            if cost < best_cost:
                best_cost = cost
                best_pos = pos
        lab.set_position(best_pos)
        fig.canvas.draw()
        placed_boxes.append(_annotation_bbox(lab, fig.canvas.get_renderer()).expanded(1.08, 1.16))

    # Residual pass: re-place only labels that still collide after the greedy pass.
    for _ in range(max_iter):
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        boxes = [_annotation_bbox(lab, renderer).expanded(1.08, 1.16) for lab in labels_sorted]
        colliding = {
            i for i in range(len(labels_sorted))
            if any(i != j and boxes[i].overlaps(boxes[j]) for j in range(len(labels_sorted)))
        }
        if not colliding:
            break
        fixed_boxes = [box for i, box in enumerate(boxes) if i not in colliding]
        for i in sorted(colliding):
            lab = labels_sorted[i]
            best_pos = lab.get_position()
            best_cost = float("inf")
            for rank, pos in enumerate(_candidate_offsets(float(lab.xy[0]), float(lab.xy[1]), xmid, ymid)):
                lab.set_position(pos)
                fig.canvas.draw()
                box = _annotation_bbox(lab, fig.canvas.get_renderer()).expanded(1.08, 1.16)
                overlap = sum(_bbox_overlap_area(box, other) for other in fixed_boxes)
                distance = (pos[0] ** 2 + pos[1] ** 2) ** 0.5
                cost = overlap * 1_000.0 + distance * 0.04 + rank * 0.001
                if cost < best_cost:
                    best_cost = cost
                    best_pos = pos
            lab.set_position(best_pos)
            fig.canvas.draw()
            fixed_boxes.append(_annotation_bbox(lab, fig.canvas.get_renderer()).expanded(1.08, 1.16))

    # Final exact push-apart pass in display space. This resolves small residual
    # contacts left by the candidate search without requiring adjustText.
    for _ in range(24):
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        boxes = [_annotation_bbox(lab, renderer).expanded(1.04, 1.10) for lab in labels_sorted]
        moved = False
        for i in range(len(labels_sorted)):
            for j in range(i + 1, len(labels_sorted)):
                if not boxes[i].overlaps(boxes[j]):
                    continue
                bi, bj = boxes[i], boxes[j]
                overlap_x = max(0.0, min(bi.x1, bj.x1) - max(bi.x0, bj.x0))
                overlap_y = max(0.0, min(bi.y1, bj.y1) - max(bi.y0, bj.y0))
                dx, dy = labels_sorted[j].get_position()
                # Convert display pixels to annotation offset points.
                px_to_pt = 72.0 / max(float(fig.dpi), 1.0)
                if overlap_y <= overlap_x:
                    direction = 1.0 if float(labels_sorted[j].xy[1]) >= float(labels_sorted[i].xy[1]) else -1.0
                    dy += direction * (overlap_y * px_to_pt + 4.0)
                else:
                    direction = 1.0 if float(labels_sorted[j].xy[0]) >= float(labels_sorted[i].xy[0]) else -1.0
                    dx += direction * (overlap_x * px_to_pt + 4.0)
                labels_sorted[j].set_position((dx, dy))
                moved = True
                fig.canvas.draw()
                renderer = fig.canvas.get_renderer()
                boxes[j] = _annotation_bbox(labels_sorted[j], renderer).expanded(1.04, 1.10)
        if not moved:
            break


def _spatially_separated_rows(
    candidates: pd.DataFrame,
    meta_coords: np.ndarray,
    max_labels: int,
    min_sep: float = 0.15,
) -> pd.DataFrame:
    """Greedily keep biologically important labels that are spatially separated."""
    if candidates.empty or max_labels <= 0:
        return candidates.head(0)
    valid_rows = []
    for idx, row in candidates.iterrows():
        n = int(row["node_id"])
        if 0 <= n < len(meta_coords) and np.isfinite(meta_coords[n]).all():
            valid_rows.append(idx)
    cand = candidates.loc[valid_rows].copy()
    if cand.empty:
        return cand

    coords = meta_coords[cand["node_id"].astype(int).to_numpy()]
    xspan = max(float(np.nanmax(meta_coords[:, 0]) - np.nanmin(meta_coords[:, 0])), 1e-9)
    yspan = max(float(np.nanmax(meta_coords[:, 1]) - np.nanmin(meta_coords[:, 1])), 1e-9)
    norm = np.column_stack([coords[:, 0] / xspan, coords[:, 1] / yspan])

    selected_pos: list[int] = []
    for threshold in [min_sep, min_sep * 0.75, min_sep * 0.50, 0.0]:
        for pos in range(len(cand)):
            if pos in selected_pos:
                continue
            if not selected_pos:
                selected_pos.append(pos)
            else:
                dist = np.sqrt(((norm[pos] - norm[selected_pos]) ** 2).sum(axis=1))
                if float(dist.min()) >= threshold:
                    selected_pos.append(pos)
            if len(selected_pos) >= max_labels:
                break
        if len(selected_pos) >= max_labels:
            break
    return cand.iloc[selected_pos[:max_labels]].copy()


def _representative_node(nodes: np.ndarray, meta_coords: np.ndarray) -> int | None:
    """Return the actual node nearest the component median; never anchor in empty UMAP space."""
    nodes = np.asarray(nodes, dtype=int)
    nodes = nodes[(nodes >= 0) & (nodes < len(meta_coords))]
    if len(nodes) == 0:
        return None
    xy = meta_coords[nodes]
    finite = np.isfinite(xy).all(axis=1)
    nodes = nodes[finite]
    xy = xy[finite]
    if len(nodes) == 0:
        return None
    centre = np.median(xy, axis=0)
    return int(nodes[np.argmin(((xy - centre) ** 2).sum(axis=1))])


def add_soft_biolabels(
    ax: plt.Axes,
    meta_coords: np.ndarray,
    diag: pd.DataFrame,
    node_labels: pd.DataFrame,
    *,
    point_labels: bool,
    region_labels: bool,
    max_point_labels: int = 6,
    max_region_labels: int = 5,
    focus_root: int | None = None,
) -> None:
    if meta_coords is None or len(meta_coords) == 0 or node_labels.empty:
        return
    lab = node_labels.drop_duplicates("node_id").set_index("node_id")["bio_label"].to_dict()
    node_ids = np.arange(len(meta_coords))
    tmp = diag.copy()
    tmp["node_id"] = pd.to_numeric(tmp.get("node_id", pd.Series(node_ids)), errors="coerce")
    tmp = tmp.dropna(subset=["node_id"]).copy()
    tmp["node_id"] = tmp["node_id"].astype(int)
    tmp["bio_label"] = tmp["node_id"].map(lab).fillna("")

    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    xmid = (xlim[0] + xlim[1]) / 2
    ymid = (ylim[0] + ylim[1]) / 2

    if region_labels:
        stable = tmp.copy()
        if "primary_membership" in stable.columns:
            stable = stable[pd.to_numeric(stable["primary_membership"], errors="coerce") >= 0.70]
        stable = stable[stable["bio_label"].astype(str).str.len().gt(0)]
        counts = stable["bio_label"].value_counts()
        keep = [x for x in counts.index if counts[x] >= 2][:max_region_labels]
        region_artists: list[Any] = []
        for label in keep:
            nodes = stable.loc[stable["bio_label"].eq(label), "node_id"].to_numpy(int)
            n = _representative_node(nodes, meta_coords)
            if n is None:
                continue
            x, y = meta_coords[n]
            dx = -16 if x >= xmid else 16
            dy = -16 if y >= ymid else 16
            region_artists.append(
                add_biolabel_callout(
                    ax, float(x), float(y), str(label), color="#6F7C89",
                    dx=dx, dy=dy, fontsize=5.9,
                )
            )
        repel_biolabels(ax, region_artists)

    if point_labels:
        if "is_multi_root" in tmp.columns:
            mask_multi = tmp["is_multi_root"].astype(str).str.lower().isin(["true", "1", "yes"])
        else:
            mask_multi = pd.Series(False, index=tmp.index)
        if "multi_root_label" in tmp.columns:
            mask_multi = mask_multi | tmp["multi_root_label"].astype(str).ne("root_specific")
        boundary = tmp[mask_multi].copy()

        if focus_root is not None:
            primary = (
                pd.to_numeric(boundary["primary_root"], errors="coerce")
                if "primary_root" in boundary.columns else pd.Series(np.nan, index=boundary.index)
            )
            secondary = (
                pd.to_numeric(boundary["secondary_root"], errors="coerce")
                if "secondary_root" in boundary.columns else pd.Series(np.nan, index=boundary.index)
            )
            boundary = boundary[primary.eq(int(focus_root)) | secondary.eq(int(focus_root))].copy()

        sort_cols: list[str] = []
        ascending: list[bool] = []
        if "root_entropy_norm" in boundary.columns:
            sort_cols.append("root_entropy_norm")
            ascending.append(False)
        if "membership_margin" in boundary.columns:
            sort_cols.append("membership_margin")
            ascending.append(True)
        if "primary_membership" in boundary.columns:
            sort_cols.append("primary_membership")
            ascending.append(True)
        if sort_cols:
            boundary = boundary.sort_values(sort_cols, ascending=ascending)
        boundary = _spatially_separated_rows(boundary, meta_coords, max_point_labels, min_sep=0.15)

        label_artists: list[Any] = []
        for row in boundary.itertuples(index=False):
            n = int(getattr(row, "node_id"))
            if n < 0 or n >= len(meta_coords):
                continue
            label = str(getattr(row, "bio_label", "")).strip()
            if not label:
                continue
            x, y = meta_coords[n]
            dx = -16 if x >= xmid else 16
            dy = -16 if y >= ymid else 16
            label_artists.append(
                add_biolabel_callout(
                    ax, float(x), float(y), f"N{n} {label}",
                    color="#8A4B3A", dx=dx, dy=dy, fontsize=5.7,
                )
            )
        repel_biolabels(ax, label_artists)


def choose_overview_roots(roots_meta: pd.DataFrame, max_panels: int = 4) -> list[int]:
    positions = roots_meta["root_pos"].astype(int).tolist()
    return positions[:max_panels]


def save_overview_figure(
    outdir: Path,
    dataset: str,
    display_name: str,
    projection: dict[str, Any] | None,
    meta_coords: np.ndarray,
    roots_meta: pd.DataFrame,
    diag: pd.DataFrame,
    A: np.ndarray,
    dpi: int,
    node_labels: pd.DataFrame | None = None,
    add_biolabels: bool = False,
    png_only: bool = False,
) -> None:
    """Main soft-assignment figure.

    v3 fixes the missing raw-cell cluster UMAP background and adds a dedicated
    shared/boundary status panel so the figure does not collapse soft assignment
    into a mostly single-color primary-root map.
    """
    root_positions = roots_meta["root_pos"].astype(int).tolist()
    shown_roots = choose_overview_roots(roots_meta, max_panels=4)
    n_root_panels = max(1, len(shown_roots))
    ncols = 3
    root_rows = int(np.ceil(n_root_panels / ncols))
    nrows = 2 + root_rows  # row 0: summary panels; middle rows: root probs; last: heatmap
    cluster_colors = projection_cluster_colors_v3(projection)

    fig_h = 3.75 * (1 + root_rows) + 2.15
    fig = plt.figure(figsize=(14.8, fig_h), facecolor="white")
    gs = GridSpec(
        nrows,
        ncols,
        figure=fig,
        height_ratios=[1.0] + [1.0] * root_rows + [0.72],
        hspace=0.30,
        wspace=0.16,
    )

    primary_root = diag["primary_root"].to_numpy(int)
    color_lookup = {int(r): root_color(int(r)) for r in root_positions}

    # A: primary root assignment
    axA = fig.add_subplot(gs[0, 0])
    draw_cluster_background(axA, projection, cluster_colors=cluster_colors, alpha=0.23)
    overlay_metacells_discrete(axA, meta_coords, primary_root, color_lookup, size=25)
    draw_roots(axA, meta_coords, roots_meta)
    axA.set_title("a  Primary root assignment", loc="left", pad=7, fontsize=9.4, fontweight="semibold")
    make_primary_legend(axA, roots_meta)
    if add_biolabels and node_labels is not None:
        add_soft_biolabels(axA, meta_coords, diag, node_labels, point_labels=False, region_labels=True)

    # B: significant/shared status
    axB = fig.add_subplot(gs[0, 1])
    draw_cluster_background(axB, projection, cluster_colors=cluster_colors, alpha=0.23)
    status, status_colors, status_labels = soft_status_categories_v3(diag)
    overlay_status_categories_v3(axB, meta_coords, status, status_colors, size=24)
    draw_roots(axB, meta_coords, roots_meta)
    axB.set_title("b  Significant root set / shared boundary", loc="left", pad=7, fontsize=9.4, fontweight="semibold")
    make_status_legend_v3(axB, status, status_colors, status_labels)
    if add_biolabels and node_labels is not None:
        add_soft_biolabels(axB, meta_coords, diag, node_labels, point_labels=True, region_labels=False, max_point_labels=5)

    # C: entropy / ambiguity
    axC = fig.add_subplot(gs[0, 2])
    draw_cluster_background(axC, projection, cluster_colors=cluster_colors, alpha=0.23)
    sc_entropy = overlay_metacells_continuous(
        axC, meta_coords, diag["root_entropy_norm"].to_numpy(float), entropy_cmap(), 0.0, 1.0, size=23
    )
    draw_roots(axC, meta_coords, roots_meta)
    if add_biolabels and node_labels is not None:
        add_soft_biolabels(axC, meta_coords, diag, node_labels, point_labels=True, region_labels=False, max_point_labels=3)
    axC.set_title("c  Membership entropy / ambiguity", loc="left", pad=7, fontsize=9.4, fontweight="semibold")
    cbar = fig.colorbar(sc_entropy, ax=axC, fraction=0.048, pad=0.02)
    cbar.ax.tick_params(labelsize=6)
    cbar.set_label("normalized entropy", fontsize=7)

    # Root probability panels
    panel_letters = list("defghijklmnopqrstuvwxyz")
    for j, root_pos in enumerate(shown_roots):
        row = 1 + j // ncols
        col = j % ncols
        ax = fig.add_subplot(gs[row, col])
        draw_cluster_background(ax, projection, cluster_colors=cluster_colors, alpha=0.23)
        root_idx = root_positions.index(int(root_pos))
        vals = A[:, root_idx]
        sc = overlay_metacells_continuous(ax, meta_coords, vals, soft_cmap(), 0.0, 1.0, size=22)
        draw_roots(ax, meta_coords, roots_meta)
        if add_biolabels and node_labels is not None:
            add_soft_biolabels(
                ax, meta_coords, diag, node_labels, point_labels=True, region_labels=False,
                max_point_labels=2, focus_root=int(root_pos),
            )
        rid = roots_meta.loc[roots_meta["root_pos"] == int(root_pos), "root_id"].astype(str).iloc[0] if not roots_meta.empty else f"R{root_pos}"
        ax.set_title(f"{panel_letters[j]}  Absorption probability to R{root_pos} ({rid})", loc="left", pad=7, fontsize=9.4, fontweight="semibold")
        cbar = fig.colorbar(sc, ax=ax, fraction=0.048, pad=0.02)
        cbar.ax.tick_params(labelsize=6)
        cbar.set_label("A_ik", fontsize=7)

    # Blank unused root-panel axes
    for extra in range(n_root_panels, root_rows * ncols):
        ax = fig.add_subplot(gs[1 + extra // ncols, extra % ncols])
        ax.axis("off")

    # Heatmap
    axH = fig.add_subplot(gs[-1, :])
    order = np.lexsort(
        (
            diag["root_entropy_norm"].to_numpy(float),
            -diag["primary_membership"].to_numpy(float),
            diag["primary_root"].to_numpy(int),
        )
    )
    ordered_A = A[order, :]
    im = axH.imshow(ordered_A, aspect="auto", interpolation="nearest", cmap=soft_cmap(), vmin=0.0, vmax=1.0)
    axH.set_title("g  Soft root-membership heatmap", loc="left", pad=7, fontsize=9.4, fontweight="semibold")
    axH.set_xlabel("root", fontsize=7)
    axH.set_ylabel("metacells (ordered by primary root)", fontsize=7)
    axH.set_xticks(np.arange(len(root_positions)))
    xlabels = []
    for rp in root_positions:
        tmp = roots_meta.loc[roots_meta["root_pos"] == rp, "root_id"].astype(str)
        rid = tmp.iloc[0] if len(tmp) else f"R{rp}"
        xlabels.append(f"R{rp}\n{rid}")
    axH.set_xticklabels(xlabels, fontsize=6)
    axH.set_yticks([])
    cbarH = fig.colorbar(im, ax=axH, fraction=0.018, pad=0.010)
    cbarH.ax.tick_params(labelsize=6)
    cbarH.set_label("A_ik", fontsize=7)

    note = (
        "A shows the dominant root. B separates root-specific, soft-boundary and multi-root shared states. "
        "C shows normalized membership entropy. D–G show root-specific absorption probabilities on the same cluster UMAP background. "
        "Bottom: soft-membership matrix ordered by dominant root and confidence."
    )
    # Manuscript figure: omit the explanatory footer line below the panels.

    stem = outdir / ("soft_assignment_overview_v3_biolabel" if add_biolabels else "soft_assignment_overview_v3")
    fig.savefig(stem.with_suffix(".png"), dpi=dpi, bbox_inches="tight", facecolor="white")
    if not png_only:
        fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def save_per_root_panel_grid(
    outdir: Path,
    display_name: str,
    projection: dict[str, Any] | None,
    meta_coords: np.ndarray,
    roots_meta: pd.DataFrame,
    A: np.ndarray,
    dpi: int,
) -> None:
    root_positions = roots_meta["root_pos"].astype(int).tolist()
    n = len(root_positions)
    ncols = min(3, max(1, n))
    nrows = int(np.ceil(n / ncols))
    cluster_colors = projection_cluster_colors_v3(projection)

    fig = plt.figure(figsize=(4.7 * ncols, 4.4 * nrows), facecolor="white")
    gs = GridSpec(nrows, ncols, figure=fig, hspace=0.22, wspace=0.14)
    for i, root_pos in enumerate(root_positions):
        ax = fig.add_subplot(gs[i // ncols, i % ncols])
        draw_cluster_background(ax, projection, cluster_colors=cluster_colors, alpha=0.25)
        vals = A[:, i]
        sc = overlay_metacells_continuous(ax, meta_coords, vals, soft_cmap(), 0.0, 1.0, size=21)
        draw_roots(ax, meta_coords, roots_meta)
        rid = roots_meta.loc[roots_meta["root_pos"] == int(root_pos), "root_id"].astype(str).iloc[0]
        ax.set_title(f"R{root_pos}: {rid}", loc="left", pad=7)
        cbar = fig.colorbar(sc, ax=ax, fraction=0.048, pad=0.02)
        cbar.ax.tick_params(labelsize=6)
    for j in range(n, nrows * ncols):
        ax = fig.add_subplot(gs[j // ncols, j % ncols])
        ax.axis("off")

    fig.suptitle(f"{display_name}: per-root absorption-probability maps", fontsize=13.5, weight="semibold", y=0.985)
    stem = outdir / "per_root_membership_maps_v3"
    fig.savefig(stem.with_suffix(".png"), dpi=dpi, bbox_inches="tight", facecolor="white")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # Save standalone single-root panels too
    for i, root_pos in enumerate(root_positions):
        fig1 = plt.figure(figsize=(5.2, 4.8), facecolor="white")
        ax = fig1.add_subplot(1, 1, 1)
        draw_cluster_background(ax, projection, cluster_colors=cluster_colors, alpha=0.25)
        vals = A[:, i]
        sc = overlay_metacells_continuous(ax, meta_coords, vals, soft_cmap(), 0.0, 1.0, size=21)
        draw_roots(ax, meta_coords, roots_meta)
        rid = roots_meta.loc[roots_meta["root_pos"] == int(root_pos), "root_id"].astype(str).iloc[0]
        ax.set_title(f"{display_name}: absorption probability to R{root_pos} ({rid})", loc="left", pad=7)
        cbar = fig1.colorbar(sc, ax=ax, fraction=0.048, pad=0.02)
        cbar.ax.tick_params(labelsize=7)
        cbar.set_label("A_ik", fontsize=8)
        stem = outdir / f"root_R{root_pos}_membership_map_v3"
        fig1.savefig(stem.with_suffix(".png"), dpi=dpi, bbox_inches="tight", facecolor="white")
        fig1.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
        plt.close(fig1)


def save_heatmap_only(
    outdir: Path,
    display_name: str,
    roots_meta: pd.DataFrame,
    diag: pd.DataFrame,
    A: np.ndarray,
    dpi: int,
) -> None:
    root_positions = roots_meta["root_pos"].astype(int).tolist()
    order = np.lexsort(
        (
            diag["root_entropy_norm"].to_numpy(float),
            -diag["primary_membership"].to_numpy(float),
            diag["primary_root"].to_numpy(int),
        )
    )
    ordered_A = A[order, :]

    fig = plt.figure(figsize=(1.6 + 0.7 * max(4, len(root_positions)), 6.2), facecolor="white")
    ax = fig.add_subplot(1, 1, 1)
    im = ax.imshow(ordered_A, aspect="auto", interpolation="nearest", cmap=soft_cmap(), vmin=0.0, vmax=1.0)
    ax.set_title(f"{display_name}: soft root-membership heatmap", loc="left", pad=7)
    ax.set_xlabel("root", fontsize=8)
    ax.set_ylabel("metacells", fontsize=8)
    xlabels = []
    for rp in root_positions:
        rid = roots_meta.loc[roots_meta["root_pos"] == rp, "root_id"].astype(str).iloc[0]
        xlabels.append(f"R{rp}\n{rid}")
    ax.set_xticks(np.arange(len(root_positions)))
    ax.set_xticklabels(xlabels, fontsize=7)
    ax.set_yticks([])
    cbar = fig.colorbar(im, ax=ax, fraction=0.030, pad=0.018)
    cbar.ax.tick_params(labelsize=7)
    cbar.set_label("A_ik", fontsize=8)

    stem = outdir / "soft_membership_heatmap_v3"
    fig.savefig(stem.with_suffix(".png"), dpi=dpi, bbox_inches="tight", facecolor="white")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def write_summary_tables(outdir: Path, diag: pd.DataFrame, roots_meta: pd.DataFrame) -> None:
    summary = (
        diag.groupby(["primary_root", "multi_root_label"], as_index=False)
        .agg(
            n_nodes=("node_id", "count"),
            mean_primary_membership=("primary_membership", "mean"),
            mean_entropy=("root_entropy_norm", "mean"),
            mean_shared_score=("shared_score", "mean"),
        )
        .sort_values(["primary_root", "n_nodes"], ascending=[True, False])
    )
    root_lookup = roots_meta[["root_pos", "root_id"]].rename(columns={"root_pos": "primary_root"})
    summary = summary.merge(root_lookup, on="primary_root", how="left")
    summary.to_csv(outdir / "root_primary_assignment_summary_v3.csv", index=False, encoding="utf-8-sig")


def attach_cluster_colors(projection: dict[str, Any] | None, colors: list[str]) -> dict[str, Any] | None:
    if projection is None:
        return None
    projection = dict(projection)
    projection["_cluster_colors"] = list(colors)
    return projection


def load_current_formal_projection(
    project_root: Path,
    dataset: str,
    meta_names: list[str],
) -> tuple[dict[str, Any], np.ndarray, list[Any]]:
    data_dir = project_root / "NicheForest_v7_4_6_all7_reproduction_bundle" / "data" / dataset
    current = pd.read_csv(data_dir / "cell_cluster_mapping.csv")
    mapping = pd.read_csv(data_dir / "cell_to_metacell.csv").sort_values("cell_index").reset_index(drop=True)
    dense = pd.read_csv(
        project_root / "data" / "raw_cell_dense_embedding_bundle" / dataset / "raw_cell_dense_coordinates.csv.gz",
        usecols=["umap_1", "umap_2"],
    )
    if len(current) != len(mapping) or len(current) != len(dense):
        raise ValueError(f"{dataset}: current cluster/mapping/dense rows differ")
    cluster_names = sorted(
        current["cluster"].astype(str).unique(),
        key=lambda value: int("".join(ch for ch in value if ch.isdigit()) or 10**9),
    )
    cluster_to_int = {name: i for i, name in enumerate(cluster_names)}
    cell_labels = current["cluster"].astype(str).map(cluster_to_int).to_numpy(int)
    name_to_index = {str(name): i for i, name in enumerate(meta_names)}
    meta_index = mapping["metacell_id"].astype(str).map(name_to_index).fillna(-1).to_numpy(int)
    valid = meta_index >= 0
    coords = dense[["umap_1", "umap_2"]].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    centroid = (
        pd.DataFrame(
            {"meta_index": meta_index[valid], "umap_1": coords[valid, 0], "umap_2": coords[valid, 1]}
        )
        .groupby("meta_index")[["umap_1", "umap_2"]]
        .mean()
    )
    meta_coords = np.full((len(meta_names), 2), np.nan, dtype=float)
    meta_coords[centroid.index.to_numpy(int)] = centroid.to_numpy(float)
    if not np.isfinite(meta_coords).all():
        raise ValueError(f"{dataset}: metacell UMAP centroid is incomplete")
    palette = [plt.get_cmap("tab20")(i % 20) for i in range(len(cluster_names))]
    projection = {
        "coords": coords,
        "labels": cell_labels,
        "_cluster_colors": palette,
        "source": "current formal clusters + accepted raw-cell UMAP",
    }
    return projection, meta_coords, palette


def run_one(project_root: Path, final_root: Path, dataset: str, args: argparse.Namespace) -> Path:
    # Current formal labels are loaded below; historical clustering is not rerun.

    # Important: the cluster-visualization helper defaults to an older
    # outputs/final_all7_metacell_trees_20260628 directory. Override it so the
    # soft-assignment figure uses the actual tree root passed by --final-root,
    # e.g. D:\桌面\BASE_CASCAT\outputs\outputs.
    try:
        pass
    except Exception:
        pass

    run_dir = run_dir_path(final_root, dataset)
    adata = ad.read_h5ad(metacell_input_path(final_root, dataset))
    adata.obs.index = adata.obs.index.astype(str)
    n_nodes = adata.n_obs

    soft = pd.read_csv(run_dir / "soft_membership.csv")
    A, node_meta = build_wide_soft_membership(soft, n_nodes)
    roots_meta = load_roots_meta(run_dir, soft)
    diag = read_csv_if_exists(run_dir / "multi_root_membership_diagnostics.csv")
    if diag.empty:
        diag = compute_diag_from_A(A, node_meta, roots_meta, theta_A=float(args.theta_A))
    else:
        diag = diag.sort_values("node_id").reset_index(drop=True)

    projection, meta_coords, cluster_colors = load_current_formal_projection(
        project_root,
        dataset,
        adata.obs_names.astype(str).tolist(),
    )
    projection = attach_cluster_colors(projection, cluster_colors)

    if meta_coords is None:
        raise RuntimeError(
            f"Could not recover metacell UMAP coordinates for {dataset}. "
            f"Check dense table under {args.dense_root}/{dataset}/raw_cell_dense_coordinates.csv.gz"
        )

    outdir = ensure_dir(args.out_root / dataset)
    display_name = DISPLAY_NAMES.get(dataset, dataset)
    node_labels = load_v5_tme_labels(project_root, dataset, n_nodes) if bool(args.add_biolabels) else None

    save_overview_figure(
        outdir, dataset, display_name, projection, meta_coords, roots_meta, diag, A, args.dpi,
        node_labels=node_labels, add_biolabels=bool(args.add_biolabels), png_only=bool(args.png_only),
    )
    if bool(args.overview_only):
        manifest = pd.DataFrame(
            [
                {
                    "file": "soft_assignment_overview_v3_biolabel.png" if bool(args.add_biolabels) else "soft_assignment_overview_v3.png",
                    "description": "Main overview figure only.",
                },
            ]
        )
        manifest.to_csv(outdir / "soft_assignment_visualization_manifest_v3.csv", index=False, encoding="utf-8-sig")
        return outdir
    save_per_root_panel_grid(outdir, display_name, projection, meta_coords, roots_meta, A, args.dpi)
    save_heatmap_only(outdir, display_name, roots_meta, diag, A, args.dpi)
    write_summary_tables(outdir, diag, roots_meta)

    manifest = pd.DataFrame(
        [
            {"file": "soft_assignment_overview_v3.png", "description": "Main multi-panel overview figure."},
            {"file": "per_root_membership_maps_v3.png", "description": "Grid of per-root probability maps."},
            {"file": "soft_membership_heatmap_v3.png", "description": "Standalone soft-membership heatmap."},
            {"file": "root_primary_assignment_summary_v3.csv", "description": "Counts and uncertainty by primary root and label."},
        ]
    )
    manifest.to_csv(outdir / "soft_assignment_visualization_manifest_v3.csv", index=False, encoding="utf-8-sig")
    return outdir


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Visualize absorbing-Markov soft root assignment.")
    parser.add_argument("--project-root", type=Path, required=True, help="Project root, e.g. D:\\桌面\\BASE_CASCAT")
    parser.add_argument("--final-root", type=Path, default=None, help="Final tree-result root, e.g. D:\\桌面\\BASE_CASCAT\\outputs\\outputs")
    parser.add_argument("--datasets", nargs="+", default=["all"], help="Dataset names or 'all'.")
    parser.add_argument("--out-root", type=Path, default=Path("outputs/CB_figure/soft_assignment_v3"))
    parser.add_argument("--dense-root", default="outputs/raw_cell_dense_embedding_bundle", help="Dense raw-cell UMAP bundle root.")
    parser.add_argument("--cluster-n-clusters", default="auto", help="Use auto to match the auto-k cluster figure or pass an integer.")
    parser.add_argument("--cluster-min-clusters", type=int, default=14)
    parser.add_argument("--cluster-max-clusters", type=int, default=35)
    parser.add_argument("--theta-A", type=float, default=0.30, help="Threshold for significant secondary membership.")
    parser.add_argument("--random-state", type=int, default=20260706)
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--add-biolabels", action="store_true", help="Add v5 TME labels directly on the original soft-assignment panels.")
    parser.add_argument("--overview-only", action="store_true", help="Only generate the main overview figure.")
    parser.add_argument("--png-only", action="store_true", help="Only save PNG while iterating on labels.")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    project_root = args.project_root.resolve()
    final_root = args.final_root.resolve() if args.final_root is not None else final_root_dir(project_root)
    args.out_root = (project_root / args.out_root) if not args.out_root.is_absolute() else args.out_root
    ensure_dir(args.out_root)

    datasets = parse_dataset_arg(args.datasets)
    print("[RUN] soft-assignment visualization v3", flush=True)
    print(f"[RUN] project_root={project_root}", flush=True)
    print(f"[RUN] final_root={final_root}", flush=True)
    print(f"[RUN] datasets={', '.join(datasets)}", flush=True)

    failures: list[tuple[str, str, str]] = []
    out_rows: list[dict[str, str]] = []
    for dataset in datasets:
        try:
            outdir = run_one(project_root, final_root, dataset, args)
            print(f"[DONE] {dataset}: {outdir}", flush=True)
            out_rows.append({"dataset": dataset, "status": "ok", "output_dir": str(outdir)})
        except Exception as exc:
            traceback.print_exc()
            failures.append((dataset, type(exc).__name__, str(exc)))
            out_rows.append({"dataset": dataset, "status": "failed", "output_dir": "", "message": str(exc)})

    pd.DataFrame(out_rows).to_csv(args.out_root / "run_manifest_soft_assignment_v3.csv", index=False, encoding="utf-8-sig")

    if failures:
        print("\n[FAILURES]", flush=True)
        for item in failures:
            print(item, flush=True)
        return 1

    print("\n[DONE] all requested datasets completed", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
