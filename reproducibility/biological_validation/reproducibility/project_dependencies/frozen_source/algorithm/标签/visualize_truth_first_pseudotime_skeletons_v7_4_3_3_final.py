#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
Truth-First pseudotime-footprint visualization for NicheForest (exact breast-style adapter).

Design
------
This script intentionally follows the cleaner visual grammar used in the older
root-wise pseudotime figures:

- non-trajectory context cells are light grey;
- raw cells belonging to a final trajectory are colored by normalized
  pseudotime, dark = early and light = late;
- each trajectory uses its own base hue;
- a simplified branched skeleton is drawn from the real final trajectory topology;
- only representative terminal branches are retained, with small directional arrowheads;
- no metacell node markers, no dense node labels, and no full edge spaghetti;
- output includes one multi-root overview and one separate figure per trajectory.

The script uses the current Truth-First final edges and the current matching
cell-to-metacell mapping, while reusing saved raw-cell spatial and UMAP coordinates.

Example
-------
python visualize_truth_first_pseudotime_footprint_arrows.py `
  --project-root "D:/桌面/NicheForest" `
  --dataset xenium_breast `
  --root-names MC0241 MC1011 MC2015 `
  --output-dir "D:/桌面/NicheForest/outputs/teacher_figures/xenium_breast_pseudotime_style" `
  --invert-spatial-y
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

try:
    import anndata as ad
except ImportError:  # only required when coordinates must be recovered from h5ad
    ad = None
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch
import networkx as nx
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------
# Constants / style
# ---------------------------------------------------------------------

INK = "#1A1D21"
MUTED = "#5E6670"
LIGHT_GREY = "#D8DDE4"
BORDER = "#D6DADF"

ROOT_COLORS = [
    "#C62828",  # red
    "#1E5BD7",  # blue
    "#15803D",  # green
    "#7C3AED",  # purple
    "#E07A00",  # orange
    "#0097A7",  # cyan
    "#D81B60",  # magenta
    "#4F46E5",  # indigo
]


# ---------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------

def _read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    try:
        return pd.read_csv(path)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="utf-8-sig")


def _lower_map(columns: Iterable[str]) -> Dict[str, str]:
    return {str(c).strip().lower(): str(c) for c in columns}


def _first_existing_column(
    df: pd.DataFrame,
    candidates: Sequence[str],
) -> Optional[str]:
    lm = _lower_map(df.columns)
    for cand in candidates:
        if cand in df.columns:
            return cand
        hit = lm.get(cand.lower())
        if hit is not None:
            return hit
    return None


def _version_score(path: Path) -> int:
    s = str(path).lower()
    tags = [
        ("tme_v7_4_3_3", 433),
        ("tme_v7_4_3_2", 432),
        ("tme_v7_4_3_1", 431),
        ("tme_v7_4_3", 430),
        ("tme_v7_4_2_full", 425),
        ("tme_v7_4_2", 420),
        ("tme_v7_4_1", 410),
    ]
    return max([v for tag, v in tags if tag in s] or [0])


def _sample_df(
    df: pd.DataFrame,
    max_n: int,
    seed: int,
) -> pd.DataFrame:
    if df is None or df.empty or len(df) <= max_n:
        return df
    return df.sample(n=max_n, random_state=seed)


def _safe_num(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def _blend(c1, c2, amount: float) -> Tuple[float, float, float]:
    amount = float(np.clip(amount, 0.0, 1.0))
    a = np.asarray(to_rgb(c1), dtype=float)
    b = np.asarray(to_rgb(c2), dtype=float)
    return tuple((1.0 - amount) * a + amount * b)


def shade_root_color(root_color: str, t: float) -> Tuple[float, float, float]:
    """
    Dark = early; light = late.
    Uses the same visual principle as the older accepted pseudotime-footprint style.
    """
    t = float(np.clip(t, 0.0, 1.0))
    t = t ** 0.70
    dark = _blend(root_color, "black", 0.22)
    light = _blend(root_color, "white", 0.78)
    return _blend(dark, light, t)


def root_cmap(root_color: str) -> LinearSegmentedColormap:
    return LinearSegmentedColormap.from_list(
        f"pt_{root_color.replace('#', '')}",
        [
            shade_root_color(root_color, 0.0),
            shade_root_color(root_color, 0.5),
            shade_root_color(root_color, 1.0),
        ],
    )


# ---------------------------------------------------------------------
# Project discovery
# ---------------------------------------------------------------------

def discover_bundle_dir(project_root: Path, dataset: str) -> Path:
    p = project_root / "data" / "raw_cell_dense_embedding_bundle" / dataset
    if not p.exists():
        raise FileNotFoundError(f"Bundle directory not found: {p}")
    return p


def discover_dense_background(bundle_dir: Path) -> pd.DataFrame:
    for name in [
        "raw_cell_dense_coordinates.csv.gz",
        "raw_cell_dense_coordinates.csv",
    ]:
        p = bundle_dir / name
        if p.exists():
            return _read_csv(p)
    raise FileNotFoundError(
        f"raw_cell_dense_coordinates.csv(.gz) not found in {bundle_dir}"
    )


def discover_umap_file(
    bundle_dir: Path,
    dataset: str,
) -> Optional[Path]:
    preferred = bundle_dir / f"{dataset}_raw_cell_umap.csv.gz"
    if preferred.exists():
        return preferred
    candidates = sorted(
        [
            p for p in bundle_dir.glob("*raw_cell_umap*.csv*")
            if "sample" not in p.name.lower()
        ]
    )
    if candidates:
        return candidates[0]
    samples = sorted(bundle_dir.glob("*raw_cell_umap*sample*.csv*"))
    return samples[0] if samples else None


def discover_raw_cells_h5ad(bundle_dir: Path) -> Optional[Path]:
    p = bundle_dir / "raw_cells.h5ad"
    return p if p.exists() else None


def discover_results_dir(
    project_root: Path,
    dataset: str,
    explicit_results_dir: Optional[Path] = None,
) -> Path:
    """Return the authoritative frozen result directory.

    The breast-era script searched all outputs and could accidentally select a
    shorter legacy path when several v7.4.3.2 directories existed.  The exact-
    style adapter therefore accepts an explicit dataset result directory and,
    when omitted, prioritizes the current full-run directory before falling
    back to the original discovery rule.  No plotting logic is changed.
    """
    if explicit_results_dir is not None:
        p = Path(explicit_results_dir)
        edge_file = p / "final_selected_backbone_tree_edges.csv"
        if not edge_file.exists():
            raise FileNotFoundError(
                f"Explicit results directory lacks final edge table: {edge_file}"
            )
        return p

    preferred = (
        project_root
        / "outputs"
        / "tme_v7_4_3_3_anchor_bridge_all7"
        / dataset
    )
    if (preferred / "final_selected_backbone_tree_edges.csv").exists():
        return preferred

    outputs = project_root / "outputs"
    hits: List[Path] = []
    for p in outputs.rglob("final_selected_backbone_tree_edges.csv"):
        if p.parent.name.lower() == dataset.lower():
            hits.append(p.parent)

    if not hits:
        raise FileNotFoundError(
            f"No final_selected_backbone_tree_edges.csv found for dataset={dataset}"
        )

    # Preserve the original version preference, but prefer full_run/frozen
    # provenance over legacy output directories at the same version.
    def _authority_score(path: Path) -> int:
        s = str(path).lower()
        if "tme_v7_4_3_3_anchor_bridge_all7" in s:
            return 40
        if "tme_v7_4_3_2_full_run" in s:
            return 30
        if "tme_v7_4_3_2_frozen_trees" in s:
            return 20
        if "tme_v7_4_3_2" in s:
            return 10
        return 0

    hits.sort(
        key=lambda p: (
            -_version_score(p),
            -_authority_score(p),
            len(str(p)),
            str(p).lower(),
        )
    )
    return hits[0]


# ---------------------------------------------------------------------
# Raw-cell coordinates
# ---------------------------------------------------------------------

def _find_cell_id_column(df: pd.DataFrame) -> str:
    candidates = [
        "cell_name",
        "cell_id",
        "barcode",
        "obs_name",
        "cell",
        "Unnamed: 0",
        "index",
    ]
    col = _first_existing_column(df, candidates)
    if col is not None:
        return col
    raise KeyError(
        f"Could not detect cell identifier column. Columns: {list(df.columns)}"
    )


def load_background_df(
    bundle_dir: Path,
    dataset: str,
) -> pd.DataFrame:
    bg = discover_dense_background(bundle_dir).copy()
    cell_col = _find_cell_id_column(bg)
    bg["cell_name"] = bg[cell_col].astype(str)

    # Spatial
    sx = _first_existing_column(
        bg,
        [
            "spatial_x",
            "spatial_1",
            "x",
            "pxl_col_in_fullres",
        ],
    )
    sy = _first_existing_column(
        bg,
        [
            "spatial_y",
            "spatial_2",
            "y",
            "pxl_row_in_fullres",
        ],
    )

    if sx is not None and sy is not None:
        bg["spatial_x"] = _safe_num(bg[sx])
        bg["spatial_y"] = _safe_num(bg[sy])
    else:
        raw_h5ad = discover_raw_cells_h5ad(bundle_dir)
        if raw_h5ad is None:
            raise KeyError(
                "No spatial coordinates in dense bundle and raw_cells.h5ad is missing."
            )
        if ad is None:
            raise ImportError(
                "anndata is required because spatial coordinates are not present in the dense coordinate bundle."
            )
        adata = ad.read_h5ad(raw_h5ad)
        if "spatial" not in adata.obsm:
            raise KeyError(f"No adata.obsm['spatial'] in {raw_h5ad}")
        arr = np.asarray(adata.obsm["spatial"])
        extra = pd.DataFrame(
            {
                "cell_name": adata.obs_names.astype(str),
                "spatial_x": arr[:, 0],
                "spatial_y": arr[:, 1],
            }
        )
        bg = bg.merge(extra, on="cell_name", how="left")

    # UMAP
    ux = _first_existing_column(
        bg,
        ["umap_x", "umap_1", "x_umap"],
    )
    uy = _first_existing_column(
        bg,
        ["umap_y", "umap_2", "y_umap"],
    )

    if ux is not None and uy is not None:
        bg["umap_x"] = _safe_num(bg[ux])
        bg["umap_y"] = _safe_num(bg[uy])
    else:
        umap_file = discover_umap_file(bundle_dir, dataset)
        if umap_file is None:
            raise KeyError(
                "No UMAP coordinates in dense bundle and no saved raw-cell UMAP file."
            )
        uf = _read_csv(umap_file)
        uc = _find_cell_id_column(uf)
        u1 = _first_existing_column(
            uf,
            ["umap_1", "umap_x", "x", "x_umap"],
        )
        u2 = _first_existing_column(
            uf,
            ["umap_2", "umap_y", "y", "y_umap"],
        )
        if u1 is None or u2 is None:
            raise KeyError(
                f"Could not detect UMAP columns in {umap_file}"
            )
        uf = uf[[uc, u1, u2]].copy()
        uf.columns = ["cell_name", "umap_x", "umap_y"]
        uf["cell_name"] = uf["cell_name"].astype(str)
        uf["umap_x"] = _safe_num(uf["umap_x"])
        uf["umap_y"] = _safe_num(uf["umap_y"])
        bg = bg.merge(uf, on="cell_name", how="left")

    bg = bg.dropna(
        subset=[
            "spatial_x",
            "spatial_y",
            "umap_x",
            "umap_y",
        ]
    ).copy()

    return bg[
        [
            "cell_name",
            "spatial_x",
            "spatial_y",
            "umap_x",
            "umap_y",
        ]
    ].drop_duplicates("cell_name")


# ---------------------------------------------------------------------
# Mapping discovery
# ---------------------------------------------------------------------

def _mapping_metacell_ids(path: Path) -> set[str]:
    try:
        df = _read_csv(path)
    except Exception:
        return set()

    mc_col = _first_existing_column(
        df,
        [
            "metacell_id",
            "metacell",
            "metacell_name",
            "cluster_id",
        ],
    )
    if mc_col is None:
        return set()
    return set(df[mc_col].dropna().astype(str).unique())


def discover_best_cell_map(
    project_root: Path,
    dataset: str,
    results_dir: Path,
    bundle_dir: Path,
    trajectory_nodes: set[str],
    explicit_mapping_path: Optional[Path] = None,
) -> Path:
    if explicit_mapping_path is not None:
        p = Path(explicit_mapping_path)
        if not p.exists():
            raise FileNotFoundError(f"Explicit mapping file not found: {p}")
        overlap = len(_mapping_metacell_ids(p) & trajectory_nodes)
        if overlap == 0:
            raise ValueError(
                "Explicit mapping has no overlap with the frozen trajectory nodes: "
                f"{p}"
            )
        print(
            f"[INFO] Explicit cell map overlap={overlap}/{len(trajectory_nodes)}: {p}"
        )
        return p

    candidates: List[Path] = []

    for name in [
        "cell_to_metacell_mapping.csv",
        "cell_to_metacell.csv",
    ]:
        p = results_dir / name
        if p.exists():
            candidates.append(p)

    outputs = project_root / "outputs"
    if outputs.exists():
        for pattern in [
            "cell_to_metacell_mapping.csv",
            "cell_to_metacell.csv",
        ]:
            for p in outputs.rglob(pattern):
                if p.parent.name.lower() == dataset.lower():
                    candidates.append(p)

    for name in [
        "cell_to_metacell_mapping.csv",
        "cell_to_metacell.csv",
    ]:
        p = bundle_dir / name
        if p.exists():
            candidates.append(p)

    seen = set()
    unique_candidates: List[Path] = []
    for p in candidates:
        key = str(p.resolve()).lower()
        if key not in seen:
            seen.add(key)
            unique_candidates.append(p)

    if not unique_candidates:
        raise FileNotFoundError(
            f"No cell-to-metacell mapping found for dataset={dataset}"
        )

    scored = []
    for p in unique_candidates:
        overlap = len(_mapping_metacell_ids(p) & trajectory_nodes)
        scored.append(
            (
                overlap,
                _version_score(p.parent),
                -len(str(p)),
                p,
            )
        )

    scored.sort(
        key=lambda x: (
            -x[0],
            -x[1],
            -x[2],
            str(x[3]).lower(),
        )
    )

    print(
        "[INFO] Cell-map candidates ranked by overlap with selected trajectory nodes:"
    )
    for overlap, version, _, p in scored[:12]:
        print(
            f"  overlap={overlap:>3}/{len(trajectory_nodes):<3} "
            f"version_score={version:<3}  {p}"
        )

    best_overlap, _, _, best_path = scored[0]
    if best_overlap == 0:
        raise ValueError(
            "No candidate cell-to-metacell mapping overlaps the selected trajectory nodes."
        )
    return best_path


def load_cell_map(path: Path) -> pd.DataFrame:
    df = _read_csv(path)

    cell_col = _first_existing_column(
        df,
        [
            "cell_name",
            "cell_id",
            "barcode",
            "obs_name",
            "cell",
        ],
    )
    mc_col = _first_existing_column(
        df,
        [
            "metacell_id",
            "metacell",
            "metacell_name",
            "cluster_id",
        ],
    )

    if cell_col is None or mc_col is None:
        raise KeyError(
            f"Could not detect mapping columns in {path}. Columns: {list(df.columns)}"
        )

    out = df[[cell_col, mc_col]].copy()
    out.columns = ["cell_name", "metacell_id"]
    out["cell_name"] = out["cell_name"].astype(str)
    out["metacell_id"] = out["metacell_id"].astype(str)
    return out.drop_duplicates()


# ---------------------------------------------------------------------
# Final Truth-First trajectory parsing
# ---------------------------------------------------------------------

def load_final_edges(
    results_dir: Path,
    explicit_edge_file: Optional[Path] = None,
) -> pd.DataFrame:
    path = Path(explicit_edge_file) if explicit_edge_file is not None else results_dir / "final_selected_backbone_tree_edges.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing final edge file: {path}")

    df = _read_csv(path)
    if "root_id" not in df.columns:
        raise KeyError(
            f"{path} has no 'root_id' column."
        )
    return df


def choose_roots(
    edges: pd.DataFrame,
    root_names: Optional[List[str]],
) -> List[str]:
    available = sorted(
        edges["root_id"].dropna().astype(str).unique().tolist()
    )

    if root_names:
        missing = [r for r in root_names if r not in available]
        if missing:
            raise ValueError(
                f"Requested roots not found: {missing}. "
                f"Available roots: {available}"
            )
        return list(root_names)

    return available


def build_nodes_for_root(
    root_edges: pd.DataFrame,
    root_name: str,
) -> pd.DataFrame:
    s_col = _first_existing_column(
        root_edges,
        ["source_name", "source"],
    )
    t_col = _first_existing_column(
        root_edges,
        ["target_name", "target"],
    )

    if s_col is None or t_col is None:
        raise KeyError(
            "Could not detect source/target node columns in final edge table."
        )

    ps_col = _first_existing_column(
        root_edges,
        [
            "pseudotime_source",
            "source_pseudotime",
        ],
    )
    pt_col = _first_existing_column(
        root_edges,
        [
            "pseudotime_target",
            "target_pseudotime",
        ],
    )

    rows = []
    for _, r in root_edges.iterrows():
        source = str(r[s_col])
        target = str(r[t_col])

        source_pt = (
            pd.to_numeric(
                pd.Series([r[ps_col]]),
                errors="coerce",
            ).iloc[0]
            if ps_col
            else np.nan
        )
        target_pt = (
            pd.to_numeric(
                pd.Series([r[pt_col]]),
                errors="coerce",
            ).iloc[0]
            if pt_col
            else np.nan
        )

        rows.append(
            {
                "node": source,
                "pseudotime": source_pt,
            }
        )
        rows.append(
            {
                "node": target,
                "pseudotime": target_pt,
            }
        )

    nodes = (
        pd.DataFrame(rows)
        .groupby("node", as_index=False)["pseudotime"]
        .min()
    )

    graph = nx.DiGraph()
    for _, r in root_edges.iterrows():
        graph.add_edge(
            str(r[s_col]),
            str(r[t_col]),
        )

    if nodes["pseudotime"].isna().any():
        dist = nx.single_source_shortest_path_length(
            graph,
            root_name,
        )
        max_dist = max(dist.values()) if dist else 1
        fallback = nodes["node"].map(
            lambda x: dist.get(x, np.nan) / max(max_dist, 1)
        )
        nodes["pseudotime"] = nodes["pseudotime"].fillna(fallback)

    pt_min = float(nodes["pseudotime"].min())
    pt_max = float(nodes["pseudotime"].max())

    if np.isfinite(pt_min) and np.isfinite(pt_max) and pt_max > pt_min:
        nodes["pt01"] = (
            nodes["pseudotime"] - pt_min
        ) / (pt_max - pt_min)
    else:
        nodes["pt01"] = 0.0

    nodes["is_root"] = (
        nodes["node"].astype(str).eq(str(root_name))
    )
    nodes["is_terminal"] = nodes["node"].map(
        lambda x: graph.out_degree(x) == 0
    )

    return nodes.sort_values(
        ["pt01", "is_root", "node"],
        ascending=[True, False, True],
    ).reset_index(drop=True)


def build_metacell_centroids(
    cell_map: pd.DataFrame,
    bg: pd.DataFrame,
) -> pd.DataFrame:
    merged = cell_map.merge(
        bg,
        on="cell_name",
        how="left",
    )

    return (
        merged.groupby("metacell_id", as_index=False)
        .agg(
            spatial_x=("spatial_x", "mean"),
            spatial_y=("spatial_y", "mean"),
            umap_x=("umap_x", "mean"),
            umap_y=("umap_y", "mean"),
            mapped_cells=("cell_name", "nunique"),
        )
    )


def attach_centroids(
    nodes: pd.DataFrame,
    centroids: pd.DataFrame,
) -> pd.DataFrame:
    out = nodes.merge(
        centroids,
        left_on="node",
        right_on="metacell_id",
        how="left",
    )

    missing = out.loc[
        out[
            [
                "spatial_x",
                "spatial_y",
                "umap_x",
                "umap_y",
            ]
        ].isna().any(axis=1),
        "node",
    ].astype(str).tolist()

    if missing:
        raise ValueError(
            "Missing trajectory-node centroids:\n  "
            + ", ".join(missing)
        )
    return out


def build_active_cells(
    cell_map: pd.DataFrame,
    bg: pd.DataFrame,
    nodes: pd.DataFrame,
) -> pd.DataFrame:
    node_pt = nodes[
        [
            "node",
            "pseudotime",
            "pt01",
        ]
    ].rename(columns={"node": "metacell_id"})

    active = (
        cell_map.merge(
            node_pt,
            on="metacell_id",
            how="inner",
        )
        .merge(
            bg,
            on="cell_name",
            how="inner",
        )
        .drop_duplicates("cell_name")
    )
    return active


# ---------------------------------------------------------------------
# Arrow / plotting
# ---------------------------------------------------------------------

def setup_axis(ax: plt.Axes) -> None:
    ax.set_facecolor("white")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def draw_context_background(
    ax: plt.Axes,
    bg: pd.DataFrame,
    xcol: str,
    ycol: str,
    *,
    max_points: int,
    size: float,
    alpha: float,
    seed: int,
) -> None:
    sampled = _sample_df(
        bg,
        max_points,
        seed,
    )

    ax.scatter(
        sampled[xcol],
        sampled[ycol],
        s=size,
        c=LIGHT_GREY,
        alpha=alpha,
        linewidths=0,
        rasterized=True,
        zorder=0,
    )


def draw_pseudotime_footprint(
    ax: plt.Axes,
    active: pd.DataFrame,
    xcol: str,
    ycol: str,
    root_color: str,
    *,
    max_points: int,
    size: float,
    alpha: float,
    seed: int,
) -> None:
    if active.empty:
        return

    sampled = _sample_df(
        active,
        max_points,
        seed,
    )

    colors = [
        shade_root_color(
            root_color,
            float(t),
        )
        for t in sampled["pt01"].to_numpy(float)
    ]

    ax.scatter(
        sampled[xcol],
        sampled[ycol],
        s=size,
        c=colors,
        alpha=alpha,
        linewidths=0,
        rasterized=True,
        zorder=2,
    )


def draw_shared_footprint(
    ax: plt.Axes,
    active: pd.DataFrame,
    xcol: str,
    ycol: str,
    *,
    max_points: int,
    size: float,
    alpha: float,
    seed: int,
) -> None:
    if active.empty:
        return

    sampled = _sample_df(
        active,
        max_points,
        seed,
    )

    # shared pseudotime is already mean pt01 across participating roots
    colors = [
        _blend("#4B5563", "#E5E7EB", float(t) ** 0.75)
        for t in sampled["shared_pt01"].to_numpy(float)
    ]

    ax.scatter(
        sampled[xcol],
        sampled[ycol],
        s=size,
        c=colors,
        alpha=alpha,
        linewidths=0,
        rasterized=True,
        zorder=1.5,
    )



def _trajectory_graph_from_edges(
    root_edges: pd.DataFrame,
) -> nx.Graph:
    """Build an undirected tree/forest view of the final trajectory edges."""
    s_col = _first_existing_column(
        root_edges,
        ["source_name", "source"],
    )
    t_col = _first_existing_column(
        root_edges,
        ["target_name", "target"],
    )
    if s_col is None or t_col is None:
        raise KeyError(
            "Could not detect source/target node columns in final edge table."
        )

    graph = nx.Graph()
    for _, row in root_edges.iterrows():
        graph.add_edge(
            str(row[s_col]),
            str(row[t_col]),
        )
    return graph


def _terminal_feature_matrix(
    terminal_nodes: List[str],
    nodes: pd.DataFrame,
) -> np.ndarray:
    """
    Combined spatial + UMAP coordinates for diversity sampling.
    Each coordinate block is robustly scaled so neither panel dominates.
    """
    pos = nodes.set_index("node")
    blocks = []
    for cols in [
        ["spatial_x", "spatial_y"],
        ["umap_x", "umap_y"],
    ]:
        arr = pos.loc[terminal_nodes, cols].to_numpy(float)
        med = np.nanmedian(arr, axis=0)
        q25 = np.nanpercentile(arr, 25, axis=0)
        q75 = np.nanpercentile(arr, 75, axis=0)
        scale = q75 - q25
        scale[~np.isfinite(scale) | (scale <= 1e-9)] = 1.0
        arr = (arr - med) / scale
        blocks.append(arr)
    return np.concatenate(blocks, axis=1)


def _select_representative_terminals(
    graph: nx.Graph,
    root_id: str,
    nodes: pd.DataFrame,
    max_terminals: int,
) -> List[str]:
    """
    Select terminal branches that are both late in pseudotime and geometrically
    diverse across spatial + UMAP coordinates.
    """
    leaves = [
        str(n)
        for n in graph.nodes
        if str(n) != str(root_id)
        and graph.degree(n) <= 1
    ]
    if not leaves:
        return []

    node_index = nodes.set_index("node")
    leaves = [n for n in leaves if n in node_index.index]
    if not leaves:
        return []

    if len(leaves) <= max_terminals:
        return sorted(
            leaves,
            key=lambda n: float(node_index.loc[n, "pt01"]),
        )

    features = _terminal_feature_matrix(leaves, nodes)
    pt = np.array(
        [float(node_index.loc[n, "pt01"]) for n in leaves],
        dtype=float,
    )

    # Start from the latest terminal.
    selected = [int(np.nanargmax(pt))]

    while len(selected) < min(max_terminals, len(leaves)):
        remaining = [i for i in range(len(leaves)) if i not in selected]
        if not remaining:
            break

        # Farthest-point diversity with a mild late-pseudotime preference.
        best_idx = None
        best_score = -np.inf
        for i in remaining:
            d = np.linalg.norm(
                features[selected] - features[i],
                axis=1,
            )
            min_dist = float(np.nanmin(d)) if len(d) else 0.0
            score = min_dist + 0.30 * float(pt[i])
            if score > best_score:
                best_score = score
                best_idx = i

        if best_idx is None:
            break
        selected.append(best_idx)

    chosen = [leaves[i] for i in selected]
    return sorted(
        chosen,
        key=lambda n: float(node_index.loc[n, "pt01"]),
    )


def _build_skeleton_segments(
    root_edges: pd.DataFrame,
    nodes: pd.DataFrame,
    root_id: str,
    max_terminals: int,
) -> List[List[str]]:
    """
    Build a simplified topology-preserving skeleton:
    1. choose representative terminal leaves;
    2. take the union of real root-to-terminal paths in the final tree;
    3. compress degree-2 chains into drawable polyline segments.
    """
    graph = _trajectory_graph_from_edges(root_edges)
    root_id = str(root_id)
    if root_id not in graph:
        return []

    selected_terminals = _select_representative_terminals(
        graph,
        root_id,
        nodes,
        max_terminals=max_terminals,
    )
    if not selected_terminals:
        return []

    selected_edges = set()
    selected_nodes = {root_id}
    for terminal in selected_terminals:
        try:
            path = nx.shortest_path(
                graph,
                source=root_id,
                target=terminal,
            )
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            continue

        selected_nodes.update(path)
        for u, v in zip(path[:-1], path[1:]):
            selected_edges.add(
                tuple(sorted((str(u), str(v))))
            )

    skel = nx.Graph()
    skel.add_nodes_from(selected_nodes)
    skel.add_edges_from(selected_edges)

    if skel.number_of_edges() == 0:
        return []

    key_nodes = {
        str(n)
        for n in skel.nodes
        if str(n) == root_id
        or skel.degree(n) != 2
    }

    node_index = nodes.set_index("node")
    visited_edges = set()
    segments: List[List[str]] = []

    for start in sorted(key_nodes):
        for neighbor in skel.neighbors(start):
            edge_key = tuple(sorted((str(start), str(neighbor))))
            if edge_key in visited_edges:
                continue

            path = [str(start), str(neighbor)]
            visited_edges.add(edge_key)
            prev = str(start)
            current = str(neighbor)

            while current not in key_nodes:
                next_nodes = [
                    str(x)
                    for x in skel.neighbors(current)
                    if str(x) != prev
                ]
                if not next_nodes:
                    break
                nxt = next_nodes[0]
                visited_edges.add(
                    tuple(sorted((current, nxt)))
                )
                path.append(nxt)
                prev, current = current, nxt

            # Orient early -> late using actual pseudotime.
            if (
                path[0] in node_index.index
                and path[-1] in node_index.index
                and float(node_index.loc[path[0], "pt01"])
                > float(node_index.loc[path[-1], "pt01"])
            ):
                path = list(reversed(path))

            segments.append(path)

    return segments


def _smooth_polyline(
    xy: np.ndarray,
    passes: int = 2,
) -> np.ndarray:
    """Simple endpoint-preserving moving-average smoothing."""
    arr = np.asarray(xy, dtype=float)
    if len(arr) < 4:
        return arr

    out = arr.copy()
    for _ in range(max(0, int(passes))):
        sm = out.copy()
        sm[1:-1] = (
            0.25 * out[:-2]
            + 0.50 * out[1:-1]
            + 0.25 * out[2:]
        )
        out = sm
    return out


def _draw_arrowhead_on_polyline(
    ax: plt.Axes,
    xy: np.ndarray,
    color: str,
    *,
    alpha: float,
    mutation_scale: float,
    linewidth: float,
) -> None:
    if len(xy) < 2:
        return

    # Put one arrowhead near the end of each major skeleton segment.
    idx1 = max(0, int(round(0.68 * (len(xy) - 1))))
    idx2 = max(idx1 + 1, int(round(0.92 * (len(xy) - 1))))
    idx2 = min(idx2, len(xy) - 1)
    if idx1 >= idx2:
        idx1 = max(0, len(xy) - 2)
        idx2 = len(xy) - 1

    p0 = xy[idx1]
    p1 = xy[idx2]
    if float(np.linalg.norm(p1 - p0)) <= 1e-9:
        return

    # White halo for readability.
    halo = FancyArrowPatch(
        (p0[0], p0[1]),
        (p1[0], p1[1]),
        arrowstyle="-|>",
        mutation_scale=mutation_scale + 2.0,
        linewidth=linewidth + 1.7,
        color="white",
        alpha=0.90,
        shrinkA=0,
        shrinkB=0,
        zorder=4.8,
    )
    ax.add_patch(halo)

    arrow = FancyArrowPatch(
        (p0[0], p0[1]),
        (p1[0], p1[1]),
        arrowstyle="-|>",
        mutation_scale=mutation_scale,
        linewidth=linewidth,
        color=color,
        alpha=alpha,
        shrinkA=0,
        shrinkB=0,
        zorder=5.0,
    )
    ax.add_patch(arrow)


def draw_simplified_trajectory_skeleton(
    ax: plt.Axes,
    root_edges: pd.DataFrame,
    nodes: pd.DataFrame,
    root_id: str,
    xcol: str,
    ycol: str,
    root_color: str,
    *,
    max_terminals: int,
    linewidth: float,
    alpha: float,
    arrow_head_size: float,
    smooth_passes: int,
) -> None:
    """
    Draw a sparse branched skeleton derived from the actual final edge table.
    No invented topology and no node-by-node spaghetti.
    """
    segments = _build_skeleton_segments(
        root_edges,
        nodes,
        root_id,
        max_terminals=max_terminals,
    )
    if not segments:
        return

    pos = nodes.set_index("node")[[xcol, ycol]].to_dict("index")

    for segment in segments:
        if any(node not in pos for node in segment):
            continue
        xy = np.asarray(
            [
                [pos[node][xcol], pos[node][ycol]]
                for node in segment
            ],
            dtype=float,
        )
        if len(xy) < 2:
            continue

        xy = _smooth_polyline(
            xy,
            passes=smooth_passes,
        )

        # White halo below colored skeleton.
        ax.plot(
            xy[:, 0],
            xy[:, 1],
            color="white",
            linewidth=linewidth + 2.4,
            alpha=0.92,
            solid_capstyle="round",
            solid_joinstyle="round",
            zorder=4.2,
        )
        ax.plot(
            xy[:, 0],
            xy[:, 1],
            color=root_color,
            linewidth=linewidth,
            alpha=alpha,
            solid_capstyle="round",
            solid_joinstyle="round",
            zorder=4.4,
        )

        _draw_arrowhead_on_polyline(
            ax,
            xy,
            root_color,
            alpha=alpha,
            mutation_scale=arrow_head_size,
            linewidth=max(1.0, linewidth * 0.90),
        )


def direction_endpoints(
    nodes: pd.DataFrame,
    xcol: str,
    ycol: str,
    *,
    early_q: float = 0.20,
    late_q: float = 0.80,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """
    One global direction cue:
    early-pseudotime centroid -> late-pseudotime centroid.

    Equal weight is given to metacell nodes rather than raw cells, avoiding
    domination by metacell size.
    """
    if nodes.empty:
        return None

    early = nodes.loc[nodes["pt01"] <= early_q]
    late = nodes.loc[nodes["pt01"] >= late_q]

    if early.empty:
        early = nodes.nsmallest(max(1, min(3, len(nodes))), "pt01")
    if late.empty:
        late = nodes.nlargest(max(1, min(3, len(nodes))), "pt01")

    p0 = early[[xcol, ycol]].mean().to_numpy(float)
    p1 = late[[xcol, ycol]].mean().to_numpy(float)

    if not (
        np.isfinite(p0).all()
        and np.isfinite(p1).all()
    ):
        return None

    if float(np.linalg.norm(p1 - p0)) <= 1e-9:
        return None

    return p0, p1


def draw_global_direction_arrow(
    ax: plt.Axes,
    nodes: pd.DataFrame,
    xcol: str,
    ycol: str,
    root_color: str,
    *,
    alpha: float = 0.92,
    linewidth: float = 2.8,
    mutation_scale: float = 17.0,
) -> None:
    ends = direction_endpoints(
        nodes,
        xcol,
        ycol,
    )
    if ends is None:
        return

    p0, p1 = ends

    # White halo for visibility on dense backgrounds.
    halo = FancyArrowPatch(
        (p0[0], p0[1]),
        (p1[0], p1[1]),
        arrowstyle="-|>",
        mutation_scale=mutation_scale + 3.0,
        linewidth=linewidth + 2.2,
        color="white",
        alpha=0.92,
        shrinkA=3,
        shrinkB=3,
        zorder=4.0,
    )
    ax.add_patch(halo)

    arrow = FancyArrowPatch(
        (p0[0], p0[1]),
        (p1[0], p1[1]),
        arrowstyle="-|>",
        mutation_scale=mutation_scale,
        linewidth=linewidth,
        color=root_color,
        alpha=alpha,
        shrinkA=3,
        shrinkB=3,
        zorder=4.2,
    )
    ax.add_patch(arrow)


def draw_root_star(
    ax: plt.Axes,
    nodes: pd.DataFrame,
    xcol: str,
    ycol: str,
    root_color: str,
    *,
    size: float = 190,
) -> None:
    root = nodes.loc[nodes["is_root"]]
    if root.empty:
        return

    row = root.iloc[0]
    ax.scatter(
        [row[xcol]],
        [row[ycol]],
        s=size,
        marker="*",
        c=[root_color],
        edgecolors="black",
        linewidths=1.0,
        zorder=5,
    )


def set_zoom(
    ax: plt.Axes,
    nodes: pd.DataFrame,
    xcol: str,
    ycol: str,
    *,
    margin_frac: float,
    invert_y: bool,
) -> None:
    xmin = float(nodes[xcol].min())
    xmax = float(nodes[xcol].max())
    ymin = float(nodes[ycol].min())
    ymax = float(nodes[ycol].max())

    xr = max(xmax - xmin, 1e-6)
    yr = max(ymax - ymin, 1e-6)

    ax.set_xlim(
        xmin - margin_frac * xr,
        xmax + margin_frac * xr,
    )
    ax.set_ylim(
        ymin - margin_frac * yr,
        ymax + margin_frac * yr,
    )

    if invert_y:
        ax.invert_yaxis()


def add_pseudotime_colorbar(
    fig: plt.Figure,
    ax: plt.Axes,
    root_color: str,
    *,
    label: str = "Pseudotime: dark = early → light = late",
    ticklabels: Tuple[str, str] = ("early", "late"),
) -> None:
    bbox = ax.get_position()
    cax = fig.add_axes(
        [
            bbox.x0 + 0.12 * bbox.width,
            bbox.y0 - 0.055,
            0.76 * bbox.width,
            0.018,
        ]
    )
    cb = mpl.colorbar.ColorbarBase(
        cax,
        cmap=root_cmap(root_color),
        norm=mpl.colors.Normalize(0.0, 1.0),
        orientation="horizontal",
    )
    cb.set_ticks([0.0, 1.0])
    cb.set_ticklabels(list(ticklabels))
    cb.ax.tick_params(labelsize=8, length=0)
    cb.set_label(
        label,
        fontsize=9,
        color=MUTED,
        labelpad=3,
    )


# ---------------------------------------------------------------------
# Overview decomposition
# ---------------------------------------------------------------------

def node_membership_by_root(
    nodes_by_root: Dict[str, pd.DataFrame],
) -> Tuple[
    Dict[str, set[str]],
    set[str],
    Dict[str, float],
]:
    node_to_roots: Dict[str, List[str]] = {}
    pt_lookup: Dict[str, Dict[str, float]] = {}

    for root_id, nodes in nodes_by_root.items():
        pt_lookup[root_id] = {}
        for _, row in nodes.iterrows():
            node = str(row["node"])
            node_to_roots.setdefault(node, []).append(root_id)
            pt_lookup[root_id][node] = float(row["pt01"])

    shared_nodes = {
        node
        for node, roots in node_to_roots.items()
        if len(set(roots)) >= 2
    }

    unique_by_root: Dict[str, set[str]] = {}
    for root_id in nodes_by_root:
        unique_by_root[root_id] = (
            set(pt_lookup[root_id].keys())
            - shared_nodes
        )

    shared_pt: Dict[str, float] = {}
    for node in shared_nodes:
        vals = [
            pt_lookup[root_id][node]
            for root_id in node_to_roots[node]
            if node in pt_lookup[root_id]
        ]
        if vals:
            shared_pt[node] = float(np.mean(vals))

    return unique_by_root, shared_nodes, shared_pt


def active_cells_for_node_set(
    cell_map: pd.DataFrame,
    bg: pd.DataFrame,
    node_set: set[str],
    pt_map: Dict[str, float],
    pt_col_name: str,
) -> pd.DataFrame:
    if not node_set:
        return pd.DataFrame()

    node_table = pd.DataFrame(
        {
            "metacell_id": list(node_set),
            pt_col_name: [
                float(pt_map.get(node, 0.5))
                for node in node_set
            ],
        }
    )

    return (
        cell_map.merge(
            node_table,
            on="metacell_id",
            how="inner",
        )
        .merge(
            bg,
            on="cell_name",
            how="inner",
        )
        .drop_duplicates("cell_name")
    )


# ---------------------------------------------------------------------
# Plot builders
# ---------------------------------------------------------------------

def draw_single_root_panel(
    ax: plt.Axes,
    bg: pd.DataFrame,
    active: pd.DataFrame,
    nodes: pd.DataFrame,
    root_edges: pd.DataFrame,
    root_id: str,
    xcol: str,
    ycol: str,
    root_color: str,
    title: str,
    args: argparse.Namespace,
    *,
    spatial: bool,
) -> None:
    setup_axis(ax)

    draw_context_background(
        ax,
        bg,
        xcol,
        ycol,
        max_points=(
            args.spatial_max_background_points
            if spatial
            else args.max_background_points
        ),
        size=(
            args.spatial_background_size
            if spatial
            else args.background_size
        ),
        alpha=args.background_alpha,
        seed=args.random_state + (4000 if spatial else 0),
    )

    draw_pseudotime_footprint(
        ax,
        active,
        xcol,
        ycol,
        root_color,
        max_points=(
            args.spatial_max_active_points
            if spatial
            else args.max_active_points
        ),
        size=(
            args.spatial_active_size
            if spatial
            else args.active_size
        ),
        alpha=args.active_alpha,
        seed=args.random_state + (9000 if spatial else 5000),
    )

    draw_simplified_trajectory_skeleton(
        ax,
        root_edges,
        nodes,
        root_id,
        xcol,
        ycol,
        root_color,
        max_terminals=args.max_skeleton_terminals_detail,
        linewidth=args.skeleton_lw,
        alpha=args.skeleton_alpha,
        arrow_head_size=args.skeleton_arrow_head_size,
        smooth_passes=args.skeleton_smooth_passes,
    )

    draw_root_star(
        ax,
        nodes,
        xcol,
        ycol,
        root_color,
        size=args.root_size,
    )

    set_zoom(
        ax,
        nodes,
        xcol,
        ycol,
        margin_frac=(
            args.spatial_zoom_margin
            if spatial
            else args.umap_zoom_margin
        ),
        invert_y=(
            args.invert_spatial_y
            if spatial
            else False
        ),
    )

    ax.set_title(
        title,
        loc="left",
        fontsize=12.5,
        weight="semibold",
        color=INK,
    )

    ax.text(
        0.985,
        0.02,
        (
            "graph distance: low → high · candidate skeleton"
            if bool(getattr(args, "structure_only", False))
            else "dark = early · light = late · skeleton = major branches · arrowheads = direction"
        ),
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.2,
        color=MUTED,
    )


def draw_overview_panel(
    ax: plt.Axes,
    bg: pd.DataFrame,
    cell_map: pd.DataFrame,
    nodes_by_root: Dict[str, pd.DataFrame],
    edges_by_root: Dict[str, pd.DataFrame],
    root_ids: List[str],
    root_colors: Dict[str, str],
    xcol: str,
    ycol: str,
    title: str,
    args: argparse.Namespace,
    *,
    spatial: bool,
) -> None:
    setup_axis(ax)

    draw_context_background(
        ax,
        bg,
        xcol,
        ycol,
        max_points=(
            args.spatial_max_background_points
            if spatial
            else args.max_background_points
        ),
        size=(
            args.spatial_background_size
            if spatial
            else args.background_size
        ),
        alpha=args.background_alpha,
        seed=args.random_state + (4000 if spatial else 0),
    )

    unique_by_root, shared_nodes, shared_pt = (
        node_membership_by_root(nodes_by_root)
    )

    # Shared trajectory context first.
    if shared_nodes:
        shared_cells = active_cells_for_node_set(
            cell_map,
            bg,
            shared_nodes,
            shared_pt,
            "shared_pt01",
        )
        draw_shared_footprint(
            ax,
            shared_cells,
            xcol,
            ycol,
            max_points=max(
                5000,
                int(
                    (
                        args.spatial_max_active_points
                        if spatial
                        else args.max_active_points
                    )
                    * 0.75
                ),
            ),
            size=(
                args.spatial_active_size
                if spatial
                else args.active_size
            ),
            alpha=min(args.shared_alpha, 0.60),
            seed=args.random_state + 9300,
        )

    # Root-specific cells.
    for i, root_id in enumerate(root_ids):
        nodes = nodes_by_root[root_id]
        pt_map = dict(
            zip(
                nodes["node"].astype(str),
                nodes["pt01"].astype(float),
            )
        )

        unique_cells = active_cells_for_node_set(
            cell_map,
            bg,
            unique_by_root.get(root_id, set()),
            pt_map,
            "pt01",
        )

        draw_pseudotime_footprint(
            ax,
            unique_cells,
            xcol,
            ycol,
            root_colors[root_id],
            max_points=(
                args.spatial_max_active_points
                if spatial
                else args.max_active_points
            ),
            size=(
                args.spatial_active_size
                if spatial
                else args.active_size
            ),
            alpha=args.active_alpha,
            seed=args.random_state + 1100 + i * 37,
        )

    # One arrow + root star per trajectory.
    for root_id in root_ids:
        nodes = nodes_by_root[root_id]

        draw_simplified_trajectory_skeleton(
            ax,
            edges_by_root[root_id],
            nodes,
            root_id,
            xcol,
            ycol,
            root_colors[root_id],
            max_terminals=args.max_skeleton_terminals_overview,
            linewidth=args.skeleton_lw_overview,
            alpha=args.skeleton_alpha,
            arrow_head_size=args.skeleton_arrow_head_size_overview,
            smooth_passes=args.skeleton_smooth_passes,
        )

        draw_root_star(
            ax,
            nodes,
            xcol,
            ycol,
            root_colors[root_id],
            size=args.root_size,
        )

    if spatial and args.invert_spatial_y:
        ax.invert_yaxis()

    ax.set_title(
        title,
        loc="left",
        fontsize=13.0,
        weight="semibold",
        color=INK,
    )

    ax.text(
        0.985,
        0.02,
        (
            "graph distance: low → high · shared gray · candidate skeleton"
            if bool(getattr(args, "structure_only", False))
            else "root hue · dark = early · light = late · gray = shared · skeleton = major branches"
        ),
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.0,
        color=MUTED,
    )


def build_overview_figure(
    dataset: str,
    bg: pd.DataFrame,
    cell_map: pd.DataFrame,
    nodes_by_root: Dict[str, pd.DataFrame],
    edges_by_root: Dict[str, pd.DataFrame],
    root_ids: List[str],
    root_colors: Dict[str, str],
    args: argparse.Namespace,
) -> plt.Figure:
    fig = plt.figure(
        figsize=(15.8, 7.3),
        facecolor="white",
    )

    gs = GridSpec(
        1,
        3,
        figure=fig,
        width_ratios=[
            1.1,
            1.1,
            0.72,
        ],
        wspace=0.09,
    )

    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[0, 2])

    draw_overview_panel(
        ax1,
        bg,
        cell_map,
        nodes_by_root,
        edges_by_root,
        root_ids,
        root_colors,
        "spatial_x",
        "spatial_y",
        "A  Spatial overview",
        args,
        spatial=True,
    )

    draw_overview_panel(
        ax2,
        bg,
        cell_map,
        nodes_by_root,
        edges_by_root,
        root_ids,
        root_colors,
        "umap_x",
        "umap_y",
        "B  Raw-cell UMAP overview",
        args,
        spatial=False,
    )

    ax3.axis("off")

    structure_only = bool(getattr(args, "structure_only", False))
    lines = [
        "CANDIDATE STRUCTURES" if structure_only else "TRAJECTORIES",
        "------------",
    ]
    for i, root_id in enumerate(root_ids):
        n = nodes_by_root[root_id]
        lines.append(
            f"{chr(65+i)}  {root_id:<8} "
            f"nodes={len(n):<4} "
            f"terminals={int(n['is_terminal'].sum())}"
        )

    lines += [
        "",
        "VISUAL GRAMMAR",
        "--------------",
        "light gray = background context" if structure_only else "light gray = non-trajectory context",
        "trajectory hue = structural-root-specific footprint",
        "dark = lower graph distance" if structure_only else "dark = earlier pseudotime",
        "light = higher graph distance" if structure_only else "light = later pseudotime",
        "neutral gray = shared footprint",
        "star = inferred structural root",
        "skeleton = simplified major branches",
        "arrowheads = graph orientation only" if structure_only else "arrowheads = progression direction",
        "",
        "TRUTH-FIRST CAUTION" if structure_only else "NOTE",
        "-------------------" if structure_only else "----",
        "All candidate edges failed the trajectory" if structure_only else "Skeletons are derived from real final",
        "truth gate; this is structure-only." if structure_only else "root-to-terminal paths and retain only",
        "No differentiation, transition or causal" if structure_only else "representative major branches.",
        "process may be inferred from arrows." if structure_only else "They do not replace the complete topology",
        "Labels describe endpoint context only." if structure_only else "stored in the final edge table.",
    ]

    ax3.text(
        0.02,
        0.98,
        "\n".join(lines),
        ha="left",
        va="top",
        fontsize=9.7,
        family="monospace",
        linespacing=1.25,
        color=INK,
    )

    handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="-",
            color=root_colors[root_id],
            markerfacecolor=root_colors[root_id],
            markeredgecolor="black",
            linewidth=2.2,
            markersize=7,
            label=f"{chr(65+i)}: {root_id}",
        )
        for i, root_id in enumerate(root_ids)
    ]

    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.38, 0.02),
        ncol=min(4, len(handles)),
        frameon=False,
        fontsize=10,
        title="Candidate structures" if structure_only else "Trajectories",
        title_fontsize=10.5,
    )

    fig.suptitle(
        (
            f"{dataset} | Structure-only candidate footprints (trajectory gate failed)"
            if structure_only
            else f"{dataset} | Truth-First pseudotime footprints and simplified trajectory skeletons"
        ),
        fontsize=16.2,
        weight="semibold",
        y=0.985,
        color=INK,
    )

    fig.subplots_adjust(
        left=0.03,
        right=0.985,
        top=0.91,
        bottom=0.12,
    )

    return fig


def build_single_root_figure(
    dataset: str,
    root_id: str,
    letter: str,
    root_color: str,
    bg: pd.DataFrame,
    active: pd.DataFrame,
    nodes: pd.DataFrame,
    edges: pd.DataFrame,
    args: argparse.Namespace,
) -> plt.Figure:
    fig = plt.figure(
        figsize=(15.8, 7.3),
        facecolor="white",
    )

    gs = GridSpec(
        1,
        3,
        figure=fig,
        width_ratios=[
            1.1,
            1.1,
            0.72,
        ],
        wspace=0.09,
    )

    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[0, 2])

    structure_only = bool(getattr(args, "structure_only", False))
    draw_single_root_panel(
        ax1,
        bg,
        active,
        nodes,
        edges,
        root_id,
        "spatial_x",
        "spatial_y",
        root_color,
        "A  Spatial candidate-structure footprint" if structure_only else "A  Spatial pseudotime footprint",
        args,
        spatial=True,
    )

    draw_single_root_panel(
        ax2,
        bg,
        active,
        nodes,
        edges,
        root_id,
        "umap_x",
        "umap_y",
        root_color,
        "B  Raw-cell UMAP candidate-structure footprint" if structure_only else "B  Raw-cell UMAP pseudotime footprint",
        args,
        spatial=False,
    )

    ax3.axis("off")
    lines = [
        f"CANDIDATE STRUCTURE {letter}" if structure_only else f"TRAJECTORY {letter}",
        "------------",
        f"Structural root: {root_id}",
        f"Nodes: {len(nodes)}",
        f"Edges: {len(edges)}",
        f"Terminals: {int(nodes['is_terminal'].sum())}",
        f"Mapped raw cells: {len(active):,}",
        "",
        "VISUAL GRAMMAR",
        "--------------",
        "light gray = background context" if structure_only else "light gray = non-trajectory context",
        "dark = lower graph distance" if structure_only else "dark = earlier pseudotime",
        "light = higher graph distance" if structure_only else "light = later pseudotime",
        "star = inferred structural root",
        "skeleton = simplified major branches",
        "arrowheads = graph orientation only" if structure_only else "arrowheads = progression direction",
        "",
        "INTERPRETATION CAUTION",
        "----------------------",
        "All candidate edges failed the trajectory" if structure_only else "The skeleton is derived from the real",
        "truth gate; this is structure-only." if structure_only else "final tree and retains representative",
        "Arrows show graph orientation only." if structure_only else "root-to-terminal branches only.",
        "Do not infer differentiation, transition" if structure_only else "It is a readable summary, not a replacement",
        "or causality from this panel." if structure_only else "for the full final topology.",
    ]

    ax3.text(
        0.02,
        0.98,
        "\n".join(lines),
        ha="left",
        va="top",
        fontsize=9.8,
        family="monospace",
        linespacing=1.25,
        color=INK,
    )

    add_pseudotime_colorbar(
        fig,
        ax1,
        root_color,
        label=(
            "Normalized graph distance (unvalidated): dark = low → light = high"
            if structure_only
            else "Pseudotime: dark = early → light = late"
        ),
        ticklabels=("low", "high") if structure_only else ("early", "late"),
    )

    fig.suptitle(
        f"{dataset} | {'Candidate structure' if structure_only else 'Trajectory'} {letter}: {root_id} | "
        f"{len(nodes)} nodes / {len(edges)} edges",
        fontsize=16.2,
        weight="semibold",
        y=0.985,
        color=INK,
    )

    fig.subplots_adjust(
        left=0.03,
        right=0.985,
        top=0.91,
        bottom=0.13,
    )

    return fig


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Truth-First pseudotime-footprint visualization: "
            "dark-to-light raw-cell footprints + simplified branched trajectory skeletons."
        )
    )

    parser.add_argument(
        "--project-root",
        required=True,
        help="NicheForest project root.",
    )
    parser.add_argument(
        "--dataset",
        required=True,
        help="Dataset name, e.g. xenium_breast.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Output directory.",
    )
    parser.add_argument(
        "--results-dir",
        default=None,
        help=(
            "Optional authoritative dataset result directory. Recommended: "
            "outputs/tme_v7_4_3_3_anchor_bridge_all7/<dataset>."
        ),
    )
    parser.add_argument(
        "--edge-file",
        default=None,
        help="Optional explicit edge table. Use with --structure-only for unvalidated candidates.",
    )
    parser.add_argument(
        "--structure-only",
        action="store_true",
        help="Render candidate graph structure while explicitly prohibiting trajectory interpretation.",
    )
    parser.add_argument(
        "--mapping-path",
        default=None,
        help="Optional authoritative cell-to-metacell mapping CSV.",
    )
    parser.add_argument(
        "--root-names",
        nargs="*",
        default=None,
        help="Optional final root IDs; otherwise all roots in the final edge table are used.",
    )
    parser.add_argument(
        "--invert-spatial-y",
        action="store_true",
    )

    parser.add_argument(
        "--max-background-points",
        type=int,
        default=55000,
    )
    parser.add_argument(
        "--spatial-max-background-points",
        type=int,
        default=65000,
    )
    parser.add_argument(
        "--max-active-points",
        type=int,
        default=24000,
    )
    parser.add_argument(
        "--spatial-max-active-points",
        type=int,
        default=28000,
    )

    parser.add_argument(
        "--background-size",
        type=float,
        default=1.4,
    )
    parser.add_argument(
        "--spatial-background-size",
        type=float,
        default=1.4,
    )
    parser.add_argument(
        "--active-size",
        type=float,
        default=3.4,
    )
    parser.add_argument(
        "--spatial-active-size",
        type=float,
        default=3.4,
    )

    parser.add_argument(
        "--background-alpha",
        type=float,
        default=0.26,
    )
    parser.add_argument(
        "--active-alpha",
        type=float,
        default=0.78,
    )
    parser.add_argument(
        "--shared-alpha",
        type=float,
        default=0.46,
    )

    parser.add_argument(
        "--max-skeleton-terminals-detail",
        type=int,
        default=8,
        help="Maximum representative terminal branches per single-tree detail panel.",
    )
    parser.add_argument(
        "--max-skeleton-terminals-overview",
        type=int,
        default=6,
        help="Maximum representative terminal branches per trajectory in overview panels.",
    )
    parser.add_argument(
        "--skeleton-lw",
        type=float,
        default=2.2,
        help="Simplified skeleton line width for single-tree detail panels.",
    )
    parser.add_argument(
        "--skeleton-lw-overview",
        type=float,
        default=1.65,
        help="Simplified skeleton line width for overview panels.",
    )
    parser.add_argument(
        "--skeleton-alpha",
        type=float,
        default=0.94,
    )
    parser.add_argument(
        "--skeleton-arrow-head-size",
        type=float,
        default=11.0,
    )
    parser.add_argument(
        "--skeleton-arrow-head-size-overview",
        type=float,
        default=8.5,
    )
    parser.add_argument(
        "--skeleton-smooth-passes",
        type=int,
        default=2,
        help="Small visual smoothing pass count for displayed skeleton polylines.",
    )

    parser.add_argument(
        "--arrow-alpha",
        type=float,
        default=0.93,
    )
    parser.add_argument(
        "--arrow-lw",
        type=float,
        default=2.8,
    )
    parser.add_argument(
        "--arrow-head-size",
        type=float,
        default=17.0,
    )
    parser.add_argument(
        "--root-size",
        type=float,
        default=190.0,
    )

    parser.add_argument(
        "--spatial-zoom-margin",
        type=float,
        default=0.30,
    )
    parser.add_argument(
        "--umap-zoom-margin",
        type=float,
        default=0.38,
    )

    parser.add_argument(
        "--dpi",
        type=int,
        default=350,
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
    )

    args = parser.parse_args()

    project_root = Path(args.project_root)
    dataset = str(args.dataset)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("[STEP 1/8] Discover bundle and raw-cell coordinates")
    bundle_dir = discover_bundle_dir(
        project_root,
        dataset,
    )
    bg = load_background_df(
        bundle_dir,
        dataset,
    )
    print(f"[BUNDLE] {bundle_dir}")
    print(f"[INFO] Raw cells with spatial+UMAP coordinates: {len(bg):,}")

    print("[STEP 2/8] Discover authoritative final Truth-First results")
    results_dir = discover_results_dir(
        project_root,
        dataset,
        explicit_results_dir=(
            Path(args.results_dir) if args.results_dir else None
        ),
    )
    if args.edge_file and not args.structure_only:
        raise ValueError("--edge-file requires --structure-only to prevent accidental trajectory claims")
    all_edges = load_final_edges(
        results_dir,
        explicit_edge_file=Path(args.edge_file) if args.edge_file else None,
    )
    root_ids = choose_roots(
        all_edges,
        args.root_names,
    )
    print(f"[RESULTS] {results_dir}")
    print(f"[EDGE TABLE] {Path(args.edge_file) if args.edge_file else results_dir / 'final_selected_backbone_tree_edges.csv'}")
    print(f"[STRUCTURE ONLY] {args.structure_only}")
    print(f"[ROOTS] {root_ids}")

    print("[STEP 3/8] Parse final per-root pseudotime")
    nodes_by_root: Dict[str, pd.DataFrame] = {}
    edges_by_root: Dict[str, pd.DataFrame] = {}
    union_nodes: set[str] = set()

    for root_id in root_ids:
        root_edges = all_edges.loc[
            all_edges["root_id"].astype(str).eq(root_id)
        ].copy()

        nodes = build_nodes_for_root(
            root_edges,
            root_id,
        )

        nodes_by_root[root_id] = nodes
        edges_by_root[root_id] = root_edges
        union_nodes.update(
            nodes["node"].astype(str).tolist()
        )

    print("[STEP 4/8] Discover current matching cell-to-metacell mapping")
    mapping_path = discover_best_cell_map(
        project_root,
        dataset,
        results_dir,
        bundle_dir,
        union_nodes,
        explicit_mapping_path=(
            Path(args.mapping_path) if args.mapping_path else None
        ),
    )
    cell_map = load_cell_map(mapping_path)
    print(f"[MAP] {mapping_path}")

    print("[STEP 5/8] Build current metacell centroids")
    centroids = build_metacell_centroids(
        cell_map,
        bg,
    )

    for root_id in root_ids:
        nodes_by_root[root_id] = attach_centroids(
            nodes_by_root[root_id],
            centroids,
        )

    print("[STEP 6/8] Build raw-cell pseudotime footprints")
    active_by_root: Dict[str, pd.DataFrame] = {}
    for root_id in root_ids:
        active_by_root[root_id] = build_active_cells(
            cell_map,
            bg,
            nodes_by_root[root_id],
        )
        print(
            f"[ACTIVE] {root_id}: "
            f"{len(active_by_root[root_id]):,} mapped raw cells"
        )

    root_colors = {
        root_id: ROOT_COLORS[i % len(ROOT_COLORS)]
        for i, root_id in enumerate(root_ids)
    }

    print("[STEP 7/8] Draw multi-root overview")
    overview = build_overview_figure(
        dataset,
        bg,
        cell_map,
        nodes_by_root,
        edges_by_root,
        root_ids,
        root_colors,
        args,
    )

    overview_png = (
        output_dir
        / f"{dataset}_pseudotime_skeleton_overview.png"
    )
    overview_pdf = (
        output_dir
        / f"{dataset}_pseudotime_skeleton_overview.pdf"
    )

    overview.savefig(
        overview_png,
        dpi=args.dpi,
        bbox_inches="tight",
        facecolor="white",
    )
    overview.savefig(
        overview_pdf,
        dpi=args.dpi,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(overview)

    print("[STEP 8/8] Draw one pseudotime-footprint figure per trajectory")
    detail_outputs = []

    for i, root_id in enumerate(root_ids):
        letter = chr(65 + i)

        fig = build_single_root_figure(
            dataset,
            root_id,
            letter,
            root_colors[root_id],
            bg,
            active_by_root[root_id],
            nodes_by_root[root_id],
            edges_by_root[root_id],
            args,
        )

        base = (
            f"{dataset}_{letter}_{root_id}"
            "_pseudotime_skeleton"
        )
        png = output_dir / f"{base}.png"
        pdf = output_dir / f"{base}.pdf"

        fig.savefig(
            png,
            dpi=args.dpi,
            bbox_inches="tight",
            facecolor="white",
        )
        fig.savefig(
            pdf,
            dpi=args.dpi,
            bbox_inches="tight",
            facecolor="white",
        )
        plt.close(fig)

        detail_outputs.append(
            (
                root_id,
                png,
                pdf,
            )
        )

    print("[DONE]")
    print(f"[OVERVIEW PNG] {overview_png}")
    print(f"[OVERVIEW PDF] {overview_pdf}")
    for root_id, png, pdf in detail_outputs:
        print(f"[DETAIL {root_id} PNG] {png}")
        print(f"[DETAIL {root_id} PDF] {pdf}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

