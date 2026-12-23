#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
Tree-tree interaction event visualization v12 for CASCAT-MR-CMI-E-Gate.

This version is representative-mechanism driven and improves the global panel:
- It does NOT force collision / promotion / inhibition to appear in every dataset.
- It selects at most one representative event per mechanism by default.
- It skips mechanisms that do not pass min_event_score.
- Panel A now tries to reuse candidate-graph output edge tables when available,
  so the global context branches match the previous candidate-graph figure much more closely.
- Root-overlapping edges are converted to a grey shared-context layer, avoiding red/blue alpha blending that looked purple.
- Each zoom panel is built on the cluster UMAP manifold, only draws the relevant
  local root-pair context, and includes a fixed schematic inset so the mechanism
  is recognizable even without long text annotations.

Main figure:
Top strip: fixed visual grammar for collision, promotion and inhibition
A: Global cluster manifold with numbered local event ROIs
B/C/D: Representative local mechanisms selected from the data

Recommended usage:
python algorithm\可视化\make_tree_tree_interaction_visualization.py ^
  --project-root D:\桌面\BASE_CASCAT ^
  --final-root D:\桌面\BASE_CASCAT\outputs\outputs ^
  --datasets GSE
"""
from __future__ import annotations

import argparse
import importlib
import math
import re
import sys
import traceback
from pathlib import Path
from types import ModuleType
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle, Ellipse
import numpy as np
import pandas as pd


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
TREE_BG = "#B7C0CC"

EVENT_COLORS = {
    "collision": "#C4543C",
    "promotion": "#2F7F5F",
    "inhibition": "#7E57A2",
}
EVENT_LABELS = {
    "collision": "collision / conflict",
    "promotion": "promotion",
    "inhibition": "inhibition",
}
ROOT_COLORS = [
    "#D1495B",
    "#2E5EAA",
    "#3E8E68",
    "#8A5FA2",
    "#D9843B",
    "#3C8FA8",
    "#C06C84",
    "#6C757D",
]


def root_color(k: int) -> str:
    return ROOT_COLORS[int(k) % len(ROOT_COLORS)]


def final_root_dir(root: Path) -> Path:
    candidates = [
        root,
        root / "outputs" / "outputs",
        root / "outputs" / "final_all7_metacell_trees_20260628",
        root / "final_all7_metacell_trees_20260628",
    ]
    for cand in candidates:
        if (cand / "trees_v6_cmi_e").is_dir() or (cand / "trees").is_dir():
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
    raise FileNotFoundError(f"No run directory found for {dataset}: {primary} / {fallback}")


def setup_project_imports(project_root: Path) -> None:
    algorithm_root = project_root / "algorithm"
    for p in [project_root, algorithm_root, algorithm_root / "建树", algorithm_root / "可视化", algorithm_root / "标签"]:
        sp = str(p)
        if sp not in sys.path:
            sys.path.insert(0, sp)


def load_cluster_modules(project_root: Path) -> tuple[ModuleType, ModuleType]:
    setup_project_imports(project_root)
    from cb_reference_cluster_cache import install_frozen_cluster_loader, prepare_numba_cache
    prepare_numba_cache(project_root)
    latent_mod = importlib.import_module("make_spatial_latent_case_series")
    cluster_mod = importlib.import_module("run_all_cb_cluster_umap_and_visualization_all7_auto_k_detailed_v2")
    install_frozen_cluster_loader(cluster_mod, project_root)
    return latent_mod, cluster_mod


def parse_dataset_arg(values: list[str]) -> list[str]:
    tokens: list[str] = []
    for value in values:
        if str(value).lower() == "all":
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


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def read_csv_if_exists(path: Path) -> pd.DataFrame:
    if not path.is_file() or path.stat().st_size == 0:
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def first_existing_csv(run_dir: Path, names: list[str]) -> tuple[pd.DataFrame, str]:
    for name in names:
        p = run_dir / name
        if p.is_file() and p.stat().st_size > 0:
            try:
                table = pd.read_csv(p)
            except pd.errors.EmptyDataError:
                continue
            if not table.empty:
                return table, name
    return pd.DataFrame(), ""


def setup_cluster_projection(
    project_root: Path,
    final_root: Path,
    dataset: str,
    args: argparse.Namespace,
) -> tuple[dict[str, Any] | None, np.ndarray | None, pd.DataFrame]:
    latent_mod, cluster_mod = load_cluster_modules(project_root)
    try:
        cluster_mod.FINAL_ROOT_OVERRIDE = final_root
    except Exception:
        pass

    cluster_spec_raw = str(args.cluster_n_clusters).strip().lower()
    cluster_spec = None if cluster_spec_raw in {"auto", "none", ""} else int(cluster_spec_raw)

    cluster_data = cluster_mod.load_cluster_inputs(
        project_root,
        dataset,
        cluster_spec,
        latent_mod,
        int(args.cluster_min_clusters),
        int(args.cluster_max_clusters),
        int(args.random_state),
    )
    cluster_labels = np.asarray(cluster_data["labels"], dtype=int)
    n_clusters = int(np.nanmax(cluster_labels)) + 1 if len(cluster_labels) else 0
    cluster_colors = cluster_mod.get_cluster_colors(n_clusters)

    dense_root = Path(args.dense_root)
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
            {"meta_index": meta_index[valid], "umap_1": coords[valid, 0], "umap_2": coords[valid, 1]}
        )
        meta_coords = (
            temp.groupby("meta_index", as_index=True)[["umap_1", "umap_2"]]
            .mean()
            .reindex(range(n_meta))
            .to_numpy(float)
        )

    projection = dict(projection) if projection is not None else None
    if projection is not None:
        projection["_cluster_colors"] = list(cluster_colors)
    return projection, meta_coords, cluster_data["meta"]


def draw_cluster_background(ax: plt.Axes, projection: dict[str, Any] | None, alpha: float = 0.24, max_per_cluster: int = 10000, point_size: float = 0.26) -> None:
    ax.set_facecolor("white")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color(LIGHT_BORDER)
        spine.set_linewidth(0.75)

    if projection is None:
        ax.text(0.5, 0.5, "No UMAP background found", ha="center", va="center", transform=ax.transAxes, fontsize=8, color=MUTED)
        return

    cluster_colors = list(projection.get("_cluster_colors", []))
    coords = np.asarray(projection["coords"], dtype=float)
    labels = np.asarray(projection["labels"], dtype=int)
    valid = np.isfinite(coords).all(axis=1) & (labels >= 0) & (labels < len(cluster_colors))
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

    rng = np.random.default_rng(20260706)
    for cluster in range(len(cluster_colors)):
        idx = np.flatnonzero(labels == cluster)
        if len(idx) > max_per_cluster:
            idx = rng.choice(idx, size=max_per_cluster, replace=False)
        if len(idx) == 0:
            continue
        ax.scatter(
            coords[idx, 0],
            coords[idx, 1],
            s=point_size,
            c=cluster_colors[cluster],
            alpha=alpha,
            linewidths=0,
            rasterized=True,
            zorder=0,
        )


def draw_cluster_background_zoom(ax: plt.Axes, projection: dict[str, Any] | None, xlim: tuple[float, float], ylim: tuple[float, float]) -> None:
    # Stronger local background so zoom panels still read as cluster-manifold based.
    draw_cluster_background(ax, projection, alpha=0.52, max_per_cluster=18000, point_size=0.42)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal", adjustable="box")


def standardize_edge_table(edges: pd.DataFrame) -> pd.DataFrame:
    """Normalize edge endpoint column names.

    Candidate-graph outputs use source_index / target_index, while interaction
    outputs often use source / target. This function supports both and safely
    returns an empty table when an inspected CSV is not actually an edge table.
    """
    if edges is None or edges.empty:
        return pd.DataFrame()
    out = edges.copy()

    source_aliases = [
        "source", "source_index", "source_idx", "edge_source", "u", "from",
        "from_index", "source_id", "i", "node_i", "src", "src_index"
    ]
    target_aliases = [
        "target", "target_index", "target_idx", "edge_target", "v", "to",
        "to_index", "target_id", "j", "node_j", "dst", "dst_index"
    ]

    if "source" not in out.columns:
        for col in source_aliases:
            if col in out.columns:
                out["source"] = out[col]
                break
    if "target" not in out.columns:
        for col in target_aliases:
            if col in out.columns:
                out["target"] = out[col]
                break

    # Not an index-based edge table; skip instead of crashing.
    if "source" not in out.columns or "target" not in out.columns:
        return pd.DataFrame()

    if "root_pos" not in out.columns:
        for col in ["tree_pos", "root", "tree", "root_index", "root_id"]:
            if col in out.columns:
                out["root_pos"] = out[col]
                break
    if "root_pos" not in out.columns:
        out["root_pos"] = 0

    for col in ["source", "target", "root_pos"]:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out = out.dropna(subset=["source", "target", "root_pos"]).copy()
    if out.empty:
        return pd.DataFrame()

    out["source"] = out["source"].astype(int)
    out["target"] = out["target"].astype(int)
    out["root_pos"] = out["root_pos"].astype(int)
    return out

def load_tree_edges(run_dir: Path) -> tuple[pd.DataFrame, str]:
    candidates = [
        "final_selected_backbone_tree_edges.csv",
        "interaction_v2_backbone_tree_edges.csv",
        "interaction_v2_tree_edges.csv",
        "progression_tree_edges.csv",
        "progression_full_tree_edges.csv",
        "final_selected_tree_edges.csv",
    ]
    table, name = first_existing_csv(run_dir, candidates)
    return standardize_edge_table(table), name



def _candidate_context_dir_score(path: Path) -> tuple[int, int, str]:
    """Rank candidate-graph output directories; prefer higher version and richer edge tables."""
    parent_name = path.parent.name
    grand_name = path.parent.parent.name if path.parent.parent else ""
    version = 0
    for token in re.findall(r"v(\d+)", grand_name):
        try:
            version = max(version, int(token))
        except Exception:
            pass
    root_files = len(list(path.parent.glob("root_R*_tree_edges.csv")))
    has_display = int((path.parent / "candidate_graph_display_edges.csv").is_file())
    return (version, root_files + has_display, str(path.parent))



def collapse_root_overlapping_edges(edges: pd.DataFrame) -> pd.DataFrame:
    """Move edges appearing in multiple root-specific trees into a shared grey layer.

    Without this, the same segment can be drawn once in red and once in blue;
    semi-transparent overplotting visually becomes purple, which is misleading
    because purple is reserved for inhibition.  The returned table uses
    root_pos = -1 for shared/overlapping candidate branches.
    """
    if edges is None or edges.empty or not {"source", "target", "root_pos"}.issubset(edges.columns):
        return edges

    out = edges.copy()
    s = out["source"].astype(int).to_numpy()
    t = out["target"].astype(int).to_numpy()
    out["_edge_a"] = np.minimum(s, t)
    out["_edge_b"] = np.maximum(s, t)

    root_edges = out[out["root_pos"] >= 0].copy()
    other_edges = out[out["root_pos"] < 0].copy()

    if root_edges.empty:
        return out.drop(columns=[c for c in ["_edge_a", "_edge_b"] if c in out.columns])

    counts = root_edges.groupby(["_edge_a", "_edge_b"])["root_pos"].nunique().reset_index(name="n_roots")
    root_edges = root_edges.merge(counts, on=["_edge_a", "_edge_b"], how="left")

    shared = root_edges[root_edges["n_roots"] > 1].copy()
    unique = root_edges[root_edges["n_roots"] <= 1].copy()

    if not shared.empty:
        shared = shared.sort_values(["_edge_a", "_edge_b", "root_pos"]).drop_duplicates(["_edge_a", "_edge_b"]).copy()
        shared["root_pos"] = -1
        shared["_context_kind"] = "shared_root_overlap"
        shared["_context_source"] = shared.get("_context_source", "root_overlap")

    result = pd.concat([other_edges, shared, unique], ignore_index=True, sort=False)
    result = result.drop_duplicates(subset=["root_pos", "source", "target"]).reset_index(drop=True)
    return result.drop(columns=[c for c in ["_edge_a", "_edge_b", "n_roots"] if c in result.columns])

def load_candidate_context_edges(project_root: Path, dataset: str) -> tuple[pd.DataFrame, str]:
    """Load the same candidate/pruned tree branches used by the candidate-graph figure.

    Priority:
    1. root_R*_tree_edges.csv from the best candidate_graph_* output directory;
    2. candidate_graph_display_edges.csv / candidate_graph_edges.csv as grey context;
    3. empty DataFrame if no candidate-graph output exists.

    This is deliberately separate from the interaction-tree tables because the latter
    can be heavily refined/sparse and may not visually match the candidate graph.
    """
    search_roots = [
        project_root / "outputs" / "CB_figure",
        project_root / "outputs",
    ]

    dataset_dirs: dict[Path, list[Path]] = {}
    for root in search_roots:
        if not root.is_dir():
            continue
        for pattern in [
            f"**/{dataset}/root_R*_tree_edges.csv",
            f"**/{dataset}/candidate_graph_display_edges.csv",
            f"**/{dataset}/candidate_graph_edges.csv",
        ]:
            for path in root.glob(pattern):
                s = str(path).replace("\\", "/").lower()
                # Avoid recursively reading this interaction figure's own outputs.
                if "tree_tree_interaction" in s or "cmi_e" in s or "soft_assignment" in s:
                    continue
                dataset_dirs.setdefault(path.parent, []).append(path)

    if not dataset_dirs:
        return pd.DataFrame(), ""

    def dir_rank(d: Path) -> tuple[int, int, int, str]:
        name = d.parent.name
        version = 0
        for token in re.findall(r"v(\d+)", name):
            try:
                version = max(version, int(token))
            except Exception:
                pass
        n_root = len(list(d.glob("root_R*_tree_edges.csv")))
        has_overview = int(any(d.glob("*candidate_graph*overview*.png")))
        has_display = int((d / "candidate_graph_display_edges.csv").is_file())
        return (has_overview, version, n_root * 10 + has_display, str(d))

    best_dir = sorted(dataset_dirs.keys(), key=dir_rank, reverse=True)[0]

    frames: list[pd.DataFrame] = []
    sources: list[str] = []

    # Root-specific tree edges: most important for matching the lower candidate graph panels.
    for f in sorted(best_dir.glob("root_R*_tree_edges.csv")):
        m = re.search(r"root_R(\d+)_tree_edges", f.name)
        root_pos = int(m.group(1)) if m else 0
        try:
            tab = pd.read_csv(f)
        except Exception:
            continue
        if tab.empty:
            continue
        if "root_pos" not in tab.columns:
            tab["root_pos"] = root_pos
        tab["_context_source"] = f.name
        tab["_context_kind"] = "root_tree"
        st = standardize_edge_table(tab)
        if not st.empty:
            frames.append(st)
            sources.append(f.name)

    # Candidate graph display edges as extra shared/global grey context.
    for fname in ["candidate_graph_display_edges.csv", "candidate_graph_edges.csv"]:
        f = best_dir / fname
        if not f.is_file():
            continue
        try:
            tab = pd.read_csv(f)
        except Exception:
            continue
        if tab.empty:
            continue
        if "root_pos" not in tab.columns:
            tab["root_pos"] = -1
        tab["_context_source"] = fname
        tab["_context_kind"] = "candidate_graph"
        st = standardize_edge_table(tab)
        if not st.empty:
            frames.append(st)
            sources.append(fname)
        # display_edges is already enough if available.
        if fname == "candidate_graph_display_edges.csv":
            break

    if not frames:
        return pd.DataFrame(), ""

    out = pd.concat(frames, ignore_index=True, sort=False)
    out = out.drop_duplicates(subset=["root_pos", "source", "target"]).reset_index(drop=True)
    out = collapse_root_overlapping_edges(out)
    out["_candidate_context_dir"] = str(best_dir)
    return out, f"{best_dir} :: " + ", ".join(sources) + " ; shared-overlap edges collapsed to grey"



def load_node_scores(run_dir: Path) -> tuple[pd.DataFrame, str]:
    table, name = first_existing_csv(run_dir, ["interaction_node_scores_v2.csv", "collision_decision_v2.csv"])
    if table.empty:
        return table, name
    out = table.copy()
    for col in out.columns:
        if any(key in col.lower() for key in ["score", "confidence", "node_id", "tree_k", "tree_l"]):
            out[col] = pd.to_numeric(out[col], errors="coerce")
    return out, name


def load_collision_decisions(run_dir: Path) -> tuple[pd.DataFrame, str]:
    table, name = first_existing_csv(run_dir, ["collision_decision_v2.csv", "interaction_node_scores_v2.csv"])
    if table.empty:
        return table, name
    out = table.copy()
    for col in out.columns:
        if any(key in col.lower() for key in ["score", "confidence", "node_id", "tree_k", "tree_l"]):
            out[col] = pd.to_numeric(out[col], errors="coerce")
    return out, name


def load_edge_modifiers(run_dir: Path) -> tuple[pd.DataFrame, str]:
    table, name = first_existing_csv(
        run_dir,
        [
            "interaction_edge_scores_v2.csv",
            "interaction_v2_tree_edges.csv",
            "interaction_v2_full_tree_edges.csv",
            "final_selected_tree_edges.csv",
        ],
    )
    if table.empty:
        return table, name
    out = standardize_edge_table(table)
    for col in table.columns:
        if col not in out.columns and len(table) == len(out):
            try:
                out[col] = table[col].values
            except Exception:
                pass
    for col in out.columns:
        if any(key in col.lower() for key in ["score", "p_ij", "h_ij", "promotion", "inhibition", "collision", "merge", "conflict", "boundary"]):
            out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0.0)
    return out, name


def load_pair_relations(run_dir: Path) -> tuple[pd.DataFrame, str]:
    table, name = first_existing_csv(run_dir, ["tree_pair_relation_matrix_detailed.csv", "tree_pair_interaction_summary_v2.csv"])
    return table, name


def load_soft_membership(run_dir: Path, n_nodes: int) -> tuple[np.ndarray | None, list[str]]:
    table = read_csv_if_exists(run_dir / "soft_membership.csv")
    if table.empty:
        return None, []
    numeric_cols = []
    for col in table.columns:
        lower = str(col).lower()
        if lower in {"node_id", "metacell", "metacell_id", "index", "unnamed: 0"}:
            continue
        if any(tok in lower for tok in ["root", "absorb", "membership", "a_"]):
            vals = pd.to_numeric(table[col], errors="coerce")
            if vals.notna().sum() >= max(2, min(len(table), n_nodes) // 2):
                numeric_cols.append(col)
    if len(numeric_cols) < 2:
        # Fallback: use all numeric columns if there are only a few.
        possible = []
        for col in table.columns:
            vals = pd.to_numeric(table[col], errors="coerce")
            if vals.notna().sum() >= max(2, min(len(table), n_nodes) // 2):
                possible.append(col)
        if 2 <= len(possible) <= 12:
            numeric_cols = possible
    if len(numeric_cols) < 2:
        return None, []
    arr = table[numeric_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(float)
    if len(arr) != n_nodes:
        arr = arr[:n_nodes] if len(arr) > n_nodes else None
    if arr is None:
        return None, []
    return arr, [str(x) for x in numeric_cols]


def load_roots_meta(run_dir: Path, *tables: pd.DataFrame) -> pd.DataFrame:
    roots = read_csv_if_exists(run_dir / "resolved_roots.csv")
    if roots.empty:
        for table in tables:
            if table is not None and not table.empty and "root_pos" in table.columns:
                cols = [c for c in ["root_pos", "root_index", "root_id"] if c in table.columns]
                if cols:
                    roots = table[cols].drop_duplicates("root_pos").copy()
                    break

    if roots.empty:
        positions = []
        for table in tables:
            if table is not None and not table.empty:
                for col in ["root_pos", "tree_k", "tree_l"]:
                    if col in table.columns:
                        positions.extend(pd.to_numeric(table[col], errors="coerce").dropna().astype(int).unique().tolist())
        roots = pd.DataFrame({"root_pos": sorted(set(positions))})

    if roots.empty:
        return pd.DataFrame(columns=["root_pos", "root_index", "root_id"])

    roots = roots.copy()
    if "root_pos" not in roots.columns:
        roots["root_pos"] = np.arange(len(roots), dtype=int)
    roots["root_pos"] = pd.to_numeric(roots["root_pos"], errors="coerce")

    if "root_index" not in roots.columns:
        for col in ["root_node", "node_index", "node_id", "obs_index", "root_obs_index", "metacell_index"]:
            if col in roots.columns:
                roots["root_index"] = pd.to_numeric(roots[col], errors="coerce")
                break

    if "root_index" not in roots.columns:
        pairs = []
        for table in tables:
            if table is not None and not table.empty:
                if {"tree_k", "root_k_index"}.issubset(table.columns):
                    pairs.append(table[["tree_k", "root_k_index"]].rename(columns={"tree_k": "root_pos", "root_k_index": "root_index"}))
                if {"tree_l", "root_l_index"}.issubset(table.columns):
                    pairs.append(table[["tree_l", "root_l_index"]].rename(columns={"tree_l": "root_pos", "root_l_index": "root_index"}))
        if pairs:
            lookup = pd.concat(pairs, axis=0).dropna().drop_duplicates("root_pos")
            lookup["root_pos"] = pd.to_numeric(lookup["root_pos"], errors="coerce")
            roots = roots.merge(lookup, on="root_pos", how="left")

    if "root_index" not in roots.columns:
        roots["root_index"] = np.nan

    if "root_id" not in roots.columns:
        for col in ["root_name", "resolved_obs_name", "node_name", "metacell_name", "root_node_name"]:
            if col in roots.columns:
                roots["root_id"] = roots[col].astype(str)
                break
    if "root_id" not in roots.columns:
        roots["root_id"] = roots["root_pos"].map(lambda x: f"R{int(x)}" if pd.notna(x) else "R?")

    roots = roots.dropna(subset=["root_pos"]).copy()
    roots["root_pos"] = roots["root_pos"].astype(int)
    roots["root_index"] = pd.to_numeric(roots["root_index"], errors="coerce")
    roots["root_id"] = roots["root_id"].astype(str)
    return roots[["root_pos", "root_index", "root_id"]].drop_duplicates("root_pos").sort_values("root_pos").reset_index(drop=True)


def score_col(df: pd.DataFrame, options: list[str]) -> pd.Series:
    if df is None or df.empty:
        return pd.Series(dtype=float)
    for col in options:
        if col in df.columns:
            return pd.to_numeric(df[col], errors="coerce").fillna(0.0)
    return pd.Series(0.0, index=df.index)


def primary_root(primary: np.ndarray | None, node: Any) -> int | None:
    if primary is None:
        return None
    try:
        idx = int(node)
    except Exception:
        return None
    if 0 <= idx < len(primary):
        return int(primary[idx])
    return None


def infer_pair(row: pd.Series, event_kind: str, primary: np.ndarray | None) -> tuple[int | None, int | None]:
    if "tree_k" in row.index and "tree_l" in row.index and pd.notna(row.get("tree_k")) and pd.notna(row.get("tree_l")):
        return int(row["tree_k"]), int(row["tree_l"])
    rp = int(row["root_pos"]) if "root_pos" in row.index and pd.notna(row.get("root_pos")) else None
    if "source" in row.index and "target" in row.index:
        ps = primary_root(primary, row.get("source"))
        pt = primary_root(primary, row.get("target"))
        others = [x for x in [ps, pt] if x is not None and x != rp]
        if rp is not None and others:
            return rp, int(others[0])
        if ps is not None and pt is not None and ps != pt:
            return int(ps), int(pt)
    return rp, None


def pair_text(pair: tuple[int | None, int | None]) -> str:
    a, b = pair
    if a is not None and b is not None:
        return f"R{a}–R{b}"
    if a is not None:
        return f"R{a}"
    return "root pair"


def event_center_from_row(row: pd.Series, meta_coords: np.ndarray) -> tuple[float, float] | None:
    if "source" in row.index and "target" in row.index and pd.notna(row.get("source")) and pd.notna(row.get("target")):
        i, j = int(row["source"]), int(row["target"])
        if 0 <= i < len(meta_coords) and 0 <= j < len(meta_coords) and np.isfinite(meta_coords[[i, j]]).all():
            return float((meta_coords[i, 0] + meta_coords[j, 0]) / 2), float((meta_coords[i, 1] + meta_coords[j, 1]) / 2)
    if "node_id" in row.index and pd.notna(row.get("node_id")):
        i = int(row["node_id"])
        if 0 <= i < len(meta_coords) and np.isfinite(meta_coords[i]).all():
            return float(meta_coords[i, 0]), float(meta_coords[i, 1])
    return None


def row_to_event(
    row: pd.Series,
    kind: str,
    score: float,
    source_table: str,
    meta_coords: np.ndarray,
    primary: np.ndarray | None,
) -> dict[str, Any] | None:
    center = event_center_from_row(row, meta_coords)
    if center is None:
        return None
    pair = infer_pair(row, kind, primary)
    event = {
        "kind": kind,
        "score": float(score),
        "center_x": center[0],
        "center_y": center[1],
        "pair_a": pair[0],
        "pair_b": pair[1],
        "pair_label": pair_text(pair),
        "source_table": source_table,
    }
    for key in ["source", "target", "node_id", "root_pos", "tree_k", "tree_l"]:
        if key in row.index and pd.notna(row.get(key)):
            try:
                event[key] = int(row.get(key))
            except Exception:
                event[key] = row.get(key)
    for key in ["P_ij_v2", "H_ij_v2", "promotion_score_v2", "inhibition_score_v2", "collision_score_v2", "conflict_score", "merge_score", "collision_decision", "collision_decision_confidence"]:
        if key in row.index:
            event[key] = row.get(key)
    event["event_id_raw"] = f"{kind}:{event.get('source', event.get('node_id', 'na'))}:{event.get('target', 'na')}:{event.get('root_pos', event.get('tree_k', 'na'))}"
    return event


def build_edge_events(edge_mod: pd.DataFrame, meta_coords: np.ndarray, primary: np.ndarray | None, source_table: str) -> list[dict[str, Any]]:
    if edge_mod is None or edge_mod.empty:
        return []
    df = edge_mod.copy()
    p = score_col(df, ["P_ij_v2", "interaction_promotion", "promotion_score_v2", "promotion_score"])
    h = score_col(df, ["H_ij_v2", "interaction_inhibition", "inhibition_score_v2", "inhibition_score"])
    c = np.maximum(
        score_col(df, ["collision_edge_score", "collision_score_v2", "interaction_boundary"]).to_numpy(float),
        score_col(df, ["conflict_edge_score", "interaction_conflict", "conflict_score"]).to_numpy(float),
    )
    scores = pd.DataFrame({"promotion": p.to_numpy(float), "inhibition": h.to_numpy(float), "collision": c}, index=df.index)

    events: list[dict[str, Any]] = []
    for idx, row in df.iterrows():
        vals = scores.loc[idx]
        kind = str(vals.idxmax())
        score = float(vals.max())
        ev = row_to_event(row, kind, score, source_table, meta_coords, primary)
        if ev is not None:
            ev["event_level"] = "edge"
            events.append(ev)
    return events


def build_node_events(node_scores: pd.DataFrame, collision_decisions: pd.DataFrame, meta_coords: np.ndarray, primary: np.ndarray | None, node_source: str, collision_source: str) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    if node_scores is not None and not node_scores.empty:
        df = node_scores.copy()
        p = score_col(df, ["promotion_score_v2", "promotion_score"])
        h = score_col(df, ["inhibition_score_v2", "inhibition_score"])
        c = np.maximum(
            score_col(df, ["collision_score_v2", "collision_score"]).to_numpy(float),
            score_col(df, ["conflict_score"]).to_numpy(float),
        )
        scores = pd.DataFrame({"promotion": p.to_numpy(float), "inhibition": h.to_numpy(float), "collision": c}, index=df.index)
        for idx, row in df.iterrows():
            vals = scores.loc[idx]
            kind = str(vals.idxmax())
            score = float(vals.max())
            ev = row_to_event(row, kind, score, node_source, meta_coords, primary)
            if ev is not None:
                ev["event_level"] = "node"
                events.append(ev)

    if collision_decisions is not None and not collision_decisions.empty:
        df = collision_decisions.copy()
        if "collision_decision" in df.columns:
            mask = df["collision_decision"].astype(str).str.contains("collision|conflict|boundary|merge", case=False, regex=True, na=False)
            df = df[mask].copy() if mask.any() else df.copy()
        score = score_col(df, ["collision_decision_confidence", "collision_score_v2", "conflict_score", "merge_score"])
        for idx, row in df.iterrows():
            # collision_decision table is primarily used for collision/conflict/boundary events.
            ev = row_to_event(row, "collision", float(score.loc[idx]) if idx in score.index else 0.0, collision_source, meta_coords, primary)
            if ev is not None:
                ev["event_level"] = "node_decision"
                events.append(ev)
    return events


def spatial_distance(e1: dict[str, Any], e2: dict[str, Any]) -> float:
    dx = float(e1["center_x"]) - float(e2["center_x"])
    dy = float(e1["center_y"]) - float(e2["center_y"])
    return math.sqrt(dx * dx + dy * dy)


def global_span(meta_coords: np.ndarray) -> tuple[float, float, float]:
    x = meta_coords[:, 0]
    y = meta_coords[:, 1]
    x = x[np.isfinite(x)]
    y = y[np.isfinite(y)]
    gx = float(np.nanpercentile(x, 98) - np.nanpercentile(x, 2))
    gy = float(np.nanpercentile(y, 98) - np.nanpercentile(y, 2))
    return gx, gy, max(gx, gy)


def event_key(event: dict[str, Any]) -> tuple[Any, ...]:
    return (
        event.get("kind"),
        event.get("source", None),
        event.get("target", None),
        event.get("node_id", None),
        event.get("pair_a", None),
        event.get("pair_b", None),
    )


def select_top_events(events: list[dict[str, Any]], meta_coords: np.ndarray, args: argparse.Namespace) -> list[dict[str, Any]]:
    """Select representative local mechanisms.

    v4 deliberately avoids forcing all three mechanism classes into every dataset.
    By default it keeps at most one event per mechanism type, then ranks the
    selected mechanisms by event strength. This avoids repeated near-identical
    inhibition/collision panels and makes the figure read like a mechanism
    display rather than a raw top-N list.
    """
    if not events:
        return []

    min_score = float(args.min_event_score)
    _, _, span = global_span(meta_coords)
    min_dist = float(args.min_event_distance_frac) * span
    max_events = int(args.max_events)
    max_per_kind = int(args.max_events_per_kind)

    valid = [e for e in events if np.isfinite(float(e.get("score", 0.0))) and float(e.get("score", 0.0)) >= min_score]
    if not valid:
        return []

    # Collapse exact duplicates by keeping the highest scoring record.
    best_by_key: dict[tuple[Any, ...], dict[str, Any]] = {}
    for e in valid:
        k = event_key(e)
        if k not in best_by_key or float(e["score"]) > float(best_by_key[k]["score"]):
            best_by_key[k] = e
    valid = list(best_by_key.values())

    # Group by mechanism; do not create a group that has no strong evidence.
    selected: list[dict[str, Any]] = []
    kind_priority = ["collision", "promotion", "inhibition"]
    for kind in kind_priority:
        subset = sorted([e for e in valid if e.get("kind") == kind], key=lambda x: float(x["score"]), reverse=True)
        picked_for_kind = 0
        for candidate in subset:
            if picked_for_kind >= max_per_kind:
                break
            if len(selected) >= max_events:
                break
            if any(spatial_distance(candidate, old) < min_dist for old in selected):
                continue
            selected.append(candidate)
            picked_for_kind += 1
            if max_per_kind <= 1:
                break

    # Fill remaining slots only if explicitly allowed by max_events_per_kind > 1.
    if len(selected) < max_events and max_per_kind > 1:
        for candidate in sorted(valid, key=lambda x: float(x["score"]), reverse=True):
            if len(selected) >= max_events:
                break
            if any(event_key(candidate) == event_key(old) for old in selected):
                continue
            if sum(1 for old in selected if old.get("kind") == candidate.get("kind")) >= max_per_kind:
                continue
            if any(spatial_distance(candidate, old) < min_dist for old in selected):
                continue
            selected.append(candidate)

    # Display by descending evidence strength, not by fixed mechanism type.
    selected = sorted(selected, key=lambda x: float(x["score"]), reverse=True)[:max_events]
    for i, e in enumerate(selected, start=1):
        e["event_rank"] = i
        e["panel_label"] = chr(ord("B") + i - 1)
        e["event_code"] = f"E{i}"
    return selected



def roi_limits(event: dict[str, Any], meta_coords: np.ndarray, zoom_frac: float) -> tuple[tuple[float, float], tuple[float, float]]:
    _, _, span_global = global_span(meta_coords)
    span = max(span_global * float(zoom_frac), 1e-6)
    cx = float(event.get("center_x", np.nan))
    cy = float(event.get("center_y", np.nan))
    if not np.isfinite(cx) or not np.isfinite(cy):
        cx = float(np.nanmedian(meta_coords[:, 0]))
        cy = float(np.nanmedian(meta_coords[:, 1]))
    return (cx - span / 2, cx + span / 2), (cy - span / 2, cy + span / 2)


def edge_inside_limits(row: Any, meta_coords: np.ndarray, xlim: tuple[float, float], ylim: tuple[float, float]) -> bool:
    try:
        i, j = int(row.source), int(row.target)
    except Exception:
        return False
    if i < 0 or j < 0 or i >= len(meta_coords) or j >= len(meta_coords):
        return False
    if not np.isfinite(meta_coords[[i, j]]).all():
        return False
    xy = meta_coords[[i, j]]
    return bool(((xy[:, 0] >= xlim[0]) & (xy[:, 0] <= xlim[1]) & (xy[:, 1] >= ylim[0]) & (xy[:, 1] <= ylim[1])).any())


def draw_edge(ax: plt.Axes, meta_coords: np.ndarray, i: int, j: int, **kwargs: Any) -> None:
    if i < 0 or j < 0 or i >= len(meta_coords) or j >= len(meta_coords):
        return
    if not np.isfinite(meta_coords[[i, j], :]).all():
        return
    ax.plot([meta_coords[i, 0], meta_coords[j, 0]], [meta_coords[i, 1], meta_coords[j, 1]], **kwargs)


def draw_roots(ax: plt.Axes, meta_coords: np.ndarray | None, roots_meta: pd.DataFrame) -> None:
    if meta_coords is None or roots_meta.empty:
        return
    for _, row in roots_meta.iterrows():
        idx = int(row["root_index"]) if pd.notna(row["root_index"]) else -1
        if idx < 0 or idx >= len(meta_coords) or not np.isfinite(meta_coords[idx]).all():
            continue
        ax.scatter(
            meta_coords[idx, 0],
            meta_coords[idx, 1],
            s=82,
            marker="*",
            c=root_color(int(row["root_pos"])),
            edgecolors="black",
            linewidths=0.7,
            zorder=7,
        )


def event_pair_roots(event: dict[str, Any]) -> list[int]:
    roots = []
    for key in ["pair_a", "pair_b", "root_pos", "tree_k", "tree_l"]:
        val = event.get(key, None)
        if val is not None and pd.notna(val):
            try:
                r = int(val)
                if r not in roots:
                    roots.append(r)
            except Exception:
                pass
    return roots


def draw_global_tree_context(ax: plt.Axes, tree_edges: pd.DataFrame, meta_coords: np.ndarray, events: list[dict[str, Any]], args: argparse.Namespace) -> None:
    """Draw dense candidate-graph-like context in panel A.

    If tree_edges comes from candidate-graph outputs, root-specific edges are drawn
    in faint root colors and candidate/display edges are drawn in grey. This should
    make the interaction figure recognisable as the same dataset as the candidate
    graph construction figure.
    """
    if tree_edges.empty:
        return

    centers = None
    if events:
        centers = np.asarray([[e["center_x"], e["center_y"]] for e in events], dtype=float)

    n_keep = int(args.max_global_tree_edges_per_root)
    if n_keep <= 0:
        n_keep = 10_000_000

    rng = np.random.default_rng(int(args.random_state) + 17)

    for root_pos, chunk in tree_edges.groupby("root_pos", dropna=False):
        rp = int(root_pos) if pd.notna(root_pos) else -1
        sub = chunk.copy()

        # For candidate graph context, show almost everything by default. If still too many,
        # prefer event-near edges plus a global random supplement.
        if len(sub) > n_keep:
            mids = []
            for row in sub.itertuples(index=False):
                i, j = int(row.source), int(row.target)
                if 0 <= i < len(meta_coords) and 0 <= j < len(meta_coords) and np.isfinite(meta_coords[[i, j]]).all():
                    mid = (meta_coords[i] + meta_coords[j]) / 2.0
                    if centers is not None and len(centers):
                        dist = float(np.min(np.linalg.norm(centers - mid[None, :], axis=1)))
                    else:
                        dist = 0.0
                    mids.append(dist)
                else:
                    mids.append(np.inf)
            sub = sub.assign(_dist=mids)
            n_near = min(len(sub), max(32, int(round(n_keep * 0.50))))
            near = sub.sort_values("_dist", ascending=True).head(n_near)
            rest = sub.drop(index=near.index)
            n_rest = min(len(rest), n_keep - len(near))
            if n_rest > 0:
                pick_idx = rng.choice(rest.index.to_numpy(), size=n_rest, replace=False)
                sub = pd.concat([near, rest.loc[pick_idx]], axis=0)
            else:
                sub = near

        if rp < 0:
            edge_color = "#7F8994"
            lw = 0.95
            alpha = 0.42
            z = 1
        else:
            edge_color = root_color(rp)
            lw = 1.05
            alpha = 0.55
            z = 2

        for row in sub.itertuples(index=False):
            draw_edge(
                ax,
                meta_coords,
                int(row.source),
                int(row.target),
                color=edge_color,
                lw=lw,
                alpha=alpha,
                linestyle="-",
                solid_capstyle="round",
                zorder=z,
            )



def draw_event_local_edges(
    ax: plt.Axes,
    tree_edges: pd.DataFrame,
    meta_coords: np.ndarray,
    event: dict[str, Any],
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    max_edges: int,
    global_panel: bool = False,
) -> None:
    if tree_edges.empty:
        return
    roots = event_pair_roots(event)
    if roots:
        sub = tree_edges[tree_edges["root_pos"].isin(roots)].copy()
    else:
        sub = tree_edges.copy()
    local_rows = [row for row in sub.itertuples(index=False) if edge_inside_limits(row, meta_coords, xlim, ylim)]
    if len(local_rows) > max_edges:
        local_rows = local_rows[:max_edges]
    for row in local_rows:
        rp = int(row.root_pos)
        draw_edge(
            ax,
            meta_coords,
            int(row.source),
            int(row.target),
            color=root_color(rp),
            lw=1.25 if not global_panel else 1.05,
            alpha=0.76 if not global_panel else 0.64,
            linestyle="-",
            solid_capstyle="round",
            zorder=3,
        )


def event_endpoint_points(event: dict[str, Any], meta_coords: np.ndarray) -> tuple[tuple[float, float] | None, tuple[float, float] | None]:
    if "source" in event and "target" in event:
        i, j = int(event["source"]), int(event["target"])
        if 0 <= i < len(meta_coords) and 0 <= j < len(meta_coords) and np.isfinite(meta_coords[[i, j]]).all():
            return (float(meta_coords[i, 0]), float(meta_coords[i, 1])), (float(meta_coords[j, 0]), float(meta_coords[j, 1]))
    return None, None


def local_root_centroids(tree_edges: pd.DataFrame, meta_coords: np.ndarray, event: dict[str, Any], xlim: tuple[float, float], ylim: tuple[float, float]) -> dict[int, tuple[float, float]]:
    roots = event_pair_roots(event)
    if not roots or tree_edges.empty:
        return {}
    centers: dict[int, tuple[float, float]] = {}
    for rp in roots:
        sub = tree_edges[tree_edges["root_pos"] == rp]
        pts = []
        for row in sub.itertuples(index=False):
            if not edge_inside_limits(row, meta_coords, xlim, ylim):
                continue
            for node in [int(row.source), int(row.target)]:
                if 0 <= node < len(meta_coords) and np.isfinite(meta_coords[node]).all():
                    pts.append(meta_coords[node])
        if pts:
            arr = np.asarray(pts, dtype=float)
            centers[int(rp)] = (float(np.nanmedian(arr[:, 0])), float(np.nanmedian(arr[:, 1])))
    return centers


def arrow_between(ax: plt.Axes, p0: tuple[float, float], p1: tuple[float, float], color: str, lw: float = 1.6, alpha: float = 0.95, zorder: int = 6) -> None:
    ax.annotate(
        "",
        xy=p1,
        xytext=p0,
        arrowprops=dict(arrowstyle="->", color=color, lw=lw, alpha=alpha, shrinkA=0, shrinkB=0),
        zorder=zorder,
    )


def draw_event_mechanism(
    ax: plt.Axes,
    event: dict[str, Any],
    tree_edges: pd.DataFrame,
    meta_coords: np.ndarray,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
) -> None:
    kind = str(event["kind"])
    color = EVENT_COLORS.get(kind, MUTED)
    cx, cy = float(event["center_x"]), float(event["center_y"])
    span = max(xlim[1] - xlim[0], ylim[1] - ylim[0])
    halo = Ellipse(
        (cx, cy),
        width=span * 0.36,
        height=span * 0.25,
        facecolor=color,
        edgecolor=color,
        alpha=0.12,
        linewidth=1.0,
        zorder=4,
    )
    ax.add_patch(halo)

    p0, p1 = event_endpoint_points(event, meta_coords)
    centroids = local_root_centroids(tree_edges, meta_coords, event, xlim, ylim)
    centroid_values = list(centroids.values())
    center = (cx, cy)

    if kind == "collision":
        if p0 is not None and p1 is not None:
            ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color=color, lw=2.0, linestyle="--", alpha=0.92, zorder=6)
            mid = ((p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2)
            arrow_between(ax, p0, mid, color=color, lw=1.5, zorder=7)
            arrow_between(ax, p1, mid, color=color, lw=1.5, zorder=7)
            ax.scatter([mid[0]], [mid[1]], marker="x", s=105, c=color, linewidths=2.3, zorder=8)
        elif len(centroid_values) >= 2:
            arrow_between(ax, centroid_values[0], center, color=color, lw=1.5, zorder=7)
            arrow_between(ax, centroid_values[1], center, color=color, lw=1.5, zorder=7)
            ax.scatter([cx], [cy], marker="x", s=105, c=color, linewidths=2.3, zorder=8)
        else:
            ax.scatter([cx], [cy], marker="x", s=105, c=color, linewidths=2.3, zorder=8)

    elif kind == "promotion":
        if p0 is not None and p1 is not None:
            ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color=color, lw=2.5, linestyle="-", alpha=0.96, zorder=6)
            arrow_between(ax, p0, p1, color=color, lw=1.9, zorder=7)
            ax.scatter([p1[0]], [p1[1]], marker="o", s=66, c=color, edgecolors="white", linewidths=0.7, zorder=8)
        elif len(centroid_values) >= 2:
            arrow_between(ax, centroid_values[0], centroid_values[1], color=color, lw=1.9, zorder=7)
            ax.scatter([cx], [cy], marker="o", s=75, c=color, edgecolors="white", linewidths=0.7, zorder=8)
        else:
            ax.scatter([cx], [cy], marker="o", s=80, c=color, edgecolors="white", linewidths=0.7, zorder=8)

    elif kind == "inhibition":
        if p0 is not None and p1 is not None:
            ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color=color, lw=2.0, linestyle=":", alpha=0.95, zorder=6)
            mid = ((p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2)
        elif len(centroid_values) >= 2:
            ax.plot([centroid_values[0][0], centroid_values[1][0]], [centroid_values[0][1], centroid_values[1][1]], color=color, lw=2.0, linestyle=":", alpha=0.95, zorder=6)
            mid = ((centroid_values[0][0] + centroid_values[1][0]) / 2, (centroid_values[0][1] + centroid_values[1][1]) / 2)
        else:
            mid = center
        # Local barrier perpendicular to the inhibited bridge.
        if p0 is not None and p1 is not None:
            vx, vy = p1[0] - p0[0], p1[1] - p0[1]
        elif len(centroid_values) >= 2:
            vx, vy = centroid_values[1][0] - centroid_values[0][0], centroid_values[1][1] - centroid_values[0][1]
        else:
            vx, vy = 1.0, 0.0
        norm = math.sqrt(vx * vx + vy * vy) + 1e-12
        px, py = -vy / norm, vx / norm
        length = span * 0.13
        ax.plot([mid[0] - px * length, mid[0] + px * length], [mid[1] - py * length, mid[1] + py * length], color=color, lw=3.2, alpha=0.95, zorder=8)
        ax.scatter([mid[0]], [mid[1]], marker="s", s=62, c=color, edgecolors="white", linewidths=0.7, zorder=9)


def plot_event_zoom(
    ax: plt.Axes,
    event: dict[str, Any],
    projection: dict[str, Any] | None,
    meta_coords: np.ndarray,
    roots_meta: pd.DataFrame,
    tree_edges: pd.DataFrame,
    args: argparse.Namespace,
) -> None:
    kind = str(event["kind"])
    color = EVENT_COLORS.get(kind, MUTED)
    xlim, ylim = roi_limits(event, meta_coords, float(args.zoom_frac))
    draw_cluster_background_zoom(ax, projection, xlim, ylim)
    draw_event_local_edges(ax, tree_edges, meta_coords, event, xlim, ylim, max_edges=int(args.max_zoom_tree_edges), global_panel=False)
    draw_roots(ax, meta_coords, roots_meta)
    draw_event_mechanism(ax, event, tree_edges, meta_coords, xlim, ylim)
    draw_mechanism_schematic_inset(ax, kind)

    code = str(event.get("event_code", f"E{int(event.get('event_rank', 0))}"))
    note = f"{code}  {EVENT_LABELS.get(kind, kind)}\n{event.get('pair_label', 'root pair')}   score={float(event.get('score', 0.0)):.3f}"
    ax.text(
        0.02,
        0.98,
        note,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=6.5,
        color=INK,
        bbox=dict(boxstyle="round,pad=0.24", facecolor="white", edgecolor=color, alpha=0.93),
        zorder=12,
    )
    panel = event.get("panel_label", "")
    ax.set_title(f"{panel}  Representative local event", loc="left", pad=7)



def draw_event_box_on_global(ax: plt.Axes, event: dict[str, Any], meta_coords: np.ndarray, args: argparse.Namespace) -> None:
    color = EVENT_COLORS.get(event["kind"], MUTED)
    xlim, ylim = roi_limits(event, meta_coords, float(args.zoom_frac))
    rect = Rectangle(
        (xlim[0], ylim[0]),
        xlim[1] - xlim[0],
        ylim[1] - ylim[0],
        fill=False,
        edgecolor=color,
        linewidth=1.25,
        linestyle="--",
        alpha=0.95,
        zorder=8,
    )
    ax.add_patch(rect)
    label = str(event.get("event_code", event.get("panel_label", "")))
    ax.text(
        xlim[0],
        ylim[1],
        label,
        ha="left",
        va="bottom",
        fontsize=8.2,
        color=color,
        weight="bold",
        zorder=9,
        bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor=color, alpha=0.90),
    )
    cx, cy = float(event["center_x"]), float(event["center_y"])
    ax.scatter([cx], [cy], s=30, c=color, edgecolors="white", linewidths=0.7, zorder=9)



def plot_global_event_map(
    ax: plt.Axes,
    projection: dict[str, Any] | None,
    meta_coords: np.ndarray,
    roots_meta: pd.DataFrame,
    tree_edges: pd.DataFrame,
    events: list[dict[str, Any]],
    args: argparse.Namespace,
) -> None:
    draw_cluster_background(ax, projection, alpha=0.34, max_per_cluster=18000, point_size=0.40)
    draw_global_tree_context(ax, tree_edges, meta_coords, events, args)
    for event in events:
        xlim, ylim = roi_limits(event, meta_coords, float(args.zoom_frac))
        draw_event_local_edges(ax, tree_edges, meta_coords, event, xlim, ylim, max_edges=int(args.max_global_event_edges), global_panel=True)
        draw_event_box_on_global(ax, event, meta_coords, args)
    draw_roots(ax, meta_coords, roots_meta)

    handles = [Line2D([0], [0], color="#808A96", lw=1.8, alpha=0.70, label="Shared / overlapping branches")]
    for _, row in roots_meta.iterrows():
        rp = int(row["root_pos"])
        rid = str(row["root_id"])
        handles.append(Line2D([0], [0], color=root_color(rp), lw=2.0, label=f"R{rp}: {rid}"))
    if handles:
        ax.legend(handles=handles, loc="upper right", fontsize=6.0, frameon=True, facecolor="white", edgecolor=LIGHT_BORDER, framealpha=0.96)
    ax.set_title("A  Global cluster manifold with numbered event ROIs", loc="left", pad=7)


def plot_visual_grammar_strip(ax: plt.Axes) -> None:
    """Fixed visual grammar strip; independent from the specific dataset."""
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    def draw_collision(x0: float) -> None:
        color = EVENT_COLORS["collision"]
        ax.add_patch(Ellipse((x0 + 0.085, 0.50), 0.12, 0.46, facecolor=color, edgecolor=color, alpha=0.10, lw=1.0))
        ax.annotate("", xy=(x0 + 0.085, 0.50), xytext=(x0 + 0.020, 0.72), arrowprops=dict(arrowstyle="->", color=root_color(0), lw=1.8))
        ax.annotate("", xy=(x0 + 0.085, 0.50), xytext=(x0 + 0.150, 0.28), arrowprops=dict(arrowstyle="->", color=root_color(1), lw=1.8))
        ax.scatter([x0 + 0.085], [0.50], marker="x", s=65, c=color, linewidths=2.0)
        ax.text(x0 + 0.18, 0.61, "Collision / conflict", fontsize=7.2, color=INK, ha="left", va="center")
        ax.text(x0 + 0.18, 0.40, "opposing local branches", fontsize=6.2, color=MUTED, ha="left", va="center")

    def draw_promotion(x0: float) -> None:
        color = EVENT_COLORS["promotion"]
        ax.add_patch(Ellipse((x0 + 0.085, 0.50), 0.13, 0.42, facecolor=color, edgecolor=color, alpha=0.10, lw=1.0))
        ax.plot([x0 + 0.015, x0 + 0.070, x0 + 0.150], [0.40, 0.50, 0.68], color=root_color(0), lw=1.8)
        ax.annotate("", xy=(x0 + 0.150, 0.68), xytext=(x0 + 0.070, 0.50), arrowprops=dict(arrowstyle="->", color=color, lw=2.0))
        ax.plot([x0 + 0.035, x0 + 0.095], [0.68, 0.54], color=root_color(1), lw=1.5, alpha=0.85)
        ax.scatter([x0 + 0.150], [0.68], marker="o", s=34, c=color, edgecolors="white", linewidths=0.6)
        ax.text(x0 + 0.18, 0.61, "Promotion", fontsize=7.2, color=INK, ha="left", va="center")
        ax.text(x0 + 0.18, 0.40, "compatible extension", fontsize=6.2, color=MUTED, ha="left", va="center")

    def draw_inhibition(x0: float) -> None:
        color = EVENT_COLORS["inhibition"]
        ax.add_patch(Ellipse((x0 + 0.085, 0.50), 0.13, 0.42, facecolor=color, edgecolor=color, alpha=0.10, lw=1.0))
        ax.annotate("", xy=(x0 + 0.105, 0.50), xytext=(x0 + 0.020, 0.50), arrowprops=dict(arrowstyle="->", color=root_color(0), lw=1.8))
        ax.plot([x0 + 0.115, x0 + 0.115], [0.30, 0.70], color=color, lw=3.0)
        ax.plot([x0 + 0.080, x0 + 0.150], [0.70, 0.70], color=color, lw=3.0)
        ax.plot([x0 + 0.045, x0 + 0.140], [0.30, 0.46], color=root_color(1), lw=1.5, alpha=0.85)
        ax.scatter([x0 + 0.115], [0.50], marker="s", s=32, c=color, edgecolors="white", linewidths=0.6)
        ax.text(x0 + 0.18, 0.61, "Inhibition", fontsize=7.2, color=INK, ha="left", va="center")
        ax.text(x0 + 0.18, 0.40, "blocked contact", fontsize=6.2, color=MUTED, ha="left", va="center")

    ax.text(0.015, 0.86, "Visual grammar", fontsize=8.0, color=INK, weight="semibold", ha="left", va="top")
    draw_collision(0.15)
    draw_promotion(0.44)
    draw_inhibition(0.72)
    ax.plot([0.01, 0.99], [0.04, 0.04], color=LIGHT_BORDER, lw=0.8)


def draw_mechanism_schematic_inset(parent_ax: plt.Axes, kind: str) -> None:
    """Small schematic inset inside each event panel."""
    color = EVENT_COLORS.get(kind, MUTED)
    ax = parent_ax.inset_axes([0.66, 0.06, 0.31, 0.31])
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.add_patch(Rectangle((0, 0), 1, 1, facecolor="white", edgecolor=LIGHT_BORDER, lw=0.7, alpha=0.94))

    if kind == "collision":
        ax.add_patch(Ellipse((0.50, 0.50), 0.46, 0.50, facecolor=color, edgecolor=color, alpha=0.10, lw=1.0))
        ax.annotate("", xy=(0.50, 0.50), xytext=(0.15, 0.75), arrowprops=dict(arrowstyle="->", color=root_color(0), lw=2.0))
        ax.annotate("", xy=(0.50, 0.50), xytext=(0.85, 0.25), arrowprops=dict(arrowstyle="->", color=root_color(1), lw=2.0))
        ax.scatter([0.50], [0.50], marker="x", s=90, c=color, linewidths=2.4)
        ax.text(0.50, 0.12, "collision", ha="center", va="center", fontsize=6.0, color=INK)

    elif kind == "promotion":
        ax.add_patch(Ellipse((0.50, 0.50), 0.46, 0.50, facecolor=color, edgecolor=color, alpha=0.10, lw=1.0))
        ax.plot([0.12, 0.36, 0.70, 0.88], [0.32, 0.44, 0.60, 0.72], color=root_color(0), lw=2.0)
        ax.annotate("", xy=(0.88, 0.72), xytext=(0.36, 0.44), arrowprops=dict(arrowstyle="->", color=color, lw=2.2))
        ax.plot([0.18, 0.44, 0.62], [0.74, 0.58, 0.55], color=root_color(1), lw=1.6, alpha=0.9)
        ax.scatter([0.88], [0.72], marker="o", s=42, c=color, edgecolors="white", linewidths=0.7)
        ax.text(0.50, 0.12, "promotion", ha="center", va="center", fontsize=6.0, color=INK)

    else:
        ax.add_patch(Ellipse((0.50, 0.50), 0.46, 0.50, facecolor=color, edgecolor=color, alpha=0.10, lw=1.0))
        ax.annotate("", xy=(0.47, 0.50), xytext=(0.13, 0.50), arrowprops=dict(arrowstyle="->", color=root_color(0), lw=2.0))
        ax.plot([0.55, 0.55], [0.25, 0.75], color=color, lw=3.2)
        ax.plot([0.39, 0.71], [0.75, 0.75], color=color, lw=3.2)
        ax.plot([0.18, 0.50, 0.78], [0.25, 0.42, 0.34], color=root_color(1), lw=1.6, alpha=0.9)
        ax.scatter([0.55], [0.50], marker="s", s=38, c=color, edgecolors="white", linewidths=0.7)
        ax.text(0.50, 0.12, "inhibition", ha="center", va="center", fontsize=6.0, color=INK)



def save_single_panel(fig_path_stem: Path, fig: plt.Figure, dpi: int) -> None:
    fig.savefig(fig_path_stem.with_suffix(".png"), dpi=dpi, bbox_inches="tight", facecolor="white")
    fig.savefig(fig_path_stem.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def save_event_overview(
    outdir: Path,
    display_name: str,
    projection: dict[str, Any] | None,
    meta_coords: np.ndarray,
    roots_meta: pd.DataFrame,
    tree_edges: pd.DataFrame,
    events: list[dict[str, Any]],
    args: argparse.Namespace,
) -> None:
    n_events = len(events)
    if n_events == 0:
        fig = plt.figure(figsize=(11.2, 7.8), facecolor="white")
        gs = GridSpec(2, 1, figure=fig, left=0.055, right=0.985, top=0.90, bottom=0.065, height_ratios=[0.16, 1.0], hspace=0.08)
        ax_strip = fig.add_subplot(gs[0, 0])
        plot_visual_grammar_strip(ax_strip)
        ax = fig.add_subplot(gs[1, 0])
        plot_global_event_map(ax, projection, meta_coords, roots_meta, tree_edges, [], args)
        ax.text(
            0.02,
            0.04,
            f"No local tree-tree interaction event passed min_event_score={float(args.min_event_score):.3f}.",
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=8,
            color=MUTED,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=LIGHT_BORDER, alpha=0.95),
        )
        fig.suptitle(f"{display_name}: representative local mechanisms of tree-tree interaction", fontsize=14, weight="semibold", y=0.965)
        save_single_panel(outdir / "tree_tree_interaction_event_overview_v12", fig, args.dpi)
        return

    height = 3.15 * max(n_events, 2) + 1.55
    fig = plt.figure(figsize=(14.6, height), facecolor="white")
    gs = GridSpec(
        n_events + 1,
        2,
        figure=fig,
        left=0.045,
        right=0.985,
        top=0.91,
        bottom=0.055,
        width_ratios=[1.42, 1.0],
        height_ratios=[0.22] + [1.0] * n_events,
        hspace=0.20,
        wspace=0.16,
    )

    ax_strip = fig.add_subplot(gs[0, :])
    plot_visual_grammar_strip(ax_strip)

    axA = fig.add_subplot(gs[1:, 0])
    plot_global_event_map(axA, projection, meta_coords, roots_meta, tree_edges, events, args)

    for i, event in enumerate(events):
        ax = fig.add_subplot(gs[i + 1, 1])
        plot_event_zoom(ax, event, projection, meta_coords, roots_meta, tree_edges, args)

    fig.suptitle(f"{display_name}: representative local mechanisms of tree-tree interaction", fontsize=14, weight="semibold", y=0.965)
    save_single_panel(outdir / "tree_tree_interaction_event_overview_v12", fig, args.dpi)



def save_individual_outputs(
    outdir: Path,
    display_name: str,
    projection: dict[str, Any] | None,
    meta_coords: np.ndarray,
    roots_meta: pd.DataFrame,
    tree_edges: pd.DataFrame,
    events: list[dict[str, Any]],
    args: argparse.Namespace,
) -> None:
    fig = plt.figure(figsize=(7.2, 5.8), facecolor="white")
    ax = fig.add_subplot(1, 1, 1)
    plot_global_event_map(ax, projection, meta_coords, roots_meta, tree_edges, events, args)
    ax.set_title(f"{display_name}: selected interaction-event map", loc="left", pad=7)
    save_single_panel(outdir / "global_interaction_event_map_v12", fig, args.dpi)

    for event in events:
        fig = plt.figure(figsize=(7.2, 5.8), facecolor="white")
        ax = fig.add_subplot(1, 1, 1)
        plot_event_zoom(ax, event, projection, meta_coords, roots_meta, tree_edges, args)
        stem = f"event_{int(event.get('event_rank', 0))}_{event.get('kind', 'interaction')}_zoom_v12"
        save_single_panel(outdir / stem, fig, args.dpi)


def write_events_table(outdir: Path, all_events: list[dict[str, Any]], selected: list[dict[str, Any]]) -> None:
    selected_keys = {event_key(e) for e in selected}
    rows = []
    for e in all_events:
        row = {
            "selected": event_key(e) in selected_keys,
            "event_rank": e.get("event_rank", np.nan),
            "panel_label": e.get("panel_label", ""),
            "kind": e.get("kind", ""),
            "score": e.get("score", np.nan),
            "event_level": e.get("event_level", ""),
            "pair_label": e.get("pair_label", ""),
            "pair_a": e.get("pair_a", np.nan),
            "pair_b": e.get("pair_b", np.nan),
            "center_x": e.get("center_x", np.nan),
            "center_y": e.get("center_y", np.nan),
            "source": e.get("source", np.nan),
            "target": e.get("target", np.nan),
            "node_id": e.get("node_id", np.nan),
            "root_pos": e.get("root_pos", np.nan),
            "tree_k": e.get("tree_k", np.nan),
            "tree_l": e.get("tree_l", np.nan),
            "source_table": e.get("source_table", ""),
        }
        rows.append(row)
    pd.DataFrame(rows).sort_values(["selected", "score"], ascending=[False, False]).to_csv(
        outdir / "selected_interaction_events_v12.csv", index=False, encoding="utf-8-sig"
    )


def run_one(project_root: Path, final_root: Path, dataset: str, args: argparse.Namespace) -> Path:
    run_dir = run_dir_path(final_root, dataset)
    outdir = ensure_dir(args.out_root / dataset)
    display_name = DISPLAY_NAMES.get(dataset, dataset)

    tree_edges, tree_source = load_tree_edges(run_dir)
    candidate_context_edges, candidate_context_source = load_candidate_context_edges(project_root, dataset)
    # Use candidate-graph branches as the plotting context when available, because
    # they visually match the previous candidate graph construction figure.
    plot_tree_edges = candidate_context_edges if not candidate_context_edges.empty else tree_edges
    plot_tree_source = candidate_context_source if not candidate_context_edges.empty else tree_source

    node_scores, node_source = load_node_scores(run_dir)
    collision_decisions, collision_source = load_collision_decisions(run_dir)
    edge_mod, edge_source = load_edge_modifiers(run_dir)
    pair_rel, pair_source = load_pair_relations(run_dir)

    roots_meta = load_roots_meta(run_dir, plot_tree_edges, tree_edges, node_scores, collision_decisions, edge_mod, pair_rel)
    projection, meta_coords, _ = setup_cluster_projection(project_root, final_root, dataset, args)
    if meta_coords is None:
        raise RuntimeError(f"Could not recover metacell UMAP coordinates for {dataset}. Check dense root: {args.dense_root}")

    A, soft_cols = load_soft_membership(run_dir, len(meta_coords))
    primary = np.argmax(A, axis=1) if A is not None else None

    all_events = []
    all_events.extend(build_edge_events(edge_mod, meta_coords, primary, edge_source))
    all_events.extend(build_node_events(node_scores, collision_decisions, meta_coords, primary, node_source, collision_source))
    selected = select_top_events(all_events, meta_coords, args)

    save_event_overview(outdir, display_name, projection, meta_coords, roots_meta, plot_tree_edges, selected, args)
    save_individual_outputs(outdir, display_name, projection, meta_coords, roots_meta, plot_tree_edges, selected, args)
    write_events_table(outdir, all_events, selected)

    manifest = pd.DataFrame([
        {"file": "tree_tree_interaction_event_overview_v12.png", "description": "Main data-driven event figure: global map plus selected local interaction zooms."},
        {"file": "global_interaction_event_map_v12.png", "description": "Standalone global map with selected local interaction event ROIs."},
        {"file": "event_*_zoom_v12.png", "description": "Standalone selected local interaction-event zoom panels."},
        {"file": "selected_interaction_events_v12.csv", "description": "All candidate events and selected top events after thresholding/deduplication."},
        {"file": "source_tables.txt", "description": "CSV sources detected for tree/interactions."},
    ])
    manifest.to_csv(outdir / "tree_tree_interaction_visualization_manifest_v12.csv", index=False, encoding="utf-8-sig")

    source_lines = [
        f"tree_edges: {tree_source}",
        f"plot_tree_context: {plot_tree_source}",
        f"node_scores: {node_source}",
        f"collision_decisions: {collision_source}",
        f"edge_modifiers: {edge_source}",
        f"pair_relations: {pair_source}",
        f"soft_membership_columns: {', '.join(soft_cols) if soft_cols else 'not detected'}",
        f"n_all_event_candidates: {len(all_events)}",
        f"n_selected_events: {len(selected)}",
        f"min_event_score: {float(args.min_event_score):.4f}",
    ]
    (outdir / "source_tables.txt").write_text("\n".join(source_lines) + "\n", encoding="utf-8")
    return outdir


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Visualize data-driven local tree-tree interaction events.")
    parser.add_argument("--project-root", type=Path, required=True, help="Project root, e.g. D:\\桌面\\BASE_CASCAT")
    parser.add_argument("--final-root", type=Path, default=None, help="Final tree-result root, e.g. D:\\桌面\\BASE_CASCAT\\outputs\\outputs")
    parser.add_argument("--datasets", nargs="+", default=["all"], help="Dataset names or 'all'.")
    parser.add_argument("--out-root", type=Path, default=Path("outputs/CB_figure/tree_tree_interaction_v12"))
    parser.add_argument("--dense-root", default="data/raw_cell_dense_embedding_bundle", help="Dense raw-cell UMAP bundle root.")
    parser.add_argument("--cluster-n-clusters", default="auto", help="Use auto to match the auto-k cluster figure or pass an integer.")
    parser.add_argument("--cluster-min-clusters", type=int, default=14)
    parser.add_argument("--cluster-max-clusters", type=int, default=35)
    parser.add_argument("--random-state", type=int, default=20260706)
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--max-events", type=int, default=3)
    parser.add_argument("--max-events-per-kind", type=int, default=1)
    parser.add_argument("--min-event-score", type=float, default=0.15)
    parser.add_argument("--min-event-distance-frac", type=float, default=0.065)
    parser.add_argument("--zoom-frac", type=float, default=0.16, help="Fraction of global UMAP span used in zoom panels.")
    parser.add_argument("--max-global-tree-edges-per-root", type=int, default=0, help="Maximum retained context edges per root in global panel. 0 means draw all available candidate-graph context edges.")
    parser.add_argument("--max-global-event-edges", type=int, default=160, help="Maximum local event edges overdrawn in global panel.")
    parser.add_argument("--max-zoom-tree-edges", type=int, default=120, help="Maximum local root-pair tree edges in each zoom panel.")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    project_root = args.project_root.resolve()
    final_root = args.final_root.resolve() if args.final_root is not None else final_root_dir(project_root)
    args.out_root = (project_root / args.out_root) if not args.out_root.is_absolute() else args.out_root
    ensure_dir(args.out_root)

    datasets = parse_dataset_arg(args.datasets)
    print("[RUN] tree-tree interaction representative-mechanism visualization v12", flush=True)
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

    pd.DataFrame(out_rows).to_csv(args.out_root / "run_manifest_tree_tree_interaction_v12.csv", index=False, encoding="utf-8-sig")

    if failures:
        print("\n[FAILURES]", flush=True)
        for item in failures:
            print(item, flush=True)
        return 1

    print("\n[DONE] all requested datasets completed", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
