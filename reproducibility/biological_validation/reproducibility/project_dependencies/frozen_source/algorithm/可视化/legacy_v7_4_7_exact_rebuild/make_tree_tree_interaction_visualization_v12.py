#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
Tree-tree interaction event visualization v12 for CASCAT-MR-CMI-E-Gate.

This version keeps the legacy representative-mechanism layout while making the
global panel complete:
- It does NOT force collision / promotion / inhibition to appear in every dataset.
- Panel A displays every unique formal relation event that passes the frozen
  legacy_event_threshold (min_event_score), without top-N or spatial thinning.
- It selects at most one representative event per mechanism only for the local
  B/C/D zoom panels.
- Panel A now tries to reuse candidate-graph output edge tables when available,
  so the global context branches match the previous candidate-graph figure much more closely.
- Root-overlapping edges are converted to a grey shared-context layer, avoiding red/blue alpha blending that looked purple.
- Each zoom panel uses the two related root hues with formal pseudotime
  luminance (early dark, late light), keeps unrelated cells grey, only draws
  the relevant local root-pair context, and includes a fixed schematic inset.

Main figure:
Top strip: fixed visual grammar for collision, promotion and inhibition
A: Global cluster manifold with all formal relations and numbered representative ROIs
B/C/D: Representative local mechanisms on root-pseudotime backgrounds

Recommended usage:
python algorithms\make_tree_tree_interaction_visualization_v12.py ^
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
import textwrap
import traceback
from pathlib import Path
from types import ModuleType
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.colors import to_rgb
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
    raise FileNotFoundError(f"No run directory found for {dataset}: {primary} / {fallback}")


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
    return pd.read_csv(path) if path.is_file() else pd.DataFrame()


def repair_legacy_chinese_text(value: Any) -> Any:
    """Recover Chinese text that was previously serialized through GBK bytes."""
    if not isinstance(value, str):
        return value
    for source_encoding in ("latin1", "cp1252"):
        try:
            repaired = value.encode(source_encoding).decode("gbk")
        except (UnicodeEncodeError, UnicodeDecodeError):
            continue
        if any("\u4e00" <= char <= "\u9fff" for char in repaired):
            return repaired
    return value


def load_event_biology(
    project_root: Path, dataset: str
) -> dict[int, dict[str, str]]:
    """Load optional post-annotation labels for stable representative events."""
    path = (
        project_root
        / "outputs"
        / "CB_figure_v7_4_7_FINAL_legacy_code_rebuild"
        / "04_tree_tree_interaction_v12"
        / "biological_interpretation"
        / "ALL7_CROSS_TREE_INTERACTION_EVENTS_BIOLOGY.csv.gz"
    )
    if not path.is_file():
        return {}
    table = pd.read_csv(path)
    required = {
        "dataset", "overview_event_id", "representative_zoom",
        "trajectory_a", "trajectory_b", "local_context",
        "biological_interpretation",
    }
    if not required.issubset(table.columns):
        return {}
    representative = table.loc[
        table["dataset"].astype(str).eq(dataset)
        & table["representative_zoom"].fillna(False).astype(bool)
    ].copy()
    result: dict[int, dict[str, str]] = {}
    for row in representative.itertuples(index=False):
        event_id = int(row.overview_event_id)
        result[event_id] = {
            "trajectory_a": str(repair_legacy_chinese_text(row.trajectory_a)),
            "trajectory_b": str(repair_legacy_chinese_text(row.trajectory_b)),
            "local_context": str(repair_legacy_chinese_text(row.local_context)),
            "biological_interpretation": str(
                repair_legacy_chinese_text(row.biological_interpretation)
            ),
        }
    return result


def first_existing_csv(run_dir: Path, names: list[str]) -> tuple[pd.DataFrame, str]:
    for name in names:
        p = run_dir / name
        if p.is_file():
            table = pd.read_csv(p)
            if not table.empty:
                return table, name
    return pd.DataFrame(), ""


def setup_cluster_projection(
    project_root: Path,
    final_root: Path,
    dataset: str,
    args: argparse.Namespace,
) -> tuple[dict[str, Any] | None, np.ndarray | None, pd.DataFrame]:
    data_dir = (
        project_root
        / "NicheForest_v7_4_6_all7_reproduction_bundle"
        / "data"
        / dataset
    )
    current = pd.read_csv(data_dir / "cell_cluster_mapping.csv")
    mapping = pd.read_csv(data_dir / "cell_to_metacell.csv").sort_values(
        "cell_index"
    ).reset_index(drop=True)
    dense = pd.read_csv(
        project_root
        / "data"
        / "raw_cell_dense_embedding_bundle"
        / dataset
        / "raw_cell_dense_coordinates.csv.gz",
        usecols=["umap_1", "umap_2"],
    )
    if len(current) != len(mapping) or len(current) != len(dense):
        raise ValueError(f"{dataset}: current cluster/mapping/dense rows differ")
    cluster_names = sorted(
        current["cluster"].astype(str).unique(),
        key=lambda value: int("".join(ch for ch in value if ch.isdigit()) or 10**9),
    )
    cluster_to_int = {name: i for i, name in enumerate(cluster_names)}
    labels = current["cluster"].astype(str).map(cluster_to_int).to_numpy(int)
    node_names = (
        pd.read_csv(data_dir / "biological_node_domains.csv")
        .sort_values("node_id")["node_name"]
        .astype(str)
        .tolist()
    )
    name_to_index = {name: i for i, name in enumerate(node_names)}
    meta_index = (
        mapping["metacell_id"].astype(str).map(name_to_index).fillna(-1).to_numpy(int)
    )
    coords = dense[["umap_1", "umap_2"]].apply(
        pd.to_numeric, errors="coerce"
    ).to_numpy(float)
    valid = (meta_index >= 0) & np.isfinite(coords).all(axis=1)
    centroid = (
        pd.DataFrame(
            {
                "meta_index": meta_index[valid],
                "umap_1": coords[valid, 0],
                "umap_2": coords[valid, 1],
            }
        )
        .groupby("meta_index")[["umap_1", "umap_2"]]
        .mean()
        .reindex(range(len(node_names)))
    )
    meta_coords = centroid.to_numpy(float)
    if not np.isfinite(meta_coords).all():
        raise ValueError(f"{dataset}: metacell UMAP centroid is incomplete")
    cluster_colors = [plt.get_cmap("tab20")(i % 20) for i in range(len(cluster_names))]
    projection = {
        "coords": coords,
        "labels": labels,
        "meta_index": meta_index,
        "_cluster_colors": cluster_colors,
        "source": "current formal clusters + accepted raw-cell UMAP",
    }
    pseudotime_path = (
        project_root
        / "outputs"
        / "CB_figure_v7_4_7_FINAL_legacy_code_rebuild"
        / "06_final_exact_anchor_direction_v3"
        / dataset
        / "pseudotime_background_metacell_v3.csv"
    )
    if pseudotime_path.is_file():
        pseudotime = pd.read_csv(pseudotime_path)
        required = {"node_id", "primary_root", "display_pseudotime"}
        if not required.issubset(pseudotime.columns):
            raise ValueError(
                f"{dataset}: pseudotime background lacks columns "
                f"{sorted(required - set(pseudotime.columns))}"
            )
        pseudotime["node_id"] = pd.to_numeric(
            pseudotime["node_id"], errors="raise"
        ).astype(int)
        pseudotime["primary_root"] = pd.to_numeric(
            pseudotime["primary_root"], errors="coerce"
        )
        pseudotime["display_pseudotime"] = pd.to_numeric(
            pseudotime["display_pseudotime"], errors="coerce"
        )
        pseudotime = pseudotime.set_index("node_id").reindex(
            range(len(node_names))
        )
        projection["_meta_primary_root"] = (
            pseudotime["primary_root"].fillna(-1).to_numpy(int)
        )
        projection["_meta_pseudotime"] = pseudotime[
            "display_pseudotime"
        ].to_numpy(float)
        projection["_zoom_background_source"] = str(pseudotime_path)
    return projection, meta_coords, pd.DataFrame(index=node_names)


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


def contrast_stretch_pseudotime(values: np.ndarray) -> np.ndarray:
    """Monotonically stretch formal pseudotime for colour display only."""
    values = np.asarray(values, dtype=float)
    out = np.full(values.shape, np.nan, dtype=float)
    finite = np.isfinite(values)
    if not finite.any():
        return out
    support = np.unique(values[finite])
    if len(support) == 1:
        out[finite] = 0.0
        return out
    lo, hi = np.quantile(support, [0.02, 0.98])
    if not np.isfinite(lo) or not np.isfinite(hi) or hi - lo < 1e-12:
        lo, hi = float(support.min()), float(support.max())
    if hi - lo < 1e-12:
        out[finite] = 0.0
    else:
        out[finite] = np.clip(
            (values[finite] - lo) / (hi - lo), 0.0, 1.0
        )
    return out


def root_pseudotime_rgb(root_pos: int, pseudotime: np.ndarray) -> np.ndarray:
    """Early cells are dark and late cells are light within one root hue."""
    base = np.asarray(to_rgb(root_color(root_pos)), dtype=float)
    pt = np.clip(np.asarray(pseudotime, dtype=float), 0.0, 1.0)
    # Five monotonic display levels are easier to read than a near-continuous
    # ramp in a dense local UMAP.  Early cells stay saturated (not black), and
    # late cells retain enough root hue to distinguish neighbouring roots.
    pt_level = np.minimum(np.floor(pt * 5.0), 4.0) / 4.0
    early = 0.38 * base
    late = 0.08 * base + 0.92
    return (
        early[None, :] * (1.0 - pt_level[:, None])
        + late[None, :] * pt_level[:, None]
    )


def draw_root_pseudotime_background_zoom(
    ax: plt.Axes,
    projection: dict[str, Any] | None,
    event: dict[str, Any],
    xlim: tuple[float, float],
    ylim: tuple[float, float],
) -> None:
    """Draw only zoom panels with root hues and formal pseudotime luminance.

    Cells assigned to either root in the strict relation pair keep that root's
    hue.  Early pseudotime is dark and late pseudotime is light.  All unrelated
    cells remain light grey.  Panel A deliberately continues to use clusters.
    """
    ax.set_facecolor("white")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color(LIGHT_BORDER)
        spine.set_linewidth(0.75)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal", adjustable="box")

    if projection is None:
        return
    required = {
        "coords", "meta_index", "_meta_primary_root", "_meta_pseudotime"
    }
    if not required.issubset(projection):
        raise ValueError(
            "Root-pseudotime zoom background is unavailable; missing "
            + ", ".join(sorted(required - set(projection)))
        )

    coords = np.asarray(projection["coords"], dtype=float)
    meta_index = np.asarray(projection["meta_index"], dtype=int)
    meta_root = np.asarray(projection["_meta_primary_root"], dtype=int)
    meta_pt = np.asarray(projection["_meta_pseudotime"], dtype=float)
    cell_root = np.full(len(coords), -1, dtype=int)
    cell_pt = np.full(len(coords), np.nan, dtype=float)
    mapped = (meta_index >= 0) & (meta_index < len(meta_root))
    cell_root[mapped] = meta_root[meta_index[mapped]]
    cell_pt[mapped] = meta_pt[meta_index[mapped]]

    local = (
        np.isfinite(coords).all(axis=1)
        & (coords[:, 0] >= xlim[0])
        & (coords[:, 0] <= xlim[1])
        & (coords[:, 1] >= ylim[0])
        & (coords[:, 1] <= ylim[1])
    )
    pair_roots = event_pair_roots(event)
    related = local & np.isin(cell_root, pair_roots) & np.isfinite(cell_pt)
    unrelated_ids = np.flatnonzero(local & ~related)
    if len(unrelated_ids):
        ax.scatter(
            coords[unrelated_ids, 0],
            coords[unrelated_ids, 1],
            s=0.18,
            c="#E3E7EC",
            alpha=0.06,
            linewidths=0,
            rasterized=True,
            zorder=0,
        )

    for root_pos in pair_roots:
        all_root = (cell_root == int(root_pos)) & np.isfinite(cell_pt)
        all_root_ids = np.flatnonzero(all_root)
        local_keep = local[all_root_ids]
        ids = all_root_ids[local_keep]
        if len(ids) == 0:
            continue
        # A local monotonic stretch makes pseudotime variation readable inside
        # the small ROI without changing ordering or any formal values.
        display_pt = contrast_stretch_pseudotime(cell_pt[ids])
        rgb = root_pseudotime_rgb(
            int(root_pos), display_pt
        )
        ax.scatter(
            coords[ids, 0],
            coords[ids, 1],
            s=1.25,
            c=rgb,
            alpha=0.98,
            linewidths=0,
            rasterized=True,
            zorder=1,
        )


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
    if {"node_id", "root_pos", "A_ik"}.issubset(table.columns):
        pivot = (
            table.pivot_table(
                index="node_id",
                columns="root_pos",
                values="A_ik",
                aggfunc="first",
                fill_value=0.0,
            )
            .reindex(range(n_nodes), fill_value=0.0)
            .sort_index(axis=1)
        )
        return pivot.to_numpy(float), [f"A_R{int(col)}" for col in pivot.columns]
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
    c = np.maximum.reduce([
        score_col(df, ["collision_edge_score", "collision_score_v2", "interaction_boundary"]).to_numpy(float),
        score_col(df, ["conflict_edge_score", "interaction_conflict", "conflict_score"]).to_numpy(float),
        score_col(df, ["merge_edge_score", "interaction_merge", "merge_score"]).to_numpy(float),
    ])
    scores = pd.DataFrame({"promotion": p.to_numpy(float), "inhibition": h.to_numpy(float), "collision": c}, index=df.index)

    events: list[dict[str, Any]] = []
    for idx, row in df.iterrows():
        vals = scores.loc[idx]
        # One formal edge may carry more than one non-zero relation modifier.
        # Preserve every relation channel; do not collapse the edge to argmax.
        for kind in ["collision", "promotion", "inhibition"]:
            score = float(vals[kind])
            if not np.isfinite(score) or score <= 0:
                continue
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
            # Preserve all non-zero node-level relation channels.
            for kind in ["collision", "promotion", "inhibition"]:
                score = float(vals[kind])
                if not np.isfinite(score) or score <= 0:
                    continue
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


def is_cross_tree_event(event: dict[str, Any]) -> bool:
    """Keep only events that explicitly connect two different root trees."""
    pair_a = event.get("pair_a")
    pair_b = event.get("pair_b")
    if pair_a is None or pair_b is None:
        return False
    try:
        if pd.isna(pair_a) or pd.isna(pair_b):
            return False
        return int(pair_a) != int(pair_b)
    except (TypeError, ValueError):
        return str(pair_a) != str(pair_b)


def load_displayed_component_support(
    project_root: Path,
    dataset: str,
    roots_meta: pd.DataFrame,
) -> tuple[dict[int, dict[str, Any]], pd.DataFrame, str]:
    """Load the exact formal components used by the accepted direction overview.

    The direction overview intentionally displays one representative component
    per root.  Tree-tree relations must use the same component scope; otherwise
    relations from hundreds of undisplayed forest components appear beside an
    apparently independent representative trajectory.
    """
    audit_path = (
        project_root
        / "outputs"
        / "CB_figure_v7_4_7_FINAL_legacy_code_rebuild"
        / "06_final_exact_anchor_direction_v3"
        / dataset
        / "DISPLAY_SEGMENT_DIRECTION_AUDIT.csv"
    )
    mst_path = (
        project_root
        / "outputs"
        / "v7_4_7_0_all7_relation_aware_FINAL"
        / "trees"
        / dataset
        / "COMPONENT_MST_EDGES.csv"
    )
    if not audit_path.is_file() or not mst_path.is_file():
        raise FileNotFoundError(
            f"{dataset}: representative-component support missing: "
            f"{audit_path} / {mst_path}"
        )

    audit = pd.read_csv(audit_path)
    selected = (
        audit.loc[audit["figure"].astype(str).eq("overview"), ["root_cluster", "component_id"]]
        .drop_duplicates()
        .copy()
    )
    selected["root_cluster"] = selected["root_cluster"].astype(str)
    selected["component_id"] = pd.to_numeric(selected["component_id"], errors="raise").astype(int)
    root_to_pos = dict(
        zip(roots_meta["root_id"].astype(str), roots_meta["root_pos"].astype(int))
    )
    missing_roots = sorted(set(selected["root_cluster"]) - set(root_to_pos))
    if missing_roots:
        raise ValueError(f"{dataset}: selected components do not align to roots: {missing_roots}")

    mst = pd.read_csv(mst_path)
    mst["root_cluster"] = mst["root_cluster"].astype(str)
    mst["component_id"] = pd.to_numeric(mst["component_id"], errors="raise").astype(int)
    mst["source"] = pd.to_numeric(mst["source"], errors="raise").astype(int)
    mst["target"] = pd.to_numeric(mst["target"], errors="raise").astype(int)

    support: dict[int, dict[str, Any]] = {}
    for row in selected.itertuples(index=False):
        root_id = str(row.root_cluster)
        component_id = int(row.component_id)
        root_pos = int(root_to_pos[root_id])
        edges = mst.loc[
            mst["root_cluster"].eq(root_id) & mst["component_id"].eq(component_id),
            ["source", "target"],
        ].copy()
        if edges.empty:
            raise ValueError(
                f"{dataset}: selected component has no formal MST edges: "
                f"{root_id} component {component_id}"
            )
        edge_set = {
            tuple(sorted((int(source), int(target))))
            for source, target in edges.itertuples(index=False, name=None)
        }
        node_set = set(edges[["source", "target"]].to_numpy().ravel().astype(int))
        support[root_pos] = {
            "root_id": root_id,
            "component_id": component_id,
            "nodes": node_set,
            "edges": edge_set,
        }
    segments = audit.loc[
        audit["figure"].astype(str).eq("overview"),
        ["root_cluster", "segment_start", "segment_end"],
    ].copy()
    segments["root_cluster"] = segments["root_cluster"].astype(str)
    segments["source"] = pd.to_numeric(segments["segment_start"], errors="raise").astype(int)
    segments["target"] = pd.to_numeric(segments["segment_end"], errors="raise").astype(int)
    segments["root_pos"] = segments["root_cluster"].map(root_to_pos)
    if segments["root_pos"].isna().any():
        raise ValueError(f"{dataset}: displayed skeleton segments do not align to roots")
    context = (
        segments[["source", "target", "root_pos"]]
        .drop_duplicates()
        .reset_index(drop=True)
    )
    context["root_pos"] = context["root_pos"].astype(int)
    context = collapse_root_overlapping_edges(context)
    description = (
        f"final representative skeleton segments from {audit_path}; "
        + ", ".join(
            f"R{root_pos}:{item['root_id']}/component_{item['component_id']}"
            for root_pos, item in sorted(support.items())
        )
    )
    return support, context, description


def component_support_edge_table(
    support: dict[int, dict[str, Any]]
) -> pd.DataFrame:
    """Recover every formal MST edge from the displayed representative components."""
    rows = []
    for root_pos, item in sorted(support.items()):
        for source, target in sorted(item["edges"]):
            rows.append(
                {
                    "source": int(source),
                    "target": int(target),
                    "root_pos": int(root_pos),
                    "_context_kind": "formal_component_mst_support",
                }
            )
    if not rows:
        return pd.DataFrame(columns=["source", "target", "root_pos"])
    return pd.DataFrame(rows).drop_duplicates(
        ["source", "target", "root_pos"]
    ).reset_index(drop=True)


def restrict_events_to_displayed_component_interactions(
    events: list[dict[str, Any]],
    support: dict[int, dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Keep only events with real support in two displayed final components.

    Edge events require the exact undirected edge to occur in both selected
    component MSTs.  Node events require the exact node to occur in both.  The
    second edge root is derived from formal shared-edge support, never from
    maximal soft membership at an endpoint.
    """
    retained: list[dict[str, Any]] = []
    stats = {
        "n_raw_relation_channel_events": len(events),
        "n_edge_events_outside_selected_root_component": 0,
        "n_edge_events_without_exact_shared_edge": 0,
        "n_node_events_without_exact_shared_node": 0,
    }
    for event in events:
        if "source" in event and "target" in event:
            root_pos = event.get("root_pos")
            if root_pos is None or int(root_pos) not in support:
                stats["n_edge_events_outside_selected_root_component"] += 1
                continue
            root_pos = int(root_pos)
            edge = tuple(sorted((int(event["source"]), int(event["target"]))))
            if edge not in support[root_pos]["edges"]:
                stats["n_edge_events_outside_selected_root_component"] += 1
                continue
            partners = [
                other
                for other, other_support in support.items()
                if other != root_pos and edge in other_support["edges"]
            ]
            if not partners:
                stats["n_edge_events_without_exact_shared_edge"] += 1
                continue
            for other in partners:
                item = dict(event)
                item["pair_a"], item["pair_b"] = sorted((root_pos, int(other)))
                item["pair_label"] = pair_text((item["pair_a"], item["pair_b"]))
                item["support_scope"] = "exact_shared_edge_in_displayed_components"
                retained.append(item)
            continue

        node = event.get("node_id")
        pair_a = event.get("pair_a")
        pair_b = event.get("pair_b")
        if node is None or pair_a is None or pair_b is None:
            stats["n_node_events_without_exact_shared_node"] += 1
            continue
        pair_a, pair_b = int(pair_a), int(pair_b)
        if (
            pair_a not in support
            or pair_b not in support
            or int(node) not in support[pair_a]["nodes"]
            or int(node) not in support[pair_b]["nodes"]
        ):
            stats["n_node_events_without_exact_shared_node"] += 1
            continue
        item = dict(event)
        item["pair_a"], item["pair_b"] = sorted((pair_a, pair_b))
        item["pair_label"] = pair_text((item["pair_a"], item["pair_b"]))
        item["support_scope"] = "exact_shared_node_in_displayed_components"
        retained.append(item)

    stats["n_strict_displayed_component_interaction_candidates"] = len(retained)
    return retained, stats


def all_display_events(events: list[dict[str, Any]], args: argparse.Namespace) -> list[dict[str, Any]]:
    """Return every unique formal relation event above the frozen display threshold.

    This function performs only exact duplicate collapse. It intentionally does
    not apply top-N selection, per-kind caps, spatial thinning or sampling.
    """
    min_score = float(args.min_event_score)
    best_by_key: dict[tuple[Any, ...], dict[str, Any]] = {}
    for event in events:
        if not is_cross_tree_event(event):
            continue
        score = float(event.get("score", 0.0))
        if not np.isfinite(score) or score < min_score:
            continue
        key = event_key(event)
        if key not in best_by_key or score > float(best_by_key[key].get("score", 0.0)):
            best_by_key[key] = event
    complete = sorted(
        best_by_key.values(),
        key=lambda x: (
            ["collision", "promotion", "inhibition"].index(str(x.get("kind")))
            if str(x.get("kind")) in {"collision", "promotion", "inhibition"}
            else 99,
            -float(x.get("score", 0.0)),
            str(event_key(x)),
        ),
    )
    for index, event in enumerate(complete, start=1):
        event["overview_event_id"] = index
    return complete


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

    valid = all_display_events(events, args)
    if not valid:
        return []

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

    # Keep a fixed collision / promotion / inhibition panel order so every
    # dataset uses the same visual grammar.
    kind_order = {"collision": 0, "promotion": 1, "inhibition": 2}
    selected = sorted(
        selected,
        key=lambda x: (kind_order.get(str(x.get("kind")), 99), -float(x["score"])),
    )[:max_events]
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


def draw_formal_component_support_underlay(
    ax: plt.Axes,
    formal_support_edges: pd.DataFrame,
    meta_coords: np.ndarray,
) -> None:
    """Draw relation-supporting formal MST edges behind the hero skeleton.

    Showing the exact edge, or the immediate incident edges of a shared-node
    event, prevents a relation marker from appearing detached when the
    simplified directional hero skeleton omits that local branch.
    """
    if formal_support_edges.empty:
        return
    for row in formal_support_edges.itertuples(index=False):
        root_pos = int(row.root_pos)
        shared = root_pos < 0
        draw_edge(
            ax,
            meta_coords,
            int(row.source),
            int(row.target),
            color="#7F8994" if shared else root_color(root_pos),
            lw=0.48 if shared else 0.40,
            alpha=0.34 if shared else 0.24,
            linestyle="-",
            solid_capstyle="round",
            zorder=1,
        )


def relation_event_support_edges(
    formal_support_edges: pd.DataFrame,
    events: list[dict[str, Any]],
) -> pd.DataFrame:
    """Select only formal edges directly supporting displayed relations."""
    if formal_support_edges.empty or not events:
        return formal_support_edges.iloc[0:0].copy()
    keep = np.zeros(len(formal_support_edges), dtype=bool)
    source = formal_support_edges["source"].astype(int).to_numpy()
    target = formal_support_edges["target"].astype(int).to_numpy()
    for event in events:
        if "source" in event and "target" in event:
            event_source = int(event["source"])
            event_target = int(event["target"])
            keep |= (
                ((source == event_source) & (target == event_target))
                | ((source == event_target) & (target == event_source))
            )
        elif "node_id" in event:
            node = int(event["node_id"])
            keep |= (source == node) | (target == node)
    return formal_support_edges.loc[keep].drop_duplicates(
        ["source", "target", "root_pos"]
    ).reset_index(drop=True)



def event_focused_support_edges(
    formal_support_edges: pd.DataFrame,
    event: dict[str, Any],
    hops: int = 2,
) -> pd.DataFrame:
    """Keep only trajectory support close to the displayed relation endpoints."""
    if formal_support_edges.empty:
        return formal_support_edges.copy()

    roots = event_pair_roots(event)
    sub = formal_support_edges.copy()

    if roots:
        sub = sub[
            sub["root_pos"].isin(roots)
            | sub["root_pos"].eq(-1)
        ].copy()

    seeds: set[int] = set()

    for key in ["source", "target", "node_id"]:
        if key in event and pd.notna(event.get(key)):
            seeds.add(int(event[key]))

    if not seeds or sub.empty:
        return sub.iloc[0:0].copy()

    keep_nodes = set(seeds)
    frontier = set(seeds)

    for _ in range(max(1, int(hops))):
        new_nodes: set[int] = set()

        for row in sub.itertuples(index=False):
            u = int(row.source)
            v = int(row.target)

            if u in frontier or v in frontier:
                new_nodes.add(u)
                new_nodes.add(v)

        new_nodes -= keep_nodes

        if not new_nodes:
            break

        keep_nodes |= new_nodes
        frontier = new_nodes

    mask = (
        sub["source"].astype(int).isin(keep_nodes)
        & sub["target"].astype(int).isin(keep_nodes)
    )

    return (
        sub.loc[mask]
        .drop_duplicates(["source", "target", "root_pos"])
        .reset_index(drop=True)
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
        sub = tree_edges[
            tree_edges["root_pos"].isin(roots)
            | tree_edges["root_pos"].eq(-1)
        ].copy()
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
            color="#7F8994" if rp < 0 else root_color(rp),
            lw=1.55 if not global_panel else 1.05,
            alpha=0.92 if not global_panel else 0.64,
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
    formal_support_edges: pd.DataFrame,
    args: argparse.Namespace,
) -> None:
    kind = str(event["kind"])
    color = EVENT_COLORS.get(kind, MUTED)
    xlim, ylim = roi_limits(event, meta_coords, float(args.zoom_frac))
    draw_root_pseudotime_background_zoom(ax, projection, event, xlim, ylim)
    zoom_support_edges = event_focused_support_edges(
        formal_support_edges,
        event,
        hops=2,
    )

    draw_event_local_edges(
        ax,
        zoom_support_edges,
        meta_coords,
        event,
        xlim,
        ylim,
        max_edges=min(int(args.max_zoom_tree_edges), 24),
        global_panel=False,
    )
    draw_roots(ax, meta_coords, roots_meta)
    draw_event_mechanism(
        ax, event, formal_support_edges, meta_coords, xlim, ylim
    )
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
    pair_roots = event_pair_roots(event)
    local_context = str(event.get("local_context", "")).strip()
    biology_lines = []
    if local_context:
        biology_lines = textwrap.wrap(
            f"局部生物学：{local_context}",
            width=29,
            break_long_words=False,
            break_on_hyphens=False,
        )
    display_note = "\n".join(
        biology_lines
        + [
            f"R{' / R'.join(str(root) for root in pair_roots)}："
            "早期深、晚期浅；无关细胞灰色"
        ]
    )
    ax.text(
        0.02,
        0.02,
        display_note,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=5.7,
        color=MUTED,
        bbox=dict(
            boxstyle="round,pad=0.18",
            facecolor="white",
            edgecolor=LIGHT_BORDER,
            alpha=0.86,
        ),
        zorder=12,
    )
    panel = event.get("panel_label", "")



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



def draw_all_relation_events(
    ax: plt.Axes,
    meta_coords: np.ndarray,
    events: list[dict[str, Any]],
) -> dict[str, int]:
    """Draw every complete formal relation event without top-N thinning."""
    counts: dict[str, int] = {}
    marker_by_kind = {"collision": "X", "promotion": "o", "inhibition": "s"}
    for kind in ["collision", "promotion", "inhibition"]:
        subset = [e for e in events if e.get("kind") == kind]
        counts[kind] = len(subset)
        if not subset:
            continue

        event_xy = []
        event_scores = []
        for event in subset:
            source = event.get("source", None)
            target = event.get("target", None)
            if source is not None and target is not None and pd.notna(source) and pd.notna(target):
                i, j = int(source), int(target)
                if 0 <= i < len(meta_coords) and 0 <= j < len(meta_coords) and np.isfinite(meta_coords[[i, j]]).all():
                    # One marker per complete edge relation at the exact edge
                    # midpoint. This preserves every relation while avoiding a
                    # many-thousand-segment hairball in dense datasets.
                    event_xy.append(((meta_coords[i] + meta_coords[j]) / 2.0).tolist())
                    event_scores.append(float(event.get("score", 0.0)))
                    continue
            x, y = float(event.get("center_x", np.nan)), float(event.get("center_y", np.nan))
            if np.isfinite(x) and np.isfinite(y):
                event_xy.append([x, y])
                event_scores.append(float(event.get("score", 0.0)))

        if event_xy:
            xy = np.asarray(event_xy, dtype=float)
            scores = np.asarray(event_scores, dtype=float)
            sizes = 7.0 + 16.0 * np.clip(scores, 0.0, 1.0)
            ax.scatter(
                xy[:, 0],
                xy[:, 1],
                s=sizes,
                marker=marker_by_kind[kind],
                c=EVENT_COLORS[kind],
                edgecolors="none",
                linewidths=0.0,
                alpha=0.58 if kind == "collision" else (0.56 if kind == "promotion" else 0.68),
                zorder=4,
            )
    return counts


def plot_global_event_map(
    ax: plt.Axes,
    projection: dict[str, Any] | None,
    meta_coords: np.ndarray,
    roots_meta: pd.DataFrame,
    tree_edges: pd.DataFrame,
    formal_support_edges: pd.DataFrame,
    all_events: list[dict[str, Any]],
    representative_events: list[dict[str, Any]],
    args: argparse.Namespace,
) -> None:
    draw_cluster_background(ax, projection, alpha=0.34, max_per_cluster=18000, point_size=0.40)
    draw_formal_component_support_underlay(
        ax,
        relation_event_support_edges(formal_support_edges, all_events),
        meta_coords,
    )
    draw_global_tree_context(ax, tree_edges, meta_coords, representative_events, args)
    relation_counts = draw_all_relation_events(ax, meta_coords, all_events)
    if not all_events:
        ax.text(
            0.50,
            0.055,
            "No formal cross-tree relation among the displayed representative components",
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=8.0,
            color=MUTED,
            bbox=dict(
                boxstyle="round,pad=0.28",
                facecolor="white",
                edgecolor=LIGHT_BORDER,
                alpha=0.94,
            ),
            zorder=12,
        )
    for event in representative_events:
        xlim, ylim = roi_limits(event, meta_coords, float(args.zoom_frac))
        draw_event_local_edges(
            ax,
            formal_support_edges,
            meta_coords,
            event,
            xlim,
            ylim,
            max_edges=int(args.max_global_event_edges),
            global_panel=True,
        )
        draw_event_box_on_global(ax, event, meta_coords, args)
    draw_roots(ax, meta_coords, roots_meta)

    handles = [
        Line2D(
            [0],
            [0],
            color="#808A96",
            lw=1.8,
            alpha=0.70,
            label="Faint formal relation support; grey = shared branch",
        )
    ]
    for _, row in roots_meta.iterrows():
        rp = int(row["root_pos"])
        rid = str(row["root_id"])
        handles.append(Line2D([0], [0], color=root_color(rp), lw=2.0, label=f"R{rp}: {rid}"))
    event_markers = {"collision": "X", "promotion": "o", "inhibition": "s"}
    for kind in ["collision", "promotion", "inhibition"]:
        handles.append(
            Line2D(
                [0],
                [0],
                marker=event_markers[kind],
                linestyle="none",
                markerfacecolor=EVENT_COLORS[kind],
                markeredgecolor="none",
                markersize=5.0,
                label=f"{EVENT_LABELS[kind]} (all n={relation_counts.get(kind, 0)})",
            )
        )
    if handles:
        ax.legend(handles=handles, loc="upper right", fontsize=6.0, frameon=True, facecolor="white", edgecolor=LIGHT_BORDER, framealpha=0.96)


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
    formal_support_edges: pd.DataFrame,
    all_events: list[dict[str, Any]],
    representative_events: list[dict[str, Any]],
    args: argparse.Namespace,
) -> None:

    # --------------------------------------------------------
    # Display every formal relation supplied by the frozen
    # wrapper. For xenium_breast this is E1/E2/E3.
    # --------------------------------------------------------
    display_events = list(representative_events)

    kind_rank = {
        "collision": 0,
        "promotion": 1,
        "inhibition": 2,
    }

    display_events = sorted(
        display_events,
        key=lambda ev: (
            kind_rank.get(str(ev.get("kind", "")), 99),
            -float(ev.get("score", 0.0)),
        ),
    )

    if not display_events:
        display_events = [None]

    for i, event in enumerate(display_events):
        if event is None:
            continue

        event["event_rank"] = i + 1
        event["event_code"] = f"E{i + 1}"
        event["panel_label"] = chr(ord("b") + i)

    n_zoom = len(display_events)

    # Compact manuscript-oriented canvas.
    if n_zoom == 1:
        fig_h = 5.7
    elif n_zoom == 2:
        fig_h = 7.1
    elif n_zoom == 3:
        fig_h = 8.5
    else:
        fig_h = 2.3 + 2.0 * n_zoom

    fig = plt.figure(
        figsize=(14.2, fig_h),
        facecolor="white",
    )

    gs = GridSpec(
        n_zoom,
        2,
        figure=fig,
        left=0.045,
        right=0.985,

        # Leave modest space for later composite-level title.
        top=0.955,
        bottom=0.060,

        width_ratios=[1.82, 0.68],
        hspace=0.22,
        wspace=0.12,
    )

    # ========================================================
    # PANEL a ? global relation map
    # ========================================================
    axA = fig.add_subplot(gs[:, 0])

    actual_events = [
        event for event in display_events
        if event is not None
    ]

    plot_global_event_map(
        axA,
        projection,
        meta_coords,
        roots_meta,
        tree_edges,
        formal_support_edges,
        all_events,
        actual_events,
        args,
    )

    # Remove legacy internal title unconditionally.
    axA.set_title("")

    # Centre actual equal-aspect axes within its available cell.
    axA.set_anchor("C")

    zoom_axes = []

    # ========================================================
    # PANELS b/c/d/... ? relation zooms
    # ========================================================
    for i, event in enumerate(display_events):

        ax = fig.add_subplot(gs[i, 1])
        zoom_axes.append((ax, event, i))

        if event is None:
            ax.set_axis_off()
            continue

        plot_event_zoom(
            ax,
            event,
            projection,
            meta_coords,
            roots_meta,
            tree_edges,
            formal_support_edges,
            args,
        )

        # Remove any title added internally by legacy plotter.
        ax.set_title("")
        ax.set_anchor("C")

    # ========================================================
    # Draw once so actual equal-aspect axes positions are known.
    # Titles are then placed immediately above the REAL panels.
    # ========================================================
    fig.canvas.draw()

    # --------------------------------------------------------
    # a title
    # --------------------------------------------------------
    boxA = axA.get_position()

    fig.text(
        boxA.x0,
        boxA.y1 + 0.004,
        "a  Cross-trajectory relation map",
        ha="left",
        va="bottom",
        fontsize=9.4,
        fontweight="semibold",
        color=INK,
    )

    # --------------------------------------------------------
    # b/c/d titles
    # --------------------------------------------------------
    for ax, event, i in zoom_axes:

        panel = chr(ord("b") + i)

        if event is None:
            title = f"{panel}  Relation zoom"
        else:
            kind = str(event.get("kind", "event"))
            code = str(event.get("event_code", f"E{i + 1}"))
            pair = str(event.get("pair_label", "root pair"))

            if kind == "promotion":
                relation_name = "Promotion-like branch response"
            elif kind == "collision":
                relation_name = "Collision-like spatial convergence"
            elif kind == "inhibition":
                relation_name = "Inhibition-like association"
            else:
                relation_name = "Cross-trajectory relation"

            title = (
                f"{panel}  {relation_name}: "
                f"{code} ({pair})"
            )

        box = ax.get_position()

        fig.text(
            box.x0,
            box.y1 + 0.004,
            title,
            ha="left",
            va="bottom",
            fontsize=9.4,
            fontweight="semibold",
            color=INK,
        )

    # No overall figure title.
    save_single_panel(
        outdir / "tree_tree_interaction_event_overview_v12",
        fig,
        args.dpi,
    )


def save_individual_outputs(

    outdir: Path,
    display_name: str,
    projection: dict[str, Any] | None,
    meta_coords: np.ndarray,
    roots_meta: pd.DataFrame,
    tree_edges: pd.DataFrame,
    formal_support_edges: pd.DataFrame,
    all_events: list[dict[str, Any]],
    representative_events: list[dict[str, Any]],
    args: argparse.Namespace,
) -> None:
    fig = plt.figure(figsize=(7.2, 5.8), facecolor="white")
    ax = fig.add_subplot(1, 1, 1)
    plot_global_event_map(
        ax,
        projection,
        meta_coords,
        roots_meta,
        tree_edges,
        formal_support_edges,
        all_events,
        representative_events,
        args,
    )
    ax.set_title(f"{display_name}: all strict displayed-component relations", loc="left", pad=7)
    save_single_panel(outdir / "global_interaction_event_map_v12", fig, args.dpi)

    for event in representative_events:
        fig = plt.figure(figsize=(7.2, 5.8), facecolor="white")
        ax = fig.add_subplot(1, 1, 1)
        plot_event_zoom(
            ax,
            event,
            projection,
            meta_coords,
            roots_meta,
            tree_edges,
            formal_support_edges,
            args,
        )
        stem = f"event_{int(event.get('event_rank', 0))}_{event.get('kind', 'interaction')}_zoom_v12"
        save_single_panel(outdir / stem, fig, args.dpi)


def write_events_table(
    outdir: Path,
    all_events: list[dict[str, Any]],
    displayed: list[dict[str, Any]],
    selected: list[dict[str, Any]],
) -> None:
    displayed_keys = {event_key(e) for e in displayed}
    selected_keys = {event_key(e) for e in selected}
    rows = []
    for e in all_events:
        row = {
            "displayed_in_overview": event_key(e) in displayed_keys,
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
            "support_scope": e.get("support_scope", ""),
        }
        rows.append(row)
    all_table = pd.DataFrame(rows)
    if all_table.empty:
        all_table = pd.DataFrame(columns=[
            "displayed_in_overview", "selected", "event_rank", "panel_label",
            "kind", "score", "event_level", "pair_label", "pair_a", "pair_b",
            "center_x", "center_y", "source", "target", "node_id", "root_pos",
            "tree_k", "tree_l", "source_table", "support_scope",
        ])
    else:
        all_table = all_table.sort_values(["selected", "score"], ascending=[False, False])
    all_table.to_csv(
        outdir / "selected_interaction_events_v12.csv", index=False, encoding="utf-8-sig"
    )
    displayed_rows = [
        {
            "overview_event_id": e.get("overview_event_id", np.nan),
            "representative_zoom": event_key(e) in selected_keys,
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
            "support_scope": e.get("support_scope", ""),
        }
        for e in displayed
    ]
    displayed_table = pd.DataFrame(displayed_rows)
    if displayed_table.empty:
        displayed_table = pd.DataFrame(columns=[
            "overview_event_id", "representative_zoom", "kind", "score",
            "event_level", "pair_label", "pair_a", "pair_b", "center_x",
            "center_y", "source", "target", "node_id", "root_pos", "tree_k",
            "tree_l", "source_table", "support_scope",
        ])
    displayed_table.to_csv(
        outdir / "all_displayed_interaction_events_v12.csv", index=False, encoding="utf-8-sig"
    )


def run_one(project_root: Path, final_root: Path, dataset: str, args: argparse.Namespace) -> Path:
    run_dir = run_dir_path(final_root, dataset)
    outdir = ensure_dir(args.out_root / dataset)
    # Remove obsolete representative zooms from earlier selections so a zero
    # relation or a changed fixed panel order cannot leave misleading figures.
    for pattern in ["event_*_zoom_v12.png", "event_*_zoom_v12.pdf"]:
        for stale in outdir.glob(pattern):
            stale.unlink()
    display_name = DISPLAY_NAMES.get(dataset, dataset)

    tree_edges, tree_source = load_tree_edges(run_dir)

    node_scores, node_source = load_node_scores(run_dir)
    collision_decisions, collision_source = load_collision_decisions(run_dir)
    edge_mod, edge_source = load_edge_modifiers(run_dir)
    pair_rel, pair_source = load_pair_relations(run_dir)

    roots_meta = load_roots_meta(run_dir, tree_edges, node_scores, collision_decisions, edge_mod, pair_rel)
    component_support, component_context_edges, component_context_source = load_displayed_component_support(
        project_root, dataset, roots_meta
    )
    formal_support_edges = collapse_root_overlapping_edges(
        component_support_edge_table(component_support)
    )
    # Plot the same representative skeleton segments used by the accepted
    # direction overview. Background cells remain cluster-coloured.
    plot_tree_edges = component_context_edges
    plot_tree_source = component_context_source
    projection, meta_coords, _ = setup_cluster_projection(project_root, final_root, dataset, args)
    if meta_coords is None:
        raise RuntimeError(f"Could not recover metacell UMAP coordinates for {dataset}. Check dense root: {args.dense_root}")

    A, soft_cols = load_soft_membership(run_dir, len(meta_coords))
    primary = np.argmax(A, axis=1) if A is not None else None

    raw_events = []
    raw_events.extend(build_edge_events(edge_mod, meta_coords, primary, edge_source))
    raw_events.extend(build_node_events(node_scores, collision_decisions, meta_coords, primary, node_source, collision_source))
    all_events, support_stats = restrict_events_to_displayed_component_interactions(
        raw_events, component_support
    )
    displayed = all_display_events(all_events, args)
    selected = select_top_events(all_events, meta_coords, args)
    biology_by_event = load_event_biology(project_root, dataset)
    for event in selected:
        event_id = int(event.get("overview_event_id", -1))
        event.update(biology_by_event.get(event_id, {}))

    save_event_overview(
        outdir,
        display_name,
        projection,
        meta_coords,
        roots_meta,
        plot_tree_edges,
        formal_support_edges,
        displayed,
        selected,
        args,
    )
    save_individual_outputs(
        outdir,
        display_name,
        projection,
        meta_coords,
        roots_meta,
        plot_tree_edges,
        formal_support_edges,
        displayed,
        selected,
        args,
    )
    write_events_table(outdir, all_events, displayed, selected)

    manifest = pd.DataFrame([
        {"file": "tree_tree_interaction_event_overview_v12.png", "description": "All strict relation events among the exact representative components used by the accepted direction overview, plus local zooms."},
        {"file": "global_interaction_event_map_v12.png", "description": "Standalone map containing every strict relation event above threshold with exact shared-node/shared-edge support in two displayed final components."},
        {"file": "event_*_zoom_v12.png", "description": "Standalone selected local interaction-event zoom panels."},
        {"file": "all_displayed_interaction_events_v12.csv", "description": "Exact audit table for every relation event drawn in the overview."},
        {"file": "selected_interaction_events_v12.csv", "description": "All raw event records with overview and representative-zoom flags."},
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
        f"n_raw_event_candidates: {len(raw_events)}",
        *[f"{key}: {value}" for key, value in support_stats.items()],
        f"n_cross_tree_event_candidates: {len(all_events)}",
        f"n_all_displayed_events: {len(displayed)}",
        f"n_displayed_collision: {sum(e.get('kind') == 'collision' for e in displayed)}",
        f"n_displayed_promotion: {sum(e.get('kind') == 'promotion' for e in displayed)}",
        f"n_displayed_inhibition: {sum(e.get('kind') == 'inhibition' for e in displayed)}",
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
    parser.add_argument("--dense-root", default="outputs/raw_cell_dense_embedding_bundle", help="Dense raw-cell UMAP bundle root.")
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
    print("[RUN] tree-tree interaction complete-overview visualization v12", flush=True)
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
