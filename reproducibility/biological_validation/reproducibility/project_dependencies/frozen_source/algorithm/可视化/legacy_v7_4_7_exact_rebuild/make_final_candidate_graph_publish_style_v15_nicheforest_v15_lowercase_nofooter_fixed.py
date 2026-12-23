#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""Publication-oriented candidate-graph visualization (reworked).

This version intentionally moves away from the earlier "small metacell dots + many
lines" style.  It uses dense raw-cell clouds whenever possible, keeps graph edges
subordinate to the manifold / spatial tissue context, and produces cleaner
root-specific figures.

Key changes
-----------
1. Spatial / embedding panels are built from raw-cell dense tables when available.
   This makes the figure read as a tissue/manifold, not as isolated metacell dots.
2. Root-specific tree panels highlight only the selected root.
3. Candidate-graph overview panels use a simplified display graph.
4. When raw-cell UMAP is unavailable, the script expands raw cells around the
   metacell 2-D embedding using spatial residuals, producing a dense cloud that is
   visually much closer to CB / single-cell paper style.

Typical usage
-------------
python algorithms\make_final_candidate_graph_publish_style_v15.py --project-root D:\桌面\BASE_CASCAT
python algorithms\make_final_candidate_graph_publish_style_v15.py --project-root D:\桌面\BASE_CASCAT --datasets xenium_breast
python algorithms\make_final_candidate_graph_publish_style_v15.py --project-root D:\桌面\BASE_CASCAT --selection-mode manual --method umap --dim 8
"""

from __future__ import annotations

import argparse
import math
import re
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import anndata as ad
import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp
from matplotlib.lines import Line2D
from scipy.sparse import csr_matrix
from scipy.ndimage import gaussian_filter
from scipy.sparse.csgraph import connected_components, dijkstra
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.preprocessing import StandardScaler


MAIN_DATASETS = [
    "GSE193460",
    "GSE245582",
    "xenium_breast",
    "xenium_lung",
    "xenium_melanoma",
    "xenium_pancreatic",
]
ALL_DATASETS = ["GSE", *MAIN_DATASETS]

DISPLAY_NAMES = {
    "GSE": "Pooled GSE",
    "GSE193460": "GSE193460",
    "GSE245582": "GSE245582",
    "xenium_breast": "Xenium breast",
    "xenium_lung": "Xenium lung",
    "xenium_melanoma": "Xenium melanoma",
    "xenium_pancreatic": "Xenium pancreatic",
}

SOURCE_CELL_PATHS = {
    "GSE": [
        "data/GSE.h5ad",
        "outputs/raw_cell_dense_embedding_bundle/GSE/raw_cells.h5ad",
    ],
    "GSE193460": [
        "data/GSE193460(1).h5ad",
        "outputs/raw_cell_dense_embedding_bundle/GSE193460/raw_cells.h5ad",
    ],
    "GSE245582": [
        "data/GSE245582.h5ad",
        "outputs/raw_cell_dense_embedding_bundle/GSE245582/raw_cells.h5ad",
    ],
    "xenium_breast": [
        "algorithms/spatial_cell_annotator/output_breast_merge/annotated_data.h5ad",
        "data/xenium_breast.h5ad",
        "outputs/raw_cell_dense_embedding_bundle/xenium_breast/raw_cells.h5ad",
    ],
    "xenium_lung": [
        "algorithms/spatial_cell_annotator/output_lung_merge/annotated_data.h5ad",
        "data/xenium_lung.h5ad",
        "outputs/raw_cell_dense_embedding_bundle/xenium_lung/raw_cells.h5ad",
    ],
    "xenium_melanoma": [
        "algorithms/spatial_cell_annotator/output_melanoma_merge/annotated_data.h5ad",
        "data/xenium_melanoma.h5ad",
        "outputs/raw_cell_dense_embedding_bundle/xenium_melanoma/raw_cells.h5ad",
    ],
    "xenium_pancreatic": [
        "algorithms/spatial_cell_annotator/output_pancreatic_merge/annotated_data.h5ad",
        "data/xenium_pancreatic.h5ad",
        "outputs/raw_cell_dense_embedding_bundle/xenium_pancreatic/raw_cells.h5ad",
    ],
}

NODE_PALETTE = [
    "#4E79A7", "#E76F7A", "#2E9F47", "#D95F02", "#8B5FBF", "#4DBBD5",
    "#A6761D", "#0072B5", "#B9A917", "#00A087", "#F04E98", "#7E6148",
    "#C77CFF", "#F0E442", "#6F4E7C", "#5C8A8A", "#CC79A7", "#7F7F7F",
]
ROOT_COLORS = ["#D1495B", "#2C7FB8", "#2CA25F", "#7A5195", "#F28E2B", "#E15759"]

BACKGROUND = "#EEF1F4"
BACKGROUND_DARKER = "#DCE3E8"
INK = "#23262B"
MUTED = "#6A727A"
LIGHT_BORDER = "#D6DADE"
CANDIDATE_EDGE = "#9FB1C2"
TREE_EDGE = "#2E5E8A"
TREE_EDGE_LIGHT = "#89A9C8"


@dataclass
class DatasetData:
    name: str
    display_name: str
    meta_obs: pd.DataFrame
    meta_names: list[str]
    X: Any
    xy: np.ndarray
    node_labels: np.ndarray
    node_categories: list[str]
    roots: pd.DataFrame
    root_node_names: dict[int, str]
    background_xy: np.ndarray
    xlim: tuple[float, float]
    ylim: tuple[float, float]
    n_cells: int
    raw_spatial_xy: np.ndarray
    raw_spatial_meta_index: np.ndarray
    raw_embed_xy: np.ndarray
    raw_embed_meta_index: np.ndarray
    embed_label: str
    embed_source_note: str


def set_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 8,
            "axes.titlesize": 9.3,
            "axes.titleweight": "semibold",
            "axes.edgecolor": LIGHT_BORDER,
            "axes.linewidth": 0.75,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "legend.fontsize": 6.5,
        }
    )


def _first_existing(paths: Sequence[Path]) -> Path | None:
    for path in paths:
        if path.exists():
            return path
    return None


def _candidate_expected_node_count(run_dir: Path) -> int | None:
    """Infer the node count encoded by the run's candidate-edge table."""
    path = run_dir / "candidate_graph_edges.csv"
    if not path.is_file():
        return None
    try:
        header = pd.read_csv(path, nrows=0)
        source_col = next((c for c in ["source_index", "source", "source_idx"] if c in header.columns), None)
        target_col = next((c for c in ["target_index", "target", "target_idx"] if c in header.columns), None)
        if source_col is None or target_col is None:
            return None
        frame = pd.read_csv(path, usecols=[source_col, target_col])
        values = pd.concat(
            [pd.to_numeric(frame[source_col], errors="coerce"),
             pd.to_numeric(frame[target_col], errors="coerce")],
            ignore_index=True,
        ).dropna()
        if values.empty:
            return None
        minimum = int(values.min())
        maximum = int(values.max())
        # Current formal candidate tables use zero-based contiguous indices.
        if minimum >= 0:
            return maximum + 1
    except Exception:
        return None
    return None


def _h5ad_n_obs(path: Path) -> int | None:
    try:
        obj = ad.read_h5ad(path, backed="r")
        try:
            return int(obj.n_obs)
        finally:
            if getattr(obj, "file", None) is not None:
                obj.file.close()
    except Exception:
        return None


def metacell_input_path(root: Path, dataset: str, run_dir: Path | None = None) -> Path:
    """Resolve the metacell input paired with the selected trajectory run.

    NicheForest currently contains more than one xenium_breast metacell layer.
    ``data/metacell_inputs`` contains the compact 80-node aggregation, whereas
    the v7.8.1 frozen visualization adapter uses a 5403-node exact-rebuild graph.
    The candidate graph and H5AD must therefore be selected as a compatible pair.
    """
    filename = f"{dataset}_metacell.h5ad"
    candidates: list[Path] = []

    if run_dir is not None:
        # Normal layout: <adapter_root>/trees_v6_cmi_e/<dataset>_metacell
        if run_dir.parent.name in {"trees_v6_cmi_e", "trees"}:
            adapter_root = run_dir.parent.parent
            candidates.extend([
                adapter_root / "metacell_inputs" / filename,
                adapter_root / "data" / "metacell_inputs" / filename,
            ])
        candidates.extend([
            run_dir / filename,
            run_dir.parent / "metacell_inputs" / filename,
            run_dir.parent.parent / "metacell_inputs" / filename,
        ])

    candidates.extend([
        root / "data" / "metacell_inputs" / filename,
        root / "outputs" / "final_all7_metacell_trees_20260628" / "metacell_inputs" / filename,
        root / "outputs" / "outputs" / "metacell_inputs" / filename,
    ])

    # Recover adapter-specific inputs without guessing a project name.
    outputs = root / "outputs"
    if outputs.is_dir():
        for path in outputs.glob(f"**/metacell_inputs/{filename}"):
            candidates.append(path)

    unique: list[Path] = []
    seen: set[str] = set()
    for path in candidates:
        key = str(path.resolve()) if path.exists() else str(path)
        if key not in seen:
            seen.add(key)
            unique.append(path)

    existing = [path for path in unique if path.is_file()]
    if not existing:
        raise FileNotFoundError(
            f"No metacell input found for {dataset}. Tried:\n" +
            "\n".join(f"  - {p}" for p in unique)
        )

    expected = _candidate_expected_node_count(run_dir) if run_dir is not None else None
    inspected = [(path, _h5ad_n_obs(path)) for path in existing]

    if expected is not None:
        # ``expected`` is max(edge_index) + 1: the minimum row count needed to
        # index the edge table. Isolated metacells do not appear in an edge list,
        # so a compatible H5AD may legitimately contain more rows.
        compatible = [
            path for path, n_obs in inspected
            if n_obs is not None and int(n_obs) >= int(expected)
        ]
        if compatible:
            chosen = compatible[0]
            chosen_n = next(n for p, n in inspected if p == chosen)
            isolated = int(chosen_n) - int(expected)
            if isolated > 0:
                print(
                    f"[METACELL_MATCH] {dataset}: candidate edges use indices 0..{expected - 1}; "
                    f"selected H5AD has n_obs={chosen_n}. The remaining {isolated} node(s) "
                    "are isolated or absent from candidate_graph_edges.csv and are retained.",
                    flush=True,
                )
            return chosen

        details = "\n".join(
            f"  - {path} (n_obs={n_obs})" for path, n_obs in inspected
        )
        raise ValueError(
            f"No metacell H5AD can index the selected candidate graph for {dataset}. "
            f"The largest edge index requires at least {expected} rows, but available inputs are:\n{details}\n"
            "Do not pair the 80-node compact input with the exact-rebuild candidate graph."
        )

    return existing[0]

def _score_run_dir(path: Path) -> int:
    score = 0
    for name, weight in [
        ("final_selected_backbone_tree_edges.csv", 8),
        ("candidate_graph_edges.csv", 6),
        ("root_supported_candidate_edges.csv", 6),
        ("resolved_roots.csv", 5),
        ("soft_membership.csv", 4),
        ("root_tree_summary.csv", 3),
    ]:
        if (path / name).is_file():
            score += weight
    score += min(6, len(list(path.glob("root_R*_tree_edges.csv"))))
    return score


def run_dir_path(root: Path, dataset: str) -> Path:
    """Resolve the current NicheForest trajectory directory for one dataset.

    The current frozen results are stored separately from ``data/metacell_inputs``.
    Prefer ``outputs/tme_v7_4_3_2/<dataset>`` and then fall back to legacy output
    layouts used by the earlier visualization.
    """
    candidates = [
        root / "outputs" / "tme_v7_4_3_2" / dataset,
        root / "outputs" / "tme_v7_4_3_2" / f"{dataset}_metacell",
        root / "outputs" / "final_all7_metacell_trees_20260628" / "trees_v6_cmi_e" / f"{dataset}_metacell",
        root / "outputs" / "final_all7_metacell_trees_20260628" / "trees" / f"{dataset}_metacell",
        root / "outputs" / "outputs" / "trees_v6_cmi_e" / f"{dataset}_metacell",
        root / "outputs" / "outputs" / "trees" / f"{dataset}_metacell",
        root / "data" / "trees_v6_cmi_e" / f"{dataset}_metacell",
        root / "data" / "trees" / f"{dataset}_metacell",
    ]
    # The current NicheForest frozen trajectory directory is authoritative.
    preferred = root / "outputs" / "tme_v7_4_3_2" / dataset
    if preferred.is_dir() and (preferred / "final_selected_backbone_tree_edges.csv").is_file():
        return preferred

    existing = [p for p in candidates if p.is_dir()]

    outputs = root / "outputs"
    if outputs.is_dir():
        for pattern in [f"**/{dataset}", f"**/{dataset}_metacell"]:
            for path in outputs.glob(pattern):
                if path.is_dir() and path not in existing:
                    existing.append(path)

    scored = [(_score_run_dir(path), path) for path in existing]
    scored = [item for item in scored if item[0] > 0]
    if not scored:
        raise FileNotFoundError(
            f"No trajectory run directory found for {dataset}. Checked current NicheForest paths under {root}."
        )
    scored.sort(key=lambda item: (item[0], item[1].stat().st_mtime), reverse=True)
    return scored[0][1]


def legacy_candidate_dir(root: Path, dataset: str) -> Path | None:
    """Locate the already successful legacy candidate-graph output for reuse."""
    candidates = [
        root / "outputs" / "CB_figure" / "candidate_graph_publish_style_v15" / dataset,
        root / "outputs" / "candidate_graph_publish_style_v15" / dataset,
        root / "outputs" / "CB_figure" / "candidate_graph_publish_style_v15_fixed" / dataset,
    ]
    existing = [p for p in candidates if p.is_dir()]
    if not existing:
        return None
    existing.sort(key=lambda p: (_score_run_dir(p), p.stat().st_mtime), reverse=True)
    return existing[0]


def dense_bundle_table_path(root: Path, dataset: str) -> Path | None:
    candidates = [
        root / "data" / "raw_cell_dense_embedding_bundle" / dataset / "raw_cell_dense_coordinates.csv.gz",
        root / "outputs" / "raw_cell_dense_embedding_bundle" / dataset / "raw_cell_dense_coordinates.csv.gz",
    ]
    path = _first_existing(candidates)
    return path if path is not None and path.is_file() else None

def get_spatial(adata: Any) -> np.ndarray:
    if "spatial" in adata.obsm:
        arr = np.asarray(adata.obsm["spatial"], dtype=float)
        if arr.ndim == 2 and arr.shape[1] >= 2:
            return arr[:, :2]
    for x_col, y_col in [("x", "y"), ("spatial_x", "spatial_y"), ("array_col", "array_row")]:
        if x_col in adata.obs.columns and y_col in adata.obs.columns:
            return adata.obs[[x_col, y_col]].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    raise ValueError("No spatial coordinates found")


def sparse_or_dense(x: Any) -> Any:
    if sp.issparse(x):
        return x.tocsr().astype(np.float32)
    return np.asarray(x, dtype=np.float32)


def deterministic_indices(n: int, max_points: int, seed: int = 20260704) -> np.ndarray:
    n = int(n)
    if max_points <= 0 or n <= max_points:
        return np.arange(n, dtype=int)
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n, size=max_points, replace=False))


def deterministic_subsample(xy: np.ndarray, max_points: int, seed: int = 20260704) -> np.ndarray:
    finite = np.isfinite(xy).all(axis=1)
    xy = xy[finite]
    idx = deterministic_indices(len(xy), max_points, seed)
    return xy[idx]


def resolve_raw_cell_path(root: Path, dataset: str) -> Path | None:
    candidates = [
        root / "data" / "raw_cell_dense_embedding_bundle" / dataset / "raw_cells.h5ad",
        root / "outputs" / "raw_cell_dense_embedding_bundle" / dataset / "raw_cells.h5ad",
    ]
    for rel in SOURCE_CELL_PATHS[dataset]:
        candidates.append(root / rel)
    return _first_existing(candidates)

def load_background(root: Path, dataset: str, fallback_xy: np.ndarray, max_points: int) -> tuple[np.ndarray, int]:
    raw_path = resolve_raw_cell_path(root, dataset)
    if raw_path is None:
        return deterministic_subsample(fallback_xy, min(max_points, len(fallback_xy))), len(fallback_xy)
    raw = ad.read_h5ad(raw_path, backed="r")
    try:
        xy = get_spatial(raw).astype(float)
        return deterministic_subsample(xy, max_points), int(raw.n_obs)
    finally:
        if getattr(raw, "file", None) is not None:
            raw.file.close()


def robust_limits(background_xy: np.ndarray, meta_xy: np.ndarray) -> tuple[tuple[float, float], tuple[float, float]]:
    arrays = []
    if len(background_xy):
        arrays.append(background_xy[np.isfinite(background_xy).all(axis=1)])
    arrays.append(meta_xy[np.isfinite(meta_xy).all(axis=1)])
    finite = np.vstack([a for a in arrays if len(a)])
    low = np.nanpercentile(finite, 0.25, axis=0)
    high = np.nanpercentile(finite, 99.75, axis=0)
    span = np.maximum(high - low, 1e-6)
    low -= 0.045 * span
    high += 0.045 * span
    return (float(low[0]), float(high[0])), (float(low[1]), float(high[1]))


def clean_label(value: Any, width: int = 24) -> str:
    label = re.sub(r"[_]+", " ", str(value)).strip()
    if label.lower() in {"", "nan", "none", "unknown"}:
        return "Unknown"
    return label if len(label) <= width else label[: width - 1] + "…"


def annotation_column(obs: pd.DataFrame) -> str | None:
    for column in [
        "cell_type", "cell_type_coarse", "dominant_cell_type", "compartment_mode",
        "annotation", "predicted_cell_type", "domain", "cluster", "leiden",
    ]:
        if column in obs.columns:
            return column
    return None


def sample_column(obs: pd.DataFrame) -> str | None:
    for column in ["sample", "sample_id", "batch", "slice", "section", "patient", "dataset"]:
        if column in obs.columns:
            return column
    return None


def read_csv(path: Path) -> pd.DataFrame:
    if not path.is_file():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()


def resolve_root_node_names(meta_names: Sequence[str], roots: pd.DataFrame) -> dict[int, str]:
    result: dict[int, str] = {}
    name_set = set(map(str, meta_names))
    if roots.empty:
        return result
    frame = roots.copy()
    if "root_pos" not in frame.columns:
        frame["root_pos"] = np.arange(len(frame), dtype=int)
    for _, row in frame.iterrows():
        try:
            root_pos = int(float(row.get("root_pos")))
        except Exception:
            continue
        candidates = []
        for column in ["root_id", "root_name", "root_node_name", "resolved_obs_name", "node_name", "metacell_name"]:
            if column in row and pd.notna(row[column]):
                candidates.append(str(row[column]))
        for column in ["root_index", "resolved_index", "metacell_index", "node_id"]:
            if column in row and pd.notna(row[column]):
                try:
                    idx = int(float(row[column]))
                    if 0 <= idx < len(meta_names):
                        candidates.append(str(meta_names[idx]))
                except Exception:
                    pass
        chosen = next((candidate for candidate in candidates if candidate in name_set), None)
        if chosen is not None:
            result[root_pos] = chosen
    return result


def reduce_expression(X: Any, n_components: int, random_state: int) -> np.ndarray:
    n_features = X.shape[1]
    n_obs = X.shape[0]
    n_components = int(min(n_components, max(2, n_obs - 1), max(2, n_features - 1)))
    if sp.issparse(X):
        reduced = TruncatedSVD(n_components=n_components, random_state=random_state).fit_transform(X).astype(np.float32)
    else:
        reduced = PCA(n_components=n_components, svd_solver="randomized", random_state=random_state).fit_transform(X).astype(np.float32)
    reduced = StandardScaler(with_mean=True, with_std=True).fit_transform(reduced).astype(np.float32)
    return reduced


def make_2d_projection(reduced: np.ndarray, method: str, random_state: int) -> tuple[np.ndarray, str]:
    method = method.lower()
    if method == "pca":
        return reduced[:, :2].astype(np.float32), "PCA"
    if method == "umap":
        import umap
        model = umap.UMAP(
            n_neighbors=max(10, min(25, reduced.shape[0] - 1)),
            min_dist=0.35,
            metric="euclidean",
            random_state=random_state,
            verbose=False,
        )
        return model.fit_transform(reduced).astype(np.float32), "UMAP"
    raise ValueError(f"Unsupported method: {method}")


def zscore(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=float)
    mean = np.nanmean(matrix, axis=0, keepdims=True)
    std = np.nanstd(matrix, axis=0, keepdims=True)
    std[std < 1e-9] = 1.0
    return (matrix - mean) / std


def pairwise_distance(matrix: np.ndarray) -> np.ndarray:
    diff = matrix[:, None, :] - matrix[None, :, :]
    dist = np.sqrt(np.sum(diff * diff, axis=2))
    dist[~np.isfinite(dist)] = np.inf
    return dist


def build_candidate_graph(
    meta_names: Sequence[str],
    xy: np.ndarray,
    expr_reduced: np.ndarray,
    sample_values: np.ndarray | None,
    k_neighbors: int,
    alpha_s: float = 1.0,
    beta_x: float = 1.0,
    eps: float = 1e-8,
) -> tuple[pd.DataFrame, np.ndarray]:
    d_spatial = pairwise_distance(zscore(xy))
    d_expr = pairwise_distance(zscore(expr_reduced))

    finite = d_spatial[np.isfinite(d_spatial) & (d_spatial > 0)]
    sigma_s = float(np.nanmedian(finite)) if finite.size else 1.0
    sigma_s = max(sigma_s, 1e-6)
    s_spatial = np.exp(-(d_spatial ** 2) / (sigma_s * sigma_s + 1e-12))
    s_spatial[~np.isfinite(s_spatial)] = 0.0

    finite = d_expr[np.isfinite(d_expr) & (d_expr > 0)]
    sigma_x = float(np.nanmedian(finite)) if finite.size else 1.0
    sigma_x = max(sigma_x, 1e-6)
    s_expr = np.exp(-(d_expr ** 2) / (sigma_x * sigma_x + 1e-12))
    s_expr[~np.isfinite(s_expr)] = 0.0

    if sample_values is not None:
        sample_values = np.asarray(sample_values).astype(str)
        same_sample = sample_values[:, None] == sample_values[None, :]
        s_spatial = np.where(same_sample, s_spatial, 1.0)

    s_global = np.power(s_spatial + eps, alpha_s) * np.power(s_expr + eps, beta_x)
    np.fill_diagonal(s_global, 0.0)

    edges: dict[tuple[int, int], dict[str, Any]] = {}
    n = len(meta_names)
    k = int(max(1, min(k_neighbors, max(n - 1, 1))))
    for i in range(n):
        order = np.argsort(s_global[i])[::-1]
        order = [j for j in order if j != i and np.isfinite(s_global[i, j]) and s_global[i, j] > 0]
        for j in order[:k]:
            a, b = sorted((i, int(j)))
            value = float(max(s_global[a, b], s_global[b, a]))
            key = (a, b)
            if key not in edges or value > edges[key]["s_global"]:
                edges[key] = {
                    "source_index": a,
                    "target_index": b,
                    "source_name": str(meta_names[a]),
                    "target_name": str(meta_names[b]),
                    "s_global": value,
                    "d_global": float(1.0 / (value + eps)),
                }
    frame = pd.DataFrame(list(edges.values()))
    if not frame.empty:
        frame = frame.sort_values("s_global", ascending=False).reset_index(drop=True)
    return frame, s_global


def build_display_graph(
    candidate_edges: pd.DataFrame,
    s_global: np.ndarray,
    mode: str,
    max_edges: int,
    quantile: float,
    mutual_k: int,
) -> pd.DataFrame:
    if candidate_edges.empty:
        return candidate_edges.copy()
    frame = candidate_edges.copy()
    mode = mode.lower()
    if mode == "top_n":
        out = frame.head(int(min(max_edges, len(frame)))).copy().reset_index(drop=True)
    elif mode == "top_quantile":
        threshold = float(frame["s_global"].quantile(1.0 - quantile))
        out = frame[frame["s_global"] >= threshold].copy().sort_values("s_global", ascending=False).reset_index(drop=True)
        if max_edges > 0 and len(out) > max_edges:
            out = out.head(max_edges).copy()
    elif mode == "mutual_knn":
        n = s_global.shape[0]
        k = int(max(1, min(mutual_k, n - 1)))
        topk: list[set[int]] = []
        mutual_pairs: set[tuple[int, int]] = set()
        for i in range(n):
            order = np.argsort(s_global[i])[::-1]
            neighbors = [int(j) for j in order if j != i and np.isfinite(s_global[i, j]) and s_global[i, j] > 0][:k]
            topk.append(set(neighbors))
        for i in range(n):
            for j in topk[i]:
                if i in topk[j]:
                    mutual_pairs.add(tuple(sorted((i, j))))
        mask = [(int(r.source_index), int(r.target_index)) in mutual_pairs for r in frame.itertuples(index=False)]
        out = frame[np.asarray(mask, dtype=bool)].copy().sort_values("s_global", ascending=False).reset_index(drop=True)
        if max_edges > 0 and len(out) > max_edges:
            out = out.head(max_edges).copy()
    else:
        raise ValueError(f"Unknown display-graph mode: {mode}")

    # Always retain a maximum spanning-tree-style backbone so overview panels do not fragment.
    # This keeps the figure readable while still sparse.
    out = ensure_backbone(frame, out)
    if max_edges > 0 and len(out) > max_edges:
        out = out.sort_values("s_global", ascending=False).head(max_edges).copy().reset_index(drop=True)
    return out.reset_index(drop=True)


def ensure_backbone(full_edges: pd.DataFrame, selected_edges: pd.DataFrame) -> pd.DataFrame:
    if full_edges.empty:
        return selected_edges.copy()
    n = int(max(full_edges["source_index"].max(), full_edges["target_index"].max()) + 1)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> bool:
        ra, rb = find(a), find(b)
        if ra == rb:
            return False
        parent[rb] = ra
        return True

    selected = {
        (int(r.source_index), int(r.target_index)) if int(r.source_index) < int(r.target_index) else (int(r.target_index), int(r.source_index))
        for r in selected_edges.itertuples(index=False)
    }
    added_rows = []
    for r in selected_edges.itertuples(index=False):
        union(int(r.source_index), int(r.target_index))
    for r in full_edges.sort_values("s_global", ascending=False).itertuples(index=False):
        a, b = sorted((int(r.source_index), int(r.target_index)))
        if union(a, b):
            if (a, b) not in selected:
                added_rows.append(full_edges.loc[(full_edges["source_index"] == a) & (full_edges["target_index"] == b)].iloc[0])
    if not added_rows:
        return selected_edges.copy()
    extra = pd.DataFrame(added_rows)
    return pd.concat([selected_edges, extra], ignore_index=True).drop_duplicates(["source_index", "target_index"]).reset_index(drop=True)


def graph_matrix(n_nodes: int, edges: pd.DataFrame) -> csr_matrix:
    if edges.empty:
        return csr_matrix((n_nodes, n_nodes), dtype=float)
    rows, cols, vals = [], [], []
    dropped = 0
    for row in edges.itertuples(index=False):
        i, j = int(row.source_index), int(row.target_index)
        if i < 0 or j < 0 or i >= n_nodes or j >= n_nodes:
            dropped += 1
            continue
        w = float(row.d_global)
        rows.extend([i, j])
        cols.extend([j, i])
        vals.extend([w, w])
    if dropped:
        print(f"[EDGE_WARN] dropped {dropped} out-of-range candidate edge(s) for n_nodes={n_nodes}", flush=True)
    return csr_matrix((vals, (rows, cols)), shape=(n_nodes, n_nodes), dtype=float)


def extract_root_tree(
    n_nodes: int,
    candidate_edges: pd.DataFrame,
    root_index: int,
    root_pos: int,
    meta_names: Sequence[str],
) -> pd.DataFrame:
    if candidate_edges.empty:
        return pd.DataFrame()
    mat = graph_matrix(n_nodes, candidate_edges)
    dist, predecessors = dijkstra(mat, directed=False, indices=root_index, return_predecessors=True)
    rows = []
    for target_index in range(n_nodes):
        pred = int(predecessors[target_index])
        if pred < 0 or pred == target_index:
            continue
        a, b = sorted((pred, target_index))
        hit = candidate_edges[((candidate_edges["source_index"] == a) & (candidate_edges["target_index"] == b)) |
                              ((candidate_edges["source_index"] == b) & (candidate_edges["target_index"] == a))]
        if hit.empty:
            continue
        edge_row = hit.iloc[0]
        rows.append(
            {
                "root_pos": root_pos,
                "root_name": meta_names[root_index],
                "source_index": int(a),
                "target_index": int(b),
                "source_name": str(meta_names[a]),
                "target_name": str(meta_names[b]),
                "d_global": float(edge_row["d_global"]),
                "s_global": float(edge_row["s_global"]),
                "dist_from_root_target": float(dist[target_index]) if np.isfinite(dist[target_index]) else np.nan,
            }
        )
    tree = pd.DataFrame(rows)
    if not tree.empty:
        tree = tree.drop_duplicates(["source_index", "target_index"]).sort_values(
            ["dist_from_root_target", "s_global"], ascending=[True, False]
        ).reset_index(drop=True)
    return tree


def compute_metrics(candidate_edges: pd.DataFrame, display_edges: pd.DataFrame, root_trees: dict[int, pd.DataFrame], n_nodes: int) -> dict[str, Any]:
    density = 0.0 if n_nodes <= 1 else 2.0 * len(candidate_edges) / (n_nodes * (n_nodes - 1))
    sparse_density = 0.0 if n_nodes <= 1 else 2.0 * len(display_edges) / (n_nodes * (n_nodes - 1))
    mat = graph_matrix(n_nodes, candidate_edges)
    if mat.nnz == 0:
        largest_fraction = 0.0
    else:
        _, labels = connected_components(mat, directed=False, return_labels=True)
        sizes = np.bincount(labels)
        largest_fraction = float(sizes.max() / n_nodes) if len(sizes) else 0.0
    reach = []
    for tree in root_trees.values():
        if tree.empty:
            reach.append(0.0)
        else:
            covered = len(set(tree["source_index"]).union(set(tree["target_index"])))
            reach.append(float(covered / n_nodes))
    mean_root_reach = float(np.mean(reach)) if reach else 0.0
    median_similarity = float(np.nanmedian(pd.to_numeric(candidate_edges["s_global"], errors="coerce"))) if not candidate_edges.empty else 0.0
    return {
        "n_candidate_edges": int(len(candidate_edges)),
        "n_display_edges": int(len(display_edges)),
        "candidate_density": density,
        "display_density": sparse_density,
        "largest_component_fraction": largest_fraction,
        "mean_root_reach": mean_root_reach,
        "median_similarity": median_similarity,
    }


def normalize_metacell_indices(values: Sequence[Any], n_metacells: int) -> np.ndarray | None:
    series = pd.Series(values)
    if series.empty:
        return None
    if pd.api.types.is_numeric_dtype(series):
        numeric = pd.to_numeric(series, errors="coerce").to_numpy(float)
    else:
        cleaned = (
            series.astype(str)
            .str.strip()
            .str.replace(r"^metacell[_\s-]*", "", regex=True, case=False)
            .str.replace(r"^[Mm][Cc][_\s-]*", "", regex=True)
            .str.replace(r"[^0-9.+-]", "", regex=True)
        )
        numeric = pd.to_numeric(cleaned, errors="coerce").to_numpy(float)
    if np.isnan(numeric).all():
        return None
    finite = np.isfinite(numeric)
    if not finite.any():
        return None
    values_finite = numeric[finite]
    indices = numeric.copy()
    if values_finite.min() >= 1 and values_finite.max() <= n_metacells:
        indices = indices - 1
    rounded = np.rint(indices).astype(int)
    valid = finite & (rounded >= 0) & (rounded < n_metacells)
    rounded[~valid] = -1
    return rounded


def build_dense_embedding_from_table(
    frame: pd.DataFrame,
    base_coords: np.ndarray,
    random_state: int,
) -> tuple[np.ndarray, np.ndarray, str, str]:
    for left, right, label in [
        ("umap_1", "umap_2", "UMAP"),
        ("UMAP_1", "UMAP_2", "UMAP"),
        ("pca_1", "pca_2", "PCA"),
        ("PCA_1", "PCA_2", "PCA"),
    ]:
        if left in frame.columns and right in frame.columns:
            coords = frame[[left, right]].apply(pd.to_numeric, errors="coerce").to_numpy(float)
            raw_meta = normalize_metacell_indices(frame["metacell"], len(base_coords))
            if raw_meta is None:
                raw_meta = np.full(len(coords), -1, dtype=int)
            return coords, raw_meta, label, f"raw-cell {label} from dense bundle"

    # Fallback: expand raw cells around metacell 2-D embedding.
    coords = np.asarray(base_coords, dtype=float)
    raw_meta = normalize_metacell_indices(frame["metacell"], len(base_coords))
    if raw_meta is None:
        return np.empty((0, 2), dtype=float), np.empty(0, dtype=int), "embedding", "no raw-cell embedding available"
    valid_meta = (raw_meta >= 0) & (raw_meta < len(base_coords))
    expanded = coords[raw_meta[valid_meta]].astype(float)
    raw_meta_valid = raw_meta[valid_meta].astype(int)

    pairwise = coords[:, None, :] - coords[None, :, :]
    dist = np.sqrt(np.sum(pairwise * pairwise, axis=2))
    dist[~np.isfinite(dist)] = np.inf
    np.fill_diagonal(dist, np.inf)
    nearest = np.nanmin(dist, axis=1)
    nearest = nearest[np.isfinite(nearest) & (nearest > 0)]
    typical_nn = float(np.nanmedian(nearest)) if nearest.size else 1.0
    typical_nn = max(typical_nn, 1e-6)

    rng = np.random.default_rng(random_state)
    used_spatial_residuals = False
    if {"spatial_1", "spatial_2"}.issubset(frame.columns):
        raw_spatial_all = frame.loc[valid_meta, ["spatial_1", "spatial_2"]].apply(pd.to_numeric, errors="coerce").to_numpy(float)
        meta_spatial = np.empty_like(coords)
        meta_spatial[:] = np.nan
        # caller ensures base_coords matches metacells; use medoid-like spatial center from table later not available here
        # residual strategy can still operate if frame already contains metacell centers? not here -> skip.
        if False:
            pass

    angles = rng.uniform(0.0, 2.0 * np.pi, size=len(expanded))
    radii = np.sqrt(rng.uniform(0.0, 1.0, size=len(expanded))) * (0.22 * typical_nn)
    anisotropy = rng.normal(size=(len(base_coords), 2, 2))
    for index in range(len(base_coords)):
        q, _ = np.linalg.qr(anisotropy[index])
        selected = raw_meta_valid == index
        if not selected.any():
            continue
        local = np.column_stack([np.cos(angles[selected]), np.sin(angles[selected])])
        local[:, 0] *= 1.45
        local[:, 1] *= 0.65
        expanded[selected] += (local @ q) * radii[selected, None]
    expanded += rng.normal(loc=0.0, scale=0.012 * typical_nn, size=expanded.shape)
    note = "dense stochastic expansion from metacell embedding"
    if used_spatial_residuals:
        note = "spatial-residual dense expansion from metacell embedding"
    return expanded, raw_meta_valid, "UMAP", note


def load_dense_coordinates(
    root: Path,
    dataset: str,
    meta_names: list[str],
    coords2d: np.ndarray,
    random_state: int,
    max_spatial_points: int,
    max_embed_points: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str, str]:
    path = dense_bundle_table_path(root, dataset)
    if path is None:
        return np.empty((0, 2), dtype=float), np.empty(0, dtype=int), np.empty((0, 2), dtype=float), np.empty(0, dtype=int), "UMAP", "dense bundle not found"
    frame = pd.read_csv(path)
    if frame.empty or "metacell" not in frame.columns:
        return np.empty((0, 2), dtype=float), np.empty(0, dtype=int), np.empty((0, 2), dtype=float), np.empty(0, dtype=int), "UMAP", "dense bundle missing metacell column"
    meta_index = normalize_metacell_indices(frame["metacell"], len(meta_names))
    if meta_index is None:
        return np.empty((0, 2), dtype=float), np.empty(0, dtype=int), np.empty((0, 2), dtype=float), np.empty(0, dtype=int), "UMAP", "could not parse dense bundle metacell ids"

    raw_spatial_xy = np.empty((0, 2), dtype=float)
    raw_spatial_meta = np.empty(0, dtype=int)
    if {"spatial_1", "spatial_2"}.issubset(frame.columns):
        spatial = frame[["spatial_1", "spatial_2"]].apply(pd.to_numeric, errors="coerce").to_numpy(float)
        valid = np.isfinite(spatial).all(axis=1) & (meta_index >= 0)
        idx = np.flatnonzero(valid)
        keep = deterministic_indices(len(idx), max_spatial_points, seed=20260711)
        idx = idx[keep]
        raw_spatial_xy = spatial[idx]
        raw_spatial_meta = meta_index[idx].astype(int)

    embed_all, embed_meta_all, embed_label, embed_note = build_dense_embedding_from_table(frame, coords2d, random_state)
    raw_embed_xy = np.empty((0, 2), dtype=float)
    raw_embed_meta = np.empty(0, dtype=int)
    if embed_all.size and embed_meta_all.size:
        valid = np.isfinite(embed_all).all(axis=1) & (embed_meta_all >= 0)
        idx = np.flatnonzero(valid)
        keep = deterministic_indices(len(idx), max_embed_points, seed=20260712)
        idx = idx[keep]
        raw_embed_xy = embed_all[idx]
        raw_embed_meta = embed_meta_all[idx].astype(int)
    return raw_spatial_xy, raw_spatial_meta, raw_embed_xy, raw_embed_meta, embed_label, embed_note


def load_dataset(
    root: Path,
    dataset: str,
    random_state: int,
    max_background_points: int,
    max_raw_spatial_points: int,
    max_raw_embed_points: int,
    method: str,
    dim: int,
) -> tuple[DatasetData, np.ndarray, str]:
    run_dir = run_dir_path(root, dataset)
    meta_path = metacell_input_path(root, dataset, run_dir=run_dir)
    adata = ad.read_h5ad(meta_path)
    print(
        f"[METACELL_INPUT] {dataset}: {meta_path} (n_obs={adata.n_obs})",
        flush=True,
    )
    adata.obs.index = adata.obs.index.astype(str)
    obs = adata.obs.copy()
    meta_names = adata.obs_names.astype(str).tolist()
    xy = get_spatial(adata).astype(float)
    X = sparse_or_dense(adata.X)

    label_col = annotation_column(obs)
    node_labels = obs[label_col].map(clean_label).to_numpy(object) if label_col else np.repeat("Metacell", len(obs))
    node_categories = list(pd.Series(node_labels).value_counts().index[:12])

    roots = read_csv(run_dir / "resolved_roots.csv")
    soft = read_csv(run_dir / "soft_membership.csv")

    # Reuse the roots recorded by the already successful legacy candidate figure
    # when the current tme_v7_4_3_2 directory does not expose resolved_roots.csv.
    legacy_dir = legacy_candidate_dir(root, dataset)
    if roots.empty and legacy_dir is not None:
        summary = read_csv(legacy_dir / "root_tree_summary.csv")
        if not summary.empty:
            roots = summary.copy()
            if "root_node_name" in roots.columns and "root_id" not in roots.columns:
                roots["root_id"] = roots["root_node_name"]

    if roots.empty and not soft.empty and {"root_pos", "root_id", "root_index"}.issubset(soft.columns):
        roots = soft[["root_pos", "root_id", "root_index"]].drop_duplicates("root_pos").sort_values("root_pos")
    elif "root_pos" not in roots.columns and not roots.empty:
        roots = roots.copy()
        roots["root_pos"] = np.arange(len(roots), dtype=int)
    root_node_names = resolve_root_node_names(meta_names, roots)

    dense_path = dense_bundle_table_path(root, dataset)
    if dense_path is not None:
        dense = pd.read_csv(
            dense_path,
            usecols=lambda col: str(col).lower()
            in {"metacell", "metacell_index", "metacell_id", "umap_1", "umap_2"},
        )
        meta_col = next(
            (col for col in ["metacell", "metacell_index", "metacell_id"] if col in dense.columns),
            None,
        )
        if meta_col is not None and {"umap_1", "umap_2"}.issubset(dense.columns):
            meta_idx = normalize_metacell_indices(dense[meta_col], len(meta_names))
        else:
            meta_idx = None
        if meta_idx is not None:
            dense["_meta_index"] = meta_idx
            grouped = (
                dense[dense["_meta_index"] >= 0]
                .groupby("_meta_index")[["umap_1", "umap_2"]]
                .mean()
            )
            coords2d = np.full((len(meta_names), 2), np.nan, dtype=float)
            valid_groups = grouped.index.to_numpy(int)
            coords2d[valid_groups] = grouped.to_numpy(float)
            missing = ~np.isfinite(coords2d).all(axis=1)
            if missing.any():
                fallback = zscore(xy)
                coords2d[missing] = fallback[missing, :2]
            coord_label = "UMAP"
            reduced = np.asarray(coords2d, dtype=float)
            print(
                f"[EMBED] {dataset}: reused accepted raw-cell UMAP and aggregated it to metacells",
                flush=True,
            )
        else:
            reduced = reduce_expression(X, dim, random_state)
            coords2d, coord_label = make_2d_projection(reduced, method, random_state)
    else:
        reduced = reduce_expression(X, dim, random_state)
        coords2d, coord_label = make_2d_projection(reduced, method, random_state)

    if dense_path is not None:
        # The dense plotting table already supplies the accepted raw-cell
        # spatial background; avoid reopening the very large raw h5ad.
        bg_xy = deterministic_subsample(xy, min(max_background_points, len(xy)))
        n_cells = int(len(dense)) if "dense" in locals() else int(len(xy))
    else:
        bg_xy, n_cells = load_background(root, dataset, xy, max_background_points)
    raw_spatial_xy, raw_spatial_meta, raw_embed_xy, raw_embed_meta, embed_label, embed_note = load_dense_coordinates(
        root=root,
        dataset=dataset,
        meta_names=meta_names,
        coords2d=coords2d,
        random_state=random_state,
        max_spatial_points=max_raw_spatial_points,
        max_embed_points=max_raw_embed_points,
    )
    xlim, ylim = robust_limits(raw_spatial_xy if len(raw_spatial_xy) else bg_xy, xy)

    data = DatasetData(
        name=dataset,
        display_name=DISPLAY_NAMES.get(dataset, dataset),
        meta_obs=obs,
        meta_names=meta_names,
        X=X,
        xy=xy,
        node_labels=node_labels,
        node_categories=node_categories,
        roots=roots,
        root_node_names=root_node_names,
        background_xy=bg_xy,
        xlim=xlim,
        ylim=ylim,
        n_cells=n_cells,
        raw_spatial_xy=raw_spatial_xy,
        raw_spatial_meta_index=raw_spatial_meta,
        raw_embed_xy=raw_embed_xy,
        raw_embed_meta_index=raw_embed_meta,
        embed_label=embed_label,
        embed_source_note=embed_note,
    )
    return data, coords2d, coord_label


def category_colors(data: DatasetData) -> dict[str, str]:
    palette = {cat: NODE_PALETTE[i % len(NODE_PALETTE)] for i, cat in enumerate(data.node_categories)}
    palette.setdefault("Other", "#9CA3AF")
    palette.setdefault("Unknown", "#9CA3AF")
    return palette


def node_sizes(data: DatasetData, scale: float = 1.0) -> np.ndarray:
    if "n_cells" not in data.meta_obs.columns:
        return np.full(len(data.meta_obs), 52.0 * scale)
    values = np.sqrt(pd.to_numeric(data.meta_obs["n_cells"], errors="coerce").fillna(1).to_numpy(float))
    lo, hi = np.nanpercentile(values, [5, 95])
    normalized = np.clip((values - lo) / max(hi - lo, 1e-9), 0, 1)
    return scale * (34.0 + 62.0 * normalized)


def root_color(root_pos: int) -> str:
    return ROOT_COLORS[int(root_pos) % len(ROOT_COLORS)]


def _resolve_formal_cluster_files(project_root: Path, dataset: str) -> tuple[Path, Path]:
    candidate_dirs = [
        project_root / "NicheForest_v7_4_6_all7_reproduction_bundle" / "data" / dataset,
        project_root / "data" / "cluster_mappings" / dataset,
        project_root / "data" / dataset,
    ]
    for directory in candidate_dirs:
        cluster = directory / "cell_cluster_mapping.csv"
        mapping = directory / "cell_to_metacell.csv"
        if cluster.is_file() and mapping.is_file():
            return cluster, mapping

    flat_pairs = [
        (
            project_root / "data" / "cluster_mappings" / f"{dataset}_cell_cluster_mapping.csv",
            project_root / "data" / "cluster_mappings" / f"{dataset}_cell_to_metacell.csv",
        ),
        (
            project_root / "data" / "cluster_mappings" / f"{dataset}_cluster_mapping.csv",
            project_root / "data" / "cluster_mappings" / f"{dataset}_cell_to_metacell_mapping.csv",
        ),
    ]
    for cluster, mapping in flat_pairs:
        if cluster.is_file() and mapping.is_file():
            return cluster, mapping

    search_root = project_root / "data" / "cluster_mappings"
    if search_root.is_dir():
        clusters = [p for p in search_root.rglob("cell_cluster_mapping.csv") if dataset.lower() in str(p).lower()]
        for cluster in clusters:
            mapping = cluster.parent / "cell_to_metacell.csv"
            if mapping.is_file():
                return cluster, mapping

    raise FileNotFoundError(
        f"Could not locate the current formal cluster mapping pair for {dataset} under {project_root / 'data' / 'cluster_mappings'}"
    )


def load_current_formal_cluster_projection(
    project_root: Path,
    dataset: str,
    meta_names: Sequence[str],
    meta_xy: np.ndarray,
) -> tuple[dict[str, Any], list[str]]:
    cluster_path, mapping_path = _resolve_formal_cluster_files(project_root, dataset)
    dense_path = dense_bundle_table_path(project_root, dataset)
    if dense_path is None:
        raise FileNotFoundError(
            project_root / "data" / "raw_cell_dense_embedding_bundle" / dataset / "raw_cell_dense_coordinates.csv.gz"
        )

    current = pd.read_csv(cluster_path)
    mapping = pd.read_csv(mapping_path).sort_values("cell_index").reset_index(drop=True)
    dense = pd.read_csv(dense_path, usecols=["spatial_1", "spatial_2"])
    if len(current) != len(mapping) or len(current) != len(dense):
        raise ValueError(
            f"{dataset}: current cluster/mapping/dense rows differ: "
            f"{len(current)}/{len(mapping)}/{len(dense)}"
        )

    cluster_names = sorted(
        current["cluster"].astype(str).unique(),
        key=lambda value: int("".join(ch for ch in value if ch.isdigit()) or 10**9),
    )
    cluster_to_int = {name: i for i, name in enumerate(cluster_names)}
    cell_cluster = current["cluster"].astype(str).map(cluster_to_int).to_numpy(int)
    name_to_index = {str(name): i for i, name in enumerate(meta_names)}
    cell_meta_index = (
        mapping["metacell_id"].astype(str).map(name_to_index).fillna(-1).to_numpy(int)
    )
    valid = cell_meta_index >= 0
    grouped = (
        pd.DataFrame({"meta_index": cell_meta_index[valid], "cluster_index": cell_cluster[valid]})
        .groupby(["meta_index", "cluster_index"], sort=False)
        .size()
        .rename("n")
        .reset_index()
        .sort_values(["meta_index", "n", "cluster_index"], ascending=[True, False, True], kind="stable")
        .drop_duplicates("meta_index")
    )
    labels = np.full(len(meta_names), -1, dtype=int)
    labels[grouped["meta_index"].to_numpy(int)] = grouped["cluster_index"].to_numpy(int)

    # Exact-rebuild adapters may retain a few isolated metacells with no raw-cell
    # mapping. For display only, inherit the nearest labelled spatial cluster.
    # Candidate edges and frozen trees are not modified.
    missing = np.flatnonzero(labels < 0)
    if len(missing):
        labelled = np.flatnonzero(labels >= 0)
        if len(labelled) == 0:
            raise ValueError(f"{dataset}: formal cluster mapping contains no labelled metacells")
        xy = np.asarray(meta_xy, dtype=float)
        finite_labelled = labelled[np.isfinite(xy[labelled]).all(axis=1)]
        for idx in missing:
            if np.isfinite(xy[idx]).all() and len(finite_labelled):
                dist2 = np.sum((xy[finite_labelled] - xy[idx]) ** 2, axis=1)
                nearest = int(finite_labelled[int(np.argmin(dist2))])
            else:
                nearest = int(labelled[0])
            labels[idx] = labels[nearest]
        print(
            f"[CLUSTER_WARN] {dataset}: {len(missing)} isolated metacell(s) lacked raw-cell "
            "cluster mapping; assigned nearest spatial cluster for display only.",
            flush=True,
        )

    cluster_data = {
        "labels": labels,
        "cell_cluster": cell_cluster,
        "cell_xy": dense[["spatial_1", "spatial_2"]].to_numpy(float),
        "meta_xy": np.asarray(meta_xy, float),
        "mapped": valid,
    }
    print(
        f"[CLUSTER_INPUT] {dataset}: {cluster_path} | {mapping_path}",
        flush=True,
    )
    return cluster_data, cluster_names

def edge_style_values(edges: pd.DataFrame) -> np.ndarray:
    if edges.empty:
        return np.array([])
    values = pd.to_numeric(edges["s_global"], errors="coerce").fillna(0).to_numpy(float)
    lo, hi = np.nanpercentile(values, [10, 95])
    return np.clip((values - lo) / max(hi - lo, 1e-9), 0, 1)


def prepare_spatial_axis(ax: plt.Axes, data: DatasetData) -> None:
    ax.set_xlim(*data.xlim)
    ax.set_ylim(*data.ylim)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_facecolor("white")
    for spine in ax.spines.values():
        spine.set_color(LIGHT_BORDER)
        spine.set_linewidth(0.75)


def embedding_limits(coords: np.ndarray) -> tuple[tuple[float, float], tuple[float, float]]:
    finite = coords[np.isfinite(coords).all(axis=1)]
    if len(finite) == 0:
        return (-1.0, 1.0), (-1.0, 1.0)
    low = np.nanpercentile(finite, 1.0, axis=0)
    high = np.nanpercentile(finite, 99.0, axis=0)
    span = np.maximum(high - low, 1e-6)
    low -= 0.08 * span
    high += 0.08 * span
    return (float(low[0]), float(high[0])), (float(low[1]), float(high[1]))


def prepare_embedding_axis(ax: plt.Axes, coords: np.ndarray, xlabel: str, ylabel: str) -> None:
    (x0, x1), (y0, y1) = embedding_limits(coords)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_facecolor("white")
    for spine in ax.spines.values():
        spine.set_color(LIGHT_BORDER)
        spine.set_linewidth(0.75)


def draw_dense_cloud(
    ax: plt.Axes,
    coords: np.ndarray,
    meta_index: np.ndarray,
    node_labels: np.ndarray,
    palette: dict[str, str],
    base_color: str | None = None,
    size: float = 2.2,
    alpha: float = 0.26,
    zorder: int = 1,
) -> None:
    if coords.size == 0 or meta_index.size == 0:
        return
    labels = np.asarray(node_labels, dtype=object)[meta_index]
    if base_color is not None:
        ax.scatter(coords[:, 0], coords[:, 1], s=size, c=base_color, alpha=alpha, linewidths=0, zorder=zorder, rasterized=True)
        return
    mapped = np.asarray([lab if lab in palette else "Other" for lab in labels], dtype=object)
    for lab in pd.unique(mapped):
        mask = mapped == lab
        color = palette.get(str(lab), palette.get("Other", "#9CA3AF"))
        ax.scatter(coords[mask, 0], coords[mask, 1], s=size, c=color, alpha=alpha, linewidths=0, zorder=zorder, rasterized=True)


def draw_highlight_cloud(
    ax: plt.Axes,
    coords: np.ndarray,
    meta_index: np.ndarray,
    selected_meta: set[int],
    focus_color: str,
    background_alpha: float = 0.07,
    focus_alpha: float = 0.34,
    size: float = 2.0,
) -> None:
    if coords.size == 0 or meta_index.size == 0:
        return
    mask = np.isin(meta_index, list(selected_meta))
    if (~mask).any():
        ax.scatter(coords[~mask, 0], coords[~mask, 1], s=size, c=BACKGROUND_DARKER, alpha=background_alpha, linewidths=0, zorder=1, rasterized=True)
    if mask.any():
        ax.scatter(coords[mask, 0], coords[mask, 1], s=size, c=focus_color, alpha=focus_alpha, linewidths=0, zorder=2, rasterized=True)


def draw_metacell_nodes(
    ax: plt.Axes,
    coords: np.ndarray,
    data: DatasetData,
    palette: dict[str, str],
    scale: float = 1.0,
    fill: bool = True,
    selected_meta: set[int] | None = None,
    single_color: str | None = None,
    alpha: float = 0.95,
) -> None:
    sizes = node_sizes(data, scale)
    labels = np.asarray([label if label in palette else "Other" for label in data.node_labels], dtype=object)
    if selected_meta is None:
        selected_meta = set(range(len(coords)))
    mask_total = np.zeros(len(coords), dtype=bool)
    mask_total[list(selected_meta)] = True
    if not mask_total.any():
        return
    if single_color is not None:
        face = single_color if fill else "white"
        ax.scatter(coords[mask_total, 0], coords[mask_total, 1], s=sizes[mask_total], c=face, edgecolors="white" if fill else MUTED, linewidths=0.45, alpha=alpha, zorder=6)
        return
    for label, color in palette.items():
        mask = (labels == label) & mask_total
        if not mask.any():
            continue
        ax.scatter(coords[mask, 0], coords[mask, 1], s=sizes[mask], c=color if fill else "white", edgecolors="white" if fill else MUTED, linewidths=0.45, alpha=alpha, zorder=6)


def draw_cluster_blobs(
    ax: plt.Axes,
    coords: np.ndarray,
    data: DatasetData,
    palette: dict[str, str],
    scale: float = 1.0,
    alpha: float = 0.14,
    zorder: int = 2,
) -> None:
    if len(coords) == 0:
        return
    labels = np.asarray([label if label in palette else "Other" for label in data.node_labels], dtype=object)
    base = node_sizes(data, scale=1.0)
    blob_sizes = np.clip(base * (6.0 * scale), 90.0, 1200.0)
    for label, color in palette.items():
        mask = labels == label
        if not mask.any():
            continue
        ax.scatter(
            coords[mask, 0], coords[mask, 1],
            s=blob_sizes[mask],
            c=color,
            alpha=alpha,
            linewidths=0,
            edgecolors='none',
            zorder=zorder,
            rasterized=True,
        )


def draw_root_tree_overlay(
    ax: plt.Axes,
    coords: np.ndarray,
    data: DatasetData,
    root_trees: dict[int, pd.DataFrame],
    mode: str = "tree",
    draw_nodes: bool = True,
) -> None:
    palette = category_colors(data)
    for root_pos, tree_edges in sorted(root_trees.items()):
        if tree_edges is None or tree_edges.empty:
            continue
        color = root_color(int(root_pos))
        draw_edges(ax, coords, tree_edges, mode=mode, color=color)
        if draw_nodes:
            selected_nodes = tree_node_set(tree_edges, -1)
            # outline ring in the root color while preserving category-based fills
            sizes = node_sizes(data, scale=0.56 if mode == "candidate" else 0.48)
            node_idx = np.array(sorted([i for i in selected_nodes if 0 <= i < len(coords)]), dtype=int)
            if len(node_idx):
                ax.scatter(coords[node_idx, 0], coords[node_idx, 1], s=sizes[node_idx],
                           c='white', edgecolors=color, linewidths=0.75, alpha=0.95, zorder=7)
                labels = np.asarray([label if label in palette else 'Other' for label in data.node_labels], dtype=object)
                for label, cat_color in palette.items():
                    mask = labels[node_idx] == label
                    if not mask.any():
                        continue
                    idx = node_idx[mask]
                    ax.scatter(coords[idx, 0], coords[idx, 1], s=sizes[idx]*0.50,
                               c=cat_color, edgecolors='white', linewidths=0.25, alpha=0.96, zorder=8)


def add_root_legend(ax: plt.Axes, data: DatasetData, loc: str = "upper right") -> None:
    handles = []
    for root_pos in sorted(data.root_node_names):
        handles.append(
            Line2D([0], [0], marker='*', linestyle='-', color=root_color(int(root_pos)),
                   markerfacecolor=root_color(int(root_pos)), markeredgecolor='black',
                   markeredgewidth=0.6, linewidth=1.5, markersize=8.5, label=f'Root tree R{root_pos}')
        )
    if handles:
        ax.legend(handles=handles, loc=loc, frameon=True, framealpha=0.95, facecolor='white',
                  edgecolor=LIGHT_BORDER, borderpad=0.35, fontsize=7.0)


def draw_root_stars(
    ax: plt.Axes,
    data: DatasetData,
    coords: np.ndarray,
    focus_root_pos: int | None = None,
    show_other_roots: bool = False,
) -> None:
    idx_map = {name: i for i, name in enumerate(data.meta_names)}
    for root_pos, node_name in sorted(data.root_node_names.items()):
        if node_name not in idx_map:
            continue
        i = idx_map[node_name]
        x, y = coords[i, 0], coords[i, 1]
        if focus_root_pos is not None and int(root_pos) != int(focus_root_pos):
            if not show_other_roots:
                continue
            ax.scatter([x], [y], marker="*", s=92, c=["white"], edgecolors="#98A2AB", linewidths=0.6, zorder=12)
            ax.text(x, y, f"R{root_pos}", ha="center", va="center", fontsize=4.8, color="#6F7781", weight="bold", zorder=13)
            continue
        ax.scatter([x], [y], marker="*", s=190, c=[root_color(root_pos)], edgecolors="black", linewidths=0.7, zorder=13)
        ax.text(x, y, f"R{root_pos}", ha="center", va="center", fontsize=5.3, color="white", weight="bold", zorder=14)


def draw_edges(
    ax: plt.Axes,
    coords: np.ndarray,
    edges: pd.DataFrame,
    mode: str = "candidate",
    color: str | None = None,
    max_plot_edges: int | None = None,
) -> None:
    if edges.empty:
        return
    frame = edges.copy()
    if max_plot_edges is not None and max_plot_edges > 0 and len(frame) > max_plot_edges:
        frame = frame.sort_values("s_global", ascending=False).head(max_plot_edges).copy()
    style = edge_style_values(frame)
    for t, row in zip(style, frame.itertuples(index=False)):
        i, j = int(row.source_index), int(row.target_index)
        xy = coords[[i, j]]
        if mode == "ghost":
            edge_color = color or CANDIDATE_EDGE
            alpha = 0.08
            lw = 0.28
        elif mode == "candidate":
            edge_color = color or CANDIDATE_EDGE
            alpha = 0.12 + 0.32 * t
            lw = 0.55 + 0.85 * t
        else:  # tree
            edge_color = color or TREE_EDGE
            alpha = 0.95
            lw = 1.10 + 1.15 * t
        ax.plot(xy[:, 0], xy[:, 1], color=edge_color, lw=lw, alpha=alpha, solid_capstyle="round", zorder=3)


def add_scale_bar(ax: plt.Axes, data: DatasetData) -> None:
    xy = data.raw_spatial_xy if len(data.raw_spatial_xy) else (data.background_xy if len(data.background_xy) else data.xy)
    finite = xy[np.isfinite(xy).all(axis=1)]
    if len(finite) == 0:
        return
    low = np.nanpercentile(finite, 0.5, axis=0)
    high = np.nanpercentile(finite, 99.5, axis=0)
    width, height = high - low
    x0 = low[0] + 0.055 * width
    y0 = low[1] + 0.055 * height
    length = 0.065 * width
    ax.plot([x0, x0 + length], [y0, y0], color="#2B2B2B", lw=1.7, solid_capstyle="butt", zorder=30)
    label = "500 μm" if data.name.startswith("xenium_") else "spatial scale"
    ax.text(x0 + length / 2, y0 + 0.012 * height, label, ha="center", va="bottom", fontsize=5.9, color="#353535", zorder=31)


def add_category_legend(ax: plt.Axes, data: DatasetData, palette: dict[str, str], loc: str = "lower left") -> None:
    shown = [cat for cat in data.node_categories if cat in palette][:8]
    handles = [
        Line2D([0], [0], marker="o", linestyle="none", markerfacecolor=palette[cat], markeredgecolor="none", markersize=5.2, label=cat)
        for cat in shown
    ]
    if handles:
        ax.legend(handles=handles, loc=loc, frameon=True, framealpha=0.95, facecolor="white", edgecolor=LIGHT_BORDER, borderpad=0.35, ncol=2)


def save_figure(fig: plt.Figure, stem: Path, dpi: int) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".png"), dpi=dpi, bbox_inches="tight", facecolor="white")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def selection_from_top_configs(project_root: Path, dataset: str, preferred_method: str) -> tuple[str, int]:
    top_csv = project_root / "outputs" / "CB_figure" / "candidate_graph_dim_sweep_rootwise" / dataset / "top_configs.csv"
    if top_csv.is_file():
        top = pd.read_csv(top_csv)
        if {"method", "dim"}.issubset(top.columns):
            subset = top[top["method"].astype(str).str.lower() == preferred_method.lower()].copy()
            if not subset.empty:
                row = subset.sort_values("review_score", ascending=False).iloc[0]
                return str(row["method"]).lower(), int(row["dim"])
            row = top.sort_values("review_score", ascending=False).iloc[0]
            return str(row["method"]).lower(), int(row["dim"])
    return preferred_method.lower(), 8


def parse_datasets(raw: str) -> list[str]:
    key = raw.strip().lower()
    if key in {"all", "all7", "7"}:
        return list(ALL_DATASETS)
    if key in {"main", "main6", "6"}:
        return list(MAIN_DATASETS)
    vals = [x.strip() for x in raw.split(",") if x.strip()]
    unknown = [x for x in vals if x not in ALL_DATASETS]
    if unknown:
        raise ValueError(f"Unknown datasets: {unknown}")
    return vals


def write_selected_config(outdir: Path, dataset: str, method: str, dim: int, coord_label: str, embed_note: str) -> None:
    pd.DataFrame([
        {
            "dataset": dataset,
            "method": method,
            "dim": dim,
            "expr_space_label": coord_label,
            "dense_embedding_note": embed_note,
        }
    ]).to_csv(outdir / "selected_config.csv", index=False, encoding="utf-8-sig")


def make_overview_figure(
    outdir: Path,
    data: DatasetData,
    coords2d: np.ndarray,
    coord_label: str,
    display_edges: pd.DataFrame,
    root_trees: dict[int, pd.DataFrame],
    metrics: dict[str, Any],
    dpi: int,
) -> None:
    palette = category_colors(data)
    fig = plt.figure(figsize=(14.6, 5.7), constrained_layout=True)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.18, 1.18, 1.05], wspace=0.10)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[0, 2])

    fig.suptitle(f"{data.display_name} — {coord_label} dim overview", fontsize=15.5, weight="semibold")

    # A spatial manifold / metacell context: blob-like clusters instead of isolated dots
    prepare_spatial_axis(ax1, data)
    if len(data.raw_spatial_xy):
        draw_dense_cloud(ax1, data.raw_spatial_xy, data.raw_spatial_meta_index, data.node_labels, palette, size=7.5, alpha=0.050, zorder=1)
    else:
        ax1.scatter(data.background_xy[:, 0], data.background_xy[:, 1], s=1.2, c=BACKGROUND, alpha=0.18, linewidths=0, rasterized=True)
    draw_cluster_blobs(ax1, data.xy, data, palette, scale=1.00, alpha=0.17, zorder=2)
    draw_metacell_nodes(ax1, data.xy, data, palette, scale=0.78, fill=True, alpha=0.96)
    draw_root_stars(ax1, data, data.xy, focus_root_pos=None, show_other_roots=False)
    ax1.set_title("A  Spatial metacells / tissue context", loc="left", pad=7)
    add_scale_bar(ax1, data)
    add_category_legend(ax1, data, palette)

    # B spatial candidate graph simplified: overlay root-specific trees in different colors
    prepare_spatial_axis(ax2, data)
    if len(data.raw_spatial_xy):
        draw_dense_cloud(ax2, data.raw_spatial_xy, data.raw_spatial_meta_index, data.node_labels, palette, size=6.2, alpha=0.030, zorder=0)
    else:
        ax2.scatter(data.background_xy[:, 0], data.background_xy[:, 1], s=1.0, c=BACKGROUND, alpha=0.16, linewidths=0, rasterized=True, zorder=0)
    draw_cluster_blobs(ax2, data.xy, data, palette, scale=0.94, alpha=0.09, zorder=1)
    draw_edges(ax2, data.xy, display_edges, mode="ghost")
    draw_metacell_nodes(ax2, data.xy, data, palette, scale=0.52, fill=True, alpha=0.88)
    draw_root_tree_overlay(ax2, data.xy, data, root_trees, mode="tree", draw_nodes=False)
    draw_root_stars(ax2, data, data.xy, focus_root_pos=None, show_other_roots=False)
    ax2.set_title("B  Spatial candidate graph (root-colored)", loc="left", pad=7)
    add_scale_bar(ax2, data)
    add_root_legend(ax2, data, loc="upper left")

    # C expression-space graph with dense manifold and root-colored trees
    dense_coords = data.raw_embed_xy if len(data.raw_embed_xy) else coords2d
    prepare_embedding_axis(ax3, dense_coords, f"{coord_label} 1", f"{coord_label} 2")
    if len(data.raw_embed_xy):
        draw_dense_cloud(ax3, data.raw_embed_xy, data.raw_embed_meta_index, data.node_labels, palette, size=5.7, alpha=0.050, zorder=1)
        draw_cluster_blobs(ax3, coords2d, data, palette, scale=0.85, alpha=0.12, zorder=2)
    else:
        draw_cluster_blobs(ax3, coords2d, data, palette, scale=0.95, alpha=0.18, zorder=1)
    draw_edges(ax3, coords2d, display_edges, mode="ghost")
    draw_metacell_nodes(ax3, coords2d, data, palette, scale=0.44, fill=True, alpha=0.94)
    draw_root_tree_overlay(ax3, coords2d, data, root_trees, mode="tree", draw_nodes=False)
    draw_root_stars(ax3, data, coords2d, focus_root_pos=None, show_other_roots=False)
    ax3.set_title(f"C  {coord_label} candidate graph (root-colored)", loc="left", pad=7)
    add_root_legend(ax3, data, loc="upper right")

    fig.text(
        0.012,
        0.012,
        (
            f"candidate_edges={metrics['n_candidate_edges']} | displayed_edges={metrics['n_display_edges']} | "
            f"largest_component={metrics['largest_component_fraction']:.2f} | "
            f"mean_root_reach={metrics['mean_root_reach']:.2f} | median_similarity={metrics['median_similarity']:.3f}"
        ),
        color=MUTED,
        fontsize=7.2,
    )
    if data.embed_source_note:
        fig.text(0.988, 0.012, data.embed_source_note, color="#7B8188", fontsize=6.7, ha="right")
    save_figure(fig, outdir / "candidate_graph_overview", dpi)


def tree_node_set(tree_edges: pd.DataFrame, root_index: int) -> set[int]:
    nodes = {int(root_index)}
    if not tree_edges.empty:
        nodes.update(map(int, tree_edges["source_index"].tolist()))
        nodes.update(map(int, tree_edges["target_index"].tolist()))
    return nodes


def make_root_figure(
    outdir: Path,
    data: DatasetData,
    coords2d: np.ndarray,
    coord_label: str,
    root_pos: int,
    root_index: int,
    tree_edges: pd.DataFrame,
    dpi: int,
) -> None:
    palette = category_colors(data)
    focus = root_color(root_pos)
    selected_nodes = tree_node_set(tree_edges, root_index)

    fig = plt.figure(figsize=(12.8, 5.6), constrained_layout=True)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.18, 1.0], wspace=0.08)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    fig.suptitle(f"{data.display_name} — root R{root_pos} tree ({coord_label} dim)", fontsize=15.3, weight="semibold")

    # Spatial root-specific tree
    prepare_spatial_axis(ax1, data)
    if len(data.raw_spatial_xy):
        draw_highlight_cloud(ax1, data.raw_spatial_xy, data.raw_spatial_meta_index, selected_nodes, focus_color=focus, background_alpha=0.06, focus_alpha=0.28, size=2.2)
    else:
        ax1.scatter(data.background_xy[:, 0], data.background_xy[:, 1], s=0.7, c=BACKGROUND, alpha=0.24, linewidths=0, rasterized=True)
    draw_edges(ax1, data.xy, tree_edges, mode="tree", color=focus)
    draw_metacell_nodes(ax1, data.xy, data, palette, scale=0.68, fill=False, selected_meta=selected_nodes, single_color=focus, alpha=0.96)
    draw_root_stars(ax1, data, data.xy, focus_root_pos=root_pos, show_other_roots=False)
    ax1.set_title("A  Spatial root-specific tree", loc="left", pad=7)
    add_scale_bar(ax1, data)

    # Embedding root-specific tree
    dense_coords = data.raw_embed_xy if len(data.raw_embed_xy) else coords2d
    prepare_embedding_axis(ax2, dense_coords, f"{coord_label} 1", f"{coord_label} 2")
    if len(data.raw_embed_xy):
        draw_highlight_cloud(ax2, data.raw_embed_xy, data.raw_embed_meta_index, selected_nodes, focus_color=focus, background_alpha=0.05, focus_alpha=0.28, size=2.0)
    else:
        draw_metacell_nodes(ax2, coords2d, data, palette, scale=0.85, fill=False, alpha=0.30)
    draw_edges(ax2, coords2d, tree_edges, mode="tree", color=focus)
    draw_metacell_nodes(ax2, coords2d, data, palette, scale=0.55, fill=False, selected_meta=selected_nodes, single_color=focus, alpha=0.96)
    draw_root_stars(ax2, data, coords2d, focus_root_pos=root_pos, show_other_roots=False)
    ax2.set_title(f"B  {coord_label} root-specific tree", loc="left", pad=7)

    fig.text(0.012, 0.012, f"root=R{root_pos} | tree_edges={len(tree_edges)} | only the selected root is shown", color=MUTED, fontsize=7.2)
    save_figure(fig, outdir / f"root_R{root_pos}_tree", dpi)



def _coerce_edge_indices_to_metacells(
    frame: pd.DataFrame,
    meta_names: Sequence[str],
    label: str,
) -> pd.DataFrame:
    """Validate or map edge endpoints to zero-based indices of ``meta_names``."""
    if frame is None or frame.empty:
        return frame.copy() if frame is not None else pd.DataFrame()

    out = frame.copy()
    out = out.rename(
        columns={
            "source": "source_index",
            "target": "target_index",
            "source_idx": "source_index",
            "target_idx": "target_index",
            "S_global": "s_global",
        }
    )
    n_nodes = len(meta_names)
    name_to_index = {str(name): i for i, name in enumerate(meta_names)}

    for side in ["source", "target"]:
        index_col = f"{side}_index"
        name_candidates = [
            f"{side}_name", f"{side}_id", f"{side}_node",
            f"{side}_metacell", side,
        ]

        numeric = (
            pd.to_numeric(out[index_col], errors="coerce")
            if index_col in out.columns
            else pd.Series(np.nan, index=out.index, dtype=float)
        )
        direct_valid = numeric.notna() & numeric.between(0, n_nodes - 1)

        mapped = pd.Series(np.nan, index=out.index, dtype=float)
        for col in name_candidates:
            if col not in out.columns:
                continue
            local = out[col].astype(str).str.strip().map(name_to_index)
            mapped = mapped.where(mapped.notna(), local)

        resolved = numeric.where(direct_valid, mapped)
        out[index_col] = pd.to_numeric(resolved, errors="coerce")

    valid = (
        out["source_index"].notna()
        & out["target_index"].notna()
        & out["source_index"].between(0, n_nodes - 1)
        & out["target_index"].between(0, n_nodes - 1)
    )
    dropped = int((~valid).sum())
    out = out.loc[valid].copy()
    out["source_index"] = out["source_index"].astype(int)
    out["target_index"] = out["target_index"].astype(int)

    if out.empty:
        raise ValueError(
            f"{label}: no edge endpoints map to the selected {n_nodes}-node metacell input."
        )
    if dropped:
        print(
            f"[EDGE_MAP] {label}: retained {len(out)} rows and dropped {dropped} "
            f"rows with endpoints outside the selected metacell universe",
            flush=True,
        )
    return out.reset_index(drop=True)

def run_one(io_root: Path, dataset: str, args: argparse.Namespace) -> None:
    project_root = args.project_root.resolve()
    final_tree_root = run_dir_path(io_root, dataset)

    if args.selection_mode == "manual":
        method = args.method.lower()
        dim = int(args.dim)
    else:
        method, dim = selection_from_top_configs(project_root, dataset, args.preferred_method)
    print(f"[SELECT] {dataset}: method={method}, dim={dim}", flush=True)
    print(f"[TREE_ROOT] {dataset}: {final_tree_root}", flush=True)

    data, coords2d, coord_label = load_dataset(
        root=io_root,
        dataset=dataset,
        random_state=args.random_state,
        max_background_points=args.max_background_points,
        max_raw_spatial_points=args.max_raw_spatial_points,
        max_raw_embed_points=args.max_raw_embed_points,
        method=method,
        dim=dim,
    )

    # Load current formal clusters directly.  The legacy renderer is retained,
    # but the historical clustering computation is intentionally not rerun.
    try:
        data.cluster_data, formal_cluster_names = load_current_formal_cluster_projection(
            project_root,
            dataset,
            data.meta_names,
            data.xy,
        )
        n_loaded_clusters = len(formal_cluster_names)
        data.cluster_colors = _approved_cluster_palette_v15(n_loaded_clusters)
        print(
            f"[CLUSTER] {dataset}: loaded current formal cluster labels unchanged "
            f"(k={n_loaded_clusters})",
            flush=True,
        )
    except Exception as exc:
        print(
            f"[WARN] could not load current formal cluster projection for {dataset}: {exc}",
            flush=True,
        )
        data.cluster_data = None
        data.cluster_colors = None

    sample_col = sample_column(data.meta_obs)
    sample_values = data.meta_obs[sample_col].astype(str).to_numpy() if sample_col else None
    run_dir = run_dir_path(io_root, dataset)
    legacy_dir = legacy_candidate_dir(io_root, dataset)

    candidate_candidates = [run_dir / "candidate_graph_edges.csv"]
    supported_candidates = [run_dir / "root_supported_candidate_edges.csv"]
    if legacy_dir is not None:
        candidate_candidates.append(legacy_dir / "candidate_graph_edges.csv")
        supported_candidates.append(legacy_dir / "root_supported_candidate_edges.csv")
    precomputed_candidate = _first_existing(candidate_candidates)
    precomputed_supported = _first_existing(supported_candidates)

    if precomputed_candidate is not None and precomputed_candidate.is_file():
        candidate_edges = pd.read_csv(precomputed_candidate)
        candidate_edges = _coerce_edge_indices_to_metacells(
            candidate_edges,
            data.meta_names,
            label=f"{dataset} candidate_graph_edges",
        )
        candidate_edges["s_global"] = pd.to_numeric(candidate_edges.get("s_global", 1.0), errors="coerce").fillna(0.0)
        candidate_edges["d_global"] = pd.to_numeric(candidate_edges.get("d_global", 1.0), errors="coerce").fillna(1.0)
        candidate_edges = candidate_edges.sort_values("s_global", ascending=False, kind="stable").reset_index(drop=True)
        display_edges = build_display_graph(
            candidate_edges,
            np.zeros((1, 1), dtype=float),
            "top_n",
            args.max_display_edges,
            args.top_edge_quantile,
            args.display_mutual_k,
        )

        if precomputed_supported is not None and precomputed_supported.is_file():
            supported = pd.read_csv(precomputed_supported)
        else:
            frames = []
            if legacy_dir is not None:
                for path in sorted(legacy_dir.glob("root_R*_tree_edges.csv")):
                    match = re.search(r"root_R(\d+)_tree_edges", path.stem)
                    if match is None:
                        continue
                    frame = pd.read_csv(path)
                    frame["root_pos"] = int(match.group(1))
                    frames.append(frame)
            supported = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

        if not supported.empty:
            supported = _coerce_edge_indices_to_metacells(
                supported,
                data.meta_names,
                label=f"{dataset} root_supported_candidate_edges",
            )
            supported["root_pos"] = pd.to_numeric(
                supported["root_pos"], errors="raise"
            ).astype(int)
            supported["s_global"] = pd.to_numeric(supported.get("s_global", 1.0), errors="coerce").fillna(0.0)
            supported["d_global"] = pd.to_numeric(supported.get("d_global", 1.0), errors="coerce").fillna(1.0)

        print(
            f"[FORMAL_INPUT] {dataset}: candidate={precomputed_candidate}; "
            f"candidate edges={len(candidate_edges)}, root-supported rows={len(supported)}",
            flush=True,
        )
    else:
        reduced = reduce_expression(data.X, dim, args.random_state)
        candidate_edges, s_global = build_candidate_graph(
            data.meta_names, data.xy, reduced, sample_values, args.metacell_knn
        )
        display_edges = build_display_graph(
            candidate_edges,
            s_global,
            args.display_graph_mode,
            args.max_display_edges,
            args.top_edge_quantile,
            args.display_mutual_k,
        )
        supported = pd.DataFrame()

    idx_map = {name: i for i, name in enumerate(data.meta_names)}

    # ========================================================
    # PAPER TRAJECTORY SOURCE OF TRUTH
    #
    # Candidate edges are only candidate-graph structure.
    # The actual frozen A0 trajectories are the selected
    # backbone tree edges.
    # ========================================================
    # Frozen A0 trajectory from the exact trajectory run already
    # resolved above by run_dir_path().
    # Frozen A0 trajectory from the exact trajectory run already
    # resolved above by run_dir_path().
    a0_tree_path = (
        final_tree_root
        / "final_selected_backbone_tree_edges.csv"
    )

    if not a0_tree_path.is_file():
        raise FileNotFoundError(
            f"{dataset}: frozen A0 backbone tree not found:\n"
            f"{a0_tree_path}"
        )

    a0_edges = pd.read_csv(a0_tree_path)

    required_a0 = {"root_pos", "source", "target"}
    missing_a0 = required_a0 - set(a0_edges.columns)

    if missing_a0:
        raise ValueError(
            f"{dataset}: frozen A0 tree is missing columns "
            f"{sorted(missing_a0)}"
        )

    for col in ["root_pos", "source", "target"]:
        a0_edges[col] = pd.to_numeric(
            a0_edges[col],
            errors="raise",
        ).astype(int)

    # The plotting code expects source_index / target_index.
    a0_edges["source_index"] = a0_edges["source"]
    a0_edges["target_index"] = a0_edges["target"]

    # Neutral display values only; they do NOT alter topology.
    if "s_global" not in a0_edges.columns:
        a0_edges["s_global"] = 1.0

    if "d_global" not in a0_edges.columns:
        a0_edges["d_global"] = 1.0

    if len(a0_edges):
        max_node = int(
            a0_edges[["source_index", "target_index"]]
            .to_numpy()
            .max()
        )

        if max_node >= len(data.meta_names):
            raise RuntimeError(
                f"{dataset}: frozen A0 node index {max_node} "
                f"exceeds current metacell count "
                f"{len(data.meta_names)}. "
                "Refusing to mix coordinate systems."
            )

    root_trees: dict[int, pd.DataFrame] = {}
    root_summary_rows = []

    for root_pos, node_name in sorted(data.root_node_names.items()):
        if node_name not in idx_map:
            continue

        root_index = idx_map[node_name]

        tree_edges = (
            a0_edges[
                a0_edges["root_pos"] == int(root_pos)
            ]
            .copy()
            .reset_index(drop=True)
        )

        tree_edges["root_index"] = int(root_index)
        tree_edges["root_name"] = node_name

        # NF_ROOTFAITHFUL_CANDIDATE_OVERRIDE_V1
        if not supported.empty:
            _nf_root_pool = supported.loc[
                pd.to_numeric(supported["root_pos"], errors="coerce").fillna(-1).astype(int)
                == int(root_pos)
            ].copy()
        
            if "s_global" in _nf_root_pool.columns:
                _nf_root_pool = _nf_root_pool.sort_values(
                    ["s_global", "source_index", "target_index"],
                    ascending=[False, True, True],
                    kind="stable",
                )
        
            _nf_cap = int(
                getattr(
                    args,
                    "candidate_root_edges_per_root",
                    2000,
                )
            )
        
            # 0 means use the complete root-supported candidate pool.
            if _nf_cap > 0:
                _nf_root_pool = _nf_root_pool.head(_nf_cap).copy()
        
            tree_edges = _nf_root_pool.copy()
            tree_edges["root_index"] = root_index
            tree_edges["root_name"] = node_name
            tree_edges["dist_from_root_target"] = np.nan
        
            print(
                f"[ROOT_CANDIDATE_DISPLAY] R{int(root_pos)}: "
                f"{len(tree_edges)} candidate edges retained "
                f"(cap={_nf_cap if _nf_cap > 0 else 'ALL'})",
                flush=True,
            )
        # NF_ROOTFAITHFUL_CANDIDATE_OVERRIDE_END
        root_trees[int(root_pos)] = tree_edges

        root_summary_rows.append(
            {
                "root_pos": int(root_pos),
                "root_node_name": node_name,
                "root_index": int(root_index),
                "n_tree_edges": int(len(tree_edges)),
                "edge_semantics":
                    "frozen_A0_final_selected_backbone_tree",
                "edge_source": str(a0_tree_path),
            }
        )

        print(
            f"[A0_TRAJECTORY] {dataset} R{root_pos}: "
            f"{len(tree_edges)} backbone edges",
            flush=True,
        )

    metrics = compute_metrics(candidate_edges, display_edges, root_trees, len(data.meta_names))

    outdir = project_root / args.out_root / dataset
    outdir.mkdir(parents=True, exist_ok=True)
    write_selected_config(outdir, dataset, method, dim, coord_label, data.embed_source_note)
    candidate_edges.to_csv(outdir / "candidate_graph_edges.csv", index=False, encoding="utf-8-sig")
    display_edges.to_csv(outdir / "candidate_graph_display_edges.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(root_summary_rows).to_csv(outdir / "root_tree_summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([metrics]).to_csv(outdir / "candidate_graph_metrics.csv", index=False, encoding="utf-8-sig")

    # Exact frozen A0 trajectory table used in the figure.
    a0_edges.to_csv(
        outdir / "candidate_A0_trajectory_edges_used.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print(
        f"[A0_TRAJECTORY_SOURCE] {dataset}: "
        f"{a0_tree_path} | total rows={len(a0_edges)}",
        flush=True,
    )

    make_overview_figure._max_shared_edges = int(getattr(args, "max_shared_edges", 14))
    make_overview_figure._max_unique_edges = int(getattr(args, "max_unique_edges", 24))
    make_overview_figure._prune_quantile = float(getattr(args, "prune_edge_quantile", 0.45))
    make_overview_figure(outdir, data, coords2d, coord_label, display_edges, root_trees, metrics, args.dpi)
    for root_pos, node_name in sorted(data.root_node_names.items()):
        if node_name not in idx_map:
            continue
        root_index = idx_map[node_name]
        tree_edges = root_trees.get(int(root_pos), pd.DataFrame())
        tree_edges.to_csv(outdir / f"root_R{root_pos}_tree_edges.csv", index=False, encoding="utf-8-sig")
        make_root_figure(outdir, data, coords2d, coord_label, int(root_pos), root_index, tree_edges, args.dpi)


# ---------------------------------------------------------------------------
# v6 overview renderer: use the approved C1-C17 cluster projection as the base.
# ---------------------------------------------------------------------------

def _approved_cluster_palette_v15(n_clusters: int) -> list[str]:
    """Match the graph-constrained cluster visualization palette.

    This mirrors the palette logic used in the raw-cell cluster visualization so
    the candidate-graph spatial background uses the same cluster colors instead
    of the older repeated NODE_PALETTE colors.
    """
    base = [
        "#4477AA", "#EE6677", "#228833", "#CC3311", "#AA3377", "#66CCEE",
        "#EE7733", "#0077BB", "#BBBB22", "#33BBEE", "#EE3377", "#009988",
        "#997700", "#CC6677", "#882255", "#44AA99", "#DDCC77",
    ]
    n_clusters = int(max(n_clusters, 1))
    if n_clusters <= len(base):
        return base[:n_clusters]

    colors = list(base)
    seen = {color.lower() for color in colors}
    for cmap_name in ["tab20", "tab20b", "tab20c", "Set3", "Dark2", "Paired"]:
        cmap = plt.get_cmap(cmap_name)
        n = getattr(cmap, "N", 20)
        for index in range(n):
            rgba = cmap(index % n)
            color = "#{:02x}{:02x}{:02x}".format(
                *[int(round(channel * 255)) for channel in rgba[:3]]
            )
            if color.lower() not in seen:
                colors.append(color)
                seen.add(color.lower())
            if len(colors) >= n_clusters:
                return colors[:n_clusters]

    hsv = plt.get_cmap("hsv")
    while len(colors) < n_clusters:
        index = len(colors) - len(base)
        rgba = hsv((index * 0.61803398875) % 1.0)
        color = "#{:02x}{:02x}{:02x}".format(
            *[int(round(channel * 255)) for channel in rgba[:3]]
        )
        if color.lower() not in seen:
            colors.append(color)
            seen.add(color.lower())
    return colors[:n_clusters]


def _cluster_colors_v6(data: DatasetData) -> list[str]:
    cluster_data = getattr(data, "cluster_data", None)
    if cluster_data is not None and "labels" in cluster_data:
        labels = np.asarray(cluster_data["labels"], dtype=int)
        n_clusters = int(labels[labels >= 0].max() + 1) if np.any(labels >= 0) else 1
        return _approved_cluster_palette_v15(n_clusters)
    if getattr(data, "cluster_colors", None) is not None:
        return list(data.cluster_colors)
    return _approved_cluster_palette_v15(17)


def _cluster_spatial_limits_v6(xy: np.ndarray) -> tuple[tuple[float, float], tuple[float, float]]:
    finite = xy[np.isfinite(xy).all(axis=1)]
    low = np.nanpercentile(finite, 0.25, axis=0)
    high = np.nanpercentile(finite, 99.75, axis=0)
    span = np.maximum(high - low, 1e-6)
    return (
        (float(low[0] - 0.025 * span[0]), float(high[0] + 0.025 * span[0])),
        (float(low[1] - 0.025 * span[1]), float(high[1] + 0.025 * span[1])),
    )


def _spatial_cluster_raster_v6(
    cell_xy: np.ndarray,
    cell_cluster: np.ndarray,
    mapped: np.ndarray,
    colors: list[str],
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    longest_axis_px: int = 980,
) -> tuple[np.ndarray, tuple[float, float, float, float]]:
    from matplotlib.colors import to_rgb

    n_clusters = len(colors)
    xy = np.asarray(cell_xy, dtype=float)
    clusters = np.asarray(cell_cluster, dtype=int)
    mapped = np.asarray(mapped, dtype=bool)
    valid = mapped & np.isfinite(xy).all(axis=1) & (clusters >= 0) & (clusters < n_clusters)
    if not valid.any():
        return np.zeros((10, 10, 4), dtype=float), (xlim[0], xlim[1], ylim[0], ylim[1])

    width = max(float(xlim[1] - xlim[0]), 1e-9)
    height = max(float(ylim[1] - ylim[0]), 1e-9)
    if width >= height:
        nx = int(longest_axis_px)
        ny = max(220, int(round(longest_axis_px * height / width)))
    else:
        ny = int(longest_axis_px)
        nx = max(220, int(round(longest_axis_px * width / height)))

    xs = np.floor((xy[valid, 0] - xlim[0]) / width * nx).astype(int)
    ys = np.floor((xy[valid, 1] - ylim[0]) / height * ny).astype(int)
    xs = np.clip(xs, 0, nx - 1)
    ys = np.clip(ys, 0, ny - 1)
    flat = ys * nx + xs
    labels = clusters[valid]

    counts = np.zeros((n_clusters, ny * nx), dtype=np.uint16)
    for cluster in range(n_clusters):
        idx = flat[labels == cluster]
        if idx.size:
            np.add.at(counts[cluster], idx, 1)

    max_counts = counts.max(axis=0).astype(float)
    dominant = counts.argmax(axis=0)
    occupied = max_counts > 0
    rgba = np.zeros((ny * nx, 4), dtype=float)
    rgb = np.asarray([to_rgb(color) for color in colors], dtype=float)
    rgba[occupied, :3] = rgb[dominant[occupied]]
    if occupied.any():
        reference = float(np.nanpercentile(max_counts[occupied], 98.5))
        reference = max(reference, 1.0)
        density = np.clip(np.log1p(max_counts) / np.log1p(reference), 0.0, 1.0)
        rgba[occupied, 3] = 0.26 + 0.62 * density[occupied]
    return rgba.reshape(ny, nx, 4), (xlim[0], xlim[1], ylim[0], ylim[1])


def _cluster_label_positions_v6(cluster_data: dict[str, Any], n_clusters: int) -> np.ndarray:
    cell_xy = np.asarray(cluster_data["cell_xy"], dtype=float)
    cell_cluster = np.asarray(cluster_data["cell_cluster"], dtype=int)
    mapped = np.asarray(cluster_data.get("mapped", np.ones(len(cell_cluster), dtype=bool)), dtype=bool)
    meta_xy = np.asarray(cluster_data["meta_xy"], dtype=float)
    meta_labels = np.asarray(cluster_data["labels"], dtype=int)
    weights = np.asarray(cluster_data.get("weights", np.ones(len(meta_labels))), dtype=float)

    output = np.full((n_clusters, 2), np.nan, dtype=float)
    finite = mapped & np.isfinite(cell_xy).all(axis=1)
    for cluster in range(n_clusters):
        selected = finite & (cell_cluster == cluster)
        if selected.any():
            output[cluster] = np.nanmedian(cell_xy[selected], axis=0)
            continue
        selected_meta = (meta_labels == cluster) & np.isfinite(meta_xy).all(axis=1)
        if selected_meta.any():
            output[cluster] = np.average(meta_xy[selected_meta], axis=0, weights=np.maximum(weights[selected_meta], 1.0))
    return output


def _draw_approved_spatial_clusters_v6(
    ax: plt.Axes,
    data: DatasetData,
    show_labels: bool = True,
    show_centroids: bool = True,
    subdued: bool = False,
) -> None:
    """Draw the approved raw-cell spatial cluster background.

    The previous candidate-graph renderer used a rasterized washed-out version of
    the spatial clusters plus repeated NODE_PALETTE colors. That made the spatial
    background look different from the accepted cluster map. Here we render the
    same raw-cell cluster colors directly, so the candidate graph and cluster map
    share the same visual language.
    """
    cluster_data = getattr(data, "cluster_data", None)
    if cluster_data is None:
        prepare_spatial_axis(ax, data)
        palette = category_colors(data)
        if len(data.raw_spatial_xy):
            draw_dense_cloud(ax, data.raw_spatial_xy, data.raw_spatial_meta_index, data.node_labels, palette, size=2.5, alpha=0.08, zorder=0)
        draw_cluster_blobs(ax, data.xy, data, palette, scale=1.1, alpha=0.20, zorder=1)
        draw_metacell_nodes(ax, data.xy, data, palette, scale=0.78, fill=True, alpha=0.92)
        return

    colors = _cluster_colors_v6(data)
    cell_xy = np.asarray(cluster_data["cell_xy"], dtype=float)
    cell_cluster = np.asarray(cluster_data["cell_cluster"], dtype=int)
    mapped = np.asarray(cluster_data.get("mapped", np.ones(len(cell_cluster), dtype=bool)), dtype=bool)
    meta_xy = np.asarray(cluster_data["meta_xy"], dtype=float)
    labels = np.asarray(cluster_data["labels"], dtype=int)

    xlim, ylim = _cluster_spatial_limits_v6(cell_xy)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color(LIGHT_BORDER)
        spine.set_linewidth(0.75)

    finite = np.isfinite(cell_xy).all(axis=1)
    unmapped = finite & ~mapped
    if unmapped.any():
        ax.scatter(
            cell_xy[unmapped, 0],
            cell_xy[unmapped, 1],
            s=0.30 if not subdued else 0.22,
            color="#D8D5D1",
            alpha=0.24 if not subdued else 0.14,
            linewidths=0,
            rasterized=True,
            zorder=0,
        )

    valid = finite & mapped & (cell_cluster >= 0) & (cell_cluster < len(colors))
    rng = np.random.default_rng(20260703)
    max_per_cluster = 24000 if not subdued else 12000
    point_size = 0.46 if not subdued else 0.34
    point_alpha = 0.86 if not subdued else 0.50
    for cluster in range(len(colors)):
        idx = np.flatnonzero(valid & (cell_cluster == cluster))
        if idx.size > max_per_cluster:
            idx = rng.choice(idx, size=max_per_cluster, replace=False)
        if idx.size == 0:
            continue
        ax.scatter(
            cell_xy[idx, 0],
            cell_xy[idx, 1],
            s=point_size,
            color=colors[cluster],
            alpha=point_alpha,
            linewidths=0,
            rasterized=True,
            zorder=1,
        )

    if show_centroids:
        weights = np.asarray(cluster_data.get("weights", np.ones(len(labels))), dtype=float)
        transformed = np.sqrt(np.maximum(weights, 1))
        sizes = 7.5 + 12.5 * (transformed - transformed.min()) / max(float(np.ptp(transformed)), 1e-9)
        ax.scatter(
            meta_xy[:, 0],
            meta_xy[:, 1],
            s=sizes,
            c="#202020" if subdued else [colors[int(label)] for label in labels],
            edgecolors="white",
            linewidths=0.36,
            alpha=0.70 if subdued else 0.92,
            zorder=5,
        )

    if show_labels:
        positions = _cluster_label_positions_v6(cluster_data, len(colors))
        for cluster, pos in enumerate(positions):
            if not np.isfinite(pos).all():
                continue
            ax.text(
                pos[0], pos[1], f"C{cluster + 1}",
                ha="center", va="center",
                fontsize=5.5,
                fontweight="bold",
                color=INK,
                bbox=dict(boxstyle="round,pad=0.10", facecolor="white", edgecolor=colors[cluster],
                          linewidth=0.65, alpha=0.90),
                zorder=8,
            )

    add_scale_bar(ax, data)

def _normalise_metacell_indices_v6(values: pd.Series | np.ndarray, meta_names: Sequence[str]) -> np.ndarray | None:
    series = pd.Series(values)
    n = len(meta_names)
    if series.empty:
        return None

    # 1) Exact metacell name mapping. This fixes the failure in v5.
    name_map = {str(name): i for i, name in enumerate(meta_names)}
    as_str = series.astype(str).str.strip()
    mapped = as_str.map(name_map)
    if mapped.notna().sum() >= max(5, int(0.20 * len(series))):
        out = mapped.fillna(-1).astype(int).to_numpy()
        return out

    # 2) Numeric or trailing-number ids: 0..79 / 1..80 / metacell_001 etc.
    if pd.api.types.is_numeric_dtype(series):
        numeric = pd.to_numeric(series, errors="coerce").to_numpy(float)
    else:
        extracted = as_str.str.extract(r"(-?\d+)(?!.*\d)")[0]
        numeric = pd.to_numeric(extracted, errors="coerce").to_numpy(float)
    if np.isnan(numeric).all():
        return None
    finite = np.isfinite(numeric)
    if not finite.any():
        return None
    values_finite = numeric[finite]
    indices = numeric.copy()
    if values_finite.min() >= 1 and values_finite.max() <= n:
        indices = indices - 1
    rounded = np.rint(indices).astype(int)
    valid = finite & (rounded >= 0) & (rounded < n)
    rounded[~valid] = -1
    if valid.sum() < max(5, int(0.20 * len(series))):
        return None
    return rounded


def _normalise_cluster_labels_v6(values: pd.Series | np.ndarray, n_clusters: int = 17) -> np.ndarray | None:
    series = pd.Series(values)
    if series.empty:
        return None
    if pd.api.types.is_numeric_dtype(series):
        numeric = pd.to_numeric(series, errors="coerce").to_numpy(float)
    else:
        cleaned = series.astype(str).str.strip().str.replace(r"^[Cc]", "", regex=True).str.replace(
            r"^cluster[_\s-]*", "", regex=True, case=False
        )
        numeric = pd.to_numeric(cleaned, errors="coerce").to_numpy(float)
    if np.isnan(numeric).all():
        return None
    finite = np.isfinite(numeric)
    labels = numeric.copy()
    finite_values = labels[finite]
    if finite_values.size == 0:
        return None
    if finite_values.min() >= 1 and finite_values.max() <= n_clusters:
        labels = labels - 1
    rounded = np.rint(labels).astype(int)
    valid = finite & (rounded >= 0) & (rounded < n_clusters)
    rounded[~valid] = -1
    if valid.sum() < 5:
        return None
    return rounded


def _select_umap_columns_v8(columns: Sequence[str]) -> tuple[str, str, str, int] | None:
    """Select the authoritative UMAP pair, preferring frozen A0 trajectory-aware columns."""
    lower = {str(col).lower(): str(col) for col in columns}
    candidates = [
        ("frozen_final_trajectory_umap_1", "frozen_final_trajectory_umap_2", "UMAP", 1000),
        ("final_trajectory_umap_1", "final_trajectory_umap_2", "UMAP", 980),
        ("trajectory_aware_umap_1", "trajectory_aware_umap_2", "UMAP", 960),
        ("trajectory_umap_1", "trajectory_umap_2", "UMAP", 940),
        ("frozen_umap_1", "frozen_umap_2", "UMAP", 920),
        ("final_umap_1", "final_umap_2", "UMAP", 900),
        ("umap_final_1", "umap_final_2", "UMAP", 880),
        ("umap_1", "umap_2", "UMAP", 500),
        ("x_umap_1", "x_umap_2", "UMAP", 480),
        ("umap1", "umap2", "UMAP", 460),
        ("pca_1", "pca_2", "PCA", 100),
    ]
    for left, right, label, priority in candidates:
        if left in lower and right in lower:
            return lower[left], lower[right], label, priority
    return None


def _embedding_selection_summary_path_v9(project_root: Path) -> Path:
    return project_root / "outputs" / "CB_figure_v7_8_1_FROZEN_trajectory_embedding_connected_rebuild" / "ALL7_EMBEDDING_SELECTION_SUMMARY.csv"


def _candidate_umap_files_v8(project_root: Path, dataset: str) -> list[Path]:
    """Find saved raw-cell UMAP tables, prioritizing the frozen final adapter."""
    adapter = project_root / "outputs" / "v7_8_1_frozen_A0_trajectory_aware_embedding"
    explicit = [
        adapter / "raw_cell_dense_embedding_bundle" / dataset / "raw_cell_dense_coordinates.csv.gz",
        adapter / "data" / "raw_cell_dense_embedding_bundle" / dataset / "raw_cell_dense_coordinates.csv.gz",
        adapter / dataset / "raw_cell_dense_coordinates.csv.gz",
        adapter / dataset / f"{dataset}_raw_cell_umap.csv.gz",
        project_root / "outputs" / "raw_cell_dense_embedding_bundle" / dataset / "raw_cell_dense_coordinates.csv.gz",
        project_root / "data" / "raw_cell_dense_embedding_bundle" / dataset / "raw_cell_dense_coordinates.csv.gz",
        project_root / "outputs" / "raw_cell_dense_embedding_bundle" / dataset / f"{dataset}_raw_cell_umap.csv.gz",
        project_root / "data" / "raw_cell_dense_embedding_bundle" / dataset / f"{dataset}_raw_cell_umap.csv.gz",
    ]
    candidates: list[Path] = [path for path in explicit if path.is_file()]

    # Search only likely visualization roots; avoid traversing the entire project data tree.
    search_roots = [
        adapter,
        project_root / "outputs" / "CB_figure",
        project_root / "outputs" / "all_datasets_graph_constrained_clusters_auto_k_detailed",
        project_root / "outputs",
    ]
    patterns = [
        f"*{dataset}*trajectory*umap*.csv*",
        f"*{dataset}*final*umap*.csv*",
        "*trajectory*umap*.csv*",
        "*final*umap*.csv*",
        "raw_cell_dense_coordinates.csv*",
        "*_raw_cell_umap.csv*",
    ]
    for root in search_roots:
        if not root.is_dir():
            continue
        for pattern in patterns:
            try:
                for path in root.rglob(pattern):
                    if path.is_file() and dataset.lower() in str(path).lower():
                        candidates.append(path)
            except OSError:
                continue

    dedup: dict[str, Path] = {}
    for path in candidates:
        try:
            key = str(path.resolve()).lower()
        except OSError:
            key = str(path).lower()
        dedup[key] = path
    return list(dedup.values())


def _score_umap_file_v8(path: Path, pair_priority: int) -> int:
    low = str(path).lower()
    score = int(pair_priority)
    if "v7_8_1_frozen_A0_trajectory_aware_embedding" in low:
        score += 700
    if "frozen" in low:
        score += 220
    if "trajectory" in low:
        score += 200
    if "final_embedding" in low or "final-embedding" in low:
        score += 180
    if "all_datasets_graph_constrained_clusters" in low:
        score += 160
    if "data\\raw_cell_dense_embedding_bundle" in low or "/data/raw_cell_dense_embedding_bundle" in low:
        score += 30
    return score


def _resolve_authoritative_umap_file_v8(project_root: Path, dataset: str) -> tuple[Path, tuple[str, str, str, int]] | None:
    scored: list[tuple[int, Path, tuple[str, str, str, int]]] = []
    for path in _candidate_umap_files_v8(project_root, dataset):
        try:
            header = pd.read_csv(path, nrows=3)
        except Exception:
            continue
        pair = _select_umap_columns_v8(header.columns)
        if pair is None:
            continue
        scored.append((_score_umap_file_v8(path, pair[3]), path, pair))
    if not scored:
        return None
    scored.sort(key=lambda item: (item[0], str(item[1])), reverse=True)
    best = scored[0]
    print(
        f"[UMAP_RESOLVE] {dataset}: selected={best[1]} | columns={best[2][0]},{best[2][1]} | score={best[0]}",
        flush=True,
    )
    if len(scored) > 1:
        print("[UMAP_RESOLVE] next candidates:", flush=True)
        for score, path, pair in scored[1:6]:
            print(f"  - score={score}: {path} [{pair[0]},{pair[1]}]", flush=True)
    return best[1], best[2]


def _first_existing_column_v10(frame: pd.DataFrame, candidates: Sequence[str]) -> str | None:
    lower = {str(col).strip().lower(): str(col) for col in frame.columns}
    for candidate in candidates:
        if candidate in frame.columns:
            return candidate
        hit = lower.get(candidate.lower())
        if hit is not None:
            return hit
    return None


def _mapping_version_score_v10(path: Path) -> int:
    low = str(path).lower()
    score = 0
    if "tme_v7_4_3_2" in low:
        score += 1000
    if "v7_8_1" in low:
        score += 900
    if "final" in low or "frozen" in low:
        score += 300
    if "legacy" in low or "reproduction_bundle" in low:
        score -= 250
    if "cluster_mapping" in low or "cluster_mappings" in low:
        score -= 500
    return score


def _candidate_formal_mapping_files_v10(project_root: Path, dataset: str) -> list[Path]:
    """Find raw-cell -> formal-node mappings for the exact 5k-node graph.

    The A0 display table may itself contain the compact 80-node display mapping.
    That column must not be used for tree-node coordinates. We therefore search
    separately for the formal mapping used by the frozen trajectory workflow.
    """
    explicit = [
        project_root / "outputs" / "tme_v7_4_3_2" / dataset / "cell_to_metacell_mapping.csv",
        project_root / "outputs" / "tme_v7_4_3" / dataset / "cell_to_metacell_mapping.csv",
        project_root / "outputs" / "tme_v7_4_3_2" / dataset / "cell_to_metacell.csv",
        project_root / "outputs" / "tme_v7_4_3" / dataset / "cell_to_metacell.csv",
    ]
    candidates = [path for path in explicit if path.is_file()]
    outputs = project_root / "outputs"
    if outputs.is_dir():
        for filename in ["cell_to_metacell_mapping.csv", "cell_to_metacell.csv"]:
            try:
                for path in outputs.rglob(filename):
                    if path.is_file() and path.parent.name.lower() == dataset.lower():
                        candidates.append(path)
            except OSError:
                pass
    dedup: dict[str, Path] = {}
    for path in candidates:
        try:
            key = str(path.resolve()).lower()
        except OSError:
            key = str(path).lower()
        dedup[key] = path
    return list(dedup.values())


def _read_mapping_candidate_v10(path: Path) -> tuple[pd.DataFrame, str, str] | None:
    try:
        frame = pd.read_csv(path)
    except Exception:
        return None
    cell_col = _first_existing_column_v10(
        frame,
        ["cell_name", "cell_id", "barcode", "obs_name", "cell", "cell_index"],
    )
    mc_col = _first_existing_column_v10(
        frame,
        ["metacell_id", "metacell", "metacell_name", "formal_metacell_id", "node_id", "cluster_id"],
    )
    if cell_col is None or mc_col is None:
        return None
    return frame, cell_col, mc_col


def _resolve_formal_mapping_v10(
    project_root: Path,
    dataset: str,
    raw_frame: pd.DataFrame,
    meta_names: Sequence[str],
) -> tuple[Path, pd.DataFrame, str, str, str]:
    raw_cell_col = _first_existing_column_v10(
        raw_frame,
        ["cell_name", "cell_id", "barcode", "obs_name", "cell", "cell_index"],
    )
    if raw_cell_col is None:
        raise KeyError(
            "The selected A0 raw-cell UMAP table has no detectable cell identifier "
            f"column. Columns={list(raw_frame.columns)}"
        )

    formal_names = {str(name).strip() for name in meta_names}
    raw_keys = set(raw_frame[raw_cell_col].astype(str).str.strip())
    scored: list[tuple[int, float, int, int, Path, pd.DataFrame, str, str]] = []

    for path in _candidate_formal_mapping_files_v10(project_root, dataset):
        loaded = _read_mapping_candidate_v10(path)
        if loaded is None:
            continue
        mapping, cell_col, mc_col = loaded
        mc_values = mapping[mc_col].astype(str).str.strip()
        formal_overlap = len(set(mc_values) & formal_names)
        if formal_overlap == 0:
            continue
        map_keys = set(mapping[cell_col].astype(str).str.strip())
        cell_overlap = len(raw_keys & map_keys)
        cell_fraction = cell_overlap / max(len(raw_keys), 1)
        scored.append(
            (
                formal_overlap,
                cell_fraction,
                _mapping_version_score_v10(path),
                len(mapping),
                path,
                mapping,
                cell_col,
                mc_col,
            )
        )

    if not scored:
        raise FileNotFoundError(
            f"No formal cell-to-metacell mapping overlaps the {len(meta_names)}-node "
            f"universe for {dataset}."
        )

    scored.sort(key=lambda item: (item[0], item[1], item[2], item[3]), reverse=True)
    print("[FORMAL_MAP] candidates ranked by formal-node and cell-ID overlap:", flush=True)
    for formal_overlap, cell_fraction, version_score, n_rows, path, _, _, _ in scored[:10]:
        print(
            f"  - formal_nodes={formal_overlap}/{len(meta_names)} | "
            f"cell_overlap={cell_fraction:.1%} | version_score={version_score} | "
            f"rows={n_rows}: {path}",
            flush=True,
        )

    formal_overlap, cell_fraction, _, _, path, mapping, cell_col, mc_col = scored[0]
    if formal_overlap < max(5, int(0.90 * len(meta_names))):
        raise RuntimeError(
            f"Best mapping {path} covers only {formal_overlap}/{len(meta_names)} formal nodes. "
            "Refusing to substitute the compact display mapping."
        )
    if cell_fraction < 0.95:
        raise RuntimeError(
            f"Best formal mapping {path} overlaps only {cell_fraction:.1%} of A0 raw-cell IDs."
        )
    print(
        f"[FORMAL_MAP] selected={path} | cell_column={cell_col} | "
        f"formal_node_column={mc_col}",
        flush=True,
    )
    return path, mapping, cell_col, mc_col, raw_cell_col


def _attach_formal_metacell_column_v10(
    project_root: Path,
    dataset: str,
    frame: pd.DataFrame,
    meta_names: Sequence[str],
) -> pd.DataFrame:
    """Attach the exact formal-node assignment as `formal_metacell_id`.

    Existing `metacell`/`metacell_id` columns in the A0 table may describe the
    80-node cluster-display representation. They are retained for provenance but
    are never used to position the 5,405-node frozen candidate graph.
    """
    path, mapping, map_cell_col, map_mc_col, raw_cell_col = _resolve_formal_mapping_v10(
        project_root, dataset, frame, meta_names
    )

    left = frame.copy()
    left["_formal_cell_key_v10"] = left[raw_cell_col].astype(str).str.strip()

    right = mapping[[map_cell_col, map_mc_col]].copy()
    right["_formal_cell_key_v10"] = right[map_cell_col].astype(str).str.strip()
    right["formal_metacell_id"] = right[map_mc_col].astype(str).str.strip()

    conflicts = (
        right.groupby("_formal_cell_key_v10", sort=False)["formal_metacell_id"]
        .nunique(dropna=False)
    )
    conflicting = conflicts[conflicts > 1]
    if len(conflicting):
        raise RuntimeError(
            f"Formal mapping {path} contains {len(conflicting)} cell IDs with conflicting node assignments."
        )

    right = right[["_formal_cell_key_v10", "formal_metacell_id"]].drop_duplicates(
        "_formal_cell_key_v10"
    )
    left = left.merge(right, on="_formal_cell_key_v10", how="left", validate="many_to_one")
    coverage = float(left["formal_metacell_id"].notna().mean())
    print(
        f"[FORMAL_MAP] A0 row coverage={coverage:.3%} using {path}",
        flush=True,
    )
    if coverage < 0.95:
        raise RuntimeError(
            f"Formal mapping coverage on A0 UMAP rows is only {coverage:.1%}; refusing mixed coordinates."
        )
    return left.drop(columns=["_formal_cell_key_v10"])

def _dense_projection_for_clusters_v6(
    project_root: Path,
    dataset: str,
    data: DatasetData,
    coords2d: np.ndarray,
) -> dict[str, Any]:
    cluster_data = getattr(data, "cluster_data", None)
    colors = _cluster_colors_v6(data)
    fallback_labels = None
    if cluster_data is not None:
        fallback_labels = np.asarray(cluster_data["labels"], dtype=int)

    resolved = _resolve_authoritative_umap_file_v8(project_root, dataset)
    if resolved is not None:
        path, (left, right, coord_label, _) = resolved
        try:
            frame = pd.read_csv(path)
            frame = _attach_formal_metacell_column_v10(project_root, dataset, frame, data.meta_names)
            coords = frame[[left, right]].apply(pd.to_numeric, errors="coerce").to_numpy(float)

            meta_index = None
            # The formal mapping added above is authoritative for tree-node coordinates.
            # Do not use the compact 80-node display metacell column from the A0 table.
            for metacell_col in ["formal_metacell_id", "formal_metacell", "formal_node_id"]:
                if metacell_col in frame.columns:
                    meta_index = _normalise_metacell_indices_v6(frame[metacell_col], data.meta_names)
                    if meta_index is not None:
                        break

            labels = None
            cluster_cols = [
                col for col in frame.columns
                if any(token in str(col).lower() for token in ["cluster", "label", "c1_c17", "assignment"])
            ]
            for col in cluster_cols:
                labels = _normalise_cluster_labels_v6(frame[col], len(colors))
                if labels is not None:
                    break
            if labels is None and meta_index is not None and fallback_labels is not None:
                labels = np.full(len(frame), -1, dtype=int)
                valid_meta = (meta_index >= 0) & (meta_index < len(fallback_labels))
                labels[valid_meta] = fallback_labels[meta_index[valid_meta]]
            if labels is None and cluster_data is not None and len(frame) == len(cluster_data["cell_cluster"]):
                labels = np.asarray(cluster_data["cell_cluster"], dtype=int)

            if labels is None:
                raise ValueError("No usable cluster labels could be assigned to the selected frozen UMAP")

            finite = np.isfinite(coords).all(axis=1) & (labels >= 0) & (labels < len(colors))
            if finite.sum() < 100:
                raise ValueError(f"Only {int(finite.sum())} valid raw-cell UMAP rows")

            # Never mix a second embedding into tree-node coordinates. Nodes without
            # raw-cell support remain NaN and their edges are skipped rather than
            # being drawn in a different coordinate system.
            meta_coords = np.full((len(data.meta_names), 2), np.nan, dtype=float)
            mapped_counts = np.zeros(len(data.meta_names), dtype=int)
            if meta_index is not None:
                for i in range(len(data.meta_names)):
                    mask = finite & (meta_index == i)
                    if mask.any():
                        meta_coords[i] = np.nanmedian(coords[mask], axis=0)
                        mapped_counts[i] = int(mask.sum())

            n_mapped = int(np.isfinite(meta_coords).all(axis=1).sum())
            print(
                f"[UMAP_META] {dataset}: mapped {n_mapped}/{len(meta_coords)} metacells into the selected frozen UMAP",
                flush=True,
            )
            if n_mapped == 0:
                raise ValueError("Selected UMAP has no recoverable raw-cell-to-metacell mapping")

            return {
                "coords": coords[finite],
                "labels": labels[finite].astype(int),
                "meta_coords": meta_coords,
                "meta_mapped_counts": mapped_counts,
                "label": coord_label,
                "note": "frozen A0 trajectory-aware UMAP",
                "source": str(path),
                "columns": f"{left},{right}",
            }
        except Exception as exc:
            print(f"[WARN] failed to use authoritative UMAP candidate {path}: {exc}", flush=True)

    raise RuntimeError(
        f"Could not recover the frozen A0 trajectory-aware UMAP for {dataset}. "
        "The script will not fall back to a different metacell embedding because that would change the displayed geometry."
    )

def _embedding_cluster_raster_v6(
    coords: np.ndarray,
    labels: np.ndarray,
    colors: list[str],
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    grid_size: int = 560,
) -> tuple[np.ndarray, tuple[float, float, float, float]]:
    from matplotlib.colors import to_rgb

    coords = np.asarray(coords, dtype=float)
    labels = np.asarray(labels, dtype=int)
    valid = np.isfinite(coords).all(axis=1) & (labels >= 0) & (labels < len(colors))
    if not valid.any():
        return np.zeros((10, 10, 4), dtype=float), (xlim[0], xlim[1], ylim[0], ylim[1])
    coords = coords[valid]
    labels = labels[valid]

    width = max(float(xlim[1] - xlim[0]), 1e-9)
    height = max(float(ylim[1] - ylim[0]), 1e-9)
    nx = int(grid_size)
    ny = max(240, int(round(grid_size * height / width)))

    rgb = np.asarray([to_rgb(c) for c in colors], dtype=float)
    density = np.zeros((ny, nx), dtype=float)
    color_sum = np.zeros((ny, nx, 3), dtype=float)

    for (x, y), cluster in zip(coords, labels):
        cx = int(round((x - xlim[0]) / width * (nx - 1)))
        cy = int(round((y - ylim[0]) / height * (ny - 1)))
        if cx < 0 or cx >= nx or cy < 0 or cy >= ny:
            continue
        sigma = 2.8 if len(coords) > 1000 else 7.0
        radius = int(max(7, round(3.0 * sigma)))
        x0, x1 = max(0, cx - radius), min(nx, cx + radius + 1)
        y0, y1 = max(0, cy - radius), min(ny, cy + radius + 1)
        xs = np.arange(x0, x1) - cx
        ys = np.arange(y0, y1) - cy
        xx, yy = np.meshgrid(xs, ys)
        kernel = np.exp(-(xx * xx + yy * yy) / (2.0 * sigma * sigma))
        density[y0:y1, x0:x1] += kernel
        color_sum[y0:y1, x0:x1] += kernel[..., None] * rgb[int(cluster)]

    rgba = np.zeros((ny, nx, 4), dtype=float)
    occupied = density > 1e-6
    if occupied.any():
        rgba[occupied, :3] = color_sum[occupied] / density[occupied, None]
        reference = max(float(np.percentile(density[occupied], 98.0)), 1e-6)
        alpha = np.clip((density / reference) ** 0.72, 0.0, 1.0)
        rgba[..., 3] = np.minimum(0.68, 0.68 * alpha)
    return rgba, (xlim[0], xlim[1], ylim[0], ylim[1])


def _draw_embedding_clusters_v6(
    ax: plt.Axes,
    projection: dict[str, Any],
    colors: list[str],
    show_points: bool = True,
    subdued: bool = False,
) -> None:
    coords = np.asarray(projection["coords"], dtype=float)
    labels = np.asarray(projection["labels"], dtype=int)
    valid = np.isfinite(coords).all(axis=1) & (labels >= 0) & (labels < len(colors))
    coords = coords[valid]
    labels = labels[valid]
    xlim, ylim = embedding_limits(coords)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color(LIGHT_BORDER)
        spine.set_linewidth(0.75)
    raster, extent = _embedding_cluster_raster_v6(coords, labels, colors, xlim, ylim)
    if subdued:
        raster = raster.copy()
        raster[..., 3] *= 0.60
    ax.imshow(raster, extent=extent, origin="lower", interpolation="bilinear", aspect="auto", zorder=0)
    if show_points:
        rng = np.random.default_rng(20260703)
        idx_all = []
        max_per_cluster = 6500 if not subdued else 2500
        for cluster in range(len(colors)):
            idx = np.flatnonzero(labels == cluster)
            if len(idx) > max_per_cluster:
                idx = rng.choice(idx, size=max_per_cluster, replace=False)
            idx_all.append(idx)
        idx_all = np.concatenate(idx_all) if idx_all else np.array([], dtype=int)
        if len(idx_all):
            ax.scatter(coords[idx_all, 0], coords[idx_all, 1], s=0.09, c=[colors[int(x)] for x in labels[idx_all]],
                       alpha=0.52 if not subdued else 0.25, linewidths=0, rasterized=True, zorder=1)


def _draw_metacell_clusters_v6(
    ax: plt.Axes,
    coords: np.ndarray,
    cluster_data: dict[str, Any],
    colors: list[str],
    scale: float = 1.0,
    alpha: float = 0.95,
    outline: str = "white",
    zorder: int = 5,
) -> None:
    labels = np.asarray(cluster_data["labels"], dtype=int)
    weights = np.asarray(cluster_data.get("weights", np.ones(len(labels))), dtype=float)
    w = np.sqrt(np.maximum(weights, 1.0))
    sizes = scale * (12.0 + 26.0 * (w - w.min()) / max(float(np.ptp(w)), 1e-9))
    ax.scatter(coords[:, 0], coords[:, 1], s=sizes, c=[colors[int(x)] for x in labels],
               edgecolors=outline, linewidths=0.42, alpha=alpha, zorder=zorder)


def _draw_root_trees_v6(
    ax: plt.Axes,
    coords: np.ndarray,
    root_trees: dict[int, pd.DataFrame],
    lw_scale: float = 1.0,
    alpha: float = 0.86,
) -> None:
    for root_pos, tree in sorted(root_trees.items()):
        if tree is None or tree.empty:
            continue
        color = root_color(int(root_pos))
        values = pd.to_numeric(tree.get("s_global", pd.Series(np.ones(len(tree)))), errors="coerce").fillna(0).to_numpy(float)
        if len(values):
            lo, hi = np.nanpercentile(values, [10, 95])
            norm = np.clip((values - lo) / max(hi - lo, 1e-9), 0, 1)
        else:
            norm = np.ones(len(tree))
        for t, row in zip(norm, tree.itertuples(index=False)):
            i, j = int(row.source_index), int(row.target_index)
            xy = coords[[i, j]]
            ax.plot(xy[:, 0], xy[:, 1], color=color, lw=lw_scale * (0.95 + 0.95 * t),
                    alpha=alpha, solid_capstyle="round", zorder=7)



def _tree_edge_key_from_row_v11(row: Any) -> tuple[int, int]:
    i, j = int(row.source_index), int(row.target_index)
    return (i, j) if i <= j else (j, i)


def _decompose_root_trees_v11(root_trees: dict[int, pd.DataFrame]) -> tuple[pd.DataFrame, dict[int, pd.DataFrame]]:
    """Split root trees into shared backbone and root-specific unique edges."""
    from collections import Counter

    counter: Counter[tuple[int, int]] = Counter()
    representative: dict[tuple[int, int], pd.Series] = {}
    columns: list[str] | None = None

    for _, frame in sorted(root_trees.items()):
        if frame is None or frame.empty:
            continue
        if columns is None:
            columns = list(frame.columns)
        local_seen = set()
        for row in frame.itertuples(index=False):
            key = _tree_edge_key_from_row_v11(row)
            if key in local_seen:
                continue
            local_seen.add(key)
            counter[key] += 1
            if key not in representative:
                representative[key] = pd.Series(row._asdict())

    if columns is None:
        columns = ["source_index", "target_index", "s_global"]

    shared_keys = {key for key, count in counter.items() if count >= 2}
    shared_rows = [representative[key] for key in shared_keys if key in representative]
    shared_df = pd.DataFrame(shared_rows).reindex(columns=columns, fill_value=np.nan) if shared_rows else pd.DataFrame(columns=columns)

    unique_by_root: dict[int, pd.DataFrame] = {}
    for root_pos, frame in sorted(root_trees.items()):
        if frame is None or frame.empty:
            unique_by_root[root_pos] = pd.DataFrame(columns=columns)
            continue
        keep = [(_tree_edge_key_from_row_v11(row) not in shared_keys) for row in frame.itertuples(index=False)]
        unique_by_root[root_pos] = frame.loc[np.asarray(keep, dtype=bool)].copy().reindex(columns=columns, fill_value=np.nan)

    return shared_df, unique_by_root


def _draw_edge_frame_v11(
    ax: plt.Axes,
    coords: np.ndarray,
    frame: pd.DataFrame,
    color: str,
    lw_base: float,
    lw_gain: float,
    alpha: float,
    zorder: int,
) -> None:
    if frame is None or frame.empty:
        return
    style = edge_style_values(frame)
    if len(style) == 0:
        style = np.ones(len(frame), dtype=float)
    for t, row in zip(style, frame.itertuples(index=False)):
        i, j = int(row.source_index), int(row.target_index)
        if i < 0 or j < 0 or i >= len(coords) or j >= len(coords):
            continue
        xy = coords[[i, j]]
        ax.plot(
            xy[:, 0], xy[:, 1],
            color=color,
            lw=lw_base + lw_gain * float(t),
            alpha=alpha,
            solid_capstyle="round",
            zorder=zorder,
        )


def _draw_tree_nodes_v11(
    ax: plt.Axes,
    coords: np.ndarray,
    frames: list[pd.DataFrame],
    facecolor: str,
    edgecolor: str,
    size: float,
    alpha: float,
    zorder: int,
) -> None:
    idx: set[int] = set()
    for frame in frames:
        if frame is None or frame.empty:
            continue
        idx.update(pd.to_numeric(frame["source_index"], errors="coerce").dropna().astype(int).tolist())
        idx.update(pd.to_numeric(frame["target_index"], errors="coerce").dropna().astype(int).tolist())
    arr = np.array(sorted(i for i in idx if 0 <= i < len(coords)), dtype=int)
    if len(arr) == 0:
        return
    ax.scatter(
        coords[arr, 0], coords[arr, 1],
        s=size,
        c=facecolor,
        edgecolors=edgecolor,
        linewidths=0.38,
        alpha=alpha,
        zorder=zorder,
    )


def _draw_decomposed_root_trees_v11(
    ax: plt.Axes,
    coords: np.ndarray,
    root_trees: dict[int, pd.DataFrame],
) -> None:
    shared_df, unique_by_root = _decompose_root_trees_v11(root_trees)

    # Shared backbone: neutral, behind root-specific branches.
    _draw_edge_frame_v11(ax, coords, shared_df, color="#6F7A84", lw_base=1.20, lw_gain=0.42, alpha=0.70, zorder=6)
    _draw_tree_nodes_v11(ax, coords, [shared_df], facecolor="white", edgecolor="#8D98A3", size=14.0, alpha=0.76, zorder=6)

    # Root-specific branches.
    for root_pos, frame in sorted(unique_by_root.items()):
        if frame is None or frame.empty:
            continue
        color = root_color(int(root_pos))
        _draw_edge_frame_v11(ax, coords, frame, color=color, lw_base=1.48, lw_gain=0.58, alpha=0.84, zorder=8)
        _draw_tree_nodes_v11(ax, coords, [frame], facecolor=color, edgecolor="white", size=12.0, alpha=0.76, zorder=8)


def _add_tree_decomposition_legend_v11(ax: plt.Axes, data: DatasetData, loc: str = "upper right") -> None:
    handles = [
        Line2D(
            [0], [0],
            color="#6F7A84",
            lw=1.8,
            marker="o",
            markerfacecolor="white",
            markeredgecolor="#8D98A3",
            markeredgewidth=0.6,
            markersize=4.4,
            label="Shared backbone",
        )
    ]
    for root_pos in sorted(data.root_node_names):
        color = root_color(int(root_pos))
        handles.append(
            Line2D(
                [0], [0],
                color=color,
                lw=2.0,
                marker="*",
                markerfacecolor=color,
                markeredgecolor="black",
                markeredgewidth=0.6,
                markersize=8.0,
                label=f"Root-specific trajectory R{root_pos}",
            )
        )
    ax.legend(
        handles=handles,
        loc=loc,
        frameon=True,
        framealpha=0.96,
        facecolor="white",
        edgecolor=LIGHT_BORDER,
        borderpad=0.35,
        fontsize=6.8,
    )



def _embedding_limits_for_root_panel_v15(
    background_coords: np.ndarray,
    meta_coords: np.ndarray,
    edge_frames: list[pd.DataFrame] | None = None,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Robust UMAP limits using the same cluster projection as the cluster figure."""
    background = np.asarray(background_coords, dtype=float)
    background = background[np.isfinite(background).all(axis=1)]
    if len(background) == 0:
        background = np.asarray(meta_coords, dtype=float)
        background = background[np.isfinite(background).all(axis=1)]
    if len(background) == 0:
        return (-1.0, 1.0), (-1.0, 1.0)

    low = np.nanpercentile(background, 2.0, axis=0)
    high = np.nanpercentile(background, 98.0, axis=0)

    if edge_frames is not None and len(meta_coords):
        idx = set()
        for frame in edge_frames:
            if frame is None or frame.empty:
                continue
            idx.update(pd.to_numeric(frame["source_index"], errors="coerce").dropna().astype(int).tolist())
            idx.update(pd.to_numeric(frame["target_index"], errors="coerce").dropna().astype(int).tolist())
        idx = np.array(sorted(i for i in idx if 0 <= i < len(meta_coords)), dtype=int)
        if len(idx):
            tree_xy = np.asarray(meta_coords[idx], dtype=float)
            tree_xy = tree_xy[np.isfinite(tree_xy).all(axis=1)]
            if len(tree_xy):
                low = np.minimum(low, np.nanpercentile(tree_xy, 1.0, axis=0))
                high = np.maximum(high, np.nanpercentile(tree_xy, 99.0, axis=0))

    span = np.maximum(high - low, 1e-6)
    low -= 0.10 * span
    high += 0.10 * span
    return (float(low[0]), float(high[0])), (float(low[1]), float(high[1]))


def _edge_key_v15(row: Any) -> tuple[int, int]:
    i, j = int(row.source_index), int(row.target_index)
    return (i, j) if i <= j else (j, i)


def _decompose_tree_edges_v15(root_trees: dict[int, pd.DataFrame]) -> tuple[pd.DataFrame, dict[int, pd.DataFrame]]:
    """Return shared backbone edges and root-unique edges.

    Shared edges are undirected edges appearing in at least two root-specific
    trees. Unique edges are the current root tree edges not shared with any
    other root tree.
    """
    from collections import Counter

    edge_count: Counter[tuple[int, int]] = Counter()
    representative: dict[tuple[int, int], pd.Series] = {}
    columns: list[str] | None = None

    for _, frame in sorted(root_trees.items()):
        if frame is None or frame.empty:
            continue
        if columns is None:
            columns = list(frame.columns)
        local_seen = set()
        for row in frame.itertuples(index=False):
            key = _edge_key_v15(row)
            if key in local_seen:
                continue
            local_seen.add(key)
            edge_count[key] += 1
            if key not in representative:
                representative[key] = pd.Series(row._asdict())

    if columns is None:
        columns = ["source_index", "target_index", "s_global"]

    shared_keys = {key for key, count in edge_count.items() if count >= 2}
    shared_rows = [representative[key] for key in sorted(shared_keys) if key in representative]
    shared_df = pd.DataFrame(shared_rows).reindex(columns=columns, fill_value=np.nan) if shared_rows else pd.DataFrame(columns=columns)

    unique_by_root: dict[int, pd.DataFrame] = {}
    for root_pos, frame in sorted(root_trees.items()):
        if frame is None or frame.empty:
            unique_by_root[int(root_pos)] = pd.DataFrame(columns=columns)
            continue
        keep = [(_edge_key_v15(row) not in shared_keys) for row in frame.itertuples(index=False)]
        unique_by_root[int(root_pos)] = frame.loc[np.asarray(keep, dtype=bool)].copy().reindex(columns=columns, fill_value=np.nan)

    return shared_df, unique_by_root


def _prune_edges_v15(
    frame: pd.DataFrame,
    max_edges: int,
    score_quantile: float,
) -> pd.DataFrame:
    """Prune tree edges by score and maximum count.

    This is intentionally a display-time selection, not recomputing the algorithm.
    When score_quantile=0 and max_edges=0, the full trajectory is kept.
    """
    if frame is None or frame.empty:
        return pd.DataFrame(columns=list(frame.columns) if frame is not None else ["source_index", "target_index", "s_global"])
    out = frame.copy()
    if "s_global" in out.columns:
        scores = pd.to_numeric(out["s_global"], errors="coerce").fillna(0.0)
        if len(out) > 3:
            cutoff = float(np.nanquantile(scores.to_numpy(float), score_quantile))
            out = out.loc[scores >= cutoff].copy()
        if out.empty:
            out = frame.copy()
        out = out.assign(_score=pd.to_numeric(out.get("s_global", 0.0), errors="coerce").fillna(0.0))
        out = out.sort_values("_score", ascending=False).drop(columns=["_score"])
    if max_edges > 0 and len(out) > max_edges:
        out = out.head(max_edges).copy()
    return out


def _tree_node_indices_v15(frames: list[pd.DataFrame], n_nodes: int) -> np.ndarray:
    idx = set()
    for frame in frames:
        if frame is None or frame.empty:
            continue
        idx.update(pd.to_numeric(frame["source_index"], errors="coerce").dropna().astype(int).tolist())
        idx.update(pd.to_numeric(frame["target_index"], errors="coerce").dropna().astype(int).tolist())
    return np.array(sorted(i for i in idx if 0 <= i < n_nodes), dtype=int)


def _embedding_density_raster_v8(
    coords: np.ndarray,
    labels: np.ndarray,
    n_clusters: int,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    grid_size: int = 700,
) -> tuple[np.ndarray, tuple[float, float, float, float]]:
    from matplotlib.colors import to_rgb

    coords = np.asarray(coords, dtype=float)
    labels = np.asarray(labels, dtype=int)
    valid = np.isfinite(coords).all(axis=1) & (labels >= 0) & (labels < n_clusters)
    coords = coords[valid]
    labels = labels[valid]
    width = max(float(xlim[1] - xlim[0]), 1e-9)
    height = max(float(ylim[1] - ylim[0]), 1e-9)
    nx = int(grid_size)
    ny = max(260, int(round(grid_size * height / width)))
    counts = np.zeros((n_clusters, ny, nx), dtype=np.float32)
    ix = np.clip(((coords[:, 0] - xlim[0]) / width * (nx - 1)).astype(int), 0, nx - 1)
    iy = np.clip(((coords[:, 1] - ylim[0]) / height * (ny - 1)).astype(int), 0, ny - 1)
    np.add.at(counts, (labels, iy, ix), 1.0)
    for cluster in range(n_clusters):
        counts[cluster] = gaussian_filter(counts[cluster], sigma=2.2)
    total = counts.sum(axis=0)
    dominant = np.argmax(counts, axis=0)
    rgb = np.asarray([to_rgb(color) for color in _approved_cluster_palette_v15(n_clusters)], dtype=float)
    rgba = np.zeros((ny, nx, 4), dtype=float)
    occupied = total > 1e-5
    rgba[occupied, :3] = rgb[dominant[occupied]]
    if occupied.any():
        ref = max(float(np.percentile(total[occupied], 98.5)), 1e-6)
        rgba[..., 3] = np.clip((total / ref) ** 0.62, 0.0, 0.20)
    return rgba, (xlim[0], xlim[1], ylim[0], ylim[1])


def _draw_embedding_point_background_v15(
    ax: plt.Axes,
    projection: dict[str, Any],
    colors: list[str],
    max_per_cluster: int = 9000,
    point_size: float = 0.10,
    alpha: float = 0.10,
) -> None:
    """Draw exactly the accepted cluster-panel UMAP grammar."""
    coords = np.asarray(projection["coords"], dtype=float)
    labels = np.asarray(projection["labels"], dtype=int)
    valid = np.isfinite(coords).all(axis=1) & (labels >= 0) & (labels < len(colors))
    coords = coords[valid]
    labels = labels[valid]

    xlim, ylim = embedding_limits(coords)
    density, extent = _embedding_density_raster_v8(coords, labels, len(colors), xlim, ylim)
    ax.imshow(density, extent=extent, origin="lower", interpolation="bilinear", aspect="auto", zorder=0)

    rng = np.random.default_rng(20260703)
    selected_parts: list[np.ndarray] = []
    for cluster in range(len(colors)):
        idx = np.flatnonzero(labels == cluster)
        if idx.size > max_per_cluster:
            idx = rng.choice(idx, size=max_per_cluster, replace=False)
        selected_parts.append(idx)
    selected = np.concatenate(selected_parts) if selected_parts else np.array([], dtype=int)
    if selected.size:
        for cluster in range(len(colors)):
            idx = selected[labels[selected] == cluster]
            if idx.size == 0:
                continue
            ax.scatter(
                coords[idx, 0], coords[idx, 1],
                s=point_size,
                c=colors[cluster],
                alpha=alpha,
                linewidths=0,
                rasterized=True,
                zorder=2,
            )

    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("auto")
    ax.set_facecolor("white")
    for spine in ax.spines.values():
        spine.set_color(LIGHT_BORDER)
        spine.set_linewidth(0.75)

def _draw_edge_frame_v15(
    ax: plt.Axes,
    coords: np.ndarray,
    frame: pd.DataFrame,
    color: str,
    lw_base: float,
    lw_gain: float,
    alpha: float,
    zorder: int,
) -> None:
    if frame is None or frame.empty:
        return
    style = edge_style_values(frame)
    if len(style) == 0:
        style = np.ones(len(frame), dtype=float)

    for t, row in zip(style, frame.itertuples(index=False)):
        i, j = int(row.source_index), int(row.target_index)
        if i < 0 or j < 0 or i >= len(coords) or j >= len(coords):
            continue
        xy = coords[[i, j]]
        if not np.isfinite(xy).all():
            continue
        ax.plot(
            xy[:, 0], xy[:, 1],
            color=color,
            lw=lw_base + lw_gain * float(t),
            alpha=alpha,
            solid_capstyle="round",
            zorder=zorder,
        )


def _draw_pruned_root_tree_v15(
    ax: plt.Axes,
    coords: np.ndarray,
    shared_edges: pd.DataFrame,
    unique_edges: pd.DataFrame,
    root_pos: int,
    max_shared_edges: int,
    max_unique_edges: int,
    prune_quantile: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Draw the complete frozen A0 backbone trajectory.

    No edge pruning is performed here because the input is already
    the selected formal backbone tree, not the candidate subgraph.
    """

    full_shared = (
        shared_edges.copy()
        if shared_edges is not None
        else pd.DataFrame()
    )

    full_unique = (
        unique_edges.copy()
        if unique_edges is not None
        else pd.DataFrame()
    )

    # Shared A0 backbone
    _draw_edge_frame_v15(
        ax,
        coords,
        full_shared,
        color="#929AA3",
        lw_base=0.75,
        lw_gain=0.20,
        alpha=0.48,
        zorder=5,
    )

    # Root-specific A0 trajectory
    _draw_edge_frame_v15(
        ax,
        coords,
        full_unique,
        color=root_color(int(root_pos)),
        lw_base=1.35,
        lw_gain=0.35,
        alpha=0.92,
        zorder=8,
    )

    return full_shared, full_unique


def _draw_single_root_legend_v15(ax: plt.Axes, root_pos: int, loc: str = "upper right") -> None:
    color = root_color(int(root_pos))
    handles = [
        Line2D(
            [0], [0],
            color="#929AA3",
            lw=1.3,
            marker="o",
            markerfacecolor="white",
            markeredgecolor="#9EA7B0",
            markeredgewidth=0.5,
            markersize=4.0,
            label="Shared backbone",
        ),
        Line2D(
            [0], [0],
            color=color,
            lw=2.0,
            marker="*",
            markerfacecolor=color,
            markeredgecolor="black",
            markeredgewidth=0.6,
            markersize=8.2,
            label=f"Root-specific trajectory R{root_pos}",
        ),
        Line2D(
            [0], [0],
            color="#ADB5BD",
            lw=0,
            marker="*",
            markerfacecolor="white",
            markeredgecolor="#98A2AB",
            markeredgewidth=0.7,
            markersize=6.8,
            label="Other roots",
        ),
    ]
    ax.legend(
        handles=handles,
        loc=loc,
        frameon=True,
        framealpha=0.96,
        facecolor="white",
        edgecolor=LIGHT_BORDER,
        borderpad=0.35,
        fontsize=6.6,
    )


def _draw_root_umap_panel_v15(
    ax: plt.Axes,
    data: DatasetData,
    projection: dict[str, Any],
    meta_embed: np.ndarray,
    cluster_data: dict[str, Any] | None,
    colors: list[str],
    root_pos: int,
    shared_edges: pd.DataFrame,
    unique_edges: pd.DataFrame,
    panel_letter: str,
    projection_label: str,
    max_shared_edges: int,
    max_unique_edges: int,
    prune_quantile: float,
    show_legend: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Draw one root panel using the full embedding extent, not a local zoom."""
    _draw_embedding_point_background_v15(
        ax,
        projection,
        colors,
        max_per_cluster=9000,
        point_size=0.10,
        alpha=0.10,
    )

    # Keep metacell context very faint so the full UMAP manifold remains readable.
    if cluster_data is not None:
        _draw_metacell_clusters_v6(
            ax,
            meta_embed,
            cluster_data,
            colors,
            scale=0.18,
            alpha=0.025,
            outline="#F7F8FA",
            zorder=4,
        )

    pruned_shared, pruned_unique = _draw_pruned_root_tree_v15(
        ax=ax,
        coords=meta_embed,
        shared_edges=shared_edges,
        unique_edges=unique_edges,
        root_pos=int(root_pos),
        max_shared_edges=max_shared_edges,
        max_unique_edges=max_unique_edges,
        prune_quantile=prune_quantile,
    )

    # Match the accepted cluster panel exactly: limits come only from raw-cell
    # frozen UMAP coordinates; tree nodes are overlays and cannot change geometry.
    background_coords = np.asarray(projection["coords"], dtype=float)
    xlim, ylim = embedding_limits(background_coords)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("auto")

    draw_root_stars(ax, data, meta_embed, focus_root_pos=int(root_pos), show_other_roots=True)

    ax.set_xlabel(f"{projection_label} 1", fontsize=7.0)
    ax.set_ylabel(f"{projection_label} 2", fontsize=7.0)
    ax.set_title(
        f"{panel_letter}  {projection_label} trajectory (R{root_pos})",
        loc="left",
        pad=7,
    )
    if show_legend:
        _draw_single_root_legend_v15(ax, int(root_pos), loc="upper right")
    return pruned_shared, pruned_unique


def _save_single_root_panel_v15(
    outdir: Path,
    data: DatasetData,
    projection: dict[str, Any],
    meta_embed: np.ndarray,
    cluster_data: dict[str, Any] | None,
    colors: list[str],
    root_pos: int,
    shared_edges: pd.DataFrame,
    unique_edges: pd.DataFrame,
    projection_label: str,
    dpi: int,
    max_shared_edges: int,
    max_unique_edges: int,
    prune_quantile: float,
) -> None:
    fig = plt.figure(figsize=(5.3, 4.7), facecolor="white")
    ax = fig.add_subplot(1, 1, 1)
    _draw_root_umap_panel_v15(
        ax=ax,
        data=data,
        projection=projection,
        meta_embed=meta_embed,
        cluster_data=cluster_data,
        colors=colors,
        root_pos=int(root_pos),
        shared_edges=shared_edges,
        unique_edges=unique_edges,
        panel_letter="",
        projection_label=projection_label,
        max_shared_edges=max_shared_edges,
        max_unique_edges=max_unique_edges,
        prune_quantile=prune_quantile,
        show_legend=True,
    )
    ax.set_title(f"{data.display_name}: full root-specific UMAP tree (R{root_pos})", loc="left", pad=7)
    stem = outdir / f"root_R{root_pos}_pruned_umap_tree_v15"
    fig.savefig(stem.with_suffix(".png"), dpi=dpi, bbox_inches="tight", facecolor="white")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _make_overview_layout_v15(n_roots: int) -> tuple[plt.Figure, list[plt.Axes], list[plt.Axes]]:
    """Candidate-graph overview layout.

    For the common three-root case, use a 2x2 panel layout:
      A | B
      C | D
    so each root-specific UMAP panel can show the full embedding instead of a
    cramped narrow-column version. For larger root counts, keep a spatial panel
    on the left and a 2-column grid of root panels on the right.
    """
    n_roots = int(max(n_roots, 1))

    if n_roots == 3:
        fig = plt.figure(figsize=(15.8, 13.2), facecolor="white")
        grid = fig.add_gridspec(
            2, 2,
            left=0.045,
            right=0.985,
            top=0.93,
            bottom=0.075,
            wspace=0.18,
            hspace=0.18,
        )
        ax_a = fig.add_subplot(grid[0, 0])
        ax_b = fig.add_subplot(grid[0, 1])
        ax_c = fig.add_subplot(grid[1, 0])
        ax_d = fig.add_subplot(grid[1, 1])
        return fig, [ax_a], [ax_b, ax_c, ax_d]

    if n_roots <= 2:
        fig = plt.figure(figsize=(15.2, 8.6), facecolor="white")
        outer = fig.add_gridspec(
            1, 2,
            width_ratios=[1.18, 1.00],
            left=0.04,
            right=0.985,
            top=0.92,
            bottom=0.08,
            wspace=0.10,
        )
        ax_a = fig.add_subplot(outer[0, 0])
        sub = outer[0, 1].subgridspec(n_roots, 1, hspace=0.18)
        root_axes = [fig.add_subplot(sub[i, 0]) for i in range(n_roots)]
        return fig, [ax_a], root_axes

    n_cols = 2
    n_rows = int(np.ceil(n_roots / n_cols))
    fig = plt.figure(figsize=(16.0, 4.2 + 3.4 * n_rows), facecolor="white")
    outer = fig.add_gridspec(
        1, 2,
        width_ratios=[1.15, 1.05],
        left=0.04,
        right=0.985,
        top=0.93,
        bottom=0.075,
        wspace=0.10,
    )
    ax_a = fig.add_subplot(outer[0, 0])
    sub = outer[0, 1].subgridspec(n_rows, n_cols, hspace=0.18, wspace=0.16)
    root_axes = [fig.add_subplot(sub[i // n_cols, i % n_cols]) for i in range(n_roots)]
    return fig, [ax_a], root_axes

def make_overview_figure(
    outdir: Path,
    data: DatasetData,
    coords2d: np.ndarray,
    coord_label: str,
    display_edges: pd.DataFrame,
    root_trees: dict[int, pd.DataFrame],
    metrics: dict[str, Any],
    dpi: int,
) -> None:
    """v15 overview.

    A keeps the accepted spatial candidate graph. B/C/... reuse the same
    cluster UMAP projection and draw pruned shared backbone + current-root unique
    branch, so root differences are visible instead of plotting two nearly
    identical full trees.
    """
    cluster_data = getattr(data, "cluster_data", None)
    colors = _cluster_colors_v6(data)

    projection = _dense_projection_for_clusters_v6(outdir.parents[3], data.name, data, coords2d)
    if not (outdir.parents[3] / "outputs").exists():
        projection = _dense_projection_for_clusters_v6(Path.cwd(), data.name, data, coords2d)

    meta_embed = np.asarray(projection["meta_coords"], dtype=float)
    projection_label = str(projection.get("label", coord_label))
    note = str(projection.get("note", ""))

    root_positions = sorted(set(data.root_node_names.keys()) | set(root_trees.keys()))
    if not root_positions:
        root_positions = sorted(root_trees.keys())

    shared_edges, unique_by_root = _decompose_tree_edges_v15(root_trees)

    tree_nodes = _tree_node_indices_v15(list(root_trees.values()), len(meta_embed))
    if len(tree_nodes):
        mapped_tree = np.isfinite(meta_embed[tree_nodes]).all(axis=1)
        coverage = float(mapped_tree.mean())
        print(
            f"[UMAP_TREE_AUDIT] {data.name}: {int(mapped_tree.sum())}/{len(tree_nodes)} "
            f"tree nodes mapped to frozen UMAP ({coverage:.1%})",
            flush=True,
        )
        if coverage < 0.98:
            missing = tree_nodes[~mapped_tree][:20].tolist()
            raise RuntimeError(
                f"Only {coverage:.1%} of trajectory nodes map to the frozen UMAP; "
                f"first missing internal indices={missing}. Refusing to mix coordinate systems."
            )

    # CLI-backed defaults. Older parser objects will not have these attributes,
    # so getattr keeps the script backward-compatible.
    max_shared_edges = int(getattr(make_overview_figure, "_max_shared_edges", 14))
    max_unique_edges = int(getattr(make_overview_figure, "_max_unique_edges", 24))
    prune_quantile = float(getattr(make_overview_figure, "_prune_quantile", 0.45))

    fig, a_axes, root_axes = _make_overview_layout_v15(len(root_positions))
    ax_a = a_axes[0]

    # A: accepted spatial candidate graph.
    _draw_approved_spatial_clusters_v6(ax_a, data, show_labels=False, show_centroids=False, subdued=False)
    if cluster_data is not None:
        spatial_coords = np.asarray(cluster_data["meta_xy"], dtype=float)
    else:
        spatial_coords = data.xy
    # --------------------------------------------------------
    # Spatial panel:
    # show WHERE the frozen A0 trajectory states occur,
    # but do not draw state-space edges as spatial chords.
    # --------------------------------------------------------

    def _trajectory_nodes_from_edges(_frame):
        if _frame is None or _frame.empty:
            return np.array([], dtype=int)

        _nodes = np.unique(
            np.concatenate(
                [
                    pd.to_numeric(
                        _frame["source_index"],
                        errors="coerce",
                    ).dropna().astype(int).to_numpy(),
                    pd.to_numeric(
                        _frame["target_index"],
                        errors="coerce",
                    ).dropna().astype(int).to_numpy(),
                ]
            )
        )

        return _nodes[
            (_nodes >= 0)
            & (_nodes < len(spatial_coords))
        ]

    # Shared A0 trajectory states
    _shared_nodes = _trajectory_nodes_from_edges(shared_edges)

    if len(_shared_nodes):
        ax_a.scatter(
            spatial_coords[_shared_nodes, 0],
            spatial_coords[_shared_nodes, 1],
            s=5.0,
            c="#7F878F",
            alpha=0.42,
            linewidths=0,
            zorder=6,
            label="Shared trajectory states",
            rasterized=True,
        )

    # Root-specific A0 trajectory states
    for _rp in root_positions:
        _frame = unique_by_root.get(
            int(_rp),
            pd.DataFrame(),
        )

        _nodes = _trajectory_nodes_from_edges(_frame)

        if not len(_nodes):
            continue

        ax_a.scatter(
            spatial_coords[_nodes, 0],
            spatial_coords[_nodes, 1],
            s=7.0,
            c=root_color(int(_rp)),
            alpha=0.62,
            linewidths=0,
            zorder=7,
            label=f"R{int(_rp)} trajectory states",
            rasterized=True,
        )

    draw_root_stars(
        ax_a,
        data,
        data.xy,
        focus_root_pos=None,
        show_other_roots=False,
    )

    ax_a.legend(
        loc="upper left",
        fontsize=6.4,
        frameon=True,
        framealpha=0.92,
        markerscale=1.5,
        handletextpad=0.45,
        borderpad=0.35,
    )
    ax_a.set_title("a  Spatial distribution of A0 trajectory states", loc="left", pad=7)

    summary_rows = []
    panel_letters = "bcdefghijklmnopqrstuvwxyz"
    for k, root_pos in enumerate(root_positions):
        ax = root_axes[k]
        unique_edges = unique_by_root.get(int(root_pos), pd.DataFrame())
        pruned_shared, pruned_unique = _draw_root_umap_panel_v15(
            ax=ax,
            data=data,
            projection=projection,
            meta_embed=meta_embed,
            cluster_data=cluster_data,
            colors=colors,
            root_pos=int(root_pos),
            shared_edges=shared_edges,
            unique_edges=unique_edges,
            panel_letter=panel_letters[k],
            projection_label=projection_label,
            max_shared_edges=max_shared_edges,
            max_unique_edges=max_unique_edges,
            prune_quantile=prune_quantile,
            show_legend=True,
        )
        _save_single_root_panel_v15(
            outdir=outdir,
            data=data,
            projection=projection,
            meta_embed=meta_embed,
            cluster_data=cluster_data,
            colors=colors,
            root_pos=int(root_pos),
            shared_edges=shared_edges,
            unique_edges=unique_edges,
            projection_label=projection_label,
            dpi=dpi,
            max_shared_edges=max_shared_edges,
            max_unique_edges=max_unique_edges,
            prune_quantile=prune_quantile,
        )
        summary_rows.append(
            {
                "root_pos": int(root_pos),
                "full_unique_edges": int(len(unique_edges)),
                "pruned_unique_edges": int(len(pruned_unique)),
                "shared_edges_total": int(len(shared_edges)),
                "pruned_shared_edges": int(len(pruned_shared)),
            }
        )

    if summary_rows:
        pd.DataFrame(summary_rows).to_csv(outdir / "root_panel_pruning_summary_v15.csv", index=False, encoding="utf-8-sig")

    outdir.mkdir(parents=True, exist_ok=True)
    stems = [
        outdir / "candidate_graph_overview",
        outdir / "candidate_graph_overview_pruned_root_panels_v15",
        outdir / f"{data.name}_candidate_graph_overview_v15",
    ]
    for stem in stems:
        fig.savefig(stem.with_suffix(".png"), dpi=dpi, bbox_inches="tight", facecolor="white")
        fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Reworked publication-style candidate graph visualization")
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--final-root", type=Path, default=None, help="Deprecated in this NicheForest adapter; current paths are resolved from --project-root")
    parser.add_argument("--datasets", default="all7", help="Comma-separated datasets, or all7/main6")
    parser.add_argument("--selection-mode", choices=["top_configs", "manual"], default="top_configs")
    parser.add_argument("--preferred-method", choices=["umap", "pca"], default="umap")
    parser.add_argument("--method", choices=["umap", "pca"], default="umap")
    parser.add_argument("--dim", type=int, default=8)
    parser.add_argument("--metacell-knn", type=int, default=9)
    parser.add_argument("--display-graph-mode", choices=["mutual_knn", "top_quantile", "top_n"], default="mutual_knn")
    parser.add_argument("--display-mutual-k", type=int, default=3)
    parser.add_argument("--top-edge-quantile", type=float, default=0.25)
    parser.add_argument("--max-display-edges", type=int, default=120)
    parser.add_argument("--max-background-points", type=int, default=70000)
    parser.add_argument("--max-raw-spatial-points", type=int, default=75000)
    parser.add_argument("--max-raw-embed-points", type=int, default=65000)
    parser.add_argument("--out-root", type=Path, default=Path("outputs/CB_figure/candidate_graph_publish_style_v15"))
    parser.add_argument("--random-state", type=int, default=20260704)
    parser.add_argument("--cluster-n-clusters", default="auto", help="Use auto to match the auto-k cluster figure, or pass an integer such as 14.")
    parser.add_argument("--cluster-min-clusters", type=int, default=14)
    parser.add_argument("--cluster-max-clusters", type=int, default=35)
    parser.add_argument("--max-shared-edges", type=int, default=0, help="Max shared-backbone edges per root UMAP panel; 0 means keep all.")
    parser.add_argument("--max-unique-edges", type=int, default=0, help="Max root-unique edges per root UMAP panel; 0 means keep all.")
    parser.add_argument("--prune-edge-quantile", type=float, default=0.0, help="Score quantile used for visual edge pruning; 0 keeps the full trajectory.")
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument(
        "--candidate-root-edges-per-root",
        type=int,
        default=2000,
        help="Root-supported candidate edges retained per root for visualization; 0 means all.",
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    set_style()

    project_root = args.project_root.resolve()
    root = project_root
    if args.final_root is not None:
        print("[WARN] --final-root is ignored by the current NicheForest path adapter", flush=True)
    datasets = parse_datasets(args.datasets)
    print("[RUN] NicheForest candidate graph figures (A0 formal-mapping v10)", flush=True)
    print(f"[RUN] project_root={project_root}", flush=True)
    print(f"[RUN] io_root={root}", flush=True)
    print(f"[RUN] datasets: {', '.join(datasets)}", flush=True)
    print(f"[RUN] selection_mode={args.selection_mode}", flush=True)
    print(f"[RUN] display_graph_mode={args.display_graph_mode}", flush=True)

    failures: list[tuple[str, str, str]] = []
    for dataset in datasets:
        try:
            run_one(root, dataset, args)
        except Exception as exc:
            traceback.print_exc()
            failures.append((dataset, exc.__class__.__name__, str(exc)))
    if failures:
        print("\n[FAILURES]", flush=True)
        for item in failures:
            print(item, flush=True)
        return 1
    print("\n[DONE] all requested datasets completed", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
