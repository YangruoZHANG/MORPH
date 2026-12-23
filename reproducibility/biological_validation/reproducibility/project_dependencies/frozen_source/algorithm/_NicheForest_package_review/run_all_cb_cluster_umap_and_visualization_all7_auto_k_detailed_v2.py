#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""Run raw-cell UMAP + final 3-panel cluster visualization for all CB datasets.

One-command pipeline
--------------------
This script does two things for each requested dataset. By default it runs GSE plus the six main datasets:

1. Builds / updates a dense raw-cell plotting table with spatial coordinates,
   annotations, raw-cell-to-metacell mapping, and raw-cell UMAP coordinates.
2. Draws the final three-panel cluster visualization:
      A. Spatial projection of graph-constrained clusters
      B. 2-D raw-cell expression-space UMAP projection
      C. Post-hoc cell-type composition heatmap

The clustering itself is NOT changed.  The script reuses the same graph-constrained
super-metacell clustering recipe used by the existing CB clustering scripts:
raw cells -> saved 80 metacells -> root-0 final tree constrained Ward clustering
-> data-driven C1..Ck clusters -> projected back to raw cells. The default auto-k mode is tuned for publication-detail visualization rather than the coarsest high-silhouette partition.

Typical run
-----------
Run from the BASE_CASCAT project root:

    python algorithms/run_all_cb_cluster_umap_and_visualization.py --project-root D:\桌面\BASE_CASCAT

To run only the six non-pooled datasets:

    python algorithms/run_all_cb_cluster_umap_and_visualization.py --project-root D:\桌面\BASE_CASCAT --datasets main6

Resume / rerun behavior
-----------------------
- If a dense table already has umap_1/umap_2, UMAP is skipped unless --force-umap is set.
- If the final figure already exists, it is overwritten so style changes propagate.
- If a dataset fails, the script continues by default and records the failure in the manifest.

Dependencies
------------
anndata numpy pandas scipy scikit-learn umap-learn matplotlib
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import shutil
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import anndata as ad
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp
from matplotlib.colors import ListedColormap, to_rgb
from scipy.ndimage import gaussian_filter
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

# -----------------------------
# Project-level configuration
# -----------------------------

MAIN_DATASETS = [
    "GSE193460",
    "GSE245582",
    "xenium_breast",
    "xenium_lung",
    "xenium_melanoma",
    "xenium_pancreatic",
]

ALL_DATASETS = [
    "GSE",
    *MAIN_DATASETS,
]

DISPLAY_NAMES = {
    "GSE": "Pooled GSE",
    "GSE193460": "GSE193460",
    "GSE245582": "GSE245582",
    "xenium_breast": "Xenium breast",
    "xenium_lung": "Xenium lung",
    "xenium_melanoma": "Xenium melanoma",
    "xenium_pancreatic": "Xenium pancreatic",
}

# Prefer the same paths used by the previous construction/cluster scripts; also
# allow direct data/*.h5ad fallbacks because the current project has those files.
SOURCE_CELL_PATHS = {
    "GSE": [
        Path("outputs/raw_cell_dense_embedding_bundle/GSE/raw_cells.h5ad"),
        Path("data/GSE.h5ad"),
    ],
    "GSE193460": [
        Path("outputs/raw_cell_dense_embedding_bundle/GSE193460/raw_cells.h5ad"),
        Path("data/GSE193460(1).h5ad"),
    ],
    "GSE245582": [
        Path("outputs/raw_cell_dense_embedding_bundle/GSE245582/raw_cells.h5ad"),
        Path("data/GSE245582.h5ad"),
    ],
    "xenium_breast": [
        Path("outputs/raw_cell_dense_embedding_bundle/xenium_breast/raw_cells.h5ad"),
        Path("data/xenium_breast.h5ad"),
        Path("algorithms/spatial_cell_annotator/output_breast_merge/annotated_data.h5ad"),
    ],
    "xenium_lung": [
        Path("outputs/raw_cell_dense_embedding_bundle/xenium_lung/raw_cells.h5ad"),
        Path("data/xenium_lung.h5ad"),
        Path("algorithms/spatial_cell_annotator/output_lung_merge/annotated_data.h5ad"),
    ],
    "xenium_melanoma": [
        Path("outputs/raw_cell_dense_embedding_bundle/xenium_melanoma/raw_cells.h5ad"),
        Path("data/xenium_melanoma.h5ad"),
        Path("algorithms/spatial_cell_annotator/output_melanoma_merge/annotated_data.h5ad"),
    ],
    "xenium_pancreatic": [
        Path("outputs/raw_cell_dense_embedding_bundle/xenium_pancreatic/raw_cells.h5ad"),
        Path("data/xenium_pancreatic.h5ad"),
        Path("algorithms/spatial_cell_annotator/output_pancreatic_merge/annotated_data.h5ad"),
    ],
}

ANNOTATION_COLUMNS = (
    "cell_type",
    "cell_type_coarse",
    "cell_type_fine",
    "dominant_cell_type",
    "annotation",
    "predicted_cell_type",
    "domain",
    "sample",
    "timepoint",
    "slice",
    "batch",
    "model",
    "perturbation",
)

# Base palette carried over from the approved breast figure; extended dynamically when k > 17.
CLUSTER_COLORS = [
    "#4477AA",  # C1
    "#EE6677",  # C2
    "#228833",  # C3
    "#CC3311",  # C4
    "#AA3377",  # C5
    "#66CCEE",  # C6
    "#EE7733",  # C7
    "#0077BB",  # C8
    "#BBBB22",  # C9
    "#33BBEE",  # C10
    "#EE3377",  # C11
    "#009988",  # C12
    "#997700",  # C13
    "#CC6677",  # C14
    "#882255",  # C15
    "#44AA99",  # C16
    "#DDCC77",  # C17
]

def get_cluster_colors(n_clusters: int) -> list[str]:
    """Return a palette of length n_clusters.

    The first 17 colors preserve the approved breast figure. Extra colors are
    drawn from stable matplotlib categorical palettes, so the script no longer
    assumes that every dataset must have exactly C1-C17.
    """
    n_clusters = int(n_clusters)
    if n_clusters <= len(CLUSTER_COLORS):
        return CLUSTER_COLORS[:n_clusters]

    colors = list(CLUSTER_COLORS)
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
        index = len(colors) - len(CLUSTER_COLORS)
        rgba = hsv((index * 0.61803398875) % 1.0)
        color = "#{:02x}{:02x}{:02x}".format(
            *[int(round(channel * 255)) for channel in rgba[:3]]
        )
        if color.lower() not in seen:
            colors.append(color)
            seen.add(color.lower())
    return colors[:n_clusters]


def parse_cluster_count_spec(spec: Any, dataset: str) -> int | None:
    """Parse --n-clusters.

    Accepted values:
      - auto / adaptive / data / none: choose k by a data-driven sweep.
      - 12: use the same fixed k for all datasets.
      - GSE:12,xenium_breast:24: dataset-specific k.
    """
    if spec is None:
        return None
    text = str(spec).strip()
    if text.lower() in {"", "auto", "adaptive", "data", "none", "null"}:
        return None

    if ":" in text:
        result: dict[str, int | None] = {}
        for part in text.split(","):
            part = part.strip()
            if not part:
                continue
            if ":" not in part:
                raise ValueError(
                    "--n-clusters map must use dataset:k entries, e.g. "
                    "GSE:14,xenium_breast:22"
                )
            key, value = part.split(":", 1)
            value = value.strip()
            result[key.strip()] = None if value.lower() in {"auto", "adaptive", "data"} else int(value)
        if dataset in result:
            return result[dataset]
        if "default" in result:
            return result["default"]
        return None

    return int(text)


def candidate_cluster_range(n_metacells: int, min_clusters: int, max_clusters: int) -> list[int]:
    lower = max(2, int(min_clusters))
    upper = min(int(max_clusters), max(2, int(n_metacells) - 1))
    if lower > upper:
        lower = min(upper, max(2, upper))
    return list(range(lower, upper + 1))


def matrix_for_cluster_scoring(expression: Any, random_state: int, n_components: int = 20) -> np.ndarray:
    """Compact metacell feature matrix for scoring candidate k values."""
    if sp.issparse(expression):
        matrix = expression.astype(np.float32).tocsr()
        n_components = min(n_components, max(2, matrix.shape[0] - 1), max(2, matrix.shape[1] - 1))
        reduced = TruncatedSVD(n_components=n_components, random_state=random_state).fit_transform(matrix)
    else:
        matrix = np.asarray(expression, dtype=np.float32)
        n_components = min(n_components, max(2, matrix.shape[0] - 1), max(2, matrix.shape[1] - 1))
        reduced = PCA(n_components=n_components, svd_solver="randomized", random_state=random_state).fit_transform(matrix)
    return StandardScaler(with_mean=True, with_std=True).fit_transform(np.asarray(reduced, dtype=np.float32))


def cluster_withinss(features: np.ndarray, labels: np.ndarray) -> float:
    total = 0.0
    labels = np.asarray(labels, dtype=int)
    for cluster in np.unique(labels):
        selected = features[labels == cluster]
        if len(selected) == 0:
            continue
        center = selected.mean(axis=0, keepdims=True)
        total += float(np.sum((selected - center) ** 2))
    return total


def score_candidate_clustering(features: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    labels = np.asarray(labels, dtype=int)
    _, counts = np.unique(labels, return_counts=True)
    n_clusters = len(counts)
    n = len(labels)
    if n_clusters <= 1 or n_clusters >= n:
        silhouette = -1.0
    else:
        try:
            silhouette = float(silhouette_score(features, labels, metric="euclidean"))
        except Exception:
            silhouette = -1.0
    proportions = counts / max(float(counts.sum()), 1.0)
    entropy = float(-(proportions * np.log(proportions + 1e-12)).sum() / max(np.log(n_clusters), 1e-12))
    singleton_fraction = float(np.mean(counts <= 1))
    tiny_fraction = float(np.mean(counts <= 2))
    withinss = cluster_withinss(features, labels)
    return {
        "k": float(n_clusters),
        "silhouette": silhouette,
        "entropy": entropy,
        "singleton_fraction": singleton_fraction,
        "tiny_fraction": tiny_fraction,
        "withinss": withinss,
    }


def auto_select_n_clusters(
    case: Any,
    meta_xy: np.ndarray,
    weights: np.ndarray,
    latent: Any,
    min_clusters: int,
    max_clusters: int,
    random_state: int,
) -> tuple[int, np.ndarray, pd.DataFrame]:
    """Select k by sweeping candidate graph-constrained clusterings.

    The underlying clustering recipe is still graph-constrained super-metacell
    clustering. Only k is no longer hard-coded.
    """
    n_metacells = int(case.meta.n_obs)
    grid = candidate_cluster_range(n_metacells, min_clusters, max_clusters)
    if not grid:
        raise ValueError(f"No valid cluster-count candidates for n_metacells={n_metacells}")

    features = matrix_for_cluster_scoring(case.expression, random_state=random_state)
    total_ss = max(cluster_withinss(features, np.zeros(n_metacells, dtype=int)), 1e-9)

    rows: list[dict[str, float]] = []
    label_cache: dict[int, np.ndarray] = {}
    for k in grid:
        raw = latent.graph_constrained_supernodes(case, root_pos=0, n_supernodes=int(k))
        labels = spatially_order_labels(raw, meta_xy, weights, latent)
        label_cache[int(k)] = labels
        row = score_candidate_clustering(features, labels)
        row["k"] = float(k)
        row["explained_ss"] = float(1.0 - row["withinss"] / total_ss)
        rows.append(row)

    frame = pd.DataFrame(rows).sort_values("k").reset_index(drop=True)
    within = frame["withinss"].to_numpy(float)
    gains = np.r_[np.nan, within[:-1] - within[1:]]
    if np.isfinite(gains[1:]).any() and np.nanmax(gains[1:]) > 0:
        gain_norm = np.nan_to_num(gains / np.nanmax(gains[1:]), nan=0.0)
    else:
        gain_norm = np.zeros_like(gains)
    frame["elbow_gain"] = gain_norm

    silhouette_norm = np.clip((frame["silhouette"].to_numpy(float) + 1.0) / 2.0, 0.0, 1.0)
    balance = frame["entropy"].to_numpy(float)
    size_ok = 1.0 - 0.65 * frame["singleton_fraction"].to_numpy(float) - 0.35 * frame["tiny_fraction"].to_numpy(float)
    size_ok = np.clip(size_ok, 0.0, 1.0)
    elbow = frame["elbow_gain"].to_numpy(float)

    # Publication figures should not collapse the data into very coarse
    # partitions. The first auto-k version over-weighted silhouette and therefore
    # often selected k=9-11. Here we keep the same graph-constrained clustering
    # recipe, but add an explicit granularity term and a higher default lower
    # bound, so auto-k can vary by dataset without being biased toward overly few
    # clusters.
    k_values = frame["k"].to_numpy(float)
    k_span = max(max_clusters - min_clusters, 1)
    granularity = np.clip((k_values - min_clusters) / k_span, 0.0, 1.0)
    frame["granularity"] = granularity

    frame["auto_score"] = (
        0.32 * silhouette_norm
        + 0.18 * balance
        + 0.24 * size_ok
        + 0.08 * elbow
        + 0.18 * granularity
    )

    # Avoid choosing a high-k solution that is mostly singletons, but otherwise
    # favor the more detailed solution when scores are close. This is closer to
    # the intended CB figure use case: interpretable visual resolution rather
    # than the coarsest high-silhouette partition.
    eligible = frame[
        (frame["singleton_fraction"] <= 0.18)
        & (frame["tiny_fraction"] <= 0.38)
    ].copy()
    if eligible.empty:
        eligible = frame.copy()
    best = eligible.sort_values(["auto_score", "k", "silhouette", "entropy"], ascending=False).iloc[0]
    selected_k = int(best["k"])
    selected_labels = label_cache[selected_k]
    return selected_k, selected_labels, frame


COARSE_CLASS_ORDER = [
    "Tumor / epithelial",
    "T / NK cell",
    "B / plasma cell",
    "Myeloid",
    "Neutrophil / granulocyte",
    "Stem / progenitor",
    "Neural / glial",
    "Stromal / endothelial",
    "Mixed / other",
]

BACKGROUND = "#EEF1F3"
LIGHT_BORDER = "#CFCFCF"
INK = "#25272B"
MUTED = "#6E7378"


@dataclass
class DatasetRunResult:
    dataset: str
    status: str
    dense_table: str = ""
    umap_file: str = ""
    figure_png: str = ""
    figure_pdf: str = ""
    message: str = ""


# -----------------------------
# General IO helpers
# -----------------------------

def resolve_existing(root: Path, candidates: list[Path]) -> Path:
    checked = []
    for candidate in candidates:
        path = candidate if candidate.is_absolute() else root / candidate
        checked.append(path)
        if path.is_file():
            return path
    raise FileNotFoundError("None of the candidate files exists:\n" + "\n".join(f"  - {p}" for p in checked))


def resolve_raw_h5ad(root: Path, dataset: str) -> Path:
    return resolve_existing(root, SOURCE_CELL_PATHS[dataset])


FINAL_ROOT_OVERRIDE: Path | None = None


def score_final_root_candidate(candidate: Path, datasets: list[str]) -> int:
    score = 0
    for dataset in datasets:
        if (candidate / "metacell_inputs" / f"{dataset}_metacell.h5ad").is_file():
            score += 2
        if (candidate / "metacells" / dataset / "cell_to_metacell.csv").is_file():
            score += 2
        if (candidate / "trees_v6_cmi_e" / f"{dataset}_metacell").is_dir():
            score += 3
        if (candidate / "trees" / f"{dataset}_metacell").is_dir():
            score += 3
    return score


def resolve_final_root(project_root: Path, requested: Path | None, datasets: list[str]) -> Path:
    """Resolve the upstream tree-output directory.

    The original script was hard-coded to outputs/final_all7_metacell_trees_20260628.
    After changing the tree-building pipeline or renaming outputs, that hard-code
    causes a manifest-only failure.  This resolver allows --final-root and also
    auto-detects the best final_*metacell_trees* directory under outputs/.
    """
    if requested is not None:
        path = requested if requested.is_absolute() else project_root / requested
        return path.resolve()

    default = project_root / "outputs" / "final_all7_metacell_trees_20260628"
    candidates = []
    outputs = project_root / "outputs"
    if outputs.is_dir():
        for pattern in ["final*_metacell_trees*", "*metacell_trees*", "*multiroot_tree*"]:
            candidates.extend([p for p in outputs.glob(pattern) if p.is_dir()])
    if default.is_dir():
        candidates.append(default)

    # de-duplicate while keeping Path identity stable
    unique: list[Path] = []
    seen = set()
    for candidate in candidates:
        key = str(candidate.resolve()).lower()
        if key not in seen:
            unique.append(candidate.resolve())
            seen.add(key)

    scored = [(score_final_root_candidate(candidate, datasets), candidate) for candidate in unique]
    scored = [item for item in scored if item[0] > 0]
    if scored:
        scored.sort(key=lambda item: (item[0], item[1].stat().st_mtime), reverse=True)
        return scored[0][1]

    return default.resolve()


def final_root(root: Path) -> Path:
    global FINAL_ROOT_OVERRIDE
    if FINAL_ROOT_OVERRIDE is not None:
        return FINAL_ROOT_OVERRIDE
    return root / "outputs" / "final_all7_metacell_trees_20260628"


def metacell_input_path(root: Path, dataset: str) -> Path:
    return final_root(root) / "metacell_inputs" / f"{dataset}_metacell.h5ad"


def mapping_csv_path(root: Path, dataset: str) -> Path:
    return final_root(root) / "metacells" / dataset / "cell_to_metacell.csv"


def tree_run_dir(root: Path, dataset: str) -> Path:
    # Primary final run used by the previous construction figures.
    primary = final_root(root) / "trees_v6_cmi_e" / f"{dataset}_metacell"
    if primary.is_dir():
        return primary
    # Fallback for older outputs.
    fallback = final_root(root) / "trees" / f"{dataset}_metacell"
    if fallback.is_dir():
        return fallback
    raise FileNotFoundError(f"No final tree run directory found for {dataset}: {primary} / {fallback}")


def dense_dataset_dir(root: Path, dense_root: Path, dataset: str) -> Path:
    base = dense_root if dense_root.is_absolute() else root / dense_root
    return base / dataset


def dense_table_path(root: Path, dense_root: Path, dataset: str) -> Path:
    return dense_dataset_dir(root, dense_root, dataset) / "raw_cell_dense_coordinates.csv.gz"


def raw_umap_path(root: Path, dense_root: Path, dataset: str) -> Path:
    return dense_dataset_dir(root, dense_root, dataset) / f"{dataset}_raw_cell_umap.csv.gz"


def setup_project_imports(root: Path) -> Any:
    algorithms = root / "algorithms"
    if str(algorithms) not in sys.path:
        sys.path.insert(0, str(algorithms))
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return importlib.import_module("make_spatial_latent_case_series")


# -----------------------------
# Dense table + raw-cell UMAP
# -----------------------------

def add_coordinates(frame: pd.DataFrame, key: str, values: np.ndarray) -> None:
    array = np.asarray(values)
    if array.ndim != 2 or array.shape[1] < 2:
        return
    if key == "spatial":
        names = ("spatial_1", "spatial_2")
    elif key == "X_umap":
        names = ("umap_1", "umap_2")
    elif key == "X_pca":
        names = tuple(f"pca_{index + 1}" for index in range(min(10, array.shape[1])))
    else:
        return
    for index, name in enumerate(names):
        if index < array.shape[1]:
            frame[name] = array[:, index]


def build_dense_table(
    root: Path,
    dense_root: Path,
    dataset: str,
    force: bool = False,
) -> Path:
    output = dense_table_path(root, dense_root, dataset)
    if output.is_file() and not force:
        return output

    raw_path = resolve_raw_h5ad(root, dataset)
    mapping_path = mapping_csv_path(root, dataset)
    if not mapping_path.is_file():
        raise FileNotFoundError(mapping_path)

    output.parent.mkdir(parents=True, exist_ok=True)

    print(f"[DENSE:{dataset}] raw={raw_path}", flush=True)
    raw = ad.read_h5ad(raw_path, backed="r")
    try:
        frame = pd.DataFrame({"cell_id": raw.obs_names.astype(str)})
        available_obsm = list(raw.obsm.keys())
        for key in ("spatial", "X_umap", "X_pca"):
            if key in raw.obsm:
                add_coordinates(frame, key, raw.obsm[key])
        for column in ANNOTATION_COLUMNS:
            if column in raw.obs:
                frame[column] = raw.obs[column].astype(str).to_numpy()
    finally:
        raw.file.close()

    mapping = pd.read_csv(mapping_path, usecols=lambda col: col in {"cell_id", "metacell"})
    if "cell_id" not in mapping.columns or "metacell" not in mapping.columns:
        raise ValueError(f"{mapping_path} must contain cell_id and metacell columns")
    mapping["cell_id"] = mapping["cell_id"].astype(str)
    frame = frame.merge(mapping, how="left", on="cell_id", validate="one_to_one")

    print(f"[DENSE:{dataset}] write {output}", flush=True)
    frame.to_csv(
        output,
        index=False,
        encoding="utf-8",
        compression={"method": "gzip", "compresslevel": 4, "mtime": 0},
    )
    return output


def as_float_matrix(x) -> sp.spmatrix | np.ndarray:
    if sp.issparse(x):
        return x.astype(np.float32).tocsr()
    return np.asarray(x, dtype=np.float32)


def normalize_log1p(x: sp.spmatrix | np.ndarray, target_sum: float = 1e4) -> sp.spmatrix | np.ndarray:
    if sp.issparse(x):
        x = x.tocsr(copy=True).astype(np.float32)
        sums = np.asarray(x.sum(axis=1)).ravel().astype(np.float32)
        factors = np.divide(target_sum, sums, out=np.zeros_like(sums), where=sums > 0)
        x = x.multiply(factors[:, None]).tocsr()
        x.data = np.log1p(x.data)
        return x

    x = np.asarray(x, dtype=np.float32)
    sums = x.sum(axis=1).astype(np.float32)
    factors = np.divide(target_sum, sums, out=np.zeros_like(sums), where=sums > 0)
    x = x * factors[:, None]
    np.log1p(x, out=x)
    return x


def sparse_mean_var(x: sp.spmatrix) -> tuple[np.ndarray, np.ndarray]:
    mean = np.asarray(x.mean(axis=0)).ravel()
    mean_sq = np.asarray(x.multiply(x).mean(axis=0)).ravel()
    var = mean_sq - mean * mean
    var[var < 0] = 0
    return mean, var


def select_variable_features(x: sp.spmatrix | np.ndarray, n_top_features: int) -> sp.spmatrix | np.ndarray:
    n_features = x.shape[1]
    if n_top_features <= 0 or n_top_features >= n_features:
        return x
    if sp.issparse(x):
        _, var = sparse_mean_var(x)
    else:
        var = np.nanvar(x, axis=0)
    selected = np.sort(np.argsort(var)[::-1][:n_top_features])
    return x[:, selected]


def compute_pcs(x: sp.spmatrix | np.ndarray, n_pcs: int, random_state: int) -> np.ndarray:
    n_pcs = int(min(n_pcs, max(2, x.shape[1] - 1), max(2, x.shape[0] - 1)))
    if sp.issparse(x):
        model = TruncatedSVD(n_components=n_pcs, random_state=random_state)
        pcs = model.fit_transform(x)
    else:
        model = PCA(n_components=n_pcs, svd_solver="randomized", random_state=random_state)
        pcs = model.fit_transform(np.asarray(x, dtype=np.float32))
    pcs = StandardScaler(with_mean=True, with_std=True).fit_transform(np.asarray(pcs, dtype=np.float32))
    return pcs.astype(np.float32)


def compute_umap_all_cells(
    pcs: np.ndarray,
    fit_cells: int,
    n_neighbors: int,
    min_dist: float,
    random_state: int,
    transform_chunk_size: int,
    dataset: str,
) -> np.ndarray:
    # Import lazily: pynndescent/Numba may be slow on its first Windows import.
    # CLI help and --skip-umap should not pay that startup cost.
    try:
        import umap
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "Missing dependency: umap-learn. Install it with:\n"
            "    pip install umap-learn\n"
        ) from exc

    n_cells = pcs.shape[0]
    rng = np.random.default_rng(random_state)
    if fit_cells <= 0 or fit_cells >= n_cells:
        fit_index = np.arange(n_cells)
    else:
        fit_index = np.sort(rng.choice(n_cells, size=fit_cells, replace=False))

    reducer = umap.UMAP(
        n_components=2,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        metric="euclidean",
        random_state=random_state,
        low_memory=True,
        verbose=True,
    )

    print(f"[UMAP:{dataset}] fitting on {len(fit_index):,} / {n_cells:,} cells", flush=True)
    fit_embedding = reducer.fit_transform(pcs[fit_index])

    if len(fit_index) == n_cells:
        return np.asarray(fit_embedding, dtype=np.float32)

    print(f"[UMAP:{dataset}] transforming all cells", flush=True)
    chunks: list[np.ndarray] = []
    for start in range(0, n_cells, transform_chunk_size):
        end = min(start + transform_chunk_size, n_cells)
        print(f"[UMAP:{dataset}] transform {start:,}:{end:,}", flush=True)
        chunks.append(reducer.transform(pcs[start:end]).astype(np.float32))
    return np.vstack(chunks).astype(np.float32)


def dense_table_has_umap(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        frame = pd.read_csv(path, nrows=5)
    except Exception:
        return False
    return {"umap_1", "umap_2"}.issubset(frame.columns)


def merge_umap_into_dense(dense_path: Path, umap_path: Path) -> None:
    print(f"[UMAP] merge {umap_path} -> {dense_path}", flush=True)
    dense = pd.read_csv(dense_path)
    coords = pd.read_csv(umap_path)
    if "cell_id" not in dense or "cell_id" not in coords:
        raise ValueError("dense and UMAP tables must both have cell_id")
    dense["cell_id"] = dense["cell_id"].astype(str)
    coords["cell_id"] = coords["cell_id"].astype(str)
    coords = coords[["cell_id", "umap_1", "umap_2"]].drop_duplicates("cell_id")
    dense = dense.drop(columns=[col for col in ["umap_1", "umap_2"] if col in dense.columns])
    dense = dense.merge(coords, on="cell_id", how="left", validate="one_to_one")
    missing = int(dense["umap_1"].isna().sum())
    if missing:
        raise RuntimeError(f"{missing} cells did not receive UMAP coordinates while merging {umap_path}")
    dense.to_csv(
        dense_path,
        index=False,
        encoding="utf-8",
        compression={"method": "gzip", "compresslevel": 4, "mtime": 0},
    )


def ensure_raw_cell_umap(
    root: Path,
    dense_root: Path,
    dataset: str,
    n_top_features: int,
    n_pcs: int,
    fit_cells: int,
    n_neighbors: int,
    min_dist: float,
    random_state: int,
    transform_chunk_size: int,
    force_umap: bool,
    skip_umap: bool,
) -> tuple[Path, Path | None]:
    dense_path = build_dense_table(root, dense_root, dataset, force=False)
    out_umap = raw_umap_path(root, dense_root, dataset)

    if not force_umap and dense_table_has_umap(dense_path):
        print(f"[UMAP:{dataset}] dense table already has umap_1/umap_2; skip", flush=True)
        return dense_path, out_umap if out_umap.is_file() else None

    if skip_umap:
        print(f"[UMAP:{dataset}] --skip-umap set and dense table lacks UMAP", flush=True)
        return dense_path, None

    if out_umap.is_file() and not force_umap:
        merge_umap_into_dense(dense_path, out_umap)
        return dense_path, out_umap

    raw_path = resolve_raw_h5ad(root, dataset)
    print(f"[UMAP:{dataset}] raw={raw_path}", flush=True)
    adata = ad.read_h5ad(raw_path)
    try:
        cell_ids = adata.obs_names.astype(str).to_numpy()
        print(f"[UMAP:{dataset}] cells={adata.n_obs:,}, features={adata.n_vars:,}", flush=True)
        x = as_float_matrix(adata.X)
        print(f"[UMAP:{dataset}] normalize_total + log1p", flush=True)
        x = normalize_log1p(x)
        print(f"[UMAP:{dataset}] select top {n_top_features:,} variable features", flush=True)
        x = select_variable_features(x, n_top_features)
        print(f"[UMAP:{dataset}] PCA/SVD n_pcs={n_pcs}", flush=True)
        pcs = compute_pcs(x, n_pcs, random_state)
        embedding = compute_umap_all_cells(
            pcs=pcs,
            fit_cells=fit_cells,
            n_neighbors=n_neighbors,
            min_dist=min_dist,
            random_state=random_state,
            transform_chunk_size=transform_chunk_size,
            dataset=dataset,
        )
    finally:
        del adata

    out_umap.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(
        {
            "cell_id": cell_ids,
            "umap_1": embedding[:, 0],
            "umap_2": embedding[:, 1],
        }
    )
    print(f"[UMAP:{dataset}] write {out_umap}", flush=True)
    frame.to_csv(
        out_umap,
        index=False,
        encoding="utf-8",
        compression={"method": "gzip", "compresslevel": 4, "mtime": 0},
    )
    merge_umap_into_dense(dense_path, out_umap)
    return dense_path, out_umap


# -----------------------------
# Cluster loading and annotation
# -----------------------------

def get_spatial(adata: Any) -> np.ndarray:
    if "spatial" in adata.obsm:
        xy = np.asarray(adata.obsm["spatial"], dtype=float)
        if xy.ndim == 2 and xy.shape[1] >= 2:
            return xy[:, :2]
    for x_col, y_col in [
        ("x", "y"),
        ("spatial_x", "spatial_y"),
        ("array_col", "array_row"),
        ("centroid_spatial_0", "centroid_spatial_1"),
    ]:
        if x_col in adata.obs and y_col in adata.obs:
            return adata.obs[[x_col, y_col]].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    raise ValueError("No spatial coordinates were found.")


def annotation_column(obs: pd.DataFrame) -> str | None:
    for column in [
        "cell_type",
        "cell_type_coarse",
        "cell_type_fine",
        "dominant_cell_type",
        "annotation",
        "predicted_cell_type",
        "domain",
        "compartment_mode",
        "cluster",
        "leiden",
    ]:
        if column in obs:
            return column
    return None


def spatially_order_labels(raw_labels: np.ndarray, meta_xy: np.ndarray, weights: np.ndarray, latent: Any) -> np.ndarray:
    centroids = latent.aggregate_supernode_coordinates(meta_xy, raw_labels, weights)
    x_rank = (centroids[:, 0] - np.nanmin(centroids[:, 0])) / max(float(np.ptp(centroids[:, 0])), 1e-8)
    y_rank = (centroids[:, 1] - np.nanmin(centroids[:, 1])) / max(float(np.ptp(centroids[:, 1])), 1e-8)
    order = np.argsort(y_rank + 0.35 * x_rank)
    mapping = {int(raw): int(display) for display, raw in enumerate(order)}
    return np.asarray([mapping[int(label)] for label in raw_labels], dtype=int)


def load_cluster_inputs(
    root: Path,
    dataset: str,
    n_clusters_spec: Any,
    latent: Any,
    min_clusters: int,
    max_clusters: int,
    random_state: int,
) -> dict[str, Any]:
    run_dir = tree_run_dir(root, dataset)
    meta_path = metacell_input_path(root, dataset)
    mapping_path = mapping_csv_path(root, dataset)
    raw_path = resolve_raw_h5ad(root, dataset)
    for path in [run_dir, meta_path, mapping_path, raw_path]:
        if not path.exists():
            raise FileNotFoundError(path)

    meta = ad.read_h5ad(meta_path)
    edges = pd.read_csv(run_dir / "final_selected_backbone_tree_edges.csv")
    cell = ad.read_h5ad(raw_path, backed="r")
    try:
        expression, cell_meta_index, _ = latent.aggregate_metacell_expression(
            cell,
            meta.obs_names.astype(str),
            mapping_path,
        )
        cell_xy = get_spatial(cell).astype(np.float32)
        annot_col = annotation_column(cell.obs)
        cell_annotation = (
            cell.obs[annot_col].astype(str).to_numpy()
            if annot_col
            else np.repeat("", cell.n_obs)
        )
    finally:
        cell.file.close()

    case = SimpleNamespace(meta=meta, expression=expression, edges=edges)
    weights = (
        np.asarray(meta.obs["n_cells"], dtype=float)
        if "n_cells" in meta.obs
        else np.ones(meta.n_obs, dtype=float)
    )
    meta_xy = get_spatial(meta)

    requested_k = parse_cluster_count_spec(n_clusters_spec, dataset)
    auto_selection = None
    if requested_k is None:
        selected_k, labels, auto_selection = auto_select_n_clusters(
            case=case,
            meta_xy=meta_xy,
            weights=weights,
            latent=latent,
            min_clusters=min_clusters,
            max_clusters=max_clusters,
            random_state=random_state,
        )
        print(f"[CLUSTER:{dataset}] auto-selected k={selected_k}", flush=True)
    else:
        selected_k = int(requested_k)
        if selected_k < 2 or selected_k >= meta.n_obs:
            raise ValueError(
                f"Invalid n_clusters={selected_k} for {dataset}; "
                f"must be in [2, {meta.n_obs - 1}]"
            )
        raw_labels = latent.graph_constrained_supernodes(case, root_pos=0, n_supernodes=selected_k)
        labels = spatially_order_labels(raw_labels, meta_xy, weights, latent)
        print(f"[CLUSTER:{dataset}] using user-specified k={selected_k}", flush=True)

    cell_cluster = np.full(len(cell_xy), -1, dtype=int)
    mapped = cell_meta_index >= 0
    cell_cluster[mapped] = labels[cell_meta_index[mapped]]

    return {
        "dataset": dataset,
        "n_clusters": int(selected_k),
        "auto_selection": auto_selection,
        "meta": meta,
        "meta_xy": meta_xy,
        "weights": weights,
        "labels": labels,
        "cell_xy": cell_xy,
        "cell_cluster": cell_cluster,
        "cell_annotation": cell_annotation,
        "mapped": mapped,
        "run_dir": run_dir,
        "meta_path": meta_path,
        "cell_path": raw_path,
        "mapping_path": mapping_path,
    }



def normalize_metacell_indices(values: pd.Series | np.ndarray, n_metacells: int) -> np.ndarray | None:
    series = pd.Series(values)
    if series.empty:
        return None
    if pd.api.types.is_numeric_dtype(series):
        numeric = pd.to_numeric(series, errors="coerce").to_numpy(float)
    else:
        extracted = series.astype(str).str.extract(r"(\d+)")[0]
        numeric = pd.to_numeric(extracted, errors="coerce").to_numpy(float)
    if np.isnan(numeric).all():
        return None
    finite = np.isfinite(numeric)
    values_finite = numeric[finite]
    index = numeric.copy()
    if len(values_finite) and values_finite.min() >= 1 and values_finite.max() <= n_metacells:
        index = index - 1
    rounded = np.rint(index).astype(int)
    valid = finite & (rounded >= 0) & (rounded < n_metacells)
    rounded[~valid] = -1
    return rounded


def coarse_class(value: Any) -> str:
    text = str(value).strip().lower().replace("_", " ")
    if text in {"", "nan", "none", "unknown"}:
        return "Mixed / other"
    if any(token in text for token in ["tumor", "tumour", "epithelial", "malignant", "cancer", "carcinoma"]):
        return "Tumor / epithelial"
    if any(token in text for token in ["t cell", "t-cell", "cd4", "cd8", "nk", "natural killer"]):
        return "T / NK cell"
    if any(token in text for token in ["b cell", "b-cell", "plasma"]):
        return "B / plasma cell"
    if any(token in text for token in ["myeloid", "macrophage", "monocyte", "dendritic", "microglia", "dc"]):
        return "Myeloid"
    if any(token in text for token in ["neutrophil", "granulocyte", "eosinophil", "basophil"]):
        return "Neutrophil / granulocyte"
    if any(token in text for token in ["stem", "progenitor", "precursor"]):
        return "Stem / progenitor"
    if any(token in text for token in ["astro", "neuron", "neuronal", "oligodendro", "glia", "ependymal"]):
        return "Neural / glial"
    if any(token in text for token in ["fibro", "stromal", "stroma", "endothelial", "pericyte", "smooth muscle", "mesenchymal"]):
        return "Stromal / endothelial"
    return "Mixed / other"


def composition_tables(data: dict[str, Any], n_clusters: int) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    cell_cluster = data["cell_cluster"]
    mapped = data["mapped"]
    annotations = data["cell_annotation"]

    matrix = np.zeros((len(COARSE_CLASS_ORDER), n_clusters), dtype=float)
    summary_rows: list[dict[str, Any]] = []
    for cluster in range(n_clusters):
        mask = mapped & (cell_cluster == cluster)
        values = pd.Series([coarse_class(v) for v in annotations[mask]])
        counts = values.value_counts()
        total = int(counts.sum())
        for i, cls in enumerate(COARSE_CLASS_ORDER):
            matrix[i, cluster] = float(counts.get(cls, 0)) / max(total, 1)
        dominant_idx = int(np.argmax(matrix[:, cluster]))
        dominant = COARSE_CLASS_ORDER[dominant_idx]
        purity = float(matrix[dominant_idx, cluster])
        summary_rows.append(
            {
                "dataset": data["dataset"],
                "cluster": f"C{cluster + 1}",
                "n_cells": int(mask.sum()),
                "n_metacells": int((data["labels"] == cluster).sum()),
                "dominant_coarse_class": dominant,
                "purity": purity,
            }
        )

    # Hide all-zero or near-zero rows except Mixed/other. This keeps each dataset
    # compact while preserving the same coarse vocabulary.
    row_sums = matrix.sum(axis=1)
    keep = (row_sums > 0.01) | (np.asarray(COARSE_CLASS_ORDER) == "Mixed / other")
    kept_rows = [cls for cls, flag in zip(COARSE_CLASS_ORDER, keep) if flag]
    composition = pd.DataFrame(matrix[keep], index=kept_rows, columns=[f"C{i + 1}" for i in range(n_clusters)])
    purity = matrix.max(axis=0)
    return composition, purity, pd.DataFrame(summary_rows)


# -----------------------------
# Visualization
# -----------------------------

def set_publication_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 8,
            "axes.titlesize": 9.5,
            "axes.titleweight": "semibold",
            "axes.edgecolor": LIGHT_BORDER,
            "axes.linewidth": 0.7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def spatial_limits(xy: np.ndarray) -> tuple[tuple[float, float], tuple[float, float]]:
    finite = xy[np.isfinite(xy).all(axis=1)]
    low = np.nanpercentile(finite, 0.25, axis=0)
    high = np.nanpercentile(finite, 99.75, axis=0)
    span = np.maximum(high - low, 1e-6)
    return (
        (float(low[0] - 0.02 * span[0]), float(high[0] + 0.02 * span[0])),
        (float(low[1] - 0.02 * span[1]), float(high[1] + 0.02 * span[1])),
    )


def set_axis_frame(ax: plt.Axes) -> None:
    ax.set_facecolor("white")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color(LIGHT_BORDER)
        spine.set_linewidth(0.7)


def add_scale_bar(ax: plt.Axes, xy: np.ndarray, dataset: str) -> None:
    finite = xy[np.isfinite(xy).all(axis=1)]
    if len(finite) == 0:
        return
    low = np.nanpercentile(finite, 0.5, axis=0)
    high = np.nanpercentile(finite, 99.5, axis=0)
    width, height = high - low
    length = 0.065 * width
    x0 = low[0] + 0.055 * width
    y0 = low[1] + 0.055 * height
    ax.plot([x0, x0 + length], [y0, y0], color="#252525", lw=1.6, solid_capstyle="butt", zorder=30)
    label = "500 μm" if dataset.startswith("xenium_") else "spatial scale"
    ax.text(x0 + length / 2, y0 + 0.012 * height, label, ha="center", va="bottom",
            fontsize=6.2, color="#353535", zorder=30)


def spatial_cluster_raster(
    xy: np.ndarray,
    labels: np.ndarray,
    mapped: np.ndarray,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    n_clusters: int,
    grid_size: int = 650,
) -> tuple[np.ndarray, tuple[float, float, float, float]]:
    valid = mapped & np.isfinite(xy).all(axis=1) & (labels >= 0) & (labels < n_clusters)
    if valid.sum() == 0:
        return np.zeros((10, 10, 4)), (xlim[0], xlim[1], ylim[0], ylim[1])
    width = max(float(xlim[1] - xlim[0]), 1e-9)
    height = max(float(ylim[1] - ylim[0]), 1e-9)
    nx = grid_size
    ny = max(200, int(round(grid_size * height / width)))
    counts = np.zeros((n_clusters, ny, nx), dtype=np.float32)
    x = xy[valid, 0]
    y = xy[valid, 1]
    c = labels[valid].astype(int)
    ix = np.clip(((x - xlim[0]) / width * (nx - 1)).astype(int), 0, nx - 1)
    iy = np.clip(((y - ylim[0]) / height * (ny - 1)).astype(int), 0, ny - 1)
    np.add.at(counts, (c, iy, ix), 1.0)
    total = counts.sum(axis=0)
    dominant = np.argmax(counts, axis=0)
    colors = get_cluster_colors(n_clusters)
    rgb = np.asarray([to_rgb(color) for color in colors], dtype=float)
    rgba = np.zeros((ny, nx, 4), dtype=float)
    occupied = total > 0
    rgba[occupied, :3] = rgb[dominant[occupied]]
    if occupied.any():
        ref = np.percentile(total[occupied], 98)
        ref = max(float(ref), 1.0)
        rgba[..., 3] = np.where(occupied, np.clip((total / ref) ** 0.55, 0.20, 0.82), 0.0)
    return rgba, (xlim[0], xlim[1], ylim[0], ylim[1])


def cluster_label_positions_from_raw(data: dict[str, Any], n_clusters: int) -> np.ndarray:
    positions = np.full((n_clusters, 2), np.nan, dtype=float)
    xy = data["cell_xy"]
    labels = data["cell_cluster"]
    mapped = data["mapped"]
    for cluster in range(n_clusters):
        selected = mapped & (labels == cluster) & np.isfinite(xy).all(axis=1)
        if selected.any():
            positions[cluster] = np.nanmedian(xy[selected], axis=0)
        else:
            meta_selected = data["labels"] == cluster
            if meta_selected.any():
                positions[cluster] = np.nanmedian(data["meta_xy"][meta_selected], axis=0)
    return positions


def draw_spatial_panel(ax: plt.Axes, data: dict[str, Any], n_clusters: int) -> None:
    colors = get_cluster_colors(n_clusters)
    xy = data["cell_xy"]
    labels = data["cell_cluster"]
    mapped = data["mapped"]
    meta_xy = data["meta_xy"]
    weights = data["weights"]
    xlim, ylim = spatial_limits(xy)

    finite = np.isfinite(xy).all(axis=1)
    ax.scatter(xy[finite, 0], xy[finite, 1], s=0.018, c="#C7CDD2", alpha=0.04,
               linewidths=0, rasterized=True, zorder=0)

    raster, extent = spatial_cluster_raster(xy, labels, mapped, xlim, ylim, n_clusters=n_clusters)
    ax.imshow(raster, extent=extent, origin="lower", interpolation="nearest", aspect="auto", zorder=1)

    rng = np.random.default_rng(20260703)
    valid = mapped & finite & (labels >= 0) & (labels < n_clusters)
    overlay_indices: list[np.ndarray] = []
    max_per_cluster = 4500
    for cluster in range(n_clusters):
        idx = np.flatnonzero(valid & (labels == cluster))
        if idx.size > max_per_cluster:
            idx = rng.choice(idx, size=max_per_cluster, replace=False)
        overlay_indices.append(idx)
    overlay = np.concatenate(overlay_indices) if overlay_indices else np.array([], dtype=int)
    if overlay.size:
        ax.scatter(
            xy[overlay, 0],
            xy[overlay, 1],
            s=0.055,
            c=[colors[int(v)] for v in labels[overlay]],
            alpha=0.56,
            linewidths=0,
            rasterized=True,
            zorder=2,
        )

    transformed = np.sqrt(np.maximum(weights, 1))
    sizes = 7.0 + 12.0 * (transformed - transformed.min()) / max(float(np.ptp(transformed)), 1e-9)
    ax.scatter(meta_xy[:, 0], meta_xy[:, 1], s=sizes, c="#222222", edgecolors="white",
               linewidths=0.35, alpha=0.65, zorder=5)

    positions = cluster_label_positions_from_raw(data, n_clusters)
    for cluster, pos in enumerate(positions):
        if not np.isfinite(pos).all():
            continue
        ax.text(
            pos[0],
            pos[1],
            f"C{cluster + 1}",
            ha="center",
            va="center",
            fontsize=5.7,
            fontweight="bold",
            color=INK,
            bbox=dict(
                boxstyle="round,pad=0.12",
                facecolor="white",
                edgecolor=colors[cluster],
                linewidth=0.75,
                alpha=0.94,
            ),
            zorder=8,
        )

    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal", adjustable="box")
    set_axis_frame(ax)
    add_scale_bar(ax, xy, data["dataset"])
    ax.text(
        0.985,
        0.018,
        "colors: projected raw cells · black dots: metacell centroids",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=5.2,
        color=MUTED,
    )


def embedding_limits(coords: np.ndarray) -> tuple[tuple[float, float], tuple[float, float]]:
    finite = coords[np.isfinite(coords).all(axis=1)]
    low = np.nanpercentile(finite, 0.4, axis=0)
    high = np.nanpercentile(finite, 99.6, axis=0)
    span = np.maximum(high - low, 1e-6)
    return (
        (float(low[0] - 0.08 * span[0]), float(high[0] + 0.08 * span[0])),
        (float(low[1] - 0.08 * span[1]), float(high[1] + 0.08 * span[1])),
    )


def embedding_density_raster(
    coords: np.ndarray,
    labels: np.ndarray,
    n_clusters: int,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    grid_size: int = 520,
) -> tuple[np.ndarray, tuple[float, float, float, float]]:
    finite = np.isfinite(coords).all(axis=1) & (labels >= 0) & (labels < n_clusters)
    coords = coords[finite]
    labels = labels[finite].astype(int)
    width = max(float(xlim[1] - xlim[0]), 1e-9)
    height = max(float(ylim[1] - ylim[0]), 1e-9)
    nx = grid_size
    ny = max(260, int(round(grid_size * height / width)))
    counts = np.zeros((n_clusters, ny, nx), dtype=np.float32)
    ix = np.clip(((coords[:, 0] - xlim[0]) / width * (nx - 1)).astype(int), 0, nx - 1)
    iy = np.clip(((coords[:, 1] - ylim[0]) / height * (ny - 1)).astype(int), 0, ny - 1)
    np.add.at(counts, (labels, iy, ix), 1.0)
    for cluster in range(n_clusters):
        counts[cluster] = gaussian_filter(counts[cluster], sigma=2.2)
    total = counts.sum(axis=0)
    dominant = np.argmax(counts, axis=0)
    colors = get_cluster_colors(n_clusters)
    rgb = np.asarray([to_rgb(color) for color in colors], dtype=float)
    rgba = np.zeros((ny, nx, 4), dtype=float)
    occupied = total > 1e-5
    rgba[occupied, :3] = rgb[dominant[occupied]]
    if occupied.any():
        ref = max(float(np.percentile(total[occupied], 98.5)), 1e-6)
        rgba[..., 3] = np.clip((total / ref) ** 0.55, 0.0, 0.64)
    return rgba, (xlim[0], xlim[1], ylim[0], ylim[1])


def load_umap_projection_for_dataset(
    root: Path,
    dense_root: Path,
    dataset: str,
    labels_by_metacell: np.ndarray,
) -> dict[str, Any] | None:
    dense_path = dense_table_path(root, dense_root, dataset)
    if not dense_path.is_file():
        return None
    # The full dense table is acceptable for plotting.
    frame = pd.read_csv(dense_path, usecols=lambda col: col in {"cell_id", "metacell", "umap_1", "umap_2"})
    required = {"metacell", "umap_1", "umap_2"}
    if not required.issubset(frame.columns):
        return None
    meta_index = normalize_metacell_indices(frame["metacell"], len(labels_by_metacell))
    if meta_index is None:
        return None
    coords = frame[["umap_1", "umap_2"]].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    labels = np.full(len(frame), -1, dtype=int)
    valid_meta = (meta_index >= 0) & (meta_index < len(labels_by_metacell))
    labels[valid_meta] = labels_by_metacell[meta_index[valid_meta]]
    n_clusters = int(np.nanmax(labels_by_metacell)) + 1 if len(labels_by_metacell) else 0
    finite = np.isfinite(coords).all(axis=1) & (labels >= 0) & (labels < n_clusters)
    if finite.sum() < 100:
        return None
    return {
        "coords": coords[finite],
        "labels": labels[finite],
        "source": dense_path,
        "label": "UMAP",
    }


def draw_umap_panel(ax: plt.Axes, projection: dict[str, Any] | None, n_clusters: int) -> None:
    colors = get_cluster_colors(n_clusters)
    if projection is None:
        set_axis_frame(ax)
        ax.text(
            0.5,
            0.56,
            "No raw-cell UMAP found",
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=8.0,
            fontweight="semibold",
            color=INK,
        )
        ax.text(
            0.5,
            0.42,
            "Run this script without --skip-umap\nor check the dense plotting table.",
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=6.4,
            color=MUTED,
        )
        return

    coords = np.asarray(projection["coords"], dtype=float)
    labels = np.asarray(projection["labels"], dtype=int)
    xlim, ylim = embedding_limits(coords)
    density, extent = embedding_density_raster(coords, labels, n_clusters, xlim, ylim)
    ax.imshow(density, extent=extent, origin="lower", interpolation="bilinear", aspect="auto", zorder=0)

    rng = np.random.default_rng(20260703)
    selected_parts: list[np.ndarray] = []
    max_per_cluster = 9000
    for cluster in range(n_clusters):
        idx = np.flatnonzero(labels == cluster)
        if idx.size > max_per_cluster:
            idx = rng.choice(idx, size=max_per_cluster, replace=False)
        selected_parts.append(idx)
    selected = np.concatenate(selected_parts) if selected_parts else np.array([], dtype=int)
    if selected.size:
        for cluster in range(n_clusters):
            mask = labels[selected] == cluster
            if not mask.any():
                continue
            coords_sel = coords[selected][mask]
            ax.scatter(
                coords_sel[:, 0],
                coords_sel[:, 1],
                s=0.18,
                c=colors[cluster],
                alpha=0.36,
                linewidths=0,
                rasterized=True,
                zorder=2,
            )

    for cluster in range(n_clusters):
        cluster_coords = coords[labels == cluster]
        cluster_coords = cluster_coords[np.isfinite(cluster_coords).all(axis=1)]
        if cluster_coords.size == 0:
            continue
        pos = np.nanmedian(cluster_coords, axis=0)
        ax.text(
            pos[0],
            pos[1],
            f"C{cluster + 1}",
            ha="center",
            va="center",
            fontsize=5.6,
            fontweight="bold",
            color=INK,
            bbox=dict(
                boxstyle="round,pad=0.11",
                facecolor="white",
                edgecolor=colors[cluster],
                linewidth=0.72,
                alpha=0.93,
            ),
            zorder=8,
        )

    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel(f"{projection.get('label', 'UMAP')} 1", fontsize=6.4, labelpad=1)
    ax.set_ylabel(f"{projection.get('label', 'UMAP')} 2", fontsize=6.4, labelpad=1)
    for spine in ax.spines.values():
        spine.set_color(LIGHT_BORDER)
        spine.set_linewidth(0.7)
    source = Path(str(projection.get("source", ""))).name
    ax.text(0.985, 0.018, f"raw cells; {source}", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=5.0, color=MUTED)


def draw_color_strip(ax: plt.Axes, n_clusters: int) -> None:
    values = np.arange(n_clusters, dtype=float)[None, :]
    ax.imshow(
        values,
        cmap=ListedColormap(get_cluster_colors(n_clusters)),
        vmin=-0.5,
        vmax=n_clusters - 0.5,
        aspect="auto",
        interpolation="nearest",
    )
    ax.set_yticks([])
    ax.set_xticks(range(n_clusters), [f"C{i + 1}" for i in range(n_clusters)], fontsize=5.9)
    ax.tick_params(axis="x", length=0, pad=2)
    for spine in ax.spines.values():
        spine.set_visible(False)


def draw_purity_bar(ax: plt.Axes, purity: np.ndarray, n_clusters: int) -> None:
    ax.bar(range(n_clusters), purity, width=0.78, color="#597DA3", edgecolor="none")
    ax.axhline(0.65, color="#B23A48", lw=0.8, ls="--")
    ax.set_xlim(-0.5, n_clusters - 0.5)
    ax.set_ylim(0, 1)
    ax.set_xticks([])
    ax.set_yticks([0, 0.5, 1.0], ["0", ".5", "1"], fontsize=5.8)
    ax.set_ylabel("Purity", fontsize=6.5, labelpad=2)
    ax.tick_params(axis="y", length=2, width=0.6, color="#777777")
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#B9B9B9")
    ax.spines[["left", "bottom"]].set_linewidth(0.6)
    ax.text(n_clusters - 0.55, 0.67, "0.65", ha="right", va="bottom", fontsize=5.4, color="#A02D3C")


def draw_composition_heatmap(ax: plt.Axes, composition: pd.DataFrame, figure: plt.Figure) -> None:
    matrix = composition.to_numpy(float)
    image = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1, aspect="auto", interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks(range(len(composition.index)), list(composition.index), fontsize=6.2)
    ax.tick_params(length=0, axis="y", pad=1)
    for spine in ax.spines.values():
        spine.set_color("#C8C8C8")
        spine.set_linewidth(0.6)

    for col in range(matrix.shape[1]):
        row = int(np.argmax(matrix[:, col]))
        value = float(matrix[row, col])
        if value >= 0.30:
            ax.text(col, row, f"{value:.0%}", ha="center", va="center",
                    fontsize=5.0, color="white" if value >= 0.52 else INK)

    colorbar = figure.colorbar(image, ax=ax, fraction=0.035, pad=0.025)
    colorbar.set_label("Cell fraction", fontsize=6.5)
    colorbar.ax.tick_params(labelsize=5.8, length=2)
    colorbar.outline.set_linewidth(0.5)


def panel_title(ax: plt.Axes, letter: str, title: str, y: float = 1.025) -> None:
    ax.text(-0.02, y, letter, transform=ax.transAxes, ha="left", va="bottom",
            fontsize=12.0, fontweight="bold", color=INK)
    ax.text(0.052, y, title, transform=ax.transAxes, ha="left", va="bottom",
            fontsize=9.4, fontweight="semibold", color=INK)


def make_three_panel_figure(
    root: Path,
    dense_root: Path,
    out_root: Path,
    dataset: str,
    n_clusters_spec: Any,
    min_clusters: int,
    max_clusters: int,
    random_state: int,
    dpi: int,
    latent: Any,
) -> tuple[Path, Path]:
    data = load_cluster_inputs(
        root=root,
        dataset=dataset,
        n_clusters_spec=n_clusters_spec,
        latent=latent,
        min_clusters=min_clusters,
        max_clusters=max_clusters,
        random_state=random_state,
    )
    n_clusters = int(data["n_clusters"])
    composition, purity, summary = composition_tables(data, n_clusters)
    projection = load_umap_projection_for_dataset(root, dense_root, dataset, data["labels"])

    dataset_out = out_root / dataset / "stages"
    dataset_out.mkdir(parents=True, exist_ok=True)
    output = dataset_out / "02A_graph_constrained_clusters_three_panel.png"
    summary_path = dataset_out / "02A_graph_constrained_cluster_summary.csv"
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")
    if data.get("auto_selection") is not None:
        data["auto_selection"].to_csv(
            dataset_out / "02A_graph_constrained_cluster_auto_k_sweep.csv",
            index=False,
            encoding="utf-8-sig",
        )

    fig = plt.figure(figsize=(18.6, 5.8), facecolor="white")
    outer = fig.add_gridspec(
        1,
        4,
        width_ratios=[1.58, 1.28, 0.10, 1.27],
        left=0.030,
        right=0.984,
        top=0.89,
        bottom=0.17,
        wspace=0.06,
    )
    ax_spatial = fig.add_subplot(outer[0, 0])
    ax_umap = fig.add_subplot(outer[0, 1])
    comp = outer[0, 3].subgridspec(3, 1, height_ratios=[0.10, 0.17, 0.73], hspace=0.20)
    ax_strip = fig.add_subplot(comp[0, 0])
    ax_purity = fig.add_subplot(comp[1, 0])
    ax_heatmap = fig.add_subplot(comp[2, 0])

    draw_spatial_panel(ax_spatial, data, n_clusters)
    draw_umap_panel(ax_umap, projection, n_clusters)
    draw_color_strip(ax_strip, n_clusters)
    draw_purity_bar(ax_purity, purity, n_clusters)
    draw_composition_heatmap(ax_heatmap, composition, fig)

    display = DISPLAY_NAMES.get(dataset, dataset)
    panel_title(ax_spatial, "A", f"{display}: spatial projection of graph-constrained clusters (k={n_clusters})", y=1.025)
    panel_title(ax_umap, "B", "2-D expression-space projection", y=1.025)
    ax_strip.text(-0.11, 1.72, "C", transform=ax_strip.transAxes, ha="left", va="bottom",
                  fontsize=12.0, fontweight="bold", color=INK)
    ax_strip.text(0.00, 1.72, "Post-hoc cell-type composition", transform=ax_strip.transAxes,
                  ha="left", va="bottom", fontsize=9.4, fontweight="semibold", color=INK)

    fig.text(
        0.030,
        0.050,
        "Clusters were computed from expression-derived metacells with graph connectivity constraints. "
        "Raw-cell labels were not used during clustering and were used only for post-hoc cell-type interpretation. "
        "Panel B uses raw-cell UMAP coordinates for visualization only and does not change C1–Ck assignments.",
        fontsize=6.4,
        color=MUTED,
        ha="left",
        va="bottom",
    )

    fig.savefig(output, dpi=max(300, dpi), bbox_inches="tight", facecolor="white")
    pdf_output = output.with_suffix(".pdf")
    fig.savefig(pdf_output, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    print(f"[SAVE:{dataset}] {output}", flush=True)
    print(f"[SAVE:{dataset}] {pdf_output}", flush=True)
    return output, pdf_output


# -----------------------------
# Main orchestration
# -----------------------------

def parse_datasets(raw: str) -> list[str]:
    key = raw.lower().strip()
    if key in {"all", "all7", "seven", "7"}:
        return list(ALL_DATASETS)
    if key in {"main", "main6", "six", "6"}:
        return list(MAIN_DATASETS)
    if key in {"gse", "supplementary"}:
        return ["GSE"]
    values = [item.strip() for item in raw.split(",") if item.strip()]
    unknown = [item for item in values if item not in ALL_DATASETS]
    if unknown:
        raise ValueError(f"Unknown datasets: {unknown}. Valid: {ALL_DATASETS}")
    return values


def run_dataset(
    root: Path,
    dense_root: Path,
    out_root: Path,
    dataset: str,
    args: argparse.Namespace,
    latent: Any,
) -> DatasetRunResult:
    t0 = time.time()
    try:
        dense_path, umap_file = ensure_raw_cell_umap(
            root=root,
            dense_root=dense_root,
            dataset=dataset,
            n_top_features=args.n_top_features,
            n_pcs=args.n_pcs,
            fit_cells=args.fit_cells,
            n_neighbors=args.n_neighbors,
            min_dist=args.min_dist,
            random_state=args.random_state,
            transform_chunk_size=args.transform_chunk_size,
            force_umap=args.force_umap,
            skip_umap=args.skip_umap,
        )
        fig_png, fig_pdf = make_three_panel_figure(
            root=root,
            dense_root=dense_root,
            out_root=out_root,
            dataset=dataset,
            n_clusters_spec=args.n_clusters,
            min_clusters=args.min_clusters,
            max_clusters=args.max_clusters,
            random_state=args.random_state,
            dpi=args.dpi,
            latent=latent,
        )
        dt = time.time() - t0
        return DatasetRunResult(
            dataset=dataset,
            status="ok",
            dense_table=str(dense_path),
            umap_file=str(umap_file or ""),
            figure_png=str(fig_png),
            figure_pdf=str(fig_pdf),
            message=f"completed in {dt / 60:.1f} min",
        )
    except Exception as exc:
        message = f"{type(exc).__name__}: {exc}"
        print(f"[ERROR:{dataset}] {message}", flush=True)
        traceback.print_exc()
        if not args.continue_on_error:
            raise
        return DatasetRunResult(dataset=dataset, status="failed", message=message)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument(
        "--datasets",
        type=str,
        default="all",
        help=(
            "all/all7 = GSE plus six main datasets; "
            "main6 = six non-pooled datasets; "
            "or comma-separated dataset names"
        ),
    )
    parser.add_argument("--dense-root", type=Path, default=Path("outputs/raw_cell_dense_embedding_bundle"))
    parser.add_argument("--final-root", type=Path, default=None, help="Upstream final tree-output directory. If omitted, auto-detect under outputs/.")
    parser.add_argument("--out-root", type=Path, default=Path("outputs/CB_figure/all_datasets_graph_constrained_clusters_auto_k_detailed"))
    parser.add_argument(
        "--n-clusters",
        type=str,
        default="auto",
        help=(
            "Cluster-count control. Use 'auto' for data-driven selection; "
            "use an integer such as 17 for a fixed k; or use a dataset map such as "
            "'GSE:12,GSE193460:14,xenium_breast:22,default:auto'."
        ),
    )
    parser.add_argument("--min-clusters", type=int, default=12, help="Lower bound for --n-clusters auto. Use 12+ for publication-detail figures.")
    parser.add_argument("--max-clusters", type=int, default=32, help="Upper bound for --n-clusters auto.")
    parser.add_argument("--n-top-features", type=int, default=2000)
    parser.add_argument("--n-pcs", type=int, default=30)
    parser.add_argument(
        "--fit-cells",
        type=int,
        default=50000,
        help="UMAP is fitted on this many cells, then transformed to all cells. Use 0 for full fit.",
    )
    parser.add_argument("--n-neighbors", type=int, default=20)
    parser.add_argument("--min-dist", type=float, default=0.30)
    parser.add_argument("--transform-chunk-size", type=int, default=25000)
    parser.add_argument("--random-state", type=int, default=20260703)
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--force-umap", action="store_true", help="Recompute UMAP even if umap_1/umap_2 exist.")
    parser.add_argument("--skip-umap", action="store_true", help="Do not compute missing UMAP; figures will show placeholders if absent.")
    parser.add_argument("--force-dense", action="store_true", help="Rebuild dense tables before running.")
    parser.add_argument("--continue-on-error", action="store_true", default=True)
    parser.add_argument("--stop-on-error", dest="continue_on_error", action="store_false")
    args = parser.parse_args()

    root = args.project_root.resolve()
    dense_root = args.dense_root if args.dense_root.is_absolute() else root / args.dense_root
    out_root = args.out_root if args.out_root.is_absolute() else root / args.out_root
    out_root.mkdir(parents=True, exist_ok=True)

    datasets = parse_datasets(args.datasets)

    global FINAL_ROOT_OVERRIDE
    FINAL_ROOT_OVERRIDE = resolve_final_root(root, args.final_root, datasets)

    set_publication_style()
    latent = setup_project_imports(root)

    if args.force_dense:
        for dataset in datasets:
            build_dense_table(root, dense_root, dataset, force=True)

    print("[RUN] datasets:", ", ".join(datasets), flush=True)
    print(f"[RUN] dense_root={dense_root}", flush=True)
    print(f"[RUN] final_root={FINAL_ROOT_OVERRIDE}", flush=True)
    print(f"[RUN] out_root={out_root}", flush=True)
    print(f"[RUN] n_clusters={args.n_clusters} (auto range {args.min_clusters}-{args.max_clusters})", flush=True)

    results: list[DatasetRunResult] = []
    for dataset in datasets:
        print("\n" + "=" * 80, flush=True)
        print(f"[DATASET] {dataset}", flush=True)
        print("=" * 80, flush=True)
        results.append(run_dataset(root, dense_root, out_root, dataset, args, latent))

    manifest = pd.DataFrame([result.__dict__ for result in results])
    manifest_path = out_root / "run_manifest.csv"
    manifest.to_csv(manifest_path, index=False, encoding="utf-8-sig")
    print(f"\n[DONE] manifest: {manifest_path}", flush=True)
    print(manifest[["dataset", "status", "message"]].to_string(index=False), flush=True)
    return 0 if all(result.status == "ok" for result in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
