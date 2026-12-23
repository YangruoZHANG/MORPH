"""Fast, deterministic loader for the frozen CB-reference display clusters.

The original CB renderers recompute graph-constrained clusters every time a
figure is drawn.  The strict rerun already freezes the display clustering next
to the selected UMAP, so repeated clustering is both wasteful and a source of
cross-panel drift.  This module replaces only ``load_cluster_inputs`` and keeps
the original renderer, colors, layouts, tree data, and statistics untouched.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import os
import numpy as np
import pandas as pd


def _output_root(project_root: Path) -> Path:
    root = Path(project_root).resolve()
    if root.name == "_compat_project":
        return root.parent
    return root


def frozen_labels_path(project_root: Path, dataset: str) -> Path:
    return (
        _output_root(project_root)
        / "_umap_work"
        / str(dataset)
        / "00_umap_selection"
        / "DISPLAY_CLUSTER_LABELS.csv"
    )


def prepare_numba_cache(project_root: Path) -> Path:
    """Use the rerun-local Numba cache so importing UMAP is fast and repeatable."""
    cache = _output_root(project_root) / "_numba_cache"
    cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("NUMBA_CACHE_DIR", str(cache))
    return cache


def _normalise_metacell(values: pd.Series, meta_names: pd.Index) -> np.ndarray:
    name_to_index = {str(name): i for i, name in enumerate(meta_names.astype(str))}
    out = np.full(len(values), -1, dtype=int)
    text_values = values.astype(str)
    for pos, value in enumerate(text_values):
        if value in name_to_index:
            out[pos] = name_to_index[value]
            continue
        try:
            numeric = int(float(value))
        except (TypeError, ValueError):
            continue
        if 0 <= numeric < len(meta_names):
            out[pos] = numeric
    return out


def install_frozen_cluster_loader(cluster_mod: Any, project_root: Path) -> bool:
    """Patch a CB cluster helper to load frozen labels instead of reclustering."""
    if getattr(cluster_mod, "_CB_FROZEN_CLUSTER_LOADER", False):
        return True

    original_loader = cluster_mod.load_cluster_inputs
    root = Path(project_root).resolve()

    def frozen_loader(
        loader_root: Path,
        dataset: str,
        n_clusters_spec: Any,
        latent: Any,
        min_clusters: int,
        max_clusters: int,
        random_state: int,
    ) -> dict[str, Any]:
        label_path = frozen_labels_path(root, str(dataset))
        if not label_path.exists():
            return original_loader(
                loader_root,
                dataset,
                n_clusters_spec,
                latent,
                min_clusters,
                max_clusters,
                random_state,
            )

        run_dir = cluster_mod.tree_run_dir(loader_root, dataset)
        meta_path = cluster_mod.metacell_input_path(loader_root, dataset)
        mapping_path = cluster_mod.mapping_csv_path(loader_root, dataset)
        raw_path = cluster_mod.resolve_raw_h5ad(loader_root, dataset)
        for path in (run_dir, meta_path, mapping_path, raw_path, label_path):
            if not Path(path).exists():
                raise FileNotFoundError(path)

        meta = cluster_mod.ad.read_h5ad(meta_path)
        label_frame = pd.read_csv(label_path)
        required = {"metacell_index", "display_cluster"}
        if not required.issubset(label_frame.columns):
            raise ValueError(f"Missing {required - set(label_frame.columns)} in {label_path}")
        label_frame = label_frame.sort_values("metacell_index")
        expected = np.arange(meta.n_obs, dtype=int)
        observed = pd.to_numeric(label_frame["metacell_index"], errors="raise").to_numpy(int)
        if len(observed) != meta.n_obs or not np.array_equal(observed, expected):
            raise ValueError(
                f"Frozen display labels do not match {dataset} metacells: "
                f"labels={len(observed)}, metacells={meta.n_obs}"
            )
        labels = pd.to_numeric(label_frame["display_cluster"], errors="raise").to_numpy(int)
        selected_k = int(labels.max()) + 1 if len(labels) else 0
        if n_clusters_spec is not None and int(n_clusters_spec) != selected_k:
            raise ValueError(
                f"Frozen k mismatch for {dataset}: requested={n_clusters_spec}, frozen={selected_k}"
            )

        mapping = pd.read_csv(mapping_path)
        if not {"cell_id", "metacell"}.issubset(mapping.columns):
            raise ValueError(f"Expected cell_id,metacell in {mapping_path}")
        mapping_lookup = pd.Series(
            mapping["metacell"].astype(str).to_numpy(),
            index=mapping["cell_id"].astype(str),
        )

        cell = cluster_mod.ad.read_h5ad(raw_path, backed="r")
        try:
            cell_names = pd.Index(cell.obs_names.astype(str))
            mapped_names = pd.Series(cell_names, index=np.arange(len(cell_names))).map(mapping_lookup)
            cell_meta_index = _normalise_metacell(mapped_names.fillna(""), meta.obs_names)
            cell_xy = cluster_mod.get_spatial(cell).astype(np.float32)
            annot_col = cluster_mod.annotation_column(cell.obs)
            cell_annotation = (
                cell.obs[annot_col].astype(str).to_numpy()
                if annot_col
                else np.repeat("", cell.n_obs)
            )
        finally:
            cell.file.close()

        weights = (
            np.asarray(meta.obs["n_cells"], dtype=float)
            if "n_cells" in meta.obs
            else np.ones(meta.n_obs, dtype=float)
        )
        meta_xy = cluster_mod.get_spatial(meta)
        mapped = cell_meta_index >= 0
        cell_cluster = np.full(len(cell_meta_index), -1, dtype=int)
        cell_cluster[mapped] = labels[cell_meta_index[mapped]]
        print(
            f"[CLUSTER:{dataset}] loaded frozen display labels k={selected_k} "
            f"from {label_path}",
            flush=True,
        )
        return {
            "dataset": dataset,
            "n_clusters": selected_k,
            "auto_selection": None,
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
            "frozen_label_path": label_path,
        }

    cluster_mod.load_cluster_inputs = frozen_loader
    cluster_mod._CB_FROZEN_CLUSTER_LOADER = True
    return True
