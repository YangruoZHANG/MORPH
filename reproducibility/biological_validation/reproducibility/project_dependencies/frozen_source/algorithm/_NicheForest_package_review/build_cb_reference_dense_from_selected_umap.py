#!/usr/bin/env python
"""Build the dense-coordinate tables consumed by the original CB renderers."""

from __future__ import annotations

import argparse
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd


DATASETS = [
    "GSE",
    "GSE193460",
    "GSE245582",
    "xenium_breast",
    "xenium_lung",
    "xenium_melanoma",
    "xenium_pancreatic",
]


def spatial_coordinates(adata: ad.AnnData) -> np.ndarray:
    if "spatial" in adata.obsm:
        values = np.asarray(adata.obsm["spatial"])
        if values.ndim == 2 and values.shape[1] >= 2:
            return values[:, :2].astype(np.float32)
    pairs = [("spatial_x", "spatial_y"), ("x", "y"), ("x_centroid", "y_centroid")]
    for x_col, y_col in pairs:
        if x_col in adata.obs and y_col in adata.obs:
            return adata.obs[[x_col, y_col]].apply(pd.to_numeric, errors="coerce").to_numpy(np.float32)
    raise KeyError("No spatial coordinate pair found")


def build_dataset(project_root: Path, umap_root: Path, dense_root: Path, dataset: str) -> Path:
    raw_path = project_root / "data" / "raw_cell_dense_embedding_bundle" / dataset / "raw_cells.h5ad"
    selected = umap_root / dataset / "00_umap_selection" / f"{dataset}_raw_cells_selected_umap.csv.gz"
    if not selected.is_file():
        raise FileNotFoundError(selected)
    frame = pd.read_csv(selected)
    raw = ad.read_h5ad(raw_path, backed="r")
    try:
        if len(frame) != raw.n_obs:
            raise ValueError(f"{dataset}: selected UMAP rows={len(frame)} raw cells={raw.n_obs}")
        spatial = spatial_coordinates(raw)
        frame["spatial_1"] = spatial[:, 0]
        frame["spatial_2"] = spatial[:, 1]
        if "metacell_index" in frame:
            frame["metacell"] = pd.to_numeric(frame["metacell_index"], errors="coerce").astype("Int64")
        elif "metacell" not in frame:
            raise KeyError(f"{dataset}: selected UMAP lacks metacell index")
        if "cell_id" not in frame:
            frame["cell_id"] = raw.obs_names.astype(str)
        annotation = next(
            (column for column in ["cell_type", "cell_type_coarse", "annotation", "major_compartment"] if column in raw.obs),
            None,
        )
        if annotation is not None:
            frame["cell_type"] = raw.obs[annotation].astype(str).to_numpy()
    finally:
        raw.file.close()

    out_dir = dense_root / dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "raw_cell_dense_coordinates.csv.gz"
    keep = [
        column
        for column in ["cell_index", "cell_id", "metacell", "spatial_1", "spatial_2", "umap_1", "umap_2", "cell_type"]
        if column in frame
    ]
    frame[keep].to_csv(out, index=False, compression="gzip")
    print(f"[DENSE] {dataset}: rows={len(frame):,} -> {out}", flush=True)
    return out


def build_compat_mapping(project_root: Path, compat_root: Path, dataset: str) -> Path:
    """Translate the modern mapping schema to the schema used by CB scripts."""
    candidates = [
        project_root / "outputs" / "tme_v7_4_3_2_full_run" / dataset / "cell_to_metacell_mapping.csv",
        project_root / "outputs" / "tme_v7_4_3_2" / dataset / "cell_to_metacell_mapping.csv",
        project_root / "outputs" / "tme_v7_4_3_2_pancreatic_rerun" / dataset / "cell_to_metacell_mapping.csv",
    ]
    source = next((path for path in candidates if path.is_file()), None)
    if source is None:
        raise FileNotFoundError(f"No modern cell-to-metacell mapping found for {dataset}")
    mapping = pd.read_csv(source)
    cell_column = next((column for column in ["cell_id", "cell_name"] if column in mapping), None)
    metacell_column = next((column for column in ["metacell", "metacell_id"] if column in mapping), None)
    if cell_column is None or metacell_column is None:
        raise KeyError(f"{dataset}: unsupported mapping columns {list(mapping.columns)}")
    translated = pd.DataFrame(
        {
            "cell_id": mapping[cell_column].astype(str),
            "metacell": mapping[metacell_column].astype(str),
        }
    )
    out_dir = compat_root / "metacells" / dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "cell_to_metacell.csv"
    # The first compatibility scaffold used hard links.  Always unlink the
    # compatibility entry before writing so the modern source table can never
    # be mutated through the shared inode.
    if out.exists():
        out.unlink()
    translated.to_csv(out, index=False)
    print(f"[MAPPING] {dataset}: rows={len(translated):,} -> {out}", flush=True)
    return out


def repair_modern_mapping_if_needed(project_root: Path, umap_root: Path, dataset: str) -> None:
    """Repair a modern mapping if an earlier hard-linked adapter changed its schema."""
    candidates = [
        project_root / "outputs" / "tme_v7_4_3_2_full_run" / dataset / "cell_to_metacell_mapping.csv",
        project_root / "outputs" / "tme_v7_4_3_2" / dataset / "cell_to_metacell_mapping.csv",
        project_root / "outputs" / "tme_v7_4_3_2_pancreatic_rerun" / dataset / "cell_to_metacell_mapping.csv",
    ]
    source = next((path for path in candidates if path.is_file()), None)
    if source is None:
        raise FileNotFoundError(f"No modern mapping found for {dataset}")
    columns = pd.read_csv(source, nrows=1).columns
    if {"cell_index", "metacell_index"}.issubset(columns):
        return
    selected = umap_root / dataset / "00_umap_selection" / f"{dataset}_raw_cells_selected_umap.csv.gz"
    frame = pd.read_csv(selected, usecols=["cell_index", "cell_id", "metacell_index"])
    meta_path = source.parent / "metacell_adata.h5ad"
    meta = ad.read_h5ad(meta_path, backed="r")
    try:
        meta_ids = np.asarray(meta.obs_names.astype(str))
    finally:
        meta.file.close()
    indices = pd.to_numeric(frame["metacell_index"], errors="raise").astype(int).to_numpy()
    repaired = pd.DataFrame(
        {
            "cell_index": pd.to_numeric(frame["cell_index"], errors="raise").astype(int),
            "cell_name": frame["cell_id"].astype(str),
            "metacell_index": indices,
            "metacell_id": meta_ids[indices],
            "source_group_key": "adaptive_birch_v7_3",
            "cell_annotation_label": "unknown",
            "cell_inferred_compartment": "unknown",
        }
    )
    repaired.to_csv(source, index=False)
    print(f"[REPAIRED] {dataset}: restored modern mapping schema -> {source}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--umap-root", type=Path, required=True)
    parser.add_argument("--dense-root", type=Path, required=True)
    parser.add_argument("--compat-root", type=Path, default=None)
    parser.add_argument("--datasets", nargs="+", default=DATASETS)
    args = parser.parse_args()
    project_root = args.project_root.resolve()
    umap_root = args.umap_root.resolve()
    dense_root = args.dense_root.resolve()
    compat_root = args.compat_root.resolve() if args.compat_root is not None else None
    for dataset in args.datasets:
        repair_modern_mapping_if_needed(project_root, umap_root, dataset)
        build_dataset(project_root, umap_root, dense_root, dataset)
        if compat_root is not None:
            build_compat_mapping(project_root, compat_root, dataset)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
