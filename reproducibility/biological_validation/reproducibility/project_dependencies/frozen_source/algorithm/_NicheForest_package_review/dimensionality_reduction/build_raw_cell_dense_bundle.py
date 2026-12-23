"""Collect raw-cell inputs and export plot-ready dense coordinate tables.

Large H5AD files are exposed in the bundle as same-volume hard links, so the
bundle does not consume another ~1.7 GB.  The source data are never modified.
Plot-ready ``csv.gz`` files are ordinary exported files and contain raw-cell
coordinates, selected biological annotations, and the raw-cell-to-metacell map.
"""

from __future__ import annotations

import argparse
import csv
import os
from dataclasses import dataclass
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
DEFAULT_ROOT = HERE.parents[1]


@dataclass(frozen=True)
class DatasetFiles:
    raw_h5ad: str
    mapping_csv: str
    metacell_h5ad: str


DATASETS = {
    "GSE": DatasetFiles(
        "data/原始数据/GSE.h5ad",
        "data/metacells/GSE/cell_to_metacell.csv",
        "data/metacell_inputs/GSE_metacell.h5ad",
    ),
    "GSE193460": DatasetFiles(
        "data/原始数据/GSE193460.h5ad",
        "data/metacells/GSE193460/cell_to_metacell.csv",
        "data/metacell_inputs/GSE193460_metacell.h5ad",
    ),
    "GSE245582": DatasetFiles(
        "data/原始数据/GSE245582.h5ad",
        "data/metacells/GSE245582/cell_to_metacell.csv",
        "data/metacell_inputs/GSE245582_metacell.h5ad",
    ),
    "xenium_breast": DatasetFiles(
        "data/原始数据/xenium_breast.h5ad",
        "data/metacells/xenium_breast/cell_to_metacell.csv",
        "data/metacell_inputs/xenium_breast_metacell.h5ad",
    ),
    "xenium_lung": DatasetFiles(
        "data/原始数据/xenium_lung.h5ad",
        "data/metacells/xenium_lung/cell_to_metacell.csv",
        "data/metacell_inputs/xenium_lung_metacell.h5ad",
    ),
    "xenium_melanoma": DatasetFiles(
        "data/原始数据/xenium_melanoma.h5ad",
        "data/metacells/xenium_melanoma/cell_to_metacell.csv",
        "data/metacell_inputs/xenium_melanoma_metacell.h5ad",
    ),
    "xenium_pancreatic": DatasetFiles(
        "data/原始数据/xenium_pancreatic.h5ad",
        "data/metacells/xenium_pancreatic/cell_to_metacell.csv",
        "data/metacell_inputs/xenium_pancreatic_metacell.h5ad",
    ),
}

ANNOTATION_COLUMNS = (
    "cell_type",
    "cell_type_coarse",
    "cell_type_fine",
    "sample",
    "timepoint",
    "slice",
    "batch",
    "model",
    "perturbation",
)


def hardlink(source: Path, target: Path) -> str:
    if target.exists():
        if os.path.samefile(source, target):
            return "existing_hardlink"
        raise FileExistsError(f"Target already exists and is not the source: {target}")
    os.link(source, target)
    return "hardlink"


def add_coordinates(frame: pd.DataFrame, key: str, values: np.ndarray) -> None:
    array = np.asarray(values)
    if array.ndim != 2:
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


def export_plot_table(raw_h5ad: Path, mapping_csv: Path, output: Path) -> dict[str, object]:
    data = ad.read_h5ad(raw_h5ad, backed="r")
    try:
        frame = pd.DataFrame({"cell_id": data.obs_names.astype(str)})
        available_obsm = list(data.obsm.keys())
        for key in ("spatial", "X_umap", "X_pca"):
            if key in data.obsm:
                add_coordinates(frame, key, data.obsm[key])
        for column in ANNOTATION_COLUMNS:
            if column in data.obs:
                frame[column] = data.obs[column].astype(str).to_numpy()

        mapping = pd.read_csv(mapping_csv, usecols=["cell_id", "metacell"])
        mapping["cell_id"] = mapping["cell_id"].astype(str)
        frame = frame.merge(mapping, how="left", on="cell_id", validate="one_to_one")
        missing_mapping = int(frame["metacell"].isna().sum())
        frame.to_csv(
            output,
            index=False,
            encoding="utf-8",
            compression={"method": "gzip", "compresslevel": 4, "mtime": 0},
        )
        return {
            "n_cells": int(data.n_obs),
            "n_genes": int(data.n_vars),
            "raw_obsm": ";".join(available_obsm),
            "has_raw_cell_umap": "X_umap" in available_obsm,
            "missing_metacell_mapping": missing_mapping,
            "plot_table_columns": ";".join(frame.columns),
        }
    finally:
        data.file.close()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", default=str(DEFAULT_ROOT))
    parser.add_argument(
        "--outdir",
        default="data/raw_cell_dense_embedding_bundle",
    )
    parser.add_argument(
        "--links-only",
        action="store_true",
        help="Create source hard links and manifest without exporting csv.gz tables.",
    )
    args = parser.parse_args()

    root = Path(args.project_root).resolve()
    outdir = (root / args.outdir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    manifest_rows: list[dict[str, object]] = []

    for name, files in DATASETS.items():
        print(f"[DATASET] {name}", flush=True)
        dataset_dir = outdir / name
        dataset_dir.mkdir(parents=True, exist_ok=True)
        raw_h5ad = root / files.raw_h5ad
        mapping_csv = root / files.mapping_csv
        metacell_h5ad = root / files.metacell_h5ad
        for source in (raw_h5ad, mapping_csv, metacell_h5ad):
            if not source.exists():
                raise FileNotFoundError(source)

        link_states = {
            "raw_h5ad_link": hardlink(raw_h5ad, dataset_dir / "raw_cells.h5ad"),
            "mapping_link": hardlink(
                mapping_csv, dataset_dir / "cell_to_metacell.csv"
            ),
            "metacell_h5ad_link": hardlink(
                metacell_h5ad, dataset_dir / "metacells_80.h5ad"
            ),
        }
        plot_table = dataset_dir / "raw_cell_dense_coordinates.csv.gz"
        if args.links_only:
            info = {
                "n_cells": "",
                "n_genes": "",
                "raw_obsm": "",
                "has_raw_cell_umap": "",
                "missing_metacell_mapping": "",
                "plot_table_columns": "",
            }
        else:
            info = export_plot_table(raw_h5ad, mapping_csv, plot_table)

        manifest_rows.append(
            {
                "dataset": name,
                **info,
                "raw_h5ad_source": files.raw_h5ad,
                "mapping_source": files.mapping_csv,
                "metacell_h5ad_source": files.metacell_h5ad,
                "bundle_raw_h5ad": f"{name}/raw_cells.h5ad",
                "bundle_mapping": f"{name}/cell_to_metacell.csv",
                "bundle_metacell_h5ad": f"{name}/metacells_80.h5ad",
                "plot_ready_table": (
                    f"{name}/raw_cell_dense_coordinates.csv.gz"
                    if not args.links_only
                    else ""
                ),
                **link_states,
            }
        )
        print(
            f"[OK] {name}: cells={info['n_cells']}, "
            f"obsm={info['raw_obsm']}, raw UMAP={info['has_raw_cell_umap']}",
            flush=True,
        )

    manifest_path = outdir / "bundle_manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest_rows[0]))
        writer.writeheader()
        writer.writerows(manifest_rows)
    print(f"[DONE] {outdir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
