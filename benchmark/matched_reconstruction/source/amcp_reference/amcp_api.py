from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import h5py
import numpy as np

try:
    from .sequential_causal_potential_msf import run
except ImportError:  # Direct import when this folder is placed on sys.path.
    from sequential_causal_potential_msf import run


DEFAULT_TIME_COLUMNS = ("timepoint", "T0", "time")
METHOD_SUBDIR = "sequential_causal_potential_msf"


def validate_h5ad(path: str | Path) -> dict[str, object]:
    """Validate the minimum AMCP input contract without loading the full matrix."""

    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    with h5py.File(path, "r") as handle:
        missing = []
        if "obsm/spatial" not in handle:
            missing.append("obsm/spatial")
        if "X" not in handle and "layers/log_normalized" not in handle:
            missing.append("X or layers/log_normalized")
        if "var" not in handle:
            missing.append("var")
        if missing:
            raise ValueError("H5AD is missing required fields: " + ", ".join(missing))

        spatial = np.asarray(handle["obsm/spatial"][()])
        if spatial.ndim != 2 or spatial.shape[1] < 2:
            raise ValueError("obsm/spatial must have shape (n_observations, >=2)")
        var = handle["var"]
        if "gene_name" not in var and "_index" not in var:
            raise ValueError("var must contain gene_name or _index")
        matrix = handle["layers/log_normalized"] if "layers/log_normalized" in handle else handle["X"]
        matrix_shape = tuple(int(value) for value in matrix.attrs["shape"]) if isinstance(matrix, h5py.Group) else matrix.shape
        if len(matrix_shape) != 2 or matrix_shape[0] != spatial.shape[0]:
            raise ValueError(f"Expression/spatial row mismatch: {matrix_shape} vs {spatial.shape}")
        obs_columns = sorted(handle["obs"].keys()) if "obs" in handle else []
        return {
            "path": str(path),
            "n_observations": int(spatial.shape[0]),
            "n_genes": int(matrix_shape[1]),
            "spatial_dimensions": int(spatial.shape[1]),
            "obs_columns": obs_columns,
            "has_pca": "obsm/X_pca" in handle,
        }


def find_roots(
    h5ad: str | Path,
    output_dir: str | Path,
    *,
    dataset_name: str | None = None,
    cluster_threshold: float = 1.5,
    time_columns: Sequence[str] = DEFAULT_TIME_COLUMNS,
) -> dict[str, Path]:
    """Run AMCP-Root 2.0 on one H5AD and return its primary output paths."""

    info = validate_h5ad(h5ad)
    source = Path(str(info["path"]))
    name = dataset_name or source.stem
    if not name.strip():
        raise ValueError("dataset_name cannot be empty")
    if float(cluster_threshold) <= 0:
        raise ValueError("cluster_threshold must be positive")
    output = Path(output_dir).expanduser().resolve()
    config = {
        "name": name,
        "h5ad": source,
        "cluster_threshold": float(cluster_threshold),
        "time_columns": tuple(time_columns),
    }
    run([config], output)
    method_dir = output / name / METHOD_SUBDIR
    return {
        "method_dir": method_dir,
        "selected_roots": method_dir / "selected_roots.csv",
        "root_scores": method_dir / "sequential_root_scores.csv",
        "root_map": method_dir / "root_map.png",
        "metadata": method_dir / "method_metadata.json",
        "summary": output / "sequential_method_summary.csv",
    }


def find_roots_batch(
    datasets: Sequence[Mapping[str, object]],
    output_dir: str | Path,
) -> list[dict[str, Path]]:
    """Run several datasets together so the package-level summary contains all rows."""

    configs = []
    for item in datasets:
        info = validate_h5ad(Path(str(item["h5ad"])))
        name = str(item.get("dataset") or Path(str(info["path"])).stem)
        cluster_threshold = float(item.get("cluster_threshold", 1.5))
        if cluster_threshold <= 0:
            raise ValueError(f"cluster_threshold must be positive for {name}")
        time_columns = item.get("time_columns", DEFAULT_TIME_COLUMNS)
        configs.append(
            {
                "name": name,
                "h5ad": Path(str(info["path"])),
                "cluster_threshold": cluster_threshold,
                "time_columns": tuple(time_columns),
            }
        )
    output = Path(output_dir).expanduser().resolve()
    run(configs, output)
    return [
        {
            "method_dir": output / str(config["name"]) / METHOD_SUBDIR,
            "selected_roots": output / str(config["name"]) / METHOD_SUBDIR / "selected_roots.csv",
            "root_scores": output / str(config["name"]) / METHOD_SUBDIR / "sequential_root_scores.csv",
            "summary": output / "sequential_method_summary.csv",
        }
        for config in configs
    ]
