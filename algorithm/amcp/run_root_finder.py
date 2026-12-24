from __future__ import annotations

import argparse
import csv
from pathlib import Path

try:
    from .amcp_api import DEFAULT_TIME_COLUMNS, find_roots, find_roots_batch, validate_h5ad
except ImportError:  # Direct script execution from this folder.
    from amcp_api import DEFAULT_TIME_COLUMNS, find_roots, find_roots_batch, validate_h5ad


def read_manifest(path: Path) -> list[dict[str, object]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    required = {"dataset", "h5ad", "n_clusters"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError("Manifest must contain dataset,h5ad,n_clusters")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Portable AMCP-Root 2.0 finder for spatial-transcriptomics H5AD files."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--h5ad", type=Path, help="One input H5AD file.")
    source.add_argument("--manifest", type=Path, help="Batch CSV with dataset,h5ad,n_clusters.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dataset-name", help="Name used in outputs for a single H5AD.")
    parser.add_argument("--n-clusters", type=int, default=64)
    parser.add_argument("--time-columns", nargs="*", default=list(DEFAULT_TIME_COLUMNS))
    parser.add_argument("--validate-only", action="store_true")
    # ── Clustering method arguments ──
    parser.add_argument(
        "--clustering-method",
        choices=["kmeans", "graph_constrained", "metacell_file"],
        default="kmeans",
        help="Clustering method: kmeans (default), graph_constrained (MetaCell-style), "
             "or metacell_file (use pre-computed MetaCell results).",
    )
    parser.add_argument(
        "--metacell-dir",
        type=Path,
        default=None,
        help="Root directory of MetaCell outputs. Required when --clustering-method=metacell_file.",
    )
    # Graph-constrained hyper-parameters
    parser.add_argument("--gc-k", type=int, default=20, help="K-nn graph size (graph_constrained).")
    parser.add_argument("--gc-n-subsamples", type=int, default=10, help="Subsampling iterations (graph_constrained).")
    parser.add_argument("--gc-min-metacell-size", type=int, default=20, help="Min community size (graph_constrained).")
    parser.add_argument("--gc-resolution", type=float, default=1.0, help="Leiden resolution (graph_constrained).")
    parser.add_argument("--gc-spatial-weight", type=float, default=0.3, help="Spatial weight for K-nn graph (graph_constrained).")
    args = parser.parse_args()

    if args.h5ad:
        info = validate_h5ad(args.h5ad)
        print("Input contract OK:", info)
        if args.validate_only:
            return
        # Validate argument consistency
        if args.clustering_method == "metacell_file" and args.metacell_dir is None:
            parser.error("--metacell-dir is required when --clustering-method=metacell_file")
        paths = find_roots(
            args.h5ad,
            args.output_dir,
            dataset_name=args.dataset_name,
            n_clusters=args.n_clusters,
            time_columns=args.time_columns,
            clustering_method=args.clustering_method,
            metacell_dir=args.metacell_dir,
            gc_k=args.gc_k,
            gc_n_subsamples=args.gc_n_subsamples,
            gc_min_metacell_size=args.gc_min_metacell_size,
            gc_resolution=args.gc_resolution,
            gc_spatial_weight=args.gc_spatial_weight,
        )
        print("Selected roots:", paths["selected_roots"])
        return

    manifest_path = args.manifest.resolve()
    rows = read_manifest(manifest_path)
    if args.clustering_method == "metacell_file" and args.metacell_dir is None:
        parser.error("--metacell-dir is required when --clustering-method=metacell_file")
    configs = []
    for row in rows:
        source_path = Path(str(row["h5ad"]))
        if not source_path.is_absolute():
            source_path = manifest_path.parent / source_path
        info = validate_h5ad(source_path)
        print(f"Input contract OK for {row['dataset']}:", info)
        if args.validate_only:
            continue
        time_columns = [value for value in str(row.get("time_columns", "")).split("|") if value]
        cfg: dict[str, object] = {
            "h5ad": source_path,
            "dataset": str(row["dataset"]),
            "n_clusters": int(row["n_clusters"]),
            "time_columns": time_columns or args.time_columns,
            "clustering_method": args.clustering_method,
        }
        if args.metacell_dir is not None:
            cfg["metacell_dir"] = str(args.metacell_dir.resolve())
        if args.clustering_method == "graph_constrained":
            cfg["gc_k"] = args.gc_k
            cfg["gc_n_subsamples"] = args.gc_n_subsamples
            cfg["gc_min_metacell_size"] = args.gc_min_metacell_size
            cfg["gc_resolution"] = args.gc_resolution
            cfg["gc_spatial_weight"] = args.gc_spatial_weight
        configs.append(cfg)
    if configs:
        paths = find_roots_batch(configs, args.output_dir)
        for item in paths:
            print("Selected roots:", item["selected_roots"])


if __name__ == "__main__":
    main()
