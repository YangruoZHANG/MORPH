#!/usr/bin/env python3
"""Build visualization-only embeddings selected against frozen A0 trajectories.

The frozen trajectory graph is never modified.  Frozen A0 representative
components are used only to score candidate two-dimensional views.  Biological
labels are not used for fitting or selection.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse as sp
from scipy.stats import spearmanr
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.manifold import trustworthiness
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


DATASETS = [
    "GSE",
    "GSE193460",
    "GSE245582",
    "xenium_breast",
    "xenium_lung",
    "xenium_melanoma",
    "xenium_pancreatic",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_engine(project: Path):
    path = (
        project
        / "algorithm"
        / "可视化"
        / "visualize_pancreatic_truth_first_full_sequence.py"
    )
    spec = importlib.util.spec_from_file_location("legacy_umap_selection", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import embedding engine: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def run_dir_for(project: Path, dataset: str) -> Path:
    # This retained read-only run contains the same metacell universe and raw
    # cell mapping used by the frozen A0 layer for all seven datasets.
    return project / "outputs" / "tme_v7_4_3_3_anchor_bridge_all7" / dataset


def robust_rank(values: pd.Series, larger_is_better: bool) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce")
    if numeric.notna().sum() <= 1 or numeric.nunique(dropna=True) <= 1:
        return pd.Series(np.full(len(values), 0.5), index=values.index)
    return numeric.rank(method="average", pct=True, ascending=larger_is_better)


def formal_display_inputs(
    project: Path,
    dataset: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    tree_dir = project / "outputs" / "v7_8_1_frozen_formal_tree_inputs" / dataset
    direction_dir = project / "outputs" / "v7_8_1_frozen_direction" / dataset
    representatives = pd.read_csv(
        project
        / "outputs"
        / "v7_8_1_frozen_formal_tree_inputs"
        / "ALL7_FROZEN_A0_REPRESENTATIVE_COMPONENTS.csv"
    )
    representatives = representatives[
        representatives["dataset"].astype(str).eq(dataset)
    ].copy()
    mst = pd.read_csv(tree_dir / "COMPONENT_MST_EDGES.csv")
    keep = representatives[
        ["root_cluster", "component_id", "component_hash"]
    ].drop_duplicates()
    edges = mst.merge(
        keep,
        on=["root_cluster", "component_id", "component_hash"],
        how="inner",
        validate="many_to_one",
    )
    u = pd.read_csv(tree_dir / "U_BY_NODE.csv")
    roots = [column[2:] for column in u.columns if column.startswith("U_")]
    root_to_pos = {root: index for index, root in enumerate(roots)}
    edges["root_pos"] = edges["root_cluster"].astype(str).map(root_to_pos)
    edges = edges.rename(columns={"edge_cost": "weight"})
    if edges["root_pos"].isna().any():
        raise ValueError(f"{dataset}: representative edge root cannot be mapped")
    edges["root_pos"] = edges["root_pos"].astype(int)

    domains = pd.read_csv(
        project
        / "NicheForest_v7_4_6_all7_reproduction_bundle"
        / "data"
        / dataset
        / "biological_node_domains.csv"
    )
    name_to_id = dict(
        zip(domains["node_name"].astype(str), domains["node_id"].astype(int))
    )
    anchors = pd.read_csv(tree_dir / "ROOT_ANCHOR_SETS.csv")
    anchors["node_id"] = anchors["anchor_metacell"].astype(str).map(name_to_id)
    if anchors["node_id"].isna().any():
        raise ValueError(f"{dataset}: exact anchor mapping failed")
    anchors["node_id"] = anchors["node_id"].astype(int)
    anchor_rows = []
    for root in roots:
        sub = anchors[anchors["root_cluster"].astype(str).eq(root)].copy()
        sub = sub.sort_values(
            ["cluster_mass_weight", "node_id"],
            ascending=[False, True],
            kind="stable",
        )
        if sub.empty:
            raise ValueError(f"{dataset}/{root}: no exact anchor")
        anchor_rows.append(
            {
                "root_pos": root_to_pos[root],
                "root_cluster": root,
                "root_index": int(sub.iloc[0]["node_id"]),
            }
        )
    root_frame = pd.DataFrame(anchor_rows)
    node_pt = pd.read_csv(
        direction_dir / "NODE_PSEUDOTIME_BY_ROOT_COMPONENT.csv"
    ).merge(
        keep,
        on=["root_cluster", "component_id", "component_hash"],
        how="inner",
        validate="many_to_one",
    )
    return edges, root_frame, node_pt, u


def current_meta_coordinates(
    project: Path,
    dataset: str,
    n_meta: int,
) -> tuple[np.ndarray, pd.DataFrame]:
    dense_path = (
        project
        / "data"
        / "raw_cell_dense_embedding_bundle"
        / dataset
        / "raw_cell_dense_coordinates.csv.gz"
    )
    dense = pd.read_csv(dense_path)
    if not {"umap_1", "umap_2"}.issubset(dense.columns):
        raise KeyError(f"{dataset}: current dense table has no UMAP")
    mapping = pd.read_csv(
        project
        / "NicheForest_v7_4_6_all7_reproduction_bundle"
        / "data"
        / dataset
        / "cell_to_metacell.csv"
    ).sort_values("cell_index")
    domains = pd.read_csv(
        project
        / "NicheForest_v7_4_6_all7_reproduction_bundle"
        / "data"
        / dataset
        / "biological_node_domains.csv"
    ).sort_values("node_id")
    name_to_id = dict(
        zip(domains["node_name"].astype(str), domains["node_id"].astype(int))
    )
    meta_index = mapping["metacell_id"].astype(str).map(name_to_id)
    if meta_index.isna().any() or len(mapping) != len(dense):
        raise ValueError(f"{dataset}: dense/current metacell mapping mismatch")
    frame = pd.DataFrame(
        {
            "node_id": meta_index.astype(int).to_numpy(),
            "x": pd.to_numeric(dense["umap_1"], errors="coerce"),
            "y": pd.to_numeric(dense["umap_2"], errors="coerce"),
        }
    )
    meta = (
        frame.groupby("node_id")[["x", "y"]]
        .mean()
        .reindex(range(n_meta))
        .to_numpy(float)
    )
    if not np.isfinite(meta).all():
        raise ValueError(f"{dataset}: current UMAP metacell centroids incomplete")
    return meta, dense


def trajectory_metrics(
    coords: np.ndarray,
    edges: pd.DataFrame,
    node_pt: pd.DataFrame,
    u: pd.DataFrame,
    seed: int,
) -> dict[str, float]:
    finite = np.isfinite(coords).all(axis=1)
    low = np.nanpercentile(coords[finite], 1, axis=0)
    high = np.nanpercentile(coords[finite], 99, axis=0)
    diag = max(float(np.linalg.norm(high - low)), 1e-8)
    edge_nodes = edges[["source", "target"]].astype(int)
    lengths = np.linalg.norm(
        coords[edge_nodes["target"].to_numpy()]
        - coords[edge_nodes["source"].to_numpy()],
        axis=1,
    ) / diag
    edge_q90 = float(np.nanquantile(lengths, 0.90)) if len(lengths) else 1.0
    edge_q95 = float(np.nanquantile(lengths, 0.95)) if len(lengths) else 1.0
    continuity = float(np.mean(lengths <= 0.08)) if len(lengths) else 0.0

    rng = np.random.default_rng(seed)
    correlations = []
    for root, sub in node_pt.groupby("root_cluster", sort=True):
        values = (
            sub[["node_id", "constrained_pseudotime"]]
            .drop_duplicates("node_id")
            .dropna()
        )
        nodes = values["node_id"].astype(int).to_numpy()
        pt = values["constrained_pseudotime"].astype(float).to_numpy()
        valid = (nodes >= 0) & (nodes < len(coords))
        nodes, pt = nodes[valid], pt[valid]
        if len(nodes) < 8:
            continue
        n_pairs = min(4000, len(nodes) * (len(nodes) - 1) // 2)
        first = rng.integers(0, len(nodes), size=n_pairs * 2)
        second = rng.integers(0, len(nodes), size=n_pairs * 2)
        different = first != second
        pairs = np.column_stack(
            [
                np.minimum(first[different], second[different]),
                np.maximum(first[different], second[different]),
            ]
        )
        pairs = np.unique(pairs, axis=0)[:n_pairs]
        if len(pairs) < 10:
            continue
        delta_pt = np.abs(pt[pairs[:, 0]] - pt[pairs[:, 1]])
        delta_xy = np.linalg.norm(
            coords[nodes[pairs[:, 0]]] - coords[nodes[pairs[:, 1]]], axis=1
        )
        correlation = spearmanr(delta_pt, delta_xy, nan_policy="omit").statistic
        if np.isfinite(correlation):
            correlations.append(float(correlation))
    pseudotime_distance_correlation = (
        float(np.mean(correlations)) if correlations else 0.0
    )

    u_cols = [column for column in u.columns if column.startswith("U_")]
    winner = np.argmax(u[u_cols].to_numpy(float), axis=1)
    participating = np.unique(edge_nodes.to_numpy().ravel())
    participating = participating[
        (participating >= 0) & (participating < len(coords))
    ]
    if len(participating) > 1800:
        participating = np.sort(rng.choice(participating, 1800, replace=False))
    labels = winner[participating]
    counts = pd.Series(labels).value_counts()
    keep_labels = counts[counts >= 2].index.to_numpy()
    keep = np.isin(labels, keep_labels)
    if keep.sum() >= 10 and len(np.unique(labels[keep])) >= 2:
        root_silhouette = float(
            silhouette_score(coords[participating[keep]], labels[keep])
        )
    else:
        root_silhouette = 0.0
    return {
        "representative_edge_q90_scaled": edge_q90,
        "representative_edge_q95_scaled": edge_q95,
        "representative_edge_continuity": continuity,
        "pseudotime_distance_correlation": pseudotime_distance_correlation,
        "root_footprint_silhouette": root_silhouette,
    }


def score_candidate(
    engine,
    coords: np.ndarray,
    meta_pcs: np.ndarray,
    edges: pd.DataFrame,
    roots: pd.DataFrame,
    node_pt: pd.DataFrame,
    u: pd.DataFrame,
    seed: int,
) -> dict[str, float]:
    base = engine.score_embedding(
        coords,
        meta_pcs,
        edges,
        roots,
        seed,
        display_labels=None,
    )
    return {
        **base,
        **trajectory_metrics(coords, edges, node_pt, u, seed + 1701),
    }


def add_selection_score(scores: pd.DataFrame) -> pd.DataFrame:
    result = scores.copy()
    metrics = {
        "trustworthiness": (True, 0.18),
        "edge_crossing_rate": (False, 0.16),
        "edge_bundle_rate": (False, 0.08),
        "representative_edge_q90_scaled": (False, 0.17),
        "representative_edge_continuity": (True, 0.13),
        "pseudotime_distance_correlation": (True, 0.12),
        "display_occupancy": (True, 0.08),
        "root_separation": (True, 0.04),
        "root_footprint_silhouette": (True, 0.04),
    }
    score = np.zeros(len(result), dtype=float)
    for metric, (larger, weight) in metrics.items():
        rank_column = f"rank_{metric}"
        result[rank_column] = robust_rank(result[metric], larger)
        score += weight * result[rank_column].to_numpy(float)
    result["selection_score"] = score
    return result.sort_values(
        ["selection_score", "trustworthiness"],
        ascending=[False, False],
        kind="stable",
    ).reset_index(drop=True)


def build_pcs(
    engine,
    raw,
    mapping: pd.DataFrame,
    n_meta: int,
    args,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_cells, n_genes = raw.shape
    cell_to_meta = engine.build_mapping(mapping, n_cells, n_meta)
    rng = np.random.default_rng(args.random_state)
    fit_n = min(args.pca_fit_cells, n_cells)
    fit_idx = np.sort(rng.choice(n_cells, fit_n, replace=False))
    x_fit = engine.normalize_log1p(engine.take_rows(raw.X, fit_idx))
    if sp.issparse(x_fit):
        mean = np.asarray(x_fit.mean(axis=0)).ravel()
        variance = np.asarray(x_fit.multiply(x_fit).mean(axis=0)).ravel() - mean**2
    else:
        variance = np.nanvar(np.asarray(x_fit), axis=0)
    n_top = min(args.n_top_features, n_genes)
    features = np.sort(np.argsort(variance)[::-1][:n_top])
    x_fit = x_fit[:, features]
    n_pcs = min(args.n_pcs, x_fit.shape[1] - 1, x_fit.shape[0] - 1)
    if sp.issparse(x_fit):
        pca: Any = TruncatedSVD(
            n_components=n_pcs, random_state=args.random_state
        )
    else:
        pca = PCA(
            n_components=n_pcs,
            svd_solver="randomized",
            random_state=args.random_state,
        )
    fit_pcs = pca.fit_transform(x_fit).astype(np.float32)
    scaler = StandardScaler().fit(fit_pcs)
    cell_pcs = np.empty((n_cells, n_pcs), dtype=np.float32)
    for start in range(0, n_cells, args.expression_chunk_size):
        end = min(start + args.expression_chunk_size, n_cells)
        block = engine.normalize_log1p(raw.X[start:end, :])[:, features]
        cell_pcs[start:end] = scaler.transform(pca.transform(block)).astype(
            np.float32
        )
        print(f"[PCA] {start:,}:{end:,}", flush=True)
    meta_pcs = np.zeros((n_meta, n_pcs), dtype=np.float64)
    counts = np.bincount(cell_to_meta, minlength=n_meta).astype(float)
    np.add.at(meta_pcs, cell_to_meta, cell_pcs)
    meta_pcs = np.divide(
        meta_pcs,
        counts[:, None],
        out=np.zeros_like(meta_pcs),
        where=counts[:, None] > 0,
    ).astype(np.float32)
    return cell_pcs, meta_pcs, cell_to_meta


def run_dataset(project: Path, output: Path, dataset: str, engine, args) -> dict:
    dataset_output = output / dataset
    status_path = dataset_output / "RUN_STATUS.json"
    if args.resume and status_path.is_file():
        status = json.loads(status_path.read_text(encoding="utf-8"))
        if status.get("status") == "PASS":
            print(f"[RESUME] {dataset}: PASS", flush=True)
            return status
    dataset_output.mkdir(parents=True, exist_ok=True)
    run_dir = run_dir_for(project, dataset)
    raw_path = (
        project
        / "data"
        / "raw_cell_dense_embedding_bundle"
        / dataset
        / "raw_cells.h5ad"
    )
    meta_path = run_dir / "metacell_adata.h5ad"
    mapping = pd.read_csv(run_dir / "cell_to_metacell_mapping.csv")
    edges, roots, node_pt, u = formal_display_inputs(project, dataset)
    raw = ad.read_h5ad(raw_path, backed="r")
    meta = ad.read_h5ad(meta_path, backed="r")
    try:
        n_cells = raw.n_obs
        n_meta = meta.n_obs
        if int(edges[["source", "target"]].to_numpy().max()) >= n_meta:
            raise ValueError(f"{dataset}: frozen edge node exceeds metacell universe")
        current_coords, current_dense = current_meta_coordinates(
            project, dataset, n_meta
        )
        cell_pcs, meta_pcs, cell_to_meta = build_pcs(
            engine, raw, mapping, n_meta, args
        )
        rows = [
            {
                "config": "current_display",
                "n_neighbors": np.nan,
                "min_dist": np.nan,
                "dim_1": 1,
                "dim_2": 2,
                "candidate_type": "current_baseline",
                **score_candidate(
                    engine,
                    current_coords,
                    meta_pcs,
                    edges,
                    roots,
                    node_pt,
                    u,
                    args.random_state + 13,
                ),
            }
        ]
        os.environ.setdefault(
            "NUMBA_CACHE_DIR",
            str(project / "tmp" / "numba_cache_v781"),
        )
        from umap import UMAP

        configs = [
            (min(int(nn), max(2, n_meta - 1)), float(md))
            for nn in args.umap_neighbors
            for md in args.umap_min_dist
        ]
        configs = list(dict.fromkeys(configs))
        models: dict[str, Any] = {}
        embeddings: dict[str, np.ndarray] = {}
        for config_index, (neighbors, min_dist) in enumerate(configs):
            key = f"nn{neighbors}_md{min_dist:g}"
            print(
                f"[UMAP] {dataset} {key} n_meta={n_meta:,}",
                flush=True,
            )
            reducer = UMAP(
                n_components=args.umap_components,
                n_neighbors=neighbors,
                min_dist=min_dist,
                metric="euclidean",
                random_state=args.random_state + config_index,
                low_memory=True,
                verbose=False,
            )
            embedding = np.asarray(
                reducer.fit_transform(meta_pcs), dtype=np.float32
            )
            models[key] = reducer
            embeddings[key] = embedding
            for dim_1 in range(args.umap_components):
                for dim_2 in range(dim_1 + 1, args.umap_components):
                    coords = embedding[:, [dim_1, dim_2]]
                    rows.append(
                        {
                            "config": key,
                            "n_neighbors": neighbors,
                            "min_dist": min_dist,
                            "dim_1": dim_1 + 1,
                            "dim_2": dim_2 + 1,
                            "candidate_type": "new_frozen_A0_candidate",
                            **score_candidate(
                                engine,
                                coords,
                                meta_pcs,
                                edges,
                                roots,
                                node_pt,
                                u,
                                args.random_state
                                + 101 * config_index
                                + 7 * dim_1
                                + dim_2,
                            ),
                        }
                    )
        scores = add_selection_score(pd.DataFrame(rows))
        best = scores.iloc[0]
        current = scores[scores["candidate_type"].eq("current_baseline")].iloc[0]
        best_key = str(best["config"])
        dims = [int(best["dim_1"]) - 1, int(best["dim_2"]) - 1]
        if str(best["candidate_type"]) == "current_baseline":
            meta_umap = current_coords.astype(np.float32)
            raw_umap = current_dense[["umap_1", "umap_2"]].to_numpy(
                dtype=np.float32
            )
            print("[SELECT] retained current coordinates on frozen-A0 objective", flush=True)
        else:
            meta_umap = embeddings[best_key][:, dims]
            reducer = models[best_key]
            raw_umap = np.empty((n_cells, 2), dtype=np.float32)
            for start in range(0, n_cells, args.umap_transform_chunk_size):
                end = min(start + args.umap_transform_chunk_size, n_cells)
                transformed = np.asarray(
                    reducer.transform(cell_pcs[start:end]), dtype=np.float32
                )
                raw_umap[start:end] = transformed[:, dims]
                print(f"[TRANSFORM] {start:,}:{end:,}", flush=True)

        raw_frame = pd.DataFrame(
            {
                "cell_index": np.arange(n_cells, dtype=int),
                "cell_id": raw.obs_names.astype(str).to_numpy(),
                "metacell_index": cell_to_meta,
                "umap_1": raw_umap[:, 0],
                "umap_2": raw_umap[:, 1],
            }
        )
        meta_frame = pd.DataFrame(
            {
                "node_id": np.arange(n_meta, dtype=int),
                "node_name": [f"MC{index:04d}" for index in range(n_meta)],
                "umap_1": meta_umap[:, 0],
                "umap_2": meta_umap[:, 1],
            }
        )
        raw_frame.to_csv(
            dataset_output / f"{dataset}_raw_cells_selected_umap.csv.gz",
            index=False,
            compression={"method": "gzip", "compresslevel": 4, "mtime": 0},
        )
        meta_frame.to_csv(
            dataset_output / f"{dataset}_metacells_selected_umap.csv",
            index=False,
            encoding="utf-8-sig",
        )
        scores.to_csv(
            dataset_output / "FROZEN_A0_UMAP_CANDIDATE_SCORES.csv",
            index=False,
            encoding="utf-8-sig",
        )
        current_dense["umap_1"] = raw_umap[:, 0]
        current_dense["umap_2"] = raw_umap[:, 1]
        current_dense.to_csv(
            dataset_output / "raw_cell_dense_coordinates.csv.gz",
            index=False,
            compression={"method": "gzip", "compresslevel": 4, "mtime": 0},
        )
        selection = {
            "dataset": dataset,
            "status": "PASS",
            "visualization_only": True,
            "selection_uses_biological_labels": False,
            "selection_uses_frozen_A0_representative_components": True,
            "selected_config": best_key,
            "selected_components_one_based": [
                int(best["dim_1"]),
                int(best["dim_2"]),
            ],
            "selected_candidate_type": str(best["candidate_type"]),
            "coordinates_changed": str(best["candidate_type"])
            != "current_baseline",
            "selected_score": float(best["selection_score"]),
            "current_score_on_same_objective": float(current["selection_score"]),
            "score_delta_vs_current": float(
                best["selection_score"] - current["selection_score"]
            ),
            "selected_metrics": {
                key: float(best[key])
                for key in [
                    "trustworthiness",
                    "edge_crossing_rate",
                    "edge_bundle_rate",
                    "representative_edge_q90_scaled",
                    "representative_edge_continuity",
                    "pseudotime_distance_correlation",
                    "display_occupancy",
                    "root_separation",
                    "root_footprint_silhouette",
                ]
            },
            "current_metrics": {
                key: float(current[key])
                for key in [
                    "trustworthiness",
                    "edge_crossing_rate",
                    "edge_bundle_rate",
                    "representative_edge_q90_scaled",
                    "representative_edge_continuity",
                    "pseudotime_distance_correlation",
                    "display_occupancy",
                    "root_separation",
                    "root_footprint_silhouette",
                ]
            },
            "frozen_A0_modified": False,
            "formal_representative_edges_scored": int(len(edges)),
            "formal_root_systems": int(len(roots)),
            "input_A0_sha256": sha256(
                project
                / "outputs"
                / "v7_8_1_exact_mapping_generic_relation_layer_FROZEN"
                / "A0_TRAJECTORY_EDGES_READONLY.csv"
            ),
        }
        (dataset_output / "UMAP_SELECTION.json").write_text(
            json.dumps(selection, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        status_path.write_text(
            json.dumps(selection, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return selection
    finally:
        raw.file.close()
        meta.file.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "outputs/v7_8_1_frozen_A0_trajectory_aware_embedding"
        ),
    )
    parser.add_argument("--datasets", nargs="+", default=DATASETS)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--n-top-features", type=int, default=500)
    parser.add_argument("--n-pcs", type=int, default=30)
    parser.add_argument("--pca-fit-cells", type=int, default=50000)
    parser.add_argument("--expression-chunk-size", type=int, default=12000)
    parser.add_argument("--umap-components", type=int, default=4)
    parser.add_argument(
        "--umap-neighbors", type=int, nargs="+", default=[15, 30, 50]
    )
    parser.add_argument(
        "--umap-min-dist", type=float, nargs="+", default=[0.05, 0.20]
    )
    parser.add_argument("--umap-transform-chunk-size", type=int, default=20000)
    parser.add_argument("--random-state", type=int, default=20260731)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    project = args.project_root.resolve()
    output = (
        args.output_dir
        if args.output_dir.is_absolute()
        else project / args.output_dir
    )
    output.mkdir(parents=True, exist_ok=True)
    (project / "tmp" / "numba_cache_v781").mkdir(parents=True, exist_ok=True)
    engine = load_engine(project)
    statuses = []
    for dataset in args.datasets:
        print(f"[DATASET] {dataset}", flush=True)
        try:
            statuses.append(
                run_dataset(project, output, dataset, engine, args)
            )
        except Exception as exc:
            failure = {
                "dataset": dataset,
                "status": "FAIL",
                "error": f"{type(exc).__name__}: {exc}",
            }
            statuses.append(failure)
            dataset_output = output / dataset
            dataset_output.mkdir(parents=True, exist_ok=True)
            (dataset_output / "RUN_STATUS.json").write_text(
                json.dumps(failure, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            print(f"[FAIL] {dataset}: {exc}", flush=True)
    pd.DataFrame(statuses).to_csv(
        output / "ALL7_EMBEDDING_SELECTION_SUMMARY.csv",
        index=False,
        encoding="utf-8-sig",
    )
    failures = [row for row in statuses if row.get("status") != "PASS"]
    final = {
        "status": "PASS" if not failures else "PARTIAL",
        "datasets_requested": list(args.datasets),
        "datasets_completed": [
            row["dataset"] for row in statuses if row.get("status") == "PASS"
        ],
        "failures": failures,
        "visualization_only": True,
        "frozen_A0_modified": False,
    }
    (output / "RUN_STATUS.json").write_text(
        json.dumps(final, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    if failures:
        raise RuntimeError(f"Embedding failures: {failures}")
    print("[FINAL] ALL7_FROZEN_A0_TRAJECTORY_EMBEDDING_PASS", flush=True)


if __name__ == "__main__":
    main()
