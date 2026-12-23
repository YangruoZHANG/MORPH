#!/usr/bin/env python
"""Compare two-dimensional projections for selected NicheForest case studies."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import spearmanr
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import pairwise_distances, r2_score
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.neighbors import KNeighborsRegressor, NearestNeighbors
from sklearn.preprocessing import StandardScaler


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import make_paper_figures_revised as revised  # noqa: E402
import make_spatial_latent_case_series as latent  # noqa: E402


METHOD_ORDER = [
    "Senior UMAP",
    "PCA1/2",
    "PCA best-2",
    "NMF best-2",
    "Signature best-2",
    "Diffusion map",
]


def graph_constrained_supernodes(
    case: latent.CaseData,
    root_pos: int,
    n_supernodes: int = 20,
) -> np.ndarray:
    """Merge neighbouring, expression-similar metacells for display only."""

    n_nodes = case.meta.n_obs
    target = min(max(8, n_supernodes), n_nodes - 1)
    variable = np.nanstd(case.expression, axis=0) > 1e-7
    expression = latent.zscore(case.expression[:, variable], axis=0)
    features = PCA(
        n_components=min(10, expression.shape[0] - 1, expression.shape[1]),
        random_state=7,
    ).fit_transform(expression)

    connectivity = sparse.lil_matrix((n_nodes, n_nodes), dtype=np.int8)
    root_edges = case.edges.loc[
        pd.to_numeric(case.edges["root_pos"], errors="coerce") == root_pos
    ]
    for row in root_edges.itertuples(index=False):
        u, v = int(row.source), int(row.target)
        connectivity[u, v] = 1
        connectivity[v, u] = 1

    # Add two expression-neighbour links so isolated nodes do not force
    # arbitrary connected-component completion.
    neighbour_indices = NearestNeighbors(
        n_neighbors=min(3, n_nodes)
    ).fit(features).kneighbors(return_distance=False)
    for node, neighbours in enumerate(neighbour_indices):
        for neighbour in neighbours[1:]:
            connectivity[node, int(neighbour)] = 1
            connectivity[int(neighbour), node] = 1
    connectivity.setdiag(1)

    model = AgglomerativeClustering(
        n_clusters=target,
        linkage="ward",
        connectivity=connectivity.tocsr(),
    )
    return model.fit_predict(features).astype(int)


def coarse_display_data(
    coordinates: np.ndarray,
    pt: np.ndarray,
    labels: np.ndarray,
    weights: np.ndarray,
    backbone: pd.DataFrame,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
    groups = np.unique(labels)
    group_lookup = {int(group): index for index, group in enumerate(groups)}
    coarse_xy = np.full((len(groups), 2), np.nan)
    coarse_pt = np.full(len(groups), np.nan)
    coarse_weight = np.zeros(len(groups))
    for group in groups:
        target = group_lookup[int(group)]
        mask = labels == group
        local_weights = np.maximum(weights[mask], 1)
        coarse_xy[target] = np.average(coordinates[mask], axis=0, weights=local_weights)
        finite = mask & np.isfinite(pt)
        if finite.any():
            coarse_pt[target] = np.average(
                pt[finite], weights=np.maximum(weights[finite], 1)
            )
        coarse_weight[target] = float(np.sum(local_weights))

    edge_rank: Dict[Tuple[int, int], int] = {}
    for row in backbone.itertuples(index=False):
        source = group_lookup[int(labels[int(row.source)])]
        target = group_lookup[int(labels[int(row.target)])]
        if source == target:
            continue
        key = tuple(sorted((source, target)))
        edge_rank[key] = min(edge_rank.get(key, 999), int(row.path_rank))
    coarse_edges = pd.DataFrame(
        [
            {"source": source, "target": target, "path_rank": rank}
            for (source, target), rank in edge_rank.items()
        ]
    )
    return coarse_xy, coarse_pt, coarse_weight, coarse_edges


def diffusion_map(expression: np.ndarray, n_components: int = 2) -> np.ndarray:
    variable = np.nanstd(expression, axis=0) > 1e-7
    x = latent.zscore(expression[:, variable], axis=0)
    distances = pairwise_distances(x, metric="euclidean")
    sorted_distances = np.sort(distances, axis=1)
    k = min(10, max(3, len(x) - 1))
    sigma = float(np.nanmedian(sorted_distances[:, k]))
    sigma = max(sigma, 1e-6)
    kernel = np.exp(-(distances ** 2) / (2 * sigma ** 2))
    np.fill_diagonal(kernel, 0.0)
    density = np.maximum(kernel.sum(axis=1), 1e-12)
    normalized_kernel = kernel / np.sqrt(density[:, None] * density[None, :])
    degree = np.maximum(normalized_kernel.sum(axis=1), 1e-12)
    symmetric = normalized_kernel / np.sqrt(degree[:, None] * degree[None, :])
    eigenvalues, eigenvectors = np.linalg.eigh(symmetric)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]
    coordinates = eigenvectors[:, 1 : n_components + 1] * eigenvalues[1 : n_components + 1]
    return np.asarray(coordinates, dtype=float)


def best_candidate_pair(
    case: latent.CaseData,
    pt: np.ndarray,
    prefix: str,
) -> Tuple[np.ndarray, str]:
    candidates = []
    for key, vector in case.candidate_vectors.items():
        if not key.startswith(prefix):
            continue
        valid = np.isfinite(pt) & np.isfinite(vector)
        if valid.sum() < 15:
            continue
        rho = spearmanr(pt[valid], vector[valid]).statistic
        candidates.append((abs(float(rho)), key, np.asarray(vector, dtype=float)))
    candidates.sort(reverse=True, key=lambda item: item[0])
    if len(candidates) < 2:
        raise RuntimeError(f"Not enough candidates for {case.name}: {prefix}")
    first, second = candidates[:2]
    coordinates = np.column_stack([first[2], second[2]])
    first_name = str(case.candidate_metadata[first[1]]["display_name"])
    second_name = str(case.candidate_metadata[second[1]]["display_name"])
    return coordinates, f"{first_name} / {second_name}"


def all_projections(
    case: latent.CaseData,
    root_pos: int,
) -> Dict[str, Tuple[np.ndarray, str, str]]:
    pt = case.pseudotime[root_pos]
    variable = np.nanstd(case.expression, axis=0) > 1e-7
    x = latent.zscore(case.expression[:, variable], axis=0)
    pca = PCA(n_components=min(10, x.shape[0] - 1, x.shape[1]), random_state=7)
    pca_scores = pca.fit_transform(x)
    senior_umap, umap_method = revised.get_embedding(case.meta)
    pca_best, pca_names = best_candidate_pair(case, pt, "pca:")
    nmf_best, nmf_names = best_candidate_pair(case, pt, "nmf:")
    signature_best, signature_names = best_candidate_pair(case, pt, "sig:")
    return {
        "Senior UMAP": (np.asarray(senior_umap, dtype=float), "UMAP1 / UMAP2", umap_method),
        "PCA1/2": (np.asarray(pca_scores[:, :2], dtype=float), "PC1 / PC2", "standard"),
        "PCA best-2": (pca_best, pca_names, "screened from PC1-10"),
        "NMF best-2": (nmf_best, nmf_names, "screened from NMF1-6"),
        "Signature best-2": (
            signature_best,
            signature_names,
            "screened from measured signatures",
        ),
        "Diffusion map": (
            diffusion_map(case.expression),
            "DC1 / DC2",
            "Gaussian diffusion kernel",
        ),
    }


def projection_metrics(
    dataset: str,
    root_pos: int,
    method: str,
    coordinates: np.ndarray,
    pt: np.ndarray,
    axis_names: str,
    selection_note: str,
) -> Dict[str, object]:
    valid = np.isfinite(pt) & np.all(np.isfinite(coordinates), axis=1)
    x = StandardScaler().fit_transform(coordinates[valid])
    y = pt[valid]
    axis_rhos = [abs(float(spearmanr(y, x[:, col]).statistic)) for col in range(2)]
    folds = KFold(n_splits=5, shuffle=True, random_state=7)
    model = KNeighborsRegressor(
        n_neighbors=min(8, max(3, len(y) // 8)),
        weights="distance",
        p=2,
    )
    predicted = cross_val_predict(model, x, y, cv=folds)
    cv_rho = float(spearmanr(y, predicted).statistic)
    cv_r2 = float(r2_score(y, predicted))

    neighbours = NearestNeighbors(n_neighbors=min(7, len(y))).fit(x)
    indices = neighbours.kneighbors(return_distance=False)[:, 1:]
    neighbour_mae = float(np.mean(np.abs(y[:, None] - y[indices])))
    pair_distance = pairwise_distances(x)
    pair_pt = np.abs(y[:, None] - y[None, :])
    upper = np.triu_indices(len(y), k=1)
    distance_rho = float(spearmanr(pair_distance[upper], pair_pt[upper]).statistic)
    return {
        "dataset": dataset,
        "root_pos": root_pos,
        "method": method,
        "axis_names": axis_names,
        "selection_note": selection_note,
        "n_metacells": int(len(y)),
        "best_coordinate_abs_rho": max(axis_rhos),
        "cv_pseudotime_spearman": cv_rho,
        "cv_pseudotime_r2": cv_r2,
        "knn_pseudotime_mae": neighbour_mae,
        "distance_vs_pseudotime_difference_rho": distance_rho,
    }


def plot_projection(
    ax,
    case: latent.CaseData,
    root_pos: int,
    coordinates: np.ndarray,
    backbone: pd.DataFrame,
    metric: Dict[str, object],
    axis_names: str,
    letter: str,
    method: str,
    first_row: bool,
    coarse_labels: np.ndarray | None = None,
) -> None:
    pt = case.pseudotime[root_pos]
    display_coordinates = coordinates
    display_pt = pt
    display_backbone = backbone
    display_sizes = np.full(len(pt), 27.0)
    root_node = case.root_indices[root_pos]
    display_root = root_node
    if coarse_labels is not None:
        weights = (
            np.asarray(case.meta.obs["n_cells"], dtype=float)
            if "n_cells" in case.meta.obs
            else np.ones(case.meta.n_obs)
        )
        (
            display_coordinates,
            display_pt,
            coarse_weights,
            display_backbone,
        ) = coarse_display_data(coordinates, pt, coarse_labels, weights, backbone)
        display_sizes = 38 + 75 * np.sqrt(
            coarse_weights / max(np.nanmax(coarse_weights), 1)
        )
        display_root = int(coarse_labels[root_node])

    valid = np.isfinite(display_pt) & np.all(
        np.isfinite(display_coordinates), axis=1
    )
    ax.scatter(
        display_coordinates[valid, 0],
        display_coordinates[valid, 1],
        s=display_sizes[valid],
        c=display_pt[valid],
        cmap=latent.PT_CMAP,
        vmin=0,
        vmax=1,
        alpha=0.84,
        edgecolor="white",
        linewidth=0.45,
        zorder=3,
    )
    if not display_backbone.empty:
        ranks = sorted(
            display_backbone["path_rank"].astype(int).unique(), reverse=True
        )
    else:
        ranks = []
    for rank in ranks:
        subset = display_backbone.loc[
            display_backbone["path_rank"].astype(int) == rank
        ]
        for row in subset.itertuples(index=False):
            u, v = int(row.source), int(row.target)
            if valid[u] and valid[v]:
                ax.plot(
                    [display_coordinates[u, 0], display_coordinates[v, 0]],
                    [display_coordinates[u, 1], display_coordinates[v, 1]],
                    color=latent.EDGE,
                    lw=1.65 if rank == 0 else 0.9,
                    alpha=0.85 if rank == 0 else 0.45,
                    zorder=2,
                )
    ax.scatter(
        display_coordinates[display_root, 0],
        display_coordinates[display_root, 1],
        marker="*",
        s=145,
        facecolor=latent.root_color(root_pos),
        edgecolor=latent.EDGE,
        linewidth=0.8,
        zorder=8,
    )
    ax.text(
        0.02,
        0.98,
        letter,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=11.5,
        fontweight="bold",
    )
    ax.text(
        0.98,
        0.04,
        f"CV ρ={float(metric['cv_pseudotime_spearman']):.2f}\n"
        f"kNN Δt={float(metric['knn_pseudotime_mae']):.2f}",
        transform=ax.transAxes,
        va="bottom",
        ha="right",
        fontsize=6.5,
        bbox=dict(boxstyle="round,pad=0.24", facecolor="white", edgecolor="#D5D0CB", alpha=0.88),
    )
    ax.text(
        0.5,
        0.01,
        axis_names,
        transform=ax.transAxes,
        va="bottom",
        ha="center",
        fontsize=5.7,
        color=latent.MUTED,
    )
    if first_row:
        ax.set_title(method, fontsize=9.2, fontweight="bold", pad=6)
    if coarse_labels is not None:
        ax.text(
            0.98,
            0.98,
            f"n={len(np.unique(coarse_labels))}",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=6.1,
            color=latent.MUTED,
        )
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color("#D7D2CD")
        spine.set_linewidth(0.65)


def save_figure(fig, out_dir: Path, stem: str) -> None:
    fig.savefig(out_dir / f"{stem}.png", dpi=350, bbox_inches="tight", facecolor="white")
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def update_manifest(out_dir: Path, datasets: List[str]) -> None:
    path = out_dir / "figure_manifest_compact.csv"
    manifest = pd.read_csv(path) if path.exists() else pd.DataFrame()
    if not manifest.empty and "figure_name" in manifest:
        manifest = manifest.loc[
            manifest["figure_name"]
            != "FigS_2D_projection_comparison_coarse"
        ]
    row = pd.DataFrame(
        [
            {
                "figure_name": "FigS_2D_projection_comparison_coarse",
                "dataset": "; ".join(datasets),
                "panels": "Senior UMAP, conventional PCA1/2, trajectory-aligned PCA, NMF, signature and diffusion-map 2D projections",
                "change": "Display-only aggregation to 20 graph-constrained super-metacells; statistics remain based on all 80 metacells.",
                "main_or_supplement": "supplementary",
            }
        ]
    )
    pd.concat([manifest, row], ignore_index=True).to_csv(
        path, index=False, encoding="utf-8-sig"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", default=".")
    parser.add_argument(
        "--out-dir",
        default="outputs/paper_figures/publication_submission_compact",
    )
    parser.add_argument("--coarse-nodes", type=int, default=20)
    args = parser.parse_args()
    root = Path(args.project_root).resolve()
    out_dir = (root / args.out_dir).resolve()
    selected = pd.read_csv(out_dir / "latent_axis_selected_cases.csv")

    latent.set_style()
    fig, axes = plt.subplots(len(selected), len(METHOD_ORDER), figsize=(15.8, 7.3))
    fig.suptitle(
        f"Coarse 2D projections of NicheForest trajectories ({args.coarse_nodes} super-metacells)",
        fontsize=16,
        fontweight="bold",
        y=0.985,
    )
    metrics: List[Dict[str, object]] = []
    letters = iter("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    loaded_cases: Dict[str, latent.CaseData] = {}
    for row_index, selected_row in selected.iterrows():
        dataset = str(selected_row["dataset"])
        root_pos = int(selected_row["root_pos"])
        print(f"[LOAD] {dataset}", flush=True)
        case = latent.load_case(root, dataset)
        loaded_cases[dataset] = case
        backbone = latent.simplified_backbone(case, root_pos)
        coarse_labels = graph_constrained_supernodes(
            case, root_pos, n_supernodes=args.coarse_nodes
        )
        projections = all_projections(case, root_pos)
        pt = case.pseudotime[root_pos]
        fig.text(
            0.014,
            0.80 - 0.31 * row_index,
            dataset.replace("xenium_", "Xenium "),
            rotation=90,
            fontsize=10.5,
            fontweight="bold",
            va="center",
        )
        for col_index, method in enumerate(METHOD_ORDER):
            coordinates, axis_names, note = projections[method]
            metric = projection_metrics(
                dataset, root_pos, method, coordinates, pt, axis_names, note
            )
            metrics.append(metric)
            plot_projection(
                axes[row_index, col_index],
                case,
                root_pos,
                coordinates,
                backbone,
                metric,
                axis_names,
                next(letters),
                method,
                row_index == 0,
                coarse_labels=coarse_labels,
            )

    cax = fig.add_axes([0.77, 0.035, 0.17, 0.013])
    mpl.colorbar.ColorbarBase(
        cax, cmap=latent.PT_CMAP, norm=mpl.colors.Normalize(0, 1), orientation="horizontal"
    )
    cax.set_title("NicheForest pseudotime", fontsize=6.7, pad=2)
    cax.tick_params(labelsize=6)
    fig.text(
        0.045,
        0.025,
        "Points and lines are display-aggregated graph-constrained super-metacells; CV statistics use all "
        "80 original metacells. Best-2 panels are exploratory and dimension-screened.",
        fontsize=6.6,
        color=latent.MUTED,
    )
    fig.subplots_adjust(
        left=0.045,
        right=0.99,
        top=0.91,
        bottom=0.09,
        wspace=0.11,
        hspace=0.16,
    )
    save_figure(fig, out_dir, "FigS_2D_projection_comparison_coarse")

    metric_frame = pd.DataFrame(metrics)
    metric_frame.to_csv(
        out_dir / "two_dimensional_projection_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )
    summary = (
        metric_frame.groupby("method", as_index=False)
        .agg(
            mean_cv_spearman=("cv_pseudotime_spearman", "mean"),
            min_cv_spearman=("cv_pseudotime_spearman", "min"),
            mean_cv_r2=("cv_pseudotime_r2", "mean"),
            mean_knn_pseudotime_mae=("knn_pseudotime_mae", "mean"),
            mean_distance_rho=("distance_vs_pseudotime_difference_rho", "mean"),
        )
        .assign(
            method_order=lambda frame: frame["method"].map(
                {name: index for index, name in enumerate(METHOD_ORDER)}
            )
        )
        .sort_values("method_order")
        .drop(columns="method_order")
    )
    summary.to_csv(
        out_dir / "two_dimensional_projection_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    update_manifest(out_dir, selected["dataset"].astype(str).tolist())
    print(summary.to_string(index=False), flush=True)
    print(f"[DONE] {out_dir}", flush=True)


if __name__ == "__main__":
    main()
