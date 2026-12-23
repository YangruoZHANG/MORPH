#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Create vivid graph-constrained cluster maps for every CB_figure dataset.

This generalizes ``make_xenium_breast_spatial_cluster_map.py`` without changing
its clustering recipe: aggregate raw-cell expression to the saved 80
metacells, constrain Ward clustering by the root-0 final tree plus local
expression neighbours, spatially order C1..C17, then project the labels back
to every raw cell.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import anndata as ad
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

import make_spatial_latent_case_series as latent


DATASETS = [
    "GSE193460",
    "GSE245582",
    "xenium_breast",
    "xenium_lung",
    "xenium_melanoma",
    "xenium_pancreatic",
]

DISPLAY_NAMES = {
    "GSE193460": "GSE193460",
    "GSE245582": "GSE245582",
    "xenium_breast": "Xenium Breast",
    "xenium_lung": "Xenium Lung",
    "xenium_melanoma": "Xenium Melanoma",
    "xenium_pancreatic": "Xenium Pancreatic",
    "GSE": "Pooled GSE",
}

SOURCE_CELL_PATHS = {
    "GSE": Path("data/GSE.h5ad"),
    "GSE193460": Path("data/GSE193460(1).h5ad"),
    "GSE245582": Path("data/GSE245582.h5ad"),
    "xenium_breast": Path(
        "algorithms/spatial_cell_annotator/output_breast_merge/annotated_data.h5ad"
    ),
    "xenium_lung": Path(
        "algorithms/spatial_cell_annotator/output_lung_merge/annotated_data.h5ad"
    ),
    "xenium_melanoma": Path(
        "algorithms/spatial_cell_annotator/output_melanoma_merge/annotated_data.h5ad"
    ),
    "xenium_pancreatic": Path(
        "algorithms/spatial_cell_annotator/output_pancreatic_merge/annotated_data.h5ad"
    ),
}

BIO_LABEL_RENAMES = {
    "T_cell": "T cell",
    "B_cell": "B cell",
    "NK_cell": "NK cell",
    "Tumor_Epithelial": "Tumor/epithelial",
    "Stem_Progenitor": "Stem/progenitor",
    "Eosinophil_Basophil": "Eos./basophil",
    "Endothelial_Pericyte": "Endothelial/pericyte",
}


def cluster_palette(n_clusters: int) -> list[str]:
    """The saturated/interleaved tab20 palette used by the approved breast map."""
    tab20 = plt.get_cmap("tab20")
    order = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 1, 3, 5, 7, 9, 11, 13]
    if n_clusters > len(order):
        order.extend(index for index in range(20) if index not in order)
    return [
        "#{:02x}{:02x}{:02x}".format(
            *[int(round(channel * 255)) for channel in tab20(index % 20)[:3]]
        )
        for index in order[:n_clusters]
    ]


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
        "domain",
    ]:
        if column in obs:
            return column
    return None


def readable_biology_label(value: Any) -> str:
    raw = str(value).strip()
    if raw in BIO_LABEL_RENAMES:
        return BIO_LABEL_RENAMES[raw]
    return raw.replace("_", " ").replace("  ", " ")


def summarize_cluster_biology(values: np.ndarray) -> dict[str, Any]:
    series = pd.Series(values, dtype=str)
    series = series[~series.str.lower().isin({"", "nan", "none"})]
    counts = series.value_counts()
    if counts.empty:
        return {
            "dominant": "Unknown",
            "dominant_fraction": np.nan,
            "second": "",
            "second_fraction": np.nan,
            "biological_label": "Unknown",
        }
    fractions = counts / counts.sum()
    dominant = readable_biology_label(counts.index[0])
    dominant_fraction = float(fractions.iloc[0])
    second = readable_biology_label(counts.index[1]) if len(counts) > 1 else ""
    second_fraction = float(fractions.iloc[1]) if len(counts) > 1 else 0.0
    if dominant_fraction >= 0.65:
        display = dominant
    elif dominant_fraction >= 0.45:
        display = f"{dominant}-rich"
    elif second and dominant_fraction + second_fraction >= 0.65:
        display = f"{dominant}/{second}"
    else:
        display = f"Mixed: {dominant}/{second}" if second else f"{dominant}-mixed"
    return {
        "dominant": dominant,
        "dominant_fraction": dominant_fraction,
        "second": second,
        "second_fraction": second_fraction,
        "biological_label": display,
    }


def spatially_order_labels(
    raw_labels: np.ndarray,
    meta_xy: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    centroids = latent.aggregate_supernode_coordinates(meta_xy, raw_labels, weights)
    x_rank = (centroids[:, 0] - np.nanmin(centroids[:, 0])) / max(
        float(np.ptp(centroids[:, 0])), 1e-8
    )
    y_rank = (centroids[:, 1] - np.nanmin(centroids[:, 1])) / max(
        float(np.ptp(centroids[:, 1])), 1e-8
    )
    order = np.argsort(y_rank + 0.35 * x_rank)
    mapping = {int(raw): int(display) for display, raw in enumerate(order)}
    return np.asarray([mapping[int(label)] for label in raw_labels], dtype=int)


def add_scale_bar(ax: plt.Axes, xy: np.ndarray, name: str) -> None:
    finite = xy[np.isfinite(xy).all(axis=1)]
    low = np.nanpercentile(finite, 0.5, axis=0)
    high = np.nanpercentile(finite, 99.5, axis=0)
    width, height = high - low
    length = 0.065 * width
    x0 = low[0] + 0.055 * width
    y0 = low[1] + 0.055 * height
    ax.plot([x0, x0 + length], [y0, y0], color="#252525", lw=2.2, solid_capstyle="butt", zorder=20)
    label = "500 μm" if name.startswith("xenium_") else "spatial scale"
    ax.text(x0 + length / 2, y0 + 0.014 * height, label, ha="center", va="bottom",
            fontsize=7.2, color="#353535", zorder=20)


def setup_spatial(ax: plt.Axes, xy: np.ndarray) -> None:
    finite = xy[np.isfinite(xy).all(axis=1)]
    low = np.nanpercentile(finite, 0.25, axis=0)
    high = np.nanpercentile(finite, 99.75, axis=0)
    span = np.maximum(high - low, 1e-6)
    ax.set_xlim(low[0] - 0.02 * span[0], high[0] + 0.02 * span[0])
    ax.set_ylim(low[1] - 0.02 * span[1], high[1] + 0.02 * span[1])
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color("#D0CCC7")
        spine.set_linewidth(0.7)


def resolved_label_positions(
    centroids: np.ndarray,
    xy: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Greedily separate cluster labels in normalized spatial coordinates."""
    finite = xy[np.isfinite(xy).all(axis=1)]
    low = np.nanpercentile(finite, 0.25, axis=0)
    high = np.nanpercentile(finite, 99.75, axis=0)
    span = np.maximum(high - low, 1e-6)
    normalized = (centroids - low) / span
    output = normalized.copy()
    moved = np.zeros(len(centroids), dtype=bool)
    candidates = [
        (0.000, 0.000),
        (0.000, 0.085),
        (0.000, -0.085),
        (0.035, 0.125),
        (-0.035, -0.125),
        (-0.035, 0.125),
        (0.035, -0.125),
        (0.070, 0.170),
        (-0.070, -0.170),
        (-0.070, 0.170),
        (0.070, -0.170),
    ]
    placed: list[np.ndarray] = []
    valid_indices = np.flatnonzero(np.isfinite(normalized).all(axis=1))
    for index in valid_indices[np.argsort(normalized[valid_indices, 0])]:
        base = normalized[index]
        selected = base
        for dx, dy in candidates:
            candidate = np.clip(base + np.array([dx, dy]), [0.01, 0.03], [0.99, 0.97])
            if all(
                not (abs(candidate[0] - prior[0]) < 0.060 and abs(candidate[1] - prior[1]) < 0.090)
                for prior in placed
            ):
                selected = candidate
                break
        output[index] = selected
        moved[index] = bool(np.linalg.norm(selected - base) > 0.01)
        placed.append(selected)
    return low + output * span, moved


def load_cluster_inputs(
    root: Path,
    name: str,
    n_clusters: int,
) -> dict[str, Any]:
    final_root = root / "outputs" / "final_all7_metacell_trees_20260628"
    run_dir = final_root / "trees_v6_cmi_e" / f"{name}_metacell"
    meta_path = final_root / "metacell_inputs" / f"{name}_metacell.h5ad"
    mapping_path = final_root / "metacells" / name / "cell_to_metacell.csv"
    cell_path = root / SOURCE_CELL_PATHS[name]
    for path in [run_dir, meta_path, mapping_path, cell_path]:
        if not path.exists():
            raise FileNotFoundError(path)

    meta = ad.read_h5ad(meta_path)
    edges = pd.read_csv(run_dir / "final_selected_backbone_tree_edges.csv")
    cell = ad.read_h5ad(cell_path, backed="r")
    try:
        expression, cell_meta_index, _ = latent.aggregate_metacell_expression(
            cell,
            meta.obs_names.astype(str),
            mapping_path,
        )
        cell_xy = get_spatial(cell).astype(np.float32)
        annotation_col = annotation_column(cell.obs)
        cell_annotation = (
            cell.obs[annotation_col].astype(str).to_numpy()
            if annotation_col
            else np.repeat("", cell.n_obs)
        )
    finally:
        cell.file.close()

    case = SimpleNamespace(meta=meta, expression=expression, edges=edges)
    raw_labels = latent.graph_constrained_supernodes(
        case,
        root_pos=0,
        n_supernodes=n_clusters,
    )
    weights = (
        np.asarray(meta.obs["n_cells"], dtype=float)
        if "n_cells" in meta.obs
        else np.ones(meta.n_obs, dtype=float)
    )
    meta_xy = get_spatial(meta)
    labels = spatially_order_labels(raw_labels, meta_xy, weights)
    cell_cluster = np.full(len(cell_xy), -1, dtype=int)
    mapped = cell_meta_index >= 0
    cell_cluster[mapped] = labels[cell_meta_index[mapped]]
    return {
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
        "cell_path": cell_path,
        "mapping_path": mapping_path,
    }


def make_cluster_map(
    root: Path,
    out_root: Path,
    name: str,
    n_clusters: int,
    dpi: int,
    supplementary: bool = False,
) -> list[Path]:
    data = load_cluster_inputs(root, name, n_clusters)
    colors = cluster_palette(n_clusters)
    cell_xy = data["cell_xy"]
    cell_cluster = data["cell_cluster"]
    mapped = data["mapped"]
    labels = data["labels"]

    dataset_dir = (
        out_root / "_supplementary" / name
        if supplementary
        else out_root / name
    )
    stages = dataset_dir / "stages"
    stages.mkdir(parents=True, exist_ok=True)

    x_span = float(np.ptp(cell_xy[:, 0]))
    y_span = float(np.ptp(cell_xy[:, 1]))
    spatial_ratio = y_span / max(x_span, 1e-9)
    figure_width = 12.2
    figure_height = 1.55 + min(9.0, max(2.25, 9.4 * spatial_ratio))
    fig, ax = plt.subplots(figsize=(figure_width, figure_height))
    ax.scatter(
        cell_xy[~mapped, 0],
        cell_xy[~mapped, 1],
        s=0.30,
        color="#D8D5D1",
        alpha=0.24,
        linewidth=0,
        rasterized=True,
        zorder=0,
    )
    for cluster in range(n_clusters):
        selected = cell_cluster == cluster
        ax.scatter(
            cell_xy[selected, 0],
            cell_xy[selected, 1],
            s=0.48,
            color=colors[cluster],
            alpha=0.88,
            linewidth=0,
            rasterized=True,
            zorder=1,
        )

    cell_centroids = np.full((n_clusters, 2), np.nan)
    summary_rows = []
    biological_labels: list[str] = []
    for cluster in range(n_clusters):
        cell_mask = cell_cluster == cluster
        meta_mask = labels == cluster
        if cell_mask.any():
            cell_centroids[cluster] = np.nanmedian(cell_xy[cell_mask], axis=0)
        elif meta_mask.any():
            cell_centroids[cluster] = np.nanmedian(data["meta_xy"][meta_mask], axis=0)
        biology = summarize_cluster_biology(data["cell_annotation"][cell_mask])
        biological_labels.append(str(biology["biological_label"]))
        summary_rows.append(
            {
                "dataset": name,
                "cluster": f"C{cluster + 1}",
                "n_cells": int(cell_mask.sum()),
                "cell_fraction": float(cell_mask.mean()),
                "n_metacells": int(meta_mask.sum()),
                "dominant_cell_state": biology["dominant"],
                "dominant_cell_state_fraction": biology["dominant_fraction"],
                "second_cell_state": biology["second"],
                "second_cell_state_fraction": biology["second_fraction"],
                "biological_label": biology["biological_label"],
                "centroid_x": float(cell_centroids[cluster, 0]),
                "centroid_y": float(cell_centroids[cluster, 1]),
            }
        )

    label_positions, moved = resolved_label_positions(cell_centroids, cell_xy)
    for cluster in range(n_clusters):
        if not np.isfinite(cell_centroids[cluster]).all():
            continue
        arrowprops = (
            dict(arrowstyle="-", color=colors[cluster], lw=0.65, alpha=0.8)
            if moved[cluster]
            else None
        )
        ax.annotate(
            f"C{cluster + 1}\n{biological_labels[cluster]}",
            xy=cell_centroids[cluster],
            xytext=label_positions[cluster],
            textcoords="data",
            ha="center",
            va="center",
            fontsize=6.4,
            fontweight="bold",
            color="#272522",
            bbox=dict(
                boxstyle="round,pad=0.18",
                facecolor="white",
                edgecolor=colors[cluster],
                linewidth=0.95,
                alpha=0.92,
            ),
            arrowprops=arrowprops,
            zorder=10,
        )

    add_scale_bar(ax, cell_xy, name)
    setup_spatial(ax, cell_xy)
    fig.suptitle(
        f"Graph-Constrained Super-Metacell Clusters on the {DISPLAY_NAMES[name]} Spatial Section",
        fontsize=15.5,
        fontweight="bold",
        color="#333333",
        y=0.988,
    )
    fig.text(
        0.5,
        0.947,
        f"The {n_clusters}-cluster aggregation uses expression similarity and final-tree neighbour connectivity.",
        ha="center",
        va="top",
        fontsize=9.2,
        color="#716B66",
    )
    handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=colors[cluster],
            markeredgecolor="none",
            markersize=6,
            label=f"C{cluster + 1} · {biological_labels[cluster]}",
        )
        for cluster in range(n_clusters)
    ]
    ax.legend(
        handles=handles,
        title="Graph-constrained cluster",
        loc="center left",
        bbox_to_anchor=(1.005, 0.5),
        ncol=1 if n_clusters <= 18 else 2,
        frameon=False,
        fontsize=6.7,
        title_fontsize=8.2,
        borderaxespad=0.0,
    )
    fig.text(
        0.07,
        0.032,
        "Cluster IDs are display-ordered by spatial centroid. Biological labels are assigned post hoc and are not used for clustering.",
        fontsize=7.3,
        color="#716B66",
    )
    fig.subplots_adjust(left=0.065, right=0.855, top=0.905, bottom=0.075)

    base = stages / "02A_graph_constrained_clusters"
    output_paths = []
    for suffix in ["png", "pdf", "svg"]:
        path = base.with_suffix(f".{suffix}")
        fig.savefig(path, dpi=dpi if suffix == "png" else None, bbox_inches="tight", facecolor="white")
        output_paths.append(path)
        print(f"[SAVE] {path}", flush=True)
    plt.close(fig)

    summary_path = stages / "02A_graph_constrained_cluster_summary.csv"
    pd.DataFrame(summary_rows).to_csv(summary_path, index=False, encoding="utf-8-sig")
    output_paths.append(summary_path)
    print(f"[SAVE] {summary_path}", flush=True)
    return output_paths


def update_dataset_readme(dataset_dir: Path) -> None:
    readme = dataset_dir / "README.md"
    existing = readme.read_text(encoding="utf-8") if readme.is_file() else ""
    note = (
        "\n## Clustering versus biological annotation\n\n"
        "- `stages/02A_graph_constrained_clusters.*` is the actual graph-constrained clustering result (C1–C17).\n"
        "- The biological text appended to each cluster is assigned after clustering from its cell-label composition; labels do not enter the clustering model.\n"
        "- `stages/02B_cell_state_annotation.*` is the biological cell-state annotation.\n"
        "- `stages/02_cell_state_clusters.*` is retained only as a legacy alias of 02B.\n"
    )
    if "## Clustering versus biological annotation" not in existing:
        readme.write_text(existing.rstrip() + "\n" + note, encoding="utf-8")


def copy_cell_state_aliases(dataset_dir: Path) -> None:
    stages = dataset_dir / "stages"
    for suffix in ["png", "pdf", "svg"]:
        source = stages / f"02_cell_state_clusters.{suffix}"
        target = stages / f"02B_cell_state_annotation.{suffix}"
        if source.is_file() and not target.is_file():
            target.write_bytes(source.read_bytes())
            print(f"[COPY] {target}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--outdir", type=Path, default=Path("outputs/CB_figure"))
    parser.add_argument("--n-clusters", type=int, default=17)
    parser.add_argument("--dpi", type=int, default=350)
    parser.add_argument("--include-pooled-gse", action="store_true")
    parser.add_argument("--datasets", nargs="*", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = args.project_root.resolve()
    out_root = args.outdir if args.outdir.is_absolute() else root / args.outdir
    selected = args.datasets or DATASETS
    if args.include_pooled_gse and "GSE" not in selected:
        selected = list(selected) + ["GSE"]
    latent.set_style()
    for name in selected:
        supplementary = name == "GSE"
        make_cluster_map(
            root,
            out_root,
            name,
            n_clusters=args.n_clusters,
            dpi=args.dpi,
            supplementary=supplementary,
        )
        dataset_dir = out_root / ("_supplementary" if supplementary else "") / name
        copy_cell_state_aliases(dataset_dir)
        update_dataset_readme(dataset_dir)
    print(f"[DONE] cluster maps written to {out_root}", flush=True)


if __name__ == "__main__":
    main()
