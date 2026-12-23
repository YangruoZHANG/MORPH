#!/usr/bin/env python3
"""Build a lung-based Figure 1 candidate in the preferred legacy layout."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse

from audit_and_select_realdata_display_embedding import (
    ROOT_COLORS,
    draw_embedding,
    draw_skeleton,
    draw_spatial,
    load_dataset,
    root_cmap,
    setup_style,
)
from make_figure1_current_results_legacy_style import (
    _benchmark_long_tables,
    draw_balance,
    draw_benchmark_heatmap,
    draw_metric_violins,
)
from nicheforest_viz_common import save_figure, section_title, sha256
from build_unified_lung_root_balanced_embedding import (
    FORMAL_CLUSTERS,
    draw_t0_panel,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "可视化"))
from make_v7_4_6_current_clusters_legacy_three_panel import (  # noqa: E402
    categorical_raster,
    cluster_positions,
    composition_tables,
    draw_color_strip,
    draw_composition_heatmap,
    draw_purity_bar,
    draw_spatial_panel,
    embedding_limits,
    get_cluster_colors,
    load_dataset as load_cluster_dataset,
    panel_title,
    set_axis_frame,
)


CLUSTER_BUNDLE = Path("NicheForest_v7_4_6_all7_reproduction_bundle")
CLUSTER_DENSE = Path(
    "outputs/v7_4_7_legacy_visualization_adapter/outputs/raw_cell_dense_embedding_bundle"
)
ROOT_LABELS = {
    "R0": "R0: tumor / epithelial",
    "R1": "R1: lymphoid",
    "R2": "R2: myeloid",
}
MARKERS = {
    "R0": ["EPCAM", "EGFR", "ERBB2", "KRT7"],
    "R1": ["CD3D", "TRAC", "CCL5", "NKG7"],
    "R2": ["AIF1", "CD68", "MRC1", "FCGR1A"],
}


def unified_cluster_labels(project: Path, raw: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    mapping = pd.read_csv(project / FORMAL_CLUSTERS)
    mapping = mapping.set_index(mapping["cell"].astype(str))
    labels = mapping.reindex(raw["cell_id"].astype(str))["cluster"]
    if labels.isna().any():
        raise ValueError("Unified raw display does not align with frozen formal clusters")
    labels = labels.astype(str)
    ordered = sorted(labels.unique(), key=lambda value: int("".join(x for x in value if x.isdigit())))
    lookup = {label: index for index, label in enumerate(ordered)}
    return labels.map(lookup).to_numpy(int), ordered


def draw_unified_cluster_embedding(
    ax: plt.Axes,
    raw: pd.DataFrame,
    labels: np.ndarray,
    cluster_labels: list[str],
) -> None:
    xy = raw[["display_1", "display_2"]].to_numpy(float)
    n_clusters = len(cluster_labels)
    colors = get_cluster_colors(n_clusters)
    xlim, ylim = embedding_limits(xy)
    raster, extent = categorical_raster(xy, labels, n_clusters, xlim, ylim, 560, 1.7, 0.57)
    ax.imshow(raster, extent=extent, origin="lower", interpolation="bilinear", aspect="auto")
    rng = np.random.default_rng(20260815)
    for cluster in range(n_clusters):
        idx = np.flatnonzero(labels == cluster)
        if len(idx) > 6000:
            idx = rng.choice(idx, 6000, replace=False)
        ax.scatter(xy[idx, 0], xy[idx, 1], s=0.16, c=colors[cluster], alpha=0.34,
                   linewidths=0, rasterized=True, zorder=2)
    for index, position in enumerate(cluster_positions(xy, labels, n_clusters)):
        if np.isfinite(position).all():
            ax.text(position[0], position[1], cluster_labels[index], ha="center", va="center",
                    fontsize=4.5, fontweight="bold", color="#202124",
                    bbox={"boxstyle": "round,pad=0.10", "facecolor": "white",
                          "edgecolor": colors[index], "linewidth": 0.60, "alpha": 0.91},
                    zorder=8)
    ax.set_xlim(*xlim); ax.set_ylim(*ylim)
    ax.set_aspect("equal", adjustable="box")
    set_axis_frame(ax)
    ax.set_xlabel("Frozen T0 progression", fontsize=6.2, labelpad=1)
    ax.set_ylabel("Frozen branch lane", fontsize=6.2, labelpad=1)
    panel_title(ax, "b", "T0-aligned forest map")


def marker_profile(data: dict) -> pd.DataFrame:
    adata = data["adata"]
    genes = [gene for root_id in ["R0", "R1", "R2"] for gene in MARKERS[root_id]]
    missing = sorted(set(genes) - set(adata.var_names.astype(str)))
    if missing:
        raise ValueError(f"Marker genes absent from lung panel: {missing}")
    x = adata[:, genes].X
    x = x.toarray() if sparse.issparse(x) else np.asarray(x)
    position = pd.Series(np.arange(adata.n_obs), index=adata.obs_names.astype(str))
    rows = []
    for root_id, part in data["nodes"].groupby("root_id", sort=True):
        ids = part.drop_duplicates("unit_id")["unit_id"].astype(str).map(position).to_numpy(int)
        rows.append(pd.Series(np.log1p(x[ids]).mean(axis=0), index=genes, name=str(root_id)))
    frame = pd.DataFrame(rows)
    standard = (frame - frame.mean(axis=0)) / frame.std(axis=0, ddof=0).replace(0, 1)
    return standard


def draw_marker_heatmap(ax: plt.Axes, profile: pd.DataFrame) -> None:
    values = profile.reindex(["R0", "R1", "R2"]).to_numpy(float)
    image = ax.imshow(values, cmap="RdBu_r", vmin=-1.5, vmax=1.5, aspect="auto")
    ax.set_xticks(np.arange(profile.shape[1]))
    ax.set_xticklabels(profile.columns, rotation=90, fontsize=5.4)
    ax.set_yticks(np.arange(3))
    ax.set_yticklabels(["R0\ntumor / epithelial", "R1\nlymphoid", "R2\nmyeloid"], fontsize=6.2)
    for row in range(values.shape[0]):
        for column in range(values.shape[1]):
            ax.text(column, row, f"{values[row, column]:+.1f}", ha="center", va="center",
                    fontsize=4.4, color="white" if abs(values[row, column]) > 0.85 else "#20252A")
    ax.set_title("c  Root marker profiles", loc="left", fontsize=8, fontweight="bold", pad=4)
    for side in ["top", "right", "bottom", "left"]:
        ax.spines[side].set_visible(False)
    colorbar = ax.figure.colorbar(image, ax=ax, fraction=0.045, pad=0.025)
    colorbar.set_label("root-wise z score", fontsize=6)
    colorbar.ax.tick_params(labelsize=5.5)


def make_figure(project: Path, package_root: Path, output: Path) -> Path:
    data = load_dataset(project, "xenium_lung")
    embedding_path = project / (
        "outputs/NicheForest_paper_final_figures_20260815/Embedding_Audit/"
        "xenium_lung_topology_aligned_metacell_embedding.csv"
    )
    embedding = pd.read_csv(embedding_path).set_index("unit_id").reindex(data["adata"].obs_names)
    coords = embedding[["display_1", "display_2"]].to_numpy(float)
    raw_path = project / (
        "outputs/NicheForest_paper_final_figures_20260815/Embedding_Audit/"
        "xenium_lung_topology_aligned_raw_cell_embedding.csv.gz"
    )
    raw_display = pd.read_csv(raw_path)
    cluster_data = load_cluster_dataset(project / CLUSTER_BUNDLE, project / CLUSTER_DENSE, "xenium_lung")
    composition, purity, _cluster_summary = composition_tables(cluster_data)
    raw_cluster, cluster_labels = unified_cluster_labels(project, raw_display)
    profile = marker_profile(data)
    long, means, delta = _benchmark_long_tables(package_root)

    fig = plt.figure(figsize=(15.8, 12.75), dpi=300, facecolor="white")
    outer = fig.add_gridspec(
        3, 1, height_ratios=[0.98, 1.05, 0.70], hspace=0.34,
        left=0.025, right=0.988, top=0.978, bottom=0.070,
    )

    gs_a = outer[0].subgridspec(1, 3, width_ratios=[1.46, 1.22, 1.22], wspace=0.18)
    ax_a_spatial = fig.add_subplot(gs_a[0, 0])
    ax_a_embedding = fig.add_subplot(gs_a[0, 1])
    comp = gs_a[0, 2].subgridspec(3, 1, height_ratios=[0.10, 0.17, 0.73], hspace=0.20)
    ax_strip = fig.add_subplot(comp[0, 0])
    ax_purity = fig.add_subplot(comp[1, 0])
    ax_composition = fig.add_subplot(comp[2, 0])
    draw_spatial_panel(ax_a_spatial, cluster_data)
    draw_unified_cluster_embedding(ax_a_embedding, raw_display, raw_cluster, cluster_labels)
    draw_color_strip(ax_strip, cluster_labels)
    draw_purity_bar(ax_purity, purity)
    draw_composition_heatmap(ax_composition, composition, fig)
    panel_title(ax_a_spatial, "a", f"Xenium lung: spatial projection of current formal clusters (k={len(cluster_labels)})")
    ax_strip.text(-0.11, 1.72, "c", transform=ax_strip.transAxes, fontsize=12,
                  fontweight="bold", color="#202124")
    ax_strip.text(0, 1.72, "Post-hoc formal-compartment composition",
                  transform=ax_strip.transAxes, fontsize=9.4, fontweight="semibold", color="#202124")
    section_title(fig, [ax_a_spatial, ax_a_embedding, ax_strip], "A", "Graph-constrained metacell states")

    gs_b = outer[1].subgridspec(1, 3, width_ratios=[1.28, 1.08, 0.84], wspace=0.23)
    axes_b = [fig.add_subplot(gs_b[0, index]) for index in range(3)]
    draw_spatial(axes_b[0], data, "a  Spatial pseudotime")
    draw_t0_panel(axes_b[1], data, raw_display, coords)
    axes_b[1].set_title("b  T0-aligned forest map", loc="left", fontsize=8, fontweight="bold")
    draw_marker_heatmap(axes_b[2], profile)
    section_title(fig, axes_b, "B", "Frozen branch-scale T0 trajectories")

    spatial_box = axes_b[0].get_position()
    gap = 0.007
    width = (spatial_box.width - 2 * gap) / 3
    y = spatial_box.y0 - 0.025
    for index, root_id in enumerate(["R0", "R1", "R2"]):
        x = spatial_box.x0 + index * (width + gap)
        strip = fig.add_axes([x, y, width, 0.007])
        strip.imshow(np.linspace(0, 1, 256)[None, :], aspect="auto",
                     cmap=root_cmap(ROOT_COLORS[root_id]), vmin=0, vmax=1)
        strip.set_axis_off()
        fig.text(x + width / 2, y + 0.010, ROOT_LABELS[root_id], ha="center", va="bottom",
                 fontsize=5.5, color=ROOT_COLORS[root_id], fontweight="bold")
        fig.text(x, y - 0.003, "early", ha="left", va="top", fontsize=4.8, color="#7F8993")
        fig.text(x + width, y - 0.003, "late", ha="right", va="top", fontsize=4.8, color="#7F8993")

    gs_c = outer[2].subgridspec(1, 3, width_ratios=[1.05, 1.72, 0.93], wspace=0.25)
    ax_heat = fig.add_subplot(gs_c[0, 0])
    draw_benchmark_heatmap(ax_heat, means)
    violin_axes = draw_metric_violins(gs_c[0, 1], long)
    ax_balance = fig.add_subplot(gs_c[0, 2])
    draw_balance(ax_balance, long)
    section_title(fig, [ax_heat, *violin_axes, ax_balance], "C", "Current frozen benchmark evidence")
    box = violin_axes[0].get_position()
    fig.text(box.x0, box.y1 + 0.022, "b  Dataset-wise score distributions",
             ha="left", va="bottom", fontsize=8, fontweight="bold")

    stem = output / "Figure1_xenium_lung_topology_aligned_legacy_style_final"
    save_figure(fig, stem, dpi=300, tiff=True)
    plt.close(fig)

    embedding.reset_index().to_csv(output / "SOURCE_DATA_Figure1_lung_selected_embedding.csv", index=False)
    profile.to_csv(output / "SOURCE_DATA_Figure1_lung_root_marker_profiles.csv")
    data["nodes"].to_csv(output / "SOURCE_DATA_Figure1_lung_T0_nodes.csv", index=False)
    data["state_edges"].to_csv(output / "SOURCE_DATA_Figure1_lung_T0_state_edges.csv", index=False)
    long.to_csv(output / "SOURCE_DATA_Figure1_lung_current_benchmark_long.csv", index=False)
    means.to_csv(output / "SOURCE_DATA_Figure1_lung_current_benchmark_means.csv", index=False)
    delta.to_csv(output / "SOURCE_DATA_Figure1_lung_P4_paired_delta.csv", index=False)
    pd.DataFrame([{
        "panel": "A-a/A-c", "asset": str(project / CLUSTER_BUNDLE),
        "sha256": "generated_from_frozen_tables",
        "reuse_reason": "frozen formal clusters, spatial coordinates, and composition retained",
    }, {
        "panel": "A-b/B-b", "asset": str(embedding_path), "sha256": sha256(embedding_path),
        "reuse_reason": "one shared topology-aligned display coordinate system; frozen tau0 defines progression and frozen branch_id defines branch lanes",
    }]).to_csv(output / "SOURCE_DATA_Figure1_lung_asset_provenance.csv", index=False)
    return stem.with_suffix(".png")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--package-root", type=Path,
        default=Path("outputs/NicheForest_current_frozen_complete_package_20260812"),
    )
    parser.add_argument(
        "--output", type=Path,
        default=Path("outputs/NicheForest_paper_final_figures_20260815/Main_Figures"),
    )
    args = parser.parse_args()
    setup_style()
    project = args.project_root.resolve()
    package = (project / args.package_root).resolve() if not args.package_root.is_absolute() else args.package_root.resolve()
    output = (project / args.output).resolve() if not args.output.is_absolute() else args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    print(make_figure(project, package, output))


if __name__ == "__main__":
    main()
