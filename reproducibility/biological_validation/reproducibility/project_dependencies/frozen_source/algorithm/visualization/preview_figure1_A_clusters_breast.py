#!/usr/bin/env python3
"""Redraw only Figure 1A from the frozen Xenium breast cluster assignments."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap, to_rgba


PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "algorithm" / "可视化"))
from make_v7_4_6_current_clusters_legacy_three_panel import (  # noqa: E402
    COMPARTMENT_ORDER,
    composition_tables,
    embedding_limits,
    get_cluster_colors,
    load_dataset,
    spatial_limits,
)

DATASET = "xenium_breast"
OUT = PROJECT / "outputs" / "figure1_A_cluster_redesign_xenium_breast"
ROOT_CLUSTERS = {"C13", "C00", "C21"}
COMPARTMENT_COLORS = {
    "Tumor / epithelial": "#bf5864",
    "Lymphoid": "#4d68ae",
    "Myeloid": "#8a69aa",
    "Endothelial / vascular": "#4c9ea8",
    "Stromal / fibroblast": "#c48c48",
    "Perivascular / smooth muscle": "#78964d",
    "Unknown": "#adb4bb",
}


def clean_map(ax, xlim, ylim, equal=True):
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    if equal:
        ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def show_cluster_map(ax, xy, labels, cluster_names, colors, selected, *, spatial):
    finite = np.isfinite(xy).all(axis=1)
    xlim, ylim = (spatial_limits(xy) if spatial else embedding_limits(xy))
    inside = (finite & (xy[:, 0] >= xlim[0]) & (xy[:, 0] <= xlim[1])
              & (xy[:, 1] >= ylim[0]) & (xy[:, 1] <= ylim[1]))
    rgba = np.asarray([to_rgba(color, alpha=.79 if spatial else .82)
                       for color in colors])
    ax.scatter(xy[inside, 0], xy[inside, 1], s=.27 if spatial else .34,
               c=rgba[labels[inside]], linewidths=0, rasterized=True)
    clean_map(ax, xlim, ylim)
    span = np.asarray([xlim[1] - xlim[0], ylim[1] - ylim[0]])
    for name in selected:
        idx = cluster_names.index(name)
        cloud = xy[inside & (labels == idx)]
        if len(cloud) == 0:
            continue
        centre = np.median(cloud, axis=0)
        ax.text(centre[0], centre[1], name, ha="center", va="center",
                fontsize=6.7, fontweight="bold", color="#202b34", zorder=10,
                bbox=dict(boxstyle="round,pad=.18", facecolor="white",
                          edgecolor=colors[idx], linewidth=1.1, alpha=.94))
    ax.text(.012, .018, "Spatial coordinates" if spatial else "UMAP 1  /  UMAP 2",
            transform=ax.transAxes, fontsize=7, color="#56636e", va="bottom")
    return int(inside.sum())


def draw_composition(fig, box, composition, summary, cluster_names, colors):
    order = sorted(cluster_names, key=lambda c: (
        COMPARTMENT_ORDER.index(summary.loc[c, "dominant_formal_compartment"]),
        -summary.loc[c, "purity"], int(c[1:])))
    matrix = composition.reindex(index=COMPARTMENT_ORDER, columns=order).fillna(0)
    x0, y0, width, height = box
    ax_group = fig.add_axes([x0, y0 + height * .82, width, height * .085])
    ax_heat = fig.add_axes([x0, y0 + height * .26, width, height * .52])
    ax_purity = fig.add_axes([x0, y0, width, height * .10])

    group_colors = [COMPARTMENT_COLORS[summary.loc[c, "dominant_formal_compartment"]]
                    for c in order]
    ax_group.imshow(np.arange(len(order))[None, :], aspect="auto",
                    cmap=ListedColormap(group_colors), interpolation="nearest",
                    vmin=-.5, vmax=len(order)-.5)
    ax_group.set_xlim(-.5, len(order)-.5)
    ax_group.axis("off")

    image = ax_heat.imshow(matrix.to_numpy(), cmap="Blues", vmin=0, vmax=1,
                           aspect="auto", interpolation="nearest")
    ax_heat.set_yticks(range(len(matrix.index)), matrix.index, fontsize=8.1)
    ax_heat.set_xticks(range(len(order)), order, fontsize=5.7, rotation=90)
    ax_heat.tick_params(axis="both", length=0, pad=3)
    ax_heat.xaxis.tick_bottom()
    for label, compartment in zip(ax_heat.get_yticklabels(), matrix.index):
        label.set_color(COMPARTMENT_COLORS[compartment])
    for spine in ax_heat.spines.values():
        spine.set_visible(False)
    for i in range(1, len(order)):
        if summary.loc[order[i], "dominant_formal_compartment"] != summary.loc[order[i-1], "dominant_formal_compartment"]:
            for ax in (ax_group, ax_heat, ax_purity):
                ax.axvline(i-.5, color="white" if ax is ax_group else "#707b85",
                           lw=1.0 if ax is ax_group else .75, alpha=.9)

    purity = summary.loc[order, "purity"].to_numpy(float)
    ax_purity.bar(np.arange(len(order)), purity, width=.88, color=group_colors,
                  edgecolor="none")
    ax_purity.set_ylim(0, 1)
    ax_purity.set_xlim(-.5, len(order)-.5)
    ax_purity.set_yticks([0, .5, 1], ["0", ".5", "1"], fontsize=6.1)
    ax_purity.set_xticks([])
    ax_purity.tick_params(length=0)
    for spine in ax_purity.spines.values():
        spine.set_visible(False)
    ax_purity.set_ylabel("Purity", fontsize=7, labelpad=2)

    cax = fig.add_axes([x0 + width + .007, y0 + height * .15, .008,
                        height * .58])
    cb = fig.colorbar(image, cax=cax)
    cb.set_ticks([0, .5, 1])
    cb.ax.tick_params(labelsize=6.3, length=2)
    cb.set_label("Cell fraction", fontsize=7.1)
    cb.outline.set_linewidth(.5)
    return order


def main():
    mpl.use("Agg")
    mpl.rcParams.update({"font.family": "sans-serif",
                         "font.sans-serif": ["Arial", "DejaVu Sans"],
                         "pdf.fonttype": 42, "svg.fonttype": "none"})
    data = load_dataset(
        PROJECT / "NicheForest_v7_4_6_all7_reproduction_bundle",
        PROJECT / "outputs" / "v7_8_1_frozen_A0_trajectory_aware_embedding",
        DATASET,
    )
    composition, _, summary = composition_tables(data)
    summary = summary.set_index("cluster")
    names = data["cluster_labels"]
    colors = get_cluster_colors(len(names))
    major = summary.nlargest(10, "n_cells").index.tolist()
    selected = sorted(set(major) | ROOT_CLUSTERS, key=lambda c: int(c[1:]))

    # Claim: unchanged formal clusters occupy interpretable spatial/expression
    # domains and have heterogeneous post-hoc cellular compositions.
    # Evidence: tissue map, UMAP map, ordered composition matrix.
    # Archetype: quantitative three-panel grid; Python PNG/PDF/SVG exports.
    # Risk: colors/UMAP are display-only; compartment calls are post-hoc.
    fig = plt.figure(figsize=(19.5, 6.8), facecolor="white")
    fig.text(.025, .966, "A  Graph-constrained metacell states", fontsize=15,
             fontweight="bold", va="top", color="#17242e")
    fig.text(.025, .920, "Frozen formal clusters (k=64) in tissue and expression space; post-hoc cell identity at right",
             fontsize=9.3, color="#51606b", va="top")

    ax_sp = fig.add_axes([.025, .15, .294, .67])
    ax_um = fig.add_axes([.345, .15, .292, .67])
    fig.text(.025, .847, "a   Spatial distribution", fontsize=10.4, fontweight="bold")
    fig.text(.345, .847, "b   Expression-space UMAP", fontsize=10.4, fontweight="bold")
    fig.text(.665, .847, "c   Cell-type composition by cluster", fontsize=10.4,
             fontweight="bold")
    n_sp = show_cluster_map(ax_sp, data["cell_xy"], data["labels"], names,
                            colors, selected, spatial=True)
    n_um = show_cluster_map(ax_um, data["umap_xy"], data["labels"], names,
                            colors, selected, spatial=False)
    order = draw_composition(fig, (.715, .17, .245, .60), composition,
                             summary, names, colors)

    fig.text(.025, .095,
             f"{len(data['frame']):,} cells; {len(names)} unchanged formal clusters. "
             f"Labels in a/b: 10 most abundant clusters plus trajectory roots C00, C13 and C21. "
             "Colors in a/b identify clusters; the top strip in c identifies dominant post-hoc compartments.",
             fontsize=7.8, color="#596873")
    fig.text(.025, .058,
             "Spatial/UMAP positions are for display only. Composition uses inferred compartments; "
             "purity is the largest compartment fraction within a cluster.",
             fontsize=7.8, color="#596873")

    OUT.mkdir(parents=True, exist_ok=True)
    stem = OUT / "figure1_A_three_cluster_panels_redesign"
    fig.savefig(stem.with_suffix(".png"), dpi=240)
    fig.savefig(stem.with_suffix(".pdf"))
    fig.savefig(stem.with_suffix(".svg"))
    plt.close(fig)
    composition.reindex(index=COMPARTMENT_ORDER, columns=order).to_csv(
        OUT / "composition_ordered.csv")
    summary.loc[order].to_csv(OUT / "cluster_summary_ordered.csv")
    (OUT / "figure_methods.json").write_text(json.dumps({
        "dataset": DATASET, "n_cells": len(data["frame"]),
        "n_clusters": len(names), "n_spatial_cells_in_limits": n_sp,
        "n_umap_cells_in_limits": n_um, "labeled_clusters": selected,
        "cluster_assignment": "unchanged frozen cell_cluster_mapping.csv",
        "coordinate_role": "visualization only",
        "composition_role": "post-hoc inferred compartment, not a cluster input",
    }, indent=2), encoding="utf-8")
    print(stem)


if __name__ == "__main__":
    main()
