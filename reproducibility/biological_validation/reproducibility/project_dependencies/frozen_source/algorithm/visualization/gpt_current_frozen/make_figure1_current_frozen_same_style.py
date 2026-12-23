#!/usr/bin/env python3
"""Rebuild Figure 1 in the previous vertical visual grammar with current frozen evidence.

The layout remains A/B/C as before, but stale v7.8.1 benchmark values are not reused.
Section C now shows the frozen P3/P4 evidence that is valid for the current T0.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

from nicheforest_viz_common import (
    RED, BLUE, GREEN, ORANGE, TEAL, PURPLE, GRAY, LIGHT, INK,
    ROOT_COLORS, ROOT_LABELS, setup_style, locate_package_root, ensure_output,
    save_figure, panel_title, section_title, load_breast_package,
    draw_breast_background, draw_breast_tree, draw_tau, clean_axis,
)

COMPARTMENT_ORDER = [
    "Tumor / epithelial",
    "Lymphoid",
    "Myeloid",
    "Endothelial / vascular",
    "Stromal / fibroblast",
    "Perivascular / smooth muscle",
    "Unknown",
]
COMP_COLORS = {
    "Tumor / epithelial": "#D45087",
    "Lymphoid": "#4C78A8",
    "Myeloid": "#E07A5F",
    "Endothelial / vascular": "#76B7B2",
    "Stromal / fibroblast": "#EDC948",
    "Perivascular / smooth muscle": "#9C755F",
    "Unknown": "#A7ADB4",
}


def normalized_compartment(x: str) -> str:
    s = str(x).strip().lower()
    if "lymph" in s:
        return "Lymphoid"
    if "myeloid" in s:
        return "Myeloid"
    if "endothelial" in s or "vascular" in s:
        return "Endothelial / vascular"
    if "stromal" in s or "fibro" in s:
        return "Stromal / fibroblast"
    if "perivascular" in s or "smooth" in s or "pericyte" in s:
        return "Perivascular / smooth muscle"
    if "tumor" in s or "epithelial" in s:
        return "Tumor / epithelial"
    return "Unknown"


def draw_metacell_state_panels(axes: list[plt.Axes], data: dict) -> None:
    obs = data["meta_obs"].copy()
    comps = obs.get("major_compartment", pd.Series(["Unknown"] * len(obs), index=obs.index)).map(normalized_compartment)
    colors = np.asarray([COMP_COLORS[c] for c in comps])
    spatial = data["spatial"]
    umap = data["umap"]

    # a spatial metacell state projection
    axes[0].scatter(spatial[:, 0], spatial[:, 1], s=2.2, c=colors, alpha=0.76,
                    linewidths=0, rasterized=True)
    clean_axis(axes[0], spatial=True)
    panel_title(axes[0], "a", "Xenium breast: graph-constrained metacell states")

    # b expression-space UMAP
    axes[1].scatter(umap[:, 0], umap[:, 1], s=2.3, c=colors, alpha=0.75,
                    linewidths=0, rasterized=True)
    clean_axis(axes[1])
    panel_title(axes[1], "b", "Frozen metacell expression-space projection")

    # c all-tissue versus current T0 support composition
    covered_ids = set(data["nodes"].unit_id.astype(str))
    covered = obs.index.to_series().isin(covered_ids).to_numpy()
    all_counts = comps.value_counts().reindex(COMPARTMENT_ORDER, fill_value=0)
    cov_counts = comps[covered].value_counts().reindex(COMPARTMENT_ORDER, fill_value=0)
    all_frac = all_counts / max(all_counts.sum(), 1)
    cov_frac = cov_counts / max(cov_counts.sum(), 1)
    y = np.arange(len(COMPARTMENT_ORDER))
    axes[2].barh(y + 0.17, all_frac, height=0.30, color="#C9D0D6", label="all metacells")
    axes[2].barh(y - 0.17, cov_frac, height=0.30,
                 color=[COMP_COLORS[c] for c in COMPARTMENT_ORDER], label="T0-supported")
    axes[2].set_yticks(y, COMPARTMENT_ORDER)
    axes[2].set_xlim(0, 1.02)
    axes[2].set_xlabel("fraction")
    axes[2].grid(axis="x", color="#E6EAEE", linewidth=0.55)
    axes[2].legend(loc="lower right", frameon=False)
    panel_title(axes[2], "c", "Compartment scope of current T0 support")


def draw_root_structure_summary(ax: plt.Axes, data: dict) -> None:
    rows = []
    for root_id, part in data["nodes"].groupby("root_id"):
        n_nodes = part.node_id.nunique()
        n_branches = part.branch_id.nunique()
        n_states = part.state_id.nunique()
        rows.append((str(root_id), n_nodes, n_branches, n_states))
    frame = pd.DataFrame(rows, columns=["root", "nodes", "branches", "states"]).sort_values("root")
    x = np.arange(len(frame))
    # Node count encoded by circles; discrete structure by bars.
    ax2 = ax.twinx()
    ax.bar(x - 0.16, frame.branches, width=0.30, color=[ROOT_COLORS[r] for r in frame.root], alpha=0.82, label="branches")
    ax.bar(x + 0.16, frame.states, width=0.30, color=[ROOT_COLORS[r] for r in frame.root], alpha=0.38, label="states")
    ax2.scatter(x, frame.nodes, s=42, color=[ROOT_COLORS[r] for r in frame.root], marker="D", edgecolor=INK, linewidth=0.5, label="nodes")
    ax.set_xticks(x, [ROOT_LABELS.get(r, r) for r in frame.root])
    ax.set_ylabel("branches / states")
    ax2.set_ylabel("root-node rows")
    ax.grid(axis="y", color="#E6EAEE", linewidth=0.55)
    ax.set_ylim(0, max(frame.states.max() + 1, 10))
    ax2.set_ylim(0, max(frame.nodes.max() * 1.18, 50))
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", frameon=False, ncol=3)
    panel_title(ax, "c", "Root-wise frozen T0 structure")


def draw_benchmark_panels(axes: list[plt.Axes], package_root: Path) -> None:
    r = package_root / "results/NicheForest_paper_frozen_candidate"
    p3 = pd.read_csv(r / "P3_native_single_start_benchmark/P3_METHOD_SUMMARY.csv")
    p4 = pd.read_csv(r / "P4_root_conditioned_benchmark/P4_CORE_COMPARISON.csv")
    delta = pd.read_csv(r / "P4_root_conditioned_benchmark/P4_CORE_PAIRED_DELTA.csv")

    # a Native single-start coverage. This replaces the obsolete old composite leaderboard.
    order = ["PAGA+DPT", "CellRank-on-DPT", "Palantir", "stLearn"]
    p3 = p3.set_index("method").reindex(order).reset_index()
    y = np.arange(len(p3))[::-1]
    axes[0].barh(y, p3.median_coverage, color=[TEAL, BLUE, PURPLE, ORANGE], height=0.58)
    for yi, row in zip(y, p3.itertuples(index=False)):
        axes[0].text(row.median_coverage + 0.025, yi,
                     f"median {row.median_coverage:.2f}", va="center", fontsize=6.1)
    axes[0].set_yticks(y, p3.method)
    axes[0].set_xlim(0, 1.08)
    axes[0].set_xlabel("native single-start coverage")
    axes[0].grid(axis="x", color="#E6EAEE", linewidth=0.55)
    panel_title(axes[0], "a", "Contextual public-method coverage")

    # b Paired Branch ARI current T0 versus root-conditioned MSF.
    pivot = p4.pivot(index="dataset", columns="method", values="branch_ARI_rootwise")
    datasets = list(delta.dataset)
    for i, ds in enumerate(datasets):
        msf = float(pivot.loc[ds, "root-conditioned MSF"])
        cur = float(pivot.loc[ds, "current branch-scale T0"])
        axes[1].plot([0, 1], [msf, cur], color=GREEN if cur > msf else ORANGE, linewidth=1.1, alpha=0.8)
        axes[1].scatter([0, 1], [msf, cur], s=22, color=[GRAY, BLUE], zorder=3)
        axes[1].text(1.04, cur, ds.replace("sim_", ""), va="center", fontsize=5.4)
    axes[1].set_xticks([0, 1], ["root-conditioned\nMSF", "current\nT0"])
    axes[1].set_ylabel("Branch ARI")
    axes[1].set_xlim(-0.15, 1.42)
    axes[1].grid(axis="y", color="#E6EAEE", linewidth=0.55)
    panel_title(axes[1], "b", "Primary paired Branch ARI comparison")

    # c Dataset-wise deltas: Branch ARI, topology F1, pseudotime.
    metrics = ["delta_branch_ARI_rootwise", "delta_topology_F1", "delta_pseudotime_spearman"]
    mat = delta.set_index("dataset")[metrics].to_numpy(float)
    vmax = max(0.01, float(np.nanmax(np.abs(mat))))
    im = axes[2].imshow(mat, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            axes[2].text(j, i, f"{mat[i, j]:+.2f}", ha="center", va="center", fontsize=5.7,
                         color="white" if abs(mat[i, j]) > 0.68 * vmax else INK)
    axes[2].set_xticks(range(3), ["Branch ARI", "Topology F1", "Pseudotime"], rotation=23, ha="right")
    axes[2].set_yticks(range(len(delta)), [x.replace("sim_", "") for x in delta.dataset])
    axes[2].tick_params(length=0)
    cb = plt.colorbar(im, ax=axes[2], fraction=0.035, pad=0.02)
    cb.set_label("current T0 − root-conditioned MSF")
    panel_title(axes[2], "c", "Scenario-dependent frozen T0 effects")


def make_figure(package_root: Path, output: Path) -> Path:
    data = load_breast_package(package_root)
    fig = plt.figure(figsize=(15.5, 12.6), dpi=300, facecolor="white")
    outer = fig.add_gridspec(3, 1, height_ratios=[1.02, 1.08, 0.88], hspace=0.45,
                             left=0.045, right=0.982, top=0.965, bottom=0.045)

    # A
    gs_a = outer[0].subgridspec(1, 3, wspace=0.23)
    axes_a = [fig.add_subplot(gs_a[0, i]) for i in range(3)]
    draw_metacell_state_panels(axes_a, data)
    section_title(fig, axes_a, "A", "Graph-constrained metacell states")

    # B
    gs_b = outer[1].subgridspec(1, 3, wspace=0.20)
    axes_b = [fig.add_subplot(gs_b[0, i]) for i in range(3)]
    draw_tau(axes_b[0], data, data["spatial"], data["nodes"], spatial=True)
    panel_title(axes_b[0], "a", "Spatial root-conditioned pseudotime")
    draw_tau(axes_b[1], data, data["umap"], data["nodes"], spatial=False)
    panel_title(axes_b[1], "b", "UMAP root-conditioned pseudotime")
    draw_root_structure_summary(axes_b[2], data)
    section_title(fig, axes_b, "B", "Frozen directed trajectories")

    # C
    gs_c = outer[2].subgridspec(1, 3, wspace=0.30)
    axes_c = [fig.add_subplot(gs_c[0, i]) for i in range(3)]
    draw_benchmark_panels(axes_c, package_root)
    section_title(fig, axes_c, "C", "Current frozen benchmark evidence")

    fig.text(0.50, 0.012,
             "Primary trajectory object: branch-scale T0. Benchmark interpretation is scenario-dependent; no general superiority claim.",
             ha="center", va="bottom", fontsize=6.8, color=GRAY)

    stem = output / "Figure1_current_frozen_same_style_overview_and_benchmark"
    save_figure(fig, stem, dpi=300)
    plt.close(fig)
    return stem.with_suffix(".png")


def main() -> None:
    parser = argparse.ArgumentParser(description="Rebuild current frozen Figure 1 in the previous layout style.")
    parser.add_argument("--package-root", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    setup_style()
    root = locate_package_root(args.package_root)
    out = ensure_output(root, args.output)
    print(make_figure(root, out))


if __name__ == "__main__":
    main()
