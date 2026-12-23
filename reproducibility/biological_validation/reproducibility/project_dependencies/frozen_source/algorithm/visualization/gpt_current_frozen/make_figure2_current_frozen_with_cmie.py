#!/usr/bin/env python3
"""Rebuild the current frozen breast construction figure in the legacy visual grammar.

Only one new method-stage visualization is introduced: a single CMI-E evidence panel
placed after T0/tau0 and before the final trajectory output. The figure uses only the
current frozen P6 evidence. Old v7.8.1 breast relation calls are intentionally ignored.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from nicheforest_viz_common import (
    BLUE, GREEN, ORANGE, TEAL, GRAY, LIGHT, INK, ROOT_COLORS, ROOT_LABELS,
    setup_style, locate_package_root, ensure_output, save_figure, panel_title,
    section_title, clean_axis, load_breast_package, draw_breast_background,
    draw_roots, draw_breast_tree, draw_tau, edge_collection, copy_source,
)


def draw_candidate(ax: plt.Axes, data: dict, root_id: str) -> None:
    coords = data["umap"]
    draw_breast_background(ax, data, coords, spatial=False, alpha=0.10)
    cand = data["candidate"].get(root_id, pd.DataFrame())
    edge_collection(ax, coords, cand, ROOT_COLORS[root_id], alpha=0.34, linewidth=0.42, zorder=2)
    local = data["nodes"][data["nodes"].root_id.astype(str).eq(root_id)].drop_duplicates("node_id")
    idx = local.node_id.astype(int).to_numpy()
    ax.scatter(coords[idx, 0], coords[idx, 1], s=3.0, color=ROOT_COLORS[root_id],
               alpha=0.40, linewidths=0, rasterized=True, zorder=3)
    draw_roots(ax, data, coords, local)


def draw_soft_panels(axes: list[plt.Axes], data: dict) -> None:
    coords = data["umap"]
    values = data["soft"][["R0", "R1", "R2"]].to_numpy(float)
    covered = values.max(axis=1) > 0
    dominant = values.argmax(axis=1)
    root_colors = np.asarray([ROOT_COLORS["R0"], ROOT_COLORS["R1"], ROOT_COLORS["R2"]])

    # a primary root
    draw_breast_background(axes[0], data, coords, alpha=0.08)
    axes[0].scatter(coords[covered, 0], coords[covered, 1], s=5.0,
                    c=root_colors[dominant[covered]], alpha=0.76,
                    linewidths=0, rasterized=True, zorder=3)
    panel_title(axes[0], "a", "Primary root assignment")

    # b root-specific versus soft-shared eligibility
    significant = (values >= 0.20).sum(axis=1)
    status = np.full(len(values), "#D8DDE2", dtype=object)
    status[significant == 1] = "#8E6DB0"
    status[significant >= 2] = ORANGE
    draw_breast_background(axes[1], data, coords, alpha=0.08)
    axes[1].scatter(coords[covered, 0], coords[covered, 1], s=5.0,
                    c=status[covered], alpha=0.75, linewidths=0,
                    rasterized=True, zorder=3)
    panel_title(axes[1], "b", "Root-specific / soft-shared eligibility")

    # c entropy
    total = values.sum(axis=1, keepdims=True)
    probs = np.divide(values, total, out=np.zeros_like(values), where=total > 0)
    entropy = -(probs * np.log(np.clip(probs, 1e-12, 1))).sum(axis=1) / np.log(3)
    draw_breast_background(axes[2], data, coords, alpha=0.08)
    sc = axes[2].scatter(coords[covered, 0], coords[covered, 1], s=5.0,
                         c=entropy[covered], cmap="YlOrBr", vmin=0, vmax=1,
                         alpha=0.84, linewidths=0, rasterized=True, zorder=3)
    cb = plt.colorbar(sc, ax=axes[2], fraction=0.033, pad=0.02)
    cb.set_label("membership entropy")
    panel_title(axes[2], "c", "Membership entropy / ambiguity")


def _normalize_cols(frame: pd.DataFrame, cols: list[str]) -> np.ndarray:
    out = []
    for col in cols:
        x = frame[col].to_numpy(float)
        lo, hi = np.nanmin(x), np.nanmax(x)
        out.append(np.zeros_like(x) if hi <= lo else (x - lo) / (hi - lo))
    return np.column_stack(out)


def draw_single_cmie_panel(ax: plt.Axes, audit: pd.DataFrame) -> None:
    """One compact visualization for the complete CMI-E/relation gate."""
    frame = audit.copy()
    frame["pair"] = frame.source_root.astype(str) + "→" + frame.receiver_root.astype(str)
    cols = [
        "raw_dependency",
        "environment_adjusted_dependency",
        "environment_drop",
        "environment_trust",
        "scale065_primary_q",
        "scale080_primary_q",
        "multiscale_localized_branch_support_fraction",
    ]
    labels = ["raw dep.", "env.-adj.", "env. drop", "env. trust", "q (.65)", "q (.80)", "branch support"]
    mat = _normalize_cols(frame, cols)
    cmap = LinearSegmentedColormap.from_list("cmie", ["#FFFDE1", "#9AD8D0", "#3AAFB9", "#173A70"])
    im = ax.imshow(mat, aspect="auto", cmap=cmap, vmin=0, vmax=1)

    for i in range(len(frame)):
        for j, col in enumerate(cols):
            value = float(frame.iloc[i][col])
            if col in {"raw_dependency", "environment_adjusted_dependency"}:
                txt = f"{value:.1e}"
            elif col.startswith("scale"):
                txt = f"{value:.3f}"
            else:
                txt = f"{value:.2f}"
            ax.text(j, i, txt, ha="center", va="center", fontsize=5.6,
                    color="white" if mat[i, j] > 0.62 else INK)
        # one right-side status marker; all current rows abstain by contract.
        status_x = len(cols) + 0.28
        called = bool(frame.iloc[i]["is_called"])
        ax.scatter([status_x], [i], s=34, marker="o",
                   facecolor=GREEN if called else "white",
                   edgecolor=GREEN if called else GRAY, linewidth=1.0, clip_on=False)
        ax.text(status_x + 0.20, i, "call" if called else "abstain",
                va="center", ha="left", fontsize=5.8,
                color=GREEN if called else GRAY, clip_on=False)

    ax.set_xticks(range(len(labels)), labels, rotation=22, ha="right")
    ax.set_yticks(range(len(frame)), frame["pair"])
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.grid(False)
    cb = plt.colorbar(im, ax=ax, fraction=0.018, pad=0.012)
    cb.set_label("within-channel normalized")
    ax.text(0.995, 1.06,
            "Prespecified gates: q≤0.15 at both scales; localized branch support≥0.15; direction/branch consistency",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=6.0, color=GRAY)
    ax.text(0.995, -0.24,
            f"Frozen breast outcome: {int(frame.is_called.astype(bool).sum())}/6 formal relations; "
            f"{int(frame.refinement_eligible.astype(bool).sum())} refinement-eligible events",
            transform=ax.transAxes, ha="right", va="top", fontsize=6.2, color=GRAY)


def make_figure(package_root: Path, output: Path) -> Path:
    data = load_breast_package(package_root)
    fig = plt.figure(figsize=(15.67, 14.15), dpi=300, facecolor="white")
    outer = fig.add_gridspec(
        5, 1,
        height_ratios=[0.78, 0.88, 0.92, 0.70, 1.02],
        hspace=0.48,
        left=0.035, right=0.982, top=0.975, bottom=0.038,
    )

    # A. Candidate trajectories -- same 3-root grammar as before.
    gs_a = outer[0].subgridspec(1, 3, wspace=0.16)
    axes_a = [fig.add_subplot(gs_a[0, i]) for i in range(3)]
    for i, (ax, root_id) in enumerate(zip(axes_a, ["R0", "R1", "R2"])):
        draw_candidate(ax, data, root_id)
        panel_title(ax, chr(ord("a") + i), f"UMAP candidate trajectory ({ROOT_LABELS[root_id]})")
    section_title(fig, axes_a, "A", "Root-specific candidate trajectories")

    # B. Soft assignment -- compact 3-panel version.
    gs_b = outer[1].subgridspec(1, 3, wspace=0.18)
    axes_b = [fig.add_subplot(gs_b[0, i]) for i in range(3)]
    draw_soft_panels(axes_b, data)
    section_title(fig, axes_b, "B", "Soft root assignment")

    # C. Primary trajectory object and pseudotime.
    gs_c = outer[2].subgridspec(1, 4, wspace=0.17)
    axes_c = [fig.add_subplot(gs_c[0, i]) for i in range(4)]
    draw_breast_tree(axes_c[0], data, data["umap"], data["display_tree"], data["final_nodes"], spatial=False)
    panel_title(axes_c[0], "a", "UMAP branch-scale T0")
    draw_breast_tree(axes_c[1], data, data["spatial"], data["display_tree"], data["final_nodes"], spatial=True)
    panel_title(axes_c[1], "b", "Spatial branch-scale T0")
    draw_tau(axes_c[2], data, data["umap"], data["nodes"], spatial=False)
    panel_title(axes_c[2], "c", "UMAP root-conditioned tau0")
    draw_tau(axes_c[3], data, data["spatial"], data["nodes"], spatial=True)
    panel_title(axes_c[3], "d", "Spatial root-conditioned tau0")
    section_title(fig, axes_c, "C", "Primary trajectory T0 and pseudotime")

    # D. Exactly one CMI-E visualization.
    ax_d = fig.add_subplot(outer[3])
    draw_single_cmie_panel(ax_d, data["audit"])
    panel_title(ax_d, "a", "Six ordered root-pair CMI-E evidence and frozen gate outcome")
    section_title(fig, [ax_d], "D", "CMI-E evidence before any optional topology correction")

    # E. Candidate versus final representative trajectories, same comparison grammar as before.
    gs_e = outer[4].subgridspec(1, 4, wspace=0.17)
    axes_e = [fig.add_subplot(gs_e[0, i]) for i in range(4)]

    draw_breast_background(axes_e[0], data, data["umap"], spatial=False, alpha=0.11)
    for root_id in ["R0", "R1", "R2"]:
        edge_collection(axes_e[0], data["umap"], data["candidate"][root_id], ROOT_COLORS[root_id], 0.25, 0.34)
    draw_roots(axes_e[0], data, data["umap"])
    panel_title(axes_e[0], "a", "UMAP candidate trajectories")

    draw_breast_tree(axes_e[1], data, data["umap"], data["display_tree"], data["final_nodes"], spatial=False)
    panel_title(axes_e[1], "b", "UMAP final representative trajectories")

    draw_breast_background(axes_e[2], data, data["spatial"], spatial=True, alpha=0.11)
    for root_id in ["R0", "R1", "R2"]:
        edge_collection(axes_e[2], data["spatial"], data["candidate"][root_id], ROOT_COLORS[root_id], 0.22, 0.31)
    draw_roots(axes_e[2], data, data["spatial"])
    panel_title(axes_e[2], "c", "Spatial candidate trajectories")

    draw_breast_tree(axes_e[3], data, data["spatial"], data["display_tree"], data["final_nodes"], spatial=True)
    panel_title(axes_e[3], "d", "Spatial final representative trajectories")
    section_title(fig, axes_e, "E", "Final representative trajectories after conservative abstention")

    fig.text(
        0.50, 0.013,
        f"Frozen breast: Tfinal = T0; 0 relation calls; 0 added/removed/pruned edges; "
        f"{len(data['display_tree'])} deterministic display edges shown from 974 retained fine edges.",
        ha="center", va="bottom", fontsize=6.8, color=GRAY,
    )

    stem = output / "Figure2_current_frozen_same_style_with_single_CMI_E"
    save_figure(fig, stem, dpi=300)
    plt.close(fig)

    # Source data/provenance next to the figure.
    data["display_tree_provenance"].to_csv(output / "SOURCE_DATA_Figure2_display_tree_provenance.csv", index=False)
    source_map = {
        "SOURCE_DATA_Figure2_soft.csv": data["p6"] / "phase_a/P6_FROZEN_SOFT_MEMBERSHIP.csv",
        "SOURCE_DATA_Figure2_T0_nodes.csv": data["p6"] / "phase_a/T0_STATE_NODE_ASSIGNMENTS.csv",
        "SOURCE_DATA_Figure2_T0_edges.csv": data["p6"] / "phase_a/T0_FINE_TRAJECTORY_EDGES.csv",
        "SOURCE_DATA_Figure2_CMI_E.csv": data["p6"] / "P6_RELATION_ABSTENTION_AUDIT.csv",
        "SOURCE_DATA_Figure2_Tfinal_nodes.csv": data["p6"] / "phase_d/M6_TFINAL_NODE_ASSIGNMENTS.csv",
        "SOURCE_DATA_Figure2_Tfinal_edges.csv": data["p6"] / "phase_d/M6_TFINAL_PRUNED.csv",
    }
    for name, src in source_map.items():
        copy_source(src, output, name)
    return stem.with_suffix(".png")


def main() -> None:
    parser = argparse.ArgumentParser(description="Current frozen Figure 2 with one CMI-E panel.")
    parser.add_argument("--package-root", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    setup_style()
    root = locate_package_root(args.package_root)
    out = ensure_output(root, args.output)
    target = make_figure(root, out)
    print(target)


if __name__ == "__main__":
    main()
