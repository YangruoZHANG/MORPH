#!/usr/bin/env python3
"""Paper figure for frozen breast T0 plus sensitivity-robust relation evidence.

The topology is the current frozen branch-scale T0. Historical relation discovery is
used only when it survives three prespecified root-label sensitivity modes, and CMI-E
is shown as an independent environment/localization audit. No relation changes T0.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.patches import FancyArrowPatch
import numpy as np
import pandas as pd

from nicheforest_viz_common import (
    GRAY, INK, LIGHT, ORANGE, ROOT_COLORS, ROOT_LABELS,
    clean_axis, draw_roots, ensure_output, load_breast_package,
    locate_package_root, panel_title, root_cmap, save_figure,
    section_title, select_medium_density_tree, setup_style,
)


STATUS_STYLE = {
    "QUALIFIED_ASSOCIATION": {"color": "#17866B", "ls": "-", "label": "CMI-E supported"},
    "SENSITIVITY_ROBUST_CMI_E_EQUIVOCAL": {"color": "#D8871C", "ls": "--", "label": "CMI-E equivocal"},
    "SENSITIVITY_ROBUST_CMI_E_CONFLICT": {"color": "#7C8794", "ls": ":", "label": "CMI-E conflict"},
}


def _lighten(color: str, amount: float) -> tuple[float, float, float]:
    rgb = np.asarray(to_rgb(color))
    return tuple(rgb + (1.0 - rgb) * amount)


def _metacell_root_tau(data: dict) -> tuple[np.ndarray, np.ndarray]:
    roots = np.asarray(["R0", "R1", "R2"])
    soft = data["soft"][roots.tolist()].to_numpy(float)
    dominant = roots[np.argmax(soft, axis=1)]
    covered = soft.max(axis=1) > 0
    dominant[~covered] = ""
    tau = np.full(len(dominant), np.nan)
    for root_id in roots:
        rows = data["nodes"][data["nodes"].root_id.astype(str).eq(root_id)].drop_duplicates("node_id")
        lookup = dict(zip(rows.node_id.astype(int), rows.pseudotime.astype(float)))
        idx = np.flatnonzero(dominant == root_id)
        tau[idx] = [lookup.get(int(i), np.nan) for i in idx]
    return dominant, tau


def _draw_tau_background(ax: plt.Axes, data: dict, coords: np.ndarray, spatial: bool) -> None:
    dominant, tau = _metacell_root_tau(data)
    if spatial:
        raw_xy = data["raw_spatial"]
        raw_meta = data["raw_metacell_index"]
        ax.scatter(raw_xy[:, 0], raw_xy[:, 1], s=0.30, c=data["raw_colors"],
                   alpha=0.13, linewidths=0, rasterized=True, zorder=0)
        for root_id in ["R0", "R1", "R2"]:
            meta_mask = dominant == root_id
            mask = meta_mask[raw_meta] & np.isfinite(tau[raw_meta])
            ax.scatter(raw_xy[mask, 0], raw_xy[mask, 1], s=0.32,
                       c=tau[raw_meta[mask]], cmap=root_cmap(ROOT_COLORS[root_id]),
                       vmin=0, vmax=1, alpha=0.52, linewidths=0,
                       rasterized=True, zorder=1)
    else:
        ax.scatter(coords[:, 0], coords[:, 1], s=3.0, color=LIGHT,
                   alpha=0.62, linewidths=0, rasterized=True, zorder=0)
        for root_id in ["R0", "R1", "R2"]:
            mask = (dominant == root_id) & np.isfinite(tau)
            ax.scatter(coords[mask, 0], coords[mask, 1], s=5.2, c=tau[mask],
                       cmap=root_cmap(ROOT_COLORS[root_id]), vmin=0, vmax=1,
                       alpha=0.82, linewidths=0, rasterized=True, zorder=1)
    clean_axis(ax, spatial=spatial)


def _draw_fixed_tree(ax: plt.Axes, data: dict, coords: np.ndarray,
                     edges: pd.DataFrame, spatial: bool) -> None:
    _draw_tau_background(ax, data, coords, spatial)
    for root_id in ["R0", "R1", "R2"]:
        part = edges[edges.root_id.astype(str).eq(root_id)]
        pairs = part[["source", "target"]].to_numpy(int)
        valid = ((pairs[:, 0] >= 0) & (pairs[:, 0] < len(coords)) &
                 (pairs[:, 1] >= 0) & (pairs[:, 1] < len(coords)))
        pairs = pairs[valid]
        if len(pairs):
            segments = np.stack([coords[pairs[:, 0]], coords[pairs[:, 1]]], axis=1)
            ax.add_collection(LineCollection(
                segments, colors=ROOT_COLORS[root_id], linewidths=0.88,
                alpha=0.84, zorder=4
            ))
    draw_roots(ax, data, coords, data["final_nodes"], size=62)


def _relation_endpoints(row: pd.Series, data: dict, coords: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    nodes = data["nodes"]
    src = nodes[nodes.root_id.astype(str).eq(str(row.source_root))].drop_duplicates("node_id")
    rec = nodes[nodes.root_id.astype(str).eq(str(row.receiver_root))].drop_duplicates("node_id")
    src = src[src.pseudotime.between(float(row.s065_source_window_start),
                                     float(row.s065_source_window_end), inclusive="both")]
    localized = rec[
        rec.branch_id.astype(str).eq(str(row.s065_affected_branch)) &
        rec.pseudotime.between(float(row.s065_receiver_window_start),
                               float(row.s065_receiver_window_end), inclusive="both")
    ]
    if src.empty:
        src = nodes[nodes.root_id.astype(str).eq(str(row.source_root))].drop_duplicates("node_id")
    if localized.empty:
        localized = rec
    source_xy = coords[src.node_id.astype(int).to_numpy()].mean(axis=0)
    receiver_xy = coords[localized.node_id.astype(int).to_numpy()].mean(axis=0)
    return source_xy, receiver_xy


def _draw_relation_map(ax: plt.Axes, data: dict, coords: np.ndarray,
                       edges: pd.DataFrame, evidence: pd.DataFrame, spatial: bool) -> None:
    _draw_fixed_tree(ax, data, coords, edges, spatial)
    rads = [-0.12, 0.10, -0.08]
    for (_, row), rad in zip(evidence.iterrows(), rads):
        start, end = _relation_endpoints(row, data, coords)
        style = STATUS_STYLE[str(row.hybrid_status)]
        arrow = FancyArrowPatch(
            start, end, arrowstyle="-|>", mutation_scale=10.5,
            connectionstyle=f"arc3,rad={rad}", linewidth=1.75,
            linestyle=style["ls"], color=style["color"], alpha=0.98,
            zorder=8, shrinkA=2, shrinkB=2,
        )
        ax.add_patch(arrow)
        mid = 0.52 * start + 0.48 * end
        label = f"{row.source_root}→{row.receiver_root}"
        ax.text(mid[0], mid[1], label, fontsize=6.2, fontweight="bold",
                color=style["color"], ha="center", va="center", zorder=9,
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.78, "pad": 1.0})


def _short_score(score: str) -> str:
    return str(score).split("::")[-1].replace("_", " ").title()


def _draw_branch_programs(ax: plt.Axes, branch_scores: pd.DataFrame) -> pd.DataFrame:
    q = branch_scores[branch_scores.qualifying_specialization.astype(bool)].copy()
    q["abs_effect"] = q.standardized_effect.abs()
    strongest = (q.sort_values(["root_id", "branch_id", "abs_effect"],
                               ascending=[True, True, False], kind="mergesort")
                   .drop_duplicates(["root_id", "branch_id"]))
    strongest = strongest.sort_values(["root_id", "branch_id"], kind="mergesort")
    y = np.arange(len(strongest))
    ax.axvline(0, color="#B8C0C8", lw=0.8)
    for i, row in enumerate(strongest.itertuples(index=False)):
        color = ROOT_COLORS[str(row.root_id)]
        ax.hlines(i, 0, row.standardized_effect, color=_lighten(color, 0.25), lw=2.0)
        ax.scatter(row.standardized_effect, i, s=38, color=color,
                   edgecolor="white", linewidth=0.5, zorder=3)
    labels = [f"{r.root_id} {r.branch_id.split('_')[-1]}  {_short_score(r.score_id)}"
              for r in strongest.itertuples(index=False)]
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlabel("standardized branch effect")
    ax.grid(axis="x", color="#E7EBEF", lw=0.6)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, labelsize=5.6)
    return strongest


def _draw_status_panel(ax: plt.Axes, evidence: pd.DataFrame) -> None:
    order = evidence.copy()
    order["pair"] = order.source_root + "→" + order.receiver_root
    y = np.arange(len(order))
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.6, len(order) - 0.4)
    for i, row in enumerate(order.itertuples(index=False)):
        style = STATUS_STYLE[str(row.hybrid_status)]
        ax.hlines(i, 0.06, 0.78, color="#D7DDE3", lw=2.0)
        ax.scatter(0.78, i, s=64, color=style["color"], edgecolor="white", lw=0.7, zorder=3)
        ax.text(0.84, i, style["label"], va="center", fontsize=6.2, color=style["color"])
    ax.set_yticks(y, order["pair"])
    ax.invert_yaxis()
    ax.set_xticks([])
    ax.tick_params(axis="y", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.text(0.06, len(order) - 0.18, "0 topology-changing events; Tfinal = T0",
            fontsize=6.2, color=GRAY, ha="left", va="bottom")


def _draw_stability(ax: plt.Axes, comparison: pd.DataFrame, evidence: pd.DataFrame) -> None:
    roots_to_legacy = {"R0": "C13", "R1": "C00", "R2": "C21"}
    modes = ["as_run_firstargmax", "corrected_primary_support", "reversed_firstargmax"]
    mode_labels = ["as run", "corrected", "reversed"]
    pairs = [(r.source_root, r.receiver_root) for r in evidence.itertuples(index=False)]
    mat = np.zeros((len(pairs), len(modes)), dtype=float)
    for i, (source, receiver) in enumerate(pairs):
        for j, mode in enumerate(modes):
            hit = comparison[
                comparison["mode"].eq(mode) & comparison["dataset"].eq("xenium_breast") &
                comparison["source_root"].eq(roots_to_legacy[source]) &
                comparison["receiver_root"].eq(roots_to_legacy[receiver]) &
                comparison["relation_type"].eq("promotion_like")
            ]
            mat[i, j] = float((not hit.empty) and bool(hit.iloc[0]["network_supported"]))
    ax.imshow(mat, cmap=LinearSegmentedColormap.from_list("stable", ["#EEF1F4", "#2F7DB8"]),
              vmin=0, vmax=1, aspect="auto")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, "●" if mat[i, j] else "○", ha="center", va="center",
                    fontsize=9, color="white" if mat[i, j] else GRAY)
    ax.set_xticks(range(3), mode_labels, rotation=20, ha="right")
    ax.set_yticks(range(len(pairs)), [f"{s}→{r}" for s, r in pairs])
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)


def _draw_cmie(ax: plt.Axes, evidence: pd.DataFrame) -> None:
    cols = [
        "s065_environment_trust", "s080_environment_trust",
        "s065_localized_branch_support_fraction", "s080_localized_branch_support_fraction",
        "s065_adjusted_rho", "s080_adjusted_rho",
    ]
    labels = ["trust .65", "trust .80", "branch .65", "branch .80", "adj. ρ .65", "adj. ρ .80"]
    values = evidence[cols].to_numpy(float)
    mat = values.copy()
    mat[:, 4:] = np.clip((mat[:, 4:] + 0.10) / 0.20, 0, 1)
    cmap = LinearSegmentedColormap.from_list("cmie_audit", ["#FFFBE6", "#8ED1C6", "#1966A3"])
    im = ax.imshow(mat, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for i in range(len(evidence)):
        for j in range(len(cols)):
            ax.text(j, i, f"{values[i, j]:.2f}", ha="center", va="center",
                    fontsize=5.7, color="white" if mat[i, j] > 0.62 else INK)
    ax.set_xticks(range(len(cols)), labels, rotation=24, ha="right")
    ax.set_yticks(range(len(evidence)),
                  (evidence.source_root + "→" + evidence.receiver_root).tolist())
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    cb = plt.colorbar(im, ax=ax, fraction=0.025, pad=0.015)
    cb.set_label("channel-normalized evidence")


def make_figure(package_root: Path, evidence_root: Path, output: Path) -> Path:
    data = load_breast_package(package_root)
    evidence = pd.read_csv(evidence_root / "hybrid_current_T0/HYBRID_BREAST_ASSOCIATION_EVIDENCE.csv")
    comparison = pd.read_csv(evidence_root / "legacy_sensitivity_rerun/RELATION_LABEL_MODE_COMPARISON.csv")
    p8 = package_root / "results/NicheForest_paper_frozen_candidate/P8_breast_biological_validation"
    branch_scores = pd.read_csv(p8 / "P8_BRANCH_SIGNATURE_CONTRASTS.csv")
    root_identity = pd.read_csv(p8 / "P8_ROOT_IDENTITY_AUDIT.csv")

    display_edges, display_provenance = select_medium_density_tree(
        data["tfinal"], data["final_nodes"], min_descendant_support=3
    )

    fig = plt.figure(figsize=(15.67, 10.65), dpi=300, facecolor="white")
    outer = fig.add_gridspec(3, 1, height_ratios=[1.08, 1.12, 0.72], hspace=0.48,
                             left=0.045, right=0.982, top=0.965, bottom=0.060)

    gs_a = outer[0].subgridspec(1, 3, width_ratios=[1.25, 1.05, 0.82], wspace=0.18)
    axes_a = [fig.add_subplot(gs_a[0, i]) for i in range(3)]
    _draw_fixed_tree(axes_a[0], data, data["spatial"], display_edges, spatial=True)
    panel_title(axes_a[0], "a", "Spatial pseudotime")
    _draw_fixed_tree(axes_a[1], data, data["umap"], display_edges, spatial=False)
    panel_title(axes_a[1], "b", "Metacell UMAP pseudotime")
    strongest = _draw_branch_programs(axes_a[2], branch_scores)
    panel_title(axes_a[2], "c", "Independent branch signatures")
    section_title(fig, axes_a, "A", "Frozen branch-scale T0 trajectories")

    gs_b = outer[1].subgridspec(1, 3, width_ratios=[1.25, 1.05, 0.82], wspace=0.18)
    axes_b = [fig.add_subplot(gs_b[0, i]) for i in range(3)]
    _draw_relation_map(axes_b[0], data, data["spatial"], display_edges, evidence, spatial=True)
    panel_title(axes_b[0], "a", "Spatial event-local associations")
    _draw_relation_map(axes_b[1], data, data["umap"], display_edges, evidence, spatial=False)
    panel_title(axes_b[1], "b", "UMAP event-local associations")
    _draw_status_panel(axes_b[2], evidence)
    panel_title(axes_b[2], "c", "Association evidence grade")
    section_title(fig, axes_b, "B", "Sensitivity-robust cross-tree predictive associations")

    gs_c = outer[2].subgridspec(1, 3, width_ratios=[0.78, 1.40, 0.92], wspace=0.30)
    axes_c = [fig.add_subplot(gs_c[0, i]) for i in range(3)]
    _draw_stability(axes_c[0], comparison, evidence)
    panel_title(axes_c[0], "a", "Root-label sensitivity")
    _draw_cmie(axes_c[1], evidence)
    panel_title(axes_c[1], "b", "Two-scale CMI-E audit")
    pair_labels = root_identity.root_a + "–" + root_identity.root_b
    colors = ["#9CA8B5" if not x else "#4C9F70" for x in root_identity.passes_primary_gate]
    axes_c[2].barh(np.arange(len(root_identity)), root_identity.standardized_centroid_distance,
                   color=colors, height=0.56)
    axes_c[2].axvline(0.5, color=ORANGE, ls="--", lw=0.9)
    axes_c[2].set_yticks(np.arange(len(root_identity)), pair_labels)
    axes_c[2].invert_yaxis()
    axes_c[2].set_xlabel("standardized program distance")
    axes_c[2].grid(axis="x", color="#E7EBEF", lw=0.6)
    panel_title(axes_c[2], "c", "Two related roots, one distinct root")
    section_title(fig, axes_c, "C", "Relation robustness and process separation")

    fig.text(0.50, 0.019,
             "Current frozen breast T0: R0/R1 are related lymphoid programs; R2 is complement-associated. "
             "Associations are predictive, not causal; no relation-conditioned topology change was made.",
             ha="center", va="bottom", fontsize=6.8, color=GRAY)

    stem = output / "Figure_breast_T0_hybrid_relation_result_legacy_style"
    save_figure(fig, stem, dpi=300, tiff=True)
    plt.close(fig)

    evidence.to_csv(output / "SOURCE_DATA_relation_evidence.csv", index=False)
    comparison.to_csv(output / "SOURCE_DATA_relation_label_sensitivity.csv", index=False)
    root_identity.to_csv(output / "SOURCE_DATA_root_identity.csv", index=False)
    strongest.to_csv(output / "SOURCE_DATA_strongest_branch_signatures.csv", index=False)
    display_edges.to_csv(output / "SOURCE_DATA_display_T0_edges.csv", index=False)
    display_provenance.to_csv(output / "SOURCE_DATA_display_T0_provenance.csv", index=False)
    data["nodes"].to_csv(output / "SOURCE_DATA_T0_node_tau.csv", index=False)
    return stem.with_suffix(".png")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--package-root", type=Path, default=None)
    parser.add_argument("--evidence-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    setup_style()
    package_root = locate_package_root(args.package_root)
    output = ensure_output(package_root, args.output)
    print(make_figure(package_root, args.evidence_root.resolve(), output))


if __name__ == "__main__":
    main()
