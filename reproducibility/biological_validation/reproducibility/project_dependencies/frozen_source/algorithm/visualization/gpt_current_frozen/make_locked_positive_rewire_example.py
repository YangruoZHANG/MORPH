"""Locked synthetic example in which a CMI-E relation produces a valid local rewire."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np
import pandas as pd

from nicheforest_viz_common import (
    BLUE, GREEN, ORANGE, TEAL, GRAY, LIGHT, INK, ROOT_COLORS,
    clean_axis, ensure_output, panel_title, read_h5ad, root_cmap,
    save_figure, setup_style,
)


RUN_RELATIVE = Path(
    "outputs/final_tree_method_development/phase_e_v3_locked_benchmark/"
    "core/CORE_05/replicate_23_seed_7134299"
)


def edge_key(frame: pd.DataFrame) -> set[tuple[str, int, int]]:
    return {
        (str(row.root_id), int(row.source), int(row.target))
        for row in frame.itertuples(index=False)
    }


def draw_background(ax: plt.Axes, raw: dict) -> None:
    xy = np.asarray(raw["obsm"]["spatial"], dtype=float)
    roots = raw["obs"]["root_id"].astype(str).to_numpy()
    colors = [ROOT_COLORS.get(root, LIGHT) for root in roots]
    ax.scatter(xy[:, 0], xy[:, 1], s=3.5, c=colors, alpha=0.13,
               linewidths=0, rasterized=True, zorder=0)
    clean_axis(ax, spatial=True)


def draw_tree(
    ax: plt.Axes,
    raw: dict,
    coords: np.ndarray,
    edges: pd.DataFrame,
    nodes: pd.DataFrame,
    *,
    highlight: tuple[int, int] | None = None,
    highlight_color: str = ORANGE,
    highlight_style: str = "solid",
) -> None:
    draw_background(ax, raw)
    for root_id, part in edges.groupby(edges.root_id.astype(str), sort=True):
        pairs = part[["source", "target"]].to_numpy(int)
        valid = ((pairs[:, 0] >= 0) & (pairs[:, 0] < len(coords)) &
                 (pairs[:, 1] >= 0) & (pairs[:, 1] < len(coords)))
        pairs = pairs[valid]
        if not len(pairs):
            continue
        local_nodes = nodes[nodes.root_id.astype(str).eq(root_id)].drop_duplicates("node_id")
        tau = dict(zip(local_nodes.node_id.astype(int), local_nodes.pseudotime.astype(float)))
        values = np.asarray([
            0.5 * (tau.get(int(source), 0.5) + tau.get(int(target), 0.5))
            for source, target in pairs
        ])
        colors = root_cmap(ROOT_COLORS.get(root_id, GRAY))(np.clip(values, 0, 1))
        colors[:, 3] = 0.70
        segments = np.stack([coords[pairs[:, 0]], coords[pairs[:, 1]]], axis=1)
        ax.add_collection(LineCollection(segments, colors=colors, linewidths=0.85, zorder=3))

    roots = nodes[nodes.is_root.astype(bool)].drop_duplicates(["root_id", "node_id"])
    for row in roots.itertuples(index=False):
        idx = int(row.node_id)
        ax.scatter(coords[idx, 0], coords[idx, 1], marker="*", s=80,
                   color=ROOT_COLORS.get(str(row.root_id), GRAY), edgecolor=INK,
                   linewidth=0.7, zorder=7)

    if highlight is not None:
        u, v = highlight
        ax.plot([coords[u, 0], coords[v, 0]], [coords[u, 1], coords[v, 1]],
                color=highlight_color, linewidth=3.2, linestyle=highlight_style,
                solid_capstyle="round", zorder=8)


def local_bounds(coords: np.ndarray, edges: pd.DataFrame, focal: set[int]) -> tuple[float, float, float, float]:
    neighbors = set(focal)
    for row in edges.itertuples(index=False):
        u, v = int(row.source), int(row.target)
        if u in focal or v in focal:
            neighbors.update([u, v])
    xy = coords[sorted(neighbors)]
    span = np.maximum(np.ptp(xy, axis=0), 0.5)
    pad = 0.75 * span
    return (xy[:, 0].min() - pad[0], xy[:, 0].max() + pad[0],
            xy[:, 1].min() - pad[1], xy[:, 1].max() + pad[1])


def draw_event_panel(
    ax: plt.Axes,
    raw: dict,
    coords: np.ndarray,
    nodes: pd.DataFrame,
    relation: pd.Series,
) -> None:
    draw_background(ax, raw)
    source = nodes[
        nodes.root_id.astype(str).eq(str(relation.source_root)) &
        nodes.pseudotime.astype(float).between(
            float(relation.source_window_start), float(relation.source_window_end)
        )
    ].drop_duplicates("node_id")
    receiver = nodes[
        nodes.root_id.astype(str).eq(str(relation.receiver_root)) &
        nodes.branch_id.astype(str).eq(str(relation.affected_branch)) &
        nodes.pseudotime.astype(float).between(
            float(relation.receiver_window_start), float(relation.receiver_window_end)
        )
    ].drop_duplicates("node_id")
    for part, color in [(source, ROOT_COLORS["R0"]), (receiver, ROOT_COLORS["R1"])]:
        idx = part.node_id.astype(int).to_numpy()
        ax.scatter(coords[idx, 0], coords[idx, 1], s=25, color=color,
                   alpha=0.90, linewidths=0, zorder=5)
    source_center = coords[source.node_id.astype(int)].mean(axis=0)
    receiver_center = coords[receiver.node_id.astype(int)].mean(axis=0)
    ax.annotate("", xy=receiver_center, xytext=source_center,
                arrowprops=dict(arrowstyle="-|>", color=TEAL, linewidth=2.2,
                                connectionstyle="arc3,rad=-0.16"), zorder=7)

    evidence = np.asarray([
        float(relation.raw_dependency),
        float(relation.environment_adjusted_dependency),
        float(relation.environment_trust),
        float(relation.positivity_overlap),
    ])
    labels = ["raw dependency", "environment-adjusted", "environment trust", "positivity overlap"]
    colors = [GRAY, TEAL, GREEN, BLUE]
    y = np.arange(len(labels))[::-1]
    inset = ax.inset_axes([0.05, 0.02, 0.90, 0.27])
    inset.hlines(y, 0, evidence, color=colors, linewidth=1.4)
    inset.scatter(evidence, y, s=30, c=colors, zorder=3)
    for x, yy in zip(evidence, y):
        inset.text(x + 0.025, yy, f"{x:.3f}", ha="left", va="center", fontsize=5.5)
    inset.set_xlim(0, 1)
    inset.set_ylim(-0.6, len(labels) - 0.4)
    inset.set_yticks(y, labels)
    inset.tick_params(axis="x", labelsize=5.5, length=2)
    inset.tick_params(axis="y", labelsize=5.5, length=0)
    for spine in ["left", "right", "top"]:
        inset.spines[spine].set_visible(False)
    ax.text(0.95, 0.31, f"q = {float(relation.primary_channel_q):.3f}",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=6.0, color=INK)


def make_figure(workspace: Path, output: Path) -> Path:
    run = workspace / RUN_RELATIVE
    phase_a = run / "phase_a_v4_frozen"
    phase_b = run / "phase_b_v3_8_frozen"
    phase_d = run / "phase_d_v5_frozen"

    raw = read_h5ad(run / "event/synthetic.h5ad", obs_columns=["root_id"])
    meta = read_h5ad(run / "formal_metacell/metacell_adata.h5ad")
    coords = np.asarray(meta["obsm"]["spatial"], dtype=float)
    nodes0 = pd.read_csv(phase_a / "T0_STATE_NODE_ASSIGNMENTS.csv")
    nodesf = pd.read_csv(phase_d / "M6_TFINAL_NODE_ASSIGNMENTS.csv")
    t0 = pd.read_csv(phase_d / "M4_T0_RELATION_INFERENCE_NO_TOPOLOGY_CHANGE.csv")
    t1 = pd.read_csv(phase_d / "M5_T1_FULL_INFERRED_RELATION_REFINED.csv")
    tfinal = pd.read_csv(phase_d / "M6_TFINAL_PRUNED.csv")
    relation = pd.read_csv(phase_b / "PHASE_B_CALLED_RELATIONS.csv").iloc[0]
    metrics = pd.read_csv(phase_d / "PHASE_D_INFERRED_REFINEMENT_METRICS.csv").iloc[0]

    removed_keys = edge_key(t0) - edge_key(t1)
    added_keys = edge_key(t1) - edge_key(t0)
    if len(removed_keys) != 1 or len(added_keys) != 1:
        raise ValueError("Expected exactly one locked local edge swap")
    _, removed_u, removed_v = next(iter(removed_keys))
    _, added_u, added_v = next(iter(added_keys))
    if float(metrics.inferred_topology_gain) <= 0 or float(metrics.rewiring_F1) != 1:
        raise ValueError("Locked positive-rewire contract changed")

    setup_style()
    fig = plt.figure(figsize=(12.0, 7.2), facecolor="white")
    gs = fig.add_gridspec(2, 6, left=0.045, right=0.985, bottom=0.08, top=0.965,
                          hspace=0.34, wspace=0.38, height_ratios=[1.02, 0.98])
    ax_a = fig.add_subplot(gs[0, 0:3])
    ax_b = fig.add_subplot(gs[0, 3:6])
    ax_c = fig.add_subplot(gs[1, 0:2])
    ax_d = fig.add_subplot(gs[1, 2:4])
    ax_e = fig.add_subplot(gs[1, 4:6])

    draw_tree(ax_a, raw, coords, t0, nodes0)
    panel_title(ax_a, "a", "Initial branch-scale T0")

    draw_event_panel(ax_b, raw, coords, nodes0, relation)
    panel_title(ax_b, "b", "Event-local CMI-E evidence (R0 to R1)")

    bounds = local_bounds(coords, pd.concat([t0, t1], ignore_index=True),
                          {removed_u, removed_v, added_u, added_v})
    t0_receiver = t0[t0.root_id.astype(str).eq(str(relation.receiver_root))]
    t1_receiver = t1[t1.root_id.astype(str).eq(str(relation.receiver_root))]
    nodes0_receiver = nodes0[nodes0.root_id.astype(str).eq(str(relation.receiver_root))]
    nodesf_receiver = nodesf[nodesf.root_id.astype(str).eq(str(relation.receiver_root))]
    draw_tree(ax_c, raw, coords, t0_receiver, nodes0_receiver,
              highlight=(removed_u, removed_v), highlight_color=ORANGE,
              highlight_style="dashed")
    draw_tree(ax_c, raw, coords, t0_receiver.iloc[0:0], nodes0_receiver,
              highlight=(added_u, added_v), highlight_color=GRAY,
              highlight_style="dotted")
    ax_c.set_xlim(bounds[0], bounds[1]); ax_c.set_ylim(bounds[2], bounds[3])
    panel_title(ax_c, "c", "Receiver branch before correction")

    draw_tree(ax_d, raw, coords, t1_receiver, nodesf_receiver,
              highlight=(added_u, added_v), highlight_color=TEAL)
    ax_d.set_xlim(bounds[0], bounds[1]); ax_d.set_ylim(bounds[2], bounds[3])
    panel_title(ax_d, "d", "Receiver branch after correction")

    draw_tree(ax_e, raw, coords, tfinal, nodesf)
    panel_title(ax_e, "e", "Final trajectory after retained local correction")
    ax_e.text(0.02, 0.03, "topology distance 25 to 23", transform=ax_e.transAxes,
              fontsize=6.5, color=INK, ha="left", va="bottom")

    fig.text(0.50, 0.025,
             "Locked CORE_05, replicate 23: one candidate-legal swap; connected and acyclic; "
             "no upstream violation; event edge retained after pruning.",
             ha="center", va="bottom", fontsize=6.5, color=GRAY)

    output = ensure_output(workspace, output)
    stem = output / "Locked_CORE05_relation_conditioned_local_rewire"
    save_figure(fig, stem, dpi=400)
    plt.close(fig)

    t0.to_csv(output / "SOURCE_DATA_CORE05_T0.csv", index=False)
    t1.to_csv(output / "SOURCE_DATA_CORE05_T1.csv", index=False)
    tfinal.to_csv(output / "SOURCE_DATA_CORE05_Tfinal.csv", index=False)
    pd.DataFrame([relation]).to_csv(output / "SOURCE_DATA_CORE05_CMI_E_relation.csv", index=False)
    pd.DataFrame([metrics]).to_csv(output / "SOURCE_DATA_CORE05_refinement_metrics.csv", index=False)
    return stem.with_suffix(".png")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(make_figure(args.workspace.resolve(), args.output))


if __name__ == "__main__":
    main()
