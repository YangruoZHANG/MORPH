#!/usr/bin/env python3
"""Assemble three paper figures from the final frozen NicheForest evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import anndata as ad
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import networkx as nx
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


RED = "#C84555"
BLUE = "#2F6FC2"
GREEN = "#238B57"
ORANGE = "#D97924"
TEAL = "#188C98"
PURPLE = "#7C6BB0"
GRAY = "#7C8793"
LIGHT = "#D6DCE2"
PALE = "#EFF2F4"
INK = "#20252A"
ROOT_COLORS = {"R0": RED, "R1": BLUE, "R2": GREEN}
MM = 1 / 25.4


def setup_style() -> None:
    mpl.use("Agg")
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "font.size": 7.2,
        "axes.labelsize": 7.2,
        "axes.titlesize": 8.0,
        "axes.titleweight": "bold",
        "axes.linewidth": 0.7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "legend.fontsize": 6.2,
        "legend.frameon": False,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
    })


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_figure(fig: plt.Figure, output: Path, stem: str) -> None:
    fig.savefig(output / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(output / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(output / f"{stem}.svg", bbox_inches="tight")
    fig.savefig(output / f"{stem}.tiff", dpi=600, bbox_inches="tight")
    plt.close(fig)


def clean_embedding(ax: plt.Axes) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("")
    ax.set_ylabel("")
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.grid(False)


def panel_title(ax: plt.Axes, label: str, title: str) -> None:
    ax.set_title(f"{label}  {title}", loc="left", pad=4, fontsize=8.0, fontweight="bold")


def section_title(fig: plt.Figure, y: float, label: str, title: str) -> None:
    fig.text(0.025, y, f"{label}  {title}", fontsize=10.0, fontweight="bold", va="bottom")


def section_title_above(fig: plt.Figure, axes: list[plt.Axes], label: str, title: str, pad: float = 0.027) -> None:
    y = max(ax.get_position().y1 for ax in axes) + pad
    section_title(fig, y, label, title)


def add_edges(
    ax: plt.Axes,
    coords: np.ndarray,
    edges: pd.DataFrame,
    color: str,
    alpha: float,
    linewidth: float,
    zorder: int = 2,
) -> None:
    if edges.empty:
        return
    pairs = edges[["source", "target"]].to_numpy(int)
    valid = (
        (pairs[:, 0] >= 0) & (pairs[:, 0] < len(coords))
        & (pairs[:, 1] >= 0) & (pairs[:, 1] < len(coords))
    )
    pairs = pairs[valid]
    segments = np.stack([coords[pairs[:, 0]], coords[pairs[:, 1]]], axis=1)
    ax.add_collection(LineCollection(segments, colors=color, alpha=alpha, linewidths=linewidth, zorder=zorder))


def branch_palette(nodes: pd.DataFrame) -> dict[str, str]:
    palette = {}
    for root_id, part in nodes.groupby("root_id", sort=True):
        branches = sorted(part.branch_id.astype(str).unique())
        base = mpl.colors.to_rgb(ROOT_COLORS[str(root_id)])
        for index, branch in enumerate(branches):
            blend = 0.12 + 0.30 * index / max(len(branches) - 1, 1)
            rgb = tuple((1 - blend) * value + blend for value in base)
            palette[str(branch)] = mpl.colors.to_hex(rgb)
    return palette


def read_candidate_subset(path: Path, node_sets: dict[str, set[int]], per_root: int = 1400) -> dict[str, pd.DataFrame]:
    pieces = {root: [] for root in node_sets}
    for chunk in pd.read_csv(path, chunksize=200000):
        eligible = chunk.trajectory_edge_eligible.astype(str).str.lower().isin(["true", "1"])
        chunk = chunk.loc[eligible]
        for root_id, node_set in node_sets.items():
            keep = chunk.source.astype(int).isin(node_set) & chunk.target.astype(int).isin(node_set)
            if keep.any():
                pieces[root_id].append(chunk.loc[keep, ["source", "target", "D_joint", "edge_graph_role"]])
    result = {}
    for root_id, frames in pieces.items():
        local = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["source", "target", "D_joint"])
        local["u"] = np.minimum(local.source.astype(int), local.target.astype(int))
        local["v"] = np.maximum(local.source.astype(int), local.target.astype(int))
        local = local.sort_values(["D_joint", "u", "v"], kind="mergesort").drop_duplicates(["u", "v"])
        result[root_id] = local.head(per_root).copy()
    return result


def load_breast(root: Path) -> dict:
    p6 = root / "outputs" / "NicheForest_paper_frozen_candidate" / "P6_frozen_breast"
    phase_a = p6 / "phase_a"
    adata_path = root / "outputs" / "tme_v7_4_3_3_anchor_bridge_all7" / "xenium_breast" / "metacell_adata.h5ad"
    adata = ad.read_h5ad(adata_path)
    if adata.shape != (5405, 313):
        raise ValueError(f"Unexpected breast metacell object: {adata.shape}")
    matrix = adata.X.toarray() if sparse.issparse(adata.X) else np.asarray(adata.X)
    matrix = np.log1p(np.maximum(matrix.astype(float), 0.0))
    scaled = StandardScaler().fit_transform(matrix)
    embedding = PCA(n_components=2, random_state=0).fit_transform(scaled)
    spatial_xy = adata.obs[["spatial_x", "spatial_y"]].to_numpy(float)
    nodes = pd.read_csv(phase_a / "T0_STATE_NODE_ASSIGNMENTS.csv")
    edges = pd.read_csv(phase_a / "T0_FINE_TRAJECTORY_EDGES.csv")
    state_edges = pd.read_csv(phase_a / "T0_STATE_BACKBONE_EDGES.csv")
    soft = pd.read_csv(phase_a / "P6_FROZEN_SOFT_MEMBERSHIP.csv").set_index("unit_id")
    soft = soft.reindex(adata.obs_names.astype(str)).fillna(0.0)
    node_sets = {root_id: set(part.node_id.astype(int)) for root_id, part in nodes.groupby("root_id")}
    candidate = read_candidate_subset(phase_a / "C1_MULTIRESOLUTION_CANDIDATE_EDGES.csv", node_sets)
    return {
        "p6": p6,
        "adata_path": adata_path,
        "adata": adata,
        "embedding": embedding,
        "spatial": spatial_xy,
        "nodes": nodes,
        "edges": edges,
        "state_edges": state_edges,
        "soft": soft,
        "candidate": candidate,
    }


def draw_breast_t0(ax: plt.Axes, breast: dict, coords: np.ndarray, spatial: bool = False) -> None:
    ax.scatter(coords[:, 0], coords[:, 1], s=1.5, color="#CCD2D8", alpha=0.24, linewidths=0, rasterized=True)
    for root_id in ["R0", "R1", "R2"]:
        local_nodes = breast["nodes"][breast["nodes"].root_id.astype(str).eq(root_id)]
        unique = local_nodes.drop_duplicates("node_id")
        ax.scatter(
            coords[unique.node_id.astype(int), 0], coords[unique.node_id.astype(int), 1],
            s=3.2, color=ROOT_COLORS[root_id], alpha=0.22, linewidths=0, rasterized=True, zorder=2,
        )
        centroids = {}
        for state_id, part in local_nodes.groupby("state_id", sort=True):
            idx = part.node_id.astype(int).to_numpy()
            centroids[str(state_id)] = coords[idx].mean(axis=0)
        state_edges = breast["state_edges"][breast["state_edges"].root_id.astype(str).eq(root_id)]
        segments = []
        for row in state_edges.itertuples(index=False):
            source = centroids.get(str(row.source_state))
            target = centroids.get(str(row.target_state))
            if source is not None and target is not None:
                segments.append([source, target])
        if segments:
            ax.add_collection(LineCollection(segments, colors=ROOT_COLORS[root_id], alpha=0.90,
                                             linewidths=1.35, zorder=3))
        state_xy = np.asarray(list(centroids.values()))
        ax.scatter(state_xy[:, 0], state_xy[:, 1], s=18, color=ROOT_COLORS[root_id], edgecolor="white",
                   linewidth=0.35, zorder=4)
        root_xy = centroids.get("root")
        if root_xy is not None:
            ax.scatter(root_xy[0], root_xy[1], marker="*", s=68, color=ROOT_COLORS[root_id],
                       edgecolor=INK, linewidth=0.65, zorder=5)
    clean_embedding(ax)
    if spatial:
        ax.invert_yaxis()


def collapse_breast_nodes(breast: dict) -> pd.DataFrame:
    soft = breast["soft"]
    rows = []
    for unit, part in breast["nodes"].groupby("unit_id", sort=True):
        ranked = part.copy()
        ranked["selection"] = [float(soft.loc[str(unit), str(root)]) for root in ranked.root_id]
        rows.append(ranked.sort_values(["selection", "root_id"], ascending=[False, True], kind="mergesort").iloc[0])
    return pd.DataFrame(rows)


def draw_support_bars(ax: plt.Axes) -> None:
    labels = ["lymphoid coverage", "soft multi-root eligibility", "structural multi-tree sharing"]
    values = [0.883, 0.6557191393, 0.1064552661]
    colors = [BLUE, ORANGE, GREEN]
    y = np.arange(3)[::-1]
    ax.barh(y, values, height=0.48, color=colors)
    for yi, value in zip(y, values):
        ax.text(value + 0.025, yi, f"{100 * value:.1f}%", va="center", fontsize=7.0, color=INK)
    ax.set_yticks(y, labels)
    ax.set_xlim(0, 1.03)
    ax.set_xlabel("fraction")
    ax.grid(axis="x", color="#E7EAED", lw=0.6)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)


def draw_root_identity(ax: plt.Axes, p8_dir: Path) -> None:
    frame = pd.read_csv(p8_dir / "P8_ROOT_IDENTITY_AUDIT.csv").iloc[::-1].reset_index(drop=True)
    frame["pair"] = frame.root_a.astype(str) + " vs " + frame.root_b.astype(str)
    y = np.arange(len(frame))
    ax.axvline(0.5, color=LIGHT, ls="--", lw=1.0)
    ax.hlines(y, 0, frame.standardized_centroid_distance, color=LIGHT, lw=1.2)
    colors = np.where(frame.passes_primary_gate.astype(bool), BLUE, GRAY)
    ax.scatter(frame.standardized_centroid_distance, y, c=colors, s=28, edgecolor="white", lw=0.5, zorder=2)
    for yi, value in zip(y, frame.standardized_centroid_distance):
        ax.text(value + 0.025, yi, f"{value:.2f}", va="center", fontsize=6.5)
    ax.set_yticks(y, frame.pair)
    ax.set_xlim(0, 1.03)
    ax.set_xlabel("signature distance")
    ax.grid(axis="x", color="#E7EAED", lw=0.6)


def draw_branch_biology(ax: plt.Axes, p8_dir: Path) -> None:
    branch = pd.read_csv(p8_dir / "P8_BRANCH_IDENTITY_AUDIT.csv")
    progression = pd.read_csv(p8_dir / "P8_CONTINUOUS_PSEUDOTIME_FUNCTIONS.csv")
    ordered = progression.groupby(["root_id", "branch_id"], sort=True).qualifying_progression.sum().rename("ordered").reset_index()
    frame = branch.merge(ordered, on=["root_id", "branch_id"]).sort_values(["root_id", "branch_id"], ascending=False)
    y = np.arange(len(frame))
    ax.hlines(y, frame.ordered, frame.n_qualifying_specializations, color=LIGHT, lw=1.3)
    ax.scatter(frame.n_qualifying_specializations, y, s=26, color=BLUE, label="specialization")
    ax.scatter(frame.ordered, y, s=26, facecolor="white", edgecolor=ORANGE, lw=1.2, label="ordered change")
    ax.set_yticks(y, frame.branch_id.astype(str))
    ax.set_xlim(0, 45)
    ax.set_xlabel("qualifying scores (of 43)")
    ax.grid(axis="x", color="#E7EAED", lw=0.6)
    ax.legend(loc="upper right")


def draw_tradeoff(ax: plt.Axes, p9_dir: Path) -> None:
    frame = pd.read_csv(p9_dir / "P9_BIOLOGICAL_EFFECT_SIZES.csv")
    frame = frame[frame.comparison.eq("multi_tree_minus_complexity_matched_global")].copy()
    order = ["program_purity", "program_separation", "functional_continuity"]
    labels = {"program_purity": "program purity", "program_separation": "program separation", "functional_continuity": "functional continuity"}
    frame["order"] = frame.metric.map({name: index for index, name in enumerate(order)})
    frame = frame.sort_values("order")
    y = np.arange(len(frame))
    ax.axvline(0, color=INK, lw=0.8)
    for yi, row in zip(y, frame.itertuples(index=False)):
        color = GREEN if row.point_delta > 0 else ORANGE
        ax.errorbar(
            row.point_delta, yi,
            xerr=[[row.point_delta - row.paired_ci_low], [row.paired_ci_high - row.point_delta]],
            fmt="o", color=color, markeredgecolor="white", markeredgewidth=0.5,
            capsize=2.2, elinewidth=1.4, markersize=5.2,
        )
        ax.text(row.point_delta + (0.01 if row.point_delta > 0 else -0.01), yi, f"{row.point_delta:+.3f}",
                ha="left" if row.point_delta > 0 else "right", va="center", fontsize=6.5)
    ax.set_yticks(y, [labels[name] for name in frame.metric])
    ax.set_xlim(-0.12, 0.24)
    ax.set_xlabel("multi-tree minus matched single-tree")
    ax.grid(axis="x", color="#E7EAED", lw=0.6)


def make_figure1(root: Path, output: Path, breast: dict) -> None:
    p8 = root / "outputs" / "NicheForest_paper_frozen_candidate" / "P8_breast_biological_validation"
    p9 = root / "outputs" / "NicheForest_paper_frozen_candidate" / "P9_multitree_vs_singletree"
    cluster_path = (
        root / "outputs" / "CB_figure_v7_8_1_FROZEN_trajectory_embedding_connected_rebuild"
        / "01_all_datasets_graph_constrained_clusters_auto_k_detailed" / "xenium_breast" / "stages"
        / "02A_current_formal_clusters_three_panel_lowercase_nofooter.png"
    )
    fig = plt.figure(figsize=(183 * MM, 205 * MM))
    outer = fig.add_gridspec(3, 1, height_ratios=[0.80, 1.12, 0.86], hspace=0.43, top=0.950, bottom=0.055, left=0.055, right=0.985)

    ax_a = fig.add_subplot(outer[0])
    ax_a.imshow(plt.imread(cluster_path))
    ax_a.axis("off")
    section_title(fig, 0.968, "A", "Graph-constrained metacell states")

    row_b = outer[1].subgridspec(1, 3, wspace=0.25)
    ax_b1, ax_b2, ax_b3 = [fig.add_subplot(row_b[0, index]) for index in range(3)]
    draw_breast_t0(ax_b1, breast, breast["spatial"], spatial=True)
    panel_title(ax_b1, "a", "Spatial T0")
    draw_breast_t0(ax_b2, breast, breast["embedding"])
    panel_title(ax_b2, "b", "Expression-space T0")
    draw_support_bars(ax_b3)
    panel_title(ax_b3, "c", "Support semantics")
    section_title_above(fig, [ax_b1, ax_b2, ax_b3], "B", "Frozen root-conditioned trajectories")

    row_c = outer[2].subgridspec(1, 3, wspace=0.36)
    ax_c1, ax_c2, ax_c3 = [fig.add_subplot(row_c[0, index]) for index in range(3)]
    draw_root_identity(ax_c1, p8)
    panel_title(ax_c1, "a", "Root-conditioned profiles")
    draw_branch_biology(ax_c2, p8)
    panel_title(ax_c2, "b", "Branch-level biology")
    draw_tradeoff(ax_c3, p9)
    panel_title(ax_c3, "c", "Representation trade-off")
    section_title_above(fig, [ax_c1, ax_c2, ax_c3], "C", "Biological structure and matched-control evaluation")
    save_figure(fig, output, "Figure1_frozen_root_conditioned_representation")


def draw_candidate_panel(ax: plt.Axes, breast: dict, root_id: str) -> None:
    coords = breast["embedding"]
    ax.scatter(coords[:, 0], coords[:, 1], s=1.2, color="#D3D8DD", alpha=0.18, linewidths=0, rasterized=True)
    add_edges(ax, coords, breast["candidate"][root_id], ROOT_COLORS[root_id], 0.22, 0.42, zorder=1)
    nodes = breast["nodes"][breast["nodes"].root_id.astype(str).eq(root_id)].drop_duplicates("node_id")
    ax.scatter(coords[nodes.node_id.astype(int), 0], coords[nodes.node_id.astype(int), 1], s=3.5,
               color=ROOT_COLORS[root_id], alpha=0.50, linewidths=0, rasterized=True)
    roots = nodes[nodes.is_root.astype(bool)]
    ax.scatter(coords[roots.node_id.astype(int), 0], coords[roots.node_id.astype(int), 1], marker="*", s=52,
               color=ROOT_COLORS[root_id], edgecolor=INK, linewidth=0.6, zorder=4)
    clean_embedding(ax)


def draw_soft_panels(axes: list[plt.Axes], breast: dict) -> None:
    coords = breast["embedding"]
    values = breast["soft"][["R0", "R1", "R2"]].to_numpy(float)
    positive = values.max(axis=1) > 0
    dominant = values.argmax(axis=1)
    colors = np.array([ROOT_COLORS["R0"], ROOT_COLORS["R1"], ROOT_COLORS["R2"]])
    axes[0].scatter(coords[:, 0], coords[:, 1], s=1.2, color="#D3D8DD", alpha=0.16, linewidths=0, rasterized=True)
    axes[0].scatter(coords[positive, 0], coords[positive, 1], s=5.2, c=colors[dominant[positive]], alpha=0.72, linewidths=0, rasterized=True)
    panel_title(axes[0], "a", "Primary root")

    shared = (values >= 0.20).sum(axis=1) >= 2
    root_specific = positive & ~shared
    axes[1].scatter(coords[:, 0], coords[:, 1], s=1.2, color="#D3D8DD", alpha=0.15, linewidths=0, rasterized=True)
    axes[1].scatter(coords[root_specific, 0], coords[root_specific, 1], s=4.5, color=BLUE, alpha=0.55, linewidths=0, rasterized=True)
    axes[1].scatter(coords[shared, 0], coords[shared, 1], s=5.2, color=ORANGE, alpha=0.72, linewidths=0, rasterized=True)
    panel_title(axes[1], "b", "Shared support")

    normalized = values / np.maximum(values.sum(axis=1, keepdims=True), 1e-12)
    entropy = -np.sum(normalized * np.log(normalized + 1e-12), axis=1) / np.log(3)
    axes[2].scatter(coords[:, 0], coords[:, 1], s=1.2, color="#D3D8DD", alpha=0.12, linewidths=0, rasterized=True)
    sc = axes[2].scatter(coords[positive, 0], coords[positive, 1], s=5.2, c=entropy[positive], cmap="YlOrBr", vmin=0, vmax=1,
                         alpha=0.78, linewidths=0, rasterized=True)
    cb = plt.colorbar(sc, ax=axes[2], fraction=0.040, pad=0.015)
    cb.set_label("entropy", fontsize=6.2)
    cb.ax.tick_params(labelsize=5.8)
    panel_title(axes[2], "c", "Membership ambiguity")
    for ax in axes:
        clean_embedding(ax)


def draw_tau_panel(ax: plt.Axes, breast: dict, coords: np.ndarray, spatial: bool = False) -> None:
    collapsed = collapse_breast_nodes(breast)
    ax.scatter(coords[:, 0], coords[:, 1], s=1.2, color="#D3D8DD", alpha=0.14, linewidths=0, rasterized=True)
    for root_id, part in collapsed.groupby("root_id", sort=True):
        cmap = LinearSegmentedColormap.from_list(f"{root_id}_tau", [INK, ROOT_COLORS[str(root_id)], "#F4F4F4"])
        idx = part.node_id.astype(int).to_numpy()
        ax.scatter(coords[idx, 0], coords[idx, 1], s=5.0, c=part.pseudotime.to_numpy(float), cmap=cmap,
                   vmin=0, vmax=1, alpha=0.75, linewidths=0, rasterized=True)
    for root_id, part in breast["nodes"][breast["nodes"].is_root.astype(bool)].groupby("root_id"):
        idx = part.node_id.astype(int).to_numpy()
        ax.scatter(coords[idx, 0], coords[idx, 1], marker="*", s=58, color=ROOT_COLORS[str(root_id)], edgecolor=INK, lw=0.6, zorder=5)
    clean_embedding(ax)
    if spatial:
        ax.invert_yaxis()


def draw_cmie_heatmap(ax: plt.Axes, abstention: pd.DataFrame) -> None:
    columns = ["raw_dependency", "environment_adjusted_dependency", "environment_drop", "environment_trust", "environment_conflict"]
    labels = ["raw dep.", "env.-adjusted", "env. drop", "env. trust", "env. conflict"]
    frame = abstention.copy()
    frame["pair"] = frame.source_root.astype(str) + "→" + frame.receiver_root.astype(str)
    raw = frame[columns].to_numpy(float)
    minimum = raw.min(axis=0, keepdims=True)
    span = raw.max(axis=0, keepdims=True) - minimum
    normalized = np.divide(raw - minimum, span, out=np.zeros_like(raw), where=span > 0)
    image = ax.imshow(normalized, cmap="YlGnBu", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(np.arange(len(columns)), labels, rotation=28, ha="right")
    ax.set_yticks(np.arange(len(frame)), frame.pair)
    for i in range(raw.shape[0]):
        for j in range(raw.shape[1]):
            value = raw[i, j]
            text = f"{value:.2f}" if columns[j] in ["environment_drop", "environment_trust"] else f"{value:.1e}"
            ax.text(j, i, text, ha="center", va="center", fontsize=5.2,
                    color="white" if normalized[i, j] > 0.58 else INK)
    cb = plt.colorbar(image, ax=ax, fraction=0.025, pad=0.015)
    cb.set_label("channel-wise normalized", fontsize=6.2)
    cb.ax.tick_params(labelsize=5.8)


def draw_multiscale_q(ax: plt.Axes, abstention: pd.DataFrame) -> None:
    frame = abstention.copy()
    frame["pair"] = frame.source_root.astype(str) + "→" + frame.receiver_root.astype(str)
    y = np.arange(len(frame))
    ax.axvline(0.15, color=ORANGE, ls="--", lw=1.0, label="q gate")
    ax.scatter(frame.scale065_primary_q, y + 0.10, s=22, color=BLUE, label="scale 0.65")
    ax.scatter(frame.scale080_primary_q, y - 0.10, s=22, facecolor="white", edgecolor=GREEN, lw=1.0, label="scale 0.80")
    ax.set_yticks(y, frame.pair)
    ax.set_xlim(0, 1.04)
    ax.set_xlabel("primary-channel q")
    ax.grid(axis="x", color="#E7EAED", lw=0.6)
    ax.legend(loc="lower right")


def draw_localization(ax: plt.Axes, abstention: pd.DataFrame) -> None:
    frame = abstention.copy()
    frame["pair"] = frame.source_root.astype(str) + "→" + frame.receiver_root.astype(str)
    y = np.arange(len(frame))
    values = frame.multiscale_localized_branch_support_fraction.to_numpy(float)
    colors = np.where(values >= 0.15, TEAL, GRAY)
    ax.axvline(0.15, color=ORANGE, ls="--", lw=1.0, label="localization gate")
    ax.barh(y, values, color=colors, height=0.52)
    ax.set_yticks(y, frame.pair)
    ax.set_xlim(0, max(0.22, values.max() + 0.03))
    ax.set_xlabel("localized branch support")
    ax.grid(axis="x", color="#E7EAED", lw=0.6)


def flow_box(ax: plt.Axes, xy: tuple[float, float], text: str, color: str, width: float = 0.22) -> None:
    x, y = xy
    patch = FancyBboxPatch((x - width / 2, y - 0.07), width, 0.14, boxstyle="round,pad=0.012,rounding_size=0.015",
                           facecolor="white", edgecolor=color, linewidth=1.25)
    ax.add_patch(patch)
    ax.text(x, y, text, ha="center", va="center", fontsize=6.4, color=INK)


def draw_decision_flow(ax: plt.Axes) -> None:
    items = [
        (0.10, "6 directed\npairs", BLUE),
        (0.35, "5 CMI-E\nchannels", TEAL),
        (0.60, "0 multiscale\ncalls", ORANGE),
        (0.85, "T0\nretained", GREEN),
    ]
    for x, text, color in items:
        flow_box(ax, (x, 0.58), text, color)
    for left, right in zip(items[:-1], items[1:]):
        ax.add_patch(FancyArrowPatch((left[0] + 0.12, 0.58), (right[0] - 0.12, 0.58), arrowstyle="-|>",
                                     mutation_scale=9, lw=1.0, color=GRAY))
    ax.text(0.50, 0.22, "significance may abstain; no topology change is forced", ha="center", va="center", fontsize=6.6, color=GRAY)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")


def make_figure2(root: Path, output: Path, breast: dict) -> None:
    abstention = pd.read_csv(breast["p6"] / "P6_RELATION_ABSTENTION_AUDIT.csv")
    fig = plt.figure(figsize=(183 * MM, 245 * MM))
    outer = fig.add_gridspec(4, 1, height_ratios=[0.82, 0.82, 0.92, 1.15], hspace=0.52,
                             top=0.948, bottom=0.045, left=0.055, right=0.985)

    row_a = outer[0].subgridspec(1, 3, wspace=0.18)
    axes_a = [fig.add_subplot(row_a[0, i]) for i in range(3)]
    for index, (ax, root_id) in enumerate(zip(axes_a, ["R0", "R1", "R2"])):
        draw_candidate_panel(ax, breast, root_id)
        panel_title(ax, chr(ord("a") + index), f"Candidate graph ({root_id})")
    section_title_above(fig, axes_a, "A", "Root-conditioned candidate trajectories", pad=0.030)

    row_b = outer[1].subgridspec(1, 3, wspace=0.22)
    axes_b = [fig.add_subplot(row_b[0, i]) for i in range(3)]
    draw_soft_panels(axes_b, breast)
    section_title_above(fig, axes_b, "B", "Soft root assignment")

    row_c = outer[2].subgridspec(1, 3, wspace=0.22)
    ax_c1, ax_c2, ax_c3 = [fig.add_subplot(row_c[0, i]) for i in range(3)]
    draw_breast_t0(ax_c1, breast, breast["embedding"])
    panel_title(ax_c1, "a", "Branch-scale T0")
    draw_tau_panel(ax_c2, breast, breast["embedding"])
    panel_title(ax_c2, "b", "Root-conditioned tau0")
    draw_tau_panel(ax_c3, breast, breast["spatial"], spatial=True)
    panel_title(ax_c3, "c", "Spatial tau0")
    section_title_above(fig, [ax_c1, ax_c2, ax_c3], "C", "Primary trajectory representation")

    row_d = outer[3].subgridspec(2, 3, height_ratios=[0.94, 0.76], width_ratios=[1.25, 0.88, 0.88], hspace=0.82, wspace=0.38)
    ax_d = fig.add_subplot(row_d[0, :])
    draw_cmie_heatmap(ax_d, abstention)
    panel_title(ax_d, "a", "Event-local CMI-E evidence channels")
    ax_e1 = fig.add_subplot(row_d[1, 0])
    draw_multiscale_q(ax_e1, abstention)
    panel_title(ax_e1, "b", "Multiscale significance")
    ax_e2 = fig.add_subplot(row_d[1, 1])
    draw_localization(ax_e2, abstention)
    panel_title(ax_e2, "c", "Event localization")
    ax_e3 = fig.add_subplot(row_d[1, 2])
    draw_decision_flow(ax_e3)
    panel_title(ax_e3, "d", "Abstention outcome")
    section_title_above(fig, [ax_d], "D", "Conservative cross-trajectory association layer")
    save_figure(fig, output, "Figure2_frozen_pipeline_with_CMI_E")


def load_sim(root: Path) -> dict:
    run = root / "outputs" / "NicheForest_paper_frozen_candidate" / "P4_root_conditioned_benchmark" / "runs" / "sim_K2_sep"
    phase_a = run / "nicheforest_run" / "phase_a"
    adata_path = run / "nicheforest_inputs" / "metacell_adata.h5ad"
    adata = ad.read_h5ad(adata_path)
    nodes = pd.read_csv(phase_a / "T0_STATE_NODE_ASSIGNMENTS.csv")
    fine_edges = pd.read_csv(phase_a / "T0_FINE_TRAJECTORY_EDGES.csv")
    state_edges = pd.read_csv(phase_a / "T0_STATE_BACKBONE_EDGES.csv")
    candidate_frames = []
    for chunk in pd.read_csv(phase_a / "C1_MULTIRESOLUTION_CANDIDATE_EDGES.csv", chunksize=100000):
        keep = chunk.trajectory_edge_eligible.astype(str).str.lower().isin(["true", "1"])
        candidate_frames.append(chunk.loc[keep, ["source", "target", "D_joint"]])
    candidate_all = pd.concat(candidate_frames, ignore_index=True).sort_values("D_joint", kind="mergesort")
    origin = adata.obs["origin"].astype(str).to_numpy()
    source = candidate_all.source.astype(int).to_numpy()
    target = candidate_all.target.astype(int).to_numpy()
    same_origin = origin[source] == origin[target]
    balanced = []
    for value in sorted(np.unique(origin)):
        keep = same_origin & (origin[source] == value)
        balanced.append(candidate_all.loc[keep].head(1100))
    balanced.append(candidate_all.loc[~same_origin].head(200))
    candidate = pd.concat(balanced, ignore_index=True).drop_duplicates(["source", "target"])
    return {"adata": adata, "adata_path": adata_path, "nodes": nodes, "fine_edges": fine_edges,
            "state_edges": state_edges, "candidate": candidate, "coords": np.asarray(adata.obsm["spatial"], dtype=float)}


def sim_background(ax: plt.Axes, sim: dict, color_by: str = "origin") -> None:
    values = sim["adata"].obs[color_by].astype(str)
    palette = {"0": ORANGE, "1": BLUE}
    for value in sorted(values.unique()):
        use = values.eq(value).to_numpy()
        ax.scatter(sim["coords"][use, 0], sim["coords"][use, 1], s=6.0, color=palette.get(value, GRAY),
                   alpha=0.68, linewidths=0, rasterized=True, label=f"Origin {value}")
    clean_embedding(ax)


def draw_sim_candidate(ax: plt.Axes, sim: dict) -> None:
    ax.scatter(sim["coords"][:, 0], sim["coords"][:, 1], s=4.2, color="#D5D9DE", alpha=0.28, linewidths=0, rasterized=True)
    add_edges(ax, sim["coords"], sim["candidate"], GRAY, 0.20, 0.38)
    roots = sim["nodes"][sim["nodes"].is_root.astype(bool)].drop_duplicates("node_id")
    for root_id, part in roots.groupby("root_id"):
        idx = part.node_id.astype(int).to_numpy()
        ax.scatter(sim["coords"][idx, 0], sim["coords"][idx, 1], marker="*", s=52,
                   color=ROOT_COLORS[str(root_id)], edgecolor=INK, lw=0.6, zorder=4)
    clean_embedding(ax)


def draw_sim_branches(ax: plt.Axes, sim: dict) -> None:
    ax.scatter(sim["coords"][:, 0], sim["coords"][:, 1], s=3.5, color="#D5D9DE", alpha=0.20, linewidths=0, rasterized=True)
    palette = branch_palette(sim["nodes"])
    for (root_id, branch_id), part in sim["nodes"].groupby(["root_id", "branch_id"], sort=True):
        unique = part.drop_duplicates("node_id")
        idx = unique.node_id.astype(int).to_numpy()
        ax.scatter(sim["coords"][idx, 0], sim["coords"][idx, 1], s=5.2, color=palette[str(branch_id)], alpha=0.72,
                   linewidths=0, rasterized=True)
    for root_id, part in sim["nodes"][sim["nodes"].is_root.astype(bool)].groupby("root_id"):
        idx = part.node_id.astype(int).to_numpy()
        ax.scatter(sim["coords"][idx, 0], sim["coords"][idx, 1], marker="*", s=58,
                   color=ROOT_COLORS[str(root_id)], edgecolor=INK, lw=0.6, zorder=5)
    clean_embedding(ax)


def collapse_sim_nodes(sim: dict) -> pd.DataFrame:
    rows = []
    for _, part in sim["nodes"].groupby("unit_id", sort=True):
        rows.append(part.sort_values(["membership", "root_id"], ascending=[False, True], kind="mergesort").iloc[0])
    return pd.DataFrame(rows)


def draw_sim_tau(ax: plt.Axes, sim: dict) -> None:
    frame = collapse_sim_nodes(sim)
    idx = frame.node_id.astype(int).to_numpy()
    sc = ax.scatter(sim["coords"][idx, 0], sim["coords"][idx, 1], s=6.0, c=frame.pseudotime,
                    cmap="viridis", vmin=0, vmax=1, alpha=0.78, linewidths=0, rasterized=True)
    cb = plt.colorbar(sc, ax=ax, fraction=0.042, pad=0.016)
    cb.set_label("tau0", fontsize=6.2)
    cb.ax.tick_params(labelsize=5.8)
    clean_embedding(ax)


def layered_layout(graph: nx.DiGraph, roots: list[str]) -> dict[str, tuple[float, float]]:
    depths = {}
    for root in roots:
        if root not in graph:
            continue
        for node, distance in nx.single_source_shortest_path_length(graph, root).items():
            depths[node] = min(depths.get(node, distance), distance)
    for node in graph.nodes:
        depths.setdefault(node, 0)
    groups = {}
    for node, depth in depths.items():
        groups.setdefault(int(depth), []).append(node)
    positions = {}
    for depth, nodes in sorted(groups.items()):
        nodes = sorted(nodes)
        ys = np.linspace(-0.5 * (len(nodes) - 1), 0.5 * (len(nodes) - 1), len(nodes))
        for node, y in zip(nodes, ys):
            positions[node] = (float(depth), float(y))
    return positions


def draw_sim_topologies(ax_left: plt.Axes, ax_right: plt.Axes, sim: dict) -> None:
    truth_frame = pd.DataFrame(sim["adata"].uns["milestone_network"])
    truth = nx.DiGraph()
    truth.add_edges_from((str(row.iloc[0]), str(row.iloc[1])) for _, row in truth_frame.iterrows())
    truth_roots = [str(value) for value in sim["adata"].uns["roots"]]
    predicted = nx.DiGraph()
    for row in sim["state_edges"].itertuples(index=False):
        predicted.add_edge(f"{row.root_id}:{row.source_state}", f"{row.root_id}:{row.target_state}")
    predicted_roots = [f"{root}:root" for root in sorted(sim["state_edges"].root_id.astype(str).unique())]
    for ax, graph, roots, title, color in [
        (ax_left, truth, truth_roots, "Ground truth", TEAL),
        (ax_right, predicted, predicted_roots, "Current T0 state backbone", PURPLE),
    ]:
        pos = layered_layout(graph, roots)
        nx.draw_networkx_edges(graph, pos, ax=ax, arrows=True, arrowstyle="-|>", arrowsize=7, width=0.9, edge_color="#59616B")
        node_colors = [ORANGE if node in roots else color for node in graph.nodes]
        nx.draw_networkx_nodes(graph, pos, ax=ax, node_color=node_colors, node_size=58, edgecolors="white", linewidths=0.45)
        short_labels = {node: node.split(":", 1)[-1] for node in graph.nodes}
        nx.draw_networkx_labels(graph, pos, labels=short_labels, ax=ax, font_size=4.7)
        ax.set_title(title, fontsize=7.3, fontweight="bold")
        ax.axis("off")


def draw_p4_heatmap(ax: plt.Axes, p4_dir: Path) -> None:
    frame = pd.read_csv(p4_dir / "P4_CORE_PAIRED_DELTA.csv").set_index("dataset")
    columns = ["delta_branch_ARI_rootwise", "delta_topology_F1", "delta_pseudotime_spearman"]
    labels = ["Branch ARI", "Topology F1", "Pseudotime"]
    data = frame[columns].to_numpy(float)
    vmax = max(abs(data.min()), abs(data.max()))
    image = ax.imshow(data, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(np.arange(3), labels, rotation=28, ha="right")
    ax.set_yticks(np.arange(len(frame)), frame.index)
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            ax.text(j, i, f"{data[i, j]:+.2f}", ha="center", va="center", fontsize=5.1,
                    color="white" if abs(data[i, j]) > 0.58 * vmax else INK)
    cb = plt.colorbar(image, ax=ax, fraction=0.032, pad=0.018)
    cb.set_label("current T0 − root-conditioned MSF", fontsize=6.0)
    cb.ax.tick_params(labelsize=5.6)


def draw_relation_metrics(ax: plt.Axes) -> None:
    labels = ["precision", "recall", "null safety"]
    values = [0.692, 0.321, 1.0]
    colors = [BLUE, ORANGE, GREEN]
    x = np.arange(3)
    ax.bar(x, values, color=colors, width=0.58)
    for xi, value in zip(x, values):
        ax.text(xi, value + 0.035, f"{value:.3f}", ha="center", va="bottom", fontsize=6.5)
    ax.set_xticks(x, labels, rotation=18, ha="right")
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("score")
    ax.grid(axis="y", color="#E7EAED", lw=0.6)


def draw_refinement_audit(ax: plt.Axes, benchmark_path: Path) -> None:
    frame = pd.read_csv(benchmark_path)
    inferred = frame.inferred_topology_gain.to_numpy(float)
    counts = [int((inferred < 0).sum()), int((inferred == 0).sum()), int((inferred > 0).sum())]
    labels = ["negative", "zero", "positive"]
    colors = [ORANGE, LIGHT, GREEN]
    x = np.arange(3)
    ax.bar(x, counts, color=colors, width=0.60)
    for xi, count in zip(x, counts):
        ax.text(xi, count + 0.7, str(count), ha="center", fontsize=6.5)
    ax.set_xticks(x, labels)
    ax.set_ylabel("held-out scenarios")
    ax.set_ylim(0, max(counts) + 4)
    ax.grid(axis="y", color="#E7EAED", lw=0.6)
    ax.text(0.98, 0.94, "oracle coarse gain: 0/30", transform=ax.transAxes, ha="right", va="top",
            fontsize=6.2, color=GRAY, bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.0})


def draw_stage_status(ax: plt.Axes) -> None:
    stages = [
        ("Candidate", "PASS", GREEN),
        ("Relation", "qualified", BLUE),
        ("Oracle reshape", "FAIL", ORANGE),
        ("Local correction", "secondary", GRAY),
    ]
    for index, (name, status, color) in enumerate(stages):
        y = 0.84 - index * 0.22
        ax.add_patch(FancyBboxPatch((0.05, y - 0.065), 0.90, 0.13, boxstyle="round,pad=0.01,rounding_size=0.012",
                                    facecolor="white", edgecolor=color, linewidth=1.1))
        ax.text(0.10, y, name, va="center", fontsize=6.5, fontweight="bold")
        ax.text(0.90, y, status, va="center", ha="right", fontsize=6.5, color=color)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")


def make_figure3(root: Path, output: Path, sim: dict) -> None:
    p4 = root / "outputs" / "NicheForest_paper_frozen_candidate" / "P4_root_conditioned_benchmark"
    benchmark = root / "outputs" / "NicheForest_paper_frozen_candidate" / "FINAL_SYNTHETIC_BENCHMARK.csv"
    fig = plt.figure(figsize=(183 * MM, 180 * MM))
    fig.suptitle("Synthetic validation of frozen multiroot trajectory representation", fontsize=13.0, fontweight="bold", y=0.988)
    outer = fig.add_gridspec(3, 1, height_ratios=[0.90, 1.00, 0.92], hspace=0.33,
                             top=0.935, bottom=0.055, left=0.055, right=0.985)

    top = outer[0].subgridspec(1, 4, wspace=0.20)
    axes = [fig.add_subplot(top[0, i]) for i in range(4)]
    sim_background(axes[0], sim)
    axes[0].legend(loc="upper right", fontsize=5.6, markerscale=1.2)
    panel_title(axes[0], "a", "Ground-truth origins")
    draw_sim_candidate(axes[1], sim)
    panel_title(axes[1], "b", "Candidate graph")
    draw_sim_branches(axes[2], sim)
    panel_title(axes[2], "c", "Current T0 branches")
    draw_sim_tau(axes[3], sim)
    panel_title(axes[3], "d", "Current tau0")

    middle = outer[1].subgridspec(1, 3, width_ratios=[0.82, 0.82, 1.15], wspace=0.28)
    ax_e1, ax_e2, ax_f = [fig.add_subplot(middle[0, i]) for i in range(3)]
    draw_sim_topologies(ax_e1, ax_e2, sim)
    ax_e1.text(-0.10, 1.08, "e", transform=ax_e1.transAxes, fontsize=9, fontweight="bold")
    draw_p4_heatmap(ax_f, p4)
    panel_title(ax_f, "f", "Seven-dataset paired benchmark")

    bottom = outer[2].subgridspec(1, 3, wspace=0.34)
    ax_g, ax_h, ax_i = [fig.add_subplot(bottom[0, i]) for i in range(3)]
    draw_relation_metrics(ax_g)
    panel_title(ax_g, "g", "Relation detector")
    draw_refinement_audit(ax_h, benchmark)
    panel_title(ax_h, "h", "Inferred topology gain")
    draw_stage_status(ax_i)
    panel_title(ax_i, "i", "Evidence boundaries")
    save_figure(fig, output, "Figure3_synthetic_multiroot_validation_frozen")


def write_documentation(root: Path, output: Path, breast: dict, sim: dict) -> None:
    process = [
        "# Frozen NicheForest process and figure logic",
        "",
        "## Primary trajectory path",
        "",
        "Candidate graph -> soft multi-root assignment -> branch-scale T0 -> root-conditioned tau0.",
        "",
        "T0 is the primary trajectory object. It is structurally legal and interpretable, but does not have a universal superiority claim over root-conditioned MSF.",
        "",
        "## Secondary association path",
        "",
        "T0/tau0 -> event-local CMI-E channels -> multiscale relation gate -> association call or abstention -> optional local correction.",
        "",
        "CMI-E stores raw dependency, environment-adjusted dependency, environment drop, environment trust, and environment conflict separately. In frozen breast, all six directed root pairs abstained and T0 was retained.",
        "",
        "## Supported interpretation",
        "",
        "The multi-root representation increases program separation and purity relative to a seven-program global control, while reducing functional continuity. Relation-conditioned correction remains secondary and causal topology recovery is not supported.",
        "",
        "## Main figures",
        "",
        "- Figure 1: real-data construction, frozen T0, branch biology, and representation trade-off.",
        "- Figure 2: full primary and secondary method paths, including explicit CMI-E and breast abstention.",
        "- Figure 3: current synthetic T0, seven-dataset benchmark, relation detection, and refinement boundaries.",
    ]
    (output / "FROZEN_PROCESS_AND_FIGURE_LOGIC.md").write_text("\n".join(process) + "\n", encoding="utf-8")

    pd.DataFrame({
        "unit_id": breast["adata"].obs_names.astype(str),
        "expression_axis_1": breast["embedding"][:, 0],
        "expression_axis_2": breast["embedding"][:, 1],
        "spatial_x": breast["spatial"][:, 0],
        "spatial_y": breast["spatial"][:, 1],
    }).to_csv(output / "SOURCE_DATA_breast_display_coordinates.csv", index=False)

    source_files = {
        "SOURCE_DATA_Figure1_root_identity.csv": root / "outputs" / "NicheForest_paper_frozen_candidate" / "P8_breast_biological_validation" / "P8_ROOT_IDENTITY_AUDIT.csv",
        "SOURCE_DATA_Figure1_branch_identity.csv": root / "outputs" / "NicheForest_paper_frozen_candidate" / "P8_breast_biological_validation" / "P8_BRANCH_IDENTITY_AUDIT.csv",
        "SOURCE_DATA_Figure1_representation_tradeoff.csv": root / "outputs" / "NicheForest_paper_frozen_candidate" / "P9_multitree_vs_singletree" / "P9_BIOLOGICAL_EFFECT_SIZES.csv",
        "SOURCE_DATA_Figure2_CMI_E_abstention.csv": breast["p6"] / "P6_RELATION_ABSTENTION_AUDIT.csv",
        "SOURCE_DATA_Figure2_T0_state_nodes.csv": breast["p6"] / "phase_a" / "T0_STATE_NODE_ASSIGNMENTS.csv",
        "SOURCE_DATA_Figure2_T0_state_edges.csv": breast["p6"] / "phase_a" / "T0_STATE_BACKBONE_EDGES.csv",
        "SOURCE_DATA_Figure3_paired_benchmark.csv": root / "outputs" / "NicheForest_paper_frozen_candidate" / "P4_root_conditioned_benchmark" / "P4_CORE_PAIRED_DELTA.csv",
        "SOURCE_DATA_Figure3_synthetic_stage_summary.csv": root / "outputs" / "NicheForest_paper_frozen_candidate" / "FINAL_SYNTHETIC_BENCHMARK.csv",
    }
    for destination, source_path in source_files.items():
        shutil.copy2(source_path, output / destination)

    inputs = [
        breast["adata_path"],
        breast["p6"] / "phase_a" / "T0_STATE_NODE_ASSIGNMENTS.csv",
        breast["p6"] / "phase_a" / "T0_FINE_TRAJECTORY_EDGES.csv",
        breast["p6"] / "phase_a" / "P6_FROZEN_SOFT_MEMBERSHIP.csv",
        breast["p6"] / "P6_RELATION_ABSTENTION_AUDIT.csv",
        sim["adata_path"],
        root / "outputs" / "NicheForest_paper_frozen_candidate" / "P4_root_conditioned_benchmark" / "P4_CORE_PAIRED_DELTA.csv",
        root / "outputs" / "NicheForest_paper_frozen_candidate" / "P8_breast_biological_validation" / "P8_DECISION.json",
        root / "outputs" / "NicheForest_paper_frozen_candidate" / "P9_multitree_vs_singletree" / "P9_BIOLOGICAL_EFFECT_SIZES.csv",
        root / "outputs" / "NicheForest_paper_frozen_candidate" / "FINAL_SYNTHETIC_BENCHMARK.csv",
    ]
    pd.DataFrame([{"file": str(path.resolve()), "sha256": sha256(path)} for path in inputs]).to_csv(
        output / "FIGURE_INPUT_SHA256_MANIFEST.csv", index=False
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    output = args.output or (root / "outputs" / "CB_figure" / "paper_main_composites_frozen_tradeoff")
    output.mkdir(parents=True, exist_ok=True)
    setup_style()
    breast = load_breast(root)
    sim = load_sim(root)
    make_figure1(root, output, breast)
    make_figure2(root, output, breast)
    make_figure3(root, output, sim)
    write_documentation(root, output, breast, sim)
    print(output)


if __name__ == "__main__":
    main()
