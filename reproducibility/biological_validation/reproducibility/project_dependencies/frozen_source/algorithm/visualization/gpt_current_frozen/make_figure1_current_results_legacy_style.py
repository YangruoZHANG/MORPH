#!/usr/bin/env python3
"""Recreate the preferred legacy Figure 1 style with current frozen results.

The visual grammar is frozen from the prior manuscript figure:
  A. exact k=64 clustering three-panel asset (clustering did not change),
  B. spatial/UMAP pseudotime trajectories plus a violin diagnostic,
  C. heatmap, metric-wise violins, and a two-dimensional balance plot.

Only the evidence is updated. The primary real-data trajectory is the current
branch-scale T0, and benchmark values come from the frozen P3/P4 tables.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
import networkx as nx
import numpy as np
import pandas as pd
from PIL import Image, ImageChops

from nicheforest_viz_common import (
    BLUE,
    GREEN,
    GRAY,
    INK,
    LIGHT,
    ORANGE,
    PURPLE,
    RED,
    ROOT_COLORS,
    ROOT_LABELS,
    TEAL,
    clean_axis,
    draw_roots,
    ensure_output,
    load_breast_package,
    locate_package_root,
    panel_title,
    root_cmap,
    save_figure,
    section_title,
    sha256,
    setup_style,
)


OLD_CLUSTER_ASSET = Path(
    "outputs/CB_figure_v7_8_1_FROZEN_trajectory_embedding_connected_rebuild/"
    "01_all_datasets_graph_constrained_clusters_auto_k_detailed/"
    "xenium_breast/stages/02A_current_formal_clusters_three_panel_lowercase_nofooter.png"
)

METHOD_ORDER = [
    "current branch-scale T0",
    "root-conditioned MSF",
    "CellRank-on-DPT",
    "PAGA+DPT",
    "Palantir",
    "stLearn",
]
METHOD_LABELS = {
    "current branch-scale T0": "Current T0",
    "root-conditioned MSF": "Root-MSF",
    "CellRank-on-DPT": "CellRank",
    "PAGA+DPT": "PAGA+DPT",
    "Palantir": "Palantir",
    "stLearn": "stLearn",
}
METHOD_COLORS = {
    "current branch-scale T0": BLUE,
    "root-conditioned MSF": "#7F8790",
    "CellRank-on-DPT": TEAL,
    "PAGA+DPT": ORANGE,
    "Palantir": PURPLE,
    "stLearn": "#D45087",
}


def _rgba(hex_color: str, alpha: float) -> tuple[float, float, float, float]:
    return (*to_rgb(hex_color), alpha)


def _representative_t0_edges(data: dict, coords: np.ndarray) -> pd.DataFrame:
    """Extract the union of true T0 root-to-state-terminal paths.

    Every displayed segment is an actual frozen T0 edge. This avoids the visual
    shortcuts produced by connecting independently sampled pseudotime quantiles.
    """
    records: list[dict] = []
    nodes = data["nodes"].drop_duplicates(["root_id", "node_id"]).copy()
    edges = data["t0"].copy()
    for root_id in sorted(nodes.root_id.astype(str).unique()):
        part = nodes[nodes.root_id.astype(str).eq(root_id)].copy()
        sube = edges[edges.root_id.astype(str).eq(root_id)].copy()
        graph = nx.Graph()
        graph.add_edges_from(sube[["source", "target"]].astype(int).itertuples(index=False, name=None))
        root_rows = part[part.is_root.astype(bool)]
        if len(root_rows) != 1:
            raise ValueError(f"{root_id}: expected exactly one frozen root")
        root_node = int(root_rows.node_id.iloc[0])
        selected: set[tuple[int, int]] = set()
        # State-terminal paths are the same branch-scale units used by the
        # frozen biological interpretation and provide a denser, still exact view.
        for _state_id, state in part.groupby("state_id", sort=True):
            target = int(state.sort_values(["pseudotime", "node_id"], kind="mergesort").node_id.iloc[-1])
            if not nx.has_path(graph, root_node, target):
                raise ValueError(f"{root_id}: frozen T0 root cannot reach branch terminal {target}")
            path = nx.shortest_path(graph, root_node, target)
            selected.update(tuple(sorted((int(u), int(v)))) for u, v in zip(path[:-1], path[1:]))

        tau = dict(zip(part.node_id.astype(int), part.pseudotime.astype(float)))
        for source, target in sorted(selected):
            if tau.get(source, 0.0) > tau.get(target, 0.0):
                source, target = target, source
            records.append(
                {
                    "root_id": root_id,
                    "source": source,
                    "target": target,
                    "source_tau": float(tau.get(source, 0.0)),
                    "target_tau": float(tau.get(target, 0.0)),
                    "source_x": float(coords[source, 0]),
                    "source_y": float(coords[source, 1]),
                    "target_x": float(coords[target, 0]),
                    "target_y": float(coords[target, 1]),
                    "display_edge_is_t0_edge": True,
                    "selection_rule": "union_of_root_to_state_terminal_paths",
                }
            )
    return pd.DataFrame(records)


def _state_centres(data: dict, coords: np.ndarray) -> pd.DataFrame:
    nodes = data["nodes"].drop_duplicates(["root_id", "node_id"]).copy()
    records: list[dict] = []
    for (root_id, state_id), part in nodes.groupby(["root_id", "state_id"], sort=True):
        ids = part.node_id.astype(int).to_numpy()
        records.append(
            {
                "root_id": str(root_id),
                "state_id": str(state_id),
                "x": float(np.median(coords[ids, 0])),
                "y": float(np.median(coords[ids, 1])),
                "pseudotime": float(np.median(part.pseudotime.astype(float))),
            }
        )
    return pd.DataFrame(records)


def _trajectory_visual_assignments(data: dict) -> pd.DataFrame:
    """Assign each T0-supported metacell to one primary root for visualization.

    Shared metacells retain their frozen memberships in the method. The display
    uses their maximum-membership root only so that one background cell is not
    overplotted in multiple colors.
    """
    cached = data.get("trajectory_visual_assignments")
    if cached is not None:
        return cached

    nodes = data["nodes"].drop_duplicates(["root_id", "node_id"]).copy()
    nodes["root_id"] = nodes["root_id"].astype(str)
    nodes["unit_id"] = nodes["unit_id"].astype(str)
    nodes = nodes.sort_values(
        ["node_id", "membership", "root_id"],
        ascending=[True, False, True],
        kind="mergesort",
    )
    primary = nodes.drop_duplicates("node_id", keep="first").copy()
    if not primary["unit_id"].isin(data["meta_obs"].index.astype(str)).all():
        raise ValueError("T0 node assignments do not align with frozen metacell identifiers")
    if not primary["pseudotime"].astype(float).between(0, 1).all():
        raise ValueError("Frozen T0 pseudotime must be normalized to [0, 1]")

    assignment = pd.DataFrame(
        {
            "metacell_id": data["meta_obs"].index.astype(str),
            "metacell_index": np.arange(len(data["meta_obs"]), dtype=int),
            "root_id": pd.Series([None] * len(data["meta_obs"]), dtype="object"),
            "pseudotime": np.full(len(data["meta_obs"]), np.nan, dtype=float),
            "membership": np.full(len(data["meta_obs"]), np.nan, dtype=float),
        }
    ).set_index("metacell_id")
    primary = primary.set_index("unit_id")
    assignment.loc[primary.index, "root_id"] = primary["root_id"].to_numpy()
    assignment.loc[primary.index, "pseudotime"] = primary["pseudotime"].to_numpy(float)
    assignment.loc[primary.index, "membership"] = primary["membership"].to_numpy(float)
    assignment["t0_supported"] = assignment["root_id"].notna()
    assignment = assignment.reset_index()
    data["trajectory_visual_assignments"] = assignment
    return assignment


def _full_t0_visual_assignments(data: dict) -> pd.DataFrame:
    """Return every root-specific frozen T0 membership, including shared nodes."""
    cached = data.get("full_t0_visual_assignments")
    if cached is not None:
        return cached

    meta_position = pd.Series(
        np.arange(len(data["meta_obs"]), dtype=int),
        index=data["meta_obs"].index.astype(str),
    )
    full = data["nodes"].drop_duplicates(["root_id", "node_id"]).copy()
    full["root_id"] = full["root_id"].astype(str)
    full["unit_id"] = full["unit_id"].astype(str)
    full["metacell_index"] = full["unit_id"].map(meta_position)
    if full["metacell_index"].isna().any():
        raise ValueError("Full T0 assignments do not align with frozen metacell identifiers")
    if not full["pseudotime"].astype(float).between(0, 1).all():
        raise ValueError("Full frozen T0 pseudotime must be normalized to [0, 1]")
    full["metacell_index"] = full["metacell_index"].astype(int)
    full = full.sort_values(
        ["root_id", "pseudotime", "metacell_index"], kind="mergesort"
    ).reset_index(drop=True)
    data["full_t0_visual_assignments"] = full
    return full


def _draw_pseudotime_background(ax: plt.Axes, data: dict, coords: np.ndarray,
                                spatial: bool) -> None:
    full = _full_t0_visual_assignments(data)
    # Draw the largest root first so minority-root support remains visible at
    # shared metacells. Transparency preserves the overlap signal.
    root_order = ["R1", "R0", "R2"]

    if spatial:
        raw_coords = data["raw_spatial"]
        ax.scatter(
            raw_coords[:, 0], raw_coords[:, 1], s=0.30, color="#C8CDD2",
            alpha=0.16, linewidths=0, rasterized=True, zorder=0,
        )
        raw_meta = data["raw_metacell_index"]
        for layer, root_id in enumerate(root_order, start=1):
            part = full[full["root_id"].eq(root_id)]
            tau_by_meta = np.full(len(data["meta_obs"]), np.nan, dtype=float)
            membership_by_meta = np.full(len(data["meta_obs"]), np.nan, dtype=float)
            indices = part["metacell_index"].to_numpy(int)
            tau_by_meta[indices] = part["pseudotime"].to_numpy(float)
            membership_by_meta[indices] = part["membership"].to_numpy(float)
            raw_tau = tau_by_meta[raw_meta]
            raw_membership = membership_by_meta[raw_meta]
            keep = np.isfinite(raw_tau)
            colors = root_cmap(ROOT_COLORS[root_id])(np.clip(raw_tau[keep], 0, 1))
            colors[:, 3] = 0.36 + 0.18 * np.clip(raw_membership[keep], 0, 1)
            ax.scatter(
                raw_coords[keep, 0], raw_coords[keep, 1], s=0.36, c=colors,
                linewidths=0, rasterized=True, zorder=layer,
            )
    else:
        ax.scatter(
            coords[:, 0], coords[:, 1], s=2.4, color="#C8CDD2",
            alpha=0.20, linewidths=0, rasterized=True, zorder=0,
        )
        for layer, root_id in enumerate(root_order, start=1):
            part = full[full["root_id"].eq(root_id)]
            indices = part["metacell_index"].to_numpy(int)
            colors = root_cmap(ROOT_COLORS[root_id])(
                np.clip(part["pseudotime"].to_numpy(float), 0, 1)
            )
            colors[:, 3] = 0.56 + 0.24 * np.clip(
                part["membership"].to_numpy(float), 0, 1
            )
            ax.scatter(
                coords[indices, 0], coords[indices, 1], s=4.2, c=colors,
                linewidths=0, rasterized=True, zorder=layer,
            )
    clean_axis(ax, spatial=spatial)


def _draw_fixed_root_segment(ax: plt.Axes, p0: np.ndarray, p1: np.ndarray,
                             root_id: str, linewidth: float = 1.38,
                             show_arrow: bool = True) -> None:
    color = ROOT_COLORS[root_id]
    ax.plot(
        [p0[0], p1[0]], [p0[1], p1[1]], color=color,
        alpha=0.90, linewidth=linewidth, solid_capstyle="round", zorder=4,
    )
    if show_arrow:
        # Restrained arrowheads are sampled, while every displayed edge is retained.
        mid0 = p0 * 0.50 + p1 * 0.50
        mid1 = p0 * 0.43 + p1 * 0.57
        ax.annotate(
            "",
            xy=mid1,
            xytext=mid0,
            arrowprops={
                "arrowstyle": "-|>",
                "color": color,
                "lw": 0.0,
                "mutation_scale": 5.8,
            },
            zorder=5,
        )


def draw_current_branch_scale_trajectory(ax: plt.Axes, data: dict, coords: np.ndarray,
                                         spatial: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Draw current T0 as a readable branch/state-level representative skeleton."""
    _draw_pseudotime_background(ax, data, coords, spatial=spatial)
    display_edges = _representative_t0_edges(data, coords)
    centres = _state_centres(data, coords)

    for root_id, part in display_edges.groupby("root_id", sort=True):
        part = part.sort_values(["source_tau", "target_tau", "source", "target"], kind="mergesort")
        for edge_index, row in enumerate(part.itertuples(index=False)):
            _draw_fixed_root_segment(
                ax,
                np.array([row.source_x, row.source_y]),
                np.array([row.target_x, row.target_y]),
                str(root_id),
                linewidth=1.38,
                show_arrow=(edge_index % 4 == 1),
            )

    draw_roots(ax, data, coords, data["nodes"], size=72)
    clean_axis(ax, spatial=spatial)
    return display_edges, centres


def draw_tau_span_violin(ax: plt.Axes, data: dict) -> pd.DataFrame:
    nodes = data["nodes"].drop_duplicates(["root_id", "node_id"]).copy()
    rows: list[dict] = []
    for (root_id, state_id), part in nodes.groupby(["root_id", "state_id"], sort=True):
        tau = part.pseudotime.astype(float)
        root_tau = nodes.loc[nodes.root_id.astype(str).eq(str(root_id)), "pseudotime"].astype(float)
        root_span = max(float(root_tau.quantile(0.95) - root_tau.quantile(0.05)), 1e-9)
        span = float(tau.quantile(0.90) - tau.quantile(0.10)) / root_span
        rows.append({"root_id": str(root_id), "state_id": str(state_id), "normalized_tau_span": np.clip(span, 0, 1)})
    frame = pd.DataFrame(rows)

    roots = [r for r in ["R0", "R1", "R2"] if r in set(frame.root_id)]
    values = [frame.loc[frame.root_id.eq(r), "normalized_tau_span"].to_numpy(float) for r in roots]
    parts = ax.violinplot(values, positions=np.arange(len(roots)), widths=0.82,
                          showmeans=False, showextrema=False, showmedians=False)
    for body, root_id in zip(parts["bodies"], roots):
        body.set_facecolor(_rgba(ROOT_COLORS[root_id], 0.28))
        body.set_edgecolor(_rgba(ROOT_COLORS[root_id], 0.62))
        body.set_linewidth(0.8)
    for i, (root_id, vals) in enumerate(zip(roots, values)):
        rng = np.random.default_rng(3100 + i)
        jitter = rng.uniform(-0.10, 0.10, len(vals))
        ax.scatter(i + jitter, vals, s=14, color=ROOT_COLORS[root_id], alpha=0.92,
                   edgecolor="white", linewidth=0.3, zorder=3)
        median = float(np.median(vals))
        q1, q3 = np.quantile(vals, [0.25, 0.75])
        ax.vlines(i, q1, q3, color=INK, linewidth=2.0, zorder=4)
        ax.hlines(median, i - 0.12, i + 0.12, color=INK, linewidth=1.8, zorder=4)
        ax.scatter(i, median, marker="D", s=38, color=ROOT_COLORS[root_id],
                   edgecolor=INK, linewidth=0.6, zorder=5)
        ax.text(i, -0.13, f"n={len(vals)}", ha="center", va="top", fontsize=6.0, color=GRAY)
    ax.set_xticks(np.arange(len(roots)), [ROOT_LABELS.get(r, r) for r in roots], fontweight="bold")
    ax.set_ylim(0, 1.03)
    ax.set_ylabel("Normalized pseudotime span")
    ax.grid(axis="y", color="#E5E9ED", linewidth=0.55)
    ax.spines["left"].set_visible(True)
    ax.spines["bottom"].set_visible(True)
    panel_title(ax, "c", "State-wise pseudotime support")
    return frame


def _benchmark_long_tables(package_root: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    base = package_root / "results/NicheForest_paper_frozen_candidate"
    p3 = pd.read_csv(base / "P3_native_single_start_benchmark/P3_DATASET_RESULTS.csv")
    p4 = pd.read_csv(base / "P4_root_conditioned_benchmark/P4_CORE_COMPARISON.csv")
    delta = pd.read_csv(base / "P4_root_conditioned_benchmark/P4_CORE_PAIRED_DELTA.csv")

    rows: list[dict] = []
    for row in p4.itertuples(index=False):
        rows.append(
            {
                "dataset": row.dataset,
                "method": row.method,
                "coverage": float(row.coverage),
                "pt_abs_sr": abs(float(row.pseudotime_spearman)),
                "branch_ari": float(row.branch_ARI_rootwise),
                "topology_f1": float(row.topology_F1),
                "track": "primary root-conditioned",
            }
        )
    for row in p3[p3.status.eq("PASS")].itertuples(index=False):
        rows.append(
            {
                "dataset": row.dataset,
                "method": row.method,
                "coverage": float(row.coverage),
                "pt_abs_sr": abs(float(row.forest_pt_SR_covered)),
                "branch_ari": float(row.branch_ARI_covered),
                "topology_f1": np.nan,
                "track": "contextual native single-start",
            }
        )
    long = pd.DataFrame(rows)
    means = long.groupby("method", as_index=False)[["coverage", "pt_abs_sr", "branch_ari", "topology_f1"]].mean()
    means = means.set_index("method").reindex(METHOD_ORDER).reset_index()
    return long, means, delta


def draw_benchmark_heatmap(ax: plt.Axes, means: pd.DataFrame) -> None:
    columns = ["coverage", "pt_abs_sr", "branch_ari", "topology_f1"]
    matrix = means[columns].to_numpy(float)
    masked = np.ma.masked_invalid(matrix)
    cmap = plt.get_cmap("YlGnBu").copy()
    cmap.set_bad("#EEF1F3")
    image = ax.imshow(masked, aspect="auto", cmap=cmap, vmin=0, vmax=1)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            val = matrix[i, j]
            label = "N/A" if not np.isfinite(val) else f"{val:.2f}"
            color = "white" if np.isfinite(val) and val >= 0.58 else INK
            ax.text(j, i, label, ha="center", va="center", fontsize=5.7, color=color)
    ax.set_xticks(range(4), ["Coverage", "PT |SR|", "Branch ARI", "Topology F1"], rotation=90)
    ax.set_yticks(range(len(means)), [METHOD_LABELS[m] for m in means.method])
    ax.tick_params(length=0)
    cb = plt.colorbar(image, ax=ax, fraction=0.032, pad=0.025)
    cb.set_label("score")
    panel_title(ax, "a", "Mean frozen benchmark scores")


def _single_violin(ax: plt.Axes, long: pd.DataFrame, metric: str, title: str) -> None:
    methods = [m for m in METHOD_ORDER if long.loc[long.method.eq(m), metric].notna().any()]
    values = [long.loc[long.method.eq(m), metric].dropna().to_numpy(float) for m in methods]
    parts = ax.violinplot(values, positions=np.arange(len(methods)), widths=0.82,
                          showmeans=False, showextrema=False, showmedians=False)
    for body, method in zip(parts["bodies"], methods):
        body.set_facecolor(_rgba(METHOD_COLORS[method], 0.88))
        body.set_edgecolor(INK)
        body.set_linewidth(0.55)
    for i, (method, vals) in enumerate(zip(methods, values)):
        rng = np.random.default_rng(8100 + i)
        jitter = rng.uniform(-0.09, 0.09, len(vals))
        ax.scatter(i + jitter, vals, s=5.5, color="#22272B", alpha=0.88, zorder=4)
    ax.set_ylim(-0.03, 1.03)
    short_labels = {
        "current branch-scale T0": "T0",
        "root-conditioned MSF": "Root-MSF",
        "CellRank-on-DPT": "CellRank",
        "PAGA+DPT": "PAGA+DPT",
        "Palantir": "Palantir",
        "stLearn": "stLearn",
    }
    ax.set_xticks(np.arange(len(methods)), [short_labels[m] for m in methods], rotation=36, ha="right")
    ax.tick_params(axis="x", labelsize=5.4, pad=1)
    ax.set_title(title, fontsize=7.1, fontweight="bold", pad=5)
    ax.grid(axis="y", color="#E5E9ED", linewidth=0.48)
    ax.spines["left"].set_visible(True)
    ax.spines["bottom"].set_visible(True)


def draw_metric_violins(container, long: pd.DataFrame) -> list[plt.Axes]:
    grid = container.subgridspec(1, 4, wspace=0.32)
    specs = [
        ("coverage", "Coverage"),
        ("pt_abs_sr", "PT |SR|"),
        ("branch_ari", "Branch ARI"),
        ("topology_f1", "Topology F1"),
    ]
    axes = []
    for i, (metric, title) in enumerate(specs):
        ax = plt.gcf().add_subplot(grid[0, i])
        _single_violin(ax, long, metric, title)
        if i == 0:
            ax.set_ylabel("score")
        else:
            ax.set_yticklabels([])
        axes.append(ax)
    return axes


def draw_balance(ax: plt.Axes, long: pd.DataFrame) -> None:
    primary = long[long.track.eq("primary root-conditioned")].copy()
    for method in ["root-conditioned MSF", "current branch-scale T0"]:
        part = primary[primary.method.eq(method)]
        ax.scatter(part.branch_ari, part.topology_f1, s=30,
                   color=METHOD_COLORS[method], alpha=0.90,
                   edgecolor="white", linewidth=0.5, label=METHOD_LABELS[method])
    ax.set_xlim(-0.02, max(0.30, float(primary.branch_ari.max()) * 1.12))
    ax.set_ylim(0, 1.03)
    ax.set_xlabel("Branch ARI")
    ax.set_ylabel("Topology F1")
    ax.grid(color="#E5E9ED", linewidth=0.55)
    ax.legend(loc="lower right", frameon=False)
    panel_title(ax, "c", "Branch-topology balance")


def make_figure(workspace_root: Path, package_root: Path, output: Path) -> Path:
    data = load_breast_package(package_root)
    packaged_cluster = package_root / "inputs" / "visualization" / "xenium_breast_frozen_cluster_three_panel.png"
    cluster_path = packaged_cluster if packaged_cluster.exists() else workspace_root / OLD_CLUSTER_ASSET
    if not cluster_path.exists():
        raise FileNotFoundError(f"Exact frozen clustering asset not found: {cluster_path}")

    long, means, delta = _benchmark_long_tables(package_root)

    # Match the successful legacy page ratio (4200 x 3388) and section balance.
    fig = plt.figure(figsize=(15.8, 12.75), dpi=300, facecolor="white")
    outer = fig.add_gridspec(
        3, 1, height_ratios=[0.98, 1.05, 0.70], hspace=0.34,
        left=0.025, right=0.988, top=0.978, bottom=0.070,
    )

    # A: exact original visualization because the k=64 clustering is unchanged.
    ax_a = fig.add_subplot(outer[0])
    cluster_image = Image.open(cluster_path).convert("RGB")
    white = Image.new("RGB", cluster_image.size, "white")
    bbox = ImageChops.difference(cluster_image, white).getbbox()
    if bbox is not None:
        left, top, right, bottom = bbox
        cluster_image = cluster_image.crop((max(0, left - 5), max(0, top - 5),
                                            min(cluster_image.width, right + 5),
                                            min(cluster_image.height, bottom + 5)))
    # Fill the same left/right manuscript grid used by B and C. The trimmed
    # source aspect is already close to the allocated legacy row aspect, so
    # this removes layout whitespace without materially distorting panels.
    ax_a.imshow(np.asarray(cluster_image), aspect="auto")
    ax_a.set_aspect("auto")
    ax_a.axis("off")
    section_title(fig, [ax_a], "A", "Graph-constrained metacell states")

    # B: same old visual grammar, with current frozen branch-scale T0/tau0.
    gs_b = outer[1].subgridspec(1, 3, width_ratios=[1.28, 1.08, 0.84], wspace=0.23)
    axes_b = [fig.add_subplot(gs_b[0, i]) for i in range(3)]
    branch_spatial, centres_spatial = draw_current_branch_scale_trajectory(
        axes_b[0], data, data["spatial"], spatial=True
    )
    panel_title(axes_b[0], "a", "Spatial pseudotime")
    branch_umap, centres_umap = draw_current_branch_scale_trajectory(
        axes_b[1], data, data["umap"], spatial=False
    )
    panel_title(axes_b[1], "b", "Metacell UMAP pseudotime")
    tau_span = draw_tau_span_violin(axes_b[2], data)
    section_title(fig, axes_b, "B", "Frozen branch-scale T0 trajectories")

    # Root-specific early-to-late keys, matching the former figure language.
    spatial_box = axes_b[0].get_position()
    strip_gap = 0.007
    strip_width = (spatial_box.width - 2 * strip_gap) / 3
    strip_y = spatial_box.y0 - 0.025
    for i, root_id in enumerate(["R0", "R1", "R2"]):
        x0 = spatial_box.x0 + i * (strip_width + strip_gap)
        strip = fig.add_axes([x0, strip_y, strip_width, 0.007])
        strip.imshow(np.linspace(0, 1, 256)[None, :], aspect="auto",
                     cmap=root_cmap(ROOT_COLORS[root_id]), vmin=0, vmax=1)
        strip.set_axis_off()
        fig.text(x0 + strip_width / 2, strip_y + 0.010, ROOT_LABELS[root_id], ha="center", va="bottom",
                 fontsize=5.8, color=ROOT_COLORS[root_id], fontweight="bold")
        fig.text(x0, strip_y - 0.003, "early", ha="left", va="top", fontsize=4.8, color=GRAY)
        fig.text(x0 + strip_width, strip_y - 0.003, "late", ha="right", va="top", fontsize=4.8, color=GRAY)

    # C: same heatmap/violin/scatter language, updated frozen evidence.
    gs_c = outer[2].subgridspec(1, 3, width_ratios=[1.05, 1.72, 0.93], wspace=0.25)
    ax_heat = fig.add_subplot(gs_c[0, 0])
    draw_benchmark_heatmap(ax_heat, means)
    violin_axes = draw_metric_violins(gs_c[0, 1], long)
    ax_balance = fig.add_subplot(gs_c[0, 2])
    draw_balance(ax_balance, long)
    section_title(fig, [ax_heat, *violin_axes, ax_balance], "C", "Current frozen benchmark evidence")
    violin_box = violin_axes[0].get_position()
    fig.text(violin_box.x0, violin_box.y1 + 0.022, "b  Dataset-wise score distributions",
             ha="left", va="bottom", fontsize=8.0, fontweight="bold")

    stem = output / "Figure1_current_results_exact_legacy_style"
    save_figure(fig, stem, dpi=300, tiff=True)
    plt.close(fig)

    # Source data and display provenance.
    long.to_csv(output / "SOURCE_DATA_Figure1_current_benchmark_long.csv", index=False)
    means.to_csv(output / "SOURCE_DATA_Figure1_current_benchmark_means.csv", index=False)
    delta.to_csv(output / "SOURCE_DATA_Figure1_P4_paired_delta.csv", index=False)
    branch_spatial.to_csv(output / "SOURCE_DATA_Figure1_spatial_T0_display_edges.csv", index=False)
    branch_umap.to_csv(output / "SOURCE_DATA_Figure1_umap_T0_display_edges.csv", index=False)
    centres_spatial.to_csv(output / "SOURCE_DATA_Figure1_spatial_state_centres.csv", index=False)
    centres_umap.to_csv(output / "SOURCE_DATA_Figure1_umap_state_centres.csv", index=False)
    tau_span.to_csv(output / "SOURCE_DATA_Figure1_state_tau_span.csv", index=False)
    _trajectory_visual_assignments(data).to_csv(
        output / "SOURCE_DATA_Figure1_metacell_root_pseudotime_display.csv", index=False
    )
    _full_t0_visual_assignments(data).to_csv(
        output / "SOURCE_DATA_Figure1_full_T0_root_pseudotime_display.csv", index=False
    )
    pd.DataFrame([
        {
            "panel": "A",
            "asset": str(cluster_path),
            "sha256": sha256(cluster_path),
            "reuse_reason": "frozen k=64 clustering and exact preferred visualization are unchanged",
        }
    ]).to_csv(output / "SOURCE_DATA_Figure1_asset_provenance.csv", index=False)
    return stem.with_suffix(".png")


def main() -> None:
    parser = argparse.ArgumentParser(description="Recreate Figure 1's preferred legacy style with current frozen evidence.")
    parser.add_argument("--workspace-root", type=Path, default=Path.cwd())
    parser.add_argument("--package-root", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    setup_style()
    package_root = locate_package_root(args.package_root)
    output = ensure_output(package_root, args.output)
    print(make_figure(args.workspace_root.resolve(), package_root, output))


if __name__ == "__main__":
    main()
