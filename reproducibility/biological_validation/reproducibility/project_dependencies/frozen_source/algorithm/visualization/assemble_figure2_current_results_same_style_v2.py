#!/usr/bin/env python3
"""Render Figure 2 in the established visual style using the current frozen P6 results."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import anndata as ad
import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgb
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
import pandas as pd
import networkx as nx


RED = "#C84555"
BLUE = "#2F78BD"
GREEN = "#22945F"
ORANGE = "#DE7C20"
TEAL = "#299DA3"
GRAY = "#7F8993"
LIGHT = "#D5DBE1"
INK = "#20252A"
ROOT_COLORS = {"R0": RED, "R1": BLUE, "R2": GREEN}
ROOT_LABELS = {"R0": "R0: C13", "R1": "R1: C00", "R2": "R2: C21"}


def setup_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 7.0,
            "axes.labelsize": 7.0,
            "axes.titlesize": 8.0,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.70,
            "xtick.labelsize": 6.2,
            "ytick.labelsize": 6.2,
            "legend.fontsize": 5.8,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def root_cmap(color: str) -> LinearSegmentedColormap:
    rgb = np.asarray(to_rgb(color))
    dark = np.clip(rgb * 0.55, 0, 1)
    light = 1 - (1 - rgb) * 0.42
    return LinearSegmentedColormap.from_list(f"root_{color}", [dark, rgb, light])


def clean(ax: plt.Axes, spatial: bool = False) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("")
    ax.set_ylabel("")
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.grid(False)
    if spatial:
        ax.invert_yaxis()


def panel_title(ax: plt.Axes, label: str, title: str) -> None:
    ax.set_title(f"{label}  {title}", loc="left", pad=4, fontsize=8.0, fontweight="bold")


def section_title(fig: plt.Figure, axes: list[plt.Axes], label: str, title: str, pad: float = 0.014) -> None:
    y = max(ax.get_position().y1 for ax in axes) + pad
    fig.text(0.018, y, f"{label}  {title}", fontsize=10.0, fontweight="bold", va="bottom")


def categorical_colors(values: pd.Series) -> np.ndarray:
    categories = sorted(values.astype(str).unique())
    palette = np.vstack([
        plt.cm.tab20(np.linspace(0, 1, 20)),
        plt.cm.Set3(np.linspace(0, 1, 12)),
        plt.cm.tab20b(np.linspace(0, 1, 20)),
        plt.cm.tab20c(np.linspace(0, 1, 20)),
    ])
    mapping = {name: palette[index % len(palette)] for index, name in enumerate(categories)}
    return np.asarray([mapping[value] for value in values.astype(str)])


def coarse_cell_colors(values: pd.Series) -> np.ndarray:
    palette = {
        "T_cell": "#4C78A8", "NK_cell": "#7AA6D8", "B_cell": "#2F6B9A",
        "Myeloid": "#E07A5F", "Immune_Other": "#B07AA1", "Neutrophil": "#F2A65A",
        "Eosinophil_Basophil": "#CC79A7", "Epithelial": "#59A14F",
        "Tumor_Epithelial": "#D45087", "Stem_Progenitor": "#AF7AA1",
        "Fibroblast": "#EDC948", "Mesenchymal": "#B6992D", "Pericyte_SMC": "#9C755F",
        "Endothelial": "#76B7B2", "Adipocyte": "#F28E2B", "Other": "#A7ADB4",
    }
    return np.asarray([palette.get(value, "#B8BDC3") for value in values.astype(str)])


def edge_collection(ax: plt.Axes, coords: np.ndarray, frame: pd.DataFrame, color: str,
                    alpha: float, linewidth: float, zorder: int = 2) -> None:
    if frame.empty:
        return
    pairs = frame[["source", "target"]].to_numpy(int)
    valid = (pairs >= 0).all(axis=1) & (pairs[:, 0] < len(coords)) & (pairs[:, 1] < len(coords))
    pairs = pairs[valid]
    segments = np.stack([coords[pairs[:, 0]], coords[pairs[:, 1]]], axis=1)
    ax.add_collection(LineCollection(segments, colors=color, alpha=alpha, linewidths=linewidth, zorder=zorder))


def load_candidate(path: Path, node_sets: dict[str, set[int]], per_root: int = 2200) -> dict[str, pd.DataFrame]:
    collected = {root: [] for root in node_sets}
    for chunk in pd.read_csv(path, chunksize=200000):
        eligible = chunk.trajectory_edge_eligible.astype(str).str.lower().isin(["true", "1"])
        chunk = chunk.loc[eligible, ["source", "target", "D_joint", "edge_graph_role"]]
        for root, nodes in node_sets.items():
            keep = chunk.source.astype(int).isin(nodes) & chunk.target.astype(int).isin(nodes)
            if keep.any():
                collected[root].append(chunk.loc[keep])
    result = {}
    for root, pieces in collected.items():
        frame = pd.concat(pieces, ignore_index=True)
        frame["u"] = np.minimum(frame.source.astype(int), frame.target.astype(int))
        frame["v"] = np.maximum(frame.source.astype(int), frame.target.astype(int))
        frame = frame.sort_values(["D_joint", "u", "v"], kind="mergesort").drop_duplicates(["u", "v"])
        result[root] = frame.head(per_root).copy()
    return result


def load_data(root: Path) -> dict:
    p6 = root / "outputs/NicheForest_paper_frozen_candidate/P6_frozen_breast"
    phase_a = p6 / "phase_a"
    phase_d = p6 / "phase_d"
    adata = ad.read_h5ad(root / "outputs/tme_v7_4_3_3_anchor_bridge_all7/xenium_breast/metacell_adata.h5ad")
    raw = ad.read_h5ad(p6 / "relation_input/event/synthetic.h5ad", backed="r")
    umap = pd.read_csv(root / "outputs/v7_8_1_frozen_A0_trajectory_aware_embedding/xenium_breast/xenium_breast_metacells_selected_umap.csv")
    umap = umap.set_index("node_name").reindex(adata.obs_names.astype(str))
    if umap[["umap_1", "umap_2"]].isna().any().any():
        raise ValueError("Frozen UMAP does not align to all breast metacells")
    nodes = pd.read_csv(phase_a / "T0_STATE_NODE_ASSIGNMENTS.csv")
    state_edges = pd.read_csv(phase_a / "T0_STATE_BACKBONE_EDGES.csv")
    t0 = pd.read_csv(phase_a / "T0_FINE_TRAJECTORY_EDGES.csv")
    soft = pd.read_csv(phase_a / "P6_FROZEN_SOFT_MEMBERSHIP.csv").set_index("unit_id")
    soft = soft.reindex(adata.obs_names.astype(str)).fillna(0.0)
    audit = pd.read_csv(p6 / "P6_RELATION_ABSTENTION_AUDIT.csv")
    final_nodes = pd.read_csv(phase_d / "M6_TFINAL_NODE_ASSIGNMENTS.csv")
    tfinal = pd.read_csv(phase_d / "M6_TFINAL_PRUNED.csv")
    structural = pd.read_csv(phase_d / "PHASE_D_REAL_DATA_STRUCTURAL_AUDIT.csv").iloc[0]
    if int(structural.n_relation_calls) != 0 or int(structural.t0_to_t1_added_edges) != 0:
        raise ValueError("Figure contract violated: current breast result is not an abstention")
    t0_pairs = set(map(tuple, t0[["root_id", "source", "target"]].astype(str).to_numpy()))
    final_pairs = set(map(tuple, tfinal[["root_id", "source", "target"]].astype(str).to_numpy()))
    if t0_pairs != final_pairs:
        raise ValueError("Figure contract violated: Tfinal differs from T0")
    node_sets = {root_id: set(part.node_id.astype(int)) for root_id, part in nodes.groupby("root_id")}
    candidate = load_candidate(phase_a / "C1_MULTIRESOLUTION_CANDIDATE_EDGES.csv", node_sets)
    return {
        "p6": p6,
        "adata": adata,
        "umap": umap[["umap_1", "umap_2"]].to_numpy(float),
        "spatial": np.asarray(adata.obsm["spatial"], dtype=float),
        "raw_spatial": np.asarray(raw.obsm["spatial"], dtype=float),
        "raw_background": coarse_cell_colors(raw.obs["cell_type_coarse"]),
        "background": categorical_colors(adata.obs["source_cluster_id"]),
        "nodes": nodes,
        "state_edges": state_edges,
        "t0": t0,
        "soft": soft,
        "audit": audit,
        "final_nodes": final_nodes,
        "tfinal": tfinal,
        "candidate": candidate,
        "structural": structural,
    }


def background(ax: plt.Axes, data: dict, coords: np.ndarray, spatial: bool = False, alpha: float = 0.13) -> None:
    if spatial:
        ax.scatter(data["raw_spatial"][:, 0], data["raw_spatial"][:, 1], s=0.34,
                   c=data["raw_background"], alpha=0.32, linewidths=0, rasterized=True, zorder=0)
    else:
        ax.scatter(coords[:, 0], coords[:, 1], s=3.0, c=data["background"], alpha=max(alpha, 0.30),
                   linewidths=0, rasterized=True, zorder=0)
    clean(ax, spatial)


def roots_on(ax: plt.Axes, data: dict, coords: np.ndarray, nodes: pd.DataFrame | None = None) -> None:
    frame = data["nodes"] if nodes is None else nodes
    roots = frame[frame.is_root.astype(bool)].drop_duplicates(["root_id", "node_id"])
    for root, part in roots.groupby("root_id"):
        idx = part.node_id.astype(int).to_numpy()
        ax.scatter(coords[idx, 0], coords[idx, 1], marker="*", s=64, color=ROOT_COLORS[str(root)],
                   edgecolor=INK, linewidth=0.7, zorder=6)


def draw_candidate(ax: plt.Axes, data: dict, root: str) -> None:
    coords = data["umap"]
    background(ax, data, coords, alpha=0.11)
    edge_collection(ax, coords, data["candidate"][root], ROOT_COLORS[root], 0.35, 0.45)
    local = data["nodes"][data["nodes"].root_id.astype(str).eq(root)].drop_duplicates("node_id")
    idx = local.node_id.astype(int).to_numpy()
    ax.scatter(coords[idx, 0], coords[idx, 1], s=3.2, color=ROOT_COLORS[root], alpha=0.42,
               linewidths=0, rasterized=True, zorder=3)
    roots_on(ax, data, coords, local)


def draw_soft(axes: list[plt.Axes], data: dict) -> None:
    coords = data["umap"]
    values = data["soft"][["R0", "R1", "R2"]].to_numpy(float)
    covered = values.max(axis=1) > 0
    dominant = values.argmax(axis=1)
    colors = np.asarray([ROOT_COLORS["R0"], ROOT_COLORS["R1"], ROOT_COLORS["R2"]])

    background(axes[0], data, coords, alpha=0.10)
    axes[0].scatter(coords[covered, 0], coords[covered, 1], s=5.0, c=colors[dominant[covered]],
                    alpha=0.75, linewidths=0, rasterized=True)
    panel_title(axes[0], "a", "Primary root assignment")

    significant = (values >= 0.20).sum(axis=1)
    status_colors = np.full(len(values), "#D8DDE2", dtype=object)
    status_colors[significant == 1] = "#8E6DB0"
    status_colors[significant >= 2] = ORANGE
    background(axes[1], data, coords, alpha=0.08)
    axes[1].scatter(coords[covered, 0], coords[covered, 1], s=5.0, c=status_colors[covered],
                    alpha=0.72, linewidths=0, rasterized=True)
    panel_title(axes[1], "b", "Root-specific / shared support")

    total = values.sum(axis=1, keepdims=True)
    probs = np.divide(values, total, out=np.zeros_like(values), where=total > 0)
    entropy = -(probs * np.log(np.clip(probs, 1e-12, 1))).sum(axis=1) / np.log(3)
    background(axes[2], data, coords, alpha=0.08)
    sc = axes[2].scatter(coords[covered, 0], coords[covered, 1], s=5.1, c=entropy[covered],
                         cmap="YlOrBr", vmin=0, vmax=1, alpha=0.82, linewidths=0, rasterized=True)
    plt.colorbar(sc, ax=axes[2], fraction=0.035, pad=0.02, label="normalized entropy")
    panel_title(axes[2], "c", "Membership entropy / ambiguity")

    for index, root in enumerate(["R0", "R1", "R2"]):
        ax = axes[index + 3]
        background(ax, data, coords, alpha=0.08)
        sc = ax.scatter(coords[covered, 0], coords[covered, 1], s=5.1, c=values[covered, index],
                        cmap="Blues", vmin=0, vmax=1, alpha=0.80, linewidths=0, rasterized=True)
        plt.colorbar(sc, ax=ax, fraction=0.035, pad=0.02, label=f"A_{root}")
        panel_title(ax, chr(ord("d") + index), f"Absorption probability to {ROOT_LABELS[root]}")


def draw_tree(ax: plt.Axes, data: dict, coords: np.ndarray, edges: pd.DataFrame,
              nodes: pd.DataFrame, spatial: bool = False, alpha: float = 0.72) -> None:
    background(ax, data, coords, spatial=spatial, alpha=0.13)
    for root in ["R0", "R1", "R2"]:
        local_edges = edges[edges.root_id.astype(str).eq(root)]
        edge_collection(ax, coords, local_edges, ROOT_COLORS[root], alpha, 0.68, zorder=2)
        local_nodes = nodes[nodes.root_id.astype(str).eq(root)].drop_duplicates("node_id")
        idx = local_nodes.node_id.astype(int).to_numpy()
        ax.scatter(coords[idx, 0], coords[idx, 1], s=3.0, color=ROOT_COLORS[root], alpha=0.40,
                   linewidths=0, rasterized=True, zorder=3)
    roots_on(ax, data, coords, nodes)


def medium_density_tree(data: dict, min_descendant_support: int = 3) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Select a deterministic, branch-complete display subtree from frozen Tfinal."""
    display_edges = []
    provenance = []
    for root in ["R0", "R1", "R2"]:
        edges = data["tfinal"][data["tfinal"].root_id.astype(str).eq(root)].copy()
        nodes = data["final_nodes"][data["final_nodes"].root_id.astype(str).eq(root)].copy()
        graph = nx.Graph()
        graph.add_edges_from(edges[["source", "target"]].astype(int).itertuples(index=False, name=None))
        roots = nodes[nodes.is_root.astype(bool)].node_id.astype(int).unique().tolist()
        if len(roots) != 1:
            raise ValueError(f"Expected one frozen root node for {root}, found {roots}")
        base = roots[0]

        parent = {base: None}
        order = [base]
        for source in order:
            for target in sorted(graph.neighbors(source)):
                if target not in parent:
                    parent[target] = source
                    order.append(target)
        subtree_size = {node: 1 for node in order}
        for node in reversed(order[1:]):
            subtree_size[parent[node]] += subtree_size[node]

        reasons: dict[tuple[int, int], set[str]] = {}
        for child in order[1:]:
            if subtree_size[child] >= min_descendant_support:
                key = tuple(sorted((child, parent[child])))
                reasons.setdefault(key, set()).add(f"descendant_support>={min_descendant_support}")

        # Fixed quantiles preserve every branch without selecting paths by appearance.
        for branch, part in nodes.groupby("branch_id", sort=True):
            part = part.sort_values(["pseudotime", "node_id"], kind="mergesort")
            for quantile in [0.25, 0.50, 0.75, 1.00]:
                target_tau = float(part.pseudotime.quantile(quantile))
                anchor_row = part.assign(delta=(part.pseudotime - target_tau).abs()).sort_values(
                    ["delta", "node_id"], kind="mergesort"
                ).iloc[0]
                anchor = int(anchor_row.node_id)
                path = nx.shortest_path(graph, base, anchor)
                for source, target in zip(path[:-1], path[1:]):
                    key = tuple(sorted((int(source), int(target))))
                    reasons.setdefault(key, set()).add(f"{branch}:tau_q{quantile:.2f}")

        lookup = {
            tuple(sorted((int(row.source), int(row.target)))): row
            for row in edges.itertuples(index=False)
        }
        for key, edge_reasons in sorted(reasons.items()):
            row = lookup[key]
            display_edges.append({column: getattr(row, column) for column in edges.columns})
            provenance.append({
                "root_id": root,
                "source": key[0],
                "target": key[1],
                "display_reason": ";".join(sorted(edge_reasons)),
                "display_edge_is_tfinal_edge": True,
                "min_descendant_support": min_descendant_support,
            })
    return pd.DataFrame(display_edges), pd.DataFrame(provenance)


def draw_display_tree(ax: plt.Axes, data: dict, coords: np.ndarray,
                      spatial: bool = False, alpha: float = 0.64) -> None:
    """Draw the medium-density display tree without node circles."""
    background(ax, data, coords, spatial=spatial, alpha=0.16)
    for root in ["R0", "R1", "R2"]:
        local_edges = data["display_tree"][data["display_tree"].root_id.astype(str).eq(root)]
        edge_collection(ax, coords, local_edges, ROOT_COLORS[root], alpha, 0.48, zorder=3)
    roots_on(ax, data, coords, data["final_nodes"])


def representative_skeleton(data: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    display_edges = []
    provenance = []
    state_edges = pd.read_csv(data["p6"] / "phase_a/T0_STATE_BACKBONE_EDGES.csv")
    for root in ["R0", "R1", "R2"]:
        edges = data["tfinal"][data["tfinal"].root_id.astype(str).eq(root)].copy()
        nodes = data["final_nodes"][data["final_nodes"].root_id.astype(str).eq(root)].copy()
        states = state_edges[state_edges.root_id.astype(str).eq(root)].copy()
        graph = nx.Graph()
        graph.add_edges_from(edges[["source", "target"]].astype(int).itertuples(index=False, name=None))
        roots = nodes[nodes.is_root.astype(bool)].node_id.astype(int).unique().tolist()
        if len(roots) != 1:
            raise ValueError(f"Expected one frozen root node for {root}, found {roots}")
        base = roots[0]
        name_to_id = dict(zip(nodes.unit_id.astype(str), nodes.node_id.astype(int)))
        anchor_to_states: dict[int, set[str]] = {base: {"root"}}
        for row in states.itertuples(index=False):
            for unit, state in [(str(row.support_source), str(row.source_state)),
                                (str(row.support_target), str(row.target_state))]:
                if unit in name_to_id:
                    anchor_to_states.setdefault(name_to_id[unit], set()).add(state)
        edge_support: dict[tuple[int, int], set[str]] = {}
        for anchor, state_ids in sorted(anchor_to_states.items()):
            path = nx.shortest_path(graph, base, anchor)
            path_label = "|".join(sorted(state_ids))
            for source, target in zip(path[:-1], path[1:]):
                key = tuple(sorted((int(source), int(target))))
                edge_support.setdefault(key, set()).add(path_label)
        lookup = {}
        for row in edges.itertuples(index=False):
            lookup[tuple(sorted((int(row.source), int(row.target))))] = row
        for key, paths in sorted(edge_support.items()):
            row = lookup[key]
            record = {column: getattr(row, column) for column in edges.columns}
            display_edges.append(record)
            provenance.append({
                "root_id": root,
                "source": key[0],
                "target": key[1],
                "supporting_state_paths": ";".join(sorted(paths)),
                "n_supporting_anchor_paths": len(paths),
                "display_edge_is_tfinal_edge": True,
            })
    return pd.DataFrame(display_edges), pd.DataFrame(provenance)


def draw_state_backbone(ax: plt.Axes, data: dict, coords: np.ndarray, nodes: pd.DataFrame,
                        spatial: bool = False) -> None:
    background(ax, data, coords, spatial=spatial, alpha=0.13)
    for root in ["R0", "R1", "R2"]:
        local_nodes = nodes[nodes.root_id.astype(str).eq(root)]
        state_xy = {}
        for state_id, part in local_nodes.groupby("state_id", sort=True):
            idx = part.node_id.astype(int).to_numpy()
            state_xy[str(state_id)] = np.median(coords[idx], axis=0)
        local_edges = data["state_edges"][data["state_edges"].root_id.astype(str).eq(root)]
        for row in local_edges.itertuples(index=False):
            source = state_xy.get(str(row.source_state))
            target = state_xy.get(str(row.target_state))
            if source is None or target is None:
                continue
            ax.add_patch(FancyArrowPatch(
                source, target, arrowstyle="-|>", mutation_scale=7.0, linewidth=1.15,
                color=ROOT_COLORS[root], alpha=0.88, shrinkA=3.2, shrinkB=3.2,
                connectionstyle="arc3,rad=0.02", zorder=4,
            ))
        xy = np.asarray(list(state_xy.values()))
        ax.scatter(xy[:, 0], xy[:, 1], s=20, color=ROOT_COLORS[root], edgecolor="white",
                   linewidth=0.45, zorder=5)
        root_xy = state_xy.get("root")
        if root_xy is not None:
            ax.scatter(root_xy[0], root_xy[1], marker="*", s=68, color=ROOT_COLORS[root],
                       edgecolor=INK, linewidth=0.7, zorder=6)


def draw_tau(ax: plt.Axes, data: dict, coords: np.ndarray, spatial: bool = False) -> None:
    background(ax, data, coords, spatial=spatial, alpha=0.10)
    for root in ["R0", "R1", "R2"]:
        local = data["nodes"][data["nodes"].root_id.astype(str).eq(root)].drop_duplicates("node_id")
        idx = local.node_id.astype(int).to_numpy()
        ax.scatter(coords[idx, 0], coords[idx, 1], s=5.0, c=local.pseudotime.to_numpy(float),
                   cmap=root_cmap(ROOT_COLORS[root]), vmin=0, vmax=1, alpha=0.80,
                   linewidths=0, rasterized=True, zorder=3)
    roots_on(ax, data, coords)


def normalize_channels(frame: pd.DataFrame, columns: list[str]) -> np.ndarray:
    result = []
    for name in columns:
        values = frame[name].to_numpy(float)
        low, high = float(values.min()), float(values.max())
        result.append(np.zeros_like(values) if high <= low else (values - low) / (high - low))
    return np.column_stack(result)


def draw_cmie(ax: plt.Axes, frame: pd.DataFrame) -> None:
    frame = frame.copy()
    frame["pair"] = frame.source_root.astype(str) + "→" + frame.receiver_root.astype(str)
    columns = ["raw_dependency", "environment_adjusted_dependency", "environment_drop",
               "environment_trust", "environment_conflict"]
    labels = ["raw dep.", "env.-adjusted", "env. drop", "env. trust", "env. conflict"]
    matrix = normalize_channels(frame, columns)
    cmap = LinearSegmentedColormap.from_list("cmie", ["#FFFDE1", "#8DD3C7", "#3AAFB9", "#12366F"])
    image = ax.imshow(matrix, aspect="auto", cmap=cmap, vmin=0, vmax=1)
    for row in range(len(frame)):
        for col, name in enumerate(columns):
            value = float(frame.iloc[row][name])
            label = f"{value:.1e}" if col in [0, 1, 4] else f"{value:.2f}"
            ax.text(col, row, label, ha="center", va="center", fontsize=5.6,
                    color="white" if matrix[row, col] > 0.62 else INK)
    ax.set_xticks(range(5), labels, rotation=23, ha="right")
    ax.set_yticks(range(len(frame)), frame.pair)
    ax.tick_params(length=0)
    plt.colorbar(image, ax=ax, fraction=0.025, pad=0.02, label="channel-wise normalized")


def draw_multiscale(ax: plt.Axes, frame: pd.DataFrame) -> None:
    pairs = frame.source_root.astype(str) + "→" + frame.receiver_root.astype(str)
    y = np.arange(len(frame))[::-1]
    ax.scatter(frame.scale065_primary_q, y, s=26, color=BLUE, label="scale 0.65", zorder=3)
    ax.scatter(frame.scale080_primary_q, y, s=28, facecolor="white", edgecolor=GREEN,
               linewidth=1.1, label="scale 0.80", zorder=3)
    ax.axvline(0.15, color=ORANGE, linestyle="--", linewidth=1.0, label="q gate")
    ax.set_yticks(y, pairs)
    ax.set_xlim(0, 1.04)
    ax.set_xlabel("primary-channel q")
    ax.grid(axis="x", color="#E5E9ED", linewidth=0.55)
    ax.legend(loc="lower right")


def draw_localization_lollipop(ax: plt.Axes, frame: pd.DataFrame) -> None:
    pairs = frame.source_root.astype(str) + "→" + frame.receiver_root.astype(str)
    values = frame.multiscale_localized_branch_support_fraction.to_numpy(float)
    passed = frame.localization_support_pass.astype(bool).to_numpy()
    y = np.arange(len(frame))[::-1]
    colors = np.where(passed, TEAL, GRAY)
    ax.hlines(y, 0, values, color=colors, linewidth=1.4)
    ax.scatter(values, y, s=28, color=colors, edgecolor="white", linewidth=0.45, zorder=3)
    ax.axvline(0.15, color=ORANGE, linestyle="--", linewidth=1.0)
    ax.set_yticks(y, pairs)
    ax.set_xlim(0, max(0.22, float(values.max()) + 0.03))
    ax.set_xlabel("localized branch support")
    ax.grid(axis="x", color="#E5E9ED", linewidth=0.55)


def draw_gate_audit(ax: plt.Axes, frame: pd.DataFrame) -> None:
    pairs = frame.source_root.astype(str) + "→" + frame.receiver_root.astype(str)
    columns = [
        "scale_direction_consistent",
        "scale_branch_consistent",
        "localization_support_pass",
        "scale065_called",
        "scale080_called",
        "is_called",
    ]
    labels = ["Dir.", "Branch", "Local", "q .65", "q .80", "Call"]
    matrix = frame[columns].astype(bool).to_numpy()
    rows, cols = np.indices(matrix.shape)
    ax.scatter(cols[~matrix], rows[~matrix], s=30, facecolor="white", edgecolor="#B7BEC5", linewidth=0.9)
    ax.scatter(cols[matrix], rows[matrix], s=34, color=GREEN, edgecolor="white", linewidth=0.45)
    ax.set_xticks(range(len(labels)), labels, rotation=0, ha="center")
    ax.set_yticks(range(len(frame)), pairs)
    ax.set_xlim(-0.55, len(labels) - 0.45)
    ax.set_ylim(len(frame) - 0.45, -0.55)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(color="#EBEEF1", linewidth=0.55)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0)


def make_figure(root: Path, output: Path, data: dict) -> Path:
    fig = plt.figure(figsize=(15.67, 15.2), dpi=300, facecolor="white")
    outer = fig.add_gridspec(5, 1, height_ratios=[0.74, 1.35, 0.86, 1.05, 1.02], hspace=0.48,
                             left=0.035, right=0.985, top=0.973, bottom=0.035)

    row_a = outer[0].subgridspec(1, 3, wspace=0.16)
    axes_a = [fig.add_subplot(row_a[0, i]) for i in range(3)]
    for index, (ax, root_id) in enumerate(zip(axes_a, ["R0", "R1", "R2"])):
        draw_candidate(ax, data, root_id)
        panel_title(ax, chr(ord("a") + index), f"UMAP candidate trajectory ({ROOT_LABELS[root_id]})")
    section_title(fig, axes_a, "A", "Root-specific candidate trajectories")

    row_b = outer[1].subgridspec(2, 3, hspace=0.24, wspace=0.22)
    axes_b = [fig.add_subplot(row_b[i, j]) for i in range(2) for j in range(3)]
    draw_soft(axes_b, data)
    section_title(fig, axes_b[:3], "B", "Soft root assignment")

    row_c = outer[2].subgridspec(1, 4, wspace=0.18)
    axes_c = [fig.add_subplot(row_c[0, i]) for i in range(4)]
    draw_display_tree(axes_c[0], data, data["umap"])
    panel_title(axes_c[0], "a", "UMAP branch-scale T0")
    draw_display_tree(axes_c[1], data, data["spatial"], spatial=True)
    panel_title(axes_c[1], "b", "Spatial branch-scale T0")
    draw_tau(axes_c[2], data, data["umap"])
    panel_title(axes_c[2], "c", "UMAP root-conditioned tau0")
    draw_tau(axes_c[3], data, data["spatial"], spatial=True)
    panel_title(axes_c[3], "d", "Spatial root-conditioned tau0")
    section_title(fig, axes_c, "C", "Initial trajectory and pseudotime")

    row_d = outer[3].subgridspec(2, 3, height_ratios=[0.98, 0.74], width_ratios=[1.35, 0.95, 1.0],
                                 hspace=0.63, wspace=0.36)
    ax_d1 = fig.add_subplot(row_d[0, :])
    draw_cmie(ax_d1, data["audit"])
    panel_title(ax_d1, "a", "Event-local CMI-E evidence channels")
    ax_d2 = fig.add_subplot(row_d[1, 0])
    draw_multiscale(ax_d2, data["audit"])
    panel_title(ax_d2, "b", "Multiscale significance")
    ax_d3 = fig.add_subplot(row_d[1, 1])
    draw_localization_lollipop(ax_d3, data["audit"])
    panel_title(ax_d3, "c", "Event localization")
    ax_d4 = fig.add_subplot(row_d[1, 2])
    draw_gate_audit(ax_d4, data["audit"])
    panel_title(ax_d4, "d", "Relation-gate audit")
    section_title(fig, [ax_d1], "D", "CMI-E evidence and conservative relation gate")

    row_e = outer[4].subgridspec(1, 4, wspace=0.18)
    axes_e = [fig.add_subplot(row_e[0, i]) for i in range(4)]
    background(axes_e[0], data, data["umap"], alpha=0.12)
    for root in ["R0", "R1", "R2"]:
        edge_collection(axes_e[0], data["umap"], data["candidate"][root], ROOT_COLORS[root], 0.28, 0.38)
    roots_on(axes_e[0], data, data["umap"])
    panel_title(axes_e[0], "a", "UMAP candidate trajectories")
    draw_display_tree(axes_e[1], data, data["umap"])
    panel_title(axes_e[1], "b", "UMAP final representative trajectories")
    background(axes_e[2], data, data["spatial"], spatial=True, alpha=0.12)
    for root in ["R0", "R1", "R2"]:
        edge_collection(axes_e[2], data["spatial"], data["candidate"][root], ROOT_COLORS[root], 0.24, 0.35)
    roots_on(axes_e[2], data, data["spatial"])
    panel_title(axes_e[2], "c", "Spatial candidate trajectories")
    draw_display_tree(axes_e[3], data, data["spatial"], spatial=True)
    panel_title(axes_e[3], "d", "Spatial final representative trajectories")
    section_title(fig, axes_e, "E", "Final representative trajectories")
    fig.text(0.50, 0.019, f"Frozen breast: Tfinal = T0; {len(data['display_tree'])} deterministic display edges shown (974 retained fine edges)",
             ha="center", va="bottom", fontsize=7.0, color=GRAY)

    stem = output / "Figure2_current_results_same_style_correct_order"
    fig.savefig(stem.with_suffix(".png"), dpi=300, facecolor="white")
    fig.savefig(stem.with_suffix(".pdf"), facecolor="white")
    fig.savefig(stem.with_suffix(".svg"), facecolor="white")
    plt.close(fig)
    return stem.with_suffix(".png")


def make_full_tree_audit(output: Path, data: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.4), dpi=300)
    draw_tree(axes[0], data, data["umap"], data["tfinal"], data["final_nodes"], alpha=0.50)
    panel_title(axes[0], "a", "Full Tfinal in UMAP (974 edges)")
    draw_tree(axes[1], data, data["spatial"], data["tfinal"], data["final_nodes"], spatial=True, alpha=0.50)
    panel_title(axes[1], "b", "Full Tfinal in spatial coordinates (974 edges)")
    fig.suptitle("Projection audit of the complete retained fine tree", fontsize=10.0, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    stem = output / "FigureS_full_Tfinal_projection_audit"
    fig.savefig(stem.with_suffix(".png"), dpi=300, facecolor="white")
    fig.savefig(stem.with_suffix(".pdf"), facecolor="white")
    plt.close(fig)


def make_path_skeleton_audit(output: Path, data: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.4), dpi=300)
    draw_tree(axes[0], data, data["umap"], data["display_skeleton"], data["final_nodes"], alpha=0.72)
    panel_title(axes[0], "a", "State-supported Tfinal paths in UMAP (102 edges)")
    draw_tree(axes[1], data, data["spatial"], data["display_skeleton"], data["final_nodes"], spatial=True, alpha=0.72)
    panel_title(axes[1], "b", "State-supported Tfinal paths in spatial coordinates (102 edges)")
    fig.suptitle("Legal path support for the displayed branch-scale backbone", fontsize=10.0,
                 fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    stem = output / "FigureS_state_supported_Tfinal_path_skeleton"
    fig.savefig(stem.with_suffix(".png"), dpi=300, facecolor="white")
    fig.savefig(stem.with_suffix(".pdf"), facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    output = args.output or root / "outputs/CB_figure/paper_main_composites_same_style_final"
    output.mkdir(parents=True, exist_ok=True)
    setup_style()
    data = load_data(root)
    skeleton, provenance = representative_skeleton(data)
    data["display_skeleton"] = skeleton
    display_tree, display_provenance = medium_density_tree(data)
    data["display_tree"] = display_tree
    target = make_figure(root, output, data)
    make_path_skeleton_audit(output, data)
    make_full_tree_audit(output, data)
    provenance.to_csv(output / "SOURCE_DATA_Figure2_representative_skeleton_provenance.csv", index=False)
    display_provenance.to_csv(output / "SOURCE_DATA_Figure2_medium_density_display_provenance.csv", index=False)
    source_files = {
        "SOURCE_DATA_Figure2_current_candidate_audit.csv": data["p6"] / "phase_a/CANDIDATE_BUILD_AUDIT.csv",
        "SOURCE_DATA_Figure2_current_soft.csv": data["p6"] / "phase_a/P6_FROZEN_SOFT_MEMBERSHIP.csv",
        "SOURCE_DATA_Figure2_current_T0_nodes.csv": data["p6"] / "phase_a/T0_STATE_NODE_ASSIGNMENTS.csv",
        "SOURCE_DATA_Figure2_current_T0_edges.csv": data["p6"] / "phase_a/T0_FINE_TRAJECTORY_EDGES.csv",
        "SOURCE_DATA_Figure2_current_CMI_E.csv": data["p6"] / "P6_RELATION_ABSTENTION_AUDIT.csv",
        "SOURCE_DATA_Figure2_current_Tfinal_nodes.csv": data["p6"] / "phase_d/M6_TFINAL_NODE_ASSIGNMENTS.csv",
        "SOURCE_DATA_Figure2_current_Tfinal_edges.csv": data["p6"] / "phase_d/M6_TFINAL_PRUNED.csv",
        "SOURCE_DATA_Figure2_current_structural_audit.csv": data["p6"] / "phase_d/PHASE_D_REAL_DATA_STRUCTURAL_AUDIT.csv",
    }
    for name, path in source_files.items():
        shutil.copy2(path, output / name)
    print(target)


if __name__ == "__main__":
    main()
