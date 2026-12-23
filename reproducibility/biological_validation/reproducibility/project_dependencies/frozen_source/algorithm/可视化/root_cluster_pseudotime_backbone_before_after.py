#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
Root-wise before-vs-after tree refinement visualization:
pseudotime footprint + local short-arrow topology cue (vivid palette).

This version is intended to replace the "pure color-only footprint" figure.

It keeps the cleaner no-node style, but adds a short semi-transparent local backbone
curve/arrow cue so the reader can actually see the trajectory topology and
before-vs-after change.

Required files in the same algorithms folder:
  1) tree_refinement_before_after_v6_1.py
  2) root_cluster_pseudotime_monochrome_before_after_v3.py

Run:
python algorithms\root_cluster_pseudotime_backbone_before_after_v3.py `
  --project-root D:\桌面\BASE_CASCAT `
  --final-root D:\桌面\BASE_CASCAT\outputs\outputs `
  --datasets GSE245582
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import matplotlib.patheffects as pe
from matplotlib.colors import to_rgb
from matplotlib.patches import FancyArrowPatch
import numpy as np
import pandas as pd


THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

try:
    import root_cluster_pseudotime_monochrome_before_after_v2 as prev
except Exception as exc:
    raise ImportError(
        "Cannot import root_cluster_pseudotime_monochrome_before_after_v3.py. "
        "Please put v2 and this script in the same algorithms folder."
    ) from exc

base = prev.base

BORDER = prev.BORDER
MUTED = prev.MUTED
LIGHT_GREY = prev.LIGHT_GREY


# More vivid, high-contrast root palette so different roots do not look gray.
VIVID_ROOT_PALETTE = [
    "#C62828",  # red
    "#1E5BD7",  # blue
    "#15803D",  # green
    "#7C3AED",  # purple
    "#E07A00",  # orange
    "#0097A7",  # cyan
    "#D81B60",  # magenta
    "#4F46E5",  # indigo
]

def get_root_color(root_pos: int) -> str:
    try:
        idx = int(root_pos) % len(VIVID_ROOT_PALETTE)
    except Exception:
        idx = 0
    return VIVID_ROOT_PALETTE[idx]


def _blend(c1, c2, a: float):
    a = float(np.clip(a, 0.0, 1.0))
    c1 = np.array(to_rgb(c1), dtype=float)
    c2 = np.array(to_rgb(c2), dtype=float)
    return tuple((1.0 - a) * c1 + a * c2)


def shade_root_color(root_color, t: float):
    """Dark = early, light = late, with stronger contrast than v1."""
    t = float(np.clip(t, 0.0, 1.0))
    # Stronger non-linear stretching to make early/late more visually distinct.
    t = t ** 0.70
    dark = _blend(root_color, "black", 0.22)
    light = _blend(root_color, "white", 0.78)
    return _blend(dark, light, t)


def shade_shared_color(t: float):
    """Neutral color for regions touched by >=2 roots."""
    t = float(np.clip(t, 0.0, 1.0))
    t = t ** 0.75
    dark = _blend("#4B5563", "black", 0.08)
    light = _blend("#E5E7EB", "white", 0.15)
    return _blend(dark, light, t)


def prepare_args_for_base(args: argparse.Namespace) -> argparse.Namespace:
    # prev.load_context and base.build_one need these aliases.
    return prev.ensure_base_build_args(args)


def add_meta_coords_to_context(project_root: Path, final_root: Path, dataset: str, args: argparse.Namespace, ctx: dict[str, Any]):
    """Add the exact metacell coordinates used by the accepted line/node figure."""
    args = prepare_args_for_base(args)
    old_fig, audit, ctx0 = base.build_one(project_root, final_root, dataset, args)
    plt.close(old_fig)
    ctx["meta_umap"] = ctx0["meta_umap_dual"]
    ctx["meta_spatial"] = ctx0["meta_initial"]
    ctx["initial_source"] = ctx0.get("initial_source", ctx.get("initial_source", "unknown"))
    return ctx


def _edge_rows_for_root(edges: pd.DataFrame, root_pos: int) -> pd.DataFrame:
    if edges is None or edges.empty:
        return pd.DataFrame(columns=["source", "target"])
    e = edges[edges["root_pos"].astype(int).eq(int(root_pos))].copy()
    if e.empty:
        return pd.DataFrame(columns=["source", "target"])
    return e[["source", "target"]].dropna().copy()


def draw_backbone_cue(
    ax: plt.Axes,
    edges: pd.DataFrame,
    root_pos: int,
    meta_coords: np.ndarray,
    pt_nodes: pd.DataFrame,
    root_color: str,
    *,
    alpha: float = 0.66,
    lw: float = 0.95,
    arrow: bool = True,
    zorder: float = 4.0,
    cue_frac: float = 0.18,
    cue_center: float = 0.62,
):
    """Draw only a short local segment around the mid-edge arrow, not a full node-to-node link."""
    if edges is None or edges.empty or meta_coords is None:
        return
    e = _edge_rows_for_root(edges, root_pos)
    if e.empty:
        return

    pt_map = {}
    if pt_nodes is not None and not pt_nodes.empty:
        pt_map = dict(zip(pt_nodes["node"].astype(int), pt_nodes["pt01"].astype(float)))

    n_meta = len(meta_coords)
    cue_frac = float(np.clip(cue_frac, 0.05, 0.45))
    cue_center = float(np.clip(cue_center, 0.15, 0.85))

    for _, row in e.iterrows():
        try:
            s = int(row["source"])
            t = int(row["target"])
        except Exception:
            continue
        if not (0 <= s < n_meta and 0 <= t < n_meta):
            continue
        p0 = np.asarray(meta_coords[s, :2], float)
        p1 = np.asarray(meta_coords[t, :2], float)
        if not (np.isfinite(p0).all() and np.isfinite(p1).all()):
            continue

        v = p1 - p0
        L = float(np.linalg.norm(v))
        if L <= 1e-9:
            continue

        tt = float(np.nanmean([pt_map.get(s, np.nan), pt_map.get(t, np.nan)]))
        if not np.isfinite(tt):
            tt = 0.5
        col = shade_root_color(root_color, tt)

        start_f = max(0.0, cue_center - cue_frac / 2.0)
        end_f = min(1.0, cue_center + cue_frac / 2.0)
        q0 = p0 + start_f * v
        q1 = p0 + end_f * v

        # Short local cue only; no full node-to-node connection.
        ax.plot(
            [q0[0], q1[0]], [q0[1], q1[1]],
            color="white", lw=lw + 0.55, alpha=0.68,
            solid_capstyle="round", zorder=zorder - 0.2,
        )
        ax.plot(
            [q0[0], q1[0]], [q0[1], q1[1]],
            color=col, lw=lw, alpha=alpha,
            solid_capstyle="round", zorder=zorder,
        )

        if arrow:
            af0 = start_f + 0.38 * (end_f - start_f)
            af1 = start_f + 0.82 * (end_f - start_f)
            a0 = p0 + af0 * v
            a1 = p0 + af1 * v
            patch = FancyArrowPatch(
                (a0[0], a0[1]), (a1[0], a1[1]),
                arrowstyle="-|>",
                mutation_scale=5.0,
                lw=0.0,
                color=col,
                alpha=min(0.95, alpha + 0.10),
                zorder=zorder + 0.1,
            )
            ax.add_patch(patch)


def _sample_df(df: pd.DataFrame, max_n: int, seed: int) -> pd.DataFrame:
    if df is None or df.empty or len(df) <= max_n:
        return df
    idx = prev.sample_indices(len(df), int(max_n), seed)
    return df.iloc[idx]


def draw_single_root_panel(
    ax: plt.Axes,
    cell_df: pd.DataFrame,
    pt_nodes: pd.DataFrame,
    root_xy: np.ndarray | None,
    root_pos: int,
    edges: pd.DataFrame,
    meta_coords: np.ndarray,
    title: str,
    xlabel: str,
    ylabel: str,
    args: argparse.Namespace,
    spatial: bool = False,
):
    """Footprint + thin backbone cue for one root."""
    prev.setup_axis(ax)
    if cell_df is None or cell_df.empty:
        ax.text(0.5, 0.5, "No cell-level coordinates", transform=ax.transAxes, ha="center", va="center")
        return
    prev.set_limits(ax, cell_df)

    bg_max = args.spatial_max_background_points if spatial else args.max_background_points
    bg_size = args.spatial_background_size if spatial else args.background_size
    bg_alpha = args.spatial_background_alpha if spatial else args.background_alpha

    bg = cell_df.iloc[prev.sample_indices(len(cell_df), bg_max, args.random_state + (4000 if spatial else 0))]
    ax.scatter(bg["x"], bg["y"], s=bg_size, c=[LIGHT_GREY], alpha=bg_alpha, linewidths=0, rasterized=True, zorder=0)

    root_hue = get_root_color(root_pos)

    if pt_nodes is not None and not pt_nodes.empty:
        pt_map = dict(zip(pt_nodes["node"].astype(int), pt_nodes["pt01"].astype(float)))
        rank_map = dict(zip(pt_nodes["node"].astype(int), pt_nodes["rank"].astype(int)))
        active = cell_df[cell_df["meta_index"].astype(int).isin(pt_map.keys())].copy()
        if not active.empty:
            max_active = args.spatial_max_active_points if spatial else args.max_active_points
            active = _sample_df(active, max_active, args.random_state + root_pos * 17 + (9000 if spatial else 0))
            active_meta = active["meta_index"].astype(int).to_numpy()
            active_col = [shade_root_color(root_hue, pt_map.get(int(mi), 0.5)) for mi in active_meta]
            active_size = args.spatial_active_size if spatial else args.active_size
            ax.scatter(
                active["x"], active["y"],
                s=active_size, c=active_col, alpha=args.active_alpha,
                linewidths=0, rasterized=True, zorder=2,
            )

            if args.label_order:
                centers = (
                    active.assign(rank=[rank_map.get(int(x), 0) for x in active_meta])
                    .groupby(["meta_index", "rank"], as_index=False)[["x", "y"]].median()
                    .sort_values("rank")
                )
                if len(centers) > args.max_order_labels:
                    ids = np.unique(np.linspace(0, len(centers) - 1, args.max_order_labels).round().astype(int))
                    centers = centers.iloc[ids]
                for _, r in centers.iterrows():
                    if int(r["rank"]) <= 0:
                        continue
                    ax.text(
                        r["x"], r["y"], f"#{int(r['rank'])}",
                        fontsize=6.3, color="black", ha="center", va="center",
                        path_effects=[pe.withStroke(linewidth=2.4, foreground="white")],
                        zorder=5,
                    )

    if args.draw_backbone:
        draw_backbone_cue(
            ax, edges, root_pos, meta_coords, pt_nodes, root_hue,
            alpha=args.backbone_alpha,
            lw=args.backbone_lw,
            arrow=not args.no_arrows,
            zorder=4.0,
            cue_frac=args.cue_frac,
            cue_center=args.cue_center,
        )

    if root_xy is not None and np.asarray(root_xy).shape[0] >= 2 and np.isfinite(root_xy[:2]).all():
        ax.scatter([root_xy[0]], [root_xy[1]], s=235, marker="*", c=[root_hue],
                   edgecolors="black", linewidths=1.1, zorder=8)
        ax.text(root_xy[0], root_xy[1], f"R{root_pos}", ha="center", va="center",
                fontsize=7.2, color="white", weight="bold", zorder=9,
                path_effects=[pe.withStroke(linewidth=1.25, foreground="black")])

    ax.text(
        0.985, 0.02,
        "dark = early · light = late · thin cue = topology",
        transform=ax.transAxes, ha="right", va="bottom",
        fontsize=6.7, color=MUTED,
    )
    ax.set_title(title, loc="left", fontsize=10.6, weight="semibold")
    ax.set_xlabel(xlabel, fontsize=8.5)
    ax.set_ylabel(ylabel, fontsize=8.5)


def decompose_nodes(pt_by_root: dict[int, pd.DataFrame], root_positions: list[int]):
    """Split displayed nodes into root-specific-only and shared parts for all-root panels."""
    node_to_roots: dict[int, list[int]] = {}
    pt_lookup: dict[int, dict[int, float]] = {}
    for rp in root_positions:
        pt = pt_by_root.get(rp)
        if pt is None or pt.empty:
            continue
        for _, row in pt.iterrows():
            node = int(row["node"])
            node_to_roots.setdefault(node, []).append(rp)
            pt_lookup.setdefault(rp, {})[node] = float(row["pt01"])

    shared_nodes = {n for n, roots in node_to_roots.items() if len(set(roots)) >= 2}
    unique_by_root = {}
    for rp in root_positions:
        unique_by_root[rp] = set(pt_lookup.get(rp, {}).keys()) - shared_nodes

    shared_pt = {}
    for n in shared_nodes:
        vals = [pt_lookup[rp][n] for rp in node_to_roots.get(n, []) if rp in pt_lookup and n in pt_lookup[rp]]
        if vals:
            shared_pt[n] = float(np.mean(vals))
    return unique_by_root, shared_nodes, shared_pt


def draw_all_root_panel(
    ax: plt.Axes,
    cell_df: pd.DataFrame,
    pt_by_root: dict[int, pd.DataFrame],
    root_xy_by_root: dict[int, np.ndarray | None],
    root_positions: list[int],
    edges: pd.DataFrame,
    meta_coords: np.ndarray,
    title: str,
    xlabel: str,
    ylabel: str,
    args: argparse.Namespace,
    spatial: bool = False,
):
    """All roots in one panel: unique root footprints + shared neutral + thin root-colored cues."""
    prev.setup_axis(ax)
    if cell_df is None or cell_df.empty:
        ax.text(0.5, 0.5, "No cell-level coordinates", transform=ax.transAxes, ha="center", va="center")
        return
    prev.set_limits(ax, cell_df)

    bg_max = args.spatial_max_background_points if spatial else args.max_background_points
    bg_size = args.spatial_background_size if spatial else args.background_size
    bg_alpha = args.spatial_background_alpha if spatial else args.background_alpha
    bg = cell_df.iloc[prev.sample_indices(len(cell_df), bg_max, args.random_state + (4000 if spatial else 0))]
    ax.scatter(bg["x"], bg["y"], s=bg_size, c=[LIGHT_GREY], alpha=bg_alpha, linewidths=0, rasterized=True, zorder=0)

    unique_by_root, shared_nodes, shared_pt = decompose_nodes(pt_by_root, root_positions)

    # Shared footprints first.
    if shared_nodes:
        shared = cell_df[cell_df["meta_index"].astype(int).isin(shared_nodes)].copy()
        if not shared.empty:
            max_active = int((args.spatial_max_active_points if spatial else args.max_active_points) * 0.75)
            shared = _sample_df(shared, max_active, args.random_state + (9300 if spatial else 5300))
            shared_meta = shared["meta_index"].astype(int).to_numpy()
            shared_col = [shade_shared_color(shared_pt.get(int(mi), 0.5)) for mi in shared_meta]
            active_size = args.spatial_active_size if spatial else args.active_size
            ax.scatter(
                shared["x"], shared["y"],
                s=active_size, c=shared_col, alpha=min(args.shared_alpha, 0.55),
                linewidths=0, rasterized=True, zorder=1.5,
            )

    # Root-specific-only footprints.
    for rp in root_positions:
        pt = pt_by_root.get(rp)
        if pt is None or pt.empty:
            continue
        pt_map = dict(zip(pt["node"].astype(int), pt["pt01"].astype(float)))
        nodes = unique_by_root.get(rp, set())
        if not nodes:
            continue
        active = cell_df[cell_df["meta_index"].astype(int).isin(nodes)].copy()
        if active.empty:
            continue
        max_active = args.spatial_max_active_points if spatial else args.max_active_points
        active = _sample_df(active, max_active, args.random_state + rp * 17 + (9100 if spatial else 1100))
        active_meta = active["meta_index"].astype(int).to_numpy()
        root_hue = get_root_color(rp)
        active_col = [shade_root_color(root_hue, pt_map.get(int(mi), 0.5)) for mi in active_meta]
        active_size = args.spatial_active_size if spatial else args.active_size
        ax.scatter(
            active["x"], active["y"],
            s=active_size, c=active_col, alpha=args.active_alpha,
            linewidths=0, rasterized=True, zorder=2.2,
        )

    # Topology cues for every root, so all roots are visible even if footprints overlap.
    if args.draw_backbone:
        for rp in root_positions:
            pt = pt_by_root.get(rp)
            draw_backbone_cue(
                ax, edges, rp, meta_coords, pt, get_root_color(rp),
                alpha=args.backbone_alpha,
                lw=args.backbone_lw,
                arrow=not args.no_arrows,
                zorder=4.0 + 0.05 * rp,
            )

    for rp in root_positions:
        root_xy = root_xy_by_root.get(rp)
        if root_xy is not None and np.asarray(root_xy).shape[0] >= 2 and np.isfinite(root_xy[:2]).all():
            ax.scatter([root_xy[0]], [root_xy[1]], s=235, marker="*", c=[get_root_color(rp)],
                       edgecolors="black", linewidths=1.1, zorder=8)
            ax.text(root_xy[0], root_xy[1], f"R{rp}", ha="center", va="center",
                    fontsize=7.2, color="white", weight="bold", zorder=9,
                    path_effects=[pe.withStroke(linewidth=1.25, foreground="black")])

    ax.text(
        0.985, 0.02,
        "colored = root-specific · gray = shared · thin cue = topology",
        transform=ax.transAxes, ha="right", va="bottom",
        fontsize=6.7, color=MUTED,
    )
    ax.set_title(title, loc="left", fontsize=10.6, weight="semibold")
    ax.set_xlabel(xlabel, fontsize=8.5)
    ax.set_ylabel(ylabel, fontsize=8.5)


def build_dataset_overview(dataset: str, root_positions: list[int], ctx: dict[str, Any], args: argparse.Namespace) -> plt.Figure:
    fig = plt.figure(figsize=(14.8, 10.8), facecolor="white")
    gs = GridSpec(2, 2, figure=fig, hspace=0.18, wspace=0.12)

    ax1 = fig.add_subplot(gs[0, 0])
    draw_all_root_panel(
        ax1, ctx["umap_cells"], ctx["pt_before"], ctx["root_umap"], root_positions,
        ctx["before_edges"], ctx["meta_umap"],
        "A  UMAP · before refinement · all roots", "UMAP 1", "UMAP 2", args, spatial=False,
    )
    ax2 = fig.add_subplot(gs[0, 1])
    draw_all_root_panel(
        ax2, ctx["umap_cells"], ctx["pt_after"], ctx["root_umap"], root_positions,
        ctx["after_edges"], ctx["meta_umap"],
        "B  UMAP · after refinement · all roots", "UMAP 1", "UMAP 2", args, spatial=False,
    )
    ax3 = fig.add_subplot(gs[1, 0])
    draw_all_root_panel(
        ax3, ctx["spatial_cells"], ctx["pt_before"], ctx["root_spatial"], root_positions,
        ctx["before_edges"], ctx["meta_spatial"],
        "C  Original space · before refinement · all roots", "Spatial / initial x", "Spatial / initial y", args, spatial=True,
    )
    ax4 = fig.add_subplot(gs[1, 1])
    draw_all_root_panel(
        ax4, ctx["spatial_cells"], ctx["pt_after"], ctx["root_spatial"], root_positions,
        ctx["after_edges"], ctx["meta_spatial"],
        "D  Original space · after refinement · all roots", "Spatial / initial x", "Spatial / initial y", args, spatial=True,
    )
    if args.spatial_invert_y:
        ax3.invert_yaxis()
        ax4.invert_yaxis()

    fig.suptitle(
        f"{dataset}: all-root refinement comparison with vivid pseudotime footprints and topology cues",
        y=0.995, fontsize=15.2, weight="semibold",
    )
    fig.text(
        0.012, 0.012,
        "All trees are shown in one dataset-level figure. Root-specific-only footprints keep the root hue; shared footprints are neutral gray. "
        "Within each footprint, dark = earlier and light = later. Thin semi-transparent backbone cues show topology without node markers.",
        fontsize=7.3, color=MUTED,
    )
    return fig


def build_contact_sheet(dataset: str, root_positions: list[int], ctx: dict[str, Any], args: argparse.Namespace) -> plt.Figure:
    n = max(1, len(root_positions))
    fig = plt.figure(figsize=(18.4, max(4.2 * n + 1.2, 7.0)), facecolor="white")
    gs = GridSpec(n, 4, figure=fig, hspace=0.20, wspace=0.13)

    for i, rp in enumerate(root_positions):
        ax1 = fig.add_subplot(gs[i, 0])
        draw_single_root_panel(
            ax1, ctx["umap_cells"], ctx["pt_before"][rp], ctx["root_umap"][rp], rp,
            ctx["before_edges"], ctx["meta_umap"],
            f"UMAP · Before · R{rp}", "UMAP 1", "UMAP 2", args, spatial=False,
        )
        ax2 = fig.add_subplot(gs[i, 1])
        draw_single_root_panel(
            ax2, ctx["umap_cells"], ctx["pt_after"][rp], ctx["root_umap"][rp], rp,
            ctx["after_edges"], ctx["meta_umap"],
            f"UMAP · After · R{rp}", "UMAP 1", "UMAP 2", args, spatial=False,
        )
        ax3 = fig.add_subplot(gs[i, 2])
        draw_single_root_panel(
            ax3, ctx["spatial_cells"], ctx["pt_before"][rp], ctx["root_spatial"][rp], rp,
            ctx["before_edges"], ctx["meta_spatial"],
            f"Original space · Before · R{rp}", "Spatial / initial x", "Spatial / initial y", args, spatial=True,
        )
        ax4 = fig.add_subplot(gs[i, 3])
        draw_single_root_panel(
            ax4, ctx["spatial_cells"], ctx["pt_after"][rp], ctx["root_spatial"][rp], rp,
            ctx["after_edges"], ctx["meta_spatial"],
            f"Original space · After · R{rp}", "Spatial / initial x", "Spatial / initial y", args, spatial=True,
        )
        if args.spatial_invert_y:
            ax3.invert_yaxis()
            ax4.invert_yaxis()

    fig.suptitle(
        f"{dataset}: root-wise refinement comparison with vivid pseudotime footprints and topology cues",
        y=0.998, fontsize=15.5, weight="semibold",
    )
    fig.text(
        0.012, 0.010,
        "Columns 1-2: UMAP before/after. Columns 3-4: original-space before/after. "
        "No metacell node markers are drawn. Colored footprints show tree-covered cells; short local arrow cues show the abstract backbone.",
        fontsize=7.3, color=MUTED,
    )
    return fig


def build_per_root(dataset: str, rp: int, ctx: dict[str, Any], args: argparse.Namespace) -> plt.Figure:
    fig = plt.figure(figsize=(13.8, 10.3), facecolor="white")
    gs = GridSpec(2, 2, figure=fig, hspace=0.18, wspace=0.12)

    ax1 = fig.add_subplot(gs[0, 0])
    draw_single_root_panel(
        ax1, ctx["umap_cells"], ctx["pt_before"][rp], ctx["root_umap"][rp], rp,
        ctx["before_edges"], ctx["meta_umap"],
        f"A  UMAP · before refinement · R{rp}", "UMAP 1", "UMAP 2", args, spatial=False,
    )
    ax2 = fig.add_subplot(gs[0, 1])
    draw_single_root_panel(
        ax2, ctx["umap_cells"], ctx["pt_after"][rp], ctx["root_umap"][rp], rp,
        ctx["after_edges"], ctx["meta_umap"],
        f"B  UMAP · after refinement · R{rp}", "UMAP 1", "UMAP 2", args, spatial=False,
    )
    ax3 = fig.add_subplot(gs[1, 0])
    draw_single_root_panel(
        ax3, ctx["spatial_cells"], ctx["pt_before"][rp], ctx["root_spatial"][rp], rp,
        ctx["before_edges"], ctx["meta_spatial"],
        f"C  Original space · before refinement · R{rp}", "Spatial / initial x", "Spatial / initial y", args, spatial=True,
    )
    ax4 = fig.add_subplot(gs[1, 1])
    draw_single_root_panel(
        ax4, ctx["spatial_cells"], ctx["pt_after"][rp], ctx["root_spatial"][rp], rp,
        ctx["after_edges"], ctx["meta_spatial"],
        f"D  Original space · after refinement · R{rp}", "Spatial / initial x", "Spatial / initial y", args, spatial=True,
    )
    if args.spatial_invert_y:
        ax3.invert_yaxis()
        ax4.invert_yaxis()

    fig.suptitle(
        f"{dataset}: pseudotime footprint plus local short-arrow topology cue (R{rp})",
        y=0.994, fontsize=14.5, weight="semibold",
    )
    fig.text(
        0.012, 0.012,
        "This is the same before-vs-after tree comparison as the line/node figure, but represented as cell footprint plus thin topology cue. "
        "Dark = early, light = late; no metacell node markers are drawn.",
        fontsize=7.3, color=MUTED,
    )
    return fig


def load_context(project_root: Path, final_root: Path, dataset: str, args: argparse.Namespace) -> dict[str, Any]:
    ctx = prev.load_context(project_root, final_root, dataset, args)
    args = prepare_args_for_base(args)
    old_fig, audit, ctx0 = base.build_one(project_root, final_root, dataset, args)
    plt.close(old_fig)

    ctx["meta_umap"] = ctx0["meta_umap_dual"]
    ctx["meta_spatial"] = ctx0["meta_initial"]
    ctx["before_edges"] = base.standardize_edges(ctx0["before"])
    ctx["after_edges"] = base.standardize_edges(ctx0["after"])
    return ctx


def process_dataset(project_root: Path, final_root: Path, dataset: str, out_root: Path, args: argparse.Namespace) -> dict[str, Any]:
    ctx = load_context(project_root, final_root, dataset, args)
    root_positions = ctx["root_positions"]

    if args.roots:
        req = set()
        for item in args.roots:
            for part in str(item).split(","):
                part = part.strip().replace("R", "").replace("r", "")
                if part:
                    req.add(int(part))
        root_positions = [r for r in root_positions if r in req]

    if not root_positions:
        raise RuntimeError(f"{dataset}: no roots to plot")

    dataset_dir = out_root / dataset
    per_dir = dataset_dir / "per_root"
    per_dir.mkdir(parents=True, exist_ok=True)

    overview = build_dataset_overview(dataset, root_positions, ctx, args)
    overview_base = dataset_dir / f"{dataset}_all_roots_pseudotime_backbone_before_after_v3"
    base.save_fig(overview, overview_base, args.dpi)
    plt.close(overview)

    manifest = []
    for rp in root_positions:
        fig = build_per_root(dataset, rp, ctx, args)
        basepath = per_dir / f"{dataset}_root_R{rp}_pseudotime_backbone_before_after_v3"
        base.save_fig(fig, basepath, args.dpi)
        plt.close(fig)
        manifest.append({
            "dataset": dataset,
            "root_pos": rp,
            "png": str(basepath.with_suffix(".png")),
            "pdf": str(basepath.with_suffix(".pdf")),
            "before_nodes": len(ctx["pt_before"][rp]),
            "after_nodes": len(ctx["pt_after"][rp]),
        })
        print(f"[SAVED:{dataset}] R{rp}: {basepath.with_suffix('.png')}", flush=True)

    contact = build_contact_sheet(dataset, root_positions, ctx, args)
    cbase = dataset_dir / f"{dataset}_rootwise_pseudotime_backbone_before_after_v3"
    base.save_fig(contact, cbase, args.dpi)
    plt.close(contact)

    pd.DataFrame(manifest).to_csv(
        dataset_dir / f"{dataset}_pseudotime_backbone_before_after_manifest_v3.csv",
        index=False, encoding="utf-8-sig",
    )

    return {
        "dataset": dataset,
        "status": "ok",
        "n_roots": len(root_positions),
        "overview_png": str(overview_base.with_suffix(".png")),
        "contact_png": str(cbase.with_suffix(".png")),
    }


def main():
    parser = argparse.ArgumentParser(description="Pseudotime footprint plus abstract backbone before-vs-after visualization")
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--final-root", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+", required=True)
    parser.add_argument("--roots", nargs="*", default=None)

    parser.add_argument("--before-dirname", default="trees")
    parser.add_argument("--after-dirname", default="trees_v6_cmi_e")
    parser.add_argument("--before-source", default="candidate", choices=["candidate", "run"])
    parser.add_argument("--before-max-root-edges", type=int, default=28)
    parser.add_argument("--before-max-shared-edges", type=int, default=20)
    parser.add_argument("--before-score-quantile", type=float, default=0.52)

    parser.add_argument("--dense-root", type=Path, default=Path("data/raw_cell_dense_embedding_bundle"))
    parser.add_argument("--out-root", type=Path, default=Path("outputs/CB_figure/root_cluster_pseudotime_backbone_before_after_v3"))

    parser.add_argument("--cluster-min-clusters", type=int, default=14)
    parser.add_argument("--cluster-max-clusters", type=int, default=35)

    parser.add_argument("--background-mode", default="grey", choices=["grey", "cluster_pale"])
    parser.add_argument("--background-alpha", type=float, default=0.06)
    parser.add_argument("--background-size", type=float, default=0.34)
    parser.add_argument("--max-background-points", type=int, default=180000)
    parser.add_argument("--max-background-per-cluster", type=int, default=26000)

    parser.add_argument("--spatial-background-alpha", type=float, default=0.06)
    parser.add_argument("--spatial-background-size", type=float, default=0.30)
    parser.add_argument("--spatial-max-background-points", type=int, default=180000)
    parser.add_argument("--spatial-max-background-per-cluster", type=int, default=22000)

    parser.add_argument("--active-alpha", type=float, default=0.90)
    parser.add_argument("--shared-alpha", type=float, default=0.42)
    parser.add_argument("--active-size", type=float, default=0.90)
    parser.add_argument("--spatial-active-size", type=float, default=0.78)
    parser.add_argument("--max-active-points", type=int, default=220000)
    parser.add_argument("--spatial-max-active-points", type=int, default=220000)

    parser.add_argument("--draw-backbone", action="store_true", default=True)
    parser.add_argument("--no-backbone", dest="draw_backbone", action="store_false")
    parser.add_argument("--no-arrows", action="store_true", default=False)
    parser.add_argument("--backbone-alpha", type=float, default=0.66)
    parser.add_argument("--backbone-lw", type=float, default=0.95)
    parser.add_argument("--cue-frac", type=float, default=0.18)
    parser.add_argument("--cue-center", type=float, default=0.62)

    parser.add_argument("--label-order", action="store_true", default=False)
    parser.add_argument("--max-order-labels", type=int, default=16)
    parser.add_argument("--spatial-invert-y", action="store_true")
    parser.add_argument("--random-state", type=int, default=20260708)
    parser.add_argument("--dpi", type=int, default=320)
    args = parser.parse_args()

    project_root = args.project_root.resolve()
    final_root = args.final_root.resolve()
    out_root = args.out_root if args.out_root.is_absolute() else project_root / args.out_root
    datasets = base.parse_datasets(args.datasets)
    out_root.mkdir(parents=True, exist_ok=True)

    print("[RUN] pseudotime footprint + abstract backbone before-after v3", flush=True)
    print(f"[RUN] project_root={project_root}", flush=True)
    print(f"[RUN] final_root={final_root}", flush=True)
    print(f"[RUN] datasets={', '.join(datasets)}", flush=True)

    rows = []
    failures = []
    for dataset in datasets:
        try:
            row = process_dataset(project_root, final_root, dataset, out_root, args)
            rows.append(row)
            print(f"[DONE] {dataset}: {row['contact_png']}", flush=True)
        except Exception as exc:
            failures.append((dataset, type(exc).__name__, str(exc)))
            rows.append({"dataset": dataset, "status": "failed", "message": str(exc)})
            print(f"[FAIL] {dataset}: {type(exc).__name__}: {exc}", flush=True)

    pd.DataFrame(rows).to_csv(
        out_root / "run_manifest_pseudotime_backbone_before_after_v3.csv",
        index=False, encoding="utf-8-sig",
    )

    if failures:
        print("\n[FAILURES]", flush=True)
        for item in failures:
            print(item, flush=True)
        raise SystemExit(1)

    print("\n[DONE] all requested datasets completed", flush=True)


if __name__ == "__main__":
    main()
