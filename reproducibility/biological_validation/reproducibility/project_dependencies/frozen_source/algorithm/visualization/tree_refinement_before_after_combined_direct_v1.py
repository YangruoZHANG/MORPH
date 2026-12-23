#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Clean combined before/after tree-refinement figure (direct re-render).

This script does NOT crop existing PNGs. It reuses the frozen v7.8.1 connected
representative-path adapter to rebuild a clean manuscript figure containing
only Before and After panels. Change/audit/suptitle/footer panels are omitted.

Layout (4 x 4):
  row 1: overview UMAP before/after + overview spatial before/after
  row 2: R0 UMAP before/after + R0 spatial before/after
  row 3: R1 UMAP before/after + R1 spatial before/after
  row 4: R2 UMAP before/after + R2 spatial before/after

Panel labels are lowercase a-p for use inside a larger manuscript composite.
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


def load_connected_adapter(project_root: Path):
    path = (
        project_root
        / "algorithm"
        / "visualization"
        / "tree_refinement_before_after_v7_8_1_connected_embedding.py"
    )
    if not path.is_file():
        raise FileNotFoundError(f"Connected refinement adapter not found: {path}")

    spec = importlib.util.spec_from_file_location(
        "tree_refinement_connected_v781_for_combined", path
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import connected refinement adapter: {path}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module, path


def subset_root(edges: pd.DataFrame, root_pos: int) -> pd.DataFrame:
    if edges is None or edges.empty or "root_pos" not in edges.columns:
        return pd.DataFrame(columns=getattr(edges, "columns", []))
    rp = pd.to_numeric(edges["root_pos"], errors="coerce")
    return edges.loc[rp == int(root_pos)].copy()


def draw_plain_context_edges(
    ax,
    edges: pd.DataFrame,
    coords: np.ndarray,
    color: str = "#C8CDD4",
    lw: float = 0.55,
    alpha: float = 0.26,
    zorder: int = 2,
):
    """Draw all other root paths as neutral context, without recolouring them."""
    if edges is None or edges.empty:
        return

    n = len(coords)
    for row in edges.itertuples(index=False):
        try:
            u = int(getattr(row, "source"))
            v = int(getattr(row, "target"))
        except Exception:
            continue
        if u < 0 or v < 0 or u >= n or v >= n:
            continue
        x0, y0 = coords[u]
        x1, y1 = coords[v]
        if not np.isfinite([x0, y0, x1, y1]).all():
            continue
        ax.plot(
            [x0, x1], [y0, y1],
            color=color,
            lw=lw,
            alpha=alpha,
            solid_capstyle="round",
            zorder=zorder,
        )


def finite_limits(coords: np.ndarray, pad_frac: float = 0.025):
    arr = np.asarray(coords, dtype=float)
    ok = np.isfinite(arr).all(axis=1)
    arr = arr[ok]
    if len(arr) == 0:
        return None
    xmin, ymin = np.min(arr, axis=0)
    xmax, ymax = np.max(arr, axis=0)
    dx = max(xmax - xmin, 1e-9)
    dy = max(ymax - ymin, 1e-9)
    return (
        (xmin - pad_frac * dx, xmax + pad_frac * dx),
        (ymin - pad_frac * dy, ymax + pad_frac * dy),
    )


def style_axis(ax, xlabel: str, ylabel: str, limits, invert_y: bool = False):
    if limits is not None:
        ax.set_xlim(*limits[0])
        ax.set_ylim(*limits[1])
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(xlabel, fontsize=7.8)
    ax.set_ylabel(ylabel, fontsize=7.8)
    ax.tick_params(axis="both", which="both", length=0, labelbottom=False, labelleft=False)
    for spine in ax.spines.values():
        spine.set_color("#D6DBE2")
        spine.set_linewidth(0.7)
    if invert_y:
        ax.invert_yaxis()


def title_for(letter: str, text: str) -> str:
    return f"{letter}  {text}"


def draw_overview_panel(
    ax,
    base,
    context: dict,
    edges: pd.DataFrame,
    coords_bg: np.ndarray,
    labels_bg: np.ndarray,
    coords_meta: np.ndarray,
    args,
    spatial: bool,
    title: str,
    limits,
):
    bg_alpha = args.spatial_bg_alpha if spatial else args.bg_alpha
    bg_size = args.spatial_bg_size if spatial else args.bg_size
    bg_max = args.spatial_max_cells_per_cluster if spatial else args.max_cells_per_cluster

    base.draw_background(
        ax,
        coords_bg,
        labels_bg,
        context["colors"],
        alpha=bg_alpha,
        size=bg_size,
        max_per_cluster=bg_max,
        seed=args.random_state,
    )
    base.draw_edges(
        ax,
        edges,
        coords_meta,
        lw=1.20 if not spatial else 1.10,
        alpha=0.80,
        nodes=False,
        zorder=3,
    )
    base.draw_roots(ax, context["roots"], coords_meta)
    ax.set_title(title, loc="left", fontsize=9.6, weight="semibold", pad=5)
    style_axis(
        ax,
        "Spatial / initial x" if spatial else "UMAP 1",
        "Spatial / initial y" if spatial else "UMAP 2",
        limits,
        invert_y=(spatial and bool(args.spatial_invert_y)),
    )


def draw_root_panel(
    ax,
    base,
    context: dict,
    all_edges: pd.DataFrame,
    root_pos: int,
    coords_bg: np.ndarray,
    labels_bg: np.ndarray,
    coords_meta: np.ndarray,
    args,
    spatial: bool,
    title: str,
    limits,
):
    bg_alpha = args.spatial_bg_alpha if spatial else args.bg_alpha
    bg_size = args.spatial_bg_size if spatial else args.bg_size
    bg_max = args.spatial_max_cells_per_cluster if spatial else args.max_cells_per_cluster

    base.draw_background(
        ax,
        coords_bg,
        labels_bg,
        context["colors"],
        alpha=bg_alpha,
        size=bg_size,
        max_per_cluster=bg_max,
        seed=args.random_state,
    )

    # Neutral full context first; selected root is then redrawn in root colour.
    draw_plain_context_edges(
        ax,
        all_edges,
        coords_meta,
        color="#CCD1D8",
        lw=0.48 if not spatial else 0.44,
        alpha=0.23,
        zorder=2,
    )

    current = subset_root(all_edges, root_pos)
    base.draw_edges(
        ax,
        current,
        coords_meta,
        lw=1.50 if not spatial else 1.35,
        alpha=0.92,
        nodes=False,
        zorder=4,
    )
    base.draw_roots(ax, context["roots"], coords_meta)
    ax.set_title(title, loc="left", fontsize=9.6, weight="semibold", pad=5)
    style_axis(
        ax,
        "Spatial / initial x" if spatial else "UMAP 1",
        "Spatial / initial y" if spatial else "UMAP 2",
        limits,
        invert_y=(spatial and bool(args.spatial_invert_y)),
    )


def build_combined_figure(dataset: str, context: dict, base, args):
    roots_unique = sorted(
        set(pd.to_numeric(context["before"].get("root_pos", pd.Series(dtype=int)), errors="coerce").dropna().astype(int).tolist())
        | set(pd.to_numeric(context["after"].get("root_pos", pd.Series(dtype=int)), errors="coerce").dropna().astype(int).tolist())
    )
    roots_unique = [rp for rp in roots_unique if rp >= 0]
    if len(roots_unique) != 3:
        raise ValueError(
            f"{dataset}: expected 3 displayed roots for this 4x4 manuscript layout; "
            f"found {roots_unique}"
        )

    name_map = base.root_name_map(context["roots"])
    labels = {rp: name_map.get(rp, f"R{rp}") for rp in roots_unique}

    fig = plt.figure(figsize=(15.2, 14.6), facecolor="white")
    gs = fig.add_gridspec(
        4,
        4,
        width_ratios=[1.0, 1.0, 1.12, 1.12],
        height_ratios=[1.0, 1.0, 1.0, 1.0],
        left=0.035,
        right=0.99,
        top=0.988,
        bottom=0.025,
        wspace=0.12,
        hspace=0.18,
    )

    umap_limits = finite_limits(context["bg_coords_umap"], 0.025)
    spatial_limits = finite_limits(context["bg_coords_initial"], 0.018)

    letters = iter("abcdefghijklmnop")

    # Row 1: overview
    overview_specs = [
        (0, context["before"], False, "UMAP · Before"),
        (1, context["after"], False, "UMAP · After"),
        (2, context["before"], True, "Spatial · Before"),
        (3, context["after"], True, "Spatial · After"),
    ]
    for col, edges, spatial, text in overview_specs:
        ax = fig.add_subplot(gs[0, col])
        letter = next(letters)
        draw_overview_panel(
            ax,
            base,
            context,
            edges,
            context["bg_coords_initial"] if spatial else context["bg_coords_umap"],
            context["bg_labels_initial"] if spatial else context["bg_labels_umap"],
            context["meta_initial"] if spatial else context["meta_umap_dual"],
            args,
            spatial,
            title_for(letter, text),
            spatial_limits if spatial else umap_limits,
        )

    # Rows 2-4: root-wise before/after, same column grammar as overview.
    for row_i, rp in enumerate(roots_unique, start=1):
        root_tag = f"R{rp} ({labels[rp]})"
        specs = [
            (0, context["before"], False, f"{root_tag} · UMAP · Before"),
            (1, context["after"], False, f"{root_tag} · UMAP · After"),
            (2, context["before"], True, f"{root_tag} · Spatial · Before"),
            (3, context["after"], True, f"{root_tag} · Spatial · After"),
        ]
        for col, edges, spatial, text in specs:
            ax = fig.add_subplot(gs[row_i, col])
            letter = next(letters)
            draw_root_panel(
                ax,
                base,
                context,
                edges,
                rp,
                context["bg_coords_initial"] if spatial else context["bg_coords_umap"],
                context["bg_labels_initial"] if spatial else context["bg_labels_umap"],
                context["meta_initial"] if spatial else context["meta_umap_dual"],
                args,
                spatial,
                title_for(letter, text),
                spatial_limits if spatial else umap_limits,
            )

    # One compact legend for the whole figure. No suptitle, no footer.
    handles = [
        Line2D([0], [0], color="#CCD1D8", lw=1.2, label="Other root paths / context"),
    ]
    for rp in roots_unique:
        handles.append(
            Line2D(
                [0], [0],
                color=base.root_color(int(rp)),
                lw=2.0,
                label=f"R{rp}: {labels[rp]}",
            )
        )
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.999),
        ncol=len(handles),
        frameon=False,
        fontsize=8.0,
        handlelength=2.3,
        columnspacing=1.6,
    )
    return fig


def parse_args():
    p = argparse.ArgumentParser(
        description="Directly render clean combined before/after tree-refinement figure."
    )
    p.add_argument("--project-root", type=Path, required=True)
    p.add_argument(
        "--final-root",
        type=Path,
        default=Path("outputs/v7_8_1_frozen_visualization_adapter_final_embedding"),
    )
    p.add_argument(
        "--dense-root",
        type=Path,
        default=Path("outputs/v7_8_1_frozen_A0_trajectory_aware_embedding"),
    )
    p.add_argument(
        "--out-root",
        type=Path,
        default=Path(
            "outputs/CB_figure_v7_8_1_FROZEN_trajectory_embedding_connected_rebuild/"
            "05_tree_refinement_before_after_v6_2"
        ),
    )
    p.add_argument("--datasets", nargs="+", default=["xenium_breast"])
    p.add_argument("--dpi", type=int, default=320)

    # Context-builder/display settings retained from the accepted v6.2 pipeline.
    p.add_argument("--before-dirname", default="trees")
    p.add_argument("--after-dirname", default="trees_v6_cmi_e")
    p.add_argument("--before-source", default="candidate")
    p.add_argument("--before-max-root-edges", type=int, default=28)
    p.add_argument("--before-max-shared-edges", type=int, default=20)
    p.add_argument("--before-score-quantile", type=float, default=0.52)
    p.add_argument("--random-state", type=int, default=20260706)
    p.add_argument("--bg-alpha", type=float, default=0.46)
    p.add_argument("--bg-size", type=float, default=0.42)
    p.add_argument("--max-cells-per-cluster", type=int, default=26000)
    p.add_argument("--spatial-bg-alpha", type=float, default=0.32)
    p.add_argument("--spatial-bg-size", type=float, default=0.35)
    p.add_argument("--spatial-max-cells-per-cluster", type=int, default=22000)
    p.add_argument("--spatial-invert-y", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()

    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )

    project = args.project_root.resolve()
    final_root = args.final_root if args.final_root.is_absolute() else project / args.final_root
    out_root = args.out_root if args.out_root.is_absolute() else project / args.out_root

    connected, source_path = load_connected_adapter(project)
    base = connected.base

    print(f"[SOURCE] {source_path}")
    print("[LAYOUT] 4x4 direct before/after render; no raster cropping")

    for dataset in args.datasets:
        # The connected adapter creates the exact same frozen representative
        # before/after context used by the current accepted visualizations.
        _, audit, context = connected.build_current_formal_context(
            project,
            final_root,
            dataset,
            args,
        )

        fig = build_combined_figure(dataset, context, base, args)
        out_dir = out_root / dataset
        out_dir.mkdir(parents=True, exist_ok=True)
        base_path = out_dir / f"{dataset}_tree_refinement_before_after_combined_direct_v1"

        fig.savefig(
            base_path.with_suffix(".png"),
            dpi=args.dpi,
            bbox_inches="tight",
            facecolor="white",
        )
        fig.savefig(
            base_path.with_suffix(".pdf"),
            bbox_inches="tight",
            facecolor="white",
        )
        fig.savefig(
            base_path.with_suffix(".svg"),
            bbox_inches="tight",
            facecolor="white",
        )
        plt.close(fig)

        audit.to_csv(
            out_dir / f"{dataset}_tree_refinement_before_after_combined_direct_v1_audit.csv",
            index=False,
            encoding="utf-8-sig",
        )

        print(f"[DONE] {dataset}")
        print(f"[PNG] {base_path.with_suffix('.png')}")
        print(f"[PDF] {base_path.with_suffix('.pdf')}")
        print(f"[SVG] {base_path.with_suffix('.svg')}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
