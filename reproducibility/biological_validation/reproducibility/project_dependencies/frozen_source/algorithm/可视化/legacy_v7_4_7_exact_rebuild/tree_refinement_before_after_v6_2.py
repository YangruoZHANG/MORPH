#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Tree refinement before-vs-after visualization v6.2

What is new relative to v6.1:
1) The OVERVIEW figure now contains both:
   - UMAP panels (before / after / change)
   - original initial-space / raw spatial-slice panels (before / after / change)
   - one audit panel on the right
2) The ROOT-WISE contact sheet is also upgraded to dual-space format:
   - for each root: one UMAP row + one original-space row
3) Per-root individual figures still keep the UMAP + original-space layout.

This script is intentionally implemented as a wrapper around
`tree_refinement_before_after_v6_1.py`, so you only need to put both files in
`algorithms/` and run this v6.2 file.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------
# Import v6.1 as the computation backbone.
# ---------------------------------------------------------------------
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

try:
    import tree_refinement_before_after_v6_1 as base
except Exception as exc:
    raise ImportError(
        "Could not import tree_refinement_before_after_v6_1.py. "
        "Please place tree_refinement_before_after_v6_1.py in the same folder as this file."
    ) from exc


# ---------------------------------------------------------------------
# Dual-space overview figure
# ---------------------------------------------------------------------
def build_overview_dualspace(dataset: str, context: dict, audit: pd.DataFrame, args: argparse.Namespace) -> plt.Figure:
    fig = plt.figure(figsize=(19.6, 11.6), facecolor="white")
    gs = GridSpec(
        2, 4, figure=fig,
        width_ratios=[1.0, 1.0, 1.0, 0.92],
        height_ratios=[1.0, 1.0],
        hspace=0.22, wspace=0.14,
    )

    # -----------------------------
    # Row 1: UMAP
    # -----------------------------
    axA = fig.add_subplot(gs[0, 0])
    base.draw_background(
        axA, context['bg_coords_umap'], context['bg_labels_umap'], context['colors'],
        alpha=args.bg_alpha, size=args.bg_size,
        max_per_cluster=args.max_cells_per_cluster, seed=args.random_state,
    )
    # Keep the three structural panels visually consistent: ordinary metacell
    # nodes are omitted everywhere; exact-anchor root stars remain visible.
    base.draw_edges(axA, context['before'], context['meta_umap_dual'], lw=1.35, alpha=0.77, nodes=False, zorder=3)
    base.draw_roots(axA, context['roots'], context['meta_umap_dual'])
    axA.set_title("A  UMAP: BASE_ONLY candidates", loc="left", fontsize=11.2, weight="semibold")
    axA.set_xlabel("UMAP 1", fontsize=9)
    axA.set_ylabel("UMAP 2", fontsize=9)

    axB = fig.add_subplot(gs[0, 1])
    base.draw_background(
        axB, context['bg_coords_umap'], context['bg_labels_umap'], context['colors'],
        alpha=args.bg_alpha, size=args.bg_size,
        max_per_cluster=args.max_cells_per_cluster, seed=args.random_state,
    )
    base.draw_edges(axB, context['after'], context['meta_umap_dual'], lw=1.55, alpha=0.84, nodes=False, zorder=3)
    base.draw_roots(axB, context['roots'], context['meta_umap_dual'])
    axB.set_title("B  UMAP: relation-aware MST", loc="left", fontsize=11.2, weight="semibold")
    axB.set_xlabel("UMAP 1", fontsize=9)
    axB.set_ylabel("UMAP 2", fontsize=9)

    axC = fig.add_subplot(gs[0, 2])
    base.draw_background(
        axC, context['bg_coords_umap'], context['bg_labels_umap'], context['colors'],
        alpha=args.bg_alpha, size=args.bg_size,
        max_per_cluster=args.max_cells_per_cluster, seed=args.random_state,
    )
    base.draw_change_panel(axC, context['changes'], context['meta_umap_dual'])
    base.draw_roots(axC, context['roots'], context['meta_umap_dual'])
    axC.set_title("C  UMAP: edge changes", loc="left", fontsize=11.2, weight="semibold")
    axC.set_xlabel("UMAP 1", fontsize=9)
    axC.set_ylabel("UMAP 2", fontsize=9)
    axC.legend(
        handles=[
            Line2D([0], [0], color=base.KEPT, lw=1.4, label="Kept edges"),
            Line2D([0], [0], color=base.ADDED, lw=1.8, label="New / accepted after refinement"),
            Line2D([0], [0], color=base.REMOVED, lw=1.4, label="Removed after refinement"),
        ],
        loc="lower right", fontsize=7.8, frameon=True, facecolor="white", edgecolor=base.BORDER,
    )

    # Sync UMAP limits
    xlim_u = axA.get_xlim(); ylim_u = axA.get_ylim()
    for ax in [axB, axC]:
        ax.set_xlim(*xlim_u)
        ax.set_ylim(*ylim_u)
        ax.set_aspect("equal", adjustable="box")
    axA.set_aspect("equal", adjustable="box")

    # -----------------------------
    # Row 2: original initial-space / raw spatial slice
    # -----------------------------
    spatial_bg_alpha = float(args.spatial_bg_alpha)
    spatial_bg_size = float(args.spatial_bg_size)
    spatial_max_cells = int(args.spatial_max_cells_per_cluster)

    axE = fig.add_subplot(gs[1, 0])
    base.draw_background(
        axE, context['bg_coords_initial'], context['bg_labels_initial'], context['colors'],
        alpha=spatial_bg_alpha, size=spatial_bg_size,
        max_per_cluster=spatial_max_cells, seed=args.random_state,
    )
    base.draw_edges(axE, context['before'], context['meta_initial'], lw=1.35, alpha=0.77, nodes=False, zorder=3)
    base.draw_roots(axE, context['roots'], context['meta_initial'])
    axE.set_title("E  Spatial: BASE_ONLY candidates", loc="left", fontsize=11.2, weight="semibold")
    axE.set_xlabel("Spatial / initial x", fontsize=9)
    axE.set_ylabel("Spatial / initial y", fontsize=9)

    axF = fig.add_subplot(gs[1, 1])
    base.draw_background(
        axF, context['bg_coords_initial'], context['bg_labels_initial'], context['colors'],
        alpha=spatial_bg_alpha, size=spatial_bg_size,
        max_per_cluster=spatial_max_cells, seed=args.random_state,
    )
    base.draw_edges(axF, context['after'], context['meta_initial'], lw=1.55, alpha=0.84, nodes=False, zorder=3)
    base.draw_roots(axF, context['roots'], context['meta_initial'])
    axF.set_title("F  Spatial: relation-aware MST", loc="left", fontsize=11.2, weight="semibold")
    axF.set_xlabel("Spatial / initial x", fontsize=9)
    axF.set_ylabel("Spatial / initial y", fontsize=9)

    axG = fig.add_subplot(gs[1, 2])
    base.draw_background(
        axG, context['bg_coords_initial'], context['bg_labels_initial'], context['colors'],
        alpha=spatial_bg_alpha, size=spatial_bg_size,
        max_per_cluster=spatial_max_cells, seed=args.random_state,
    )
    base.draw_change_panel(axG, context['changes'], context['meta_initial'])
    base.draw_roots(axG, context['roots'], context['meta_initial'])
    axG.set_title("G  Spatial: edge changes", loc="left", fontsize=11.2, weight="semibold")
    axG.set_xlabel("Spatial / initial x", fontsize=9)
    axG.set_ylabel("Spatial / initial y", fontsize=9)

    # Sync spatial limits
    xlim_s = axE.get_xlim(); ylim_s = axE.get_ylim()
    for ax in [axF, axG]:
        ax.set_xlim(*xlim_s)
        ax.set_ylim(*ylim_s)
        ax.set_aspect("equal", adjustable="box")
    axE.set_aspect("equal", adjustable="box")
    if bool(args.spatial_invert_y):
        for ax in [axE, axF, axG]:
            ax.invert_yaxis()

    # -----------------------------
    # Audit panel spanning both rows
    # -----------------------------
    axD = fig.add_subplot(gs[:, 3])
    base.draw_audit(axD, audit)
    axD.set_title("D  Candidate-to-MST audit", loc="left", fontsize=12.2, weight="semibold")

    # Legend for root colors / shared context
    root_handles = [Line2D([0], [0], color=base.SHARED_GREY, lw=1.4, label="Shared / overlap context")]
    roots_unique = sorted(set(context['before'].get('root_pos', pd.Series(dtype=int)).tolist()) |
                          set(context['after'].get('root_pos', pd.Series(dtype=int)).tolist()))
    for rp in roots_unique:
        if int(rp) >= 0:
            root_handles.append(Line2D([0], [0], color=base.root_color(int(rp)), lw=2.0, label=f"Root-specific R{int(rp)}"))
    fig.legend(
        handles=root_handles, loc="upper center", bbox_to_anchor=(0.46, 0.958),
        ncol=min(5, len(root_handles)), frameon=False, fontsize=8.8,
    )

    fig.suptitle(f"{dataset}: BASE_ONLY candidates to formal relation-aware MST (UMAP + spatial)",
                 y=0.992, fontsize=16, weight="semibold")
    footer = (
        f"Top row: low-dimensional UMAP view. Bottom row: original initial-space / raw spatial-slice view. "
        f"Initial-space source: {context.get('initial_source', 'unknown')}"
    )
    fig.text(0.012, 0.012, footer, fontsize=7.5, color=base.TEXT_GREY)
    return fig


# ---------------------------------------------------------------------
# Dual-space root-wise contact sheet
# ---------------------------------------------------------------------
def build_rootwise_sheet_dualspace(dataset: str,
                                   bg_coords_umap: np.ndarray, bg_labels_umap: np.ndarray, meta_umap: np.ndarray,
                                   bg_coords_initial: np.ndarray, bg_labels_initial: np.ndarray, meta_initial: np.ndarray,
                                   colors: list, roots: pd.DataFrame,
                                   before: pd.DataFrame, after: pd.DataFrame, changes: dict,
                                   initial_source: str,
                                   args: argparse.Namespace) -> plt.Figure:
    roots_unique = sorted(set(before.get('root_pos', pd.Series(dtype=int)).tolist()) |
                          set(after.get('root_pos', pd.Series(dtype=int)).tolist()))
    roots_unique = [int(r) for r in roots_unique if int(r) >= 0]
    name_map = base.root_name_map(roots)
    n = max(1, len(roots_unique))

    fig_h = max(7.2 * n + 1.0, 8.5)
    fig = plt.figure(figsize=(15.2, fig_h), facecolor='white')
    gs = GridSpec(2 * n, 3, figure=fig, hspace=0.18, wspace=0.14)

    spatial_args = argparse.Namespace(**vars(args))
    spatial_args.bg_alpha = float(args.spatial_bg_alpha)
    spatial_args.bg_size = float(args.spatial_bg_size)
    spatial_args.max_cells_per_cluster = int(args.spatial_max_cells_per_cluster)

    for i, rp in enumerate(roots_unique):
        label = name_map.get(rp, f'R{rp}')

        # UMAP row for this root
        ax_u1 = fig.add_subplot(gs[2 * i, 0])
        ax_u2 = fig.add_subplot(gs[2 * i, 1])
        ax_u3 = fig.add_subplot(gs[2 * i, 2])
        base.draw_rootwise_row(ax_u1, ax_u2, ax_u3,
                               bg_coords_umap, bg_labels_umap, colors, meta_umap,
                               roots, before, after, changes, rp, label, args)
        ax_u1.set_title(f"UMAP · Before · R{rp} ({label})", fontsize=10.4, loc='left', weight='semibold')
        ax_u2.set_title(f"UMAP · After · R{rp} ({label})", fontsize=10.4, loc='left', weight='semibold')
        ax_u3.set_title(f"UMAP · Change · R{rp} ({label})", fontsize=10.4, loc='left', weight='semibold')
        base._sync_row_limits([ax_u1, ax_u2, ax_u3])

        # Spatial row for this root
        ax_s1 = fig.add_subplot(gs[2 * i + 1, 0])
        ax_s2 = fig.add_subplot(gs[2 * i + 1, 1])
        ax_s3 = fig.add_subplot(gs[2 * i + 1, 2])
        base.draw_rootwise_row(ax_s1, ax_s2, ax_s3,
                               bg_coords_initial, bg_labels_initial, colors, meta_initial,
                               roots, before, after, changes, rp, label, spatial_args)
        ax_s1.set_title(f"Original space · Before · R{rp} ({label})", fontsize=10.4, loc='left', weight='semibold')
        ax_s2.set_title(f"Original space · After · R{rp} ({label})", fontsize=10.4, loc='left', weight='semibold')
        ax_s3.set_title(f"Original space · Change · R{rp} ({label})", fontsize=10.4, loc='left', weight='semibold')
        for ax in [ax_s1, ax_s2, ax_s3]:
            ax.set_xlabel('Spatial / initial x', fontsize=8.5)
            ax.set_ylabel('Spatial / initial y', fontsize=8.5)
            if bool(args.spatial_invert_y):
                ax.invert_yaxis()
        base._sync_row_limits([ax_s1, ax_s2, ax_s3])

    handles = [
        Line2D([0], [0], color='#D6DBE3', lw=1.2, label='Other branches / context'),
        Line2D([0], [0], color=base.KEPT, lw=1.4, label='Kept'),
        Line2D([0], [0], color=base.ADDED, lw=1.8, label='Added after refinement'),
        Line2D([0], [0], color=base.REMOVED, lw=1.4, label='Removed after refinement'),
    ]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, 0.987), ncol=4, frameon=False, fontsize=9)
    fig.suptitle(f"{dataset}: root-wise BASE_ONLY candidate to relation-aware MST",
                 y=0.996, fontsize=15.5, weight='semibold')
    fig.text(0.012, 0.012, f"For each root: first row = UMAP, second row = original initial-space / raw spatial-slice. Initial-space source: {initial_source}",
             fontsize=7.4, color=base.TEXT_GREY)
    return fig


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------
def build_current_formal_context(
    project_root: Path,
    final_root: Path,
    dataset: str,
    args: argparse.Namespace,
) -> tuple[None, pd.DataFrame, dict]:
    data_dir = (
        project_root
        / "NicheForest_v7_4_6_all7_reproduction_bundle"
        / "data"
        / dataset
    )
    current = pd.read_csv(data_dir / "cell_cluster_mapping.csv")
    mapping = pd.read_csv(data_dir / "cell_to_metacell.csv").sort_values(
        "cell_index"
    ).reset_index(drop=True)
    nodes = pd.read_csv(data_dir / "biological_node_domains.csv").sort_values(
        "node_id"
    )
    dense = pd.read_csv(
        project_root
        / "data"
        / "raw_cell_dense_embedding_bundle"
        / dataset
        / "raw_cell_dense_coordinates.csv.gz",
        usecols=["spatial_1", "spatial_2", "umap_1", "umap_2"],
    )
    if len(current) != len(mapping) or len(current) != len(dense):
        raise ValueError(f"{dataset}: current cluster/mapping/dense rows differ")
    cluster_names = sorted(
        current["cluster"].astype(str).unique(),
        key=lambda value: int("".join(ch for ch in value if ch.isdigit()) or 10**9),
    )
    cluster_to_int = {name: i for i, name in enumerate(cluster_names)}
    cell_labels = current["cluster"].astype(str).map(cluster_to_int).to_numpy(int)
    node_names = nodes["node_name"].astype(str).tolist()
    name_to_index = {name: i for i, name in enumerate(node_names)}
    meta_index = (
        mapping["metacell_id"].astype(str).map(name_to_index).fillna(-1).to_numpy(int)
    )
    valid = meta_index >= 0
    umap = dense[["umap_1", "umap_2"]].apply(
        pd.to_numeric, errors="coerce"
    ).to_numpy(float)
    spatial = dense[["spatial_1", "spatial_2"]].apply(
        pd.to_numeric, errors="coerce"
    ).to_numpy(float)

    def centroid(coords: np.ndarray) -> np.ndarray:
        frame = pd.DataFrame(
            {
                "meta_index": meta_index[valid],
                "x": coords[valid, 0],
                "y": coords[valid, 1],
            }
        )
        result = (
            frame.groupby("meta_index")[["x", "y"]]
            .mean()
            .reindex(range(len(node_names)))
            .to_numpy(float)
        )
        if not np.isfinite(result).all():
            raise ValueError(f"{dataset}: metacell coordinate centroids incomplete")
        return result

    meta_umap = centroid(umap)
    meta_spatial = centroid(spatial)
    colors = [plt.get_cmap("tab20")(i % 20) for i in range(len(cluster_names))]
    before, before_name = base.load_candidate_before_edges(
        project_root,
        dataset,
        max_root_edges=int(args.before_max_root_edges),
        max_shared_edges=int(args.before_max_shared_edges),
        score_quantile=float(args.before_score_quantile),
    )
    after_dir = base.resolve_run_dir(
        project_root, final_root, args.after_dirname, dataset
    )
    after, after_name = base.load_tree_edges(after_dir)
    after = base.standardize_edges(after)
    after_full = after.copy()
    score_col = "edge_cost" if "edge_cost" in after.columns else None
    display_parts = []
    for _, subset in after.groupby("root_pos", sort=True):
        if score_col is not None:
            subset = subset.sort_values(
                [score_col, "source", "target"],
                ascending=[True, True, True],
                kind="stable",
            )
        else:
            subset = subset.sort_values(["source", "target"], kind="stable")
        display_parts.append(subset.head(48))
    after = pd.concat(display_parts, ignore_index=True) if display_parts else after
    before_dir = Path(before_name.split(" :: ")[0]) if before_name else project_root
    roots = pd.concat(
        [base.load_roots(before_dir, before), base.load_roots(after_dir, after)],
        ignore_index=True,
    )
    if not roots.empty:
        roots = roots.drop_duplicates("root_pos").sort_values("root_pos")
    changes = base.compute_edge_changes(before, after)
    audit = base.audit_table(before, after, changes).assign(dataset=dataset)
    audit["formal_full_mst_edges"] = int(len(after_full))
    audit["displayed_mst_edges"] = int(len(after))
    audit["display_pruning_only"] = True
    context = {
        "bg_coords": umap,
        "bg_labels": cell_labels,
        "colors": colors,
        "meta_umap": meta_umap,
        "bg_coords_umap": umap,
        "bg_labels_umap": cell_labels,
        "meta_umap_dual": meta_umap,
        "bg_coords_initial": spatial,
        "bg_labels_initial": cell_labels,
        "meta_initial": meta_spatial,
        "initial_source": "current raw-cell spatial coordinates",
        "roots": roots,
        "before": before,
        "after": after,
        "changes": changes,
        "before_source": before_name,
        "after_source": after_name,
    }
    return None, audit, context


def main():
    parser = argparse.ArgumentParser(description="Before-vs-after tree refinement visualization with UMAP + original-space views")
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--final-root", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+", required=True)
    parser.add_argument("--before-dirname", default="trees", help="Before-refinement tree folder under final-root")
    parser.add_argument("--after-dirname", default="trees_v6_cmi_e", help="After-refinement tree folder under final-root")
    parser.add_argument("--before-source", default="candidate", choices=["candidate", "run"], help="Use candidate-graph root_R*_tree_edges as Panel A by default, or use --before-dirname run folder.")
    parser.add_argument("--before-max-root-edges", type=int, default=28, help="Max pruned candidate root-specific edges per root for Panel A.")
    parser.add_argument("--before-max-shared-edges", type=int, default=20, help="Max grey candidate context edges for Panel A.")
    parser.add_argument("--before-score-quantile", type=float, default=0.52, help="Visual pruning quantile for candidate-tree edges in Panel A.")
    parser.add_argument("--dense-root", type=Path, default=Path("outputs/raw_cell_dense_embedding_bundle"))
    parser.add_argument("--out-root", type=Path, default=Path("outputs/CB_figure/tree_refinement_before_after_v6_2"))
    parser.add_argument("--cluster-min-clusters", type=int, default=14)
    parser.add_argument("--cluster-max-clusters", type=int, default=35)
    parser.add_argument("--random-state", type=int, default=20260706)
    parser.add_argument("--bg-alpha", type=float, default=0.46)
    parser.add_argument("--bg-size", type=float, default=0.42)
    parser.add_argument("--max-cells-per-cluster", type=int, default=26000)
    parser.add_argument("--spatial-bg-alpha", type=float, default=0.32)
    parser.add_argument("--spatial-bg-size", type=float, default=0.35)
    parser.add_argument("--spatial-max-cells-per-cluster", type=int, default=22000)
    parser.add_argument("--spatial-invert-y", action="store_true")
    parser.add_argument("--dpi", type=int, default=320)
    args = parser.parse_args()

    project_root = args.project_root.resolve()
    final_root = args.final_root.resolve()
    out_root = args.out_root if args.out_root.is_absolute() else project_root / args.out_root
    datasets = base.parse_datasets(args.datasets)

    print("[RUN] tree refinement before-after visualization v6.2", flush=True)
    print(f"[RUN] project_root={project_root}", flush=True)
    print(f"[RUN] final_root={final_root}", flush=True)
    print(f"[RUN] datasets={', '.join(datasets)}", flush=True)

    failures = []
    rows = []
    for dataset in datasets:
        try:
            # Reuse v6.1 data loading / edge processing backbone.
            old_fig, audit, context = build_current_formal_context(
                project_root, final_root, dataset, args
            )
            if old_fig is not None:
                plt.close(old_fig)

            dataset_dir = out_root / dataset
            dataset_dir.mkdir(parents=True, exist_ok=True)

            # 1) Overview dual-space figure
            fig_overview = build_overview_dualspace(dataset, context, audit, args)
            overview_base = dataset_dir / f"{dataset}_tree_refinement_before_after_dualspace_v6_2"
            base.save_fig(fig_overview, overview_base, args.dpi)
            plt.close(fig_overview)

            # 2) Root-wise dual-space contact sheet
            fig_rootsheet = build_rootwise_sheet_dualspace(
                dataset,
                context['bg_coords_umap'], context['bg_labels_umap'], context['meta_umap_dual'],
                context['bg_coords_initial'], context['bg_labels_initial'], context['meta_initial'],
                context['colors'], context['roots'], context['before'], context['after'], context['changes'],
                context['initial_source'], args,
            )
            rootsheet_base = dataset_dir / f"{dataset}_tree_refinement_rootwise_dualspace_v6_2"
            base.save_fig(fig_rootsheet, rootsheet_base, args.dpi)
            plt.close(fig_rootsheet)

            # 3) Per-root individual dual-space figures (reuse v6.1 helper)
            root_dir = dataset_dir / "rootwise_panels"
            root_dir.mkdir(parents=True, exist_ok=True)
            name_map = base.root_name_map(context['roots'])
            root_positions = sorted(set(context['before'].get('root_pos', pd.Series(dtype=int)).tolist()) |
                                    set(context['after'].get('root_pos', pd.Series(dtype=int)).tolist()))
            root_positions = [int(r) for r in root_positions if int(r) >= 0]
            manifest_rows = []
            for rp in root_positions:
                label = name_map.get(rp, f'R{rp}')
                rfig = base.build_single_root_dualspace_figure(
                    dataset, rp, label,
                    context['bg_coords_umap'], context['bg_labels_umap'], context['meta_umap_dual'],
                    context['bg_coords_initial'], context['bg_labels_initial'], context['meta_initial'],
                    context['colors'], context['roots'], context['before'], context['after'], context['changes'],
                    context['initial_source'], args,
                )
                rbase = root_dir / f"{dataset}_root_R{rp}_before_after_dualspace_v6_2"
                base.save_fig(rfig, rbase, args.dpi)
                plt.close(rfig)
                manifest_rows.append({
                    'dataset': dataset,
                    'root_pos': rp,
                    'root_label': label,
                    'png': str(rbase.with_suffix('.png')),
                    'pdf': str(rbase.with_suffix('.pdf')),
                })
            if manifest_rows:
                pd.DataFrame(manifest_rows).to_csv(dataset_dir / 'rootwise_dualspace_panel_manifest_v6_2.csv', index=False, encoding='utf-8-sig')

            audit.to_csv(dataset_dir / 'refinement_audit_v6_2.csv', index=False, encoding='utf-8-sig')
            rows.append({
                'dataset': dataset,
                'overview_png': str(overview_base.with_suffix('.png')),
                'rootwise_png': str(rootsheet_base.with_suffix('.png')),
                'n_roots': len(root_positions),
                'status': 'ok',
            })
            print(f"[DONE] {dataset}: overview={overview_base.with_suffix('.png')} | rootwise={rootsheet_base.with_suffix('.png')} | n_roots={len(root_positions)}", flush=True)
        except Exception as exc:
            failures.append((dataset, type(exc).__name__, str(exc)))
            print(f"[FAIL] {dataset}: {type(exc).__name__}: {exc}", flush=True)

    if rows:
        pd.DataFrame(rows).to_csv(out_root / 'run_manifest_v6_2.csv', index=False, encoding='utf-8-sig')
    if failures:
        print("\n[FAILURES]", flush=True)
        for item in failures:
            print(item, flush=True)
        raise SystemExit(1)

    print("\n[DONE] all requested datasets completed", flush=True)


if __name__ == '__main__':
    main()
