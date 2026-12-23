#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
NicheForest manuscript display-stage comparison (v2).

This figure intentionally compares the two DISPLAY stages used elsewhere in the
manuscript:

BEFORE = the exact root-specific candidate trajectories shown in Figure 2A
         (top displayed root-supported candidate edges per root, using the same
         candidate renderer and frozen coordinates).

AFTER  = the previously accepted frozen-A0 connected representative trajectories
         from tree_refinement_before_after_v7_8_1_connected_embedding.py
         (context['after']; same max_terminals=4 display rule as the prior D panel).

Important scientific scope
--------------------------
This is a display-stage comparison, not an edge-by-edge formal pruning audit.
The candidate panel and the final representative panel use different display
selection rules.  Therefore titles use "candidate trajectories" and
"final representative trajectories", not "all candidate edges" / "all A0 MST
edges" or a literal edge-subset claim.
"""

from __future__ import annotations

import argparse
import importlib.util
import py_compile
import shutil
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


def load_module(path: Path, name: str):
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def edge_key(a: int, b: int) -> tuple[int, int]:
    a, b = int(a), int(b)
    return (a, b) if a <= b else (b, a)


def edge_keys(frame: pd.DataFrame) -> set[tuple[int, int]]:
    if frame is None or frame.empty:
        return set()
    return {
        edge_key(a, b)
        for a, b in zip(frame["source_index"], frame["target_index"])
    }


def decompose_by_root(frames: dict[int, pd.DataFrame]) -> tuple[set[tuple[int, int]], dict[int, pd.DataFrame]]:
    counter: Counter[tuple[int, int]] = Counter()
    for frame in frames.values():
        for key in edge_keys(frame):
            counter[key] += 1
    shared = {key for key, n in counter.items() if n >= 2}
    unique: dict[int, pd.DataFrame] = {}
    for rp, frame in frames.items():
        if frame.empty:
            unique[rp] = frame.copy()
            continue
        keep = [edge_key(a, b) not in shared for a, b in zip(frame["source_index"], frame["target_index"])]
        unique[rp] = frame.loc[np.asarray(keep, dtype=bool)].copy()
    return shared, unique


def draw_frame(ax, coords: np.ndarray, frame: pd.DataFrame, color: str, lw: float, alpha: float, zorder: int):
    if frame is None or frame.empty:
        return
    for row in frame.itertuples(index=False):
        i, j = int(row.source_index), int(row.target_index)
        if i < 0 or j < 0 or i >= len(coords) or j >= len(coords):
            continue
        xy = coords[[i, j]]
        if not np.isfinite(xy).all():
            continue
        ax.plot(
            xy[:, 0], xy[:, 1],
            color=color, lw=lw, alpha=alpha,
            solid_capstyle="round", zorder=zorder,
        )


def draw_shared(ax, coords: np.ndarray, frames: dict[int, pd.DataFrame], shared_keys: set[tuple[int, int]], color: str, lw: float, alpha: float, zorder: int):
    seen: set[tuple[int, int]] = set()
    for frame in frames.values():
        for row in frame.itertuples(index=False):
            key = edge_key(row.source_index, row.target_index)
            if key not in shared_keys or key in seen:
                continue
            seen.add(key)
            one = pd.DataFrame([row._asdict()])
            draw_frame(ax, coords, one, color=color, lw=lw, alpha=alpha, zorder=zorder)


def draw_root_decomposition(ax, coords, frames, cand_mod, *, shared_lw, root_lw, shared_alpha, root_alpha):
    shared, unique = decompose_by_root(frames)
    draw_shared(ax, coords, frames, shared, "#7B858E", shared_lw, shared_alpha, 6)
    for rp, frame in sorted(unique.items()):
        draw_frame(
            ax, coords, frame,
            color=cand_mod.root_color(int(rp)),
            lw=root_lw, alpha=root_alpha, zorder=7,
        )


def prepare_accepted_coordinates(project_root: Path, dataset: str, cand_mod):
    method, dim = cand_mod.selection_from_top_configs(project_root, dataset, "umap")
    data, coords2d, coord_label = cand_mod.load_dataset(
        root=project_root,
        dataset=dataset,
        random_state=20260704,
        max_background_points=70000,
        max_raw_spatial_points=75000,
        max_raw_embed_points=65000,
        method=method,
        dim=int(dim),
    )

    try:
        cluster_data, formal_cluster_names = cand_mod.load_current_formal_cluster_projection(
            project_root, dataset, data.meta_names, data.xy
        )
        data.cluster_data = cluster_data
        data.cluster_colors = cand_mod._approved_cluster_palette_v15(len(formal_cluster_names))
        print(f"[CLUSTER] loaded current formal clusters unchanged (k={len(formal_cluster_names)})", flush=True)
    except Exception as exc:
        print(f"[WARN] current formal cluster projection unavailable: {exc}", flush=True)
        data.cluster_data = None

    projection = cand_mod._dense_projection_for_clusters_v6(project_root, dataset, data, coords2d)
    meta_umap = np.asarray(projection["meta_coords"], dtype=float)
    spatial = (
        np.asarray(data.cluster_data["meta_xy"], dtype=float)
        if getattr(data, "cluster_data", None) is not None
        else np.asarray(data.xy, dtype=float)
    )
    colors = cand_mod._cluster_colors_v6(data)
    projection_label = str(projection.get("label", coord_label))
    return data, projection, meta_umap, spatial, colors, projection_label


def build_candidate_display(project_root: Path, dataset: str, cand_mod, data, n_per_root: int = 48):
    """Reproduce the candidate trajectories displayed in the accepted A panel."""
    run_dir = cand_mod.run_dir_path(project_root, dataset)
    supported_path = run_dir / "root_supported_candidate_edges.csv"
    if not supported_path.is_file():
        legacy_dir = cand_mod.legacy_candidate_dir(project_root, dataset)
        alt = legacy_dir / "root_supported_candidate_edges.csv" if legacy_dir is not None else None
        if alt is None or not alt.is_file():
            raise FileNotFoundError(supported_path)
        supported_path = alt

    supported = pd.read_csv(supported_path)
    supported = cand_mod._coerce_edge_indices_to_metacells(
        supported, data.meta_names, label=f"{dataset} root_supported_candidate_edges"
    )
    supported["root_pos"] = pd.to_numeric(supported["root_pos"], errors="raise").astype(int)
    supported["s_global"] = pd.to_numeric(supported.get("s_global", 1.0), errors="coerce").fillna(0.0)
    supported["d_global"] = pd.to_numeric(supported.get("d_global", 1.0), errors="coerce").fillna(1.0)

    before_by_root: dict[int, pd.DataFrame] = {}
    for rp in sorted(int(x) for x in data.root_node_names.keys()):
        frame = (
            supported[supported["root_pos"] == rp]
            .sort_values(["s_global", "source_index", "target_index"], ascending=[False, True, True], kind="stable")
            .head(int(n_per_root))
            .copy()
        )
        before_by_root[rp] = frame.reset_index(drop=True)

    print(
        "[BEFORE] accepted A-panel candidate display rows by root: "
        + ", ".join(f"R{rp}={len(df)}" for rp, df in sorted(before_by_root.items())),
        flush=True,
    )
    return before_by_root, supported_path


def build_previous_final_display(project_root: Path, final_root: Path, dataset: str, ref_mod):
    """Reuse the exact previous D-after connected representative display selection."""
    after_dir = ref_mod.base.resolve_run_dir(project_root, final_root, "trees_v6_cmi_e", dataset)
    candidate_path = after_dir / "root_supported_candidate_edges.csv"
    if not candidate_path.is_file():
        raise FileNotFoundError(candidate_path)
    candidate_std = ref_mod.base.standardize_edges(pd.read_csv(candidate_path))
    roots = ref_mod.base.load_roots(after_dir, candidate_std)

    _, after_nodeids, display_roots, audit = ref_mod.build_connected_display(
        project_root, final_root, dataset, roots, max_terminals=4
    )
    print(
        "[AFTER] previous accepted connected-display rows by root: "
        + ", ".join(
            f"R{int(rp)}={len(g)}"
            for rp, g in after_nodeids.groupby("root_pos", sort=True)
        ),
        flush=True,
    )
    return after_nodeids.reset_index(drop=True), display_roots, audit


def convert_nodeid_edges_to_candidate_indices(
    frame: pd.DataFrame,
    project_root: Path,
    dataset: str,
    data,
) -> pd.DataFrame:
    """Map formal node_id endpoints to the candidate renderer's metacell array indices."""
    u_path = project_root / "outputs" / "v7_8_1_frozen_formal_tree_inputs" / dataset / "U_BY_NODE.csv"
    u = pd.read_csv(u_path)
    name_to_idx = {str(name): i for i, name in enumerate(data.meta_names)}
    nodeid_to_idx = {
        int(row.node_id): name_to_idx[str(row.node_name)]
        for row in u.itertuples(index=False)
        if str(row.node_name) in name_to_idx
    }

    out = frame.copy()
    # ref_mod display frames use source/target formal node IDs.
    src_col = "source" if "source" in out.columns else "source_index"
    tgt_col = "target" if "target" in out.columns else "target_index"
    out["source_index"] = pd.to_numeric(out[src_col], errors="coerce").map(nodeid_to_idx)
    out["target_index"] = pd.to_numeric(out[tgt_col], errors="coerce").map(nodeid_to_idx)
    valid = out["source_index"].notna() & out["target_index"].notna()
    out = out.loc[valid].copy()
    out["source_index"] = out["source_index"].astype(int)
    out["target_index"] = out["target_index"].astype(int)
    out["root_pos"] = pd.to_numeric(out["root_pos"], errors="raise").astype(int)
    return out.reset_index(drop=True)


def split_by_root(frame: pd.DataFrame) -> dict[int, pd.DataFrame]:
    return {
        int(rp): part.copy().reset_index(drop=True)
        for rp, part in frame.groupby("root_pos", sort=True)
    }


def draw_background_umap(ax, cand_mod, projection, meta_umap, data, colors):
    cand_mod._draw_embedding_point_background_v15(
        ax, projection, colors, max_per_cluster=9000, point_size=0.10, alpha=0.10
    )
    if getattr(data, "cluster_data", None) is not None:
        cand_mod._draw_metacell_clusters_v6(
            ax, meta_umap, data.cluster_data, colors,
            scale=0.18, alpha=0.025, outline="#F7F8FA", zorder=4,
        )


def draw_background_spatial(ax, cand_mod, data):
    cand_mod._draw_approved_spatial_clusters_v6(
        ax, data, show_labels=False, show_centroids=False, subdued=True
    )


def set_umap_limits(ax, cand_mod, projection):
    bg = np.asarray(projection["coords"], dtype=float)
    xlim, ylim = cand_mod.embedding_limits(bg)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("auto")


def make_figure(
    project_root: Path,
    dataset: str,
    cand_mod,
    data,
    projection,
    meta_umap,
    spatial,
    colors,
    projection_label: str,
    before_by_root: dict[int, pd.DataFrame],
    after_by_root: dict[int, pd.DataFrame],
    display_roots: pd.DataFrame,
    audit: pd.DataFrame,
    outdir: Path,
    dpi: int,
):
    cand_mod.set_style()
    fig, axes = plt.subplots(1, 4, figsize=(20.5, 4.75), facecolor="white")
    plt.subplots_adjust(left=0.035, right=0.995, bottom=0.12, top=0.875, wspace=0.18)

    titles = [
        "a  UMAP candidate trajectories",
        "b  UMAP final representative trajectories",
        "c  Spatial candidate trajectories",
        "d  Spatial final representative trajectories",
    ]

    # Before = exact displayed candidate trajectories from A.
    draw_background_umap(axes[0], cand_mod, projection, meta_umap, data, colors)
    draw_root_decomposition(
        axes[0], meta_umap, before_by_root, cand_mod,
        shared_lw=0.90, root_lw=1.30, shared_alpha=0.62, root_alpha=0.88,
    )
    cand_mod.draw_root_stars(axes[0], data, meta_umap, focus_root_pos=None, show_other_roots=False)
    set_umap_limits(axes[0], cand_mod, projection)

    # After = exactly the prior connected representative display selection.
    draw_background_umap(axes[1], cand_mod, projection, meta_umap, data, colors)
    draw_root_decomposition(
        axes[1], meta_umap, after_by_root, cand_mod,
        shared_lw=1.10, root_lw=1.55, shared_alpha=0.72, root_alpha=0.92,
    )
    cand_mod.draw_root_stars(axes[1], data, meta_umap, focus_root_pos=None, show_other_roots=False)
    set_umap_limits(axes[1], cand_mod, projection)

    draw_background_spatial(axes[2], cand_mod, data)
    draw_root_decomposition(
        axes[2], spatial, before_by_root, cand_mod,
        shared_lw=0.90, root_lw=1.30, shared_alpha=0.62, root_alpha=0.88,
    )
    cand_mod.draw_root_stars(axes[2], data, spatial, focus_root_pos=None, show_other_roots=False)

    draw_background_spatial(axes[3], cand_mod, data)
    draw_root_decomposition(
        axes[3], spatial, after_by_root, cand_mod,
        shared_lw=1.10, root_lw=1.55, shared_alpha=0.72, root_alpha=0.92,
    )
    cand_mod.draw_root_stars(axes[3], data, spatial, focus_root_pos=None, show_other_roots=False)

    for i, ax in enumerate(axes):
        ax.set_title(titles[i], loc="left", fontsize=10.5, fontweight="semibold", pad=7)
        ax.tick_params(labelsize=7.2)

    axes[0].set_xlabel(f"{projection_label} 1", fontsize=8.2)
    axes[0].set_ylabel(f"{projection_label} 2", fontsize=8.2)
    axes[1].set_xlabel(f"{projection_label} 1", fontsize=8.2)
    axes[1].set_ylabel(f"{projection_label} 2", fontsize=8.2)
    axes[2].set_xlabel("Spatial / initial x", fontsize=8.2)
    axes[2].set_ylabel("Spatial / initial y", fontsize=8.2)
    axes[3].set_xlabel("Spatial / initial x", fontsize=8.2)
    axes[3].set_ylabel("Spatial / initial y", fontsize=8.2)

    root_id_map = {
        int(row.root_pos): str(row.root_id)
        for row in display_roots.itertuples(index=False)
    }
    handles = [Line2D([0], [0], color="#7B858E", lw=2.0, label="Shared / overlap context")]
    for rp in sorted(set(before_by_root) | set(after_by_root)):
        label = f"R{rp}: {root_id_map.get(rp, '')}".rstrip(": ")
        handles.append(Line2D([0], [0], color=cand_mod.root_color(rp), lw=2.4, label=label))
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.985),
        ncol=len(handles),
        frameon=False,
        fontsize=7.8,
        handlelength=2.3,
        columnspacing=1.5,
    )

    # Short, non-interpretive audit line: counts of the two DISPLAY selections.
    before_rows = int(sum(len(x) for x in before_by_root.values()))
    after_rows = int(sum(len(x) for x in after_by_root.values()))
    fig.text(
        0.5, 0.925,
        f"Displayed candidate edges: {before_rows}; final connected representative edges: {after_rows}",
        ha="center", va="center", fontsize=7.1, color="#5A6066",
    )

    outdir.mkdir(parents=True, exist_ok=True)
    stem = outdir / f"{dataset}_candidate_vs_previous_final_representative_ABCD"
    png = stem.with_suffix(".png")
    pdf = stem.with_suffix(".pdf")
    fig.savefig(png, dpi=dpi, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    audit_out = audit.copy()
    audit_out["candidate_display_edges_total"] = before_rows
    audit_out["comparison_scope"] = "display-stage comparison; not literal edge-subset pruning audit"
    audit_path = outdir / f"{dataset}_candidate_vs_previous_final_display_audit.csv"
    audit_out.to_csv(audit_path, index=False, encoding="utf-8-sig")

    print("[DONE]", png, flush=True)
    print("[DONE]", pdf, flush=True)
    print("[AUDIT]", audit_path, flush=True)
    return png


def patch_main_assembler(assembler: Path, generated_png: Path):
    assembler = assembler.resolve()
    if not assembler.is_file():
        raise FileNotFoundError(assembler)
    text = assembler.read_text(encoding="utf-8")
    marker = "def build_refinement_first_row():"
    start = text.find(marker)
    if start < 0:
        raise RuntimeError("Cannot find build_refinement_first_row() in main assembler")
    end = text.find("\ndef ", start + len(marker))
    if end < 0:
        end = len(text)

    backup = assembler.with_name(assembler.stem + "_backup_before_candidate_vs_previous_final_D.py")
    if not backup.exists():
        shutil.copy2(assembler, backup)
        print("[BACKUP]", backup, flush=True)

    literal = str(generated_png.resolve()).replace("\\", "\\\\")
    replacement = f'''def build_refinement_first_row():\n    """Use candidate trajectories vs the previously accepted final representative trajectories."""\n    path = Path(r"{literal}")\n    if not path.is_file():\n        raise FileNotFoundError(path)\n    return trim_white(open_rgb(path), pad=3)\n'''
    text = text[:start] + replacement + text[end:]
    assembler.write_text(text, encoding="utf-8")
    py_compile.compile(str(assembler), doraise=True)
    print("[PATCHED] main assembler D -> candidate vs previous final representative display", flush=True)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--project-root", type=Path, required=True)
    p.add_argument("--dataset", default="xenium_breast")
    p.add_argument("--candidate-script", type=Path, required=True)
    p.add_argument("--refinement-script", type=Path, required=True)
    p.add_argument(
        "--final-root",
        type=Path,
        default=Path("outputs/v7_8_1_frozen_visualization_adapter_final_embedding"),
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=Path("outputs/CB_figure/paper_main_composites_revised/candidate_vs_previous_final"),
    )
    p.add_argument("--candidate-edges-per-root", type=int, default=48)
    p.add_argument("--dpi", type=int, default=300)
    p.add_argument("--patch-main-assembler", type=Path, default=None)
    return p.parse_args()


def main():
    args = parse_args()
    project_root = args.project_root.resolve()
    final_root = args.final_root if args.final_root.is_absolute() else project_root / args.final_root
    outdir = args.out_dir if args.out_dir.is_absolute() else project_root / args.out_dir

    cand_mod = load_module(args.candidate_script, "nf_candidate_renderer_stage_compare")
    ref_mod = load_module(args.refinement_script, "nf_previous_refinement_stage_compare")

    data, projection, meta_umap, spatial, colors, projection_label = prepare_accepted_coordinates(
        project_root, args.dataset, cand_mod
    )
    before_by_root, supported_path = build_candidate_display(
        project_root, args.dataset, cand_mod, data, args.candidate_edges_per_root
    )
    after_nodeids, display_roots, audit = build_previous_final_display(
        project_root, final_root.resolve(), args.dataset, ref_mod
    )
    after_idx = convert_nodeid_edges_to_candidate_indices(
        after_nodeids, project_root, args.dataset, data
    )
    after_by_root = split_by_root(after_idx)

    print("[SOURCE BEFORE]", supported_path, flush=True)
    print("[SOURCE AFTER] previous connected representative display from frozen A0", flush=True)
    print("[NOTE] This is a display-stage comparison, not a literal edge-subset pruning audit.", flush=True)

    png = make_figure(
        project_root, args.dataset, cand_mod,
        data, projection, meta_umap, spatial, colors, projection_label,
        before_by_root, after_by_root, display_roots, audit,
        outdir, args.dpi,
    )

    if args.patch_main_assembler is not None:
        patch_main_assembler(args.patch_main_assembler, png)


if __name__ == "__main__":
    main()
