#!/usr/bin/env python3
"""Rebuild the three manuscript figures with the preferred legacy visual grammar.

Only the data layer is updated.  The page proportions, panel hierarchy and plot
types follow the three established manuscript figures.  In particular, CMI-E is
embedded in the cross-trajectory evidence panel and is never presented as a
post-tree construction step.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
import numpy as np
import pandas as pd
from PIL import Image


ROOT_COLORS = {"R0": "#C84555", "R1": "#2F78BD", "R2": "#22945F"}
ROOT_LABELS = {"R0": "R0: C13", "R1": "R1: C00", "R2": "R2: C21"}
INK = "#20252A"
GRAY = "#7F8993"
ORANGE = "#DE7C20"


def local_section_title(fig, axes, label: str, title: str, pad: float = 0.022) -> None:
    """Place a section heading above its own local panel group."""
    boxes = [ax.get_position() for ax in axes]
    x = min(box.x0 for box in boxes)
    y = min(max(box.y1 for box in boxes) + pad, 0.992)
    fig.text(x, y, label, fontsize=8.4, fontweight="bold", ha="left", va="bottom")
    fig.text(x + 0.018, y, title, fontsize=8.4, fontweight="bold", ha="left", va="bottom")


def png_to_tiff(png_path: Path, tiff_path: Path) -> None:
    """Convert the rendered PNG master to a compressed publication TIFF."""
    with Image.open(png_path) as image:
        image.save(tiff_path, format="TIFF", compression="tiff_lzw", dpi=(300, 300))


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def branch_centroid(data: dict, root_id: str, branch_id: str | None = None) -> np.ndarray:
    nodes = data["nodes"]
    keep = nodes.root_id.astype(str).eq(root_id)
    if branch_id and "branch_id" in nodes.columns:
        branch_keep = nodes.branch_id.astype(str).eq(branch_id)
        if (keep & branch_keep).any():
            keep &= branch_keep
    local = nodes.loc[keep].sort_values("membership", ascending=False).drop_duplicates("node_id")
    ids = local.node_id.astype(int).to_numpy()
    if len(ids) == 0:
        raise ValueError(f"No nodes for {root_id}/{branch_id}")
    return np.median(data["umap"][ids], axis=0)


def root_centroid(data: dict, root_id: str) -> np.ndarray:
    nodes = data["nodes"]
    local = nodes[nodes.root_id.astype(str).eq(root_id)].drop_duplicates("node_id")
    ids = local.node_id.astype(int).to_numpy()
    return np.median(data["umap"][ids], axis=0)


def relation_records(workspace: Path) -> pd.DataFrame:
    path = workspace / "outputs/NicheForest_hybrid_relation_rerun_20260816/Figures/SOURCE_DATA_relation_evidence.csv"
    frame = pd.read_csv(path)
    wanted = [
        ("R2", "R0", "QUALIFIED_ASSOCIATION"),
        ("R1", "R2", "SENSITIVITY_ROBUST_CMI_E_EQUIVOCAL"),
        ("R1", "R0", "SENSITIVITY_ROBUST_CMI_E_CONFLICT"),
    ]
    pieces = []
    for source, receiver, status in wanted:
        hit = frame[
            frame.source_root.astype(str).eq(source)
            & frame.receiver_root.astype(str).eq(receiver)
            & frame.hybrid_status.astype(str).eq(status)
        ]
        if hit.empty:
            raise ValueError(f"Missing frozen relation evidence {source}->{receiver}: {status}")
        pieces.append(hit.iloc[[0]])
    return pd.concat(pieces, ignore_index=True)


def status_style(status: str) -> tuple[str, str, str]:
    if status == "QUALIFIED_ASSOCIATION":
        return "#22945F", "-", "qualified association"
    if status == "SENSITIVITY_ROBUST_CMI_E_EQUIVOCAL":
        return ORANGE, "--", "equivocal"
    return GRAY, ":", "CMI-E conflict"


def draw_relation_overview(ax, base, data: dict, evidence: pd.DataFrame) -> None:
    base.draw_display_tree(ax, data, data["umap"], alpha=0.56)
    for i, row in evidence.iterrows():
        source = str(row.source_root)
        receiver = str(row.receiver_root)
        p0 = root_centroid(data, source)
        p1 = branch_centroid(data, receiver, str(row.s065_affected_branch))
        color, linestyle, label = status_style(str(row.hybrid_status))
        arrow = FancyArrowPatch(
            p0, p1, arrowstyle="-|>", mutation_scale=9.5, linewidth=1.55,
            linestyle=linestyle, color=color, alpha=0.94,
            connectionstyle=f"arc3,rad={0.10 * (i - 1):.2f}", zorder=8,
        )
        ax.add_patch(arrow)
        mid = (p0 + p1) / 2
        ax.text(mid[0], mid[1], f"E{i + 1}", fontsize=6.0, fontweight="bold", color=color,
                bbox=dict(boxstyle="square,pad=0.12", facecolor="white", edgecolor=color, linewidth=0.7),
                ha="center", va="center", zorder=9)
    handles = []
    for status in evidence.hybrid_status.astype(str):
        color, linestyle, label = status_style(status)
        handles.append(plt.Line2D([0], [0], color=color, lw=1.5, ls=linestyle, label=label))
    handles += [plt.Line2D([0], [0], color=ROOT_COLORS[r], lw=1.5, label=ROOT_LABELS[r]) for r in ["R0", "R1", "R2"]]
    ax.legend(handles=handles, loc="upper right", frameon=True, fontsize=5.0, ncol=1)


def draw_relation_zoom(ax, base, data: dict, row: pd.Series, index: int) -> None:
    receiver = str(row.receiver_root)
    source = str(row.source_root)
    branch = str(row.s065_affected_branch)
    color, _, label = status_style(str(row.hybrid_status))
    coords = data["umap"]
    local = data["nodes"][
        data["nodes"].root_id.astype(str).eq(receiver)
        & data["nodes"].branch_id.astype(str).eq(branch)
    ].drop_duplicates("node_id")
    if local.empty:
        local = data["nodes"][data["nodes"].root_id.astype(str).eq(receiver)].drop_duplicates("node_id")
    ids = local.node_id.astype(int).to_numpy()
    centre = np.median(coords[ids], axis=0)
    span = np.maximum(np.ptp(coords[ids], axis=0), np.array([0.75, 0.75]))
    ax.scatter(coords[:, 0], coords[:, 1], s=0.55, color="#D9DDE1", alpha=0.18,
               linewidths=0, rasterized=True)
    ax.scatter(coords[ids, 0], coords[ids, 1], s=3.0, color=ROOT_COLORS[receiver],
               alpha=0.36, linewidths=0, rasterized=True)
    edges = data["display_tree"]
    edges = edges[edges.root_id.astype(str).eq(receiver)]
    keep_ids = set(ids.tolist())
    edges = edges[edges.source.astype(int).isin(keep_ids) & edges.target.astype(int).isin(keep_ids)]
    base.edge_collection(ax, coords, edges, ROOT_COLORS[receiver], 0.92, 1.05, zorder=4)
    p0 = centre - np.array([0.25 * span[0], -0.18 * span[1]])
    p1 = centre + np.array([0.28 * span[0], 0.10 * span[1]])
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=8.0,
                                 linewidth=1.35, color=color, zorder=6))
    ax.scatter([p0[0], p1[0]], [p0[1], p1[1]], s=18, color=[ROOT_COLORS[source], ROOT_COLORS[receiver]],
               edgecolor="white", linewidth=0.5, zorder=7)
    trust = float(row.s065_environment_trust)
    adjusted = float(row.s065_environment_adjusted_dependency)
    support = float(row.s065_localized_branch_support_fraction)
    ax.text(0.02, 0.98,
            f"E{index}  {source}->{receiver}\n{label}\nadj. dep.={adjusted:.3g}  trust={trust:.2f}\nbranch support={support:.2f}",
            transform=ax.transAxes, ha="left", va="top", fontsize=5.0,
            bbox=dict(boxstyle="square,pad=0.18", facecolor="white", edgecolor=color, linewidth=0.8))
    ax.set_xlim(centre[0] - 0.68 * span[0], centre[0] + 0.68 * span[0])
    ax.set_ylim(centre[1] - 0.68 * span[1], centre[1] + 0.68 * span[1])
    base.clean(ax)


def make_figure2(workspace: Path, package: Path, output: Path, base) -> Path:
    # The complete paper package keeps compact visualization inputs under
    # ``inputs/visualization``; the legacy Figure 2 renderer expects the
    # original frozen workspace paths.  Both are frozen copies of the same P6
    # result, and the workspace paths retain the raw-cell spatial background.
    data = base.load_data(workspace)
    skeleton, _ = base.representative_skeleton(data)
    data["display_skeleton"] = skeleton
    display_tree, provenance = base.medium_density_tree(data)
    data["display_tree"] = display_tree
    evidence = relation_records(workspace)

    # Match the established 4700 x 3443 page ratio and A/(B+C)/D hierarchy.
    fig = plt.figure(figsize=(15.67, 11.48), dpi=300, facecolor="white")
    outer = fig.add_gridspec(3, 1, height_ratios=[0.27, 0.42, 0.31], hspace=0.31,
                             left=0.018, right=0.987, top=0.972, bottom=0.050)

    row_a = outer[0].subgridspec(1, 3, wspace=0.12)
    axes_a = [fig.add_subplot(row_a[0, i]) for i in range(3)]
    for i, (ax, root) in enumerate(zip(axes_a, ["R0", "R1", "R2"])):
        base.draw_candidate(ax, data, root)
        base.panel_title(ax, chr(97 + i), f"UMAP trajectory ({root})")
    local_section_title(fig, axes_a, "A", "Root-specific candidate trajectories", pad=0.020)

    middle = outer[1].subgridspec(1, 2, width_ratios=[0.48, 0.52], wspace=0.11)
    soft_grid = middle[0].subgridspec(2, 3, hspace=0.26, wspace=0.18)
    axes_b = [fig.add_subplot(soft_grid[i, j]) for i in range(2) for j in range(3)]
    base.draw_soft(axes_b, data)
    local_section_title(fig, axes_b[:3], "B", "Soft root assignment", pad=0.022)

    rel_grid = middle[1].subgridspec(1, 2, width_ratios=[0.72, 0.28], wspace=0.10)
    ax_rel = fig.add_subplot(rel_grid[0, 0])
    draw_relation_overview(ax_rel, base, data, evidence)
    base.panel_title(ax_rel, "a", "Cross-trajectory CMI-E evidence map")
    zoom_grid = rel_grid[0, 1].subgridspec(3, 1, hspace=0.22)
    zoom_axes = [fig.add_subplot(zoom_grid[i, 0]) for i in range(3)]
    for i, (ax, (_, row)) in enumerate(zip(zoom_axes, evidence.iterrows()), start=1):
        draw_relation_zoom(ax, base, data, row, i)
        base.panel_title(ax, chr(97 + i), f"Event-local evidence E{i}")
    local_section_title(fig, [ax_rel, *zoom_axes], "C", "Cross-trajectory relations", pad=0.022)

    row_d = outer[2].subgridspec(1, 4, wspace=0.14)
    axes_d = [fig.add_subplot(row_d[0, i]) for i in range(4)]
    base.background(axes_d[0], data, data["umap"], alpha=0.12)
    for root in ["R0", "R1", "R2"]:
        base.edge_collection(axes_d[0], data["umap"], data["candidate"][root], ROOT_COLORS[root], 0.24, 0.34)
    base.roots_on(axes_d[0], data, data["umap"])
    base.panel_title(axes_d[0], "a", "UMAP candidate trajectories")
    base.draw_display_tree(axes_d[1], data, data["umap"], alpha=0.78)
    base.panel_title(axes_d[1], "b", "UMAP final representative trajectories")
    base.background(axes_d[2], data, data["spatial"], spatial=True, alpha=0.12)
    for root in ["R0", "R1", "R2"]:
        base.edge_collection(axes_d[2], data["spatial"], data["candidate"][root], ROOT_COLORS[root], 0.19, 0.30)
    base.roots_on(axes_d[2], data, data["spatial"])
    base.panel_title(axes_d[2], "c", "Spatial candidate trajectories")
    base.draw_display_tree(axes_d[3], data, data["spatial"], spatial=True, alpha=0.78)
    base.panel_title(axes_d[3], "d", "Spatial final representative trajectories")
    local_section_title(fig, axes_d, "D", "Candidate and final representative trajectories", pad=0.022)

    stem = output / "Figure2_revised_final_compact_current_frozen_legacy_style"
    for suffix in [".png", ".pdf", ".svg"]:
        fig.savefig(stem.with_suffix(suffix), dpi=300 if suffix == ".png" else None,
                    facecolor="white", bbox_inches="tight")
    plt.close(fig)

    evidence.to_csv(output / "SOURCE_DATA_Figure2_hybrid_relation_evidence.csv", index=False)
    display_tree.to_csv(output / "SOURCE_DATA_Figure2_display_T0_edges.csv", index=False)
    provenance.to_csv(output / "SOURCE_DATA_Figure2_display_T0_provenance.csv", index=False)
    return stem.with_suffix(".png")


def run_script(script: Path, package: Path, output: Path, workspace: Path | None = None) -> Path:
    cmd = [sys.executable, str(script), "--package-root", str(package), "--output", str(output)]
    if workspace is not None:
        cmd += ["--workspace-root", str(workspace)]
    completed = subprocess.run(cmd, check=True, capture_output=True, text=True, cwd=str(script.parent))
    lines = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
    if not lines:
        raise RuntimeError(f"No output reported by {script}")
    return Path(lines[-1])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, default=Path.cwd())
    parser.add_argument("--package", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    workspace = args.workspace.resolve()
    package = (args.package or workspace / "outputs/NicheForest_current_frozen_complete_package_20260812").resolve()
    output = (args.output or workspace / "outputs/CB_figure/paper_main_composites_legacy_style_current_frozen").resolve()
    output.mkdir(parents=True, exist_ok=True)

    viz = workspace / "algorithm/visualization"
    common_dir = viz / "gpt_current_frozen"
    sys.path.insert(0, str(common_dir))
    base = load_module(viz / "assemble_figure2_current_results_same_style_v2.py", "legacy_base")
    base.setup_style()

    figure1 = run_script(common_dir / "make_figure1_current_results_legacy_style.py", package, output, workspace)
    synthetic = run_script(common_dir / "make_synthetic_multiroot_validation_current.py", package, output)
    figure2 = make_figure2(workspace, package, output, base)

    aliases = {
        "Figure1_revised_vertical_trajectory_construction_and_benchmark.png": figure1,
        "Figure2_revised_final_compact.png": figure2,
        "Figure_synthetic_multiroot_validation_final.png": synthetic,
    }
    for name, source in aliases.items():
        alias_stem = (output / name).with_suffix("")
        for suffix in [".png", ".pdf", ".svg", ".tiff"]:
            source_export = source.with_suffix(suffix)
            if source_export.exists() and source_export.stat().st_size > 0:
                shutil.copy2(source_export, alias_stem.with_suffix(suffix))

    manifest = {
        "visual_contract": "preferred legacy manuscript grammar; current frozen inputs",
        "figure1": str(figure1),
        "figure2": str(figure2),
        "synthetic": str(synthetic),
        "clustering_reused": True,
        "clustering_reuse_reason": "k=64 clustering is unchanged",
        "breast_formal_relation_calls": 0,
        "breast_tfinal_equals_t0": True,
        "cmie_position": "embedded within cross-trajectory relation evidence panel",
    }
    (output / "FIGURE_BUILD_MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
