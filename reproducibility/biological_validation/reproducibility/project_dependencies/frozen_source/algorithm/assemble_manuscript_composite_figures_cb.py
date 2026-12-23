from __future__ import annotations

import base64
import csv
import ast
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import gridspec
from PIL import Image, ImageChops, ImageOps


ROOT = Path(r"D:\桌面\NicheForest")
CB = ROOT / "outputs" / "CB_figure_v7_8_1_FROZEN_trajectory_embedding_connected_rebuild"
FIGS = ROOT / "outputs" / "figures"
BENCH = ROOT / "outputs" / "public_method_unified_benchmark"
OUT = ROOT / "outputs" / "manuscript_composite_figures_cb"


plt.rcParams.update(
    {
        "font.family": "Arial",
        "font.size": 8,
        "axes.titlesize": 8.5,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "figure.dpi": 180,
        "savefig.dpi": 600,
    }
)


def ensure_path(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def trim_image(path: Path, pad: int = 18, bg: int = 255, tol: int = 8) -> Image.Image:
    """Trim mostly white page margins while preserving titles and legends."""
    img = Image.open(ensure_path(path)).convert("RGB")
    bg_img = Image.new("RGB", img.size, (bg, bg, bg))
    diff = ImageChops.difference(img, bg_img)
    arr = np.asarray(diff)
    mask = np.any(arr > tol, axis=2)
    if not mask.any():
        return img
    ys, xs = np.where(mask)
    left, right = max(xs.min() - pad, 0), min(xs.max() + pad, img.width - 1)
    top, bottom = max(ys.min() - pad, 0), min(ys.max() + pad, img.height - 1)
    return img.crop((left, top, right + 1, bottom + 1))


def add_panel_image(ax, path: Path, label: str, title: str | None = None, trim: bool = True):
    img = trim_image(path) if trim else Image.open(ensure_path(path)).convert("RGB")
    ax.imshow(img)
    ax.set_axis_off()
    ax.text(
        0.0,
        1.02,
        label,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=13,
        fontweight="bold",
    )
    if title:
        ax.text(
            0.105,
            1.025,
            title,
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )
    return img


def save_figure(fig, stem: str):
    OUT.mkdir(parents=True, exist_ok=True)
    paths = {}
    for ext in ("png", "pdf", "svg"):
        path = OUT / f"{stem}.{ext}"
        fig.savefig(path, bbox_inches="tight", facecolor="white")
        paths[ext] = path
    plt.close(fig)
    return paths


def save_svg_raster_preview(stem: str):
    """Compatibility SVG with embedded PNG for software that dislikes mpl image SVGs."""
    png = OUT / f"{stem}.png"
    img = Image.open(png)
    encoded = base64.b64encode(png.read_bytes()).decode("ascii")
    svg = OUT / f"{stem}.embedded_raster.svg"
    svg.write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{img.width}" height="{img.height}" '
        f'viewBox="0 0 {img.width} {img.height}">\n'
        f'<image href="data:image/png;base64,{encoded}" width="{img.width}" height="{img.height}"/>\n'
        f"</svg>\n",
        encoding="utf-8",
    )
    return svg


def metric_text(ax, lines, title: str):
    ax.set_axis_off()
    ax.text(0, 1.0, title, ha="left", va="top", fontsize=10, fontweight="bold")
    y = 0.83
    for head, body in lines:
        ax.text(0, y, head, ha="left", va="top", fontsize=8.5, fontweight="bold")
        ax.text(0, y - 0.09, body, ha="left", va="top", fontsize=8, color="#333333")
        y -= 0.22


def fig1_breast_construction():
    cluster = CB / "01_all_datasets_graph_constrained_clusters_auto_k_detailed" / "xenium_breast" / "stages" / "02A_current_formal_clusters_three_panel.png"
    candidate = CB / "02_candidate_graph_publish_style_v15" / "xenium_breast" / "candidate_graph_overview_pruned_root_panels_v15.png"
    soft = CB / "03_soft_assignment_v3_biolabel" / "xenium_breast" / "soft_assignment_overview_v3.png"
    metrics = pd.read_csv(CB / "02_candidate_graph_publish_style_v15" / "xenium_breast" / "candidate_graph_metrics.csv").iloc[0]
    assign_long = pd.read_csv(CB / "03_soft_assignment_v3_biolabel" / "xenium_breast" / "root_primary_assignment_summary_v3.csv")

    fig = plt.figure(figsize=(7.35, 9.2), constrained_layout=False)
    gs = gridspec.GridSpec(3, 2, figure=fig, height_ratios=[1.0, 1.17, 1.03], width_ratios=[1.58, 1.0])
    add_panel_image(fig.add_subplot(gs[0, :]), cluster, "A", "Graph-constrained cluster states")
    add_panel_image(fig.add_subplot(gs[1, :]), candidate, "B", "Candidate graph and spatially anchored roots")
    add_panel_image(fig.add_subplot(gs[2, 0]), soft, "C", "Soft root assignment")

    ax = fig.add_subplot(gs[2, 1])
    assign = (
        assign_long.pivot_table(
            index="root_id",
            columns="multi_root_label",
            values="n_nodes",
            aggfunc="sum",
            fill_value=0,
        )
        .reset_index()
        .sort_values("root_id")
    )
    roots = assign["root_id"].astype(str).to_numpy()
    single = assign.get("single_root", pd.Series(0, index=assign.index)).to_numpy()
    high = assign.get("high_entropy_multi_root", pd.Series(0, index=assign.index)).to_numpy()
    multi = assign.get("multi_root", pd.Series(0, index=assign.index)).to_numpy()
    y = np.arange(len(roots))
    colors = ["#2D8C9D", "#E6A141", "#B95D6B"]
    ax.barh(y, single, color=colors[0], label="single-root")
    ax.barh(y, high, left=single, color=colors[1], label="high-entropy")
    ax.barh(y, multi, left=single + high, color=colors[2], label="multi-root")
    ax.set_yticks(y, roots)
    ax.invert_yaxis()
    ax.set_xlabel("cells")
    ax.set_title("D  Assignment audit", loc="left", fontweight="bold", pad=7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=6.5, loc="lower right")
    ax.text(
        0.02,
        -0.23,
        "Stage-level checks\n"
        f"Candidate graph: {int(metrics['n_candidate_edges']):,} screened -> {int(metrics['n_display_edges']):,} displayed\n"
        f"Median retained similarity: {metrics['median_similarity']:.3f}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8,
        linespacing=1.25,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#F4F6F8", edgecolor="#D7DDE5", linewidth=0.7),
    )
    fig.suptitle("Breast dataset: multiroot construction before tree refinement", y=0.995, fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.982], h_pad=1.0, w_pad=0.55)
    return save_figure(fig, "Figure_1_breast_construction")


def fig2_breast_refinement_direction():
    relation = CB / "04_tree_tree_interaction_v12" / "xenium_breast" / "tree_tree_interaction_event_overview_v12.png"
    refine = CB / "05_tree_refinement_before_after_v6_2" / "xenium_breast" / "xenium_breast_tree_refinement_before_after_dualspace_v6_2.png"
    direction = CB / "06_final_exact_anchor_direction_v3" / "xenium_breast" / "xenium_breast_exact_anchor_direction_overview_v3.png"
    audit_csv = CB / "05_tree_refinement_before_after_v6_2" / "xenium_breast" / "refinement_audit_v6_2.csv"
    dir_json = CB / "06_final_exact_anchor_direction_v3" / "xenium_breast" / "DIRECTION_FIGURE_AUDIT.json"
    audit = pd.read_csv(audit_csv)
    direction_audit = json.loads(dir_json.read_text(encoding="utf-8"))
    direction_formal = direction_audit.get("formal_direction_audit", direction_audit)

    fig = plt.figure(figsize=(7.35, 9.4), constrained_layout=False)
    gs = gridspec.GridSpec(3, 2, figure=fig, height_ratios=[1.0, 1.42, 0.78], width_ratios=[1.04, 1.0])
    add_panel_image(fig.add_subplot(gs[0, :]), relation, "A", "Tree-tree relation events")
    add_panel_image(fig.add_subplot(gs[1, 0]), refine, "B", "Before/after topology refinement")
    add_panel_image(fig.add_subplot(gs[1, 1]), direction, "C", "Exact-anchor direction assignment")

    ax = fig.add_subplot(gs[2, 0])
    x = np.arange(len(audit))
    width = 0.34
    labels = audit["root"].astype(str).to_numpy()
    ax.bar(x - width / 2, audit["before"], width, color="#A7B3C5", label="before")
    ax.bar(x + width / 2, audit["after"], width, color="#2D8C9D", label="after")
    ax.set_xticks(x, labels)
    ax.set_ylabel("display edges")
    ax.set_title("D  Refinement audit", loc="left", fontweight="bold", pad=7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=7)

    ax2 = fig.add_subplot(gs[2, 1])
    inferred = direction_formal["n_edges_direction_inferred"]
    total = direction_formal["n_formal_edges"]
    topology_ok = float(direction_formal.get("all_topologies_unchanged", direction_audit.get("frozen_topology_modified") is False))
    vals = [
        direction_formal["n_components_direction_inferred"] / direction_formal["n_components"],
        inferred / total,
        topology_ok,
    ]
    names = ["anchored\ncomponents", "directed\nformal edges", "topology\nunchanged"]
    ax2.bar(np.arange(3), vals, color=["#2D8C9D", "#E6A141", "#577590"])
    ax2.set_ylim(0, 1.05)
    ax2.set_xticks(np.arange(3), names)
    ax2.set_ylabel("fraction")
    ax2.set_title("E  Direction audit", loc="left", fontweight="bold", pad=7)
    for i, v in enumerate(vals):
        ax2.text(i, v + 0.025, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5)
    ax2.spines[["top", "right"]].set_visible(False)

    fig.suptitle("Breast dataset: relation-aware refinement and direction", y=0.995, fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.982], h_pad=1.05, w_pad=0.65)
    return save_figure(fig, "Figure_2_breast_refinement_direction")


def fig3_breast_biology():
    bio_dir = FIGS / "xenium_breast_pseudotime_skeleton_v2"
    overview = bio_dir / "xenium_breast_pseudotime_skeleton_overview.png"
    roots = [
        bio_dir / "xenium_breast_A_MC0241_pseudotime_skeleton.png",
        bio_dir / "xenium_breast_B_MC1011_pseudotime_skeleton.png",
        bio_dir / "xenium_breast_C_MC2015_pseudotime_skeleton.png",
    ]
    titles = ["Root-specific trajectory I", "Root-specific trajectory II", "Root-specific trajectory III"]

    fig = plt.figure(figsize=(7.35, 7.9), constrained_layout=False)
    gs = gridspec.GridSpec(2, 3, figure=fig, height_ratios=[1.32, 1.0])
    add_panel_image(fig.add_subplot(gs[0, :]), overview, "A", "Breast biological trajectory overview")
    for i, (path, title) in enumerate(zip(roots, titles)):
        add_panel_image(fig.add_subplot(gs[1, i]), path, chr(ord("B") + i), title)
    fig.suptitle("Breast dataset: biological interpretation of multiroot trajectories", y=0.995, fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.982], h_pad=1.0, w_pad=0.5)
    return save_figure(fig, "Figure_3_breast_biological_interpretation")


def fig4_cross_dataset():
    datasets = [
        ("GSE245582", "GSE245582"),
        ("xenium_lung", "Lung"),
        ("xenium_melanoma", "Melanoma"),
        ("xenium_pancreatic", "Pancreas"),
    ]
    paths = [
        FIGS / "truth_first_pseudotime_skeletons_exact_breast_style" / "GSE245582" / "GSE245582_pseudotime_skeleton_overview.png",
        FIGS / "truth_first_pseudotime_skeletons_exact_breast_style" / "xenium_lung" / "xenium_lung_pseudotime_skeleton_overview.png",
        FIGS / "truth_first_pseudotime_skeletons_exact_breast_style" / "xenium_melanoma" / "xenium_melanoma_pseudotime_skeleton_overview.png",
        CB / "06_final_exact_anchor_direction_v3" / "xenium_pancreatic" / "xenium_pancreatic_exact_anchor_direction_overview_v3.png",
    ]
    emb = pd.read_csv(CB / "ALL7_EMBEDDING_SELECTION_SUMMARY.csv")
    emb = emb[emb["dataset"].isin([d[0] for d in datasets])].copy()
    order = {d[0]: i for i, d in enumerate(datasets)}
    emb["_order"] = emb["dataset"].map(order)
    emb = emb.sort_values("_order")

    fig = plt.figure(figsize=(7.35, 5.95), constrained_layout=False)
    gs = gridspec.GridSpec(3, 2, figure=fig, height_ratios=[1, 1, 0.58], hspace=0.48, wspace=0.22)
    for i, (path, (_, title)) in enumerate(zip(paths, datasets)):
        add_panel_image(fig.add_subplot(gs[i // 2, i % 2]), path, chr(ord("A") + i), title)

    ax = fig.add_subplot(gs[2, :])
    names = [name for _, name in datasets]
    x = np.arange(len(names))
    ax.bar(x - 0.18, emb["selected_score"].to_numpy(), 0.36, color="#2D8C9D", label="embedding score")
    edge_continuity = []
    for text in emb["selected_metrics"].astype(str):
        try:
            edge_continuity.append(float(ast.literal_eval(text).get("representative_edge_continuity", np.nan)))
        except (ValueError, SyntaxError):
            edge_continuity.append(np.nan)
    edge_continuity = np.asarray(edge_continuity, dtype=float)
    if np.isfinite(edge_continuity).any():
        ax.bar(x + 0.18, edge_continuity, 0.36, color="#E6A141", label="edge continuity")
    ax.set_xticks(x, names)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("score")
    ax.set_title("E  Dataset-level construction checks", loc="left", fontweight="bold", pad=7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, ncol=2, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.66, 1.14))
    fig.suptitle("Cross-dataset trajectory construction and direction consistency", y=0.995, fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.982])
    return save_figure(fig, "Figure_4_cross_dataset_generalization")


def fig5_public_benchmark():
    """
    Final manuscript benchmark.

    a Mean unified scores
    b Composite scores across datasets
    c Root-topology balance
    """

    agg = pd.read_csv(
        BENCH
        / "public_methods_unified_aggregated_metrics.csv"
    )

    scores = pd.read_csv(
        BENCH
        / "public_methods_unified_scores_paper_metrics.csv"
    )

    method_order = [
        "NicheForest-final",
        "CellRank",
        "PAGA+DPT",
        "AMCP",
    ]

    colors = {
        "NicheForest-final": "#0072B2",
        "CellRank": "#009E73",
        "PAGA+DPT": "#D55E00",
        "AMCP": "#CC79A7",
    }

    metric_cols = [
        (
            "public_composite_mean",
            "Composite",
        ),
        (
            "forest_root_F1_mean",
            "Forest Root F1",
        ),
        (
            "pt_abs_SR_mean",
            "PT |SR|",
        ),
        (
            "branch_ARI_pos_mean",
            "Branch ARI",
        ),
        (
            "direction_mean",
            "Direction",
        ),
        (
            "topology_score_mean",
            "Topology",
        ),
    ]

    agg = (
        agg
        .set_index("method")
        .loc[method_order]
        .reset_index()
    )

    fig = plt.figure(
        figsize=(7.35, 5.25),
        facecolor="white",
    )

    gs = gridspec.GridSpec(
        2,
        2,
        figure=fig,
        height_ratios=[0.88, 1.0],
        width_ratios=[1.42, 1.0],
        left=0.085,
        right=0.975,
        top=0.89,
        bottom=0.09,
        hspace=0.48,
        wspace=0.42,
    )

    # --------------------------------------------------------
    # a Mean unified scores
    # --------------------------------------------------------

    ax = fig.add_subplot(
        gs[0, :]
    )

    heat = agg[
        [
            column
            for column, _
            in metric_cols
        ]
    ].to_numpy()

    im = ax.imshow(
        heat,
        vmin=0,
        vmax=1,
        cmap="YlGnBu",
        aspect="auto",
    )

    ax.set_yticks(
        np.arange(len(method_order)),
        method_order,
    )

    ax.set_xticks(
        np.arange(len(metric_cols)),
        [
            label
            for _, label
            in metric_cols
        ],
    )

    for i in range(
        heat.shape[0]
    ):
        for j in range(
            heat.shape[1]
        ):

            value = heat[i, j]

            ax.text(
                j,
                i,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=7.0,
                color=(
                    "white"
                    if value > 0.55
                    else "#25313B"
                ),
            )

    ax.tick_params(
        length=0,
    )

    for spine in ax.spines.values():
        spine.set_visible(False)

    cbar = fig.colorbar(
        im,
        ax=ax,
        fraction=0.022,
        pad=0.018,
    )

    cbar.set_label(
        "Score"
    )

    ax.set_title(
        "a  Mean unified scores",
        loc="left",
        fontsize=9.0,
        fontweight="bold",
        pad=7,
    )

    # --------------------------------------------------------
    # b Composite scores across datasets
    # --------------------------------------------------------

    ax = fig.add_subplot(
        gs[1, 0]
    )

    tile = (
        scores
        .pivot(
            index="method",
            columns="dataset",
            values="public_composite",
        )
        .loc[method_order]
    )

    vals = tile.to_numpy()

    im2 = ax.imshow(
        vals,
        vmin=0,
        vmax=0.65,
        cmap="viridis",
        aspect="auto",
    )

    ax.set_yticks(
        np.arange(
            len(method_order)
        ),
        method_order,
    )

    ax.set_xticks(
        np.arange(
            tile.shape[1]
        ),
        tile.columns,
        rotation=32,
        ha="right",
    )

    for i in range(
        vals.shape[0]
    ):
        for j in range(
            vals.shape[1]
        ):

            value = vals[i, j]

            ax.text(
                j,
                i,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=6.5,
                color=(
                    "white"
                    if value < 0.18
                    else "#18202A"
                ),
            )

    ax.tick_params(
        length=0,
    )

    for spine in ax.spines.values():
        spine.set_visible(False)

    cbar2 = fig.colorbar(
        im2,
        ax=ax,
        fraction=0.035,
        pad=0.025,
    )

    cbar2.set_label(
        "Composite"
    )

    ax.set_title(
        "b  Composite scores across datasets",
        loc="left",
        fontsize=9.0,
        fontweight="bold",
        pad=7,
    )

    # --------------------------------------------------------
    # c Root-topology balance
    # --------------------------------------------------------

    ax = fig.add_subplot(
        gs[1, 1]
    )

    for method in method_order:

        sub = scores[
            scores["method"] == method
        ]

        ax.scatter(
            sub["forest_root_F1"],
            sub["topology_score"],
            s=34,
            color=colors[method],
            alpha=0.88,
            label=method,
        )

    ax.set_xlim(
        0,
        1.02,
    )

    ax.set_ylim(
        0,
        1.02,
    )

    ax.set_xlabel(
        "Forest Root F1"
    )

    ax.set_ylabel(
        "Topology"
    )

    ax.grid(
        color="#E6EAF0",
        linewidth=0.6,
    )

    ax.spines[
        ["top", "right"]
    ].set_visible(False)

    ax.set_title(
        "c  Root-topology balance",
        loc="left",
        fontsize=9.0,
        fontweight="bold",
        pad=7,
    )

    ax.legend(
        frameon=False,
        fontsize=6.3,
        loc="upper center",
        bbox_to_anchor=(
            0.5,
            -0.21,
        ),
        ncol=2,
    )

    fig.suptitle(
        "Unified benchmark of public trajectory-inference methods",
        fontsize=11.2,
        fontweight="bold",
        y=0.975,
    )

    return save_figure(
        fig,
        "Figure_5_public_method_benchmark_final",
    )


def write_manifest(outputs):
    manifest = OUT / "FIGURE_ASSEMBLY_MANIFEST.csv"
    with manifest.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["figure", "png", "pdf", "svg", "embedded_raster_svg"])
        for fig_name, paths in outputs.items():
            embedded = save_svg_raster_preview(fig_name)
            writer.writerow([fig_name, paths["png"], paths["pdf"], paths["svg"], embedded])
    qa = OUT / "FIGURE_QA_REPORT.md"
    qa.write_text(
        "# Manuscript composite figure QA\n\n"
        "- Exported all requested composites as high-resolution PNG, PDF, and SVG.\n"
        "- Used breast data for construction, relation/refinement/direction, and biological interpretation panels.\n"
        "- Used stage-level labels where source panels already contain internal A/B/C labels, reducing label collisions.\n"
        "- Figure 4 uses four representative datasets for cross-dataset direction and construction consistency.\n"
        "- Figure 5 uses only the unified public-method benchmark panels: NicheForest-final, CellRank, PAGA+DPT, and AMCP.\n",
        encoding="utf-8",
    )


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    outputs = {
        "Figure_1_breast_construction": fig1_breast_construction(),
        "Figure_2_breast_refinement_direction": fig2_breast_refinement_direction(),
        "Figure_3_breast_biological_interpretation": fig3_breast_biology(),
        "Figure_4_cross_dataset_generalization": fig4_cross_dataset(),
        "Figure_5_public_method_benchmark": fig5_public_benchmark(),
    }
    write_manifest(outputs)
    print(f"wrote {len(outputs)} figures to {OUT}")


if __name__ == "__main__":
    main()
