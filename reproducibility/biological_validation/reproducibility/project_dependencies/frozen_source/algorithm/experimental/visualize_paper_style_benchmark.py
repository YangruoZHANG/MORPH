from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PACKAGE = Path(r"D:\桌面\FYP\BASE_CASCAT\method_comparison_code_results_package_20260803")
OURS = Path(r"D:\桌面\NicheForest\outputs\unified_tree_internal_refinement")
OUT = OURS / "paper_style_visuals"


DISPLAY = {
    "adaptive_sequential_causal_potential_msf_tree_internal_refined": "NicheForest-final",
    "adaptive_sequential_causal_potential_msf_tree_internal_refined_degree_segment_branch": "NF-dir diagnostic",
    "adaptive_sequential_causal_potential_msf": "NF-before",
    "V6_progression_gate": "NF-V6",
    "spatial_expr_mst": "Spatial-expr MST",
    "expr_mst": "Expr MST",
    "paga_like": "PAGA-like",
    "slingshot_like": "Slingshot-like",
    "V5_initial_msf": "AMCP-MSF",
}

METHOD_ORDER = [
    "NicheForest-final",
    "NF-dir diagnostic",
    "NF-before",
    "NF-V6",
    "Spatial-expr MST",
    "Expr MST",
    "PAGA-like",
    "Slingshot-like",
    "AMCP-MSF",
]

PALETTE = {
    "NicheForest-final": "#D55E00",
    "NF-dir diagnostic": "#CC79A7",
    "NF-before": "#9A9A9A",
    "NF-V6": "#0072B2",
    "Spatial-expr MST": "#4C78A8",
    "Expr MST": "#72B7B2",
    "PAGA-like": "#8172B2",
    "Slingshot-like": "#B07AA1",
    "AMCP-MSF": "#666666",
}

PANEL_METRICS = [
    ("forest_root_F1", "Root recovery F1"),
    ("forest_pt_SR", "Pseudotime Spearman |rho|"),
    ("forest_branch_ARI", "Branch / milestone ARI"),
    ("forest_dir", "Direction accuracy"),
    ("topology_score", "Topology score"),
    ("composite", "Benchmark composite"),
]


def setup_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 160,
            "savefig.dpi": 320,
            "font.family": "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "axes.labelcolor": "#252525",
            "xtick.color": "#333333",
            "ytick.color": "#333333",
        }
    )


def read_scores() -> pd.DataFrame:
    fixed = pd.read_csv(PACKAGE / "results" / "all_method_scores.csv")
    current = pd.read_csv(PACKAGE / "results" / "current_adaptive_unified_project_results" / "leaderboard_multi.csv")
    final = pd.read_csv(OURS / "final_leaderboard.csv")
    diag = pd.read_csv(OURS / "degree_segment_final_leaderboard.csv")

    fixed["comparison_scope"] = "fixed-root / public-style benchmark"
    current["comparison_scope"] = "method-native before refinement"
    final["comparison_scope"] = "method-native final"
    diag["comparison_scope"] = "method-native diagnostic"

    df = pd.concat([fixed, current, final, diag], ignore_index=True, sort=False)
    df["display"] = df["method"].map(DISPLAY)
    df = df[df["display"].notna()].copy()
    for metric, _ in PANEL_METRICS:
        df[metric] = pd.to_numeric(df[metric], errors="coerce")
    df["display"] = pd.Categorical(df["display"], METHOD_ORDER, ordered=True)
    return df.sort_values("display")


def draw_box_jitter(ax, data: pd.DataFrame, metric: str, title: str, show_labels: bool = False) -> None:
    groups = [data.loc[data["display"].astype(str) == method, metric].dropna().to_numpy(float) for method in METHOD_ORDER]
    positions = np.arange(len(METHOD_ORDER))
    bp = ax.boxplot(
        groups,
        positions=positions,
        widths=0.58,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "#222222", "linewidth": 1.2},
        whiskerprops={"color": "#6C737C", "linewidth": 0.9},
        capprops={"color": "#6C737C", "linewidth": 0.9},
    )
    for patch, method in zip(bp["boxes"], METHOD_ORDER):
        patch.set_facecolor(PALETTE[method])
        patch.set_alpha(0.24 if method != "NicheForest-final" else 0.42)
        patch.set_edgecolor(PALETTE[method])
        patch.set_linewidth(1.2)

    rng = np.random.default_rng(20260803)
    for x, method, vals in zip(positions, METHOD_ORDER, groups):
        if vals.size == 0:
            continue
        jitter = rng.normal(0, 0.055, vals.size)
        size = 46 if method == "NicheForest-final" else 28
        edge = "#1E1E1E" if method == "NicheForest-final" else "white"
        lw = 0.65 if method == "NicheForest-final" else 0.35
        ax.scatter(
            np.full(vals.size, x) + jitter,
            vals,
            s=size,
            c=PALETTE[method],
            edgecolors=edge,
            linewidths=lw,
            alpha=0.92,
            zorder=3,
        )
    ax.set_title(title, fontsize=11)
    ax.set_ylim(-0.03, 1.03)
    ax.grid(axis="y", color="#E5E7EB", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_xticks(positions)
    if show_labels:
        ax.set_xticklabels(METHOD_ORDER, rotation=35, ha="right", fontsize=8)
    else:
        ax.set_xticklabels([])
    if metric == "forest_branch_ARI":
        ax.axhspan(0, 0.20, color="#FFF3C4", alpha=0.35, zorder=0)
        ax.text(0.02, 0.18, "low across methods", transform=ax.transAxes, fontsize=7, color="#7A5A00")


def draw_paired_delta(ax, df: pd.DataFrame, metric: str, title: str) -> None:
    before = df[df["display"].astype(str) == "NF-before"].set_index("dataset")
    final = df[df["display"].astype(str) == "NicheForest-final"].set_index("dataset")
    datasets = sorted(set(before.index) & set(final.index))
    x = [0, 1]
    for ds in datasets:
        y = [before.loc[ds, metric], final.loc[ds, metric]]
        color = "#D55E00" if y[1] >= y[0] else "#7A869A"
        ax.plot(x, y, color=color, alpha=0.62, linewidth=1.4)
        ax.scatter(x, y, color=color, s=32, edgecolors="white", linewidths=0.4, zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels(["before", "final"])
    ax.set_title(title, fontsize=11)
    ax.set_ylim(-0.03, 1.03)
    ax.grid(axis="y", color="#E5E7EB", linewidth=0.8)
    delta = float((final.loc[datasets, metric] - before.loc[datasets, metric]).mean())
    ax.text(0.50, 0.93, f"mean delta = {delta:+.3f}", transform=ax.transAxes, ha="center", fontsize=9, fontweight="bold")


def draw_validation_heatmap(ax, df: pd.DataFrame) -> None:
    final = df[df["display"].astype(str) == "NicheForest-final"].copy().sort_values("dataset")
    metrics = ["forest_root_F1", "forest_pt_SR", "forest_branch_ARI", "forest_dir", "topology_score"]
    labels = ["Root F1", "PT SR", "Branch ARI", "Dir", "Topology"]
    matrix = final[metrics].to_numpy(float)
    im = ax.imshow(matrix, vmin=0, vmax=1, cmap="YlGnBu", aspect="auto")
    ax.set_xticks(np.arange(len(metrics)))
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
    ax.set_yticks(np.arange(len(final)))
    ax.set_yticklabels(final["dataset"], fontsize=8)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            val = matrix[i, j]
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7, color="white" if val > 0.62 else "#1F2933")
    ax.set_title("Final method validation heatmap", fontsize=11)
    return im


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    setup_style()
    df = read_scores()
    df.to_csv(OUT / "paper_style_benchmark_input_scores.csv", index=False, encoding="utf-8-sig")

    fig = plt.figure(figsize=(15.8, 10.4))
    gs = fig.add_gridspec(3, 4, width_ratios=[1, 1, 1, 1.05], height_ratios=[1, 1, 1.08])
    axes = [
        fig.add_subplot(gs[0, 0]),
        fig.add_subplot(gs[0, 1]),
        fig.add_subplot(gs[0, 2]),
        fig.add_subplot(gs[1, 0]),
        fig.add_subplot(gs[1, 1]),
        fig.add_subplot(gs[1, 2]),
    ]
    for ax, (metric, title) in zip(axes, PANEL_METRICS):
        draw_box_jitter(ax, df, metric, title, show_labels=ax in axes[3:])

    ax_delta_pt = fig.add_subplot(gs[0, 3])
    draw_paired_delta(ax_delta_pt, df, "forest_pt_SR", "Paired pseudotime improvement")
    ax_delta_comp = fig.add_subplot(gs[1, 3])
    draw_paired_delta(ax_delta_comp, df, "composite", "Paired composite improvement")
    ax_heat = fig.add_subplot(gs[2, :2])
    im = draw_validation_heatmap(ax_heat, df)
    cbar = fig.colorbar(im, ax=ax_heat, fraction=0.035, pad=0.02)
    cbar.set_label("Score")

    ax_note = fig.add_subplot(gs[2, 2:])
    ax_note.axis("off")
    text = (
        "Interpretation\n"
        "- Final refinement improves root-conditioned pseudotime without changing roots or topology.\n"
        "- Composite gain is driven by pseudotime SR, not by a new artificial overall score.\n"
        "- Branch/milestone ARI remains low across methods and should be reported as a limitation.\n"
        "- Direction diagnostic improves direction but is kept separate from the primary final tree.\n\n"
        "Comparison note\n"
        "PAGA-like and Slingshot-like entries are documented approximations in the package; "
        "fixed-root baselines use supplied roots, so root metrics are contextual rather than "
        "a pure autonomous root-discovery comparison."
    )
    ax_note.text(0.02, 0.98, text, va="top", ha="left", fontsize=10, linespacing=1.45)

    fig.suptitle("Figure 3 draft: structural accuracy, pseudotime and benchmark context", fontsize=16, fontweight="bold", y=0.992)
    fig.text(0.018, 0.925, "A", fontsize=15, fontweight="bold")
    fig.text(0.735, 0.925, "B", fontsize=15, fontweight="bold")
    fig.text(0.018, 0.327, "C", fontsize=15, fontweight="bold")
    fig.text(0.515, 0.327, "D", fontsize=15, fontweight="bold")
    fig.subplots_adjust(left=0.055, right=0.985, top=0.91, bottom=0.10, wspace=0.42, hspace=0.48)
    fig.savefig(OUT / "figure3_structural_benchmark_draft.png", bbox_inches="tight")
    fig.savefig(OUT / "figure3_structural_benchmark_draft.pdf", bbox_inches="tight")
    plt.close(fig)

    summary = (
        df.groupby("display", observed=True)[[metric for metric, _ in PANEL_METRICS]]
        .mean()
        .reindex(METHOD_ORDER)
    )
    summary.to_csv(OUT / "figure3_method_metric_summary.csv", encoding="utf-8-sig")
    print(f"wrote paper-style Figure 3 draft to {OUT}")


if __name__ == "__main__":
    main()
