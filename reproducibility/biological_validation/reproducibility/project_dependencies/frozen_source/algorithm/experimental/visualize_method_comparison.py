from __future__ import annotations

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PACKAGE = Path(r"D:\桌面\FYP\BASE_CASCAT\method_comparison_code_results_package_20260803")
OURS = Path(r"D:\桌面\NicheForest\outputs\unified_tree_internal_refinement")
OUT = OURS / "method_comparison_visuals"


METRICS = [
    ("composite", "Composite"),
    ("forest_root_F1", "Root F1"),
    ("forest_pt_SR", "Pseudotime SR"),
    ("forest_branch_ARI", "Branch ARI"),
    ("forest_dir", "Direction"),
    ("topology_score", "Topology"),
]


DISPLAY = {
    "adaptive_sequential_causal_potential_msf_tree_internal_refined": "NicheForest-final",
    "adaptive_sequential_causal_potential_msf_tree_internal_refined_degree_segment_branch": "NicheForest-dir diagnostic",
    "adaptive_sequential_causal_potential_msf": "NicheForest-before",
    "V5_initial_msf": "AMCP-MSF (V5)",
    "V6_progression_gate": "NicheForest V6",
    "V7_density_gate_proxy": "V7 density gate",
    "V7_5_hybrid_gate_proxy": "V7.5 hybrid gate",
    "spatial_expr_mst": "Spatial-expression MST",
    "expr_mst": "Expression MST",
    "paga_like": "PAGA-like",
    "slingshot_like": "Slingshot-like",
}


PALETTE = {
    "NicheForest-final": "#D55E00",
    "NicheForest-dir diagnostic": "#CC79A7",
    "NicheForest-before PT refinement": "#E69F00",
    "AMCP-MSF (V5)": "#8C8C8C",
    "NicheForest V6": "#0072B2",
    "V7 density gate": "#56B4E9",
    "V7.5 hybrid gate": "#009E73",
    "Spatial-expression MST": "#4C78A8",
    "Expression MST": "#72B7B2",
    "PAGA-like": "#8172B2",
    "Slingshot-like": "#B07AA1",
}


PRIMARY_ORDER = [
    "NicheForest-final",
    "NicheForest-before",
    "NicheForest-dir diagnostic",
    "NicheForest V6",
    "Spatial-expression MST",
    "Expression MST",
    "PAGA-like",
    "Slingshot-like",
    "AMCP-MSF (V5)",
]


def read_scores() -> pd.DataFrame:
    fixed = pd.read_csv(PACKAGE / "results" / "all_method_scores.csv")
    current = pd.read_csv(PACKAGE / "results" / "current_adaptive_unified_project_results" / "leaderboard_multi.csv")
    final = pd.read_csv(OURS / "final_leaderboard.csv")
    diag = pd.read_csv(OURS / "degree_segment_final_leaderboard.csv")

    fixed["benchmark_scope"] = "fixed-root comparison"
    current["benchmark_scope"] = "method-native current"
    final["benchmark_scope"] = "method-native final"
    diag["benchmark_scope"] = "method-native diagnostic"
    df = pd.concat([fixed, current, final, diag], ignore_index=True, sort=False)
    for metric, _ in METRICS:
        df[metric] = pd.to_numeric(df[metric], errors="coerce")
    df["display"] = df["method"].map(DISPLAY).fillna(df["method"])
    df["is_exact"] = df.get("implementation_exact", pd.Series(index=df.index, dtype=object)).fillna("method-native")
    return df


def aggregate(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for display, group in df.groupby("display"):
        row = {"display": display, "n": int(group["dataset"].nunique())}
        row["method"] = str(group["method"].iloc[0])
        row["benchmark_scope"] = str(group["benchmark_scope"].iloc[0])
        for metric, _ in METRICS:
            row[metric] = float(group[metric].mean())
            row[f"{metric}_sem"] = float(group[metric].std(ddof=1) / math.sqrt(len(group))) if len(group) > 1 else 0.0
        rows.append(row)
    out = pd.DataFrame(rows)
    out["display"] = pd.Categorical(out["display"], categories=PRIMARY_ORDER, ordered=True)
    out = out.dropna(subset=["display"]).sort_values("display").reset_index(drop=True)
    return out


def setup_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 160,
            "savefig.dpi": 320,
            "font.family": "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "axes.labelcolor": "#2A2A2A",
            "text.color": "#1F1F1F",
            "xtick.color": "#333333",
            "ytick.color": "#333333",
        }
    )


def radar(ax, data: pd.DataFrame, methods: list[str], title: str) -> None:
    labels = [label for _, label in METRICS]
    angles = np.linspace(0, 2 * np.pi, len(METRICS), endpoint=False).tolist()
    angles += angles[:1]
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.25, 0.50, 0.75, 1.00])
    ax.set_yticklabels(["0.25", "0.50", "0.75", "1.00"], fontsize=7, color="#777777")
    ax.grid(color="#D6D9DE", linewidth=0.8)
    for method in methods:
        row = data[data["display"].astype(str) == method].iloc[0]
        values = [float(row[metric]) for metric, _ in METRICS]
        values += values[:1]
        color = PALETTE.get(method, "#333333")
        lw = 2.6 if method == "NicheForest-final" else 1.7
        alpha = 0.20 if method == "NicheForest-final" else 0.08
        ax.plot(angles, values, color=color, linewidth=lw, label=method)
        ax.fill(angles, values, color=color, alpha=alpha)
    ax.set_title(title, pad=18, fontsize=12)


def bar_panel(ax, data: pd.DataFrame, metric: str, label: str, highlight: str = "NicheForest-final") -> None:
    plot = data.sort_values(metric, ascending=True)
    y = np.arange(len(plot))
    colors = [PALETTE.get(str(x), "#999999") for x in plot["display"].astype(str)]
    bars = ax.barh(y, plot[metric], color=colors, alpha=0.92, height=0.72)
    ax.set_yticks(y)
    ax.set_yticklabels(plot["display"].astype(str), fontsize=8)
    ax.set_xlim(0, max(1.0, float(plot[metric].max()) * 1.08))
    ax.set_title(label, fontsize=11)
    ax.grid(axis="x", color="#E4E6EB", linewidth=0.8)
    ax.set_axisbelow(True)
    for bar, name, value in zip(bars, plot["display"].astype(str), plot[metric]):
        weight = "bold" if name == highlight else "normal"
        ax.text(
            min(float(value) + 0.012, ax.get_xlim()[1] * 0.98),
            bar.get_y() + bar.get_height() / 2,
            f"{value:.3f}",
            va="center",
            ha="left",
            fontsize=7.5,
            fontweight=weight,
            color="#222222",
        )


def heatmap(ax, data: pd.DataFrame) -> None:
    plot = data.copy()
    plot["rank_key"] = plot["composite"]
    plot = plot.sort_values("rank_key", ascending=False)
    matrix = plot[[m for m, _ in METRICS]].to_numpy(float)
    im = ax.imshow(matrix, aspect="auto", cmap="YlGnBu", vmin=0, vmax=1)
    ax.set_xticks(np.arange(len(METRICS)))
    ax.set_xticklabels([label for _, label in METRICS], rotation=35, ha="right", fontsize=8)
    ax.set_yticks(np.arange(len(plot)))
    ax.set_yticklabels(plot["display"].astype(str), fontsize=8)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            val = matrix[i, j]
            color = "white" if val > 0.62 else "#1D2733"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7, color=color)
    ax.set_title("Metric heatmap (mean over 7 datasets)", fontsize=12, fontweight="bold")
    return im


def improvement_table(data: pd.DataFrame) -> pd.DataFrame:
    final = data[data["display"].astype(str) == "NicheForest-final"].iloc[0]
    before = data[data["display"].astype(str) == "NicheForest-before"].iloc[0]
    rows = []
    for metric, label in METRICS:
        rows.append(
            {
                "metric": label,
                "before": before[metric],
                "final": final[metric],
                "delta": final[metric] - before[metric],
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    setup_style()
    df = read_scores()
    agg = aggregate(df)
    agg.to_csv(OUT / "method_comparison_aggregated_metrics.csv", index=False, encoding="utf-8-sig")
    improvement_table(agg).to_csv(OUT / "nicheforest_final_improvement_vs_before.csv", index=False, encoding="utf-8-sig")

    radar_methods = [
        "NicheForest-final",
        "NicheForest-before",
        "Spatial-expression MST",
        "PAGA-like",
        "Slingshot-like",
    ]
    fig = plt.figure(figsize=(14.4, 8.8))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.1, 1.0, 1.0], height_ratios=[1.0, 1.0])
    ax_radar = fig.add_subplot(gs[:, 0], projection="polar")
    radar(ax_radar, agg, radar_methods, "NicheForest-final vs public-style baselines")
    ax_comp = fig.add_subplot(gs[0, 1])
    bar_panel(ax_comp, agg, "composite", "Overall composite")
    ax_pt = fig.add_subplot(gs[0, 2])
    bar_panel(ax_pt, agg, "forest_pt_SR", "Root-conditioned pseudotime")
    ax_root = fig.add_subplot(gs[1, 1])
    bar_panel(ax_root, agg, "forest_root_F1", "Multi-root recovery")
    ax_dir = fig.add_subplot(gs[1, 2])
    bar_panel(ax_dir, agg, "forest_dir", "Direction")
    handles, labels = ax_radar.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower left", bbox_to_anchor=(0.055, 0.055), ncol=1, frameon=False, fontsize=8.5)
    fig.suptitle("Benchmark profile: final NicheForest refinement", fontsize=16, fontweight="bold", y=0.975)
    fig.text(
        0.56,
        0.035,
        "PAGA-like and Slingshot-like are documented approximations in the comparison package; fixed-root baselines use supplied roots.",
        ha="center",
        fontsize=8,
        color="#555555",
    )
    fig.subplots_adjust(left=0.07, right=0.98, top=0.90, bottom=0.14, wspace=0.78, hspace=0.35)
    fig.savefig(OUT / "nicheforest_method_comparison_radar_bars.png", bbox_inches="tight")
    fig.savefig(OUT / "nicheforest_method_comparison_radar_bars.pdf", bbox_inches="tight")
    plt.close(fig)

    fig2, ax = plt.subplots(figsize=(10.8, 6.2), constrained_layout=True)
    im = heatmap(ax, agg)
    cbar = fig2.colorbar(im, ax=ax, fraction=0.026, pad=0.02)
    cbar.set_label("Score", rotation=90)
    fig2.savefig(OUT / "nicheforest_method_metric_heatmap.png", bbox_inches="tight")
    fig2.savefig(OUT / "nicheforest_method_metric_heatmap.pdf", bbox_inches="tight")
    plt.close(fig2)

    imp = improvement_table(agg)
    fig3, ax = plt.subplots(figsize=(8.0, 4.6), constrained_layout=True)
    pos = np.arange(len(imp))
    colors = ["#D55E00" if x > 0 else "#7A869A" for x in imp["delta"]]
    ax.bar(pos, imp["delta"], color=colors, width=0.68)
    ax.axhline(0, color="#2F3337", linewidth=0.9)
    ymax = max(0.16, float(imp["delta"].max()) + 0.035)
    ymin = min(-0.025, float(imp["delta"].min()) - 0.025)
    ax.set_ylim(ymin, ymax)
    ax.set_xticks(pos)
    ax.set_xticklabels(imp["metric"], rotation=25, ha="right")
    ax.set_ylabel("Final - before refinement")
    ax.set_title("Where the final refinement improves", fontsize=13, fontweight="bold", pad=16)
    ax.grid(axis="y", color="#E4E6EB", linewidth=0.8)
    for x, y in zip(pos, imp["delta"]):
        ax.text(x, y + (0.008 if y >= 0 else -0.012), f"{y:+.3f}", ha="center", va="bottom" if y >= 0 else "top", fontsize=9)
    fig3.savefig(OUT / "nicheforest_final_delta.png", bbox_inches="tight")
    fig3.savefig(OUT / "nicheforest_final_delta.pdf", bbox_inches="tight")
    plt.close(fig3)

    lines = [
        "# NicheForest Method Comparison Visual Summary",
        "",
        "## Main message",
        "",
        "- The final refinement primarily improves root-conditioned pseudotime.",
        "- Composite increases from the current adaptive method to the final refined method.",
        "- Root recovery is preserved.",
        "- Branch ARI and direction remain the main limitations; the direction diagnostic variant improves direction but is not the primary final tree.",
        "",
        "## Key files",
        "",
        "- `nicheforest_method_comparison_radar_bars.png`",
        "- `nicheforest_method_metric_heatmap.png`",
        "- `nicheforest_final_delta.png`",
        "- `method_comparison_aggregated_metrics.csv`",
        "- `nicheforest_final_improvement_vs_before.csv`",
        "",
        "## Caution",
        "",
        "The public-style PAGA-like and Slingshot-like baselines in the package are documented approximations, and the fixed-root baselines use supplied roots. Use the figures as benchmark context, not as a claim of exact package-level reproduction for those tools.",
    ]
    (OUT / "VISUAL_COMPARISON_README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote visual comparison outputs to {OUT}")


if __name__ == "__main__":
    main()
