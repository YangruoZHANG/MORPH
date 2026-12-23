from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import seaborn as sns


ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "outputs" / "unified_tree_internal_refinement"
OUT = BASE / "paper_style_visuals" / "metric_microfigures"
COMP = BASE / "method_comparison_visuals" / "method_comparison_aggregated_metrics.csv"
BENCH = BASE / "paper_style_visuals" / "paper_style_benchmark_input_scores.csv"
DELTA = BASE / "final_vs_original_summary.csv"
TRADE = BASE / "branch_dir_tradeoff_summary.csv"
REL = ROOT / "outputs" / "v7_8_1_no_response_label_sensitivity_audit"
REL_FROZEN = ROOT / "outputs" / "v7_8_1_exact_mapping_generic_relation_layer_FROZEN"
TREE79 = ROOT / "outputs" / "v7_9_0_relation_refined_tree_candidate"


MAIN_METRICS = [
    "composite",
    "forest_root_F1",
    "forest_pt_SR",
    "forest_branch_ARI",
    "forest_dir",
    "topology_score",
]
MAIN_LABELS = {
    "composite": "Composite",
    "forest_root_F1": "Root F1",
    "forest_pt_SR": "Pseudotime SR",
    "forest_branch_ARI": "Branch ARI",
    "forest_dir": "Direction",
    "topology_score": "Topology",
}
EXTENDED_METRICS = [
    "composite",
    "forest_root_F1",
    "forest_pt_SR",
    "forest_branch_ARI",
    "forest_dir",
    "topology_score",
    "cor_kendall",
    "cor_spearman",
    "branch_ARI",
    "branch_NMI",
    "branch_F1",
    "branch_recovery",
    "branch_relevance",
    "direction_accuracy",
    "root_earliness",
    "root_f1",
    "root_count_err",
    "cell_origin_ari",
    "cell_origin_ami",
    "origin_recall_pure",
    "k_pred_trees",
    "n_matched",
]
DISPLAY_ORDER = [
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
METHOD_ABBREV = {
    "NicheForest-final": "NF-final",
    "NicheForest-before": "NF-before",
    "NicheForest-dir diagnostic": "NF-dir diag",
    "NicheForest V6": "NF-V6",
    "Spatial-expression MST": "Spatial MST",
    "Expression MST": "Expr MST",
    "PAGA-like": "PAGA-like",
    "Slingshot-like": "Slingshot-like",
    "AMCP-MSF (V5)": "AMCP-MSF",
}
COL = {
    "final": "#0072B2",
    "before": "#8C8C8C",
    "signal": "#D55E00",
    "green": "#009E73",
    "purple": "#8172B2",
    "pink": "#CC79A7",
    "warn": "#E69F00",
    "line": "#2D333A",
    "light": "#F4F6F8",
    "grid": "#E6E9EF",
}


def setup_style() -> None:
    sns.set_style("white")
    mpl.rcParams.update(
        {
            "figure.dpi": 170,
            "savefig.dpi": 450,
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "axes.titleweight": "bold",
            "axes.labelcolor": "#252525",
            "xtick.color": "#333333",
            "ytick.color": "#333333",
            "legend.frameon": False,
        }
    )


def numeric(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    for col in cols:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def boolish(s: pd.Series) -> pd.Series:
    return s.astype(str).str.lower().isin(["true", "1", "yes", "y"])


def relation_key(df: pd.DataFrame) -> pd.Series:
    return (
        df["dataset"].astype(str)
        + "|"
        + df["relation_type"].astype(str)
        + "|"
        + df["source_root"].astype(str)
        + "|"
        + df["receiver_root"].astype(str)
    )


def clean_dataset(s: pd.Series) -> pd.Series:
    return s.astype(str).str.replace("sim_", "", regex=False).str.replace("xenium_", "x_", regex=False)


def save(fig: plt.Figure, stem: str, title: str, source: str, records: list[dict]) -> None:
    path = OUT / stem
    fig.savefig(path.with_suffix(".png"), bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(path.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)
    records.append({"figure": stem, "title": title, "source": Path(source).name})


def load_tables() -> dict[str, pd.DataFrame]:
    comp = numeric(pd.read_csv(COMP), MAIN_METRICS + [f"{m}_sem" for m in MAIN_METRICS])
    bench = numeric(pd.read_csv(BENCH), EXTENDED_METRICS + ["n_cells", "root_count_err"])
    bench_name_map = {
        "NF-before": "NicheForest-before",
        "NF-dir diagnostic": "NicheForest-dir diagnostic",
        "NF-V6": "NicheForest V6",
        "Spatial-expr MST": "Spatial-expression MST",
        "Expr MST": "Expression MST",
        "AMCP-MSF": "AMCP-MSF (V5)",
    }
    bench["display"] = bench["display"].replace(bench_name_map)
    bench["display_short"] = bench["display"].map(METHOD_ABBREV).fillna(bench["display"])
    bench["dataset_short"] = clean_dataset(bench["dataset"])
    delta = numeric(pd.read_csv(DELTA), ["original", "final_refined", "delta"])
    trade = numeric(pd.read_csv(TRADE), ["composite", "forest_root_F1", "forest_pt_SR", "forest_branch_ARI", "forest_dir", "branch_ARI", "direction_accuracy", "topology_score"])
    mode = numeric(
        pd.read_csv(REL / "RELATION_LABEL_MODE_COMPARISON.csv"),
        ["family_q", "weighted_relation_score", "heldout_delta_rmse", "source_permutation_p", "spatial_permutation_p", "conditional_empirical_p"],
    )
    edges = numeric(
        pd.read_csv(REL / "PAPER_CORRECTED_RELATION_EDGES.csv"),
        ["qvalue", "weighted_relation_score", "raw_relation_score", "heldout_delta_rmse", "source_permutation_p", "spatial_permutation_p", "conditional_empirical_p"],
    )
    robust = pd.read_csv(REL / "PAPER_ROBUST_RELATION_KEYS.csv")
    pri = numeric(
        pd.read_csv(REL / "PAPER_CORRECTED_OPERATIONAL_BRANCH_PRIORS.csv"),
        ["weighted_relation_score", "transition_probability_before", "transition_probability_after", "terminal_fate_L1_change", "branch_score_before", "branch_score_after", "program_score_mean", "program_score_sd", "n_receiver_nodes", "n_receiver_A0_edges", "n_oriented_transition_edges", "n_branchpoint_edges", "n_terminal_nodes"],
    )
    frozen = numeric(
        pd.read_csv(REL_FROZEN / "FINAL_OPERATIONAL_BRANCH_PRIORS.csv"),
        ["weighted_relation_score", "transition_probability_change", "terminal_fate_L1_change", "affected_cells"],
    )
    sens = numeric(pd.read_csv(TREE79 / "LAMBDA_SENSITIVITY_BY_ROOT.csv"), ["lambda", "added_edges", "removed_edges", "edge_jaccard", "edge_change_fraction", "relation_objective_gain"])
    stress = numeric(pd.read_csv(TREE79 / "STRESS_LAMBDA_NULL_SUMMARY.csv"), ["lambda", "added_edges", "removed_edges", "edge_jaccard", "edge_change_fraction", "relation_objective_gain", "null_percentile"])
    final_topo = numeric(pd.read_csv(TREE79 / "A0_TO_RELATION_REFINED_TOPOLOGY_CHANGES.csv"), ["lambda", "edge_jaccard", "edge_change_fraction", "relation_objective_gain", "pseudotime_spearman_vs_A0", "null_relation_objective_gain_percentile"])
    return {
        "comp": comp,
        "bench": bench,
        "delta": delta,
        "trade": trade,
        "mode": mode,
        "edges": edges,
        "robust": robust,
        "pri": pri,
        "frozen": frozen,
        "sens": sens,
        "stress": stress,
        "final_topo": final_topo,
    }


def plot_main_radar(comp: pd.DataFrame, records: list[dict]) -> None:
    keep = ["NicheForest-final", "NicheForest-before", "NicheForest V6", "PAGA-like", "Slingshot-like"]
    df = comp[comp["display"].isin(keep)].set_index("display").loc[keep]
    labels = [MAIN_LABELS[m] for m in MAIN_METRICS]
    angles = np.linspace(0, 2 * np.pi, len(MAIN_METRICS), endpoint=False).tolist()
    angles += angles[:1]
    fig, ax = plt.subplots(figsize=(3.4, 3.4), subplot_kw={"polar": True})
    colors = [COL["final"], COL["before"], COL["green"], COL["purple"], COL["pink"]]
    for display, color in zip(keep, colors):
        vals = df.loc[display, MAIN_METRICS].to_numpy(float).tolist()
        vals += vals[:1]
        lw = 2.0 if display == "NicheForest-final" else 1.1
        alpha = 0.16 if display == "NicheForest-final" else 0.05
        ax.plot(angles, vals, color=color, lw=lw, label=METHOD_ABBREV.get(display, display))
        ax.fill(angles, vals, color=color, alpha=alpha)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=6.4)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.25, 0.50, 0.75, 1.00])
    ax.set_yticklabels(["0.25", "0.50", "0.75", "1.00"], fontsize=6)
    ax.set_title("Main metric radar", pad=10)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=2, fontsize=6)
    save(fig, "01_main_metric_radar_top_methods", "Main metric radar", str(COMP), records)


def plot_method_heatmap(comp: pd.DataFrame, records: list[dict]) -> None:
    df = comp.set_index("display").loc[[m for m in DISPLAY_ORDER if m in set(comp["display"])]]
    mat = df[MAIN_METRICS]
    fig, ax = plt.subplots(figsize=(4.6, 3.1))
    sns.heatmap(
        mat,
        ax=ax,
        cmap="YlGnBu",
        vmin=0,
        vmax=1,
        annot=True,
        fmt=".2f",
        annot_kws={"fontsize": 5.8},
        cbar_kws={"label": "score", "shrink": 0.72},
        linewidths=0.5,
        linecolor="white",
    )
    ax.set_title("Method x metric heatmap")
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_xticklabels([MAIN_LABELS[m] for m in MAIN_METRICS], rotation=35, ha="right")
    ax.set_yticklabels([METHOD_ABBREV.get(x.get_text(), x.get_text()) for x in ax.get_yticklabels()], rotation=0)
    save(fig, "02_method_metric_heatmap", "Method metric heatmap", str(COMP), records)


def plot_composite_rank(comp: pd.DataFrame, records: list[dict]) -> None:
    df = comp.sort_values("composite", ascending=True)
    colors = [COL["final"] if x == "NicheForest-final" else "#B8C0CA" for x in df["display"]]
    fig, ax = plt.subplots(figsize=(3.3, 2.8))
    ax.hlines(np.arange(len(df)), 0, df["composite"], color="#D0D5DA", lw=1.2)
    ax.scatter(df["composite"], np.arange(len(df)), s=42, color=colors, edgecolors="#1F2933", lw=0.4)
    ax.set_yticks(np.arange(len(df)))
    ax.set_yticklabels([METHOD_ABBREV.get(x, x) for x in df["display"]])
    ax.set_xlabel("Composite score")
    ax.set_title("Composite ranking")
    ax.set_xlim(0.52, max(0.74, df["composite"].max() + 0.03))
    ax.grid(axis="x", color=COL["grid"], lw=0.7)
    save(fig, "03_composite_rank_lollipop", "Composite rank lollipop", str(COMP), records)


def plot_metric_violin(bench: pd.DataFrame, records: list[dict]) -> None:
    keep = ["NicheForest-final", "NicheForest-before", "NicheForest V6", "Spatial-expression MST", "PAGA-like", "Slingshot-like"]
    metrics = ["composite", "forest_pt_SR", "forest_branch_ARI", "forest_dir", "topology_score"]
    df = bench[bench["display"].isin(keep)].melt(id_vars=["display", "display_short"], value_vars=metrics, var_name="metric", value_name="score")
    df["metric"] = df["metric"].map(MAIN_LABELS)
    palette = {METHOD_ABBREV[k]: ("#0072B2" if k == "NicheForest-final" else "#C8CDD3") for k in keep}
    fig, axes = plt.subplots(1, len(metrics), figsize=(7.1, 1.85), sharey=True)
    for ax, metric in zip(axes, [MAIN_LABELS[m] for m in metrics]):
        sub = df[df["metric"].eq(metric)]
        sns.violinplot(data=sub, x="display_short", y="score", inner=None, cut=0, linewidth=0.45, palette=palette, ax=ax)
        sns.stripplot(data=sub, x="display_short", y="score", size=1.7, color=COL["line"], alpha=0.45, ax=ax)
        ax.set_title(metric, fontsize=7)
        ax.set_xlabel("")
        ax.set_ylabel("Score" if ax is axes[0] else "")
        ax.tick_params(axis="x", rotation=70, labelsize=5.2)
        ax.grid(axis="y", color=COL["grid"], lw=0.5)
    axes[0].set_ylim(0, 1)
    fig.suptitle("Dataset score distributions", y=1.08, fontsize=8.5, fontweight="bold")
    save(fig, "04_dataset_metric_violin_selected_methods", "Dataset metric violin", str(BENCH), records)


def paired_delta(bench: pd.DataFrame, metric: str, stem: str, title: str, records: list[dict]) -> None:
    df = bench[bench["display"].isin(["NicheForest-before", "NicheForest-final"])].pivot(index="dataset_short", columns="display", values=metric).dropna()
    df = df.sort_values("NicheForest-final")
    label_y = df["NicheForest-final"].to_numpy(float).copy()
    min_sep = 0.030
    for i in range(1, len(label_y)):
        if label_y[i] - label_y[i - 1] < min_sep:
            label_y[i] = label_y[i - 1] + min_sep
    if len(label_y) and label_y[-1] > 0.98:
        label_y -= label_y[-1] - 0.98
    fig, ax = plt.subplots(figsize=(2.9, 3.1))
    for i, (ds, row) in enumerate(df.iterrows()):
        color = COL["green"] if row["NicheForest-final"] >= row["NicheForest-before"] else "#C23B22"
        ax.plot([0, 1], [row["NicheForest-before"], row["NicheForest-final"]], color=color, lw=1.2, alpha=0.85)
        ax.scatter([0, 1], [row["NicheForest-before"], row["NicheForest-final"]], color=[COL["before"], COL["final"]], s=24, zorder=3)
        ax.plot([1.01, 1.07], [row["NicheForest-final"], label_y[i]], color="#B7BDC5", lw=0.5)
        ax.text(1.08, label_y[i], ds, va="center", fontsize=5.4)
    ax.set_xlim(-0.15, 1.55)
    ax.set_ylim(0, 1)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Before", "Final"])
    ax.set_ylabel(MAIN_LABELS.get(metric, metric))
    ax.set_title(title)
    ax.grid(axis="y", color=COL["grid"], lw=0.7)
    save(fig, stem, title, str(BENCH), records)


def plot_delta_lollipop(delta: pd.DataFrame, records: list[dict]) -> None:
    df = delta.copy()
    df["label"] = df["metric"].map(MAIN_LABELS).fillna(df["metric"])
    df = df.sort_values("delta")
    colors = [COL["green"] if x > 0 else "#B8C0CA" for x in df["delta"]]
    fig, ax = plt.subplots(figsize=(3.2, 2.8))
    ax.axvline(0, color=COL["line"], lw=0.8)
    ax.hlines(np.arange(len(df)), 0, df["delta"], color="#D0D5DA", lw=1.2)
    ax.scatter(df["delta"], np.arange(len(df)), s=46, color=colors, edgecolors="#1F2933", lw=0.4)
    ax.set_yticks(np.arange(len(df)))
    ax.set_yticklabels(df["label"])
    ax.set_xlabel("Final - before")
    ax.set_title("Final-method gain by metric")
    ax.grid(axis="x", color=COL["grid"], lw=0.7)
    save(fig, "07_final_vs_before_delta_lollipop", "Final versus before deltas", str(DELTA), records)


def plot_final_dataset_tile(bench: pd.DataFrame, records: list[dict]) -> None:
    df = bench[bench["display"].eq("NicheForest-final")].set_index("dataset_short")
    mat = df[MAIN_METRICS].rename(columns=MAIN_LABELS)
    fig, ax = plt.subplots(figsize=(4.0, 2.9))
    sns.heatmap(mat, cmap="YlGnBu", vmin=0, vmax=1, annot=True, fmt=".2f", annot_kws={"fontsize": 5.8}, linewidths=0.5, linecolor="white", cbar_kws={"shrink": 0.75}, ax=ax)
    ax.set_title("Final method by dataset")
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.tick_params(axis="x", rotation=35)
    save(fig, "08_final_dataset_main_metric_tile", "Final dataset metric tile", str(BENCH), records)


def plot_extended_metric_heatmap(bench: pd.DataFrame, records: list[dict]) -> None:
    df = bench[bench["display"].eq("NicheForest-final")].set_index("dataset_short")
    metrics = [m for m in EXTENDED_METRICS if m in df.columns]
    mat = df[metrics].T
    z = mat.copy()
    for idx in z.index:
        vals = z.loc[idx].astype(float)
        rng = vals.max() - vals.min()
        z.loc[idx] = 0.5 if rng == 0 else (vals - vals.min()) / rng
    fig, ax = plt.subplots(figsize=(4.1, 4.3))
    sns.heatmap(z, cmap="viridis", vmin=0, vmax=1, linewidths=0.25, linecolor="white", cbar_kws={"label": "row-scaled value", "shrink": 0.62}, ax=ax)
    ax.set_title("Extended metric atlas")
    ax.set_xlabel("Dataset")
    ax.set_ylabel("Metric")
    ax.tick_params(axis="x", rotation=35)
    ax.tick_params(axis="y", labelsize=5.8)
    save(fig, "09_final_extended_metric_atlas_heatmap", "Final extended metric atlas", str(BENCH), records)
    mat.to_csv(OUT / "source_09_final_extended_metric_atlas_raw.csv")


def plot_metric_correlation(bench: pd.DataFrame, records: list[dict]) -> None:
    df = bench[bench["display"].eq("NicheForest-final")]
    metrics = [m for m in EXTENDED_METRICS if m in df.columns and df[m].notna().sum() >= 4]
    corr = df[metrics].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(4.3, 4.0))
    sns.heatmap(corr, cmap="vlag", vmin=-1, vmax=1, center=0, linewidths=0.2, linecolor="white", cbar_kws={"label": "Spearman rho", "shrink": 0.68}, ax=ax)
    ax.set_title("Metric correlation map")
    ax.tick_params(axis="x", labelsize=5.5, rotation=65)
    ax.tick_params(axis="y", labelsize=5.5)
    save(fig, "10_metric_correlation_heatmap_final", "Metric correlation heatmap", str(BENCH), records)


def plot_branch_dir_tradeoff(trade: pd.DataFrame, records: list[dict]) -> None:
    df = trade.copy()
    names = df["method"].str.replace("adaptive_sequential_causal_potential_msf_", "", regex=False).str.replace("tree_internal_refined", "final", regex=False)
    fig, ax = plt.subplots(figsize=(3.5, 3.0))
    sc = ax.scatter(df["forest_branch_ARI"], df["forest_dir"], s=80 + 240 * df["topology_score"], c=df["composite"], cmap="YlGnBu", edgecolors="#1F2933", lw=0.5)
    for x, y, lab in zip(df["forest_branch_ARI"], df["forest_dir"], names):
        ax.text(x + 0.002, y + 0.006, lab[:18], fontsize=5.7)
    ax.set_xlabel("Forest branch ARI")
    ax.set_ylabel("Forest direction")
    ax.set_title("Branch-direction tradeoff")
    ax.grid(color=COL["grid"], lw=0.7)
    cbar = fig.colorbar(sc, ax=ax, fraction=0.045, pad=0.02)
    cbar.set_label("Composite")
    save(fig, "11_branch_direction_tradeoff_bubble", "Branch direction tradeoff", str(TRADE), records)


def plot_orientation_heatmap(trade: pd.DataFrame, records: list[dict]) -> None:
    df = trade.copy()
    df["short"] = df["method"].str.replace("adaptive_sequential_causal_potential_msf_", "", regex=False).str.replace("tree_internal_refined_", "", regex=False).str.replace("tree_internal_refined", "final", regex=False)
    metrics = ["forest_branch_ARI", "forest_dir", "topology_score", "composite"]
    mat = df.set_index("short")[metrics].rename(columns=MAIN_LABELS)
    fig, ax = plt.subplots(figsize=(4.0, 2.7))
    sns.heatmap(mat, cmap="YlGnBu", vmin=0, vmax=1, annot=True, fmt=".2f", annot_kws={"fontsize": 5.8}, linewidths=0.5, linecolor="white", cbar_kws={"shrink": 0.7}, ax=ax)
    ax.set_title("Branch/direction ablation heatmap")
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.tick_params(axis="x", rotation=35)
    ax.tick_params(axis="y", labelsize=5.8)
    save(fig, "12_branch_direction_ablation_heatmap", "Branch direction ablation heatmap", str(TRADE), records)


def plot_relation_upset(mode: pd.DataFrame, records: list[dict]) -> None:
    modes = ["as_run_firstargmax", "corrected_primary_support", "reversed_firstargmax"]
    labels = ["as-run", "corrected", "reversed"]
    sets = {}
    for m in modes:
        sub = mode[mode["mode"].eq(m) & boolish(mode["candidate_selected"])]
        sets[m] = set(relation_key(sub))
    combos = []
    masks = [(1, 1, 1), (1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (1, 0, 1), (0, 1, 1)]
    for mask in masks:
        current = set.intersection(*(sets[m] for m, keep in zip(modes, mask) if keep))
        for m, keep in zip(modes, mask):
            if not keep:
                current -= sets[m]
        if len(current) > 0:
            combos.append((mask, len(current)))
    fig, ax = plt.subplots(figsize=(3.3, 2.8))
    x = np.arange(len(combos))
    ax.bar(x, [c for _, c in combos], color=COL["signal"], width=0.65)
    dot_y = [-0.55, -1.00, -1.45]
    for row, lab in enumerate(labels):
        ax.text(-0.65, dot_y[row], lab, ha="right", va="center", fontsize=6.4)
    for i, (mask, count) in enumerate(combos):
        for row, keep in enumerate(mask):
            ax.scatter(i, dot_y[row], s=30, color=COL["line"] if keep else "#D0D5DA")
        ys = [dot_y[r] for r, keep in enumerate(mask) if keep]
        if len(ys) > 1:
            ax.plot([i, i], [min(ys), max(ys)], color=COL["line"], lw=0.8)
        ax.text(i, count + 0.15, str(count), ha="center", fontsize=7, fontweight="bold")
    ax.set_ylim(-1.65, max(c for _, c in combos) + 1.0)
    ax.set_xticks([])
    ax.set_ylabel("Relation keys")
    ax.set_title("Relation label-mode overlap")
    ax.grid(axis="y", color=COL["grid"], lw=0.7)
    save(fig, "13_relation_label_mode_upset", "Relation mode UpSet-like plot", str(REL / "RELATION_LABEL_MODE_COMPARISON.csv"), records)


def merge_relation_evidence(mode: pd.DataFrame, edges: pd.DataFrame, robust: pd.DataFrame) -> pd.DataFrame:
    held = mode[mode["mode"].eq("corrected_primary_support")].copy()
    held["key"] = relation_key(held)
    edges = edges.copy()
    edges["key"] = relation_key(edges)
    robust = robust.copy()
    robust["key"] = relation_key(robust)
    ev = edges.merge(
        held[["key", "heldout_delta_rmse", "source_permutation_p", "spatial_permutation_p", "conditional_empirical_p"]],
        on="key",
        how="left",
        suffixes=("", "_held"),
    ).merge(robust[["key", "exploratory_program_stable", "exploratory_programs_across_modes"]], on="key", how="left")
    ev["label"] = clean_dataset(ev["dataset"]) + "\n" + ev["source_root"].astype(str) + "->" + ev["receiver_root"].astype(str)
    ev["neglog_q"] = -np.log10(ev["qvalue"].clip(lower=1e-12))
    return ev


def plot_relation_bubble(mode: pd.DataFrame, edges: pd.DataFrame, robust: pd.DataFrame, records: list[dict]) -> None:
    ev = merge_relation_evidence(mode, edges, robust).sort_values(["dataset", "source_root", "receiver_root"]).reset_index(drop=True)
    metrics = [
        ("weighted_relation_score", "score"),
        ("neglog_q", "-log10q"),
        ("heldout_delta_rmse", "heldout\nRMSE"),
        ("source_permutation_p", "source p"),
        ("spatial_permutation_p", "spatial p"),
        ("conditional_empirical_p", "network p"),
    ]
    fig, ax = plt.subplots(figsize=(4.0, 2.7))
    for yi, row in ev.iterrows():
        for xi, (m, _) in enumerate(metrics):
            val = row.get(m, np.nan)
            if not np.isfinite(val):
                ax.scatter(xi, yi, s=20, facecolors="none", edgecolors="#B7BDC5", lw=0.8)
                continue
            if m.endswith("_p"):
                color_val = -np.log10(max(val, 1e-12))
                size = 35 + 145 * min(color_val / 2.5, 1)
            elif m == "heldout_delta_rmse":
                color_val = max(0, -val) * 25
                size = 35 + 145 * min(abs(val) / 0.04, 1)
            else:
                color_val = val * 4
                size = 35 + 145 * min(abs(val), 1)
            ax.scatter(xi, yi, s=size, c=[color_val], cmap="YlOrRd", vmin=0, vmax=4, edgecolors="#1F2933", lw=0.35)
    ax.set_xticks(range(len(metrics)))
    ax.set_xticklabels([x[1] for x in metrics], rotation=30, ha="right")
    ax.set_yticks(range(len(ev)))
    ax.set_yticklabels(ev["label"])
    ax.set_ylim(len(ev) - 0.5, -0.5)
    ax.set_title("Relation evidence bubble matrix")
    ax.grid(color=COL["grid"], lw=0.6)
    save(fig, "14_relation_evidence_bubble_matrix", "Relation evidence bubble matrix", str(REL / "PAPER_CORRECTED_RELATION_EDGES.csv"), records)


def plot_relation_effect_scatter(mode: pd.DataFrame, edges: pd.DataFrame, robust: pd.DataFrame, records: list[dict]) -> None:
    ev = merge_relation_evidence(mode, edges, robust)
    stable = boolish(ev["exploratory_program_stable"])
    fig, ax = plt.subplots(figsize=(3.2, 2.8))
    ax.scatter(ev["weighted_relation_score"], ev["neglog_q"], s=55 + 220 * ev["raw_relation_score"].abs(), c=np.where(stable, COL["green"], COL["warn"]), edgecolors="#1F2933", lw=0.45)
    for _, row in ev.iterrows():
        ax.text(row["weighted_relation_score"] + 0.01, row["neglog_q"] + 0.02, row["label"].replace("\n", " "), fontsize=5.5)
    ax.set_xlabel("Weighted relation score")
    ax.set_ylabel("-log10 q")
    ax.set_title("Relation effect and significance")
    ax.grid(color=COL["grid"], lw=0.7)
    ax.legend(handles=[Patch(facecolor=COL["green"], label="program stable"), Patch(facecolor=COL["warn"], label="program unstable")], loc="upper left", fontsize=6)
    save(fig, "15_relation_effect_significance_scatter", "Relation effect significance scatter", str(REL / "PAPER_CORRECTED_RELATION_EDGES.csv"), records)


def plot_relation_mode_violin(mode: pd.DataFrame, records: list[dict]) -> None:
    df = mode[boolish(mode["candidate_selected"])].copy()
    df["mode_short"] = df["mode"].map({"as_run_firstargmax": "as-run", "corrected_primary_support": "corrected", "reversed_firstargmax": "reversed"}).fillna(df["mode"])
    fig, axes = plt.subplots(1, 3, figsize=(5.2, 1.9), sharex=False)
    specs = [("weighted_relation_score", "Weighted score"), ("family_q", "Family q"), ("heldout_delta_rmse", "Held-out RMSE")]
    for ax, (metric, label) in zip(axes, specs):
        sns.violinplot(data=df, x="mode_short", y=metric, ax=ax, inner="quartile", cut=0, color="#D9EAF7", linewidth=0.6)
        sns.stripplot(data=df, x="mode_short", y=metric, ax=ax, size=2.2, color=COL["line"], alpha=0.55)
        ax.set_title(label, fontsize=7)
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=35, labelsize=5.8)
        ax.set_ylabel("")
        ax.grid(axis="y", color=COL["grid"], lw=0.6)
    fig.suptitle("Relation score distributions by label mode", y=1.02, fontweight="bold")
    save(fig, "16_relation_label_mode_metric_violins", "Relation label mode metric violins", str(REL / "RELATION_LABEL_MODE_COMPARISON.csv"), records)


def plot_operational_dumbbell(pri: pd.DataFrame, records: list[dict]) -> None:
    df = pri.copy()
    df["delta_transition_probability"] = df["transition_probability_after"] - df["transition_probability_before"]
    df["label"] = clean_dataset(df["dataset"]) + "\n" + df["source_root"].astype(str) + "->" + df["receiver_root"].astype(str)
    df = df.sort_values("delta_transition_probability")
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    y = np.arange(len(df))
    for i, row in df.iterrows():
        yy = list(df.index).index(i)
        ax.plot([row["transition_probability_before"], row["transition_probability_after"]], [yy, yy], color="#B7BDC5", lw=1.6)
        ax.scatter(row["transition_probability_before"], yy, color=COL["before"], s=30, zorder=3)
        ax.scatter(row["transition_probability_after"], yy, color=COL["signal"], s=36, zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels(df["label"])
    ax.set_xlabel("Branch transition probability")
    ax.set_title("Operational prior before/after")
    ax.grid(axis="x", color=COL["grid"], lw=0.7)
    ax.legend(handles=[Line2D([0], [0], marker="o", color="w", markerfacecolor=COL["before"], label="A0", markersize=5), Line2D([0], [0], marker="o", color="w", markerfacecolor=COL["signal"], label="prior", markersize=5)], loc="lower right", fontsize=6)
    save(fig, "17_operational_prior_dumbbell", "Operational prior dumbbell", str(REL / "PAPER_CORRECTED_OPERATIONAL_BRANCH_PRIORS.csv"), records)


def plot_operational_waterfall(pri: pd.DataFrame, records: list[dict]) -> None:
    df = pri.copy()
    df["delta_transition_probability"] = df["transition_probability_after"] - df["transition_probability_before"]
    df["label"] = clean_dataset(df["dataset"]) + " " + df["source_root"].astype(str) + "->" + df["receiver_root"].astype(str)
    df = df.sort_values("delta_transition_probability", ascending=True)
    fig, ax = plt.subplots(figsize=(3.2, 2.5))
    ax.barh(np.arange(len(df)), df["delta_transition_probability"], color=COL["signal"], alpha=0.86)
    ax.set_yticks(np.arange(len(df)))
    ax.set_yticklabels(df["label"])
    ax.set_xlabel("Delta transition probability")
    ax.set_title("Operational transition gain")
    ax.grid(axis="x", color=COL["grid"], lw=0.7)
    save(fig, "18_operational_transition_gain_waterfall", "Operational transition gain waterfall", str(REL / "PAPER_CORRECTED_OPERATIONAL_BRANCH_PRIORS.csv"), records)


def plot_operational_bubble(frozen: pd.DataFrame, records: list[dict]) -> None:
    df = frozen.copy()
    fig, ax = plt.subplots(figsize=(3.2, 2.8))
    sc = ax.scatter(df["weighted_relation_score"], df["terminal_fate_L1_change"], s=60 + 600 * df["transition_probability_change"].abs(), c=df["transition_probability_change"], cmap="YlOrRd", edgecolors="#1F2933", lw=0.5)
    for _, row in df.iterrows():
        ax.text(row["weighted_relation_score"] + 0.006, row["terminal_fate_L1_change"], clean_dataset(pd.Series([row["dataset"]])).iloc[0], fontsize=5.6)
    ax.set_xlabel("Weighted relation score")
    ax.set_ylabel("Terminal fate L1 change")
    ax.set_title("Prior strength vs fate impact")
    ax.grid(color=COL["grid"], lw=0.7)
    cbar = fig.colorbar(sc, ax=ax, fraction=0.045, pad=0.02)
    cbar.set_label("Transition change")
    save(fig, "19_operational_prior_strength_fate_bubble", "Operational prior strength fate bubble", str(REL_FROZEN / "FINAL_OPERATIONAL_BRANCH_PRIORS.csv"), records)


def plot_operational_edge_composition(pri: pd.DataFrame, records: list[dict]) -> None:
    cols = ["n_receiver_A0_edges", "n_oriented_transition_edges", "n_branchpoint_edges", "n_terminal_nodes"]
    df = pri.copy()
    df["label"] = clean_dataset(df["dataset"]) + "\n" + df["source_root"].astype(str) + "->" + df["receiver_root"].astype(str)
    mat = df.set_index("label")[cols]
    mat_norm = mat.div(mat.max(axis=1), axis=0)
    fig, ax = plt.subplots(figsize=(3.7, 2.6))
    sns.heatmap(mat_norm, cmap="PuBuGn", vmin=0, vmax=1, annot=mat.astype(int), fmt="d", annot_kws={"fontsize": 5.5}, linewidths=0.5, linecolor="white", cbar_kws={"label": "row-scaled count", "shrink": 0.72}, ax=ax)
    ax.set_title("Receiver-tree operational counts")
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_xticklabels(["A0 edges", "oriented", "branchpoint", "terminal"], rotation=35, ha="right")
    save(fig, "20_operational_receiver_tree_count_heatmap", "Operational receiver count heatmap", str(REL / "PAPER_CORRECTED_OPERATIONAL_BRANCH_PRIORS.csv"), records)


def plot_topology_lambda(sens: pd.DataFrame, records: list[dict]) -> None:
    df = sens.copy()
    df["changed_edges"] = df["added_edges"] + df["removed_edges"]
    fig, ax = plt.subplots(figsize=(3.2, 2.6))
    sns.stripplot(data=df, x="lambda", y="changed_edges", color=COL["signal"], size=3.0, jitter=0.18, alpha=0.55, ax=ax)
    sns.pointplot(data=df, x="lambda", y="changed_edges", color=COL["line"], estimator=np.mean, errorbar=None, markers="_", linestyles="none", ax=ax)
    ax.set_xlabel("Guarded lambda")
    ax.set_ylabel("Changed edges")
    ax.set_title("Guarded topology sensitivity")
    ax.grid(axis="y", color=COL["grid"], lw=0.7)
    save(fig, "21_topology_guarded_lambda_strip", "Topology guarded lambda strip", str(TREE79 / "LAMBDA_SENSITIVITY_BY_ROOT.csv"), records)


def plot_topology_stress(stress: pd.DataFrame, records: list[dict]) -> None:
    df = stress.copy()
    df["changed_edges"] = df["added_edges"] + df["removed_edges"]
    colors = np.where(df["changed_edges"] > 0, COL["signal"], "#AAB2BD")
    fig, ax = plt.subplots(figsize=(3.2, 2.6))
    ax.scatter(df["relation_objective_gain"], df["changed_edges"], s=42 + 16 * df["lambda"], c=colors, edgecolors="#1F2933", lw=0.45)
    ax.set_xlabel("Relation-objective gain")
    ax.set_ylabel("Changed edges")
    ax.set_title("Stress topology candidates")
    ax.grid(color=COL["grid"], lw=0.7)
    save(fig, "22_topology_stress_gain_vs_changed_edges", "Topology stress gain scatter", str(TREE79 / "STRESS_LAMBDA_NULL_SUMMARY.csv"), records)


def plot_topology_acceptance(final_topo: pd.DataFrame, records: list[dict]) -> None:
    counts = pd.Series(
        {
            "root systems": len(final_topo),
            "changed": int(boolish(final_topo["topology_changed"]).sum()),
            "null pass": int((final_topo["null_relation_objective_gain_percentile"].fillna(0) >= 0.95).sum()),
            "accepted": int(boolish(final_topo["accepted_candidate_tree"]).sum()),
        }
    )
    fig, ax = plt.subplots(figsize=(2.9, 2.5))
    ax.bar(np.arange(len(counts)), counts.values, color=[COL["final"], COL["warn"], COL["purple"], COL["green"]], alpha=0.86)
    for i, v in enumerate(counts.values):
        ax.text(i, v + 0.35, str(int(v)), ha="center", fontweight="bold", fontsize=8)
    ax.set_xticks(np.arange(len(counts)))
    ax.set_xticklabels(counts.index, rotation=25, ha="right")
    ax.set_ylabel("Count")
    ax.set_title("Topology acceptance audit")
    ax.set_ylim(0, max(counts.values) + 4)
    ax.grid(axis="y", color=COL["grid"], lw=0.7)
    save(fig, "23_topology_acceptance_audit_counts", "Topology acceptance counts", str(TREE79 / "A0_TO_RELATION_REFINED_TOPOLOGY_CHANGES.csv"), records)


def plot_topology_final_heatmap(final_topo: pd.DataFrame, records: list[dict]) -> None:
    df = final_topo.copy()
    df["label"] = clean_dataset(df["dataset"]) + "/" + df["root_id"].astype(str)
    cols = ["edge_jaccard", "edge_change_fraction", "relation_objective_gain", "pseudotime_spearman_vs_A0"]
    mat = df.set_index("label")[cols]
    fig, ax = plt.subplots(figsize=(3.7, 3.2))
    sns.heatmap(mat, cmap="YlGnBu", annot=True, fmt=".2g", annot_kws={"fontsize": 5.6}, linewidths=0.4, linecolor="white", cbar_kws={"shrink": 0.68}, ax=ax)
    ax.set_title("Final topology audit metrics")
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.tick_params(axis="x", rotation=35)
    ax.tick_params(axis="y", labelsize=5.7)
    save(fig, "24_topology_final_audit_metric_heatmap", "Final topology audit heatmap", str(TREE79 / "A0_TO_RELATION_REFINED_TOPOLOGY_CHANGES.csv"), records)


def write_readme(records: list[dict]) -> None:
    lines = [
        "# Metric Microfigures",
        "",
        "Each panel is exported as PNG, PDF, and SVG for later manual assembly.",
        "The figures are intentionally single-purpose small panels rather than finished composite layouts.",
        "",
        "| file stem | title | source |",
        "|---|---|---|",
    ]
    for r in records:
        lines.append(f"| `{r['figure']}` | {r['title']} | `{r['source']}` |")
    (OUT / "MICROFIGURE_INDEX.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    pd.DataFrame(records).to_csv(OUT / "microfigure_index.csv", index=False, encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    setup_style()
    t = load_tables()
    records: list[dict] = []

    plot_main_radar(t["comp"], records)
    plot_method_heatmap(t["comp"], records)
    plot_composite_rank(t["comp"], records)
    plot_metric_violin(t["bench"], records)
    paired_delta(t["bench"], "forest_pt_SR", "05_pseudotime_paired_dataset_delta", "Pseudotime gain by dataset", records)
    paired_delta(t["bench"], "composite", "06_composite_paired_dataset_delta", "Composite gain by dataset", records)
    plot_delta_lollipop(t["delta"], records)
    plot_final_dataset_tile(t["bench"], records)
    plot_extended_metric_heatmap(t["bench"], records)
    plot_metric_correlation(t["bench"], records)
    plot_branch_dir_tradeoff(t["trade"], records)
    plot_orientation_heatmap(t["trade"], records)
    plot_relation_upset(t["mode"], records)
    plot_relation_bubble(t["mode"], t["edges"], t["robust"], records)
    plot_relation_effect_scatter(t["mode"], t["edges"], t["robust"], records)
    plot_relation_mode_violin(t["mode"], records)
    plot_operational_dumbbell(t["pri"], records)
    plot_operational_waterfall(t["pri"], records)
    plot_operational_bubble(t["frozen"], records)
    plot_operational_edge_composition(t["pri"], records)
    plot_topology_lambda(t["sens"], records)
    plot_topology_stress(t["stress"], records)
    plot_topology_acceptance(t["final_topo"], records)
    plot_topology_final_heatmap(t["final_topo"], records)

    write_readme(records)
    print(f"wrote {len(records)} metric microfigures to {OUT}")


if __name__ == "__main__":
    main()
