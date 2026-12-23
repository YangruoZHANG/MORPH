from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "outputs" / "public_method_unified_benchmark"
RAW = BASE / "public_methods_unified_scores_raw.csv"
STATUS = BASE / "public_method_status.csv"
OUT = BASE / "public_method_microfigures"
EXT = ROOT / "outputs" / "unified_tree_internal_refinement" / "external_benchmark_pack_audit" / "external_method_dimension_means.csv"
FINAL_FOREST = ROOT / "outputs" / "unified_tree_internal_refinement" / "final_scores_by_dataset.csv"

ORDER = ["NicheForest-final", "CellRank", "PAGA+DPT", "AMCP"]
PUBLIC_ORDER = ["CellRank", "Palantir", "stLearn", "PAGA+DPT", "AMCP"]
METRICS = ["public_composite", "forest_root_F1", "pt_abs_SR", "branch_ARI_pos", "direction", "topology_score"]
LABELS = {
    "public_composite": "Composite",
    "forest_root_F1": "Forest Root F1",
    "strict_root_F1": "Strict Root F1",
    "pt_abs_SR": "PT |SR|",
    "signed_SR": "PT signed SR",
    "branch_ARI_pos": "Branch ARI",
    "direction": "Direction",
    "topology_score": "Topology",
    "cell_origin_ari": "Origin ARI",
    "root_earliness": "Root early",
    "overall": "Raw overall",
}
COLORS = {
    "NicheForest-final": "#0072B2",
    "CellRank": "#009E73",
    "PAGA+DPT": "#D55E00",
    "AMCP": "#CC79A7",
    "Palantir": "#8172B2",
    "stLearn": "#E69F00",
}


def setup() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="white", context="paper")
    mpl.rcParams.update(
        {
            "figure.dpi": 170,
            "savefig.dpi": 450,
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 7.2,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "axes.titleweight": "bold",
            "legend.frameon": False,
        }
    )


def enrich(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["strict_root_F1"] = df["root_f1"].clip(0, 1)
    df["forest_root_F1"] = df["origin_recall_pure"].clip(0, 1)
    if FINAL_FOREST.exists():
        final = pd.read_csv(FINAL_FOREST).set_index("dataset")
        mask = df["method"].astype(str) == "NicheForest-final"
        df.loc[mask, "forest_root_F1"] = df.loc[mask, "dataset"].map(final["forest_root_F1"]).to_numpy()
    df["pt_abs_SR"] = df["cor_spearman"].abs().clip(0, 1)
    df["signed_SR"] = df["cor_spearman"].clip(-1, 1)
    df["branch_ARI_pos"] = df["branch_ARI"].clip(lower=0, upper=1)
    df["direction"] = df["direction_accuracy"].clip(0, 1)

    def geomean(row: pd.Series) -> float:
        vals = [row["forest_root_F1"], row["pt_abs_SR"], row["branch_ARI_pos"], row["direction"], row["topology_score"]]
        vals = [max(float(v), 1e-6) for v in vals if pd.notna(v)]
        return float(np.exp(np.mean(np.log(vals)))) if vals else np.nan

    df["public_composite"] = df.apply(geomean, axis=1)
    df["method"] = pd.Categorical(df["method"], ORDER, ordered=True)
    return df.sort_values(["method", "dataset"])


def aggregate(df: pd.DataFrame) -> pd.DataFrame:
    cols = METRICS + ["strict_root_F1", "signed_SR", "cell_origin_ari", "root_earliness", "overall"]
    agg = df.groupby("method", observed=False)[cols].agg(["mean", "sem"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg = agg.reset_index()
    agg["n"] = df.groupby("method", observed=False)["dataset"].count().to_numpy()
    return agg


def save(fig: plt.Figure, name: str) -> None:
    fig.tight_layout()
    for ext in ("png", "pdf", "svg"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)


def radar(agg: pd.DataFrame) -> None:
    angles = np.linspace(0, 2 * np.pi, len(METRICS), endpoint=False).tolist()
    angles += angles[:1]
    fig = plt.figure(figsize=(4.15, 2.95))
    ax = fig.add_subplot(111, polar=True)
    for _, r in agg.iterrows():
        m = str(r["method"])
        vals = [float(r[f"{x}_mean"]) for x in METRICS]
        vals += vals[:1]
        lw = 2.4 if m == "NicheForest-final" else 1.2
        alpha = 0.22 if m == "NicheForest-final" else 0.08
        ax.plot(angles, vals, color=COLORS[m], lw=lw, label=m)
        ax.fill(angles, vals, color=COLORS[m], alpha=alpha)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels([LABELS[x] for x in METRICS])
    ax.tick_params(axis="x", labelsize=7.2, pad=1)
    ax.tick_params(axis="y", labelsize=6.8)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_ylim(0, 1)
    ax.grid(color="#D9DEE7", lw=0.6)
    ax.legend(loc="center left", bbox_to_anchor=(1.08, 0.5), ncol=1, fontsize=7.4, handlelength=1.7)
    ax.set_title("Unified public-method profile", pad=9, fontsize=9.2)
    save(fig, "public_01_unified_radar")


def heatmap(agg: pd.DataFrame) -> None:
    mat = agg.set_index("method")[[f"{m}_mean" for m in METRICS]]
    mat.columns = [LABELS[m] for m in METRICS]
    fig, ax = plt.subplots(figsize=(4.8, 1.9))
    sns.heatmap(mat, ax=ax, cmap="YlGnBu", vmin=0, vmax=1, annot=True, fmt=".2f", cbar_kws={"label": "score"})
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_title("Mean unified scores")
    save(fig, "public_02_unified_metric_heatmap")


def lollipop(agg: pd.DataFrame) -> None:
    plot = agg.sort_values("public_composite_mean", ascending=True)
    fig, ax = plt.subplots(figsize=(3.4, 1.85))
    ax.hlines(plot["method"].astype(str), 0, plot["public_composite_mean"], color="#C9D1D9", lw=2)
    for _, r in plot.iterrows():
        m = str(r["method"])
        ax.scatter(r["public_composite_mean"], m, s=72 if m == "NicheForest-final" else 45, color=COLORS[m], zorder=3)
        ax.text(r["public_composite_mean"] + 0.01, m, f"{r['public_composite_mean']:.2f}", va="center")
    ax.set_xlim(0, max(0.32, plot["public_composite_mean"].max() + 0.08))
    ax.set_xlabel("composite score")
    ax.set_ylabel("")
    ax.set_title("Public-method ranking")
    save(fig, "public_03_composite_lollipop")


def violin(df: pd.DataFrame) -> None:
    long = df.melt(id_vars=["method", "dataset"], value_vars=["public_composite", "pt_abs_SR", "direction", "topology_score"], var_name="metric", value_name="score")
    long["metric"] = long["metric"].map(LABELS)
    fig, axes = plt.subplots(1, 4, figsize=(7.1, 1.9), sharey=True)
    for ax, metric in zip(axes, long["metric"].drop_duplicates()):
        sub = long[long["metric"] == metric]
        sns.violinplot(data=sub, x="method", y="score", order=ORDER, ax=ax, palette=COLORS, inner=None, cut=0, linewidth=0.6)
        sns.stripplot(data=sub, x="method", y="score", order=ORDER, ax=ax, color="#20242A", size=2.4, jitter=0.18)
        ax.set_title(metric)
        ax.set_xlabel("")
        ax.set_ylabel("score" if ax is axes[0] else "")
        ax.set_ylim(-0.02, 1.02)
        ax.tick_params(axis="x", rotation=35)
    save(fig, "public_04_dataset_score_violins")


def dataset_tile(df: pd.DataFrame) -> None:
    mat = df.pivot(index="method", columns="dataset", values="public_composite").loc[ORDER]
    fig, ax = plt.subplots(figsize=(5.9, 1.95))
    sns.heatmap(mat, ax=ax, cmap="mako", vmin=0, vmax=max(0.45, float(mat.max().max())), annot=True, fmt=".2f", cbar_kws={"label": "composite"})
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_title("Composite by dataset")
    ax.tick_params(axis="x", rotation=35)
    save(fig, "public_05_dataset_composite_tile")


def branch_direction(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(3.1, 2.35))
    for m in ORDER:
        sub = df[df["method"].astype(str) == m]
        ax.scatter(sub["branch_ARI_pos"], sub["direction"], s=42 if m == "NicheForest-final" else 30, alpha=0.82, color=COLORS[m], label=m)
    ax.set_xlabel("Branch ARI")
    ax.set_ylabel("Direction")
    ax.set_xlim(0, max(0.42, df["branch_ARI_pos"].max() + 0.04))
    ax.set_ylim(0, 1)
    ax.grid(color="#E8ECF2", lw=0.6)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.34), ncol=2)
    ax.set_title("Branch-direction tradeoff")
    save(fig, "public_06_branch_direction_scatter")


def root_topology(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(3.1, 2.25))
    for m in ORDER:
        sub = df[df["method"].astype(str) == m]
        ax.scatter(sub["forest_root_F1"], sub["topology_score"], s=42 if m == "NicheForest-final" else 30, alpha=0.82, color=COLORS[m], label=m)
    ax.set_xlabel("Forest Root F1")
    ax.set_ylabel("Topology")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(color="#E8ECF2", lw=0.6)
    ax.set_title("Root-topology balance")
    save(fig, "public_07_root_topology_scatter")


def external_public_heatmap() -> None:
    if not EXT.exists():
        return
    ext = pd.read_csv(EXT)
    ext = ext[ext["method"].isin(PUBLIC_ORDER)].copy()
    ext["method"] = pd.Categorical(ext["method"], PUBLIC_ORDER, ordered=True)
    ext = ext.sort_values("method")
    cols = [c for c in ["D1_score", "D2_score", "D3_score", "D4_score", "D5_score", "overall_score"] if c in ext.columns]
    if not cols:
        return
    fig, ax = plt.subplots(figsize=(4.9, 2.15))
    mat = ext.set_index("method")[cols]
    mat.columns = [c.replace("_score", "").replace("overall", "Overall") for c in cols]
    sns.heatmap(mat, ax=ax, cmap="crest", vmin=0, vmax=1, annot=True, fmt=".2f", cbar_kws={"label": "external score"})
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_title("External public-method supplement")
    save(fig, "public_08_external_D1_D5_supplement")


def write_tables(df: pd.DataFrame, agg: pd.DataFrame) -> None:
    df.to_csv(BASE / "public_methods_unified_scores_paper_metrics.csv", index=False, encoding="utf-8-sig")
    agg.to_csv(BASE / "public_methods_unified_aggregated_metrics.csv", index=False, encoding="utf-8-sig")
    metric_docs = pd.DataFrame(
        [
            {"metric": "public_composite", "meaning": "Geometric mean of Forest Root F1, PT |SR|, Branch ARI, Direction, and Topology after clipping to [0, 1]."},
            {"metric": "forest_root_F1", "meaning": "Forest-level multi-origin root recovery. For NicheForest-final this is copied from final_scores_by_dataset.csv; for public adapters this uses origin_recall_pure from score.py as the forest-level root coverage proxy."},
            {"metric": "strict_root_F1", "meaning": "Strict unified_eval_kit root_f1 retained only as a supplemental diagnostic; it is not used in the main figures."},
            {"metric": "pt_abs_SR", "meaning": "Absolute Spearman correlation between predicted pseudotime and true timecourse; direction is evaluated separately."},
            {"metric": "signed_SR", "meaning": "Signed Spearman correlation from score.py; negative values indicate reversed global ordering."},
            {"metric": "branch_ARI_pos", "meaning": "Adjusted Rand Index between predicted branch labels and dominant true milestones, clipped at zero for display/composite."},
            {"metric": "direction", "meaning": "Fraction of directed predicted tree edges whose child branch has later true time than parent branch."},
            {"metric": "topology_score", "meaning": "Tree-shape score from score.py based on leaf and branch-point count agreement with the true milestone tree."},
            {"metric": "cell_origin_ari", "meaning": "Cell-origin ARI induced by predicted roots and directed branch tree on multiroot datasets."},
            {"metric": "overall", "meaning": "Original score.py overall: geometric mean of positive signed Spearman, positive branch ARI, and topology."},
        ]
    )
    metric_docs.to_csv(BASE / "PUBLIC_METHOD_METRIC_DEFINITIONS.csv", index=False, encoding="utf-8-sig")
    if STATUS.exists():
        status = pd.read_csv(STATUS)
        status.to_csv(BASE / "PUBLIC_METHOD_RUN_STATUS.csv", index=False, encoding="utf-8-sig")


def main() -> None:
    setup()
    df = enrich(pd.read_csv(RAW))
    agg = aggregate(df)
    write_tables(df, agg)
    radar(agg)
    heatmap(agg)
    lollipop(agg)
    violin(df)
    dataset_tile(df)
    branch_direction(df)
    root_topology(df)
    external_public_heatmap()
    print(f"wrote figures to {OUT}")
    print(f"wrote tables to {BASE}")


if __name__ == "__main__":
    main()
