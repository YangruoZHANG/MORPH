from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


ROOT = Path(__file__).resolve().parents[2]
IN = ROOT / "outputs" / "unified_tree_internal_refinement" / "external_benchmark_pack_audit"
OUT = IN / "external_microfigures"
DIMS = ["D1_score", "D2_score", "D3_score", "D4_score", "D5_score", "overall_score"]
LABELS = {
    "D1_score": "D1\npseudotime",
    "D2_score": "D2\nspatial",
    "D3_score": "D3\nbranch",
    "D4_score": "D4\nroot",
    "D5_score": "D5\nefficiency",
    "overall_score": "external\noverall",
}
COL = {
    "blue": "#0072B2",
    "orange": "#D55E00",
    "green": "#009E73",
    "purple": "#8172B2",
    "pink": "#CC79A7",
    "gray": "#8C8C8C",
    "line": "#2D333A",
    "grid": "#E6E9EF",
}


def setup() -> None:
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
            "legend.frameon": False,
        }
    )


def save(fig: plt.Figure, stem: str) -> None:
    for ext in [".png", ".pdf", ".svg"]:
        fig.savefig(OUT / f"{stem}{ext}", bbox_inches="tight")
    plt.close(fig)


def radar(means: pd.DataFrame) -> None:
    methods = means["method"].tolist()
    metrics = DIMS[:-1]
    angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
    angles += angles[:1]
    palette = [COL["blue"], COL["orange"], COL["green"], COL["purple"], COL["pink"]]
    fig, ax = plt.subplots(figsize=(3.2, 3.2), subplot_kw={"polar": True})
    for method, color in zip(methods, palette):
        row = means[means["method"].eq(method)].iloc[0]
        vals = row[metrics].to_numpy(float).tolist()
        vals += vals[:1]
        ax.plot(angles, vals, lw=1.5, color=color, label=method)
        ax.fill(angles, vals, color=color, alpha=0.06)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels([LABELS[m] for m in metrics], fontsize=6)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels([".25", ".50", ".75", "1.0"], fontsize=5.5)
    ax.set_title("External benchmark D1-D5 radar", pad=10, fontsize=8)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=5.8)
    save(fig, "external_01_D1_D5_method_radar")


def heatmap(means: pd.DataFrame) -> None:
    mat = means.set_index("method")[DIMS].rename(columns=LABELS)
    fig, ax = plt.subplots(figsize=(3.8, 2.6))
    sns.heatmap(
        mat,
        cmap="YlGnBu",
        vmin=0,
        vmax=1,
        annot=True,
        fmt=".2f",
        annot_kws={"fontsize": 5.8},
        linewidths=0.5,
        linecolor="white",
        cbar_kws={"label": "score", "shrink": 0.68},
        ax=ax,
    )
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_title("External benchmark method means", fontsize=8)
    ax.tick_params(axis="x", rotation=35)
    save(fig, "external_02_method_dimension_heatmap")


def rank_lollipop(means: pd.DataFrame) -> None:
    df = means.sort_values("overall_score", ascending=True)
    fig, ax = plt.subplots(figsize=(2.8, 2.3))
    colors = [COL["blue"] if m == "CellRank" else "#B8C0CA" for m in df["method"]]
    y = np.arange(len(df))
    ax.hlines(y, 0, df["overall_score"], color="#D0D5DA", lw=1.2)
    ax.scatter(df["overall_score"], y, s=42, color=colors, edgecolors=COL["line"], lw=0.4)
    ax.set_yticks(y)
    ax.set_yticklabels(df["method"])
    ax.set_xlabel("External overall")
    ax.set_title("External overall ranking", fontsize=8)
    ax.set_xlim(0.35, 0.68)
    ax.grid(axis="x", color=COL["grid"], lw=0.7)
    save(fig, "external_03_overall_rank_lollipop")


def dataset_tile(dim: pd.DataFrame) -> None:
    df = dim.copy()
    df["label"] = df["dataset"] + " | " + df["method"]
    mat = df.sort_values(["dataset", "overall_score"], ascending=[True, False]).set_index("label")[DIMS]
    mat = mat.rename(columns=LABELS)
    fig, ax = plt.subplots(figsize=(4.1, 4.0))
    sns.heatmap(
        mat,
        cmap="YlGnBu",
        vmin=0,
        vmax=1,
        annot=True,
        fmt=".2f",
        annot_kws={"fontsize": 5.2},
        linewidths=0.4,
        linecolor="white",
        cbar_kws={"label": "score", "shrink": 0.6},
        ax=ax,
    )
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_title("External dataset-method scores", fontsize=8)
    ax.tick_params(axis="x", rotation=35)
    ax.tick_params(axis="y", labelsize=5.6)
    save(fig, "external_04_dataset_method_tile")


def runtime_bubble(runtime: pd.DataFrame, means: pd.DataFrame) -> None:
    df = runtime.merge(means[["method", "overall_score", "D5_score"]], on="method", how="left")
    fig, ax = plt.subplots(figsize=(3.2, 2.6))
    sc = ax.scatter(
        df["mean_runtime_sec"],
        df["mean_memory_mb"],
        s=50 + 220 * df["overall_score"],
        c=df["D5_score"],
        cmap="YlOrRd",
        edgecolors=COL["line"],
        lw=0.4,
    )
    for _, row in df.iterrows():
        ax.text(row["mean_runtime_sec"] + 2, row["mean_memory_mb"] + 5, row["method"], fontsize=5.6)
    ax.set_xlabel("Mean runtime (sec)")
    ax.set_ylabel("Mean memory (MB)")
    ax.set_title("External runtime / memory", fontsize=8)
    ax.grid(color=COL["grid"], lw=0.7)
    cbar = fig.colorbar(sc, ax=ax, fraction=0.045, pad=0.02)
    cbar.set_label("D5 efficiency")
    save(fig, "external_05_runtime_memory_bubble")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    setup()
    means = pd.read_csv(IN / "external_method_dimension_means.csv")
    dim = pd.read_csv(IN / "external_dimension_scores_unique.csv")
    runtime = pd.read_csv(IN / "external_runtime_memory_summary.csv")
    means = means.sort_values("rank_by_external_overall")
    radar(means)
    heatmap(means)
    rank_lollipop(means)
    dataset_tile(dim)
    runtime_bubble(runtime, means)
    index = pd.DataFrame(
        [
            ("external_01_D1_D5_method_radar", "D1-D5 radar across external methods"),
            ("external_02_method_dimension_heatmap", "Method-level external dimension means"),
            ("external_03_overall_rank_lollipop", "External overall score ranking"),
            ("external_04_dataset_method_tile", "Dataset-method D1-D5 score tile"),
            ("external_05_runtime_memory_bubble", "Runtime/memory bubble with D5 efficiency"),
        ],
        columns=["figure", "description"],
    )
    index.to_csv(OUT / "external_microfigure_index.csv", index=False, encoding="utf-8")
    print(f"wrote external benchmark microfigures to {OUT}")


if __name__ == "__main__":
    main()
