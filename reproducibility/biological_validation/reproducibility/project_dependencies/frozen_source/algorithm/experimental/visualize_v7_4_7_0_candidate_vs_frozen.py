#!/usr/bin/env python
"""Publication comparison of frozen v7.4.6 and relation-aware v7.4.7.0 candidate."""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DATASET_COLORS = {
    "GSE": "#4C78A8",
    "GSE193460": "#72B7B2",
    "GSE245582": "#54A24B",
    "xenium_breast": "#ECA82C",
    "xenium_lung": "#E45756",
    "xenium_melanoma": "#B279A2",
    "xenium_pancreatic": "#9D755D",
}


def direction_by_root(path: Path, suffix: str) -> pd.DataFrame:
    table = pd.read_csv(path)
    for column in ["n_direction_inferred", "n_direction_not_inferred"]:
        table[column] = pd.to_numeric(table[column], errors="coerce").fillna(0)
    grouped = (
        table.groupby(["dataset", "root_cluster"], as_index=False)
        .agg(
            inferred=("n_direction_inferred", "sum"),
            unresolved=("n_direction_not_inferred", "sum"),
        )
    )
    grouped[f"direction_fraction_{suffix}"] = grouped["inferred"] / (
        grouped["inferred"] + grouped["unresolved"]
    ).clip(lower=1)
    return grouped[
        ["dataset", "root_cluster", f"direction_fraction_{suffix}"]
    ]


def main() -> int:
    project = Path(__file__).resolve().parents[2]
    candidate = (
        project / "outputs" / "v7_4_7_0_all7_relation_aware_candidate_complete"
    )
    comparison = pd.read_csv(candidate / "ALL7_ROOT_COMPARISON.csv")
    old_direction = direction_by_root(
        project
        / "outputs"
        / "v7_4_6_direction_candidate"
        / "ALL7_COMPONENT_DIRECTION_SUMMARY.csv",
        "frozen",
    )
    new_direction = direction_by_root(
        candidate / "direction" / "ALL7_COMPONENT_DIRECTION_SUMMARY.csv",
        "candidate",
    )
    source = (
        comparison.merge(
            old_direction,
            on=["dataset", "root_cluster"],
            how="left",
            validate="one_to_one",
        )
        .merge(
            new_direction,
            on=["dataset", "root_cluster"],
            how="left",
            validate="one_to_one",
        )
        .sort_values(["dataset", "root_cluster"], kind="stable")
        .reset_index(drop=True)
    )
    source["direction_fraction_delta"] = (
        source["direction_fraction_candidate"]
        - source["direction_fraction_frozen"]
    )
    source["root_pair"] = (
        source["dataset"].astype(str) + " | " + source["root_cluster"].astype(str)
    )
    source.to_csv(
        candidate / "V7_4_7_0_VS_V7_4_6_FIGURE_SOURCE_DATA.csv",
        index=False,
        encoding="utf-8-sig",
    )

    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Microsoft YaHei", "DejaVu Sans"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 7,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "legend.frameon": False,
        }
    )
    colors = [DATASET_COLORS[d] for d in source["dataset"]]
    y = np.arange(len(source))
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(7.2, 5.2),
        sharey=True,
        gridspec_kw={"width_ratios": [1.05, 1.0, 1.0], "wspace": 0.16},
    )
    ax_a, ax_b, ax_c = axes
    ax_a.barh(y, source["mst_edge_jaccard"], color=colors, height=0.70)
    ax_a.axvline(1.0, color="#333333", linewidth=0.6)
    ax_a.set_xlim(0.82, 1.005)
    ax_a.set_yticks(y, source["root_pair"], fontsize=5.5)
    ax_a.invert_yaxis()
    ax_a.set_xlabel("MST-edge Jaccard")
    ax_a.set_title("a  Topology retention", loc="left", fontweight="bold")

    ax_b.barh(
        y,
        100 * source["mst_edge_change_fraction"],
        color=colors,
        height=0.70,
    )
    ax_b.set_xlabel("Changed MST edges (%)")
    ax_b.set_title("b  Local rewiring", loc="left", fontweight="bold")
    ax_b.tick_params(axis="y", left=False, labelleft=False)

    delta = 100 * source["direction_fraction_delta"]
    ax_c.barh(
        y,
        delta,
        color=np.where(delta >= 0, "#2F7F5F", "#C4543C"),
        height=0.70,
    )
    ax_c.scatter(
        delta,
        y,
        s=12,
        color="#333333",
        edgecolor="white",
        linewidth=0.35,
        zorder=3,
    )
    ax_c.axvline(0, color="#555555", linewidth=0.7)
    limit = max(1.0, float(np.nanmax(np.abs(delta))) * 1.15)
    ax_c.set_xlim(-limit, limit)
    ax_c.set_xlabel("Direction-inferred Δ (pp)")
    ax_c.set_title("c  Direction consequence", loc="left", fontweight="bold")
    ax_c.tick_params(axis="y", left=False, labelleft=False)
    if np.allclose(delta, 0.0, atol=1e-12):
        ax_c.text(
            0.5,
            0.03,
            "All 20 roots: Δ = 0.0 pp",
            transform=ax_c.transAxes,
            ha="center",
            va="bottom",
            fontsize=6.4,
            fontweight="bold",
            color="#333333",
        )

    for axis in axes:
        axis.grid(axis="x", color="#E6E6E2", linewidth=0.5, zorder=0)
        axis.set_axisbelow(True)
    fig.suptitle(
        "Relation-aware candidate preserves components but locally rewires MST paths",
        x=0.01,
        ha="left",
        fontsize=10,
        fontweight="bold",
    )
    fig.text(
        0.01,
        0.006,
        "v7.4.7.0 candidate vs frozen v7.4.6; exact roots, Markov membership, BASE_ONLY edge universe and components are identical.",
        fontsize=5.8,
        color="#444444",
    )
    base = candidate / "V7_4_7_0_VS_V7_4_6_COMPARISON"
    fig.savefig(base.with_suffix(".png"), dpi=400, bbox_inches="tight", facecolor="white")
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    fig.savefig(base.with_suffix(".svg"), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[PASS] {base.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
