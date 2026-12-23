#!/usr/bin/env python3
"""Create compact, claim-aligned P11 manuscript panels from frozen results."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


MM = 1 / 25.4
BLUE = "#0072B2"
TEAL = "#009E73"
ORANGE = "#D55E00"
GRAY = "#7A8793"
LIGHT = "#CCD3DA"
INK = "#20252A"


def configure() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 7,
        "axes.labelsize": 7,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "axes.linewidth": 0.7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "legend.fontsize": 6.5,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
    })


def export(fig: plt.Figure, output: Path, stem: str) -> None:
    for suffix, options in [
        ("svg", {}),
        ("pdf", {}),
        ("tiff", {"dpi": 600}),
        ("png", {"dpi": 300}),
    ]:
        fig.savefig(output / f"{stem}.{suffix}", bbox_inches="tight", **options)
    plt.close(fig)


def root_panel(p8: Path, output: Path) -> None:
    frame = pd.read_csv(p8 / "P8_ROOT_IDENTITY_AUDIT.csv")
    frame["pair"] = frame.root_a.astype(str) + " vs " + frame.root_b.astype(str)
    frame = frame.iloc[::-1].reset_index(drop=True)
    y = np.arange(len(frame))
    colors = np.where(frame.passes_primary_gate.astype(bool), BLUE, GRAY)
    fig, ax = plt.subplots(figsize=(89 * MM, 49 * MM))
    ax.axvline(0.5, color=LIGHT, lw=1.0, ls="--", zorder=0)
    ax.hlines(y, 0, frame.standardized_centroid_distance, color=LIGHT, lw=1.2, zorder=1)
    ax.scatter(frame.standardized_centroid_distance, y, s=32, c=colors, edgecolor="white", linewidth=0.6, zorder=2)
    for row_y, value in zip(y, frame.standardized_centroid_distance):
        ax.text(value + 0.025, row_y, f"{value:.2f}", va="center", color=INK, fontsize=6.5)
    ax.set_yticks(y, frame.pair)
    ax.set_xlim(0, 1.02)
    ax.set_xlabel("standardized signature distance")
    ax.set_ylabel("")
    ax.grid(axis="x", color="#E8EBEE", lw=0.6)
    export(fig, output, "P11a_root_signature_distinction")


def branch_panel(p8: Path, output: Path) -> None:
    branch = pd.read_csv(p8 / "P8_BRANCH_IDENTITY_AUDIT.csv")
    progression = pd.read_csv(p8 / "P8_CONTINUOUS_PSEUDOTIME_FUNCTIONS.csv")
    ordered = (
        progression.groupby(["root_id", "branch_id"], sort=True)
        .qualifying_progression.sum().astype(int).rename("n_ordered_scores").reset_index()
    )
    frame = branch.merge(ordered, on=["root_id", "branch_id"], how="left")
    frame = frame.sort_values(["root_id", "branch_id"], ascending=False).reset_index(drop=True)
    y = np.arange(len(frame))
    fig, ax = plt.subplots(figsize=(89 * MM, 69 * MM))
    ax.hlines(y, frame.n_ordered_scores, frame.n_qualifying_specializations, color=LIGHT, lw=1.4)
    ax.scatter(frame.n_qualifying_specializations, y, s=27, color=BLUE, label="specialization", zorder=2)
    ax.scatter(frame.n_ordered_scores, y, s=27, facecolor="white", edgecolor=ORANGE, linewidth=1.2,
               label="ordered change", zorder=3)
    ax.set_yticks(y, frame.branch_id.astype(str))
    ax.set_xlim(0, 45)
    ax.set_xticks([0, 10, 20, 30, 40])
    ax.set_xlabel("qualifying scores (of 43)")
    ax.set_ylabel("")
    ax.grid(axis="x", color="#E8EBEE", lw=0.6)
    ax.legend(loc="upper right", handletextpad=0.5)
    export(fig, output, "P11b_branch_specialization_progression")


def p9_delta_panel(p9: Path, output: Path) -> None:
    frame = pd.read_csv(p9 / "P9_BIOLOGICAL_EFFECT_SIZES.csv")
    frame = frame[frame.comparison.eq("multi_tree_minus_complexity_matched_global")].copy()
    order = ["program_purity", "program_separation", "functional_continuity"]
    labels = {"program_purity": "program purity", "program_separation": "program separation",
              "functional_continuity": "functional continuity"}
    frame["order"] = frame.metric.map({value: index for index, value in enumerate(order)})
    frame = frame.sort_values("order")
    y = np.arange(len(frame))
    delta = frame.point_delta.to_numpy(float)
    low = frame.paired_ci_low.to_numpy(float)
    high = frame.paired_ci_high.to_numpy(float)
    colors = np.where(delta >= 0, TEAL, ORANGE)
    fig, ax = plt.subplots(figsize=(89 * MM, 55 * MM))
    ax.axvline(0, color=INK, lw=0.8)
    for index in range(len(frame)):
        ax.errorbar(
            delta[index], y[index],
            xerr=[[delta[index] - low[index]], [high[index] - delta[index]]],
            fmt="o", color=colors[index], markeredgecolor="white", markeredgewidth=0.6,
            elinewidth=1.5, capsize=2.2, capthick=1.0, markersize=5.2, zorder=2,
        )
    for row_y, value in zip(y, delta):
        ax.text(value + (0.009 if value >= 0 else -0.009), row_y, f"{value:+.3f}",
                ha="left" if value >= 0 else "right", va="center", fontsize=6.5)
    ax.set_yticks(y, [labels[value] for value in frame.metric])
    ax.set_xlim(min(-0.11, low.min() - 0.02), max(0.22, high.max() + 0.02))
    ax.set_xlabel("multi-tree minus matched single-tree")
    ax.set_ylabel("")
    ax.grid(axis="x", color="#E8EBEE", lw=0.6)
    export(fig, output, "P11c_multitree_matched_single_tree_deltas")


def p9_absolute_panel(p9: Path, output: Path) -> None:
    frame = pd.read_csv(p9 / "P9_MULTITREE_VS_SINGLETREE.csv")
    names = {
        "multi_tree": "multi-tree",
        "complexity_matched_global": "matched single-tree",
        "native_global": "native single-tree",
    }
    colors = {"multi_tree": BLUE, "complexity_matched_global": GRAY, "native_global": LIGHT}
    metrics = [
        ("functional_continuity", "functional continuity"),
        ("program_separation", "program separation"),
        ("program_purity", "program purity"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(178 * MM, 53 * MM))
    for ax, (metric, label) in zip(axes, metrics):
        for index, row in frame.iterrows():
            y = 2 - index
            ax.hlines(y, 0, row[metric], color="#E2E6EA", lw=1.1, zorder=0)
            ax.scatter(row[metric], y, s=29, color=colors[row.representation], edgecolor="white", linewidth=0.5)
        ax.axvline(0, color=INK, lw=0.7)
        ax.set_yticks([2, 1, 0], [names[value] for value in frame.representation])
        ax.set_xlabel(label)
        ax.grid(axis="x", color="#E8EBEE", lw=0.6)
    axes[1].set_yticklabels([])
    axes[2].set_yticklabels([])
    fig.subplots_adjust(wspace=0.28)
    export(fig, output, "P11d_P9_absolute_primary_scores")


def perturb_panel(p10: Path, output: Path) -> None:
    frame = pd.read_csv(p10 / "P10_PERTURBMAP_PAPER_TABLE.csv")
    frame = frame.set_index("perturbation").loc[["Jak2_KO", "Ifngr2_KO", "Tgfbr2_KO"]].reset_index()
    y = np.arange(len(frame))
    effect = frame.context_adjusted_lesion_effect.to_numpy(float)
    low = frame.hierarchical_bootstrap_ci_low.to_numpy(float)
    high = frame.hierarchical_bootstrap_ci_high.to_numpy(float)
    primary = frame.paper_role.eq("primary_silver_standard").to_numpy()
    fig, ax = plt.subplots(figsize=(89 * MM, 59 * MM))
    ax.axvline(0, color=INK, lw=0.8)
    for idx in range(len(frame)):
        if primary[idx]:
            ax.errorbar(effect[idx], y[idx], xerr=[[effect[idx] - low[idx]], [high[idx] - effect[idx]]],
                        fmt="o", color=BLUE, markeredgecolor="white", markeredgewidth=0.5,
                        elinewidth=1.4, capsize=2.2, markersize=5.2)
        else:
            ax.scatter(effect[idx], y[idx], s=27, facecolor="white", edgecolor=GRAY, linewidth=1.1)
    labels = [
        f"{row.perturbation.replace('_', ' ')}\n{int(row.n_lesions)} lesion{'s' if row.n_lesions != 1 else ''}, "
        f"{int(row.n_independent_mice)} mouse{'s' if row.n_independent_mice != 1 else ''}"
        for row in frame.itertuples(index=False)
    ]
    ax.set_yticks(y, labels)
    ax.set_xlim(-1.2, 2.15)
    ax.set_xlabel("context-adjusted lesion effect")
    ax.set_ylabel("")
    ax.grid(axis="x", color="#E8EBEE", lw=0.6)
    export(fig, output, "P11e_perturbmap_silver_standard")


def consolidated_tables(p8: Path, p9: Path, p10: Path, output: Path) -> None:
    p9_effect = pd.read_csv(p9 / "P9_BIOLOGICAL_EFFECT_SIZES.csv")
    p9_primary = p9_effect[p9_effect.comparison.eq("multi_tree_minus_complexity_matched_global")]
    p10_table = pd.read_csv(p10 / "P10_PERTURBMAP_PAPER_TABLE.csv")
    p8_decision = pd.read_json(p8 / "P8_DECISION.json", typ="series")
    p9_decision = pd.read_json(p9 / "P9_DECISION.json", typ="series")
    rows = [
        {"stage": "P8", "result": "root profile distinction", "estimate": "2/3 root pairs pass", "status": "QUALIFIED_SUPPORT"},
        {"stage": "P8", "result": "branch specialization", "estimate": "7/7 branches pass", "status": "SUPPORTED"},
        {"stage": "P8", "result": "ordered progression", "estimate": "7/7 branches pass", "status": "SUPPORTED"},
        {"stage": "P8", "result": "leave-construction-HVG-out survival", "estimate": f"{float(p8_decision['leave_construction_genes_out_survival_fraction']):.3f}", "status": "SUPPORTED_WITH_LIMITATION"},
    ]
    for row in p9_primary.itertuples(index=False):
        status = "FAVORS_MULTI_TREE" if row.point_delta > 0 else "FAVORS_MATCHED_SINGLE_TREE"
        rows.append({"stage": "P9", "result": row.metric, "estimate": f"{row.point_delta:+.4f} [{row.paired_ci_low:+.4f}, {row.paired_ci_high:+.4f}]", "status": status})
    for row in p10_table.itertuples(index=False):
        rows.append({"stage": "P10", "result": row.perturbation, "estimate": f"{row.context_adjusted_lesion_effect:+.3f} [{row.hierarchical_bootstrap_ci_low:+.3f}, {row.hierarchical_bootstrap_ci_high:+.3f}]", "status": row.paper_role})
    pd.DataFrame(rows).to_csv(output / "P11_MASTER_RESULTS_TABLE.csv", index=False)

    claims = [
        ["partially distinct root-conditioned contexts", "QUALIFIED_SUPPORT", "P8: 2/3 root pairs pass"],
        ["branch-specific biological programs", "SUPPORTED", "P8: 7/7 branches specialize"],
        ["ordered branch-associated functional change", "SUPPORTED", "P8: 7/7 branches have qualifying progression"],
        ["multi-tree improves program separation", "SUPPORTED", "P9 paired CI entirely favorable"],
        ["multi-tree improves program purity", "SUPPORTED", "P9 paired CI entirely favorable"],
        ["multi-tree improves global functional continuity", "CONTRADICTED", "P9 paired CI entirely favors matched single-tree"],
        ["multi-tree is biologically superior overall", "NOT_SUPPORTED", f"P9 decision: {p9_decision['decision']}"],
        ["directional perturbational program concordance", "SUPPORTED_AS_SILVER_STANDARD", "P10 Tgfbr2/Ifngr2 primary contrasts concordant"],
        ["complete causal topology recovery", "NOT_SUPPORTED", "No real-data topology truth; prior oracle gate failed"],
    ]
    pd.DataFrame(claims, columns=["claim", "evidence_status", "basis"]).to_csv(
        output / "P11_CLAIM_EVIDENCE_TABLE.csv", index=False
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--p8-dir", type=Path, required=True)
    parser.add_argument("--p9-dir", type=Path, required=True)
    parser.add_argument("--p10-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    configure()
    root_panel(args.p8_dir, args.output)
    branch_panel(args.p8_dir, args.output)
    p9_delta_panel(args.p9_dir, args.output)
    p9_absolute_panel(args.p9_dir, args.output)
    perturb_panel(args.p10_dir, args.output)
    consolidated_tables(args.p8_dir, args.p9_dir, args.p10_dir, args.output)
    contract = [
        "# P11 figure contract",
        "",
        "Core conclusion: frozen multi-root breast trajectories show strong branch-level biological structure and cleaner program decomposition, but not uniformly stronger functional continuity than a topology-matched single tree.",
        "",
        "Archetype: quantitative grid delivered as independent small panels for later manuscript assembly.",
        "",
        "Evidence chain: P8 root/branch structure -> P9 matched-control trade-off -> P10 external perturbational directional concordance.",
        "",
        "Review risks retained: P9 overall FAIL, incomplete terminal-count matching, one breast section, non-independent panel geometry, and low lesion/mouse counts in Perturb-map.",
        "",
        "Exports: editable SVG/PDF plus 600-dpi TIFF and 300-dpi PNG previews; all source values are in adjacent CSV files.",
    ]
    (args.output / "P11_FIGURE_CONTRACT.md").write_text("\n".join(contract) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
