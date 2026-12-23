from __future__ import annotations

import math
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch
import networkx as nx
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
OUT_BASE = ROOT / "outputs" / "unified_tree_internal_refinement" / "paper_style_visuals"
OUT = OUT_BASE / "additional_figures"
REL = ROOT / "outputs" / "v7_8_1_no_response_label_sensitivity_audit"
REL_FROZEN = ROOT / "outputs" / "v7_8_1_exact_mapping_generic_relation_layer_FROZEN"
TREE79 = ROOT / "outputs" / "v7_9_0_relation_refined_tree_candidate"


COL = {
    "orange": "#D55E00",
    "blue": "#0072B2",
    "sky": "#56B4E9",
    "green": "#009E73",
    "purple": "#8172B2",
    "pink": "#CC79A7",
    "gray": "#68707A",
    "light": "#F4F6F8",
    "line": "#2D333A",
    "warn": "#E69F00",
}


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


def rounded_box(ax, xy, w, h, text, fc, ec="#FFFFFF", fontsize=9, weight="bold") -> None:
    box = FancyBboxPatch(
        xy,
        w,
        h,
        boxstyle="round,pad=0.018,rounding_size=0.025",
        linewidth=1.2,
        facecolor=fc,
        edgecolor=ec,
    )
    ax.add_patch(box)
    ax.text(xy[0] + w / 2, xy[1] + h / 2, text, ha="center", va="center", fontsize=fontsize, fontweight=weight)


def arrow(ax, a, b, color="#555555", lw=1.4, rad=0.0) -> None:
    ax.add_patch(
        FancyArrowPatch(
            a,
            b,
            arrowstyle="-|>",
            mutation_scale=12,
            linewidth=lw,
            color=color,
            connectionstyle=f"arc3,rad={rad}",
        )
    )


def figure1_method_overview() -> None:
    fig = plt.figure(figsize=(14.8, 8.2))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.2, 1.0, 1.0], height_ratios=[1, 1], wspace=0.28, hspace=0.35)
    ax_a = fig.add_subplot(gs[:, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 2])
    ax_d = fig.add_subplot(gs[1, 1:])
    for ax in [ax_a, ax_b, ax_c, ax_d]:
        ax.set_axis_off()

    # Panel A: workflow
    ax_a.set_title("A  Method workflow", loc="left", fontsize=13)
    steps = [
        ("Cells\nspatial + expression", "#DDEAF7"),
        ("Metacells\nformal node universe", "#E8F4EF"),
        ("AMCP roots\nsource-region discovery", "#FCE4D6"),
        ("A0 forests\nroot-conditioned MST", "#EFE8F7"),
        ("Relation layer\nrobust cross-tree links", "#FFF2CC"),
        ("Operational prior\nbranch reweighting only", "#EADBE8"),
    ]
    y = 0.88
    centers = []
    for label, color in steps:
        rounded_box(ax_a, (0.18, y - 0.055), 0.64, 0.09, label, color, fontsize=8.8)
        centers.append((0.50, y - 0.01))
        y -= 0.15
    for p, q in zip(centers[:-1], centers[1:]):
        arrow(ax_a, (p[0], p[1] - 0.06), (q[0], q[1] + 0.06), color="#60656D")
    ax_a.text(0.50, 0.02, "A0 topology is retained unless guarded audits pass.", ha="center", fontsize=8, color="#555555")
    ax_a.set_xlim(0, 1)
    ax_a.set_ylim(0, 1)

    # Panel B: object semantics
    ax_b.set_title("B  Three-layer final object", loc="left", fontsize=13)
    rounded_box(ax_b, (0.06, 0.68), 0.30, 0.16, "A0 internal\ntree edges", "#E8F4EF")
    rounded_box(ax_b, (0.58, 0.68), 0.30, 0.16, "Cross-tree\nrelations", "#FFF2CC")
    rounded_box(ax_b, (0.32, 0.23), 0.32, 0.16, "Operational\nbranch prior", "#EADBE8")
    arrow(ax_b, (0.36, 0.70), (0.58, 0.74), COL["green"], 1.6, rad=-0.15)
    arrow(ax_b, (0.73, 0.68), (0.55, 0.39), COL["warn"], 1.6, rad=-0.08)
    arrow(ax_b, (0.32, 0.31), (0.24, 0.68), COL["purple"], 1.2, rad=-0.15)
    ax_b.text(0.50, 0.06, "Relations reweight receiver branches;\nthey do not create/delete A0 edges.", ha="center", fontsize=8.5)
    ax_b.set_xlim(0, 1)
    ax_b.set_ylim(0, 1)

    # Panel C: miniature graph
    ax_c.set_title("C  Root systems and relations", loc="left", fontsize=13)
    g = nx.DiGraph()
    for root in ["R1", "R2", "R3"]:
        for i in range(4):
            g.add_node(f"{root}_{i}", root=root)
        g.add_edges_from([(f"{root}_0", f"{root}_1"), (f"{root}_1", f"{root}_2"), (f"{root}_1", f"{root}_3")])
    pos = {
        "R1_0": (0.15, 0.80), "R1_1": (0.25, 0.65), "R1_2": (0.18, 0.48), "R1_3": (0.34, 0.48),
        "R2_0": (0.58, 0.82), "R2_1": (0.66, 0.64), "R2_2": (0.56, 0.48), "R2_3": (0.76, 0.48),
        "R3_0": (0.40, 0.28), "R3_1": (0.48, 0.14), "R3_2": (0.36, 0.02), "R3_3": (0.60, 0.02),
    }
    nx.draw_networkx_edges(g, pos, ax=ax_c, arrows=True, arrowstyle="-|>", edge_color="#6F7782", width=1.1)
    nx.draw_networkx_nodes(g, pos, ax=ax_c, node_color="#DDEAF7", edgecolors="#2D333A", node_size=270)
    for a, b in [("R1_3", "R2_2"), ("R2_3", "R3_0"), ("R3_2", "R1_2")]:
        arrow(ax_c, pos[a], pos[b], color=COL["orange"], lw=1.8, rad=0.22)
    ax_c.text(0.50, 0.94, "orange = robust cross-tree relation", ha="center", fontsize=8.3, color=COL["orange"])
    ax_c.set_xlim(0, 1)
    ax_c.set_ylim(-0.05, 1)

    # Panel D: summary cards
    ax_d.set_title("D  Final object scale and decisions", loc="left", fontsize=13)
    cards = [
        ("7", "datasets", "#DDEAF7"),
        ("20", "root-conditioned\nsystems", "#E8F4EF"),
        ("45,034", "A0 internal\nedges", "#EFE8F7"),
        ("447", "formal connected\ncomponents", "#F4F6F8"),
        ("5", "sensitivity-robust\nrelation keys", "#FFF2CC"),
        ("0", "accepted relation-\nrefined topology changes", "#FCE4D6"),
    ]
    positions = [(0.05, 0.56), (0.37, 0.56), (0.69, 0.56), (0.05, 0.20), (0.37, 0.20), (0.69, 0.20)]
    for (x, y), (num, lab, color) in zip(positions, cards):
        rounded_box(ax_d, (x, y), 0.25, 0.26, f"{num}\n{lab}", color, fontsize=8.5)
    ax_d.text(
        0.50,
        0.03,
        "Component count is a formal connected-component statistic, not a trajectory-count claim.",
        ha="center",
        fontsize=8.5,
        color="#555555",
    )
    ax_d.set_xlim(0, 1)
    ax_d.set_ylim(0, 1)

    fig.suptitle("Figure 1 draft: NicheForest method framework and final coupled object", fontsize=16, fontweight="bold")
    fig.savefig(OUT / "figure1_method_framework_draft.png", bbox_inches="tight")
    fig.savefig(OUT / "figure1_method_framework_draft.pdf", bbox_inches="tight")
    plt.close(fig)


def relation_key(df: pd.DataFrame) -> pd.Series:
    return df["dataset"].astype(str) + "|" + df["relation_type"].astype(str) + "|" + df["source_root"].astype(str) + "|" + df["receiver_root"].astype(str)


def figure4_relation_layer() -> None:
    mode_df = pd.read_csv(REL / "RELATION_LABEL_MODE_COMPARISON.csv")
    edges = pd.read_csv(REL / "PAPER_CORRECTED_RELATION_EDGES.csv")
    robust = pd.read_csv(REL / "PAPER_ROBUST_RELATION_KEYS.csv")
    heldout = mode_df[mode_df["mode"].eq("corrected_primary_support")].copy()
    heldout["key"] = relation_key(heldout)
    edges["key"] = relation_key(edges)
    robust["key"] = relation_key(robust)
    ev = edges.merge(
        heldout[["key", "heldout_delta_rmse", "source_permutation_p", "spatial_permutation_p", "conditional_empirical_p"]],
        on="key",
        how="left",
    )
    ev["label"] = ev["dataset"] + "\n" + ev["source_root"] + "->" + ev["receiver_root"]
    ev["neglog_q"] = -np.log10(ev["qvalue"].clip(lower=1e-12))
    ev["effect_mag"] = ev["raw_relation_score"].abs()

    fig = plt.figure(figsize=(15.0, 10.2))
    gs = fig.add_gridspec(2, 2, wspace=0.34, hspace=0.56)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    # A: UpSet-like intersection
    modes = ["as_run_firstargmax", "corrected_primary_support", "reversed_firstargmax"]
    mode_labels = ["as-run", "corrected", "reversed"]
    sets = {}
    for mode in modes:
        sub = mode_df[mode_df["mode"].eq(mode) & mode_df["candidate_selected"].astype(bool)]
        sets[mode] = set(relation_key(sub))
    combos = []
    for mask in [(1, 1, 1), (1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (1, 0, 1), (0, 1, 1)]:
        current = set.intersection(*(sets[m] for m, keep in zip(modes, mask) if keep))
        for m, keep in zip(modes, mask):
            if not keep:
                current -= sets[m]
        combos.append({"mask": mask, "count": len(current)})
    combos = [c for c in combos if c["count"] > 0]
    x = np.arange(len(combos))
    ax_a.bar(x, [c["count"] for c in combos], color=COL["orange"], width=0.65)
    ax_a.set_title("A  Relation label-mode intersection", loc="left", fontsize=12)
    ax_a.set_ylabel("Candidate relation keys")
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(["" for _ in x])
    ax_a.grid(axis="y", color="#E5E7EB", linewidth=0.8)
    dot_y = [-0.55, -1.05, -1.55]
    for row, lab in enumerate(mode_labels):
        ax_a.text(-0.78, dot_y[row], lab, ha="right", va="center", fontsize=8)
    for i, combo in enumerate(combos):
        for row, keep in enumerate(combo["mask"]):
            ax_a.scatter(i, dot_y[row], s=44, color=COL["line"] if keep else "#D0D5DA")
        ys = [dot_y[r] for r, keep in enumerate(combo["mask"]) if keep]
        if len(ys) > 1:
            ax_a.plot([i, i], [min(ys), max(ys)], color=COL["line"], linewidth=1)
        ax_a.text(i, combo["count"] + 0.25, str(combo["count"]), ha="center", fontsize=8, fontweight="bold")
    ax_a.set_ylim(-1.85, max(c["count"] for c in combos) + 1.5)
    ax_a.set_yticks(range(0, max(c["count"] for c in combos) + 2))

    # B: evidence bubble heatmap
    metrics = [
        ("weighted_relation_score", "weighted\nscore"),
        ("neglog_q", "-log10 q"),
        ("heldout_delta_rmse", "held-out\ndelta RMSE"),
        ("source_permutation_p", "source\nperm p"),
        ("spatial_permutation_p", "spatial\nperm p"),
        ("conditional_empirical_p", "network\ncond p"),
    ]
    plot = ev.sort_values(["dataset", "source_root", "receiver_root"]).reset_index(drop=True)
    for yi, row in plot.iterrows():
        for xi, (metric, _) in enumerate(metrics):
            val = row.get(metric, np.nan)
            if not np.isfinite(val):
                ax_b.scatter(xi, yi, s=30, facecolors="none", edgecolors="#B7BDC5", linewidths=0.8)
                continue
            if metric.endswith("_p"):
                color_val = -np.log10(max(val, 1e-12))
                size = 120 * min(color_val / 2.5, 1.0) + 20
            elif metric == "heldout_delta_rmse":
                color_val = max(0, -val) * 20
                size = 80 + 220 * min(abs(val) / 0.04, 1.0)
            else:
                color_val = val
                size = 80 + 220 * min(abs(val), 1.0)
            ax_b.scatter(xi, yi, s=size, c=[color_val], cmap="YlOrRd", vmin=0, vmax=4, edgecolors="#333333", linewidths=0.4)
    ax_b.set_title("B  Evidence matrix for retained relations", loc="left", fontsize=12)
    ax_b.set_xticks(range(len(metrics)))
    ax_b.set_xticklabels([m[1] for m in metrics], fontsize=8)
    ax_b.set_yticks(range(len(plot)))
    ax_b.set_yticklabels(plot["label"], fontsize=8)
    ax_b.set_xlim(-0.6, len(metrics) - 0.4)
    ax_b.set_ylim(len(plot) - 0.5, -0.5)
    ax_b.grid(color="#ECEFF3", linewidth=0.7)

    # C: effect-size forest plot
    plot_c = ev.sort_values("weighted_relation_score", ascending=True).reset_index(drop=True)
    y = np.arange(len(plot_c))
    ax_c.axvline(0, color="#2D333A", linewidth=0.9)
    ax_c.hlines(y, 0, plot_c["weighted_relation_score"], color="#B7BDC5", linewidth=2)
    ax_c.scatter(plot_c["weighted_relation_score"], y, s=80 + 300 * plot_c["raw_relation_score"].abs(), color=COL["orange"], edgecolors="#333333", linewidths=0.5)
    for yi, q in zip(y, plot_c["qvalue"]):
        ax_c.text(plot_c["weighted_relation_score"].iloc[yi] + 0.025, yi, f"q={q:.3g}", va="center", fontsize=7)
    ax_c.set_yticks(y)
    ax_c.set_yticklabels(plot_c["label"], fontsize=8)
    ax_c.set_xlabel("Weighted relation score")
    ax_c.set_title("C  Relation effect-size summary", loc="left", fontsize=12)
    ax_c.set_xlim(0, max(0.9, plot_c["weighted_relation_score"].max() + 0.18))
    ax_c.grid(axis="x", color="#E5E7EB", linewidth=0.8)

    # D: program-label stability
    prog = robust.sort_values(["dataset", "source_root", "receiver_root"]).copy()
    prog["label"] = prog["dataset"] + "\n" + prog["source_root"] + "->" + prog["receiver_root"]
    color_map = {True: COL["green"], False: COL["warn"]}
    ax_d.barh(np.arange(len(prog)), [1] * len(prog), color=[color_map[bool(x)] for x in prog["exploratory_program_stable"]], height=0.50)
    ax_d.set_yticks(np.arange(len(prog)))
    ax_d.set_yticklabels(prog["label"], fontsize=8)
    ax_d.set_xlim(0, 1)
    ax_d.set_xticks([])
    for i, row in prog.iterrows():
        ax_d.text(0.03, i, str(row["exploratory_programs_across_modes"]), va="center", fontsize=8, color="#1F2933")
    ax_d.set_title("D  Program-label stability across modes", loc="left", fontsize=12)
    ax_d.legend(
        handles=[
            Patch(facecolor=COL["green"], label="stable program"),
            Patch(facecolor=COL["warn"], label="relation stable, program label unstable"),
        ],
        frameon=False,
        fontsize=7.5,
        loc="upper right",
    )

    fig.suptitle("Figure 4 draft: relation-layer robustness and evidence", fontsize=16, fontweight="bold")
    fig.savefig(OUT / "figure4_relation_layer_draft.png", bbox_inches="tight")
    fig.savefig(OUT / "figure4_relation_layer_draft.pdf", bbox_inches="tight")
    plt.close(fig)


def figure5_operational_prior() -> None:
    pri = pd.read_csv(REL / "PAPER_CORRECTED_OPERATIONAL_BRANCH_PRIORS.csv")
    frozen = pd.read_csv(REL_FROZEN / "FINAL_OPERATIONAL_BRANCH_PRIORS.csv")
    for df in [pri, frozen]:
        df["label"] = df["dataset"] + "\n" + df["source_root"] + "->" + df["receiver_root"]
        df["delta_transition_probability"] = df["transition_probability_after"] - df["transition_probability_before"]
        df["delta_branch_score"] = df["branch_score_after"] - df["branch_score_before"]
    fig = plt.figure(figsize=(14.5, 8.8))
    gs = fig.add_gridspec(2, 2, wspace=0.32, hspace=0.42)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    plot = pri.sort_values("delta_transition_probability", ascending=True).reset_index(drop=True)
    y = np.arange(len(plot))
    for i, row in plot.iterrows():
        ax_a.plot([row["transition_probability_before"], row["transition_probability_after"]], [i, i], color="#B7BDC5", linewidth=2)
        ax_a.scatter(row["transition_probability_before"], i, color="#8C8C8C", s=55, label="A0" if i == 0 else None, zorder=3)
        ax_a.scatter(row["transition_probability_after"], i, color=COL["orange"], s=65, label="corrected prior" if i == 0 else None, zorder=3)
    ax_a.set_yticks(y)
    ax_a.set_yticklabels(plot["label"], fontsize=8)
    ax_a.set_xlabel("Affected branch transition probability")
    ax_a.set_title("A  A0 vs corrected branch allocation", loc="left", fontsize=12)
    ax_a.legend(frameon=False, fontsize=8, loc="lower right")
    ax_a.grid(axis="x", color="#E5E7EB", linewidth=0.8)

    ax_b.barh(y, plot["delta_transition_probability"], color=COL["orange"], alpha=0.86)
    ax_b.set_yticks(y)
    ax_b.set_yticklabels(plot["label"], fontsize=8)
    ax_b.axvline(0, color="#333333", linewidth=0.9)
    ax_b.set_xlabel("delta branch transition probability")
    ax_b.set_title("B  Operational effect size", loc="left", fontsize=12)
    for i, val in enumerate(plot["delta_transition_probability"]):
        ax_b.text(val + 0.006, i, f"{val:+.3f}", va="center", fontsize=8)
    ax_b.grid(axis="x", color="#E5E7EB", linewidth=0.8)

    plot_c = frozen.sort_values("transition_probability_change", ascending=True).reset_index(drop=True)
    yy = np.arange(len(plot_c))
    ax_c.barh(yy, plot_c["transition_probability_change"], color=COL["pink"], alpha=0.88)
    ax_c.set_yticks(yy)
    ax_c.set_yticklabels(plot_c["dataset"] + "\n" + plot_c["source_root"] + "->" + plot_c["receiver_root"], fontsize=8)
    ax_c.set_xlabel("Transition probability change")
    ax_c.set_title("C  Frozen operational prior magnitude", loc="left", fontsize=12)
    ax_c.grid(axis="x", color="#E5E7EB", linewidth=0.8)

    sc = ax_d.scatter(
        frozen["weighted_relation_score"],
        frozen["terminal_fate_L1_change"],
        s=70 + 420 * frozen["transition_probability_change"].abs(),
        c=frozen["transition_probability_change"],
        cmap="YlOrRd",
        edgecolors="#333333",
        linewidths=0.5,
    )
    for _, row in frozen.iterrows():
        ax_d.text(row["weighted_relation_score"] + 0.006, row["terminal_fate_L1_change"], row["dataset"].replace("xenium_", "x_"), fontsize=7)
    ax_d.set_xlabel("Weighted relation score")
    ax_d.set_ylabel("Terminal fate L1 change")
    ax_d.set_title("D  Prior strength vs fate-level impact", loc="left", fontsize=12)
    ax_d.grid(color="#E5E7EB", linewidth=0.8)
    cbar = fig.colorbar(sc, ax=ax_d, fraction=0.045, pad=0.02)
    cbar.set_label("delta transition probability")

    fig.suptitle("Figure 5 draft: operational branch-prior effects", fontsize=16, fontweight="bold")
    fig.savefig(OUT / "figure5_operational_branch_prior_draft.png", bbox_inches="tight")
    fig.savefig(OUT / "figure5_operational_branch_prior_draft.pdf", bbox_inches="tight")
    plt.close(fig)


def figure_s7_topology_audit() -> None:
    sens = pd.read_csv(TREE79 / "LAMBDA_SENSITIVITY_BY_ROOT.csv")
    stress = pd.read_csv(TREE79 / "STRESS_LAMBDA_NULL_SUMMARY.csv")
    final = pd.read_csv(TREE79 / "A0_TO_RELATION_REFINED_TOPOLOGY_CHANGES.csv")

    fig = plt.figure(figsize=(14.6, 8.6))
    gs = fig.add_gridspec(2, 2, wspace=0.30, hspace=0.40)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    # A: lambda sensitivity
    for (dataset, root), sub in sens.groupby(["dataset", "root_id"]):
        label = f"{dataset}/{root}"
        alpha = 0.32
        lw = 1.1
        if sub["added_edges"].max() > 0 or sub["removed_edges"].max() > 0:
            alpha = 0.85
            lw = 2.0
        changed = sub["added_edges"] + sub["removed_edges"]
        ax_a.plot(sub["lambda"], changed, color=COL["orange"], alpha=alpha, linewidth=lw)
        ax_a.scatter(sub["lambda"], changed, color=COL["orange"], alpha=0.18, s=12)
    ax_a.set_xlabel("lambda")
    ax_a.set_ylabel("Changed edges")
    ax_a.set_title("S7A  Relation-coupling sensitivity", loc="left", fontsize=12)
    ax_a.grid(color="#E5E7EB", linewidth=0.8)

    # B: null threshold view
    plot = stress.copy()
    plot["label"] = plot["dataset"] + "/" + plot["root_id"] + "\nlambda=" + plot["lambda"].astype(str)
    plot = plot.sort_values(["lambda", "relation_objective_gain"], ascending=[True, False]).reset_index(drop=True)
    colors = [COL["orange"] if bool(x) else "#AAB2BD" for x in plot["topology_changed"]]
    ax_b.scatter(plot["relation_objective_gain"], np.arange(len(plot)), c=colors, s=55, edgecolors="#333333", linewidths=0.35)
    ax_b.set_yticks(np.arange(len(plot)))
    ax_b.set_yticklabels(plot["label"], fontsize=7)
    ax_b.axvline(0, color="#333333", linewidth=0.8)
    ax_b.set_xlabel("Observed relation-objective gain")
    ax_b.set_title("S7B  Stress candidates vs focused-null audit", loc="left", fontsize=12)
    for i, row in plot.iterrows():
        txt = "null n/a" if not np.isfinite(row["null_percentile"]) else f"null pct={row['null_percentile']:.2g}"
        ax_b.text(row["relation_objective_gain"] + 0.00005, i, txt, va="center", fontsize=6.8)
    ax_b.grid(axis="x", color="#E5E7EB", linewidth=0.8)

    # C: representative GSE245582/C08 stress curve
    rep = stress[stress["dataset"].eq("GSE245582") & stress["root_id"].eq("C08")].sort_values("lambda")
    if not rep.empty:
        ax_c.plot(rep["lambda"], rep["added_edges"], marker="o", color=COL["orange"], label="added")
        ax_c.plot(rep["lambda"], rep["removed_edges"], marker="o", color=COL["purple"], label="removed")
        ax_c.plot(rep["lambda"], 1 - rep["edge_jaccard"], marker="s", color=COL["gray"], label="1 - edge Jaccard")
    ax_c.set_xlabel("stress lambda")
    ax_c.set_title("S7C  Example: GSE245582/C08 can be forced to change", loc="left", fontsize=12)
    ax_c.legend(frameon=False, fontsize=8)
    ax_c.grid(color="#E5E7EB", linewidth=0.8)

    # D: final accepted decision table
    counts = pd.Series(
        {
            "root systems": len(final),
            "topology changed\nat guarded lambda=0.25": int(final["topology_changed"].sum()),
            "null passed": int((final["null_relation_objective_gain_percentile"].fillna(0) >= 0.95).sum()),
            "accepted final\ncandidate": int(final["accepted_candidate_tree"].sum()),
        }
    )
    ax_d.bar(range(len(counts)), counts.values, color=[COL["blue"], COL["warn"], COL["purple"], COL["green"]], alpha=0.86)
    ax_d.set_xticks(range(len(counts)))
    ax_d.set_xticklabels(counts.index, rotation=20, ha="right", fontsize=8)
    for i, val in enumerate(counts.values):
        ax_d.text(i, val + 0.35, str(int(val)), ha="center", fontweight="bold")
    ax_d.set_ylim(0, max(counts.values) + 4)
    ax_d.set_title("S7D  Final acceptance decision", loc="left", fontsize=12)
    ax_d.text(
        0.34,
        0.88,
        "Decision: retain A0; no relation-refined topology accepted.",
        transform=ax_d.transAxes,
        fontsize=8.5,
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.82, pad=2),
    )
    ax_d.grid(axis="y", color="#E5E7EB", linewidth=0.8)

    fig.suptitle("Supplementary Figure S7 draft: guarded relation-refined topology audit", fontsize=16, fontweight="bold")
    fig.savefig(OUT / "figureS7_relation_refined_topology_audit_draft.png", bbox_inches="tight")
    fig.savefig(OUT / "figureS7_relation_refined_topology_audit_draft.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    setup_style()
    figure1_method_overview()
    figure4_relation_layer()
    figure5_operational_prior()
    figure_s7_topology_audit()
    lines = [
        "# Additional Paper Figure Drafts",
        "",
        "- `figure1_method_framework_draft.png`: method overview and final coupled object.",
        "- `figure4_relation_layer_draft.png`: relation-layer robustness and evidence.",
        "- `figure5_operational_branch_prior_draft.png`: operational branch-prior effects.",
        "- `figureS7_relation_refined_topology_audit_draft.png`: guarded topology-refinement audit.",
        "",
        "These are draft visualizations for manuscript planning. They avoid a single artificial overall score and separate structural accuracy, relation evidence, operational effects, and topology-audit decisions.",
    ]
    (OUT / "ADDITIONAL_FIGURES_README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote additional figure drafts to {OUT}")


if __name__ == "__main__":
    main()
