from __future__ import annotations

import json
from pathlib import Path

import anndata as ad
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
import networkx as nx
import numpy as np
import pandas as pd
import seaborn as sns


ROOT = Path(__file__).resolve().parents[2]
KIT = Path(r"D:\桌面\FYP\BASE_CASCAT\algorithms\unified_eval_kit")
DATASET = KIT / "datasets_multiroot" / "sim_K2_sep.h5ad"
PRED = (
    ROOT
    / "outputs"
    / "unified_tree_internal_refinement"
    / "final_predictions"
    / "adaptive_sequential_causal_potential_msf_tree_internal_refined"
    / "sim_K2_sep.json"
)
SCORES = ROOT / "outputs" / "unified_tree_internal_refinement" / "final_scores_by_dataset.csv"
OUT = ROOT / "outputs" / "sim_K2_sep_tree_process_panels"


PANEL_SIZE = (3.35, 1.85)
BLUE = "#0072B2"
RED = "#D55E00"
GREEN = "#009E73"
PURPLE = "#8172B2"
GRAY = "#9AA3AF"
DARK = "#252A31"


def setup() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="white", context="paper")
    mpl.rcParams.update(
        {
            "figure.dpi": 180,
            "savefig.dpi": 600,
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 7.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.75,
            "axes.titleweight": "bold",
            "legend.frameon": False,
        }
    )


def load_inputs() -> tuple[ad.AnnData, dict, pd.DataFrame]:
    a = ad.read_h5ad(DATASET)
    pred = json.loads(PRED.read_text(encoding="utf-8"))
    score = pd.read_csv(SCORES)
    score = score[score["dataset"].astype(str) == "sim_K2_sep"].copy()
    return a, pred, score


def align_prediction(a: ad.AnnData, pred: dict) -> pd.DataFrame:
    names = list(a.obs_names.astype(str))
    pos = {c: i for i, c in enumerate(names)}
    rows = []
    for cid, pt, branch in zip(pred["cell_ids"], pred["pseudotime"], pred["branch"]):
        i = pos[str(cid)]
        rows.append({"cell_id": str(cid), "idx": i, "pseudotime": float(pt), "pred_branch": str(branch)})
    df = pd.DataFrame(rows).sort_values("idx").reset_index(drop=True)
    df["true_origin"] = np.asarray(a.obs["origin"]).astype(str)
    df["true_branch"] = np.asarray(a.obs["branch"]).astype(str)
    df["x"] = np.asarray(a.obsm["spatial"])[:, 0]
    df["y"] = np.asarray(a.obsm["spatial"])[:, 1]
    return df


def branch_centroids(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby("pred_branch", as_index=False)
        .agg(x=("x", "mean"), y=("y", "mean"), pseudotime=("pseudotime", "mean"), n=("cell_id", "count"))
        .sort_values("pred_branch")
    )


def root_assignment(pred: dict) -> dict[str, str]:
    g = nx.DiGraph()
    g.add_edges_from((str(u), str(v)) for u, v in pred["tree_edges"])
    for r in pred["roots"]:
        g.add_node(str(r))
    assigned: dict[str, str] = {}
    for r in pred["roots"]:
        r = str(r)
        assigned[r] = r
        for d in nx.descendants(g, r):
            assigned[str(d)] = r
    for n in g.nodes:
        assigned.setdefault(str(n), "unassigned")
    return assigned


def save(fig: plt.Figure, stem: str) -> None:
    fig.tight_layout()
    for ext in ("png", "pdf", "svg"):
        fig.savefig(OUT / f"{stem}.{ext}", bbox_inches="tight")
    plt.close(fig)


def clean_axes(ax: plt.Axes) -> None:
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_aspect("equal", adjustable="box")
    ax.tick_params(labelbottom=False, labelleft=False, bottom=False, left=False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_visible(False)
    ax.grid(False)


def panel_a_truth(df: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=PANEL_SIZE)
    palette = {"0": BLUE, "1": RED}
    for origin, sub in df.groupby("true_origin"):
        ax.scatter(sub["x"], sub["y"], s=9, c=palette.get(origin, GRAY), alpha=0.72, linewidths=0, label=f"origin {origin}")
    ax.set_title("A  Ground-truth origins", fontsize=6.8, pad=2)
    ax.legend(loc="upper right", fontsize=6.6, markerscale=1.4)
    clean_axes(ax)
    return fig


def panel_b_branches(df: pd.DataFrame, pred: dict) -> plt.Figure:
    fig, ax = plt.subplots(figsize=PANEL_SIZE)
    branches = sorted(df["pred_branch"].unique())
    colors = sns.color_palette("tab20", n_colors=len(branches))
    cmap = dict(zip(branches, colors))
    for b in branches:
        sub = df[df["pred_branch"] == b]
        ax.scatter(sub["x"], sub["y"], s=8.2, color=cmap[b], alpha=0.66, linewidths=0)
    cent = branch_centroids(df).set_index("pred_branch")
    for i, r in enumerate(pred["roots"]):
        if r in cent.index:
            ax.scatter(cent.loc[r, "x"], cent.loc[r, "y"], marker="*", s=92, color=[BLUE, RED][i % 2], edgecolor="white", linewidth=0.65, zorder=5)
            ax.text(cent.loc[r, "x"], cent.loc[r, "y"], f"  {r}", va="center", fontsize=6.4, weight="bold")
    ax.set_title("B  Predicted branches and roots", fontsize=6.8, pad=2)
    clean_axes(ax)
    return fig


def panel_c_pseudotime(df: pd.DataFrame, pred: dict) -> plt.Figure:
    fig, ax = plt.subplots(figsize=PANEL_SIZE)
    sc = ax.scatter(df["x"], df["y"], s=9, c=df["pseudotime"], cmap="viridis", alpha=0.78, linewidths=0)
    cent = branch_centroids(df).set_index("pred_branch")
    for i, r in enumerate(pred["roots"]):
        if r in cent.index:
            ax.scatter(cent.loc[r, "x"], cent.loc[r, "y"], marker="*", s=82, color="white", edgecolor=DARK, linewidth=0.7, zorder=5)
    cbar = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.02)
    cbar.set_label("predicted pseudotime", fontsize=6.5)
    cbar.ax.tick_params(labelsize=6.2)
    ax.set_title("C  Cell-level pseudotime", fontsize=6.8, pad=2)
    clean_axes(ax)
    return fig


def draw_directed_edges(ax: plt.Axes, cent: pd.DataFrame, edges: list[list[str]], colors: dict[str, str], width: float = 1.3) -> None:
    lookup = cent.set_index("pred_branch")
    for u, v in edges:
        if u not in lookup.index or v not in lookup.index:
            continue
        x1, y1 = float(lookup.loc[u, "x"]), float(lookup.loc[u, "y"])
        x2, y2 = float(lookup.loc[v, "x"]), float(lookup.loc[v, "y"])
        arrow = FancyArrowPatch(
            (x1, y1),
            (x2, y2),
            arrowstyle="-|>",
            mutation_scale=8.5,
            lw=width,
            color=colors.get(u, DARK),
            alpha=0.86,
            shrinkA=4,
            shrinkB=4,
            connectionstyle="arc3,rad=0.04",
            zorder=4,
        )
        ax.add_patch(arrow)


def panel_d_tree(df: pd.DataFrame, pred: dict) -> plt.Figure:
    fig, ax = plt.subplots(figsize=PANEL_SIZE)
    ax.scatter(df["x"], df["y"], s=5.2, color="#D3D7DE", alpha=0.35, linewidths=0)
    cent = branch_centroids(df)
    assignment = root_assignment(pred)
    root_colors = {str(pred["roots"][0]): BLUE, str(pred["roots"][1]): RED, "unassigned": GRAY}
    node_colors = {b: root_colors.get(assignment.get(b, "unassigned"), GREEN) for b in cent["pred_branch"]}
    draw_directed_edges(ax, cent, pred["tree_edges"], node_colors, width=1.45)
    sizes = 13 + 38 * cent["n"] / cent["n"].max()
    ax.scatter(cent["x"], cent["y"], s=sizes, c=[node_colors[b] for b in cent["pred_branch"]], edgecolor="white", linewidth=0.55, zorder=5)
    for r in pred["roots"]:
        sub = cent[cent["pred_branch"] == r]
        if not sub.empty:
            ax.scatter(sub["x"], sub["y"], marker="*", s=98, color=node_colors[r], edgecolor=DARK, linewidth=0.62, zorder=6)
    ax.set_title("D  Directed final tree", fontsize=6.8, pad=2)
    clean_axes(ax)
    return fig


def true_tree_from_adata(a: ad.AnnData) -> nx.DiGraph:
    mn = pd.DataFrame(a.uns["milestone_network"])
    g = nx.DiGraph()
    for _, row in mn.iterrows():
        g.add_edge(str(row.iloc[0]), str(row.iloc[1]))
    return g


def predicted_tree(pred: dict) -> nx.DiGraph:
    g = nx.DiGraph()
    g.add_edges_from((str(u), str(v)) for u, v in pred["tree_edges"])
    for r in pred["roots"]:
        g.add_node(str(r))
    return g


def layered_layout(g: nx.DiGraph, roots: list[str]) -> dict[str, tuple[float, float]]:
    depths = {}
    for r in roots:
        if r not in g:
            continue
        depths[r] = 0
        for n, d in nx.single_source_shortest_path_length(g, r).items():
            depths[n] = min(depths.get(n, d), d)
    for n in g.nodes:
        depths.setdefault(n, 0)
    groups: dict[int, list[str]] = {}
    for n, d in depths.items():
        groups.setdefault(int(d), []).append(n)
    pos = {}
    for d, nodes in sorted(groups.items()):
        nodes = sorted(nodes)
        ys = np.linspace(-0.5 * (len(nodes) - 1), 0.5 * (len(nodes) - 1), len(nodes))
        for n, y in zip(nodes, ys):
            pos[n] = (float(d), float(y))
    return pos


def panel_e_topology(a: ad.AnnData, pred: dict) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(5.3, 2.55))
    gt = true_tree_from_adata(a)
    pg = predicted_tree(pred)
    gt_roots = [str(x) for x in a.uns["roots"]]
    pred_roots = [str(x) for x in pred["roots"]]
    for ax, g, roots, title, color in [
        (axes[0], gt, gt_roots, "True milestone tree", GREEN),
        (axes[1], pg, pred_roots, "Predicted branch tree", PURPLE),
    ]:
        pos = layered_layout(g, roots)
        nx.draw_networkx_edges(g, pos, ax=ax, arrows=True, arrowstyle="-|>", arrowsize=8, edge_color="#535B66", width=1.0)
        node_colors = [RED if n in roots else color for n in g.nodes]
        nx.draw_networkx_nodes(g, pos, ax=ax, node_color=node_colors, node_size=120, edgecolors="white", linewidths=0.6)
        nx.draw_networkx_labels(g, pos, ax=ax, font_size=5.7)
        ax.set_title(title, fontsize=8)
        ax.axis("off")
    fig.suptitle("E  Topology comparison", y=1.04, fontsize=6.8, fontweight="bold")
    return fig


def panel_f_metrics(score: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=PANEL_SIZE)
    row = score.iloc[0]
    metrics = [
        ("Composite", row["composite"]),
        ("Root F1", row["forest_root_F1"]),
        ("PT SR", row["forest_pt_SR"]),
        ("Direction", row["forest_dir"]),
    ]
    labels, values = zip(*metrics)
    colors = [PURPLE, BLUE, GREEN, RED]
    ax.bar(np.arange(len(values)), values, color=colors, width=0.62)
    ax.set_xticks(np.arange(len(values)))
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("score", fontsize=7)
    ax.tick_params(axis="both", labelsize=6.8)
    for i, v in enumerate(values):
        ax.text(i, float(v) + 0.025, f"{float(v):.2f}", ha="center", va="bottom", fontsize=7)
    ax.set_title("F  Unified scores for sim_K2_sep", fontsize=6.8, pad=2)
    ax.grid(axis="y", color="#E7EAF0", linewidth=0.7)
    return fig


def composite_figure(a: ad.AnnData, pred: dict, df: pd.DataFrame, score: pd.DataFrame) -> None:
    """
    Final manuscript synthetic validation figure.

    a Ground-truth origins
    b Predicted branches and roots
    c Cell-level pseudotime
    d Directed trajectory tree
    e Ground-truth and predicted topology
    """

    fig = plt.figure(figsize=(7.35, 6.65), facecolor="white")

    gs = fig.add_gridspec(
        3,
        2,
        height_ratios=[1.0, 1.0, 0.86],
        hspace=0.26,
        wspace=0.16,
        left=0.045,
        right=0.98,
        top=0.925,
        bottom=0.035,
    )

    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])
    ax_e = fig.add_subplot(gs[2, :])

    # --------------------------------------------------------
    # a Ground-truth origins
    # --------------------------------------------------------

    palette = {"0": BLUE, "1": RED}

    for origin, sub in df.groupby("true_origin"):
        ax_a.scatter(
            sub["x"],
            sub["y"],
            s=7.2,
            c=palette.get(origin, GRAY),
            alpha=0.70,
            linewidths=0,
            label=f"Origin {origin}",
        )

    ax_a.set_title(
        "a  Ground-truth origins",
        loc="left",
        fontsize=8.7,
        fontweight="bold",
        pad=5,
    )

    ax_a.legend(
        loc="upper right",
        fontsize=6.2,
        markerscale=1.25,
    )

    clean_axes(ax_a)

    # --------------------------------------------------------
    # b Predicted branches and roots
    # --------------------------------------------------------

    branches = sorted(df["pred_branch"].unique())

    colors = sns.color_palette(
        "tab20",
        n_colors=len(branches),
    )

    cmap = dict(zip(branches, colors))

    for branch in branches:
        sub = df[df["pred_branch"] == branch]

        ax_b.scatter(
            sub["x"],
            sub["y"],
            s=6.6,
            color=cmap[branch],
            alpha=0.62,
            linewidths=0,
        )

    cent = branch_centroids(df).set_index(
        "pred_branch"
    )

    for i, root in enumerate(pred["roots"]):

        if root not in cent.index:
            continue

        ax_b.scatter(
            cent.loc[root, "x"],
            cent.loc[root, "y"],
            marker="*",
            s=82,
            color=[BLUE, RED][i % 2],
            edgecolor="white",
            linewidth=0.65,
            zorder=5,
        )

        ax_b.text(
            cent.loc[root, "x"],
            cent.loc[root, "y"],
            f"  {root}",
            va="center",
            fontsize=5.9,
            fontweight="bold",
        )

    ax_b.set_title(
        "b  Predicted branches and roots",
        loc="left",
        fontsize=8.7,
        fontweight="bold",
        pad=5,
    )

    clean_axes(ax_b)

    # --------------------------------------------------------
    # c Cell-level pseudotime
    # --------------------------------------------------------

    sc = ax_c.scatter(
        df["x"],
        df["y"],
        s=7.2,
        c=df["pseudotime"],
        cmap="viridis",
        alpha=0.76,
        linewidths=0,
    )

    ax_c.set_title(
        "c  Cell-level pseudotime",
        loc="left",
        fontsize=8.7,
        fontweight="bold",
        pad=5,
    )

    clean_axes(ax_c)

    cbar = fig.colorbar(
        sc,
        ax=ax_c,
        fraction=0.042,
        pad=0.025,
    )

    cbar.set_label(
        "Predicted pseudotime",
        fontsize=6.5,
    )

    cbar.ax.tick_params(
        labelsize=6.0,
    )

    # --------------------------------------------------------
    # d Directed trajectory tree
    # --------------------------------------------------------

    ax_d.scatter(
        df["x"],
        df["y"],
        s=4.5,
        color="#D3D7DE",
        alpha=0.32,
        linewidths=0,
    )

    cent2 = branch_centroids(df)

    assignment = root_assignment(pred)

    root_colors = {
        str(pred["roots"][0]): BLUE,
        str(pred["roots"][1]): RED,
        "unassigned": GRAY,
    }

    node_colors = {
        branch: root_colors.get(
            assignment.get(
                branch,
                "unassigned",
            ),
            GREEN,
        )
        for branch in cent2["pred_branch"]
    }

    draw_directed_edges(
        ax_d,
        cent2,
        pred["tree_edges"],
        node_colors,
        width=1.35,
    )

    ax_d.scatter(
        cent2["x"],
        cent2["y"],
        s=21,
        c=[
            node_colors[b]
            for b in cent2["pred_branch"]
        ],
        edgecolor="white",
        linewidth=0.5,
        zorder=5,
    )

    for root in pred["roots"]:

        sub = cent2[
            cent2["pred_branch"] == root
        ]

        if sub.empty:
            continue

        ax_d.scatter(
            sub["x"],
            sub["y"],
            marker="*",
            s=88,
            color=node_colors[root],
            edgecolor=DARK,
            linewidth=0.6,
            zorder=6,
        )

    ax_d.set_title(
        "d  Directed trajectory tree",
        loc="left",
        fontsize=8.7,
        fontweight="bold",
        pad=5,
    )

    clean_axes(ax_d)

    # --------------------------------------------------------
    # e Ground-truth and predicted topology
    # --------------------------------------------------------

    gt = true_tree_from_adata(a)
    pg = predicted_tree(pred)

    ax_e.set_title(
        "e  Ground-truth and predicted topology",
        loc="left",
        fontsize=8.7,
        fontweight="bold",
        pad=5,
    )

    ax_e.axis("off")

    inset_true = ax_e.inset_axes(
        [0.06, 0.00, 0.40, 0.88]
    )

    inset_pred = ax_e.inset_axes(
        [0.54, 0.00, 0.40, 0.88]
    )

    configs = [
        (
            inset_true,
            gt,
            [str(x) for x in a.uns["roots"]],
            "Ground truth",
            GREEN,
        ),
        (
            inset_pred,
            pg,
            [str(x) for x in pred["roots"]],
            "Predicted",
            PURPLE,
        ),
    ]

    for ax, graph, roots, title, color in configs:

        pos = layered_layout(
            graph,
            roots,
        )

        nx.draw_networkx_edges(
            graph,
            pos,
            ax=ax,
            arrows=True,
            arrowstyle="-|>",
            arrowsize=7,
            edge_color="#535B66",
            width=0.9,
        )

        nx.draw_networkx_nodes(
            graph,
            pos,
            ax=ax,
            node_color=[
                RED if node in roots
                else color
                for node in graph.nodes
            ],
            node_size=78,
            edgecolors="white",
            linewidths=0.5,
        )

        nx.draw_networkx_labels(
            graph,
            pos,
            ax=ax,
            font_size=4.8,
        )

        ax.set_title(
            title,
            fontsize=7.0,
            fontweight="bold",
        )

        ax.axis("off")

    fig.suptitle(
        "Synthetic validation of multiroot trajectory construction",
        fontsize=11.2,
        fontweight="bold",
        y=0.985,
    )

    out_stem = OUT / "Figure_synthetic_multiroot_validation_final"

    for ext in ("png", "pdf", "svg"):
        fig.savefig(
            out_stem.with_suffix(f".{ext}"),
            bbox_inches="tight",
            facecolor="white",
        )

    plt.close(fig)

    print(
        "[SYNTHETIC]",
        out_stem.with_suffix(".png"),
    )


def write_manifest(score: pd.DataFrame, pred: dict) -> None:
    rows = [
        {"panel": "A", "file_stem": "A_ground_truth_origins", "content": "Ground-truth spatial origins from h5ad obs['origin']."},
        {"panel": "B", "file_stem": "B_predicted_branches_roots", "content": "Predicted branch assignment and roots from final NicheForest JSON."},
        {"panel": "C", "file_stem": "C_predicted_pseudotime", "content": "Cell-level predicted pseudotime from final NicheForest JSON."},
        {"panel": "D", "file_stem": "D_directed_final_tree", "content": "Directed predicted branch tree over spatial coordinates."},
        {"panel": "E", "file_stem": "E_true_vs_predicted_topology", "content": "True milestone network versus predicted branch tree."},
        {"panel": "F", "file_stem": "F_unified_scores", "content": "Unified score inset for sim_K2_sep."},
        {"panel": "A-F", "file_stem": "sim_K2_sep_tree_process_composite_A_F", "content": "Composite overview figure."},
    ]
    pd.DataFrame(rows).to_csv(OUT / "SIM_K2_SEP_TREE_PROCESS_MANIFEST.csv", index=False, encoding="utf-8-sig")
    summary = {
        "dataset": "sim_K2_sep",
        "dataset_h5ad": str(DATASET),
        "prediction_json": str(PRED),
        "roots": pred["roots"],
        "n_tree_edges": len(pred["tree_edges"]),
        "scores": score.iloc[0].to_dict(),
    }
    (OUT / "SIM_K2_SEP_TREE_PROCESS_SUMMARY.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def main() -> None:
    setup()
    a, pred, score = load_inputs()
    df = align_prediction(a, pred)
    save(panel_a_truth(df), "A_ground_truth_origins")
    save(panel_b_branches(df, pred), "B_predicted_branches_roots")
    save(panel_c_pseudotime(df, pred), "C_predicted_pseudotime")
    save(panel_d_tree(df, pred), "D_directed_final_tree")
    save(panel_e_topology(a, pred), "E_true_vs_predicted_topology")
    save(panel_f_metrics(score), "F_unified_scores")
    composite_figure(a, pred, df, score)
    write_manifest(score, pred)
    print(f"wrote sim_K2_sep tree-process panels to {OUT}")


if __name__ == "__main__":
    main()
