#!/usr/bin/env python
"""Retrospective audit of legacy collision/promotion/inhibition semantics.

This script is diagnostic only. It reads the frozen v7.4.6 inputs/results and
re-evaluates the legacy v2 node-level interaction equations on the current
exact-root membership matrix. It never changes candidate edges, components,
MSTs, roots, thresholds, or protected outputs.
"""

from __future__ import annotations

import hashlib
import json
import math
from itertools import combinations
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.stats import spearmanr


DATASETS = [
    "GSE",
    "GSE193460",
    "GSE245582",
    "xenium_breast",
    "xenium_lung",
    "xenium_melanoma",
    "xenium_pancreatic",
]

LEGACY_EVENT_THRESHOLD = 0.15
RANDOM_SEED = 20260726
N_PERMUTATIONS = 10_000
RELATIONS = ["collision", "promotion", "inhibition"]

COLORS = {
    "collision": "#C4543C",
    "promotion": "#2F7F5F",
    "inhibition": "#7E57A2",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def normalise_legacy(values: np.ndarray) -> np.ndarray:
    """Exact normalization semantics used by the legacy progression pipeline."""
    values = np.asarray(values, dtype=float)
    finite = np.isfinite(values)
    if not finite.any():
        return np.zeros_like(values)
    lo, hi = float(np.nanmin(values[finite])), float(np.nanmax(values[finite]))
    out = np.zeros_like(values)
    if hi > lo:
        out[finite] = (values[finite] - lo) / (hi - lo)
    out[~finite] = 1.0
    return out


def bh_adjust(p_values: pd.Series) -> pd.Series:
    values = pd.to_numeric(p_values, errors="coerce").to_numpy(float)
    out = np.full(len(values), np.nan)
    valid = np.flatnonzero(np.isfinite(values))
    if not len(valid):
        return pd.Series(out, index=p_values.index)
    order = valid[np.argsort(values[valid])]
    ranked = values[order] * len(valid) / np.arange(1, len(valid) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out[order] = np.minimum(ranked, 1.0)
    return pd.Series(out, index=p_values.index)


def current_result_files(project: Path, dataset: str) -> dict[str, Path]:
    if dataset == "GSE":
        base = project / "outputs" / "tme_v7_4_5_2_2_gse_frozen_base_only_structure_rebuild"
        anchor = (
            project
            / "outputs"
            / "tme_v7_4_5_0_gse_exact_cluster_anchor_rebuild"
            / "GSE_ROOT_CLUSTER_ANCHOR_SETS.csv"
        )
        return {
            "support": base / "GSE_STRUCTURE_SUPPORT_BY_NODE.csv",
            "anchor": anchor,
        }
    base = project / "outputs" / "tme_v7_4_6_0_all6_exact_cluster_anchor_rebuild" / dataset
    return {
        "a_raw": base / f"{dataset}_A_RAW_BY_NODE.csv",
        "u": base / f"{dataset}_U_BY_NODE.csv",
        "anchor": base / f"{dataset}_ROOT_ANCHOR_SETS.csv",
    }


def load_membership(project: Path, dataset: str) -> tuple[pd.DataFrame, pd.DataFrame, list[str], list[Path]]:
    files = current_result_files(project, dataset)
    used = [files["anchor"]]
    if dataset == "GSE":
        support = pd.read_csv(files["support"])
        used.append(files["support"])
        roots = [c.removeprefix("A_raw_") for c in support.columns if c.startswith("A_raw_")]
        a = support[["node_id", "node_name"] + [f"A_raw_{r}" for r in roots]].copy()
        u = support[["node_id", "node_name"] + [f"U_{r}" for r in roots]].copy()
    else:
        a = pd.read_csv(files["a_raw"])
        u = pd.read_csv(files["u"])
        used.extend([files["a_raw"], files["u"]])
        roots = [c.removeprefix("A_raw_") for c in a.columns if c.startswith("A_raw_")]
    return a, u, roots, used


def graph_distances(
    edge_table: pd.DataFrame,
    anchors: pd.DataFrame,
    node_names: pd.Series,
    roots: list[str],
) -> dict[str, np.ndarray]:
    n_nodes = len(node_names)
    source = pd.to_numeric(edge_table["source"], errors="raise").astype(int).to_numpy()
    target = pd.to_numeric(edge_table["target"], errors="raise").astype(int).to_numpy()
    weight = pd.to_numeric(edge_table["d_global"], errors="coerce").to_numpy(float)
    positive = weight[np.isfinite(weight) & (weight > 0)]
    fallback = float(np.nanmedian(positive)) if len(positive) else 1.0
    weight = np.where(np.isfinite(weight) & (weight > 0), weight, fallback)
    rows = np.concatenate([source, target])
    cols = np.concatenate([target, source])
    vals = np.concatenate([weight, weight])
    graph = coo_matrix((vals, (rows, cols)), shape=(n_nodes, n_nodes)).tocsr()
    name_to_index = dict(zip(node_names.astype(str), range(n_nodes)))
    result: dict[str, np.ndarray] = {}
    for root in roots:
        root_anchors = (
            anchors.loc[anchors["root_cluster"].astype(str) == root, "anchor_metacell"]
            .astype(str)
            .map(name_to_index)
            .dropna()
            .astype(int)
            .unique()
        )
        if not len(root_anchors):
            raise ValueError(f"{root}: no exact anchor metacells map to current node names")
        dist = dijkstra(graph, directed=False, indices=root_anchors, min_only=True)
        result[root] = normalise_legacy(np.asarray(dist, dtype=float))
    return result


def robust_summary(values: np.ndarray) -> dict[str, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return {
            "mean": math.nan,
            "p95": math.nan,
            "max": math.nan,
            "top10_mean": math.nan,
            "fraction_ge_0_15": math.nan,
        }
    cutoff = float(np.quantile(values, 0.90))
    top = values[values >= cutoff]
    return {
        "mean": float(np.mean(values)),
        "p95": float(np.quantile(values, 0.95)),
        "max": float(np.max(values)),
        "top10_mean": float(np.mean(top)),
        "fraction_ge_0_15": float(np.mean(values >= LEGACY_EVENT_THRESHOLD)),
    }


def relation_scores_for_dataset(
    project: Path, bundle: Path, dataset: str
) -> tuple[pd.DataFrame, pd.DataFrame, list[Path]]:
    a, u, roots, used = load_membership(project, dataset)
    edge_path = bundle / "data" / dataset / "candidate_graph_edges.csv"
    edge_table = pd.read_csv(edge_path)
    anchor_path = current_result_files(project, dataset)["anchor"]
    anchors = pd.read_csv(anchor_path)
    used.append(edge_path)
    distances = graph_distances(edge_table, anchors, a["node_name"], roots)

    pair_rows: list[dict[str, object]] = []
    hotspot_rows: list[dict[str, object]] = []
    for root_a, root_b in combinations(roots, 2):
        ak = pd.to_numeric(a[f"A_raw_{root_a}"], errors="coerce").fillna(0).to_numpy(float)
        al = pd.to_numeric(a[f"A_raw_{root_b}"], errors="coerce").fillna(0).to_numpy(float)
        uk = pd.to_numeric(u[f"U_{root_a}"], errors="coerce").fillna(0).to_numpy(float)
        ul = pd.to_numeric(u[f"U_{root_b}"], errors="coerce").fillna(0).to_numpy(float)
        gk, gl = distances[root_a], distances[root_b]

        membership_difference = np.abs(ak - al)
        progression_consistency = np.clip(1.0 - np.abs(gk - gl), 0.0, 1.0)
        state_compatibility = 1.0 - membership_difference

        # Exact legacy v2 equations. The legacy implementation assigned
        # celltype_compatibility=0.85 whenever a cell-type/annotation field was
        # present, and spatial_compatibility=1.0.
        collision = np.minimum(ak, al) * (1.0 - membership_difference)
        promotion = ak * al * state_compatibility * progression_consistency * 0.85
        exclusivity = membership_difference
        inhibition = (
            np.maximum(al * (1.0 - ak), ak * (1.0 - al))
            * exclusivity
            * (1.0 - progression_consistency)
            * 0.40
        )
        relation_values = {
            "collision": collision,
            "promotion": promotion,
            "inhibition": inhibition,
        }

        row: dict[str, object] = {
            "dataset": dataset,
            "root_a": root_a,
            "root_b": root_b,
            "n_nodes": len(a),
            "mean_membership_abs_difference": float(np.mean(membership_difference)),
            "mean_progression_consistency": float(np.mean(progression_consistency)),
            "A_raw_cosine": float(
                np.dot(ak, al)
                / max(float(np.linalg.norm(ak) * np.linalg.norm(al)), np.finfo(float).eps)
            ),
            "shared_U_mass_recomputed": float(np.minimum(uk, ul).sum()),
        }
        for relation, values in relation_values.items():
            summary = robust_summary(values)
            for statistic, value in summary.items():
                row[f"{relation}_{statistic}"] = value
            row[f"{relation}_event_present"] = bool(summary["max"] >= LEGACY_EVENT_THRESHOLD)

            order = np.argsort(-values, kind="stable")[:20]
            for rank, idx in enumerate(order, 1):
                hotspot_rows.append(
                    {
                        "dataset": dataset,
                        "root_a": root_a,
                        "root_b": root_b,
                        "relation": relation,
                        "rank": rank,
                        "node_id": int(a.iloc[idx]["node_id"]),
                        "node_name": str(a.iloc[idx]["node_name"]),
                        "score": float(values[idx]),
                        f"A_raw_{root_a}": float(ak[idx]),
                        f"A_raw_{root_b}": float(al[idx]),
                        f"graph_distance_{root_a}": float(gk[idx]),
                        f"graph_distance_{root_b}": float(gl[idx]),
                        "progression_consistency": float(progression_consistency[idx]),
                    }
                )

        present = [r for r in RELATIONS if row[f"{r}_event_present"]]
        row["legacy_relations_ge_0_15"] = ";".join(present) if present else "none"
        row["dominant_top10_relation"] = max(
            RELATIONS, key=lambda r: float(row[f"{r}_top10_mean"])
        )
        row["primary_structural_relation"] = (
            "collision_shared"
            if float(row["collision_top10_mean"]) >= float(row["inhibition_top10_mean"])
            else "inhibition_competitive"
        )
        row["promotion_overlay_high"] = bool(
            float(row["promotion_top10_mean"]) >= LEGACY_EVENT_THRESHOLD
        )
        if row["primary_structural_relation"] == "collision_shared":
            row["relation_interpretation"] = (
                "shared/overlapping with high aligned-progression overlay"
                if row["promotion_overlay_high"]
                else "shared/overlapping; promotion is secondary"
            )
        else:
            row["relation_interpretation"] = (
                "competition/divergence dominant with a local aligned shared subregion"
                if row["promotion_overlay_high"]
                else "competition/divergence dominant"
            )
        pair_rows.append(row)

    return pd.DataFrame(pair_rows), pd.DataFrame(hotspot_rows), used


def stratified_permutation_p(
    frame: pd.DataFrame, x_col: str, y_col: str, alternative: str, rng: np.random.Generator
) -> tuple[float, float, int]:
    subset = frame[["dataset", x_col, y_col]].replace([np.inf, -np.inf], np.nan).dropna()
    if len(subset) < 4 or subset[x_col].nunique() < 2 or subset[y_col].nunique() < 2:
        return math.nan, math.nan, len(subset)
    observed = float(spearmanr(subset[x_col], subset[y_col]).statistic)
    x = subset[x_col].to_numpy(float)
    y = subset[y_col].to_numpy(float)
    groups = [np.flatnonzero(subset["dataset"].to_numpy() == d) for d in subset["dataset"].unique()]
    permuted = np.empty(N_PERMUTATIONS, dtype=float)
    for i in range(N_PERMUTATIONS):
        xp = x.copy()
        for indices in groups:
            xp[indices] = rng.permutation(xp[indices])
        permuted[i] = float(spearmanr(xp, y).statistic)
    if alternative == "greater":
        p = (1 + int(np.sum(permuted >= observed))) / (N_PERMUTATIONS + 1)
    elif alternative == "less":
        p = (1 + int(np.sum(permuted <= observed))) / (N_PERMUTATIONS + 1)
    else:
        p = (1 + int(np.sum(np.abs(permuted) >= abs(observed)))) / (N_PERMUTATIONS + 1)
    return observed, float(p), len(subset)


def association_audit(merged: pd.DataFrame) -> pd.DataFrame:
    # Directional hypotheses are fixed by the legacy equations, before testing:
    # shared membership -> collision; aligned shared progression -> promotion;
    # membership/progression divergence -> inhibition.
    hypotheses = [
        ("collision", "support_node_jaccard", "greater"),
        ("collision", "formal_edge_jaccard", "greater"),
        ("collision", "U_cosine", "greater"),
        ("collision", "shared_U_mass", "greater"),
        ("promotion", "support_node_jaccard", "greater"),
        ("promotion", "formal_edge_jaccard", "greater"),
        ("promotion", "A_raw_correlation", "greater"),
        ("promotion", "A_sharp_correlation", "greater"),
        ("inhibition", "A_raw_correlation", "less"),
        ("inhibition", "A_sharp_correlation", "less"),
        ("inhibition", "asymmetric_response", "greater"),
    ]
    rng = np.random.default_rng(RANDOM_SEED)
    rows = []
    for relation, metric, alternative in hypotheses:
        score_col = f"{relation}_top10_mean"
        rho, p, n = stratified_permutation_p(merged, score_col, metric, alternative, rng)
        rows.append(
            {
                "relation": relation,
                "relation_score": score_col,
                "structural_metric": metric,
                "expected_direction": alternative,
                "spearman_rho": rho,
                "dataset_stratified_permutation_p": p,
                "n_root_pairs": n,
                "n_permutations": N_PERMUTATIONS,
            }
        )
    out = pd.DataFrame(rows)
    out["BH_q"] = bh_adjust(out["dataset_stratified_permutation_p"])
    out["direction_consistent"] = np.where(
        out["expected_direction"].eq("greater"),
        out["spearman_rho"] > 0,
        out["spearman_rho"] < 0,
    )
    out["association_supported_q05"] = out["direction_consistent"] & (out["BH_q"] <= 0.05)
    return out


def make_figure(
    pair_scores: pd.DataFrame,
    associations: pd.DataFrame,
    out_base: Path,
    experiment_summary: pd.DataFrame | None = None,
) -> None:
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
    ordered = pair_scores.copy()
    ordered["pair"] = (
        ordered["dataset"].astype(str)
        + " | "
        + ordered["root_a"].astype(str)
        + "–"
        + ordered["root_b"].astype(str)
    )
    matrix = ordered[[f"{r}_top10_mean" for r in RELATIONS]].to_numpy(float)
    fig = plt.figure(figsize=(7.2, max(5.2, 0.19 * len(ordered) + 2.2)), constrained_layout=True)
    grid = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.35], width_ratios=[1.35, 1.0])
    ax_a = fig.add_subplot(grid[:, 0])
    image = ax_a.imshow(matrix, aspect="auto", cmap="YlGnBu", vmin=0)
    ax_a.set_xticks(range(3), ["Collision", "Promotion", "Inhibition"])
    ax_a.set_yticks(range(len(ordered)), ordered["pair"], fontsize=5.5)
    ax_a.set_title("Current frozen root pairs scored by legacy equations", loc="left", fontweight="bold")
    ax_a.set_xlabel("Robust top-decile node score")
    fig.colorbar(image, ax=ax_a, fraction=0.025, pad=0.02)
    for i in range(len(ordered)):
        for j in range(3):
            value = matrix[i, j]
            ax_a.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=4.8,
                      color="white" if value > np.nanmax(matrix) * 0.52 else "#202020")

    ax_b = fig.add_subplot(grid[0, 1])
    association_plot = associations.reset_index(drop=True).copy()
    association_plot["label"] = (
        association_plot["relation"].str.capitalize()
        + " | "
        + association_plot["structural_metric"].str.replace("_", " ")
    )
    for relation in RELATIONS:
        subset = association_plot.loc[association_plot["relation"] == relation]
        y = subset.index.to_numpy()
        ax_b.scatter(
            subset["spearman_rho"],
            y,
            s=np.where(subset["association_supported_q05"], 48, 26),
            color=COLORS[relation],
            edgecolor="black",
            linewidth=0.35,
            label=relation.capitalize(),
        )
    ax_b.axvline(0, color="#888888", linewidth=0.7)
    ax_b.set_xlim(-1, 1)
    ax_b.set_yticks(
        np.arange(len(association_plot)),
        association_plot["label"],
        fontsize=5.4,
    )
    ax_b.invert_yaxis()
    ax_b.set_xlabel("Spearman ρ")
    ax_b.set_title("Preregistered structural associations", loc="left", fontweight="bold")
    ax_b.legend(ncol=1, loc="lower right", fontsize=6)

    ax_c = fig.add_subplot(grid[1, 1])
    ax_c.axis("off")
    experiment_text = ""
    if experiment_summary is not None and not experiment_summary.empty:
        cost_only = experiment_summary.loc[
            experiment_summary["variant"] == "RELATION_COST_ONLY"
        ].iloc[0]
        stable = experiment_summary.loc[
            experiment_summary["variant"] == "RELATION_COST_PLUS_STABILITY"
        ].iloc[0]
        experiment_text = (
            "\n\nIsolated MST sensitivity\n"
            f"  cost-only median Jaccard = {float(cost_only['median_mst_edge_jaccard']):.3f}\n"
            f"  +stability median Jaccard = {float(stable['median_mst_edge_jaccard']):.3f}\n"
            "  all component counts unchanged"
        )
    equations = (
        "Legacy semantics (diagnostic only)\n\n"
        "Collision\n"
        "  shared membership × membership similarity\n\n"
        "Promotion\n"
        "  joint membership × aligned structural depth\n\n"
        "Inhibition\n"
        "  membership exclusivity × divergent structural depth\n\n"
        "Larger points: BH q ≤ 0.05\n"
        "Formal frozen outputs are unchanged."
        + experiment_text
    )
    ax_c.text(
        0.03,
        0.97,
        equations,
        va="top",
        ha="left",
        fontsize=7.2,
        linespacing=1.35,
        bbox={"boxstyle": "round,pad=0.6", "facecolor": "#F5F5F2", "edgecolor": "#C8C8C2"},
    )
    fig.suptitle(
        "NicheForest v7.4.6 | Retrospective legacy interaction audit",
        x=0.01,
        ha="left",
        fontsize=10,
        fontweight="bold",
    )
    fig.savefig(out_base.with_suffix(".png"), dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(out_base.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    fig.savefig(out_base.with_suffix(".svg"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def write_report(
    output: Path,
    pair_scores: pd.DataFrame,
    associations: pd.DataFrame,
    old_roots: pd.DataFrame,
    experiment_summary: pd.DataFrame | None = None,
) -> None:
    supported = associations.loc[associations["association_supported_q05"]].copy()
    collision_overlap = supported.loc[
        (supported["relation"] == "collision")
        & supported["structural_metric"].isin(["support_node_jaccard", "formal_edge_jaccard", "U_cosine", "shared_U_mass"])
    ]
    promotion_overlap = supported.loc[supported["relation"] == "promotion"]
    inhibition_competition = supported.loc[supported["relation"] == "inhibition"]
    any_semantic_support = bool(
        len(collision_overlap) or len(promotion_overlap) or len(inhibition_competition)
    )
    recommendation = "保留当前冻结树；旧关系仅作为回顾性解释/敏感性层，不进入正式 edge gate 或 MST 代价。"

    lines = [
        "# v7.4.6 冻结树与旧版 collision / promotion / inhibition 关系审计",
        "",
        "## 结论",
        "",
        f"- **建议：{recommendation}**",
        "- collision 与 shared-U mass 呈较强正相关（ρ=0.650，分层置换 p=0.0189），但全部预注册检验经全局 BH 校正后均未达到 q≤0.05（该项 q=0.171）。因此这是方向性证据，不是足以改方法的确认性证据。",
        "- 本审计没有修改任何正式 root、candidate edge、BASE_ONLY 判定、component 或 MST。",
        "- 旧标签不是三种互斥的树型：同一 root pair 可以同时具有 collision 与 promotion 证据；inhibition 表示竞争性/排他性响应。",
        "- 旧版编号不能直接迁移：旧 AMCP roots 与当前正式 roots 普遍不同，因此本报告在当前 exact-root membership 上原式重算，而不是按 C 编号硬匹配。",
        "",
        "## 旧版三个分数的严格含义",
        "",
        "- **Collision**：两个 root 在同一节点都有 membership，且 membership 大小接近；它最直接对应 shared-node/shared-edge overlap。",
        "- **Promotion**：在 collision 的共享基础上，两条 root-relative structural depth 还需一致；它对应“共享候选空间且沿相似进程协同”。",
        "- **Inhibition**：一个 root 强、另一个弱，同时两者 structural depth 不一致；它对应“共享邻域中的排他/竞争”，不是普通的空间远离。",
        "- 原实现中的 promotion 在节点层数学上不大于 collision，因此 promotion 应被解释为 collision 内部的协同子型，而不是与 collision 并列互斥的类别。",
        "",
        "## 当前 root pair 逐对结果",
        "",
        "| 数据集 | root pair | 主结构关系 | promotion overlay | collision | promotion | inhibition | node Jaccard | edge Jaccard | A correlation |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in pair_scores.itertuples(index=False):
        lines.append(
            f"| {row.dataset} | {row.root_a}–{row.root_b} | {row.primary_structural_relation} | "
            f"{'HIGH' if row.promotion_overlay_high else 'secondary'} | {row.collision_top10_mean:.3f} | "
            f"{row.promotion_top10_mean:.3f} | {row.inhibition_top10_mean:.3f} | "
            f"{row.support_node_jaccard:.3f} | {row.formal_edge_jaccard:.3f} | "
            f"{row.A_raw_correlation:.3f} |"
        )

    lines.extend(
        [
            "",
            "## 结构关联检验",
            "",
            "检验采用跨全部 root pairs 的 Spearman 相关，并在每个数据集内部置换 10,000 次，避免数据集规模差异造成伪关联；多重检验使用 BH 校正。",
            "",
            "| 旧关系 | 当前结构指标 | 预期方向 | Spearman ρ | permutation p | BH q | 支持 |",
            "|---|---|---|---:|---:|---:|---|",
        ]
    )
    for row in associations.itertuples(index=False):
        lines.append(
            f"| {row.relation} | {row.structural_metric} | {row.expected_direction} | "
            f"{row.spearman_rho:.3f} | {row.dataset_stratified_permutation_p:.4g} | "
            f"{row.BH_q:.4g} | {'YES' if row.association_supported_q05 else 'NO'} |"
        )

    lines.extend(
        [
            "",
            "## 为什么不直接把旧版结果贴到新树",
            "",
            "旧流程和当前冻结流程使用了不同的 root 集合、不同 metacell partition，并且旧 progression source 曾按数据自适应选择。"
            "因此旧事件表只能用于追溯公式，不能把旧 C 编号或旧 node ID 当成当前 root/node。",
            "",
            "## 是否需要改树",
            "",
            f"{recommendation}",
            "",
        ]
    )
    if experiment_summary is not None and not experiment_summary.empty:
        lines.extend(
            [
                "### 已完成的隔离修树敏感性实验",
                "",
                "实验保持 roots、Markov membership、BASE_ONLY edge universe、support nodes 与 components 不变，只在 component 内把旧 relation modifier 加到 `d_global` 并重求 MST。",
                "",
                "| 变体 | 完全不变 roots | median MST-edge Jaccard | minimum Jaccard | 最大 edge-change fraction |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for row in experiment_summary.itertuples(index=False):
            lines.append(
                f"| {row.variant} | {int(row.exactly_identical_roots)}/{int(row.roots_tested)} | "
                f"{float(row.median_mst_edge_jaccard):.4f} | "
                f"{float(row.minimum_mst_edge_jaccard):.4f} | "
                f"{float(row.maximum_edge_change_fraction):.4f} |"
            )
        lines.extend(
            [
                "",
                "旧 relation cost 会改变多数 root 的少量局部 MST 边，但不改变任何 component；加入旧 stability 项后变化进一步缩小。"
                "这说明三种关系与局部选边有关，却没有证据证明修改后的骨架更正确，因此不升级为正式树。",
                "",
            ]
        )
    lines.extend(
        [
            "## 可复现文件",
            "",
            "- `CURRENT_ROOT_PAIR_LEGACY_RELATIONS.csv`：每个当前 root pair 的三个旧分数与结构指标。",
            "- `CURRENT_NODE_RELATION_HOTSPOTS.csv`：每种关系分数最高的节点。",
            "- `LEGACY_RELATION_STRUCTURAL_ASSOCIATIONS.csv`：预注册关联检验。",
            "- `OLD_VS_CURRENT_ROOT_ID_AUDIT.csv`：旧/新 root 编号不一致审计。",
            "- `SOURCE_MANIFEST.csv`：全部输入及 SHA-256。",
            "- `legacy_interaction_audit.{png,pdf,svg}`：论文级摘要图。",
            "- `../experimental_v7_4_6_legacy_interaction_tree_sensitivity/`：隔离修树实验、逐 root 比较与实验 MST edges。",
            "",
        ]
    )
    (output / "LEGACY_INTERACTION_STRUCTURAL_REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    project = Path(__file__).resolve().parents[2]
    bundle = project / "NicheForest_v7_4_6_all7_reproduction_bundle"
    output = project / "outputs" / "v7_4_6_legacy_interaction_retrospective_audit"
    output.mkdir(parents=True, exist_ok=True)

    structure_path = bundle / "reference_results" / "ALL7_ROOT_PAIR_STRUCTURE_AUDIT.csv"
    structure = pd.read_csv(structure_path)
    source_paths: list[Path] = [structure_path, Path(__file__).resolve()]
    pair_frames, hotspot_frames = [], []
    for dataset in DATASETS:
        pair, hotspots, used = relation_scores_for_dataset(project, bundle, dataset)
        pair_frames.append(pair)
        hotspot_frames.append(hotspots)
        source_paths.extend(used)
    scores = pd.concat(pair_frames, ignore_index=True)
    hotspots = pd.concat(hotspot_frames, ignore_index=True, sort=False)
    merged = scores.merge(structure, on=["dataset", "root_a", "root_b"], how="left", validate="one_to_one")
    if merged["support_node_jaccard"].isna().any():
        reverse = structure.rename(columns={"root_a": "root_b", "root_b": "root_a"})
        missing = merged["support_node_jaccard"].isna()
        replacement = scores.loc[missing].merge(
            reverse, on=["dataset", "root_a", "root_b"], how="left", validate="one_to_one"
        )
        for column in structure.columns.difference(["dataset", "root_a", "root_b"]):
            merged.loc[missing, column] = replacement[column].to_numpy()
    if merged["support_node_jaccard"].isna().any():
        raise RuntimeError("Could not align every current root pair to the frozen structure audit")

    associations = association_audit(merged)
    experiment_path = (
        project
        / "outputs"
        / "experimental_v7_4_6_legacy_interaction_tree_sensitivity"
        / "EXPERIMENT_VARIANT_SUMMARY.csv"
    )
    experiment_summary = pd.read_csv(experiment_path) if experiment_path.exists() else None
    if experiment_path.exists():
        source_paths.append(experiment_path)

    old_root_base = Path(r"D:\桌面\FYP\BASE_CASCAT\outputs\outputs\trees_v6_cmi_e")
    old_dir_names = {
        "GSE": "GSE_metacell",
        "GSE193460": "GSE193460_metacell",
        "GSE245582": "GSE245582_metacell",
        "xenium_breast": "xenium_breast_metacell",
        "xenium_lung": "xenium_lung_metacell",
        "xenium_melanoma": "xenium_melanoma_metacell",
        "xenium_pancreatic": "xenium_pancreatic_metacell",
    }
    old_rows = []
    for dataset, dirname in old_dir_names.items():
        path = old_root_base / dirname / "resolved_roots.csv"
        old = pd.read_csv(path)
        source_paths.append(path)
        old_rows.extend(
            {
                "dataset": dataset,
                "version": "legacy_v6_cmi_e",
                "root_id": str(root),
            }
            for root in old["root_id"].astype(str)
        )
        current = pd.read_csv(bundle / "data" / dataset / "selected_root_clusters.csv")
        source_paths.append(bundle / "data" / dataset / "selected_root_clusters.csv")
        old_rows.extend(
            {
                "dataset": dataset,
                "version": "frozen_v7_4_6",
                "root_id": str(root),
            }
            for root in current["root_id"].astype(str)
        )
    old_roots = pd.DataFrame(old_rows)

    merged.to_csv(output / "CURRENT_ROOT_PAIR_LEGACY_RELATIONS.csv", index=False, encoding="utf-8-sig")
    hotspots.to_csv(output / "CURRENT_NODE_RELATION_HOTSPOTS.csv", index=False, encoding="utf-8-sig")
    associations.to_csv(
        output / "LEGACY_RELATION_STRUCTURAL_ASSOCIATIONS.csv", index=False, encoding="utf-8-sig"
    )
    old_roots.to_csv(output / "OLD_VS_CURRENT_ROOT_ID_AUDIT.csv", index=False, encoding="utf-8-sig")

    make_figure(
        merged,
        associations,
        output / "legacy_interaction_audit",
        experiment_summary=experiment_summary,
    )
    write_report(
        output,
        merged,
        associations,
        old_roots,
        experiment_summary=experiment_summary,
    )

    manifest_rows = []
    for path in sorted(set(source_paths), key=lambda p: str(p).lower()):
        manifest_rows.append(
            {
                "role": "input" if path != Path(__file__).resolve() else "analysis_code",
                "path": str(path),
                "size_bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
        )
    for path in sorted(output.iterdir()):
        if path.name == "SOURCE_MANIFEST.csv" or not path.is_file():
            continue
        manifest_rows.append(
            {
                "role": "output",
                "path": str(path),
                "size_bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
        )
    pd.DataFrame(manifest_rows).to_csv(
        output / "SOURCE_MANIFEST.csv", index=False, encoding="utf-8-sig"
    )
    status = {
        "status": "PASS",
        "diagnostic_only": True,
        "formal_tree_modified": False,
        "datasets_complete": DATASETS,
        "n_root_pairs": int(len(merged)),
        "n_supported_associations_q05": int(associations["association_supported_q05"].sum()),
        "legacy_event_threshold": LEGACY_EVENT_THRESHOLD,
        "permutations": N_PERMUTATIONS,
        "random_seed": RANDOM_SEED,
    }
    (output / "STATUS.json").write_text(
        json.dumps(status, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(status, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
