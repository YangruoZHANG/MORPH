#!/usr/bin/env python
"""Isolated legacy-interaction MST sensitivity experiment for frozen v7.4.6.

The formal candidate graph, BASE_ONLY eligibility, support-node universe,
components, roots, Markov membership, and thresholds are read-only. Two
predefined legacy cost variants are evaluated:

1. RELATION_COST_ONLY: d_global + legacy relation modifier.
2. RELATION_COST_PLUS_STABILITY: the same plus the legacy reference-edge
   stability term (-0.025 for a frozen MST edge, +0.10 otherwise).

No variant is promoted or frozen by this script.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd


TOL = 1e-12
DATASETS = [
    "GSE",
    "GSE193460",
    "GSE245582",
    "xenium_breast",
    "xenium_lung",
    "xenium_melanoma",
    "xenium_pancreatic",
]
VARIANTS = ["RELATION_COST_ONLY", "RELATION_COST_PLUS_STABILITY"]

# Exact legacy defaults, not tuned on current data.
THETA_COLLISION = 0.20
THETA_PROMOTION_HIGH = 0.15
THETA_INHIBITION_HIGH = 0.20
THETA_CONFLICT_HIGH = 0.20
THETA_MERGE_HIGH = 0.15
THETA_MEMBERSHIP_JUMP = 0.25
LAMBDA_INH = 0.50
LAMBDA_PROM = 0.30
LAMBDA_CONFLICT = 0.70
LAMBDA_MERGE = 0.30
LAMBDA_BOUNDARY = 0.00
LAMBDA_STABILITY = 0.10


def load_audit_module(project: Path):
    path = project / "algorithm" / "analysis" / "audit_legacy_interactions_on_frozen_v746.py"
    spec = importlib.util.spec_from_file_location("legacy_audit", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def as_bool(value: object) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes"}


def edge_key(i: int, j: int) -> tuple[int, int]:
    return (i, j) if i < j else (j, i)


def edge_hash(edges: set[tuple[int, int]]) -> str:
    payload = "\n".join(f"{i},{j}" for i, j in sorted(edges)).encode()
    return hashlib.sha256(payload).hexdigest()


def node_modifiers(a: np.ndarray, progression: np.ndarray) -> dict[str, np.ndarray]:
    n_nodes, n_roots = a.shape
    p = np.zeros((n_nodes, n_roots))
    h = np.zeros((n_nodes, n_roots))
    f = np.zeros((n_nodes, n_roots))
    m = np.zeros((n_nodes, n_roots))
    b = np.zeros((n_nodes, n_roots))
    for k in range(n_roots):
        for ell in range(k + 1, n_roots):
            ak, al = a[:, k], a[:, ell]
            difference = np.abs(ak - al)
            consistency = np.clip(1.0 - np.abs(progression[:, k] - progression[:, ell]), 0.0, 1.0)
            collision = np.minimum(ak, al) * (1.0 - difference)
            promotion = ak * al * (1.0 - difference) * consistency * 0.85
            inhibition = (
                np.maximum(al * (1.0 - ak), ak * (1.0 - al))
                * difference
                * (1.0 - consistency)
                * 0.40
            )
            merge = collision * consistency * 0.85 * 0.85
            conflict = collision * np.maximum(1.0 - consistency, difference)
            for root_pos in (k, ell):
                p[:, root_pos] = np.maximum(p[:, root_pos], promotion)
                h[:, root_pos] = np.maximum(h[:, root_pos], inhibition)
                weak = collision < THETA_COLLISION
                convergence = (~weak) & (merge >= conflict) & (merge >= THETA_MERGE_HIGH)
                conflicting = (~weak) & (~convergence) & (conflict >= merge) & (
                    conflict >= THETA_CONFLICT_HIGH
                )
                shared = ~(convergence | conflicting)
                m[:, root_pos] = np.maximum(m[:, root_pos], np.where(convergence, merge, 0.0))
                f[:, root_pos] = np.maximum(f[:, root_pos], np.where(conflicting, conflict, 0.0))
                b[:, root_pos] = np.maximum(b[:, root_pos], np.where(shared, collision, 0.0))
    return {"P": p, "H": h, "F": f, "M": m, "B": b}


def build_mst(
    support: set[int],
    eligible_edges: pd.DataFrame,
    cost_lookup: dict[tuple[int, int], float],
    reverse_order: bool = False,
) -> tuple[set[tuple[int, int]], int]:
    graph = nx.Graph()
    graph.add_nodes_from(sorted(support))
    rows = list(eligible_edges.itertuples(index=False))
    if reverse_order:
        rows = rows[::-1]
    for row in rows:
        i, j = int(row.source), int(row.target)
        if i in support and j in support:
            graph.add_edge(i, j, weight=float(cost_lookup[edge_key(i, j)]))
    mst_edges: set[tuple[int, int]] = set()
    components = sorted(nx.connected_components(graph), key=lambda nodes: (min(nodes), len(nodes)))
    for nodes in components:
        if len(nodes) <= 1:
            continue
        tree = nx.minimum_spanning_tree(graph.subgraph(nodes), weight="weight")
        mst_edges.update(edge_key(int(i), int(j)) for i, j in tree.edges())
    return mst_edges, len(components)


def run_dataset(project: Path, bundle: Path, dataset: str, audit) -> tuple[pd.DataFrame, pd.DataFrame]:
    a_df, u_df, roots, _ = audit.load_membership(project, dataset)
    edge_path = bundle / "data" / dataset / "candidate_graph_edges.csv"
    edges = pd.read_csv(edge_path).copy()
    anchors = pd.read_csv(audit.current_result_files(project, dataset)["anchor"])
    progression_dict = audit.graph_distances(edges, anchors, a_df["node_name"], roots)
    progression = np.column_stack([progression_dict[root] for root in roots])
    a = np.column_stack(
        [pd.to_numeric(a_df[f"A_raw_{root}"], errors="coerce").fillna(0).to_numpy(float) for root in roots]
    )
    u = np.column_stack(
        [pd.to_numeric(u_df[f"U_{root}"], errors="coerce").fillna(0).to_numpy(float) for root in roots]
    )
    modifiers = node_modifiers(a, progression)

    eligible_mask = (
        edges["trajectory_edge_eligible"].map(as_bool)
        if "trajectory_edge_eligible" in edges
        else pd.Series(True, index=edges.index)
    )
    eligible = edges.loc[eligible_mask].copy()
    eligible = eligible.sort_values(["source", "target"], kind="stable").reset_index(drop=True)
    base_lookup = {
        edge_key(int(row.source), int(row.target)): float(getattr(row, "d_global", 1.0))
        for row in eligible.itertuples(index=False)
    }
    cross_sample = (
        eligible["cross_sample"].map(as_bool).to_numpy(bool)
        if "cross_sample" in eligible
        else np.zeros(len(eligible), dtype=bool)
    )
    cross_domain = np.zeros(len(eligible), dtype=bool)
    if {"source_compartment", "target_compartment"}.issubset(eligible.columns):
        cross_domain = (
            eligible["source_compartment"].astype(str).to_numpy()
            != eligible["target_compartment"].astype(str).to_numpy()
        )
    if dataset == "GSE":
        formal_edge_table = pd.read_csv(
            project
            / "outputs"
            / "tme_v7_4_5_2_2_gse_frozen_base_only_structure_rebuild"
            / "GSE_V7_4_5_2_COMPONENT_MST_EDGES.csv"
        )
        if "graph_stage" in formal_edge_table:
            formal_edge_table = formal_edge_table.loc[
                formal_edge_table["graph_stage"].astype(str) == "U"
            ].copy()
        formal_summary = None
    else:
        formal_edge_table = None
        formal_summary = pd.read_csv(
            project
            / "outputs"
            / "tme_v7_4_6_0_all6_exact_cluster_anchor_rebuild"
            / dataset
            / f"{dataset}_COMPONENT_MST_SUMMARY.csv"
        )

    summary_rows: list[dict[str, object]] = []
    edge_rows: list[dict[str, object]] = []
    for k, root in enumerate(roots):
        support = set(np.flatnonzero(u[:, k] > TOL).astype(int))
        base_mst, n_components = build_mst(support, eligible, base_lookup)
        if formal_edge_table is not None:
            expected_edges = {
                edge_key(int(row.source), int(row.target))
                for row in formal_edge_table.loc[
                    formal_edge_table["root_cluster"].astype(str) == root
                ].itertuples(index=False)
            }
            baseline_reproduction_pass = base_mst == expected_edges
            expected_n_mst_edges = len(expected_edges)
        else:
            assert formal_summary is not None
            expected_n_mst_edges = int(
                formal_summary.loc[
                    formal_summary["root_cluster"].astype(str) == root, "n_mst_edges"
                ].iloc[0]
            )
            baseline_reproduction_pass = len(base_mst) == expected_n_mst_edges
        modifier_lookup: dict[tuple[int, int], float] = {}
        evidence_lookup: dict[tuple[int, int], dict[str, float | bool]] = {}
        for edge_pos, row in enumerate(eligible.itertuples(index=False)):
            i, j = int(row.source), int(row.target)
            key = edge_key(i, j)
            dg = abs(float(progression[i, k]) - float(progression[j, k]))
            da = abs(float(a[i, k]) - float(a[j, k]))
            e_prog = np.exp(-dg / 0.20)
            e_membership = np.exp(-da)
            p = 0.5 * (modifiers["P"][i, k] + modifiers["P"][j, k]) * e_prog * e_membership
            h = 0.5 * (modifiers["H"][i, k] + modifiers["H"][j, k])
            h += max(0.0, dg - 0.25) + max(0.0, da - THETA_MEMBERSHIP_JUMP)
            h += 0.10 * float(cross_sample[edge_pos] or cross_domain[edge_pos])
            f = 0.5 * (modifiers["F"][i, k] + modifiers["F"][j, k])
            m = 0.5 * (modifiers["M"][i, k] + modifiers["M"][j, k])
            b = 0.5 * (modifiers["B"][i, k] + modifiers["B"][j, k])
            high_confidence = (
                p >= THETA_PROMOTION_HIGH
                or h >= THETA_INHIBITION_HIGH
                or f >= THETA_CONFLICT_HIGH
                or m >= THETA_MERGE_HIGH
            )
            if not high_confidence:
                p = h = f = m = b = 0.0
            total = (
                LAMBDA_INH * h
                - LAMBDA_PROM * p
                + LAMBDA_CONFLICT * f
                - LAMBDA_MERGE * m
                + LAMBDA_BOUNDARY * b
            )
            modifier_lookup[key] = float(total)
            evidence_lookup[key] = {
                "promotion": float(p),
                "inhibition": float(h),
                "conflict": float(f),
                "merge": float(m),
                "collision_boundary": float(b),
                "high_confidence": bool(high_confidence),
            }

        for variant in VARIANTS:
            costs: dict[tuple[int, int], float] = {}
            for key, base_cost in base_lookup.items():
                cost = base_cost + modifier_lookup[key]
                if variant == "RELATION_COST_PLUS_STABILITY":
                    cost += -0.25 * LAMBDA_STABILITY if key in base_mst else LAMBDA_STABILITY
                costs[key] = cost
            experimental, experimental_components = build_mst(support, eligible, costs)
            reversed_mst, reversed_components = build_mst(
                support, eligible, costs, reverse_order=True
            )
            intersection = len(base_mst & experimental)
            union = len(base_mst | experimental)
            changed = len(base_mst ^ experimental)
            summary_rows.append(
                {
                    "dataset": dataset,
                    "root_cluster": root,
                    "variant": variant,
                    "n_support_nodes": len(support),
                    "n_components_frozen": n_components,
                    "n_components_experimental": experimental_components,
                    "component_count_identical": n_components == experimental_components,
                    "n_frozen_mst_edges": len(base_mst),
                    "formal_expected_n_mst_edges": expected_n_mst_edges,
                    "baseline_reproduction_pass": baseline_reproduction_pass,
                    "n_experimental_mst_edges": len(experimental),
                    "n_symmetric_difference_edges": changed,
                    "mst_edge_jaccard": intersection / max(union, 1),
                    "mst_edge_change_fraction_vs_frozen": changed / max(2 * len(base_mst), 1),
                    "frozen_mst_sha256": edge_hash(base_mst),
                    "experimental_mst_sha256": edge_hash(experimental),
                    "tree_exactly_identical": base_mst == experimental,
                    "reverse_order_sha256": edge_hash(reversed_mst),
                    "order_invariant": experimental == reversed_mst
                    and experimental_components == reversed_components,
                }
            )
            for i, j in sorted(experimental):
                evidence = evidence_lookup[(i, j)]
                edge_rows.append(
                    {
                        "dataset": dataset,
                        "root_cluster": root,
                        "variant": variant,
                        "source": i,
                        "target": j,
                        "base_d_global": base_lookup[(i, j)],
                        "relation_modifier": modifier_lookup[(i, j)],
                        "experimental_cost": costs[(i, j)],
                        "was_frozen_mst_edge": (i, j) in base_mst,
                        **evidence,
                    }
                )
    return pd.DataFrame(summary_rows), pd.DataFrame(edge_rows)


def main() -> int:
    project = Path(__file__).resolve().parents[2]
    bundle = project / "NicheForest_v7_4_6_all7_reproduction_bundle"
    output = project / "outputs" / "experimental_v7_4_6_legacy_interaction_tree_sensitivity"
    output.mkdir(parents=True, exist_ok=True)
    audit = load_audit_module(project)

    summaries, edges = [], []
    for dataset in DATASETS:
        summary, edge_table = run_dataset(project, bundle, dataset, audit)
        summaries.append(summary)
        edges.append(edge_table)
        summary.to_csv(
            output / f"{dataset}_LEGACY_INTERACTION_TREE_COMPARISON.csv",
            index=False,
            encoding="utf-8-sig",
        )
        edge_table.to_csv(
            output / f"{dataset}_EXPERIMENTAL_MST_EDGES.csv",
            index=False,
            encoding="utf-8-sig",
        )
    all_summary = pd.concat(summaries, ignore_index=True)
    all_edges = pd.concat(edges, ignore_index=True)
    all_summary.to_csv(
        output / "ALL7_LEGACY_INTERACTION_TREE_COMPARISON.csv",
        index=False,
        encoding="utf-8-sig",
    )
    all_edges.to_csv(
        output / "ALL7_EXPERIMENTAL_MST_EDGES.csv.gz",
        index=False,
        encoding="utf-8-sig",
        compression="gzip",
    )

    variant_summary = (
        all_summary.groupby("variant", as_index=False)
        .agg(
            roots_tested=("root_cluster", "count"),
            exactly_identical_roots=("tree_exactly_identical", "sum"),
            median_mst_edge_jaccard=("mst_edge_jaccard", "median"),
            minimum_mst_edge_jaccard=("mst_edge_jaccard", "min"),
            maximum_edge_change_fraction=("mst_edge_change_fraction_vs_frozen", "max"),
            component_counts_identical=("component_count_identical", "all"),
            order_invariant=("order_invariant", "all"),
            baseline_reproduction_pass=("baseline_reproduction_pass", "all"),
        )
    )
    variant_summary.to_csv(
        output / "EXPERIMENT_VARIANT_SUMMARY.csv", index=False, encoding="utf-8-sig"
    )

    lines = [
        "# 旧版 interaction 代价对 v7.4.6 冻结树的隔离敏感性实验",
        "",
        "## 结论",
        "",
        "本实验没有覆盖或替换正式 v7.4.6。候选图、BASE_ONLY eligible edges、support nodes、components、roots 与 Markov membership 全部固定；只把旧版 collision/promotion/inhibition cost modifier 加到 `d_global` 后重新求 component-wise MST。",
        "",
        "| 实验变体 | roots | 完全相同 roots | median MST-edge Jaccard | minimum Jaccard | 最大 change fraction | baseline 复现 | components 相同 | order invariant |",
        "|---|---:|---:|---:|---:|---:|---|---|---|",
    ]
    for row in variant_summary.itertuples(index=False):
        lines.append(
            f"| {row.variant} | {row.roots_tested} | {row.exactly_identical_roots} | "
            f"{row.median_mst_edge_jaccard:.4f} | {row.minimum_mst_edge_jaccard:.4f} | "
            f"{row.maximum_edge_change_fraction:.4f} | {row.baseline_reproduction_pass} | "
            f"{row.component_counts_identical} | "
            f"{row.order_invariant} |"
        )
    lines.extend(
        [
            "",
            "## 解释边界",
            "",
            "- component 数必然保持，因为实验不改变通过 BASE_ONLY 的图，只改变 component 内 MST 边权。",
            "- 若 MST edges 改变，说明旧 interaction modifier 会改变局部骨架；这不证明新树更正确。",
            "- 旧分数与当前结构未通过全局多重校正，故实验结果不得自动升级为正式方法。",
            "- `RELATION_COST_PLUS_STABILITY` 使用旧版固定 stability 项，检验旧流程对参考树的保守性；该项不是生物学 interaction 证据。",
            "",
            "## 参数",
            "",
            f"- theta_collision={THETA_COLLISION}",
            f"- theta_promotion_high={THETA_PROMOTION_HIGH}",
            f"- theta_inhibition_high={THETA_INHIBITION_HIGH}",
            f"- theta_conflict_high={THETA_CONFLICT_HIGH}",
            f"- theta_merge_high={THETA_MERGE_HIGH}",
            f"- lambda_inh={LAMBDA_INH}, lambda_prom={LAMBDA_PROM}, lambda_conflict={LAMBDA_CONFLICT}, lambda_merge={LAMBDA_MERGE}, lambda_boundary={LAMBDA_BOUNDARY}",
            f"- lambda_stability={LAMBDA_STABILITY}",
            "",
        ]
    )
    (output / "EXPERIMENTAL_TREE_SENSITIVITY_REPORT.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )
    status = {
        "status": "PASS_EXPERIMENTAL_ONLY",
        "formal_tree_modified": False,
        "datasets_complete": DATASETS,
        "roots_tested": int(all_summary["root_cluster"].count() / len(VARIANTS)),
        "variants": VARIANTS,
        "all_component_counts_identical": bool(all_summary["component_count_identical"].all()),
        "all_order_invariant": bool(all_summary["order_invariant"].all()),
        "all_baseline_reproduction_pass": bool(
            all_summary["baseline_reproduction_pass"].all()
        ),
        "formal_promotion_authorized": False,
    }
    (output / "STATUS.json").write_text(
        json.dumps(status, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(status, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
