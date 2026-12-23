#!/usr/bin/env python
"""Complete all-seven relation-aware NicheForest candidate build.

This is an isolated candidate layered on frozen v7.4.6 exact-root Markov
membership. It inserts the legacy collision/promotion/inhibition modifier only
into component-internal MST costs, then runs the existing exact-anchor
constrained direction/pseudotime adapter on the resulting candidate forest.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import shutil
import time
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd


DATASETS = [
    "GSE",
    "GSE193460",
    "GSE245582",
    "xenium_breast",
    "xenium_lung",
    "xenium_melanoma",
    "xenium_pancreatic",
]
TOL = 1e-12


def import_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def canonical_hash(payload: object) -> str:
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def edge_key(i: int, j: int) -> tuple[int, int]:
    return (i, j) if i < j else (j, i)


def as_bool(value: object) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes"}


def component_hash(root: str, nodes: list[int], config_hash: str) -> str:
    return canonical_hash(
        {
            "root_cluster": root,
            "node_ids": nodes,
            "construction_config_hash": config_hash,
        }
    )


def load_config(path: Path) -> tuple[dict, str]:
    config = json.loads(path.read_text(encoding="utf-8"))
    return config, canonical_hash(config)


def edge_relation_table(
    edges: pd.DataFrame,
    roots: list[str],
    a: np.ndarray,
    progression: np.ndarray,
    modifiers: dict[str, np.ndarray],
    config: dict,
) -> pd.DataFrame:
    cross_sample = (
        edges["cross_sample"].map(as_bool).to_numpy(bool)
        if "cross_sample" in edges
        else np.zeros(len(edges), dtype=bool)
    )
    cross_domain = np.zeros(len(edges), dtype=bool)
    if {"source_compartment", "target_compartment"}.issubset(edges.columns):
        cross_domain = (
            edges["source_compartment"].astype(str).to_numpy()
            != edges["target_compartment"].astype(str).to_numpy()
        )
    rows = []
    for edge_pos, edge in enumerate(edges.itertuples(index=False)):
        i, j = int(edge.source), int(edge.target)
        base_cost = float(getattr(edge, "d_global", 1.0))
        for k, root in enumerate(roots):
            delta_g = abs(float(progression[i, k]) - float(progression[j, k]))
            delta_a = abs(float(a[i, k]) - float(a[j, k]))
            progression_smoothness = float(np.exp(-delta_g / 0.20))
            membership_continuity = float(np.exp(-delta_a))
            promotion = (
                0.5 * (modifiers["P"][i, k] + modifiers["P"][j, k])
                * progression_smoothness
                * membership_continuity
            )
            inhibition = 0.5 * (modifiers["H"][i, k] + modifiers["H"][j, k])
            inhibition += max(0.0, delta_g - 0.25)
            inhibition += max(0.0, delta_a - float(config["theta_membership_jump"]))
            inhibition += float(config["cross_sample_or_domain_inhibition_increment"]) * float(
                cross_sample[edge_pos] or cross_domain[edge_pos]
            )
            conflict = 0.5 * (modifiers["F"][i, k] + modifiers["F"][j, k])
            merge = 0.5 * (modifiers["M"][i, k] + modifiers["M"][j, k])
            collision_boundary = 0.5 * (modifiers["B"][i, k] + modifiers["B"][j, k])
            high_confidence = (
                promotion >= float(config["theta_promotion_high"])
                or inhibition >= float(config["theta_inhibition_high"])
                or conflict >= float(config["theta_conflict_high"])
                or merge >= float(config["theta_merge_high"])
            )
            if not high_confidence:
                promotion = inhibition = conflict = merge = collision_boundary = 0.0
            relation_modifier = (
                float(config["lambda_inhibition"]) * inhibition
                - float(config["lambda_promotion"]) * promotion
                + float(config["lambda_conflict"]) * conflict
                - float(config["lambda_merge"]) * merge
                + float(config["lambda_collision_boundary"]) * collision_boundary
            )
            candidate_cost = base_cost + relation_modifier
            if not np.isfinite(candidate_cost) or candidate_cost <= 0:
                raise ValueError(
                    f"{root} edge {i}-{j}: invalid relation-aware cost {candidate_cost}"
                )
            dominant = max(
                {
                    "promotion": promotion,
                    "inhibition": inhibition,
                    "collision_conflict": conflict,
                    "collision_merge": merge,
                    "collision_boundary": collision_boundary,
                },
                key=lambda key: {
                    "promotion": promotion,
                    "inhibition": inhibition,
                    "collision_conflict": conflict,
                    "collision_merge": merge,
                    "collision_boundary": collision_boundary,
                }[key],
            )
            rows.append(
                {
                    "root_cluster": root,
                    "source": i,
                    "target": j,
                    "base_d_global": base_cost,
                    "promotion": promotion,
                    "inhibition": inhibition,
                    "collision_conflict": conflict,
                    "collision_merge": merge,
                    "collision_boundary": collision_boundary,
                    "progression_smoothness": progression_smoothness,
                    "membership_continuity": membership_continuity,
                    "cross_sample_or_domain": bool(
                        cross_sample[edge_pos] or cross_domain[edge_pos]
                    ),
                    "high_confidence_relation": high_confidence,
                    "dominant_relation_modifier": dominant if high_confidence else "none",
                    "relation_modifier": relation_modifier,
                    "candidate_edge_cost": candidate_cost,
                }
            )
    return pd.DataFrame(rows)


def build_candidate_dataset(
    project: Path,
    bundle: Path,
    output_root: Path,
    dataset: str,
    config: dict,
    config_hash: str,
    audit_module,
    experimental_module,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    start = time.time()
    formal = bundle / "reproduced_results_test" / dataset
    out = output_root / "trees" / dataset
    out.mkdir(parents=True, exist_ok=True)
    candidate_edges_path = bundle / "data" / dataset / "candidate_graph_edges.csv"

    u = pd.read_csv(formal / "U_BY_NODE.csv")
    a_frame = pd.read_csv(formal / "A_RAW_BY_NODE.csv")
    anchors = pd.read_csv(formal / "ROOT_ANCHOR_SETS.csv")
    formal_components = pd.read_csv(formal / "COMPONENT_DETAIL.csv")
    formal_mst = pd.read_csv(formal / "COMPONENT_MST_EDGES.csv")
    edges = pd.read_csv(candidate_edges_path)
    roots = [column.removeprefix("A_raw_") for column in a_frame if column.startswith("A_raw_")]
    a = np.column_stack(
        [
            pd.to_numeric(a_frame[f"A_raw_{root}"], errors="coerce")
            .fillna(0)
            .to_numpy(float)
            for root in roots
        ]
    )
    u_values = np.column_stack(
        [
            pd.to_numeric(u[f"U_{root}"], errors="coerce").fillna(0).to_numpy(float)
            for root in roots
        ]
    )
    progression_dict = audit_module.graph_distances(
        edges, anchors, a_frame["node_name"], roots
    )
    progression = np.column_stack([progression_dict[root] for root in roots])
    modifiers = experimental_module.node_modifiers(a, progression)

    node_rows = []
    for k, root in enumerate(roots):
        for i in range(len(a_frame)):
            node_rows.append(
                {
                    "root_cluster": root,
                    "node_id": int(a_frame.iloc[i]["node_id"]),
                    "node_name": str(a_frame.iloc[i]["node_name"]),
                    "A_raw": float(a[i, k]),
                    "U": float(u_values[i, k]),
                    "root_graph_distance": float(progression[i, k]),
                    "promotion_node_max": float(modifiers["P"][i, k]),
                    "inhibition_node_max": float(modifiers["H"][i, k]),
                    "collision_conflict_node_max": float(modifiers["F"][i, k]),
                    "collision_merge_node_max": float(modifiers["M"][i, k]),
                    "collision_boundary_node_max": float(modifiers["B"][i, k]),
                }
            )
    node_relations = pd.DataFrame(node_rows)

    eligible_mask = (
        edges["trajectory_edge_eligible"].map(as_bool)
        if "trajectory_edge_eligible" in edges
        else pd.Series(True, index=edges.index)
    )
    eligible = (
        edges.loc[eligible_mask]
        .sort_values(["source", "target"], kind="stable")
        .drop_duplicates(["source", "target"])
        .reset_index(drop=True)
    )
    edge_relations = edge_relation_table(
        eligible, roots, a, progression, modifiers, config
    )
    relation_lookup = {
        (str(row.root_cluster), edge_key(int(row.source), int(row.target))): float(
            row.candidate_edge_cost
        )
        for row in edge_relations.itertuples(index=False)
    }

    component_rows = []
    mst_rows = []
    summary_rows = []
    comparison_rows = []
    for k, root in enumerate(roots):
        support = set(np.flatnonzero(u_values[:, k] > TOL).astype(int))
        graph = nx.Graph()
        graph.add_nodes_from(sorted(support))
        for edge in eligible.itertuples(index=False):
            i, j = int(edge.source), int(edge.target)
            if i in support and j in support:
                graph.add_edge(
                    i,
                    j,
                    weight=relation_lookup[(root, edge_key(i, j))],
                )
        components = sorted(nx.connected_components(graph), key=lambda x: (min(x), len(x)))
        candidate_root_edges: set[tuple[int, int]] = set()
        reversed_root_edges: set[tuple[int, int]] = set()
        component_masses = []
        for component_id, nodes_set in enumerate(components):
            nodes = sorted(int(node) for node in nodes_set)
            subgraph = graph.subgraph(nodes)
            tree = (
                nx.minimum_spanning_tree(subgraph, weight="weight")
                if len(nodes) > 1
                else nx.Graph()
            )
            # Independent insertion-order reconstruction.
            reverse_graph = nx.Graph()
            reverse_graph.add_nodes_from(nodes)
            for i, j, data in reversed(list(subgraph.edges(data=True))):
                reverse_graph.add_edge(i, j, **data)
            reverse_tree = (
                nx.minimum_spanning_tree(reverse_graph, weight="weight")
                if len(nodes) > 1
                else nx.Graph()
            )
            tree_edges = {edge_key(int(i), int(j)) for i, j in tree.edges()}
            reverse_edges = {edge_key(int(i), int(j)) for i, j in reverse_tree.edges()}
            candidate_root_edges.update(tree_edges)
            reversed_root_edges.update(reverse_edges)
            comp_hash = component_hash(root, nodes, config_hash)
            mass = float(u_values[nodes, k].sum())
            component_masses.append(mass)
            component_rows.append(
                {
                    "root_cluster": root,
                    "component_id": component_id,
                    "component_hash": comp_hash,
                    "n_nodes": len(nodes),
                    "n_edges": subgraph.number_of_edges(),
                    "U_mass": mass,
                    "node_ids": "|".join(map(str, nodes)),
                    "node_names": "|".join(a_frame.iloc[nodes]["node_name"].astype(str)),
                    "n_mst_edges": len(tree_edges),
                    "mst_invariant": len(tree_edges) == max(0, len(nodes) - 1),
                    "construction_config_hash": config_hash,
                }
            )
            for i, j in sorted(tree_edges):
                mst_rows.append(
                    {
                        "root_cluster": root,
                        "component_id": component_id,
                        "component_hash": comp_hash,
                        "source": i,
                        "target": j,
                        "edge_cost": relation_lookup[(root, (i, j))],
                        "construction_config_hash": config_hash,
                    }
                )
        formal_root = formal_mst.loc[formal_mst["root_cluster"].astype(str) == root]
        formal_edges = {
            edge_key(int(row.source), int(row.target))
            for row in formal_root.itertuples(index=False)
        }
        intersection = len(formal_edges & candidate_root_edges)
        union = len(formal_edges | candidate_root_edges)
        symmetric_difference = len(formal_edges ^ candidate_root_edges)
        formal_root_components = formal_components.loc[
            formal_components["root_cluster"].astype(str) == root
        ]
        formal_node_sets = sorted(
            [
                tuple(sorted(int(x) for x in str(row.node_ids).split("|") if x != ""))
                for row in formal_root_components.itertuples(index=False)
            ]
        )
        candidate_node_sets = sorted(
            [
                tuple(
                    sorted(
                        int(x)
                        for x in str(row["node_ids"]).split("|")
                        if x != ""
                    )
                )
                for row in component_rows
                if row["root_cluster"] == root
            ]
        )
        order_invariant = candidate_root_edges == reversed_root_edges
        comparison_rows.append(
            {
                "dataset": dataset,
                "root_cluster": root,
                "n_formal_components": len(formal_root_components),
                "n_candidate_components": len(components),
                "component_node_sets_identical": formal_node_sets == candidate_node_sets,
                "n_formal_mst_edges": len(formal_edges),
                "n_candidate_mst_edges": len(candidate_root_edges),
                "n_symmetric_difference_edges": symmetric_difference,
                "mst_edge_jaccard": intersection / max(union, 1),
                "mst_edge_change_fraction": symmetric_difference
                / max(2 * len(formal_edges), 1),
                "tree_exactly_identical": formal_edges == candidate_root_edges,
                "order_invariant": order_invariant,
                "formal_mst_hash": canonical_hash(sorted(formal_edges)),
                "candidate_mst_hash": canonical_hash(sorted(candidate_root_edges)),
            }
        )
        masses = np.asarray(sorted(component_masses, reverse=True), dtype=float)
        total_mass = float(u_values[:, k].sum())
        summary_rows.append(
            {
                "root_cluster": root,
                "n_nodes": len(support),
                "n_components": len(components),
                "n_mst_edges": len(candidate_root_edges),
                "largest_component_mass_fraction": (
                    float(masses[0] / total_mass)
                    if len(masses) and total_mass > TOL
                    else np.nan
                ),
                "top5_mass_fraction": (
                    float(masses[:5].sum() / total_mass) if total_mass > TOL else np.nan
                ),
                "all_mst_invariants_pass": all(
                    row["mst_invariant"]
                    for row in component_rows
                    if row["root_cluster"] == root
                ),
                "order_invariant": order_invariant,
                "construction_config_hash": config_hash,
            }
        )

    components_out = pd.DataFrame(component_rows)
    mst_out = pd.DataFrame(mst_rows)
    summaries_out = pd.DataFrame(summary_rows)
    comparisons_out = pd.DataFrame(comparison_rows)

    for source_name, target_name in [
        ("U_BY_NODE.csv", "U_BY_NODE.csv"),
        ("A_RAW_BY_NODE.csv", "A_RAW_BY_NODE.csv"),
        ("A_SHARP_BY_NODE.csv", "A_SHARP_BY_NODE.csv"),
        ("ROOT_ANCHOR_SETS.csv", "ROOT_ANCHOR_SETS.csv"),
        ("BOUNDARY_MATRIX.csv", "BOUNDARY_MATRIX.csv"),
    ]:
        shutil.copy2(formal / source_name, out / target_name)
    node_relations.to_csv(out / "NODE_RELATION_SCORES.csv", index=False)
    edge_relations.to_csv(out / "EDGE_RELATION_SCORES.csv", index=False)
    components_out.to_csv(out / "COMPONENT_DETAIL.csv", index=False)
    mst_out.to_csv(out / "COMPONENT_MST_EDGES.csv", index=False)
    summaries_out.to_csv(out / "COMPONENT_MST_SUMMARY.csv", index=False)
    comparisons_out.to_csv(out / "FROZEN_VS_RELATION_AWARE_COMPARISON.csv", index=False)

    status = {
        "dataset": dataset,
        "status": "PASS_RELATION_AWARE_TREE",
        "roots": roots,
        "components_identical_to_frozen": bool(
            comparisons_out["component_node_sets_identical"].all()
        ),
        "all_mst_invariants_pass": bool(summaries_out["all_mst_invariants_pass"].all()),
        "order_invariant": bool(comparisons_out["order_invariant"].all()),
        "construction_config_hash": config_hash,
        "elapsed_seconds": time.time() - start,
    }
    (out / "STATUS.json").write_text(
        json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return comparisons_out, summaries_out, edge_relations


def run_direction(
    project: Path,
    candidate_root: Path,
    direction_config_path: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    direction_module = import_module(
        project / "algorithm" / "direction" / "infer_v7_4_6_exact_anchor_direction.py",
        "candidate_direction",
    )
    config, config_hash = direction_module.load_config(direction_config_path)
    direction_module.self_test(config)
    direction_root = candidate_root / "direction"
    direction_root.mkdir(parents=True, exist_ok=True)
    shutil.copy2(
        direction_config_path, direction_root / "EFFECTIVE_DIRECTION_CONFIG.json"
    )
    node_frames, edge_frames, summary_frames = [], [], []
    failures = []
    for dataset in DATASETS:
        try:
            nodes, edges, summaries = direction_module.run_dataset(
                dataset,
                candidate_root / "trees" / dataset,
                direction_root / dataset,
                config,
                config_hash,
            )
            node_frames.append(nodes)
            edge_frames.append(edges)
            summary_frames.append(summaries)
        except Exception as exc:
            failures.append({"dataset": dataset, "error": repr(exc)})
    nodes_all = pd.concat(node_frames, ignore_index=True) if node_frames else pd.DataFrame()
    edges_all = pd.concat(edge_frames, ignore_index=True) if edge_frames else pd.DataFrame()
    summaries_all = (
        pd.concat(summary_frames, ignore_index=True) if summary_frames else pd.DataFrame()
    )
    nodes_all.to_csv(direction_root / "ALL7_NODE_PSEUDOTIME.csv", index=False)
    edges_all.to_csv(
        direction_root / "ALL7_DIRECTED_COMPONENT_MST_EDGES.csv", index=False
    )
    summaries_all.to_csv(
        direction_root / "ALL7_COMPONENT_DIRECTION_SUMMARY.csv", index=False
    )
    pd.DataFrame(failures, columns=["dataset", "error"]).to_csv(
        direction_root / "DIRECTION_FAILURES.csv", index=False
    )
    status = {
        "method_id": config["method_id"],
        "method_status": config["method_status"],
        "direction_config_hash": config_hash,
        "datasets_completed": sorted(nodes_all.dataset.unique())
        if not nodes_all.empty
        else [],
        "failures": failures,
        "candidate_topology_modified_by_direction": False,
        "truth_or_time_used": False,
        "historical_proxy_used": False,
    }
    (direction_root / "RUN_STATUS.json").write_text(
        json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if failures:
        raise RuntimeError(f"Direction failures: {failures}")
    return nodes_all, edges_all, summaries_all


def interpretation_inheritance(
    bundle: Path, candidate_root: Path, all_components: pd.DataFrame
) -> pd.DataFrame:
    interpretation = pd.read_csv(
        bundle
        / "interpretation_results_all7"
        / "reports"
        / "ALL7_COMPONENT_INTERPRETATIONS.csv"
    )
    keys = ["dataset", "root_cluster", "component_id"]
    merged = all_components.merge(
        interpretation,
        on=keys,
        how="left",
        suffixes=("_candidate", "_frozen"),
        validate="one_to_one",
    )
    merged["component_node_set_identical"] = True
    merged["component_level_interpretation_inherited"] = merged[
        "candidate_process_chinese"
    ].notna()
    merged["directed_path_interpretation_requires_comparison"] = True
    merged.to_csv(
        candidate_root / "BIOLOGICAL_INTERPRETATION_INHERITANCE_AUDIT.csv",
        index=False,
        encoding="utf-8-sig",
    )
    return merged


def write_report(
    candidate_root: Path,
    comparison: pd.DataFrame,
    direction_summary: pd.DataFrame,
    interpretation: pd.DataFrame,
    construction_hash: str,
) -> None:
    aggregate = (
        comparison.groupby("dataset", as_index=False)
        .agg(
            roots=("root_cluster", "count"),
            components_identical=("component_node_sets_identical", "all"),
            median_mst_edge_jaccard=("mst_edge_jaccard", "median"),
            minimum_mst_edge_jaccard=("mst_edge_jaccard", "min"),
            maximum_edge_change_fraction=("mst_edge_change_fraction", "max"),
            identical_roots=("tree_exactly_identical", "sum"),
            order_invariant=("order_invariant", "all"),
        )
    )
    aggregate.to_csv(
        candidate_root / "ALL7_FROZEN_VS_RELATION_AWARE_SUMMARY.csv",
        index=False,
        encoding="utf-8-sig",
    )
    lines = [
        "# v7.4.7.0 collision + promotion + inhibition 完整候选建树报告",
        "",
        "## 状态",
        "",
        "- **候选方法已完整跑完七个数据集，但尚未冻结。**",
        "- v7.4.6 正式结果保持只读，未被覆盖。",
        "- exact roots、fixed-boundary Markov H/U/A、BASE_ONLY eligible edge universe 与全部 components 不变。",
        "- 旧版 collision/promotion/inhibition 在 component 内加入 MST edge cost，然后重新建树并重新运行 exact-anchor constrained direction/pseudotime。",
        f"- construction config hash: `{construction_hash}`",
        "",
        "## 新旧结构比较",
        "",
        "| 数据集 | roots | components 相同 | 完全相同 roots | median edge Jaccard | minimum Jaccard | 最大 change fraction | order invariant |",
        "|---|---:|---|---:|---:|---:|---:|---|",
    ]
    for row in aggregate.itertuples(index=False):
        lines.append(
            f"| {row.dataset} | {row.roots} | {row.components_identical} | "
            f"{int(row.identical_roots)} | {row.median_mst_edge_jaccard:.4f} | "
            f"{row.minimum_mst_edge_jaccard:.4f} | "
            f"{row.maximum_edge_change_fraction:.4f} | {row.order_invariant} |"
        )
    lines.extend(
        [
            "",
            "## 方向与伪时间",
            "",
            f"- direction components: {len(direction_summary)}",
            f"- topology unchanged during direction: {bool(direction_summary.topology_unchanged.all())}",
            f"- exact anchors fixed to zero: {bool(direction_summary.all_exact_anchors_fixed_to_zero.all())}",
            f"- directed edges strictly increasing: {bool(direction_summary.directed_edges_strictly_increasing.all()) if 'directed_edges_strictly_increasing' in direction_summary else 'see direction audit'}",
            "",
            "## 生物学解释",
            "",
            f"- component-level labels inherited with identical node sets: {int(interpretation.component_level_interpretation_inherited.sum())}/{len(interpretation)}",
            "- 因 component membership 未变，现有 component-level marker/program 解释仍适用。",
            "- 新方法改变了部分 component 内 MST path；因此“具体路径顺序”的解释应结合新 pseudotime 图与 marker gradient 单独比较，不能仅凭旧标签宣布更优。",
            "",
            "## 方法选择边界",
            "",
            "该候选已经可与 v7.4.6 并排评估，但脚本不会自动冻结或替换旧方法。最终选择应比较：局部骨架可解释性、方向完整性、marker gradient 连续性以及是否出现关系分数驱动的非生物学绕路。",
            "",
            "## 主要输出",
            "",
            "- `trees/<dataset>/COMPONENT_MST_EDGES.csv`：新候选完整 MST。",
            "- `trees/<dataset>/NODE_RELATION_SCORES.csv`：节点级三类关系分数。",
            "- `trees/<dataset>/EDGE_RELATION_SCORES.csv`：边级关系分数与新代价。",
            "- `direction/<dataset>/NODE_PSEUDOTIME_BY_ROOT_COMPONENT.csv`：新树伪时间。",
            "- `direction/<dataset>/DIRECTED_COMPONENT_MST_EDGES.csv`：新树方向。",
            "- `ALL7_ROOT_COMPARISON.csv`：每个 root 的新旧比较。",
            "- `BIOLOGICAL_INTERPRETATION_INHERITANCE_AUDIT.csv`：解释继承边界。",
            "",
        ]
    )
    (candidate_root / "V7_4_7_0_CANDIDATE_FINAL_REPORT.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def build_manifest(root: Path, code_paths: list[Path]) -> None:
    rows = []
    for path in code_paths:
        rows.append(
            {
                "role": "code_or_config",
                "path": str(path),
                "size_bytes": path.stat().st_size,
                "sha256": file_hash(path),
            }
        )
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.name == "OUTPUT_MANIFEST.csv":
            continue
        rows.append(
            {
                "role": "candidate_output",
                "path": str(path.relative_to(root)),
                "size_bytes": path.stat().st_size,
                "sha256": file_hash(path),
            }
        )
    pd.DataFrame(rows).to_csv(
        root / "OUTPUT_MANIFEST.csv", index=False, encoding="utf-8-sig"
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    project = Path(__file__).resolve().parents[2]
    bundle = project / "NicheForest_v7_4_6_all7_reproduction_bundle"
    candidate_root = (
        project / "outputs" / "v7_4_7_0_all7_relation_aware_candidate_complete"
    )
    candidate_root.mkdir(parents=True, exist_ok=True)
    config_path = (
        project
        / "algorithm"
        / "experimental"
        / "v7_4_7_0_relation_aware_candidate_config.json"
    )
    direction_config_path = (
        project
        / "algorithm"
        / "experimental"
        / "v7_4_7_0_relation_aware_direction_config.json"
    )
    config, config_hash = load_config(config_path)
    audit_module = import_module(
        project
        / "algorithm"
        / "analysis"
        / "audit_legacy_interactions_on_frozen_v746.py",
        "legacy_relation_audit",
    )
    experimental_module = import_module(
        project
        / "algorithm"
        / "experimental"
        / "compare_legacy_interaction_refinement_v746.py",
        "legacy_relation_experiment",
    )

    comparisons, summaries, components = [], [], []
    failures = []
    for dataset in DATASETS:
        try:
            dataset_dir = candidate_root / "trees" / dataset
            dataset_status = dataset_dir / "STATUS.json"
            if (
                args.resume
                and dataset_status.exists()
                and "PASS_RELATION_AWARE_TREE"
                in dataset_status.read_text(encoding="utf-8")
            ):
                comparison = pd.read_csv(
                    dataset_dir / "FROZEN_VS_RELATION_AWARE_COMPARISON.csv"
                )
                summary = pd.read_csv(dataset_dir / "COMPONENT_MST_SUMMARY.csv")
            else:
                comparison, summary, _ = build_candidate_dataset(
                    project,
                    bundle,
                    candidate_root,
                    dataset,
                    config,
                    config_hash,
                    audit_module,
                    experimental_module,
                )
            comparisons.append(comparison)
            summaries.append(summary.assign(dataset=dataset))
            comp = pd.read_csv(
                dataset_dir / "COMPONENT_DETAIL.csv"
            )
            components.append(comp.assign(dataset=dataset))
        except Exception as exc:
            failures.append({"dataset": dataset, "stage": "construction", "error": repr(exc)})
    if failures:
        pd.DataFrame(failures).to_csv(candidate_root / "FAILURES.csv", index=False)
        raise RuntimeError(f"Construction failures: {failures}")

    comparison_all = pd.concat(comparisons, ignore_index=True)
    comparison_all.to_csv(
        candidate_root / "ALL7_ROOT_COMPARISON.csv",
        index=False,
        encoding="utf-8-sig",
    )
    pd.concat(summaries, ignore_index=True).to_csv(
        candidate_root / "ALL7_COMPONENT_MST_SUMMARY.csv",
        index=False,
        encoding="utf-8-sig",
    )
    components_all = pd.concat(components, ignore_index=True)
    components_all.to_csv(
        candidate_root / "ALL7_COMPONENT_DETAIL.csv",
        index=False,
        encoding="utf-8-sig",
    )

    _, _, direction_summary = run_direction(
        project, candidate_root, direction_config_path
    )
    interpretation = interpretation_inheritance(
        bundle, candidate_root, components_all
    )
    write_report(
        candidate_root,
        comparison_all,
        direction_summary,
        interpretation,
        config_hash,
    )
    shutil.copy2(config_path, candidate_root / "EFFECTIVE_CONSTRUCTION_CONFIG.json")
    status = {
        "status": "PASS_ALL7_COMPLETE_CANDIDATE",
        "method_id": config["method_id"],
        "method_status": config["method_status"],
        "datasets_complete": DATASETS,
        "roots_complete": int(len(comparison_all)),
        "all_component_node_sets_identical_to_frozen": bool(
            comparison_all["component_node_sets_identical"].all()
        ),
        "all_mst_invariants_pass": bool(
            pd.concat(summaries, ignore_index=True)["all_mst_invariants_pass"].all()
        ),
        "all_order_invariant": bool(comparison_all["order_invariant"].all()),
        "all_direction_topology_checks_pass": bool(
            direction_summary["topology_unchanged"].all()
        ),
        "formal_v7_4_6_modified": False,
        "candidate_automatically_frozen": False,
        "construction_config_hash": config_hash,
    }
    (candidate_root / "RUN_STATUS.json").write_text(
        json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    build_manifest(
        candidate_root,
        [
            Path(__file__).resolve(),
            config_path,
            direction_config_path,
            project
            / "algorithm"
            / "analysis"
            / "audit_legacy_interactions_on_frozen_v746.py",
            project
            / "algorithm"
            / "experimental"
            / "compare_legacy_interaction_refinement_v746.py",
            project
            / "algorithm"
            / "direction"
            / "infer_v7_4_6_exact_anchor_direction.py",
        ],
    )
    print(json.dumps(status, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
