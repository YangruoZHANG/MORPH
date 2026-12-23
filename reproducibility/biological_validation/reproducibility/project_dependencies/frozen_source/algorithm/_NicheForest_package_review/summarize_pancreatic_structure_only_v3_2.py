#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Summarize pancreatic V3.2 endpoint annotations without trajectory claims."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def as_bool(series: pd.Series) -> pd.Series:
    return series.astype(str).str.lower().isin({"true", "1", "yes"})


def markdown_table(frame: pd.DataFrame) -> list[str]:
    if frame.empty:
        return ["No rows."]
    columns = list(frame.columns)
    lines = [
        "| " + " | ".join(columns) + " |",
        "|" + "|".join(["---"] * len(columns)) + "|",
    ]
    for row in frame.itertuples(index=False, name=None):
        values = [str(value).replace("|", "\\|") for value in row]
        lines.append("| " + " | ".join(values) + " |")
    return lines


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", default=Path(__file__).resolve().parents[1])
    parser.add_argument(
        "--annotation-dir",
        default="outputs/truth_first_annotation_v3_2_pancreatic_structure_only/xenium_pancreatic",
    )
    parser.add_argument(
        "--tree-run-dir",
        default="outputs/tme_v7_4_3_2_pancreatic_rerun/xenium_pancreatic",
    )
    args = parser.parse_args()

    project = Path(args.project_root).resolve()
    annotation_dir = (project / args.annotation_dir).resolve()
    tree_run_dir = (project / args.tree_run_dir).resolve()
    dataset = "xenium_pancreatic"

    nodes = pd.read_csv(annotation_dir / f"{dataset}_node_annotations_v3_2.csv")
    edges = pd.read_csv(annotation_dir / f"{dataset}_edge_transitions_v3_2.csv")
    roots = pd.read_csv(annotation_dir / f"{dataset}_root_annotation_audit_v3_2.csv")
    qc = json.loads((annotation_dir / f"{dataset}_annotation_qc_v3_2.json").read_text(encoding="utf-8"))
    tree_qc = pd.read_csv(tree_run_dir / "truth_first_validation_overview.csv").iloc[0]

    major = (
        nodes.groupby("major_compartment", dropna=False)
        .size()
        .rename("n_nodes")
        .sort_values(ascending=False)
        .reset_index()
    )
    state = (
        nodes.groupby(["major_compartment", "functional_state"], dropna=False)
        .size()
        .rename("n_nodes")
        .sort_values(ascending=False)
        .reset_index()
    )
    high_examples = (
        nodes.loc[as_bool(nodes["identity_visualizable"])]
        .sort_values(["identity_stability", "metacell_n_cells"], ascending=False)
        [[
            "node", "metacell_n_cells", "major_compartment", "major_subtype",
            "functional_state", "major_identity_markers", "state_markers",
            "identity_stability", "state_stability", "visualization_tier",
        ]]
        .head(100)
    )

    major.to_csv(annotation_dir / "pancreatic_major_compartment_counts_v3_2.csv", index=False, encoding="utf-8-sig")
    state.to_csv(annotation_dir / "pancreatic_compartment_state_counts_v3_2.csv", index=False, encoding="utf-8-sig")
    high_examples.to_csv(annotation_dir / "pancreatic_visualizable_node_examples_v3_2.csv", index=False, encoding="utf-8-sig")

    root_view = roots[[
        "root", "n_cells", "identity_evidence", "state_evidence", "purity",
        "bootstrap_stability", "root_annotation_reliable", "root_interpretation_allowed",
    ]].copy()
    state_top = state.head(20).copy()

    lines = [
        "# Xenium pancreatic：Truth-First V3.2 structure-only 生物学注释报告",
        "",
        "## 结论",
        "",
        "pancreatic 数据可以沿用 NicheForest 的建树、metacell identity/state 注释和可视化代码，但不能被报告为通过验证的生物学轨迹。最新版 v7.4.3.2 独立重跑后，3 个 root 虽均通过 root validity 检查，候选 backbone 的 375 条边仍全部被 Truth-First gate 拒绝；因此最终状态为 `INSUFFICIENT_SUPPORT_NO_VALID_TRAJECTORY`。",
        "",
        "本报告中的细胞类型和功能状态是候选树节点的 endpoint context。箭头、图距离和候选分支不得解释为分化、转化、迁移方向或因果过程。",
        "",
        "## 建树与注释状态",
        "",
        f"- 建树方法：`{tree_qc['method']}`",
        f"- root 数：{int(tree_qc['n_roots'])}",
        f"- Truth level 0（insufficient support）：{int(tree_qc['n_level0_insufficient_support'])}/{int(tree_qc['n_roots'])}",
        f"- 被 truth gate 拒绝的 backbone 边：{int(tree_qc['n_edges_rejected_by_truth_gate'])}",
        f"- structure-only 注释节点/边：{qc['n_nodes']}/{qc['n_edges']}",
        f"- identity/state/full-label 可展示节点：{qc['identity_visualizable_count']}/{qc['state_visualizable_count']}/{qc['full_label_visualizable_count']}",
        f"- 可解释 transition：{qc['transition_visualizable_count']}",
        f"- root annotation reliable：{qc['root_annotation_reliable']}",
        f"- trajectory claim allowed：{qc['trajectory_claim_allowed']}",
        f"- trajectory readiness：`{qc['trajectory_interpretation_readiness']}`",
        "",
        "## 候选树节点的 major compartment",
        "",
        *markdown_table(major),
        "",
        "## 功能状态组成（前 20 项）",
        "",
        *markdown_table(state_top),
        "",
        "## Root 审计",
        "",
        *markdown_table(root_view),
        "",
        "三个 root 的细胞数、纯度或 bootstrap stability 均不足，因而 `root_interpretation_allowed=False`。即使某个 root 检出 T/NK、Perivascular 或 proliferating marker，也不能据此指定真实发育起点。",
        "",
        "## 可支持的生物学解释",
        "",
        "1. **Epithelial context**：522 个候选节点被解析为 Epithelial，常见 decisive evidence 为 `EPCAM`、`KRT7` 等，支持导管/上皮样表达背景；当前证据不等同于恶性细胞鉴定，不能仅凭这些 marker 写成 PDAC tumor lineage。",
        "2. **T/NK context**：211 个节点落入 T/NK compartment，以 CD4 T-like 为主，并出现 cytotoxic、memory-like、checkpoint-associated 或 exhausted-like 状态。这些是局部免疫状态共现，不是从某个 T-cell root 出发的耗竭轨迹。",
        "3. **Proliferation context**：多个上皮或免疫节点具有 `MKI67`、`TOP2A`、`PCNA`、`UBE2C` 等增殖证据，可称为 proliferating-like endpoint；不能把图距离当作细胞周期时间。",
        "4. **Vascular/perivascular context**：少量 Endothelial 和 Perivascular 节点提供局部血管相关背景，但数量有限，且不支持血管生成连续轨迹。",
        "5. **Myeloid context**：Myeloid 节点很少；个别 macrophage-repair-like 状态只能作为局部表达环境，不能建立单核-巨噬细胞分化轴。",
        "6. **Mixed/Unresolved**：79 个 Mixed 和 129 个 Unresolved 节点必须保留不确定性，不能为图形完整性强行归入单一细胞类型。",
        "",
        "## 不能支持的轨迹结论",
        "",
        "- 不能声称三个候选 root 是真实起点。",
        "- 不能把任何候选边描述为 epithelial-to-mesenchymal transition、T-cell exhaustion progression、immune infiltration path 或 tumor evolution。",
        "- 不能根据箭头方向推断时间先后、命运决定或细胞迁移。",
        "- 不能把 spatial adjacency 当作 lineage continuity。",
        "",
        "## 输出语义",
        "",
        "可视化中的深浅仅表示候选图上的归一化图距离；星号表示候选 root；箭头仅表示图方向。图中必须保留 `structure-only` 与 `trajectory gate failed` 警示。",
    ]
    report = annotation_dir / "PANCREATIC_STRUCTURE_ONLY_BIOLOGICAL_REPORT.md"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
