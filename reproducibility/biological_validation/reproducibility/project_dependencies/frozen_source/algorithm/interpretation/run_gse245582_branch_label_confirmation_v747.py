#!/usr/bin/env python3
"""Confirm paper-grade GSE245582 trajectory labels across models and branches."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import anndata as ad
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from run_condition_stratified_trajectory_validation_v747 import (
    dense_selected_expression,
    fit_wls,
    sha256,
    sign_fraction,
)


PROGRAM_ZH = {
    "macrophage_phagocytic_lipid": "髓系吞噬与脂质处理",
    "ecm_remodeling_fibroblast": "细胞外基质重塑",
    "interferon_response": "干扰素应答",
    "sterol_cholesterol_biosynthesis": "胆固醇/甾醇生物合成",
    "epithelial_mesenchymal_transition": "上皮—间质转化",
}


def nuisance_matrix(frame: pd.DataFrame, covariates: list[str]) -> np.ndarray:
    pieces = [pd.Series(1.0, index=frame.index, name="intercept")]
    for column in covariates:
        values = frame[column].fillna("missing").astype(str)
        dummies = pd.get_dummies(values, prefix=column, drop_first=True, dtype=float)
        for name in dummies.columns:
            pieces.append(dummies[name])
    matrix = pd.concat(pieces, axis=1).astype(float)
    keep = [True]
    seen: set[bytes] = set()
    for j in range(1, matrix.shape[1]):
        values = matrix.iloc[:, j].to_numpy(float)
        key = values.tobytes()
        valid = np.std(values) > 1e-12 and key not in seen
        keep.append(valid)
        if valid:
            seen.add(key)
    return matrix.iloc[:, keep].to_numpy(float)


def partial_coefficient(
    frame: pd.DataFrame,
    score_column: str,
    covariates: list[str],
    pt_values: np.ndarray | None = None,
) -> float:
    work = frame.dropna(subset=[score_column, "pt_scaled"]).copy()
    if len(work) < 4 or work["pt_scaled"].nunique() < 3:
        return np.nan
    y = work[score_column].to_numpy(float)
    x = work["pt_scaled"].to_numpy(float) if pt_values is None else np.asarray(pt_values, float)
    weights = np.sqrt(np.maximum(work["n_cells"].to_numpy(float), 1.0))
    z = nuisance_matrix(work, covariates)
    zw = z * weights[:, None]
    yw = y * weights
    xw = x * weights
    y_res = yw - zw @ np.linalg.lstsq(zw, yw, rcond=None)[0]
    x_res = xw - zw @ np.linalg.lstsq(zw, xw, rcond=None)[0]
    denominator = float(np.dot(x_res, x_res))
    if denominator <= 1e-12:
        return np.nan
    return float(np.dot(x_res, y_res) / denominator)


def fast_permutation(
    frame: pd.DataFrame,
    score_column: str,
    covariates: list[str],
    stratum: str,
    n_permutations: int,
    rng: np.random.Generator,
) -> tuple[float, list[float]]:
    work = frame.dropna(subset=[score_column, "pt_scaled"]).copy().reset_index(drop=True)
    observed = partial_coefficient(work, score_column, covariates)
    original = work["pt_scaled"].to_numpy(float)
    groups = [
        np.asarray(indices, dtype=int)
        for indices in work.groupby(stratum, dropna=False, observed=False).indices.values()
        if len(indices) > 1
    ]
    null = []
    for _ in range(n_permutations):
        permuted = original.copy()
        for indices in groups:
            permuted[indices] = rng.permutation(original[indices])
        null.append(partial_coefficient(work, score_column, covariates, permuted))
    finite = np.asarray([x for x in null if np.isfinite(x)], dtype=float)
    p_value = (
        float((1 + np.sum(np.abs(finite) >= abs(observed))) / (1 + len(finite)))
        if np.isfinite(observed) and len(finite)
        else np.nan
    )
    return p_value, null


def directed_root_to_leaf_paths(edges: pd.DataFrame, root: str, component_id: int) -> list[dict[str, Any]]:
    selected = edges[
        edges["root_cluster"].astype(str).eq(root)
        & pd.to_numeric(edges["component_id"], errors="coerce").eq(component_id)
        & edges["direction_status"].astype(str).eq("exact_anchor_outward")
    ]
    graph = nx.DiGraph()
    graph.add_edges_from(
        zip(selected["oriented_source"].astype(int), selected["oriented_target"].astype(int))
    )
    sources = [node for node in graph if graph.in_degree(node) == 0]
    leaves = [node for node in graph if graph.out_degree(node) == 0]
    paths = []
    for leaf in sorted(leaves):
        candidates = [source for source in sources if source == leaf or nx.has_path(graph, source, leaf)]
        if len(candidates) != 1:
            continue
        source = candidates[0]
        path = nx.shortest_path(graph, source, leaf)
        paths.append(
            {
                "branch_id": f"{root}_A{source}_L{leaf}",
                "anchor_node_id": int(source),
                "leaf_node_id": int(leaf),
                "node_ids": [int(x) for x in path],
                "n_nodes": len(path),
            }
        )
    return paths


def formal_label(root: str, accepted: list[str]) -> tuple[str, str]:
    accepted_set = set(accepted)
    microenvironment = {
        "macrophage_phagocytic_lipid",
        "ecm_remodeling_fibroblast",
        "interferon_response",
    }
    if microenvironment.issubset(accepted_set):
        return (
            "髓系吞噬/脂质处理—ECM重塑—干扰素应答耦合的肿瘤微环境重塑轨迹",
            "cross_model_branch_confirmed_composite",
        )
    if accepted:
        ordered = [
            x
            for x in [
                "macrophage_phagocytic_lipid",
                "ecm_remodeling_fibroblast",
                "interferon_response",
                "sterol_cholesterol_biosynthesis",
                "epithelial_mesenchymal_transition",
            ]
            if x in accepted_set
        ]
        return "—".join(PROGRAM_ZH[x] for x in ordered) + "相关状态重塑轨迹", "cross_model_branch_confirmed"
    if root == "C41":
        return (
            "治疗时序相关的肿瘤上皮状态重组轨迹（未识别跨模型稳定的单一分子程序）",
            "formal_condition_associated_structure_label",
        )
    return "条件相关的肿瘤微环境状态重塑轨迹（分子程序未通过跨模型确认）", "formal_condition_associated_structure_label"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("algorithm/interpretation/gse245582_branch_label_confirmation_v747.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/reports/all7_biological_report/gse245582_branch_label_confirmation_v747"),
    )
    args = parser.parse_args()
    project = args.project_root.resolve()
    config_path = (project / args.config).resolve()
    output = (project / args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config_hash = sha256(config_path)
    script_hash = sha256(Path(__file__).resolve())
    bundle = project / "NicheForest_v7_4_6_all7_reproduction_bundle"
    h5ad_path = bundle / "data/raw_h5ad/GSE245582.h5ad"
    mapping_path = bundle / "data/GSE245582/cell_to_metacell.csv"
    geneset_path = bundle / "config/BIOLOGICAL_PROCESS_GENE_SETS.csv"
    direction_dir = project / "outputs/v7_4_7_0_all7_relation_aware_FINAL/direction/GSE245582"
    node_path = direction_dir / "NODE_PSEUDOTIME_BY_ROOT_COMPONENT.csv"
    edge_path = direction_dir / "DIRECTED_COMPONENT_MST_EDGES.csv"
    lock = {
        "method_id": config["method_id"],
        "config_sha256": config_hash,
        "analysis_script_sha256": script_hash,
        "locked_before_model_split_and_branch_results": True,
        "formal_inputs_read_only": True,
        "tree_mutated": False,
        "direction_mutated": False,
        "membership_mutated": False,
        "thresholds_mutated": False,
        "input_hashes": {
            "h5ad": sha256(h5ad_path),
            "mapping": sha256(mapping_path),
            "gene_sets": sha256(geneset_path),
            "direction_nodes": sha256(node_path),
            "direction_edges": sha256(edge_path),
        },
    }
    (output / "CONFIG_LOCK.json").write_text(json.dumps(lock, indent=2), encoding="utf-8")
    print(f"[CONFIG_LOCK] {config_hash}", flush=True)

    mapping = pd.read_csv(mapping_path).sort_values("cell_index").reset_index(drop=True)
    nodes_all = pd.read_csv(node_path)
    edges_all = pd.read_csv(edge_path)
    adata = ad.read_h5ad(h5ad_path, backed="r")
    if len(mapping) != adata.n_obs or not np.array_equal(
        mapping["cell_index"].to_numpy(int), np.arange(adata.n_obs)
    ):
        raise RuntimeError("GSE245582 cell-ID universe does not align exactly")
    if not np.array_equal(mapping["cell_name"].astype(str), adata.obs_names.astype(str)):
        raise RuntimeError("GSE245582 cell names do not align exactly")

    base_sets = (
        pd.read_csv(geneset_path).groupby("process_label", sort=False)["gene"].apply(list).to_dict()
    )
    base_sets.update(config["additional_gene_sets"])
    requested = sorted(
        {candidate for target in config["targets"] for candidate in target["candidates"]}
    )
    upper = {str(g).upper(): i for i, g in enumerate(adata.var_names)}
    available: dict[str, list[str]] = {}
    symbols = set()
    for programme in requested:
        available[programme] = [
            str(g).upper() for g in base_sets[programme] if str(g).upper() in upper
        ]
        symbols.update(available[programme])
    symbols = sorted(symbols)
    indices = [upper[symbol] for symbol in symbols]
    source = "log_normalized" if "log_normalized" in adata.layers else "X"
    expression = dense_selected_expression(adata, indices, source)
    means, sds = expression.mean(axis=0), expression.std(axis=0)
    sds[sds <= 1e-8] = 1.0
    z = (expression - means) / sds
    symbol_local = {symbol: i for i, symbol in enumerate(symbols)}
    programme_scores = {
        programme: z[:, [symbol_local[g] for g in genes]].mean(axis=1)
        if genes
        else np.full(adata.n_obs, np.nan)
        for programme, genes in available.items()
    }
    metadata = adata.obs.reset_index(drop=True).copy()
    for column in ["model", "timepoint", "slice", "sample"]:
        values = metadata[column].astype(object)
        metadata[column] = values.where(pd.notna(values), "missing").astype(str)

    model_rows: list[dict[str, Any]] = []
    branch_rows: list[dict[str, Any]] = []
    loo_rows: list[dict[str, Any]] = []
    null_rows: list[dict[str, Any]] = []
    rng = np.random.default_rng(int(config["seed"]))
    target_aggregates: dict[str, pd.DataFrame] = {}
    target_paths: dict[str, list[dict[str, Any]]] = {}

    for target in config["targets"]:
        root = str(target["root_cluster"])
        component_id = int(target["component_id"])
        key = f"GSE245582__{root}__component_{component_id}"
        nodes = nodes_all[
            nodes_all["root_cluster"].astype(str).eq(root)
            & pd.to_numeric(nodes_all["component_id"], errors="coerce").eq(component_id)
        ].copy()
        node_map = nodes.set_index(nodes["node_name"].astype(str))[
            ["node_id", "constrained_pseudotime"]
        ].to_dict("index")
        metacells = mapping["metacell_id"].astype(str)
        selected = metacells.isin(node_map).to_numpy()
        frame = pd.DataFrame(
            {
                "node_name": metacells[selected].to_numpy(),
                "node_id": metacells[selected].map(lambda x: int(node_map[x]["node_id"])).to_numpy(),
                "pseudotime": metacells[selected]
                .map(lambda x: float(node_map[x]["constrained_pseudotime"]))
                .to_numpy(),
            }
        )
        for column in ["model", "timepoint", "slice", "sample"]:
            frame[column] = metadata.loc[selected, column].to_numpy()
        for programme in target["candidates"]:
            frame[f"score__{programme}"] = programme_scores[programme][selected]
        group_columns = ["node_name", "node_id", "model", "timepoint", "slice", "sample"]
        aggregation: dict[str, tuple[str, str]] = {
            "n_cells": ("pseudotime", "size"),
            "pseudotime": ("pseudotime", "first"),
        }
        for programme in target["candidates"]:
            aggregation[f"score__{programme}"] = (f"score__{programme}", "mean")
        aggregate = frame.groupby(group_columns, observed=False, dropna=False).agg(**aggregation).reset_index()
        aggregate = aggregate[
            aggregate["n_cells"] >= int(config["minimum_cells_per_aggregate"])
        ].reset_index(drop=True)
        pt_min, pt_max = aggregate["pseudotime"].min(), aggregate["pseudotime"].max()
        aggregate["pt_scaled"] = (
            (aggregate["pseudotime"] - pt_min) / (pt_max - pt_min) if pt_max > pt_min else 0.0
        )
        paths = [
            path
            for path in directed_root_to_leaf_paths(edges_all, root, component_id)
            if path["n_nodes"] >= int(config["minimum_nodes_per_branch"])
        ]
        target_aggregates[key] = aggregate
        target_paths[key] = paths
        print(f"[TARGET] {root}: cells={selected.sum()} aggregates={len(aggregate)} branches={len(paths)}", flush=True)

        for programme in target["candidates"]:
            score_column = f"score__{programme}"
            for model_name in config["models"]:
                model_frame = aggregate[aggregate["model"].eq(model_name)].copy().reset_index(drop=True)
                observed = fit_wls(
                    model_frame,
                    score_column,
                    config["adjustment_covariates"],
                    config["sample_column"],
                )
                permutation_p, null = fast_permutation(
                    model_frame,
                    score_column,
                    config["adjustment_covariates"],
                    config["primary_permutation_stratum"],
                    int(config["n_permutations_per_model_candidate"]),
                    rng,
                )
                for permutation_id, coefficient in enumerate(null):
                    null_rows.append(
                        {
                            "target_key": key,
                            "program": programme,
                            "model": model_name,
                            "permutation_id": permutation_id,
                            "coefficient": coefficient,
                        }
                    )
                branch_coefficients = []
                for path in paths:
                    branch_frame = model_frame[
                        model_frame["node_id"].isin(path["node_ids"])
                    ].copy()
                    eligible = (
                        len(branch_frame) >= int(config["minimum_rows_per_branch_model"])
                        and int(branch_frame["n_cells"].sum())
                        >= int(config["minimum_cells_per_branch_model"])
                        and branch_frame["pt_scaled"].nunique()
                        >= int(config["minimum_unique_pseudotime_per_branch"])
                    )
                    coefficient = (
                        partial_coefficient(
                            branch_frame,
                            score_column,
                            config["adjustment_covariates"],
                        )
                        if eligible
                        else np.nan
                    )
                    if eligible and np.isfinite(coefficient):
                        branch_coefficients.append(coefficient)
                    branch_rows.append(
                        {
                            "target_key": key,
                            "root_cluster": root,
                            "component_id": component_id,
                            "program": programme,
                            "model": model_name,
                            "branch_id": path["branch_id"],
                            "anchor_node_id": path["anchor_node_id"],
                            "leaf_node_id": path["leaf_node_id"],
                            "n_path_nodes": path["n_nodes"],
                            "n_rows": len(branch_frame),
                            "n_cells": int(branch_frame["n_cells"].sum()),
                            "eligible": eligible,
                            "coefficient": coefficient,
                        }
                    )
                recurrence = sign_fraction(branch_coefficients, observed["coefficient"])
                loo_coefficients = []
                for timepoint in sorted(model_frame["timepoint"].unique()):
                    subset = model_frame[~model_frame["timepoint"].eq(timepoint)]
                    coefficient = partial_coefficient(
                        subset, score_column, config["adjustment_covariates"]
                    )
                    loo_coefficients.append(coefficient)
                    loo_rows.append(
                        {
                            "target_key": key,
                            "program": programme,
                            "model": model_name,
                            "omitted_timepoint": timepoint,
                            "coefficient": coefficient,
                        }
                    )
                model_rows.append(
                    {
                        "target_key": key,
                        "root_cluster": root,
                        "component_id": component_id,
                        "program": programme,
                        "model": model_name,
                        "available_genes": len(available[programme]),
                        "available_gene_symbols": "|".join(available[programme]),
                        **observed,
                        "permutation_p_value": permutation_p,
                        "n_eligible_branches": len(branch_coefficients),
                        "branch_sign_recurrence": recurrence,
                        "leave_one_timepoint_sign_fraction": sign_fraction(
                            loo_coefficients, observed["coefficient"]
                        ),
                    }
                )
    adata.file.close()

    model_frame = pd.DataFrame(model_rows)
    model_frame["permutation_fdr_bh"] = np.nan
    for _, indices_group in model_frame.groupby(["target_key", "model"]).groups.items():
        p_values = model_frame.loc[indices_group, "permutation_p_value"].to_numpy(float)
        model_frame.loc[indices_group, "permutation_fdr_bh"] = multipletests(
            p_values, method="fdr_bh"
        )[1]

    confirmation_rows = []
    label_rows = []
    thresholds = config["confirmation"]
    for target in config["targets"]:
        root = str(target["root_cluster"])
        component_id = int(target["component_id"])
        key = f"GSE245582__{root}__component_{component_id}"
        accepted = []
        for programme in target["candidates"]:
            rows = model_frame[
                model_frame["target_key"].eq(key) & model_frame["program"].eq(programme)
            ].set_index("model")
            model_ok = {}
            for model_name in config["models"]:
                row = rows.loc[model_name]
                model_ok[model_name] = bool(
                    int(row["available_genes"]) >= 3
                    and float(row["permutation_fdr_bh"])
                    <= float(thresholds["per_model_permutation_fdr_alpha"])
                    and int(row["n_eligible_branches"])
                    >= int(thresholds["minimum_eligible_branches_per_model"])
                    and float(row["branch_sign_recurrence"])
                    >= float(thresholds["minimum_branch_sign_recurrence_per_model"])
                    and float(row["leave_one_timepoint_sign_fraction"])
                    >= float(thresholds["minimum_leave_one_timepoint_sign_fraction_per_model"])
                )
            coefficients = [float(rows.loc[m, "coefficient"]) for m in config["models"]]
            same_direction = bool(
                np.all(np.isfinite(coefficients))
                and np.sign(coefficients[0]) == np.sign(coefficients[1])
            )
            confirmed = all(model_ok.values()) and (
                same_direction or not thresholds["require_same_global_direction_in_both_models"]
            )
            if confirmed:
                accepted.append(programme)
            confirmation_rows.append(
                {
                    "target_key": key,
                    "root_cluster": root,
                    "component_id": component_id,
                    "program": programme,
                    "model_WM4007_pass": model_ok["WM4007"],
                    "model_WM4237_pass": model_ok["WM4237"],
                    "same_global_direction": same_direction,
                    "confirmed": confirmed,
                    "confirmed_direction": (
                        "increasing"
                        if confirmed and coefficients[0] > 0
                        else "decreasing"
                        if confirmed
                        else ""
                    ),
                    "config_sha256": config_hash,
                }
            )
        label, status = formal_label(root, accepted)
        label_rows.append(
            {
                "dataset": "GSE245582",
                "root_cluster": root,
                "component_id": component_id,
                "formal_trajectory_label_chinese": label,
                "label_status": status,
                "confirmed_programs": "|".join(accepted),
                "n_confirmed_programs": len(accepted),
                "config_sha256": config_hash,
                "tree_modified": False,
            }
        )

    confirmation_frame = pd.DataFrame(confirmation_rows)
    labels_frame = pd.DataFrame(label_rows)
    model_frame.to_csv(output / "MODEL_SPECIFIC_PROGRAM_CONFIRMATION.csv", index=False, encoding="utf-8-sig")
    confirmation_frame.to_csv(output / "CANDIDATE_CONFIRMATION_SUMMARY.csv", index=False, encoding="utf-8-sig")
    labels_frame.to_csv(output / "FORMAL_TRAJECTORY_LABELS.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(branch_rows).to_csv(output / "ROOT_TO_LEAF_BRANCH_RESULTS.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(loo_rows).to_csv(output / "LEAVE_ONE_TIMEPOINT_OUT_RESULTS.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(null_rows).to_csv(output / "MODEL_SPLIT_PERMUTATION_NULL.csv", index=False, encoding="utf-8-sig")

    # Compact model-specific coefficient figures.
    for root in ["C00", "C08", "C41"]:
        subset = model_frame[model_frame["root_cluster"].eq(root)].copy()
        fig, ax = plt.subplots(figsize=(9, 4.8))
        programmes = list(dict.fromkeys(subset["program"]))
        y = np.arange(len(programmes))
        offsets = {"WM4007": -0.12, "WM4237": 0.12}
        colours = {"WM4007": "#2b8cbe", "WM4237": "#e34a33"}
        for model_name in config["models"]:
            current = subset.set_index(["program", "model"])
            values = [current.loc[(p, model_name), "coefficient"] for p in programmes]
            lows = [current.loc[(p, model_name), "ci_low"] for p in programmes]
            highs = [current.loc[(p, model_name), "ci_high"] for p in programmes]
            ax.errorbar(
                values,
                y + offsets[model_name],
                xerr=[np.asarray(values) - np.asarray(lows), np.asarray(highs) - np.asarray(values)],
                fmt="o",
                label=model_name,
                color=colours[model_name],
                capsize=3,
            )
        ax.axvline(0, color="#555555", linestyle="--", linewidth=1)
        ax.set_yticks(y, [PROGRAM_ZH[p] for p in programmes])
        ax.set_xlabel("Condition-adjusted programme change across formal pseudotime")
        ax.set_title(f"GSE245582 {root}: independent-model confirmation")
        ax.legend(frameon=False)
        ax.grid(axis="x", alpha=0.2)
        fig.tight_layout()
        fig.savefig(output / f"GSE245582_{root}_cross_model_confirmation.png", dpi=240, bbox_inches="tight")
        plt.close(fig)

    audit = {
        "method_id": config["method_id"],
        "config_sha256": config_hash,
        "tree_mutated": False,
        "direction_mutated": False,
        "membership_mutated": False,
        "thresholds_mutated": False,
        "n_model_candidate_tests": len(model_frame),
        "n_permutation_rows": len(null_rows),
        "n_branch_rows": len(branch_rows),
        "formal_labels": label_rows,
    }
    (output / "RUN_AUDIT.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    lines = [
        "# GSE245582 正式轨迹标签跨模型与分支确认",
        "",
        f"- 配置哈希：`{config_hash}`",
        "- 候选程序在查看模型拆分和分支结果前锁定。",
        "- WM4007 与 WM4237 作为独立模型分别验证。",
        "- 每个模型内调整 timepoint、slice，并进行1,000次 timepoint 内置换。",
        "- 同时要求 root-to-leaf 分支方向复现和留一时间点稳定。",
        "- 正式树、方向、membership、component 和阈值均未改变。",
        "",
        "## 正式论文标签",
        "",
        "| Root | 正式标签 | 状态 | 通过程序 |",
        "|---|---|---|---|",
    ]
    for row in label_rows:
        lines.append(
            f"| {row['root_cluster']} | {row['formal_trajectory_label_chinese']} | "
            f"`{row['label_status']}` | {row['confirmed_programs'] or '无'} |"
        )
    lines += [
        "",
        "## 解释边界",
        "",
        "正式标签描述冻结结构轨迹上跨模型、跨时间点和跨分支复现的表达程序，"
        "不等同于实验时间、不可逆谱系转换或因果机制。",
    ]
    (output / "GSE245582_正式轨迹标签确认报告.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )
    print("[FINAL] GSE245582_BRANCH_LABEL_CONFIRMATION_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
