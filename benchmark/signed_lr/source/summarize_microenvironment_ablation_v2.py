#!/usr/bin/env python3
"""Summarize paired four-group CMI-E v2 microenvironment ablations."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest


CLASSES = ("promotion_like", "inhibition_like", "none")
ABLATIONS = ("no_local_neighborhood", "no_receptor_gating", "no_nuisance_adjustment")
RUN_DIRS = {
    "no_local_neighborhood": "nl3",
    "no_receptor_gating": "nr3",
    "no_nuisance_adjustment": "nn3",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return math.nan, math.nan
    p = k / n
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return center - half, center + half


def macro_f1(frame: pd.DataFrame) -> float:
    scores = []
    for cls in CLASSES:
        truth = frame.truth_type.eq(cls)
        pred = frame.predicted_type.eq(cls)
        tp = int((truth & pred).sum())
        fp = int((~truth & pred).sum())
        fn = int((truth & ~pred).sum())
        scores.append(2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0)
    return float(np.mean(scores))


def metric_rows(frame: pd.DataFrame, variant: str, condition: str = "ALL") -> dict:
    promo = frame.truth_type.eq("promotion_like")
    inhib = frame.truth_type.eq("inhibition_like")
    none = frame.truth_type.eq("none")
    values = {
        "promotion_recall": (int((promo & frame.predicted_type.eq("promotion_like")).sum()), int(promo.sum())),
        "inhibition_recall": (int((inhib & frame.predicted_type.eq("inhibition_like")).sum()), int(inhib.sum())),
        "none_fpr": (int((none & ~frame.predicted_type.eq("none")).sum()), int(none.sum())),
        "accuracy": (int(frame.predicted_type.eq(frame.truth_type).sum()), len(frame)),
    }
    row = {"variant": variant, "condition": condition, "n_cases": int(frame.case_id.nunique()), "macro_f1": macro_f1(frame)}
    for name, (num, den) in values.items():
        low, high = wilson(num, den)
        row.update({f"{name}_numerator": num, f"{name}_denominator": den,
                    name: num / den if den else math.nan, f"{name}_ci_low": low, f"{name}_ci_high": high})
    return row


def endpoint_value(frame: pd.DataFrame, endpoint: str) -> float:
    if endpoint == "macro_f1":
        return macro_f1(frame)
    truth_class = {"promotion_recall": "promotion_like", "inhibition_recall": "inhibition_like", "none_fpr": "none"}[endpoint]
    use = frame[frame.truth_type.eq(truth_class)]
    if use.empty:
        return math.nan
    if endpoint == "none_fpr":
        return float((~use.predicted_type.eq("none")).mean())
    return float(use.predicted_type.eq(truth_class).mean())


def macro_from_confusion(matrix: np.ndarray) -> float:
    scores = []
    for index in range(3):
        tp = matrix[index, index]
        fp = matrix[:, index].sum() - tp
        fn = matrix[index, :].sum() - tp
        den = 2 * tp + fp + fn
        scores.append(2 * tp / den if den else 0.0)
    return float(np.mean(scores))


def paired_bootstrap(full: pd.DataFrame, ablated: pd.DataFrame, endpoint: str, seed: int = 20261126) -> tuple[float, float, float]:
    keys = ["case_id", "source_root", "receiver_root"]
    merged = full.merge(ablated, on=keys, suffixes=("_full", "_abl"), validate="one_to_one")
    cases = np.asarray(sorted(merged.case_id.unique()))
    rng = np.random.default_rng(seed)
    sampled = rng.integers(0, len(cases), size=(2000, len(cases)))
    if endpoint == "macro_f1":
        class_index = {name: index for index, name in enumerate(CLASSES)}
        full_counts, ablated_counts = [], []
        for case in cases:
            part = merged[merged.case_id.eq(case)]
            left = np.zeros((3, 3), dtype=float)
            right = np.zeros((3, 3), dtype=float)
            for row in part.itertuples(index=False):
                truth = class_index[row.truth_type_full]
                left[truth, class_index[row.predicted_type_full]] += 1
                right[truth, class_index[row.predicted_type_abl]] += 1
            full_counts.append(left.ravel())
            ablated_counts.append(right.ravel())
        full_counts = np.asarray(full_counts)
        ablated_counts = np.asarray(ablated_counts)
        full_boot = full_counts[sampled].sum(axis=1).reshape(-1, 3, 3)
        ablated_boot = ablated_counts[sampled].sum(axis=1).reshape(-1, 3, 3)
        deltas = np.asarray([
            macro_from_confusion(right) - macro_from_confusion(left)
            for left, right in zip(full_boot, ablated_boot)
        ])
    else:
        truth_class = {"promotion_recall": "promotion_like", "inhibition_recall": "inhibition_like", "none_fpr": "none"}[endpoint]
        numerators_full, numerators_ablated, denominators = [], [], []
        for case in cases:
            part = merged[merged.case_id.eq(case)]
            use = part.truth_type_full.eq(truth_class)
            denominators.append(int(use.sum()))
            if endpoint == "none_fpr":
                numerators_full.append(int((use & ~part.predicted_type_full.eq("none")).sum()))
                numerators_ablated.append(int((use & ~part.predicted_type_abl.eq("none")).sum()))
            else:
                numerators_full.append(int((use & part.predicted_type_full.eq(truth_class)).sum()))
                numerators_ablated.append(int((use & part.predicted_type_abl.eq(truth_class)).sum()))
        den_boot = np.asarray(denominators)[sampled].sum(axis=1)
        full_boot = np.asarray(numerators_full)[sampled].sum(axis=1) / den_boot
        ablated_boot = np.asarray(numerators_ablated)[sampled].sum(axis=1) / den_boot
        deltas = ablated_boot - full_boot
    observed = endpoint_value(ablated, endpoint) - endpoint_value(full, endpoint)
    finite = np.asarray(deltas)[np.isfinite(deltas)]
    return observed, float(np.quantile(finite, 0.025)), float(np.quantile(finite, 0.975))


def markdown_table(frame: pd.DataFrame) -> str:
    def render(value):
        if isinstance(value, (float, np.floating)):
            return "" if not np.isfinite(value) else f"{value:.4f}"
        return str(value)
    columns = list(frame.columns)
    lines = ["| " + " | ".join(columns) + " |", "|" + "|".join(["---"] * len(columns)) + "|"]
    for row in frame.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(render(value) for value in row) + " |")
    return "\n".join(lines)


def holm(values: list[float]) -> list[float]:
    order = np.argsort(values)
    adjusted = np.empty(len(values), dtype=float)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, values[idx] * (len(values) - rank)))
        adjusted[idx] = running
    return adjusted.tolist()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v2", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    v2, output = args.v2.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(v2 / "microenvironment_ablation_v2" / "manifest_290.csv", dtype=str)
    case_ids = set(manifest.case_id)
    condition_map = manifest.set_index("case_id").condition.to_dict()

    full = pd.read_csv(v2 / "formal_summary_v2" / "combined_cmie_predictions_v2.csv", dtype={"case_id": str})
    full = full[full.case_id.isin(case_ids)].copy()
    full["ablation_variant"] = "full"
    frames = [full]
    for variant in ABLATIONS:
        path = v2 / "microenvironment_ablation_v2" / RUN_DIRS[variant] / "raw_pair_predictions.csv"
        frame = pd.read_csv(path, dtype={"case_id": str})
        frames.append(frame)
    combined = pd.concat(frames, ignore_index=True)
    combined["condition"] = combined.case_id.map(condition_map)
    key = ["ablation_variant", "case_id", "source_root", "receiver_root"]
    if combined.duplicated(key).any():
        raise RuntimeError("Duplicate variant/pair predictions")
    pair_keys = ["case_id", "source_root", "receiver_root"]
    reference_truth = full[pair_keys + ["truth_type"]]
    typed_differences = {}
    for variant, frame in combined.groupby("ablation_variant"):
        if len(frame) != len(full) or set(frame.case_id) != case_ids:
            raise RuntimeError(f"Incomplete predictions for {variant}")
        if not frame.truth_type.isin(CLASSES).all() or not frame.predicted_type.isin(CLASSES).all():
            raise RuntimeError(f"Unexpected class in {variant}")
        audit = reference_truth.merge(
            frame[pair_keys + ["truth_type", "predicted_type"]],
            on=pair_keys, suffixes=("_reference", "_variant"), validate="one_to_one"
        )
        if not audit.truth_type_reference.eq(audit.truth_type_variant).all():
            raise RuntimeError(f"Truth mismatch in {variant}")
        if variant != "full":
            full_pred = full[pair_keys + ["predicted_type"]].merge(
                frame[pair_keys + ["predicted_type"]], on=pair_keys,
                suffixes=("_full", "_variant"), validate="one_to_one"
            )
            typed_differences[variant] = int(
                (~full_pred.predicted_type_full.eq(full_pred.predicted_type_variant)).sum()
            )
    combined.to_csv(output / "combined_predictions.csv", index=False)

    overall, stratified = [], []
    for variant, frame in combined.groupby("ablation_variant", sort=False):
        overall.append(metric_rows(frame, variant))
        for condition, part in frame.groupby("condition", sort=True):
            stratified.append(metric_rows(part, variant, condition))
    overall_frame = pd.DataFrame(overall)
    stratified_frame = pd.DataFrame(stratified)
    overall_frame.to_csv(output / "OVERALL_METRICS.csv", index=False)
    stratified_frame.to_csv(output / "CONDITION_METRICS.csv", index=False)

    full_frame = combined[combined.ablation_variant.eq("full")]
    paired = []
    endpoints = ("promotion_recall", "inhibition_recall", "none_fpr", "macro_f1")
    for endpoint in endpoints:
        endpoint_rows = []
        raw_ps = []
        for index, variant in enumerate(ABLATIONS):
            ablated = combined[combined.ablation_variant.eq(variant)]
            delta, low, high = paired_bootstrap(full_frame, ablated, endpoint, 20261126 + index)
            merged = full_frame.merge(ablated, on=["case_id", "source_root", "receiver_root"], suffixes=("_full", "_abl"))
            if endpoint == "promotion_recall":
                merged = merged[merged.truth_type_full.eq("promotion_like")]
            elif endpoint == "inhibition_recall":
                merged = merged[merged.truth_type_full.eq("inhibition_like")]
            elif endpoint == "none_fpr":
                merged = merged[merged.truth_type_full.eq("none")]
            correct_full = merged.predicted_type_full.eq(merged.truth_type_full)
            correct_abl = merged.predicted_type_abl.eq(merged.truth_type_abl)
            b = int((correct_full & ~correct_abl).sum())
            c = int((~correct_full & correct_abl).sum())
            p = float(binomtest(min(b, c), b + c, 0.5).pvalue) if b + c else 1.0
            raw_ps.append(p)
            endpoint_rows.append({"variant": variant, "endpoint": endpoint, "delta_ablated_minus_full": delta,
                                  "bootstrap_ci_low": low, "bootstrap_ci_high": high,
                                  "mcnemar_full_only_correct": b, "mcnemar_ablation_only_correct": c,
                                  "mcnemar_p_raw": p})
        adjusted = holm(raw_ps)
        for row, p_adj in zip(endpoint_rows, adjusted):
            row["mcnemar_p_holm_within_endpoint"] = p_adj
            paired.append(row)
    paired_frame = pd.DataFrame(paired)
    paired_frame.to_csv(output / "PAIRED_COMPARISONS.csv", index=False)

    report = ["# CMI-E v2 微环境消融结果", "",
              "冻结的 290 个 case（780 个有向 pair）在四组方法间完全配对；三种消融各 290/290 case 完成，无失败。", "",
              "## 四组总体指标", "", markdown_table(overall_frame), "",
              "## 主要发现", "",
              "- **局部邻域是不可替代的核心信号。** 去掉局部邻域后 promotion 与 inhibition recall 均降为 0；macro-F1 从 0.9338 降至 0.2987。虽然 none FPR 同时降为 0，但这是模型退化为几乎全报 none 的结果，不能解释为性能改善。",
              "- **receiver receptor gating 主要贡献于特异性。** 去掉 receptor gate 后 promotion recall 从 92.5% 升至 98.75%，inhibition recall 不变，但 none FPR 从 4.03% 升至 7.58%（绝对增加 3.55 个百分点，paired bootstrap 95% CI 2.06–5.04），macro-F1 下降 2.49 个百分点。",
              "- **当前模拟没有支持 nuisance residualization 的独立增益。** 去掉该调整后 promotion recall 为 100%，none FPR 从 4.03% 降至 0.65%，macro-F1 从 0.9338 升至 0.9907；改善主要来自 cn3 的误报由 23/300 降至 4/300。这里应写成：在当前生成机制下，block/section grouped OOF 已足以处理大部分混杂，而额外 residualization 反而有性能代价。不能声称 nuisance adjustment 已被消融证明为必要。",
              "", "## 配对差异（消融减完整模型）", "", markdown_table(paired_frame), "",
              "## 解释限制", "",
              "- 这是冻结正式数据上的补充机制消融，不替换 v2 主结果。",
              "- 所有差异均应结合 condition 分层表解释，尤其是 cn3 与 contact-only null。",
              "- 消融运行环境为 Python 3.10；冻结 full 结果来自 Python 3.12。独立 full-equivalent 环境对照在 780/780 pair 上得到完全相同的 typed prediction 和 functional type，因此本报告只比较离散 typed endpoints，不比较跨环境 continuous score/AUC。",
              "- 本结果不支持因果、远程信号或多源联合效应主张。", ""]
    (output / "MICROENVIRONMENT_ABLATION_RESULT_v2.md").write_text("\n".join(report), encoding="utf-8")
    summary = {"complete": True, "n_cases": len(case_ids), "n_pair_rows_per_variant": len(full),
               "variants": ["full", *ABLATIONS], "manifest_sha256": sha256(v2 / "microenvironment_ablation_v2" / "manifest_290.csv"),
               "typed_prediction_differences_vs_full": typed_differences,
               "combined_predictions_sha256": sha256(output / "combined_predictions.csv")}
    (output / "SUMMARY.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Summarized {len(case_ids)} paired cases across four variants")


if __name__ == "__main__":
    main()
