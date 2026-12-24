#!/usr/bin/env python3
"""Validate and summarize the locked, sharded CMI-E v2 formal experiment."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import pandas as pd


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def wilson(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return math.nan, math.nan
    z = 1.959963984540054
    p = k / n
    denominator = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return max(0.0, center - half), min(1.0, center + half)


def parse_bool(value) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes"}


def metric_row(frame: pd.DataFrame, method: str, prediction_column: str) -> dict:
    positive = frame[frame.truth_type != "none"]
    promotion = positive[positive.truth_type == "promotion_like"]
    inhibition = positive[positive.truth_type == "inhibition_like"]
    none = frame[frame.truth_type == "none"]

    def correct_metrics(part: pd.DataFrame):
        k = int((part[prediction_column] == part.truth_type).sum())
        n = int(len(part))
        low, high = wilson(k, n)
        return k, n, k / n if n else math.nan, low, high

    promotion_values = correct_metrics(promotion)
    inhibition_values = correct_metrics(inhibition)
    fp = int((none[prediction_column] != "none").sum())
    none_n = int(len(none))
    fp_low, fp_high = wilson(fp, none_n)
    case_fp = (
        none.assign(is_fp=none[prediction_column] != "none")
        .groupby("case_id", sort=False)
        .is_fp.any()
    )
    case_fp_k = int(case_fp.sum())
    case_fp_n = int(len(case_fp))
    case_low, case_high = wilson(case_fp_k, case_fp_n)
    return {
        "method": method,
        "promotion_correct": promotion_values[0],
        "promotion_total": promotion_values[1],
        "promotion_recall": promotion_values[2],
        "promotion_recall_ci_low": promotion_values[3],
        "promotion_recall_ci_high": promotion_values[4],
        "inhibition_correct": inhibition_values[0],
        "inhibition_total": inhibition_values[1],
        "inhibition_recall": inhibition_values[2],
        "inhibition_recall_ci_low": inhibition_values[3],
        "inhibition_recall_ci_high": inhibition_values[4],
        "none_fp": fp,
        "none_total": none_n,
        "none_pair_fpr": fp / none_n if none_n else math.nan,
        "none_pair_fpr_ci_low": fp_low,
        "none_pair_fpr_ci_high": fp_high,
        "case_any_fp": case_fp_k,
        "case_with_none": case_fp_n,
        "case_any_fp_rate": case_fp_k / case_fp_n if case_fp_n else math.nan,
        "case_any_fp_rate_ci_low": case_low,
        "case_any_fp_rate_ci_high": case_high,
    }


def pct(value: float) -> str:
    return "NA" if pd.isna(value) else f"{100 * value:.1f}%"


def ci_text(row: pd.Series, prefix: str) -> str:
    return f"{pct(row[prefix])} [{pct(row[prefix + '_ci_low'])}, {pct(row[prefix + '_ci_high'])}]"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v2", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)

    manifests, main_predictions, baseline_predictions = [], [], []
    for shard in range(4):
        manifests.append(pd.read_csv(args.v2 / f"formal_input_v2_s{shard}" / "manifest.csv"))
        main_predictions.append(
            pd.read_csv(args.v2 / f"formal_results_v2_s{shard}" / "raw_pair_predictions.csv")
        )
        baseline_predictions.append(
            pd.read_csv(
                args.v2 / f"formal_baselines_v2_s{shard}" / "raw_baseline_predictions.csv"
            )
        )
    manifest = pd.concat(manifests, ignore_index=True).sort_values("global_index")
    main_frame = pd.concat(main_predictions, ignore_index=True)
    baseline_frame = pd.concat(baseline_predictions, ignore_index=True)

    if len(manifest) != 1170 or manifest.case_id.nunique() != 1170:
        raise RuntimeError("Formal manifest must contain 1170 unique cases")
    expected_cases = set(manifest.case_id)
    if set(main_frame.case_id) != expected_cases or set(baseline_frame.case_id) != expected_cases:
        raise RuntimeError("Prediction case sets do not match the frozen manifest")
    if main_frame.duplicated(["case_id", "source_root", "receiver_root"]).any():
        raise RuntimeError("Duplicate CMI-E pair predictions")
    if baseline_frame.duplicated(["method", "case_id", "source_root", "receiver_root"]).any():
        raise RuntimeError("Duplicate baseline pair predictions")

    metadata_columns = [
        "case_id",
        "cohort",
        "condition",
        "effect_size",
        "k_origins",
        "sections",
        "replicate",
        "primary_analysis",
        "boundary_reason",
        "global_index",
    ]
    metadata = manifest[metadata_columns].copy()
    metadata["primary_analysis"] = metadata.primary_analysis.map(parse_bool)
    main_frame = main_frame.merge(metadata, on="case_id", how="left", validate="many_to_one")
    baseline_frame = baseline_frame.merge(
        metadata, on="case_id", how="left", validate="many_to_one", suffixes=("", "_locked")
    )
    constant_none = main_frame.copy()
    constant_none["predicted_type"] = "none"
    constant_none["method"] = "constant_none"

    main_frame.to_csv(args.out / "combined_cmie_predictions_v2.csv", index=False)
    baseline_frame.to_csv(args.out / "combined_baseline_predictions_v2.csv", index=False)

    primary_main = main_frame[main_frame.primary_analysis]
    primary_baseline = baseline_frame[baseline_frame.primary_analysis]
    primary_constant = constant_none[constant_none.primary_analysis]
    table_rows = [
        metric_row(primary_main, "CMI-E v2 final typed", "predicted_type"),
        metric_row(primary_main, "CMI-E v2 functional stage", "formal_functional_type"),
    ]
    for method in ("block_only", "naive_cell"):
        table_rows.append(
            metric_row(
                primary_baseline[primary_baseline.method == method], method, "predicted_type"
            )
        )
    table_rows.append(metric_row(primary_constant, "constant_none", "predicted_type"))
    main_table = pd.DataFrame(table_rows)
    main_table.to_csv(args.out / "MAIN_TABLE_v2.csv", index=False)

    condition_rows = []
    for condition, part in main_frame.groupby("condition", sort=False):
        row = metric_row(part, "CMI-E v2 final typed", "predicted_type")
        row.update(
            cohort=part.cohort.iloc[0],
            condition=condition,
            scenario=part.scenario.iloc[0],
            effect_size=part.effect_size.iloc[0],
            k_origins=part.k_origins.iloc[0],
            sections=part.sections.iloc[0],
            n_cases=part.case_id.nunique(),
            primary_analysis=bool(part.primary_analysis.iloc[0]),
        )
        condition_rows.append(row)
    condition_table = pd.DataFrame(condition_rows)
    condition_table.to_csv(args.out / "CONDITION_TABLE_v2.csv", index=False)
    condition_table[condition_table.cohort == "section_sensitivity"].to_csv(
        args.out / "SECTION_TABLE_v2.csv", index=False
    )
    condition_table[condition_table.cohort == "boundary"].to_csv(
        args.out / "BOUNDARY_TABLE_v2.csv", index=False
    )

    methods_for_condition = [
        ("CMI-E v2", main_frame, "predicted_type"),
        ("block_only", baseline_frame[baseline_frame.method == "block_only"], "predicted_type"),
        ("naive_cell", baseline_frame[baseline_frame.method == "naive_cell"], "predicted_type"),
    ]
    comparative_rows = []
    for method, frame, column in methods_for_condition:
        for condition, part in frame.groupby("condition", sort=False):
            row = metric_row(part, method, column)
            row.update(
                cohort=part.cohort.iloc[0],
                condition=condition,
                sections=part.sections.iloc[0],
                n_cases=part.case_id.nunique(),
            )
            comparative_rows.append(row)
    pd.DataFrame(comparative_rows).to_csv(args.out / "COMPARATIVE_CONDITION_TABLE_v2.csv", index=False)

    lines = [
        "# CMI-E v2 正式实验结果",
        "",
        "- 状态：正式锁定实验，1170/1170 case 完成；开发集与pilot未纳入。",
        "- 主分析：core + prespecified stress，共750 case；long-range、mixed与section敏感性不并入主表。",
        "- 置信区间：Wilson 95% CI；细胞不作为独立重复。",
        "",
        "## 论文主表候选数字",
        "",
        "| 方法 | Promotion typed recall | Inhibition typed recall | None-pair FPR | Case-any-FP rate |",
        "|---|---:|---:|---:|---:|",
    ]
    for _, row in main_table.iterrows():
        lines.append(
            "| {method} | {pc}/{pt}; {pr} | {ic}/{it}; {ir} | {nf}/{nt}; {fr} | {cf}/{ct}; {cr} |".format(
                method=row.method,
                pc=int(row.promotion_correct),
                pt=int(row.promotion_total),
                pr=ci_text(row, "promotion_recall"),
                ic=int(row.inhibition_correct),
                it=int(row.inhibition_total),
                ir=ci_text(row, "inhibition_recall"),
                nf=int(row.none_fp),
                nt=int(row.none_total),
                fr=ci_text(row, "none_pair_fpr"),
                cf=int(row.case_any_fp),
                ct=int(row.case_with_none),
                cr=ci_text(row, "case_any_fp_rate"),
            )
        )
    lines.extend(
        [
            "",
            "## 预注册门槛",
            "",
            "- Promotion typed recall ≥80%",
            "- Inhibition typed recall ≥80%",
            "- None-pair FPR ≤5%",
            "",
            "## 分层文件",
            "",
            "- `CONDITION_TABLE_v2.csv`：全部条件的CMI-E结果；",
            "- `COMPARATIVE_CONDITION_TABLE_v2.csv`：CMI-E与两种基线逐条件比较；",
            "- `SECTION_TABLE_v2.csv`：2/3/5/10-section正式敏感性；",
            "- `BOUNDARY_TABLE_v2.csv`：long-range与mixed多源边界结果。",
            "",
            "## 完整性与校验",
            "",
            f"- unique cases: {manifest.case_id.nunique()}",
            f"- CMI-E pair rows: {len(main_frame)}",
            f"- baseline pair rows: {len(baseline_frame)}",
        ]
    )
    (args.out / "FORMAL_RESULTS_v2.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    provenance = {
        "version": "v2-formal-summary",
        "n_cases": int(manifest.case_id.nunique()),
        "n_cmie_pair_rows": int(len(main_frame)),
        "n_baseline_pair_rows": int(len(baseline_frame)),
        "main_table_sha256": sha256(args.out / "MAIN_TABLE_v2.csv"),
        "condition_table_sha256": sha256(args.out / "CONDITION_TABLE_v2.csv"),
        "cmie_combined_sha256": sha256(args.out / "combined_cmie_predictions_v2.csv"),
        "baseline_combined_sha256": sha256(args.out / "combined_baseline_predictions_v2.csv"),
    }
    (args.out / "SUMMARY_PROVENANCE_v2.json").write_text(
        json.dumps(provenance, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(provenance, indent=2), flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
