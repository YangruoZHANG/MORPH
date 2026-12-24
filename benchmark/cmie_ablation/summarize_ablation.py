#!/usr/bin/env python3
"""Score all five direct CMI-E ablation arms against frozen simulation truth."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
ABC = HERE.parents[2] / "MORPH_ABC_Teammate_Handoff"
DATA = ABC / "abc_experiments" / "data"
FROZEN = ABC / "abc_experiments" / "results"
RESULTS = HERE / "results"
SUMMARY = HERE / "summary"
ARMS = [
    "full_cmi_e",
    "no_environment_adjustment",
    "no_local_microenvironment",
    "no_spatially_restricted_null",
    "no_cmi_e",
]


def as_bool(value: object) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes"}


def read_evidence(experiment: str, case_id: str, arm: str, truth: pd.DataFrame) -> pd.DataFrame:
    if arm == "no_cmi_e":
        out = truth[["source_root", "receiver_root"]].copy()
        out["is_called"] = False
        out["raw_monotone_statistic"] = 0.0
        out["affected_branch"] = "none"
        out["localized_support_cell_ids"] = ""
        return out
    if arm in {"full_cmi_e", "no_environment_adjustment"}:
        frozen_arm = "full" if arm == "full_cmi_e" else "no_env"
        path = FROZEN / experiment / "formal" / case_id / frozen_arm / "consensus" / "PHASE_B_CMI_E_EVIDENCE.csv"
    else:
        path = RESULTS / experiment / case_id / arm / "consensus" / "PHASE_B_CMI_E_EVIDENCE.csv"
    return pd.read_csv(path)


def safe_div(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator else float("nan")


def f1(precision: float, recall: float) -> float:
    return float(2 * precision * recall / (precision + recall)) if precision + recall else 0.0


def score_a(manifest: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for cfg in manifest.itertuples(index=False):
        case = DATA / "A" / "formal" / cfg.case_id
        truth = pd.read_csv(case / "TRUTH_RELATIONS.csv")
        for arm in ARMS:
            pred = read_evidence("A", cfg.case_id, arm, truth)
            merged = truth.merge(pred, on=["source_root", "receiver_root"], how="left")
            called = merged.is_called.fillna(False).map(as_bool).to_numpy(bool)
            statistic = merged.raw_monotone_statistic.fillna(0).to_numpy(float)
            label = merged.truth_label.astype(str).to_numpy()
            positive = label != "none"
            sign_ok = ((label == "promotion") & (statistic > 0)) | ((label == "inhibition") & (statistic < 0))
            rows.append({
                "experiment": "A", "case_id": cfg.case_id, "arm": arm,
                "environment": cfg.environment, "effect_level": cfg.effect_level,
                "sign_config": cfg.sign_config,
                "tp": int(np.sum(called & positive & sign_ok)),
                "fp": int(np.sum(called & ((~positive) | (~sign_ok)))),
                "fn": int(np.sum(positive & (~(called & sign_ok)))),
                "tn": int(np.sum((~positive) & (~called))),
                "promotion_hit": int(np.any(called & (label == "promotion") & (statistic > 0))),
                "promotion_n": int(np.any(label == "promotion")),
                "inhibition_hit": int(np.any(called & (label == "inhibition") & (statistic < 0))),
                "inhibition_n": int(np.any(label == "inhibition")),
                "wrong_sign": int(np.sum(called & positive & (~sign_ok))),
                "called_true": int(np.sum(called & positive)),
                "n_calls": int(np.sum(called)),
            })
    per = pd.DataFrame(rows)
    summary_rows = []
    for arm, part in per.groupby("arm", sort=False):
        counts = part[["tp", "fp", "fn", "tn", "promotion_hit", "promotion_n", "inhibition_hit", "inhibition_n", "wrong_sign", "called_true", "n_calls"]].sum()
        precision = safe_div(counts.tp, counts.tp + counts.fp)
        recall = safe_div(counts.tp, counts.tp + counts.fn)
        summary_rows.append({
            "experiment": "A", "arm": arm, "n_cases": int(part.case_id.nunique()),
            "precision": precision, "recall": recall, "F1": f1(precision, recall) if np.isfinite(precision) else 0.0,
            "FPR": safe_div(counts.fp, counts.fp + counts.tn),
            "promotion_recall": safe_div(counts.promotion_hit, counts.promotion_n),
            "inhibition_recall": safe_div(counts.inhibition_hit, counts.inhibition_n),
            "wrong_sign_rate": safe_div(counts.wrong_sign, counts.called_true),
            "n_calls": int(counts.n_calls), "tp": int(counts.tp), "fp": int(counts.fp), "fn": int(counts.fn),
        })
    return per, pd.DataFrame(summary_rows)


def tokens(value: object) -> set[str]:
    if pd.isna(value):
        return set()
    return {item for item in str(value).split(";") if item and item != "nan"}


def score_b(manifest: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for cfg in manifest.itertuples(index=False):
        case = DATA / "B" / "formal" / cfg.case_id
        truth = pd.read_csv(case / "TRUTH_RELATIONS.csv")
        target = truth[(truth.source_root.astype(str) == "S") & (truth.receiver_root.astype(str) == "R")].iloc[0]
        truth_cells = set(pd.read_csv(case / "TRUTH_EVENT_CELLS.csv").cell_id.astype(str))
        positive = str(target.truth_label) != "none"
        for arm in ARMS:
            pred = read_evidence("B", cfg.case_id, arm, truth)
            match = pred[(pred.source_root.astype(str) == "S") & (pred.receiver_root.astype(str) == "R")]
            row = match.iloc[0] if len(match) else pd.Series(dtype=object)
            called = as_bool(row.get("is_called", False))
            statistic = float(row.get("raw_monotone_statistic", 0) or 0)
            sign_ok = (target.truth_label == "promotion" and statistic > 0) or (target.truth_label == "inhibition" and statistic < 0)
            correct = bool(called and positive and sign_ok)
            localized = tokens(row.get("localized_support_cell_ids", np.nan))
            intersection = len(localized & truth_cells)
            rows.append({
                "experiment": "B", "case_id": cfg.case_id, "arm": arm,
                "scenario": cfg.scenario, "effect_level": cfg.effect_level,
                "positive": int(positive), "called": int(called), "correct": int(correct),
                "tp": int(correct), "fp": int(called and not correct), "fn": int(positive and not correct),
                "tn": int((not positive) and (not called)),
                "sign_correct": int(called and positive and sign_ok),
                "called_positive": int(called and positive),
                "branch_correct": int(called and positive and str(row.get("affected_branch")) == str(target.affected_branch)),
                "event_cell_precision": safe_div(intersection, len(localized)),
                "event_cell_recall": safe_div(intersection, len(truth_cells)),
                "event_cell_F1": safe_div(2 * intersection, len(localized) + len(truth_cells)),
            })
    per = pd.DataFrame(rows)
    summary_rows = []
    for arm, part in per.groupby("arm", sort=False):
        c = part[["tp", "fp", "fn", "tn", "sign_correct", "called_positive", "branch_correct"]].sum()
        precision = safe_div(c.tp, c.tp + c.fp)
        recall = safe_div(c.tp, c.tp + c.fn)
        called_positive = part[part.called_positive.astype(bool)]
        summary_rows.append({
            "experiment": "B", "arm": arm, "n_cases": int(part.case_id.nunique()),
            "precision": precision, "recall": recall, "F1": f1(precision, recall) if np.isfinite(precision) else 0.0,
            "FPR": safe_div(c.fp, c.fp + c.tn),
            "sign_accuracy": safe_div(c.sign_correct, c.called_positive),
            "branch_accuracy": safe_div(c.branch_correct, c.called_positive),
            "event_cell_precision": float(called_positive.event_cell_precision.mean()),
            "event_cell_recall": float(called_positive.event_cell_recall.mean()),
            "event_cell_F1": float(called_positive.event_cell_F1.mean()),
            "n_calls": int(part.called.sum()), "tp": int(c.tp), "fp": int(c.fp), "fn": int(c.fn),
        })
    return per, pd.DataFrame(summary_rows)


def main() -> None:
    manifest = pd.read_csv(HERE / "ABLATION_CASE_MANIFEST.csv")
    per_a, summary_a = score_a(manifest[manifest.ablation_experiment == "A"])
    per_b, summary_b = score_b(manifest[manifest.ablation_experiment == "B"])
    SUMMARY.mkdir(parents=True, exist_ok=True)
    pd.concat([per_a, per_b], ignore_index=True, sort=False).to_csv(SUMMARY / "per_case_metrics.csv", index=False)
    summary = pd.concat([summary_a, summary_b], ignore_index=True, sort=False)
    summary.to_csv(SUMMARY / "summary_metrics.csv", index=False)
    (SUMMARY / "SUMMARY_STATUS.json").write_text(json.dumps({
        "complete": True, "arms": ARMS, "n_A_cases": int(per_a.case_id.nunique()),
        "n_B_cases": int(per_b.case_id.nunique()), "truth_used_by_detector": False,
    }, indent=2), encoding="utf-8")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
