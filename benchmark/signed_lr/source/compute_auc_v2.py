#!/usr/bin/env python3
"""Post hoc any-relation AUC from frozen CMI-E v2 primary predictions."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata


def auc_ap(y: np.ndarray, score: np.ndarray) -> tuple[float, float]:
    positives = int(y.sum())
    negatives = len(y) - positives
    if positives == 0 or negatives == 0:
        raise ValueError("Both outcome classes are required")
    ranks = rankdata(score, method="average")
    roc_auc = (float(ranks[y].sum()) - positives * (positives + 1) / 2) / (positives * negatives)
    order = np.argsort(-score, kind="stable")
    sorted_scores = score[order]
    sorted_y = y[order]
    ends = np.r_[np.flatnonzero(np.diff(sorted_scores) != 0), len(y) - 1]
    tp = np.cumsum(sorted_y)[ends]
    ap = float(np.sum(np.diff(np.r_[0, tp]) * (tp / (ends + 1))) / positives)
    return roc_auc, ap


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    frame = pd.read_csv(args.predictions)
    frame = frame[frame.primary_analysis.astype(str).str.lower().eq("true")].copy()
    if frame.case_id.nunique() != 750 or len(frame) != 2300:
        raise ValueError("Expected the locked 750-case, 2300-pair primary cohort")
    y = frame.truth_type.ne("none").to_numpy(bool)
    score = pd.to_numeric(frame.continuous_score, errors="raise").to_numpy(float)
    if not np.isfinite(score).all():
        raise ValueError("Non-finite continuous score")
    roc_auc, ap = auc_ap(y, score)
    output = {
        "analysis": "post_hoc_descriptive_any_relation_vs_none",
        "score": "continuous_score from frozen runner; nonnegative unsigned functional association score",
        "n_cases": int(frame.case_id.nunique()),
        "n_pairs": len(frame),
        "n_positive": int(y.sum()),
        "n_none": int((~y).sum()),
        "positive_prevalence": float(y.mean()),
        "roc_auc": roc_auc,
        "average_precision_pr_auc": ap,
        "pr_auc_convention": "average precision; group score ties before each precision-recall step",
        "interpretation": "Ranking either relation against none; does not assess promotion/inhibition sign",
    }
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(output, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
