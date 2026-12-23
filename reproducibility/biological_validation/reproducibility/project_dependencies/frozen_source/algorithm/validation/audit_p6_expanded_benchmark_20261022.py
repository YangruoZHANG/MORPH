"""Independent re-aggregation of the September supplied-root benchmark."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "outputs/manuscript_revision_20260920/expanded_benchmark_1000/runs"
OUT = ROOT / "outputs/P6_freeze_audit_20261022"
OUT.mkdir(parents=True, exist_ok=True)

all_rows = []
for path in sorted(RUNS.glob("*/METRICS.json")):
    rows = json.loads(path.read_text(encoding="utf-8"))
    if len(rows) != 2:
        raise AssertionError(f"Expected a method pair: {path}")
    by_method = {row["method"]: row for row in rows}
    baseline = by_method["root-conditioned MSF"]
    current = by_method["current branch-scale T0"]
    if baseline["seed"] != current["seed"] or baseline["condition"] != current["condition"]:
        raise AssertionError(f"Mismatched pair: {path}")
    record = {
        "dataset": path.parent.name,
        "condition": current["condition"],
        "seed": current["seed"],
        "n_cells": current["n_cells"],
        "both_candidate_legal": bool(current["candidate_legal"] and baseline["candidate_legal"]),
        "both_forests": bool(current["is_forest"] and baseline["is_forest"]),
    }
    for metric in ("coverage", "branch_ARI_rootwise", "topology_F1", "pseudotime_spearman"):
        record[f"{metric}_msf"] = float(baseline[metric])
        record[f"{metric}_nicheforest"] = float(current[metric])
        record[f"{metric}_delta"] = float(current[metric] - baseline[metric])
    all_rows.append(record)

frame = pd.DataFrame(all_rows)
frame.to_csv(OUT / "EXPANDED_BENCHMARK_RECOMPUTED_PAIRED.csv", index=False)
condition = frame.groupby("condition", sort=True).agg(
    n=("seed", "size"),
    branch_ARI_delta=("branch_ARI_rootwise_delta", "mean"),
    branch_ARI_win_fraction=("branch_ARI_rootwise_delta", lambda s: float(s.gt(0).mean())),
    pseudotime_delta=("pseudotime_spearman_delta", "mean"),
    topology_F1_delta=("topology_F1_delta", "mean"),
    coverage_delta=("coverage_delta", "mean"),
).reset_index()
condition.to_csv(OUT / "EXPANDED_BENCHMARK_RECOMPUTED_CONDITIONS.csv", index=False)

rng = np.random.default_rng(20261022)
boot = []
groups = {name: sub.reset_index(drop=True) for name, sub in frame.groupby("condition", sort=True)}
for _ in range(2000):
    sampled = [sub.iloc[rng.integers(0, len(sub), len(sub))] for sub in groups.values()]
    replicate = pd.concat(sampled, ignore_index=True)
    boot.append({
        metric: float(replicate.groupby("condition")[f"{metric}_delta"].mean().mean())
        for metric in ("branch_ARI_rootwise", "pseudotime_spearman", "topology_F1")
    })
bootstrap = pd.DataFrame(boot)
bootstrap.to_csv(OUT / "EXPANDED_BENCHMARK_RECOMPUTED_BOOTSTRAP.csv", index=False)

summary = {
    "n_pairs": int(len(frame)),
    "n_conditions": int(len(condition)),
    "all_candidate_legal": bool(frame.both_candidate_legal.all()),
    "all_forests": bool(frame.both_forests.all()),
    "n_conditions_branch_ARI_positive": int(condition.branch_ARI_delta.gt(0).sum()),
    "n_pairs_branch_ARI_positive": int(frame.branch_ARI_rootwise_delta.gt(0).sum()),
    "equal_condition_mean_delta": {
        metric: float(condition[f"{metric}_delta"].mean())
        for metric in ("branch_ARI", "pseudotime", "topology_F1", "coverage")
        if f"{metric}_delta" in condition
    },
    "pooled_pair_mean_delta": {
        metric: float(frame[f"{metric}_delta"].mean())
        for metric in ("branch_ARI_rootwise", "pseudotime_spearman", "topology_F1", "coverage")
    },
    "equal_condition_bootstrap_95pct": {
        metric: [float(x) for x in bootstrap[metric].quantile([0.025, 0.975])]
        for metric in bootstrap
    },
    "limit": "Exploratory post-P4 expansion with supplied truth roots; cannot overturn the original locked P4 or test root discovery.",
}
(OUT / "EXPANDED_BENCHMARK_RECOMPUTED_SUMMARY.json").write_text(
    json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
)
print(json.dumps(summary, ensure_ascii=False, indent=2))
