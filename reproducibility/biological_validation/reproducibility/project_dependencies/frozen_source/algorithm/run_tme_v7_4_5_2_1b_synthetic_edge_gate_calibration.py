#!/usr/bin/env python3
"""Pre-GSE synthetic calibration of explicit edge-gate rule candidates.

This is a new output version because the prior v7.4.5.2.1 preflight was
correctly blocked before a benchmark existed.  It never reads a GSE file.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


SCENARIOS = ("2root_separated", "3root_convergence", "cyclic_flow", "distributed_basin", "overlapping_roots", "shortcut_noise", "mixed_noise")
QS = (0.01, 0.05, 0.10)
PRIMARY_Q = 0.05
TRAIN_REPEATS = set(range(5))
EVAL_REPEATS = set(range(5, 10))
BOOTSTRAP_SEED = 20260721


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def snapshot(project: Path, out: Path, dest: Path) -> pd.DataFrame:
    rows = []
    for directory in sorted((project / "outputs").glob("tme_*")):
        if directory.resolve() == out.resolve() or not directory.is_dir():
            continue
        for file in sorted(p for p in directory.rglob("*") if p.is_file()):
            rows.append({"protected_output": directory.name, "relative_file": str(file.relative_to(directory)), "sha256": sha(file)})
    frame = pd.DataFrame(rows)
    frame.to_csv(dest, index=False)
    return frame


def metrics(truth: np.ndarray, selected: np.ndarray) -> dict[str, float]:
    tp = int(np.sum(truth & selected)); fp = int(np.sum(~truth & selected)); fn = int(np.sum(truth & ~selected))
    precision = tp / max(1, tp + fp); recall = tp / max(1, tp + fn)
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall,
            "f1": 2 * precision * recall / max(1e-12, precision + recall), "n_selected": int(np.sum(selected))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-root", type=Path, default=Path("."))
    ap.add_argument("--benchmark-root", type=Path, default=Path("data") / "synthetic_explicit_edge_gate_benchmark_v1_1")
    ap.add_argument("--output-root", type=Path, default=Path("outputs") / "tme_v7_4_5_2_1b1_synthetic_edge_gate_calibration")
    args = ap.parse_args(); project = args.project_root.resolve()
    benchmark = args.benchmark_root if args.benchmark_root.is_absolute() else project / args.benchmark_root
    out = args.output_root if args.output_root.is_absolute() else project / args.output_root
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Refusing to overwrite: {out}")
    if not (benchmark / "BENCHMARK_PROTOCOL.json").exists():
        raise FileNotFoundError(benchmark)
    out.mkdir(parents=True, exist_ok=True)
    before = snapshot(project, out, out / "PROTECTED_OUTPUT_HASH_BEFORE.csv")
    protocol = json.loads((benchmark / "BENCHMARK_PROTOCOL.json").read_text(encoding="utf-8"))
    if protocol.get("selection_split") != "repeats 00-04 calibration; repeats 05-09 held-out evaluation.":
        raise RuntimeError("unexpected benchmark split protocol")

    semantics = pd.DataFrame([
        {"evidence": "base_support", "formula": "candidate-edge membership", "role": "fixed base universe", "admissible": True, "reason": "truth/evaluation columns never consumed"},
        {"evidence": "similarity", "formula": "centered expression cosine", "role": "positive support", "admissible": True, "reason": "raw-data-derived and old-tree-independent"},
        {"evidence": "cost", "formula": "spatial Euclidean distance", "role": "high-tail veto", "admissible": True, "reason": "raw-data-derived and old-tree-independent"},
        {"evidence": "CMI", "formula": "not formally implemented in supplied or new benchmark", "role": "excluded", "admissible": False, "reason": "cannot represent a formula-free field as CMI"},
        {"evidence": "stability", "formula": "bootstrap similarity recurrence", "role": "excluded from independent gate", "admissible": False, "reason": "a resampling diagnostic of similarity, not independent evidence"},
        {"evidence": "direction", "formula": "evaluation-only latent orientation", "role": "orientation only", "admissible": False, "reason": "never a hard edge-existence failure"},
    ])
    semantics.to_csv(out / "EDGE_EVIDENCE_SEMANTICS_AUDIT.csv", index=False)
    (out / "EDGE_EVIDENCE_DEPENDENCY_GRAPH.md").write_text(
        "# Evidence semantics\n\nOnly expression similarity and spatial cost are formally admissible. CMI has no recovered pre-tree formula; bootstrap recurrence is derived from similarity and cannot count as an independent gate. Direction remains orientation-only.\n",
        encoding="utf-8")

    records = []
    for scenario in SCENARIOS:
        for repeat in range(10):
            run = benchmark / f"{scenario}_rep{repeat:02d}"
            truth = pd.read_csv(run / "candidate_edge_truth.csv")
            evidence = pd.read_csv(run / "candidate_edge_evidence_inputs.csv")
            merged = truth.merge(evidence, on=["source", "target"], validate="one_to_one")
            if len(merged) != len(truth):
                raise RuntimeError(f"evidence mismatch: {run}")
            merged["scenario"] = scenario; merged["repeat"] = repeat
            records.append(merged)
    all_edges = pd.concat(records, ignore_index=True)
    thresholds = []
    for scenario in SCENARIOS:
        train = all_edges.loc[(all_edges.scenario == scenario) & all_edges.repeat.isin(TRAIN_REPEATS)]
        # The similarity null is false candidate edges.  Cost is a calibrated
        # plausibility veto against the true-edge cost distribution, not a claim
        # of independent evidence.  Both formulas are frozen here, pre-GSE.
        sim_null = train.loc[~train.is_true_edge, "similarity_score"].to_numpy(float)
        cost_true = train.loc[train.is_true_edge, "cost_score"].to_numpy(float)
        if len(sim_null) == 0 or len(cost_true) == 0:
            raise RuntimeError(f"insufficient calibration examples: {scenario}")
        for q in QS:
            thresholds.append({"scenario": scenario, "q": q,
                               "similarity_support_threshold": float(np.quantile(sim_null, 1.0 - q)),
                               "cost_veto_threshold": float(np.quantile(cost_true, 1.0 - q)),
                               "n_similarity_null": len(sim_null), "n_cost_plausible": len(cost_true),
                               "calibration_repeats": "00-04"})
    threshold_df = pd.DataFrame(thresholds)
    threshold_df.to_csv(out / "SYNTHETIC_NULL_CALIBRATION_THRESHOLDS.csv", index=False)

    rows = []
    for item in threshold_df.itertuples(index=False):
        evaluation = all_edges.loc[(all_edges.scenario == item.scenario) & all_edges.repeat.isin(EVAL_REPEATS)]
        for repeat, frame in evaluation.groupby("repeat", sort=True):
            true = frame.is_true_edge.to_numpy(bool)
            support = frame.similarity_score.to_numpy(float) >= item.similarity_support_threshold
            no_veto = frame.cost_score.to_numpy(float) <= item.cost_veto_threshold
            rules = {
                "BASE_ONLY": np.ones(len(frame), dtype=bool),
                "SUPPORT_OR_NO_VETO": support | no_veto,
                "SUPPORT_AND_NO_VETO": support & no_veto,
                "NO_VETO_ONLY": no_veto,
            }
            for rule, selected in rules.items():
                rows.append({"scenario": item.scenario, "repeat": int(repeat), "q": item.q, "rule": rule, **metrics(true, selected)})
    heldout = pd.DataFrame(rows)
    heldout.to_csv(out / "SYNTHETIC_HELDOUT_RULE_METRICS.csv", index=False)
    summary = heldout.groupby(["q", "rule"], as_index=False).agg(
        mean_precision=("precision", "mean"), mean_recall=("recall", "mean"), mean_f1=("f1", "mean"),
        median_f1=("f1", "median"), n_replicates=("repeat", "size"))
    summary.to_csv(out / "SYNTHETIC_RULE_SUMMARY.csv", index=False)

    primary = heldout.loc[heldout.q == PRIMARY_Q].copy()
    base = primary.loc[primary.rule == "BASE_ONLY", ["scenario", "repeat", "f1", "recall"]].rename(columns={"f1": "base_f1", "recall": "base_recall"})
    compare = primary.loc[primary.rule != "BASE_ONLY"].merge(base, on=["scenario", "repeat"], validate="many_to_one")
    compare["f1_gain"] = compare.f1 - compare.base_f1
    compare["recall_loss"] = compare.base_recall - compare.recall
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    decision_rows = []
    for rule, frame in compare.groupby("rule", sort=True):
        gains = frame.f1_gain.to_numpy(float)
        boot = np.array([gains[rng.integers(0, len(gains), len(gains))].mean() for _ in range(2000)])
        per_scenario = frame.groupby("scenario").f1_gain.mean()
        decision_rows.append({"rule": rule, "mean_f1_gain": float(gains.mean()), "f1_gain_ci95_lower": float(np.quantile(boot, .025)),
                              "mean_recall_loss": float(frame.recall_loss.mean()), "scenarios_nonnegative_f1": int((per_scenario >= 0).sum()),
                              "selection_eligible": bool(gains.mean() >= .02 and np.quantile(boot, .025) > 0 and frame.recall_loss.mean() <= .05 and (per_scenario >= 0).sum() >= 6)})
    decisions = pd.DataFrame(decision_rows)
    decisions.to_csv(out / "SYNTHETIC_PRIMARY_RULE_SELECTION_AUDIT.csv", index=False)
    selected = decisions.loc[decisions.selection_eligible].sort_values("mean_f1_gain", ascending=False)
    if len(selected):
        selected_rule = str(selected.iloc[0].rule); selection_reason = "held-out synthetic criteria passed"
    else:
        selected_rule = "BASE_ONLY"; selection_reason = "no added-evidence candidate met preregistered held-out criteria"
    frozen = {
        "version": "v7.4.5.2.1b", "selected_rule": selected_rule, "selection_reason": selection_reason,
        "primary_q": PRIMARY_Q, "sensitivity_q": list(QS),
        "base_rule": "trajectory_edge_eligible AND U_source>1e-12 AND U_target>1e-12",
        "admissible_added_evidence": ["similarity", "cost"],
        "excluded_evidence": {"CMI": "formula/provenance absent", "stability": "not independent of similarity", "direction": "orientation-only"},
        "GSE_viewed_for_selection": False, "training_repeats": "00-04", "heldout_repeats": "05-09",
        "no_component_deletion": True, "no_bridging": True, "no_annotation_or_AMCP": True,
    }
    config_path = out / "FROZEN_PRE_GSE_EDGE_GATE_CONFIG.json"
    config_path.write_text(json.dumps(frozen, indent=2), encoding="utf-8")
    frozen["config_sha256"] = sha(config_path)
    (out / "EXPLICIT_EDGE_GATE_SELECTION_DECISION.json").write_text(json.dumps(frozen, indent=2), encoding="utf-8")
    report = ["# Synthetic explicit-edge gate calibration", "", "No GSE file was read.", "",
              f"Selected rule: `{selected_rule}`.", f"Reason: {selection_reason}.", "",
              "CMI and stability were excluded instead of being converted into unsupported hard gates. Direction is orientation-only."]
    (out / "EDGE_EVIDENCE_CALIBRATION_REPORT.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    after = snapshot(project, out, out / "PROTECTED_OUTPUT_HASH_AFTER.csv")
    comparison = before.merge(after, on=["protected_output", "relative_file"], how="outer", suffixes=("_before", "_after"), indicator=True)
    comparison["unchanged"] = (comparison._merge == "both") & (comparison.sha256_before == comparison.sha256_after)
    comparison.to_csv(out / "PROTECTED_OUTPUT_HASH_COMPARISON.csv", index=False)
    if not comparison.unchanged.all():
        raise RuntimeError("protected output hash changed")
    print("[PASS] SYNTHETIC_TRAIN_HELDOUT_SPLIT_USED")
    print("[PASS] CMI_AND_DEPENDENT_STABILITY_EXCLUDED")
    print("[PASS] PRE_GSE_CONFIG_FROZEN")
    print("[PASS] PROTECTED_OUTPUTS_UNCHANGED")
    print(f"[FINAL] V7_4_5_2_1B_{selected_rule}")


if __name__ == "__main__":
    main()
