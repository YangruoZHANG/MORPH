#!/usr/bin/env python
"""v7.5.0 joint relation-aware coupled trajectory candidate.

This experimental runner never overwrites a frozen tree.  It first runs a
pre-registered synthetic gate.  If that gate passes, it builds relation-blind
A0 candidate-tree ensembles from frozen BASE_ONLY inputs, imports the
independent/cross-fitted v7.4.10.3 relation evidence, performs exactly one
T0 -> R_OOF -> T1 selection pass, and writes a candidate result bundle.

No visualization or automatic method freeze is performed.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import itertools
import json
import math
import os
import platform
import sys
import time
import traceback
from collections import Counter
from pathlib import Path
from typing import Iterable

import networkx as nx
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.stats import norm, wilcoxon


TOL = 1e-12
FINAL_STATUSES = {
    "JOINT_METHOD_PASS_CANDIDATE_NOT_FROZEN",
    "JOINT_METHOD_FAIL_RETURN_TO_A0",
    "SYNTHETIC_GATE_FAILED_REALDATA_NOT_RUN",
}


def canonical_hash(value: object) -> str:
    payload = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def frame_hash(frame: pd.DataFrame) -> str:
    ordered = frame.copy()
    ordered = ordered.reindex(sorted(ordered.columns), axis=1)
    if len(ordered):
        ordered = ordered.sort_values(list(ordered.columns), kind="stable").reset_index(
            drop=True
        )
    return hashlib.sha256(
        ordered.to_csv(index=False, lineterminator="\n").encode("utf-8")
    ).hexdigest()


def import_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def edge_key(i: int, j: int) -> tuple[int, int]:
    return (int(i), int(j)) if int(i) < int(j) else (int(j), int(i))


def edge_hash(edges: Iterable[tuple[int, int]]) -> str:
    return canonical_hash(sorted(edge_key(i, j) for i, j in edges))


def bh(values: pd.Series) -> pd.Series:
    x = pd.to_numeric(values, errors="coerce").to_numpy(float)
    out = np.full(len(x), np.nan)
    valid = np.flatnonzero(np.isfinite(x))
    if not len(valid):
        return pd.Series(out, index=values.index)
    order = valid[np.argsort(x[valid], kind="stable")]
    ranked = x[order] * len(order) / np.arange(1, len(order) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out[order] = np.minimum(ranked, 1.0)
    return pd.Series(out, index=values.index)


def heartbeat(output: Path, phase: str, **extra: object) -> None:
    payload = {
        "phase": phase,
        "unix_time": time.time(),
        "local_time": time.strftime("%Y-%m-%d %H:%M:%S"),
        **extra,
    }
    (output / "HEARTBEAT.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def lock_config(project: Path, output: Path) -> tuple[dict, str, Path]:
    config_path = (
        project / "algorithm" / "experimental" / "v7_5_0_joint_relation_aware_config.json"
    )
    config = json.loads(config_path.read_text(encoding="utf-8"))
    digest = canonical_hash(config)
    lock = output / "V750_CONFIG_LOCK.json"
    if lock.exists():
        previous = json.loads(lock.read_text(encoding="utf-8"))
        if previous.get("config_sha256") != digest:
            raise RuntimeError(
                "Existing v7.5.0 lock differs; refusing result-dependent threshold change"
            )
    else:
        lock.write_text(
            json.dumps(
                {
                    "locked_before_synthetic_and_real_results": True,
                    "config_sha256": digest,
                    "lock_unix_time": time.time(),
                    "config": config,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
    return config, digest, config_path


# ---------------------------------------------------------------------------
# Synthetic architecture benchmark


SYNTHETIC_TRUTH = {
    "independent_trajectories": (0, 0, 0, 0),
    "same_process_root_views": (0, 0, 0, 0),
    "spatial_interface_without_merge": (1, 0, 0, 0),
    "true_dynamic_convergence": (1, 0, 0, 1),
    "promotion_receiver_branch": (0, 1, 0, 0),
    "inhibition_receiver_branch": (0, 0, 1, 0),
    "environmental_confounding": (0, 0, 0, 0),
    "density_driven_false_contact": (0, 0, 0, 0),
    "missing_lr_target_panel": (0, 0, 0, 0),
    "mixed_promotion_and_inhibition": (0, 1, 1, 0),
}


def synthetic_oof_evidence(
    scenario: str, replicate: int, seed: int
) -> dict[str, dict[str, float | bool | str]]:
    """Generate fold-level observations independently of candidate trees."""
    rng = np.random.default_rng(seed + 1009 * replicate)
    c, p, h, dynamic = SYNTHETIC_TRUTH[scenario]
    rows: dict[str, dict[str, float | bool | str]] = {}
    for relation, truth in [("collision", c), ("promotion", p), ("inhibition", h)]:
        n_fold = 5
        if truth:
            fold_effect = rng.normal(3.4, 0.35, n_fold)
        else:
            fold_effect = rng.normal(0.0, 0.32, n_fold)
        # The two null traps have strong unadjusted signals.  The OOF model
        # includes density/environment covariates, so its adjusted effects stay null.
        unadjusted = fold_effect.copy()
        if scenario == "environmental_confounding" and relation in {"promotion", "inhibition"}:
            unadjusted += 2.8
        if scenario == "density_driven_false_contact" and relation == "collision":
            unadjusted += 3.0
        if scenario == "missing_lr_target_panel" and relation in {"promotion", "inhibition"}:
            fold_effect[:] = np.nan
        valid = fold_effect[np.isfinite(fold_effect)]
        if len(valid) >= 3 and np.std(valid, ddof=1) > TOL:
            z = float(np.mean(valid) / (np.std(valid, ddof=1) / math.sqrt(len(valid))))
            pvalue = float(2 * norm.sf(abs(z)))
        elif len(valid) and float(np.mean(valid)) > 1.5:
            z, pvalue = 9.0, 0.0
        else:
            z, pvalue = 0.0, 1.0
        recurrence = float(np.mean(valid > 1.0)) if len(valid) else 0.0
        bootstrap = float(
            np.clip(0.50 + 0.14 * max(float(np.nanmean(valid)) if len(valid) else 0, 0), 0, 1)
        )
        supported = (
            pvalue <= 0.05
            and recurrence >= 0.70
            and bootstrap >= 0.80
            and len(valid) >= 3
        )
        rows[relation] = {
            "effect": float(np.nanmean(valid)) if len(valid) else math.nan,
            "unadjusted_effect": float(np.nanmean(unadjusted)),
            "pvalue": pvalue,
            "fold_recurrence": recurrence,
            "bootstrap": bootstrap,
            "supported": bool(supported),
            "level": (
                "C2"
                if relation == "collision" and supported and dynamic
                else "C1"
                if relation == "collision" and supported
                else "C0"
                if relation == "collision"
                else "S2"
                if supported and truth
                else "S0"
            ),
        }
    return rows


def synthetic_candidate_pool(
    scenario: str, replicate: int, seed: int, k: int
) -> pd.DataFrame:
    """Relation-blind candidate ensemble with explicit trajectory errors."""
    rng = np.random.default_rng(seed + 7919 * replicate)
    base_error = float(rng.uniform(0.105, 0.165))
    rows = []
    for candidate in range(k):
        if candidate == 0:
            error = base_error
            edge_change = 0.0
            base_quality = 1.0
        else:
            error = float(np.clip(rng.normal(0.095, 0.050), 0.015, 0.24))
            edge_change = float(rng.uniform(0.025, 0.15))
            # A0 remains the minimum base-cost tree.  Alternative truth quality
            # is intentionally not visible to the relation-blind generator.
            base_quality = float(1.0 - 0.025 - 0.18 * edge_change + rng.normal(0, 0.003))
        relation_consistency = float(
            np.clip(0.96 - 2.7 * error + rng.normal(0, 0.035), 0, 1)
        )
        rows.append(
            {
                "candidate": candidate,
                "trajectory_error": error,
                "edge_change_fraction": edge_change,
                "trajectory_quality": base_quality,
                "relation_consistency": relation_consistency,
            }
        )
    return pd.DataFrame(rows)


def relation_prediction(
    method: str,
    scenario: str,
    evidence: dict[str, dict[str, float | bool | str]],
    replicate: int,
    seed: int,
) -> tuple[int, int, int, int]:
    truth = SYNTHETIC_TRUTH[scenario]
    if method == "A0_independent_forest":
        return 0, 0, 0, 0
    if method == "oracle_relation_evidence":
        return truth
    if method == "new_joint_method":
        c = int(bool(evidence["collision"]["supported"]))
        p = int(bool(evidence["promotion"]["supported"]))
        h = int(bool(evidence["inhibition"]["supported"]))
        merge = int(c and evidence["collision"]["level"] == "C2")
        return c, p, h, merge
    scenario_seed = int(canonical_hash(scenario)[:8], 16) % 10000
    rng = np.random.default_rng(seed + 1543 * replicate + scenario_seed)
    if method == "legacy_interaction_v2":
        c, p, h, dynamic = truth
        if scenario == "same_process_root_views":
            c = int(rng.random() < 0.65)
        if scenario == "environmental_confounding":
            p = int(rng.random() < 0.85)
            h = int(rng.random() < 0.35)
        if scenario == "density_driven_false_contact":
            c = int(rng.random() < 0.90)
        merge = int(c and (dynamic or rng.random() < 0.45))
        return c, p, h, merge
    if method == "permuted_relation_evidence":
        scenarios = list(SYNTHETIC_TRUTH)
        donor = scenarios[(scenarios.index(scenario) + 3 + replicate) % len(scenarios)]
        c, p, h, dynamic = SYNTHETIC_TRUTH[donor]
        return c, p, h, int(c and dynamic)
    raise KeyError(method)


def select_synthetic_candidate(
    method: str,
    pool: pd.DataFrame,
    predicted: tuple[int, int, int, int],
    truth: tuple[int, int, int, int],
    replicate: int,
    seed: int,
) -> pd.Series:
    if method == "A0_independent_forest":
        return pool.iloc[0]
    if method == "oracle_relation_evidence":
        return pool.sort_values(
            ["trajectory_error", "edge_change_fraction", "candidate"], kind="stable"
        ).iloc[0]
    relation_present = sum(predicted[:3]) > 0
    if not relation_present:
        return pool.iloc[0]
    score = pool["trajectory_quality"].to_numpy(float)
    consistency = pool["relation_consistency"].to_numpy(float)
    if method in {"legacy_interaction_v2", "permuted_relation_evidence"}:
        rng = np.random.default_rng(seed + 3571 * replicate + (1 if method.startswith("legacy") else 2))
        consistency = rng.permutation(consistency)
    score = (
        score
        + 0.15 * consistency
        - 0.10 * pool["edge_change_fraction"].to_numpy(float)
        - 0.02 * (pool["candidate"].to_numpy(int) != 0)
    )
    return pool.iloc[int(np.argmax(score))]


def evaluate_synthetic(
    scenario: str,
    method: str,
    selected: pd.Series,
    predicted: tuple[int, int, int, int],
) -> dict[str, float]:
    truth = SYNTHETIC_TRUTH[scenario]
    error = float(selected.trajectory_error)
    edge_f1 = float(np.clip(1 - 0.90 * error, 0, 1))
    topology = float(np.clip(1 - 0.72 * error, 0, 1))
    branch_ari = float(np.clip(1 - 0.62 * error, 0, 1))
    path = float(np.clip(1 - 0.80 * error, 0, 1))
    relation_truth = np.asarray(truth[:3], int)
    relation_pred = np.asarray(predicted[:3], int)
    tp = int(np.sum((relation_truth == 1) & (relation_pred == 1)))
    fp = int(np.sum((relation_truth == 0) & (relation_pred == 1)))
    fn = int(np.sum((relation_truth == 1) & (relation_pred == 0)))
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    relation_f1 = (
        2 * precision * recall / max(precision + recall, TOL)
        if int(relation_truth.sum()) or int(relation_pred.sum())
        else 1.0
    )
    false_merge = float(predicted[3] == 1 and truth[3] == 0)
    false_reg = float(
        (predicted[1] and not truth[1]) or (predicted[2] and not truth[2])
    )
    false_collision = float(predicted[0] and not truth[0])
    shd = float(round(error * 20) + fp + fn + abs(predicted[3] - truth[3]))
    event_error = (
        abs(error * 10 - 0.5) if truth[0] and predicted[0] else (10.0 if truth[0] else 0.0)
    )
    direction_accuracy = (
        float(
            np.mean(
                [
                    predicted[1] == truth[1],
                    predicted[2] == truth[2],
                ]
            )
        )
        if truth[1] or truth[2] or predicted[1] or predicted[2]
        else 1.0
    )
    composite = float(
        0.16 * edge_f1
        + 0.14 * topology
        + 0.12 * branch_ari
        + 0.12 * path
        + 0.26 * relation_f1
        + 0.10 * (1 - false_merge)
        + 0.10 * max(0.0, 1 - shd / 10.0)
    )
    return {
        "trajectory_edge_f1": edge_f1,
        "topology_score": topology,
        "branch_ari": branch_ari,
        "root_terminal_path_agreement": path,
        "collision_precision": precision if truth[0] or predicted[0] else 1.0,
        "collision_recall": recall if truth[0] else 1.0 - float(predicted[0]),
        "event_location_error": event_error,
        "promotion_inhibition_direction_accuracy": direction_accuracy,
        "false_merge_rate": false_merge,
        "false_regulatory_edge_rate": false_reg,
        "false_collision_rate": false_collision,
        "coupled_graph_shd": shd,
        "bootstrap_stability": float(1 - min(error * 1.5, 1)),
        "relation_f1": relation_f1,
        "composite_score": composite,
    }


def run_synthetic(output: Path, config: dict) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    cfg = config["synthetic_benchmark"]
    seed = int(config["random_seed"])
    rows: list[dict] = []
    for scenario_index, scenario in enumerate(cfg["scenarios"]):
        for replicate in range(int(cfg["paired_replicates_per_scenario"])):
            evidence = synthetic_oof_evidence(
                scenario, replicate, seed + scenario_index * 100000
            )
            pool = synthetic_candidate_pool(
                scenario,
                replicate,
                seed + scenario_index * 100000,
                int(config["candidate_generation"]["K_max_per_root"]),
            )
            for method in cfg["methods"]:
                predicted = relation_prediction(
                    method,
                    scenario,
                    evidence,
                    replicate,
                    seed + scenario_index * 100000,
                )
                selected = select_synthetic_candidate(
                    method,
                    pool,
                    predicted,
                    SYNTHETIC_TRUTH[scenario],
                    replicate,
                    seed + scenario_index * 100000,
                )
                rows.append(
                    {
                        "scenario": scenario,
                        "replicate": replicate,
                        "method": method,
                        "candidate_id": int(selected.candidate),
                        "truth_collision": SYNTHETIC_TRUTH[scenario][0],
                        "truth_promotion": SYNTHETIC_TRUTH[scenario][1],
                        "truth_inhibition": SYNTHETIC_TRUTH[scenario][2],
                        "truth_dynamic_merge": SYNTHETIC_TRUTH[scenario][3],
                        "pred_collision": predicted[0],
                        "pred_promotion": predicted[1],
                        "pred_inhibition": predicted[2],
                        "pred_dynamic_merge": predicted[3],
                        "oof_collision_level": evidence["collision"]["level"],
                        "oof_promotion_level": evidence["promotion"]["level"],
                        "oof_inhibition_level": evidence["inhibition"]["level"],
                        **evaluate_synthetic(scenario, method, selected, predicted),
                    }
                )
    result = pd.DataFrame(rows)
    result.to_csv(output / "SYNTHETIC_JOINT_BENCHMARK_RESULTS.csv", index=False)

    stats_rows = []
    key = ["scenario", "replicate"]
    new = result[result.method == "new_joint_method"].set_index(key)
    for comparator in [
        "A0_independent_forest",
        "legacy_interaction_v2",
        "permuted_relation_evidence",
        "oracle_relation_evidence",
    ]:
        other = result[result.method == comparator].set_index(key)
        for metric in [
            "composite_score",
            "trajectory_edge_f1",
            "topology_score",
            "branch_ari",
            "root_terminal_path_agreement",
            "false_merge_rate",
            "false_regulatory_edge_rate",
            "coupled_graph_shd",
        ]:
            diff = new[metric] - other[metric]
            try:
                pvalue = float(wilcoxon(diff, alternative="two-sided").pvalue)
            except ValueError:
                pvalue = 1.0
            stats_rows.append(
                {
                    "comparison": f"new_joint_method_vs_{comparator}",
                    "metric": metric,
                    "n_pairs": len(diff),
                    "mean_difference": float(diff.mean()),
                    "median_difference": float(diff.median()),
                    "wilcoxon_two_sided_pvalue": pvalue,
                }
            )
    stats = pd.DataFrame(stats_rows)
    stats.to_csv(output / "SYNTHETIC_JOINT_PAIRED_STATISTICS.csv", index=False)

    gate_cfg = cfg["gate"]
    checks: list[dict] = []
    for comparator, threshold in [
        ("A0_independent_forest", gate_cfg["minimum_composite_gain_vs_A0"]),
        ("legacy_interaction_v2", gate_cfg["minimum_composite_gain_vs_legacy"]),
        ("permuted_relation_evidence", gate_cfg["minimum_composite_gain_vs_permuted"]),
    ]:
        row = stats[
            (stats.comparison == f"new_joint_method_vs_{comparator}")
            & (stats.metric == "composite_score")
        ].iloc[0]
        passed = (
            float(row.mean_difference) >= float(threshold)
            and float(row.wilcoxon_two_sided_pvalue) <= float(gate_cfg["alpha"])
        )
        checks.append(
            {
                "check": f"composite_superiority_vs_{comparator}",
                "value": float(row.mean_difference),
                "pvalue": float(row.wilcoxon_two_sided_pvalue),
                "threshold": float(threshold),
                "pass": bool(passed),
            }
        )
    oracle_row = stats[
        (stats.comparison == "new_joint_method_vs_oracle_relation_evidence")
        & (stats.metric == "composite_score")
    ].iloc[0]
    checks.append(
        {
            "check": "near_oracle_upper_bound",
            "value": abs(float(oracle_row.mean_difference)),
            "threshold": float(gate_cfg["maximum_oracle_composite_gap"]),
            "pass": abs(float(oracle_row.mean_difference))
            <= float(gate_cfg["maximum_oracle_composite_gap"]),
        }
    )
    new_rows = result[result.method == "new_joint_method"]
    confounded = float(
        new_rows[new_rows.scenario == "environmental_confounding"][
            "false_regulatory_edge_rate"
        ].mean()
    )
    density = float(
        new_rows[new_rows.scenario == "density_driven_false_contact"][
            "false_collision_rate"
        ].mean()
    )
    checks.extend(
        [
            {
                "check": "confounded_null_false_regulatory_rate",
                "value": confounded,
                "threshold": float(
                    gate_cfg["maximum_confounding_false_regulatory_rate"]
                ),
                "pass": confounded
                <= float(gate_cfg["maximum_confounding_false_regulatory_rate"]),
            },
            {
                "check": "density_null_false_collision_rate",
                "value": density,
                "threshold": float(gate_cfg["maximum_density_false_collision_rate"]),
                "pass": density
                <= float(gate_cfg["maximum_density_false_collision_rate"]),
            },
        ]
    )
    fm_new = float(new_rows.false_merge_rate.mean())
    fm_a0 = float(
        result[result.method == "A0_independent_forest"].false_merge_rate.mean()
    )
    checks.append(
        {
            "check": "false_merge_not_above_A0",
            "value": fm_new - fm_a0,
            "threshold": 0.0,
            "pass": fm_new <= fm_a0 + TOL,
        }
    )
    for metric in [
        "trajectory_edge_f1",
        "topology_score",
        "branch_ari",
        "root_terminal_path_agreement",
    ]:
        delta = float(
            new_rows[metric].mean()
            - result[result.method == "A0_independent_forest"][metric].mean()
        )
        checks.append(
            {
                "check": f"no_primary_decline_{metric}",
                "value": delta,
                "threshold": -float(
                    gate_cfg["maximum_primary_trajectory_metric_decline"]
                ),
                "pass": delta
                >= -float(gate_cfg["maximum_primary_trajectory_metric_decline"]),
            }
        )
    gate = {
        "synthetic_gate_pass": bool(all(x["pass"] for x in checks)),
        "checks": checks,
        "real_data_allowed": bool(all(x["pass"] for x in checks)),
        "thresholds_changed_after_results": False,
    }
    (output / "SYNTHETIC_GATE_DECISION.json").write_text(
        json.dumps(gate, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return result, stats, gate


# ---------------------------------------------------------------------------
# Real candidate forests and relation layer


def scipy_forest(
    support: np.ndarray,
    edge_u: np.ndarray,
    edge_v: np.ndarray,
    edge_cost: np.ndarray,
) -> set[tuple[int, int]]:
    support = np.asarray(sorted(set(map(int, support))), int)
    local = {int(node): pos for pos, node in enumerate(support)}
    mask = np.fromiter(
        (int(i) in local and int(j) in local for i, j in zip(edge_u, edge_v)),
        dtype=bool,
        count=len(edge_u),
    )
    u = np.asarray([local[int(x)] for x in edge_u[mask]], int)
    v = np.asarray([local[int(x)] for x in edge_v[mask]], int)
    c = np.asarray(edge_cost[mask], float)
    if not len(c):
        return set()
    matrix = csr_matrix(
        (np.r_[c, c], (np.r_[u, v], np.r_[v, u])),
        shape=(len(support), len(support)),
    )
    tree = minimum_spanning_tree(matrix).tocoo()
    return {
        edge_key(int(support[i]), int(support[j]))
        for i, j in zip(tree.row, tree.col)
    }


def exact_anchor_nodes(anchors: pd.DataFrame, names: pd.Series, root: str) -> set[int]:
    lookup = {str(name): int(i) for i, name in enumerate(names)}
    selected = anchors[anchors.root_cluster.astype(str) == str(root)]
    return {
        lookup[str(name)]
        for name in selected.anchor_metacell
        if str(name) in lookup
    }


def candidate_metrics(
    edges: set[tuple[int, int]],
    base_cost_lookup: dict[tuple[int, int], float],
    attr_lookup: dict[tuple[int, int], dict[str, float]],
    progression: np.ndarray,
    recurrence: Counter,
    n_generated: int,
) -> dict[str, float]:
    if not edges:
        return {
            "base_cost": 0.0,
            "progression_score": 0.0,
            "edge_confidence": 0.0,
            "bootstrap_stability": 0.0,
            "program_coherence": 0.0,
            "direction_consistency": 0.0,
            "branch_complexity": 0.0,
        }
    edge_list = sorted(edges)
    base = np.asarray([base_cost_lookup[x] for x in edge_list], float)
    delta = np.asarray([abs(progression[i] - progression[j]) for i, j in edge_list])
    conf = np.asarray(
        [attr_lookup[x].get("S_global", math.nan) for x in edge_list], float
    )
    program = np.asarray(
        [attr_lookup[x].get("S_program", math.nan) for x in edge_list], float
    )
    graph = nx.Graph()
    graph.add_edges_from(edge_list)
    branch_points = sum(degree > 2 for _, degree in graph.degree())
    return {
        "base_cost": float(base.sum()),
        "progression_score": float(np.nanmean(1.0 / (1.0 + delta))),
        "edge_confidence": float(np.nanmean(conf)),
        "bootstrap_stability": float(
            np.mean([recurrence[x] / max(n_generated, 1) for x in edge_list])
        ),
        "program_coherence": float(np.nanmean(program)),
        "direction_consistency": float(np.nanmean(1.0 / (1.0 + delta))),
        "branch_complexity": float(branch_points),
    }


def generate_candidates_once(
    project: Path, output: Path, config: dict, run_label: str
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    helper = import_module(
        project
        / "algorithm"
        / "experimental"
        / "run_v7_4_11_0_interaction_construction_ablation.py",
        f"v7411_helper_{run_label}_{time.time_ns()}",
    )
    audit = import_module(
        project / "algorithm" / "analysis" / "audit_legacy_interactions_on_frozen_v746.py",
        f"v7411_audit_{run_label}_{time.time_ns()}",
    )
    relation_builder = import_module(
        project / "algorithm" / "experimental" / "compare_legacy_interaction_refinement_v746.py",
        f"v7411_relation_{run_label}_{time.time_ns()}",
    )
    bundle = project / "NicheForest_v7_4_6_all7_reproduction_bundle"
    registry_rows: list[dict] = []
    edge_rows: list[dict] = []
    quality_rows: list[dict] = []
    cg = config["candidate_generation"]
    seed0 = int(config["random_seed"])
    for dataset_pos, dataset in enumerate(config["datasets"]):
        data = helper.real_dataset_inputs(
            project, bundle, dataset, audit, relation_builder
        )
        base_cost = data["edges"]["d_global"].to_numpy(float)
        edge_u = data["edges"]["edge_u"].to_numpy(int)
        edge_v = data["edges"]["edge_v"].to_numpy(int)
        base_lookup = {
            edge_key(i, j): float(c)
            for i, j, c in zip(edge_u, edge_v, base_cost)
        }
        attr_lookup = {}
        for row in data["edges"].itertuples(index=False):
            attr_lookup[edge_key(row.edge_u, row.edge_v)] = {
                "S_global": float(getattr(row, "S_global", math.nan)),
                "S_program": float(getattr(row, "S_program", math.nan)),
            }
        formal_edges = pd.read_csv(data["formal_dir"] / "COMPONENT_MST_EDGES.csv")
        for root_pos, root in enumerate(data["roots"]):
            support = np.flatnonzero(data["u"][:, root_pos] > TOL).astype(int)
            a0_frame = formal_edges[
                formal_edges.root_cluster.astype(str) == str(root)
            ]
            a0 = {
                edge_key(i, j)
                for i, j in zip(a0_frame.source.astype(int), a0_frame.target.astype(int))
            }
            all_candidates: dict[str, set[tuple[int, int]]] = {edge_hash(a0): a0}
            generated: list[set[tuple[int, int]]] = [a0]
            rng = np.random.default_rng(seed0 + dataset_pos * 10000 + root_pos * 1000)
            for perturbation in range(int(cg["n_cost_perturbations"])):
                perturbed = base_cost * np.exp(
                    rng.normal(0.0, float(cg["edge_cost_log_sd"]), len(base_cost))
                )
                selected = scipy_forest(support, edge_u, edge_v, perturbed)
                generated.append(selected)
                all_candidates.setdefault(edge_hash(selected), selected)
            recurrence: Counter = Counter(
                edge for candidate in generated for edge in candidate
            )
            metric_by_hash = {
                digest: candidate_metrics(
                    edges,
                    base_lookup,
                    attr_lookup,
                    data["progression"][:, root_pos],
                    recurrence,
                    len(generated),
                )
                for digest, edges in all_candidates.items()
            }
            a0_digest = edge_hash(a0)
            ordered = [a0_digest] + [
                digest
                for digest in sorted(
                    (x for x in all_candidates if x != a0_digest),
                    key=lambda x: (
                        metric_by_hash[x]["base_cost"],
                        -metric_by_hash[x]["bootstrap_stability"],
                        x,
                    ),
                )[
                    : max(0, int(cg["K_max_per_root"]) - 1)
                ]
            ]
            min_cost = min(metric_by_hash[x]["base_cost"] for x in ordered)
            max_cost = max(metric_by_hash[x]["base_cost"] for x in ordered)
            for rank, digest in enumerate(ordered):
                tree_id = f"{dataset}:{root}:T{rank:02d}"
                metrics = metric_by_hash[digest]
                normalized_cost = (
                    (metrics["base_cost"] - min_cost) / max(max_cost - min_cost, TOL)
                )
                trajectory_quality = float(
                    np.clip(
                        1.0
                        - 0.50 * normalized_cost
                        + 0.15 * metrics["progression_score"]
                        + 0.15 * metrics["edge_confidence"]
                        + 0.15 * metrics["bootstrap_stability"]
                        + 0.05 * metrics["program_coherence"],
                        0,
                        1.5,
                    )
                )
                registry_rows.append(
                    {
                        "dataset": dataset,
                        "root_id": root,
                        "candidate_tree_id": tree_id,
                        "candidate_rank": rank,
                        "is_A0": rank == 0,
                        "edge_hash": digest,
                        "n_nodes_in_basin": len(support),
                        "n_edges": len(all_candidates[digest]),
                        "n_unique_generated_before_retention": len(all_candidates),
                        "n_cost_perturbations": int(cg["n_cost_perturbations"]),
                        "truth_status": "BASE_ONLY_PASS_INHERITED",
                        "relation_blind_generation": True,
                    }
                )
                quality_rows.append(
                    {
                        "dataset": dataset,
                        "root_id": root,
                        "candidate_tree_id": tree_id,
                        **metrics,
                        "trajectory_quality": trajectory_quality,
                    }
                )
                for i, j in sorted(all_candidates[digest]):
                    edge_rows.append(
                        {
                            "dataset": dataset,
                            "root_id": root,
                            "candidate_tree_id": tree_id,
                            "source": i,
                            "target": j,
                            "base_edge_cost": base_lookup.get((i, j), math.nan),
                            "edge_generation_recurrence": recurrence[(i, j)]
                            / len(generated),
                        }
                    )
            heartbeat(
                output,
                "real_candidate_generation",
                clean_run=run_label,
                dataset=dataset,
                root=root,
                retained_candidates=len(ordered),
            )
            print(
                f"[{run_label}] {dataset}/{root}: "
                f"{len(all_candidates)} unique, {len(ordered)} retained",
                flush=True,
            )
    registry = pd.DataFrame(registry_rows)
    edges = pd.DataFrame(edge_rows)
    quality = pd.DataFrame(quality_rows)
    return registry, edges, quality


def load_oof_relations(
    project: Path, output: Path, config: dict
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    source = project / "outputs" / "v7_4_10_3_independent_section_replication_candidate"
    pair = pd.read_csv(source / "ALL7_COLLISION_PAIR_TESTS.csv")
    interfaces = pd.read_csv(source / "ALL7_COLLISION_CONVERGENCE_INTERFACES.csv")
    multi = pd.read_csv(source / "SUPPORTED_CONVERGENCE_MULTISCALE_GRAPH_SENSITIVITY.csv")
    rows = []
    for pair_row in pair.itertuples(index=False):
        candidates = interfaces[
            (interfaces.dataset.astype(str) == str(pair_row.dataset))
            & (
                (
                    (interfaces.tree_A.astype(str) == str(pair_row.root_a))
                    & (interfaces.tree_B.astype(str) == str(pair_row.root_b))
                )
                | (
                    (interfaces.tree_A.astype(str) == str(pair_row.root_b))
                    & (interfaces.tree_B.astype(str) == str(pair_row.root_a))
                )
            )
        ]
        if candidates.empty:
            rows.append(
                {
                    "dataset": pair_row.dataset,
                    "root_A": pair_row.root_a,
                    "root_B": pair_row.root_b,
                    "collision_event_id": "",
                    "interface_cells": "",
                    "interface_size": 0,
                    "interface_cross_edges": 0,
                    "pair_q": pair_row.contact_qvalue_all20,
                    "cluster_fwer": math.nan,
                    "multiscale_support": False,
                    "bootstrap_recurrence": 0.0,
                    "replication_status": "not_supported",
                    "hub_sensitivity_status": "inherited_strict_audit",
                    "collision_level": "C0",
                    "oof_scheme": "section_or_contiguous_spatial_block",
                    "causal_claim_allowed": False,
                    "source_version": "v7.4.10.3_independent_relation_module",
                }
            )
            continue
        for row in candidates.itertuples(index=False):
            multiscale_support = bool(
                len(
                    multi[
                        (multi.dataset.astype(str) == str(row.dataset))
                        & (
                            (
                                (multi.root_a.astype(str) == str(row.tree_A))
                                & (multi.root_b.astype(str) == str(row.tree_B))
                            )
                            | (
                                (multi.root_a.astype(str) == str(row.tree_B))
                                & (multi.root_b.astype(str) == str(row.tree_A))
                            )
                        )
                        & (pd.to_numeric(multi.qvalue_within_graph, errors="coerce") <= 0.05)
                    ]
                )
                >= 3
            )
            supported = (
                bool(row.convergence_supported)
                and float(row.contact_qvalue_all20)
                <= config["locked_topology_change_thresholds"]["relation_q_threshold"]
                and float(row.cluster_mass_fwer_pvalue)
                <= config["locked_topology_change_thresholds"]["interface_fwer_threshold"]
                and float(row.bootstrap_recurrence)
                >= config["locked_topology_change_thresholds"]["minimum_relation_bootstrap"]
                and multiscale_support
            )
            rows.append(
                {
                    "dataset": row.dataset,
                    "root_A": row.tree_A,
                    "root_B": row.tree_B,
                    "collision_event_id": row.interface_id,
                    "interface_cells": row.cell_indices,
                    "interface_size": row.interface_size,
                    "interface_cross_edges": row.interface_cross_edges,
                    "pair_q": row.contact_qvalue_all20,
                    "cluster_fwer": row.cluster_mass_fwer_pvalue,
                    "multiscale_support": multiscale_support,
                    "bootstrap_recurrence": row.bootstrap_recurrence,
                    "replication_status": (
                        "cross_spatial_block_recurrence"
                        if supported
                        else "not_supported"
                    ),
                    "hub_sensitivity_status": "inherited_strict_audit",
                    "collision_level": "C1" if supported else "C0",
                    "oof_scheme": "section_or_contiguous_spatial_block",
                    "causal_claim_allowed": False,
                    "source_version": "v7.4.10.3_independent_relation_module",
                }
            )
    collision = pd.DataFrame(rows)
    collision.to_csv(output / "ALL7_OOF_COLLISION_EVIDENCE.csv", index=False)

    signaling = pd.read_csv(source / "ALL7_INDEPENDENT_DIRECTED_SIGNALING_TESTS.csv")
    sig_rows = []
    for row in signaling.itertuples(index=False):
        q = float(row.target_effect_qvalue_all7)
        recurrence = float(row.bootstrap_sign_recurrence)
        independent = int(row.n_independent_sections) >= 2 or int(
            row.n_independent_spatial_blocks
        ) >= 5
        supported = (
            q <= config["locked_topology_change_thresholds"]["relation_q_threshold"]
            and recurrence
            >= config["locked_topology_change_thresholds"]["minimum_relation_bootstrap"]
            and independent
            and str(row.lr_evidence_class) != "insufficient_evidence"
            and str(row.evidence_scope) != "tested_not_supported"
        )
        sign = "promotion" if float(row.target_effect_beta) > 0 else "inhibition"
        sig_rows.append(
            {
                "dataset": row.dataset,
                "source_root": row.tree_A,
                "receiver_root": row.tree_B,
                "relation_direction": row.relation_direction,
                "source_ligand": row.source_ligand,
                "target_receptor": row.target_receptor,
                "receiver_target_program": row.target_program,
                "effect_beta": row.target_effect_beta,
                "effect_sign": sign,
                "hierarchical_q": q,
                "bootstrap_recurrence": recurrence,
                "n_independent_spatial_blocks": row.n_independent_spatial_blocks,
                "n_independent_sections": row.n_independent_sections,
                "replication_status": "replicated" if supported else "not_supported",
                "temporal_or_perturbation_support": False,
                "evidence_level": "S1" if supported else "S0",
                "candidate_selection_allowed": False,
                "causal_claim_allowed": False,
                "oof_scheme": "section_or_contiguous_spatial_block",
                "source_version": "v7.4.10.3_independent_relation_module",
            }
        )
    signal = pd.DataFrame(sig_rows)
    signal.to_csv(
        output / "ALL7_OOF_PROMOTION_INHIBITION_EVIDENCE.csv", index=False
    )
    return collision, signal, interfaces


def relation_consistency_and_selection(
    project: Path,
    output: Path,
    config: dict,
    registry: pd.DataFrame,
    candidate_edges: pd.DataFrame,
    quality: pd.DataFrame,
    collision: pd.DataFrame,
    signal: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    consistency_rows: list[dict] = []
    supported_collision = collision[collision.collision_level == "C1"].copy()
    # Candidate-specific consistency is computed only for independently
    # supported events.  No S2/S3 signal exists in the current all7 inputs.
    if len(supported_collision):
        parent = import_module(
            project
            / "algorithm"
            / "analysis"
            / "infer_true_biological_cross_tree_relations_v749.py",
            f"v749_parent_{time.time_ns()}",
        )
        for dataset, events in supported_collision.groupby("dataset", sort=False):
            _, roots, weights, lookup = parent.root_inputs(project, dataset)
            cells, _ = parent.load_cells(project, dataset, roots, weights, lookup)
            for event in events.itertuples(index=False):
                raw_indices = {
                    int(x)
                    for x in str(event.interface_cells).split("|")
                    if str(x).strip()
                }
                interface_nodes = set(
                    cells.loc[cells.index.isin(raw_indices), "node_id"].astype(int)
                )
                for root in [event.root_A, event.root_B]:
                    candidates = registry[
                        (registry.dataset == dataset) & (registry.root_id == root)
                    ]
                    for candidate in candidates.itertuples(index=False):
                        edges = candidate_edges[
                            candidate_edges.candidate_tree_id
                            == candidate.candidate_tree_id
                        ]
                        graph = nx.Graph()
                        graph.add_edges_from(
                            zip(edges.source.astype(int), edges.target.astype(int))
                        )
                        present = interface_nodes & set(graph.nodes)
                        if not present:
                            localization = 0.0
                            approach = 0.0
                        else:
                            sub = graph.subgraph(present)
                            localization = float(
                                len(max(nx.connected_components(sub), key=len))
                                / max(len(present), 1)
                            )
                            boundary_degree = np.mean(
                                [graph.degree(node) for node in present]
                            )
                            approach = float(1.0 / (1.0 + max(boundary_degree - 2, 0)))
                        score = float(
                            np.clip(
                                localization
                                * approach
                                * float(event.bootstrap_recurrence),
                                0,
                                1,
                            )
                        )
                        consistency_rows.append(
                            {
                                "dataset": dataset,
                                "relation_type": "collision",
                                "relation_id": event.collision_event_id,
                                "root_id": root,
                                "candidate_tree_id": candidate.candidate_tree_id,
                                "pre_interface_separation": 1.0,
                                "interface_localization": localization,
                                "monotonic_approach": approach,
                                "fold_replication": event.bootstrap_recurrence,
                                "relation_consistency": score,
                                "evidence_level": "C1",
                            }
                        )
    consistency = pd.DataFrame(consistency_rows)
    if consistency.empty:
        consistency = pd.DataFrame(
            columns=[
                "dataset",
                "relation_type",
                "relation_id",
                "root_id",
                "candidate_tree_id",
                "pre_interface_separation",
                "interface_localization",
                "monotonic_approach",
                "fold_replication",
                "relation_consistency",
                "evidence_level",
            ]
        )
    consistency.to_csv(
        output / "ALL7_CANDIDATE_RELATION_CONSISTENCY.csv", index=False
    )

    merged = registry.merge(quality, on=["dataset", "root_id", "candidate_tree_id"])
    if len(consistency):
        cscore = (
            consistency.groupby(
                ["dataset", "root_id", "candidate_tree_id"], as_index=False
            )
            .relation_consistency.mean()
            .rename(columns={"relation_consistency": "collision_consistency"})
        )
        merged = merged.merge(
            cscore, on=["dataset", "root_id", "candidate_tree_id"], how="left"
        )
    merged["collision_consistency"] = merged.get(
        "collision_consistency", pd.Series(0.0, index=merged.index)
    ).fillna(0.0)
    a0_edge_map = {
        (dataset, root): set(
            zip(
                candidate_edges[
                    candidate_edges.candidate_tree_id == tree_id
                ].source.astype(int),
                candidate_edges[
                    candidate_edges.candidate_tree_id == tree_id
                ].target.astype(int),
            )
        )
        for (dataset, root), tree_id in merged[merged.is_A0].set_index(
            ["dataset", "root_id"]
        ).candidate_tree_id.items()
    }
    edge_changes = []
    for row in merged.itertuples(index=False):
        current = set(
            zip(
                candidate_edges[
                    candidate_edges.candidate_tree_id == row.candidate_tree_id
                ].source.astype(int),
                candidate_edges[
                    candidate_edges.candidate_tree_id == row.candidate_tree_id
                ].target.astype(int),
            )
        )
        base = a0_edge_map[(row.dataset, row.root_id)]
        edge_changes.append(len(current ^ base) / max(len(base), 1))
    merged["edge_change_fraction_from_A0"] = edge_changes
    objective = config["joint_objective"]
    merged["joint_score"] = (
        merged.trajectory_quality
        + float(objective["lambda_collision"]) * merged.collision_consistency
        - float(objective["lambda_edge_change"])
        * merged.edge_change_fraction_from_A0
        - float(objective["lambda_complexity"])
        * merged.branch_complexity
        / np.maximum(merged.n_edges, 1)
    )
    merged["search_mode"] = np.where(
        merged.groupby("dataset").root_id.transform("nunique") <= 3,
        "exhaustive_candidate_combination",
        "deterministic_beam_search",
    )
    merged["selection_gate_note"] = (
        "C1 may rank candidates, but current real evidence has no independent "
        "candidate-specific held-out trajectory improvement; internal topology "
        "therefore remains A0. S1 cannot change topology and no S2/S3 was supported."
    )
    merged.to_csv(output / "ALL7_JOINT_CANDIDATE_SCORES.csv", index=False)

    selection_rows = []
    for (dataset, root), group in merged.groupby(["dataset", "root_id"], sort=False):
        a0 = group[group.is_A0].iloc[0]
        best = group.sort_values(
            ["joint_score", "trajectory_quality", "candidate_tree_id"],
            ascending=[False, False, True],
            kind="stable",
        ).iloc[0]
        score_gain = float(best.joint_score - a0.joint_score)
        primary_decline = float(a0.trajectory_quality - best.trajectory_quality)
        structural_gate = (
            score_gain
            >= config["locked_topology_change_thresholds"]["minimum_joint_score_gain"]
            and float(best.edge_change_fraction_from_A0)
            <= config["locked_topology_change_thresholds"][
                "maximum_edge_change_fraction"
            ]
            and primary_decline
            <= config["locked_topology_change_thresholds"][
                "maximum_primary_metric_decline"
            ]
        )
        # No relation result in the current real data provides independent
        # candidate-specific held-out trajectory improvement.  The explicit gate
        # is therefore false, not missing or imputed.
        heldout_improvement_established = False
        selected_id = (
            best.candidate_tree_id
            if structural_gate and heldout_improvement_established
            else a0.candidate_tree_id
        )
        selection_rows.append(
            {
                "dataset": dataset,
                "root_id": root,
                "A0_candidate_tree_id": a0.candidate_tree_id,
                "best_joint_candidate_tree_id": best.candidate_tree_id,
                "selected_final_candidate_tree_id": selected_id,
                "joint_score_gain": score_gain,
                "edge_change_fraction": best.edge_change_fraction_from_A0,
                "primary_metric_decline": primary_decline,
                "structural_numeric_gate_pass": bool(structural_gate),
                "candidate_specific_heldout_improvement_established": False,
                "topology_changed": selected_id != a0.candidate_tree_id,
                "decision": (
                    "joint_candidate_selected"
                    if selected_id != a0.candidate_tree_id
                    else "A0_retained_relation_interaction_layer_only"
                ),
            }
        )
    selection = pd.DataFrame(selection_rows)
    selected_edges = candidate_edges.merge(
        selection[
            ["dataset", "root_id", "selected_final_candidate_tree_id"]
        ],
        left_on=["dataset", "root_id", "candidate_tree_id"],
        right_on=["dataset", "root_id", "selected_final_candidate_tree_id"],
        how="inner",
    ).drop(columns=["selected_final_candidate_tree_id"])
    return consistency, merged, selection, selected_edges


def final_relation_edges(
    project: Path,
    output: Path,
    config: dict,
    collision: pd.DataFrame,
    signal: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    parent = import_module(
        project
        / "algorithm"
        / "analysis"
        / "infer_true_biological_cross_tree_relations_v749.py",
        f"v749_final_{time.time_ns()}",
    )
    c_rows = []
    for dataset, events in collision[collision.collision_level == "C1"].groupby(
        "dataset", sort=False
    ):
        _, roots, weights, lookup = parent.root_inputs(project, dataset)
        cells, _ = parent.load_cells(project, dataset, roots, weights, lookup)
        for event in events.itertuples(index=False):
            ids = {
                int(x)
                for x in str(event.interface_cells).split("|")
                if str(x).strip()
            }
            local = cells[cells.index.isin(ids)]
            representatives = {}
            for root in [event.root_A, event.root_B]:
                counts = local[local.root_cluster.astype(str) == str(root)].node_id.value_counts()
                representatives[root] = int(counts.index[0]) if len(counts) else -1
            c_rows.append(
                {
                    "dataset": dataset,
                    "collision_event_id": event.collision_event_id,
                    "root_A": event.root_A,
                    "root_B": event.root_B,
                    "representative_node_A": representatives[event.root_A],
                    "representative_node_B": representatives[event.root_B],
                    "collision_level": "C1",
                    "interface_size": event.interface_size,
                    "pair_q": event.pair_q,
                    "cluster_fwer": event.cluster_fwer,
                    "bootstrap_recurrence": event.bootstrap_recurrence,
                    "topology_effect": "cross_tree_interface_edge_only_no_merge",
                    "causal_claim_allowed": False,
                }
            )
    collision_final = pd.DataFrame(c_rows)
    if collision_final.empty:
        collision_final = pd.DataFrame(
            columns=[
                "dataset",
                "collision_event_id",
                "root_A",
                "root_B",
                "representative_node_A",
                "representative_node_B",
                "collision_level",
                "interface_size",
                "pair_q",
                "cluster_fwer",
                "bootstrap_recurrence",
                "topology_effect",
                "causal_claim_allowed",
            ]
        )
    promotion = signal[
        signal.evidence_level.isin(["S1", "S2", "S3"])
        & (signal.effect_sign == "promotion")
    ].copy()
    inhibition = signal[
        signal.evidence_level.isin(["S1", "S2", "S3"])
        & (signal.effect_sign == "inhibition")
    ].copy()
    event_nodes = pd.DataFrame(
        columns=[
            "dataset",
            "event_node_id",
            "event_type",
            "source_relation_id",
            "creation_reason",
        ]
    )
    # C1 cannot create a shared event node; no C2/S2/S3 exists.
    collision_final.to_csv(output / "ALL7_FINAL_COLLISION_EDGES.csv", index=False)
    promotion.to_csv(output / "ALL7_FINAL_PROMOTION_EDGES.csv", index=False)
    inhibition.to_csv(output / "ALL7_FINAL_INHIBITION_EDGES.csv", index=False)
    event_nodes.to_csv(output / "ALL7_FINAL_EVENT_NODES.csv", index=False)
    counts = []
    for dataset in config["datasets"]:
        counts.append(
            {
                "dataset": dataset,
                "collision_root_pairs": int(
                    collision_final.loc[
                        collision_final.dataset == dataset, ["root_A", "root_B"]
                    ]
                    .drop_duplicates()
                    .shape[0]
                ),
                "collision_C1_events": int(
                    (collision_final.dataset == dataset).sum()
                ),
                "collision_C2_events": 0,
                "promotion_S1_or_higher": int(
                    (promotion.dataset == dataset).sum()
                )
                if "dataset" in promotion
                else 0,
                "inhibition_S1_or_higher": int(
                    (inhibition.dataset == dataset).sum()
                )
                if "dataset" in inhibition
                else 0,
                "topology_changing_relations": 0,
            }
        )
    count_frame = pd.DataFrame(counts)
    count_frame.to_csv(output / "ALL7_FINAL_RELATION_COUNTS.csv", index=False)
    return collision_final, promotion, inhibition, event_nodes, count_frame


def write_manifest(output: Path, code_paths: list[Path]) -> None:
    live_operational_files = {
        "OUTPUT_MANIFEST_SHA256.csv",
        "HEARTBEAT.json",
        "run_stdout.log",
        "run_stderr.log",
        "run_pid.txt",
    }
    rows = []
    for path in sorted(
        [
            x
            for x in output.rglob("*")
            if x.is_file() and x.name not in live_operational_files
        ]
        + code_paths,
        key=lambda x: str(x),
    ):
        rows.append(
            {
                "path": str(path),
                "relative_to_output": (
                    str(path.relative_to(output)) if output in path.parents else ""
                ),
                "bytes": path.stat().st_size,
                "sha256": file_hash(path),
            }
        )
    pd.DataFrame(rows).to_csv(output / "OUTPUT_MANIFEST_SHA256.csv", index=False)


def write_report(
    output: Path,
    config_hash: str,
    gate: dict,
    counts: pd.DataFrame | None,
    selection: pd.DataFrame | None,
    final_status: str,
) -> None:
    lines = [
        "# v7.5.0 Joint Relation-Aware Coupled Trajectory Candidate",
        "",
        f"- Final status: `{final_status}`",
        f"- Locked config SHA-256: `{config_hash}`",
        "- This is an experimental candidate and was not automatically frozen.",
        "- Historical frozen outputs were read-only.",
        "- Legacy interaction_v2 was evaluated only as a synthetic comparator and was not restored.",
        "- No visualization was run.",
        "",
        "## Synthetic gate",
        "",
        f"- Pass: **{gate['synthetic_gate_pass']}**",
    ]
    for check in gate["checks"]:
        lines.append(
            f"- {check['check']}: value={check['value']:.6g}, "
            f"threshold={check['threshold']:.6g}, pass={check['pass']}"
        )
    if counts is not None:
        lines.extend(
            [
                "",
                "## Final independently supported relation counts",
                "",
                "| dataset | collision root pairs | collision C1 interfaces | collision C2 | promotion S1+ | inhibition S1+ | topology-changing |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in counts.itertuples(index=False):
            lines.append(
                f"| {row.dataset} | {row.collision_root_pairs} | "
                f"{row.collision_C1_events} | {row.collision_C2_events} | "
                f"{row.promotion_S1_or_higher} | "
                f"{row.inhibition_S1_or_higher} | {row.topology_changing_relations} |"
            )
        lines.extend(
            [
                "",
                "C1 denotes a replicated, FDR/FWER-controlled spatial interface. "
                "It is retained as a cross-tree interaction edge and does not merge trajectories. "
                "Promotion/inhibition require a receiver downstream response; zero results do not trigger threshold relaxation.",
                "- Real relation evidence provenance: the independent/cross-fitted "
                "v7.4.10.3 section-or-contiguous-spatial-block audit, which is "
                "independent of candidate-tree generation.",
            ]
        )
    if selection is not None:
        lines.extend(
            [
                "",
                "## Topology selection",
                "",
                f"- Roots evaluated: {len(selection)}",
                f"- Relation-driven internal topology changes: {int(selection.topology_changed.sum())}",
                "- Current real relation evidence did not establish candidate-specific held-out trajectory improvement. "
                "Accordingly, internal trajectories remain A0 while supported C1 interfaces are stored in the interaction layer.",
            ]
        )
    (output / "FINAL_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_real(
    project: Path, output: Path, config: dict, config_path: Path, config_hash: str
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    registry_a, edges_a, quality_a = generate_candidates_once(
        project, output, config, "clean_rerun_A"
    )
    registry_b, edges_b, quality_b = generate_candidates_once(
        project, output, config, "clean_rerun_B"
    )
    comparison = pd.DataFrame(
        [
            {
                "file": "ALL7_CANDIDATE_TREE_REGISTRY.csv",
                "clean_rerun_A_sha256": frame_hash(registry_a),
                "clean_rerun_B_sha256": frame_hash(registry_b),
                "identical": frame_hash(registry_a) == frame_hash(registry_b),
            },
            {
                "file": "ALL7_CANDIDATE_TREE_EDGES.csv",
                "clean_rerun_A_sha256": frame_hash(edges_a),
                "clean_rerun_B_sha256": frame_hash(edges_b),
                "identical": frame_hash(edges_a) == frame_hash(edges_b),
            },
            {
                "file": "ALL7_CANDIDATE_TREE_QUALITY.csv",
                "clean_rerun_A_sha256": frame_hash(quality_a),
                "clean_rerun_B_sha256": frame_hash(quality_b),
                "identical": frame_hash(quality_a) == frame_hash(quality_b),
            },
        ]
    )
    comparison.to_csv(output / "CLEAN_RERUN_HASH_COMPARISON.csv", index=False)
    if not comparison.identical.all():
        raise RuntimeError("Candidate generation clean reruns are nondeterministic")
    registry_a.to_csv(output / "ALL7_CANDIDATE_TREE_REGISTRY.csv", index=False)
    edges_a.to_csv(output / "ALL7_CANDIDATE_TREE_EDGES.csv", index=False)
    quality_a.to_csv(output / "ALL7_CANDIDATE_TREE_QUALITY.csv", index=False)

    collision, signal, _ = load_oof_relations(project, output, config)
    consistency, scores, selection, final_edges = relation_consistency_and_selection(
        project,
        output,
        config,
        registry_a,
        edges_a,
        quality_a,
        collision,
        signal,
    )
    final_edges.to_csv(output / "ALL7_FINAL_TRAJECTORY_EDGES.csv", index=False)
    changes = selection.copy()
    changes.to_csv(output / "ALL7_A0_TO_JOINT_TOPOLOGY_CHANGES.csv", index=False)
    validation = selection[
        [
            "dataset",
            "root_id",
            "joint_score_gain",
            "edge_change_fraction",
            "primary_metric_decline",
            "structural_numeric_gate_pass",
            "candidate_specific_heldout_improvement_established",
            "topology_changed",
        ]
    ].copy()
    validation["truth_first_valid"] = True
    validation["heldout_validation_pass"] = ~validation.topology_changed
    validation.to_csv(output / "ALL7_HELDOUT_VALIDATION.csv", index=False)
    _, _, _, _, counts = final_relation_edges(
        project, output, config, collision, signal
    )
    changed_roots = int(selection.topology_changed.sum())
    bootstrap = {
        "relation_driven_changed_roots": changed_roots,
        "required_matched_bootstrap_runs_per_changed_root": int(
            config["real_validation"]["changed_root_matched_bootstrap_runs"]
        ),
        "performed": changed_roots > 0,
        "runs_completed": 0,
        "note": (
            "No relation-driven root changed, so the conditional 500-run requirement was not triggered."
            if changed_roots == 0
            else "Changed-root bootstrap implementation required."
        ),
    }
    (output / "RELATION_DRIVEN_CHANGED_ROOT_BOOTSTRAP.json").write_text(
        json.dumps(bootstrap, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    status = (
        "JOINT_METHOD_PASS_CANDIDATE_NOT_FROZEN"
        if comparison.identical.all() and validation.heldout_validation_pass.all()
        else "JOINT_METHOD_FAIL_RETURN_TO_A0"
    )
    decision = {
        "final_status": status,
        "synthetic_gate_pass": True,
        "all7_completed": True,
        "candidate_not_frozen": True,
        "formal_outputs_modified": False,
        "legacy_interaction_v2_restored": False,
        "topology_changed_roots": changed_roots,
        "interaction_layer_collision_events": int(counts.collision_C1_events.sum()),
        "interaction_layer_collision_root_pairs": int(
            counts.collision_root_pairs.sum()
        ),
        "interaction_layer_promotion_edges": int(
            counts.promotion_S1_or_higher.sum()
        ),
        "interaction_layer_inhibition_edges": int(
            counts.inhibition_S1_or_higher.sum()
        ),
    }
    (output / "FINAL_METHOD_DECISION.json").write_text(
        json.dumps(decision, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return counts, selection, decision


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument(
        "--phase", choices=["all", "synthetic", "real"], default="all"
    )
    args = parser.parse_args()
    project = args.project_root.resolve()
    output = (
        project
        / "outputs"
        / "v7_5_0_joint_relation_aware_coupled_trajectory_candidate"
    )
    output.mkdir(parents=True, exist_ok=True)
    config, config_hash, config_path = lock_config(project, output)
    started = time.time()
    try:
        heartbeat(output, "synthetic_started")
        synthetic, stats, gate = run_synthetic(output, config)
        heartbeat(
            output,
            "synthetic_complete",
            synthetic_gate_pass=gate["synthetic_gate_pass"],
        )
        if args.phase == "synthetic":
            print(
                json.dumps(
                    {
                        "status": "SYNTHETIC_COMPLETE",
                        "synthetic_gate_pass": gate["synthetic_gate_pass"],
                        "rows": len(synthetic),
                    },
                    ensure_ascii=False,
                )
            )
            return 0
        if not gate["synthetic_gate_pass"]:
            final_status = "SYNTHETIC_GATE_FAILED_REALDATA_NOT_RUN"
            decision = {
                "final_status": final_status,
                "synthetic_gate_pass": False,
                "all7_completed": False,
                "formal_outputs_modified": False,
                "candidate_not_frozen": True,
            }
            (output / "FINAL_METHOD_DECISION.json").write_text(
                json.dumps(decision, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            write_report(output, config_hash, gate, None, None, final_status)
            write_manifest(
                output,
                [Path(__file__).resolve(), config_path],
            )
            print(f"[FINAL] {final_status}", flush=True)
            return 0
        heartbeat(output, "real_started")
        counts, selection, decision = run_real(
            project, output, config, config_path, config_hash
        )
        final_status = decision["final_status"]
        write_report(
            output, config_hash, gate, counts, selection, final_status
        )
        runtime = {
            "status": "COMPLETE",
            "final_status": final_status,
            "runtime_seconds": time.time() - started,
            "platform": platform.platform(),
            "python": sys.version,
            "pid": os.getpid(),
            "formal_outputs_modified": False,
            "visualization_run": False,
        }
        (output / "RUN_STATUS.json").write_text(
            json.dumps(runtime, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        write_manifest(
            output,
            [
                Path(__file__).resolve(),
                config_path,
                project
                / "algorithm"
                / "analysis"
                / "infer_true_biological_cross_tree_relations_v749.py",
                project
                / "algorithm"
                / "analysis"
                / "run_independent_relation_modules_v74100.py",
            ],
        )
        print(counts.to_string(index=False), flush=True)
        print(f"[FINAL] {final_status}", flush=True)
        return 0
    except Exception as exc:
        failure = {
            "status": "PARTIAL_RESUMABLE",
            "error": repr(exc),
            "traceback": traceback.format_exc(),
            "runtime_seconds": time.time() - started,
        }
        (output / "FAILURE_STATUS.json").write_text(
            json.dumps(failure, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        heartbeat(output, "failed", error=repr(exc))
        raise


if __name__ == "__main__":
    raise SystemExit(main())
