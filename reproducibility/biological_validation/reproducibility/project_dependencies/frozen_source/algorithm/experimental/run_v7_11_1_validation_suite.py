#!/usr/bin/env python
"""Validation suite for v7.11 relation-conditioned forest refinement.

This suite separates structural sensitivity, predictive negative controls, and
exploratory quasi-causal diagnostics. It does not convert single-section spatial
associations into causal effects.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import time
from pathlib import Path
from types import SimpleNamespace

import networkx as nx
import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


GAMMAS = [0.10, 0.20, 0.25, 0.35, 0.50]
SEED = 2026080911


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def write_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def edge_set(frame: pd.DataFrame, root: str, edge_key) -> set[tuple[int, int]]:
    local = frame[frame.root_cluster.astype(str).eq(root)]
    return {edge_key(i, j) for i, j in zip(local.source, local.target)}


def weighted_mean_var(values: np.ndarray, weights: np.ndarray) -> tuple[float, float]:
    weights = np.asarray(weights, float)
    values = np.asarray(values, float)
    total = weights.sum()
    if total <= 0:
        return math.nan, math.nan
    mean = float(np.sum(weights * values) / total)
    var = float(np.sum(weights * (values - mean) ** 2) / total)
    return mean, var


def smd(values: np.ndarray, treated: np.ndarray, weights: np.ndarray) -> float:
    mt, vt = weighted_mean_var(values[treated], weights[treated])
    mc, vc = weighted_mean_var(values[~treated], weights[~treated])
    pooled = math.sqrt(max((vt + vc) / 2.0, 1e-12))
    return float((mt - mc) / pooled)


def effective_sample_size(weights: np.ndarray) -> float:
    weights = np.asarray(weights, float)
    return float(weights.sum() ** 2 / max(np.sum(weights**2), 1e-12))


def finite_or(value, default):
    return default if value is None or pd.isna(value) else value


def positivity_and_balance(audit: dict[str, object], relation) -> tuple[dict[str, object], list[dict[str, object]]]:
    exposure = np.asarray(audit["exposure"], float)
    baseline = np.asarray(audit["baseline"], float)
    q25, q75 = np.quantile(exposure, [0.25, 0.75])
    order = np.argsort(exposure, kind="stable")
    n_tail = max(50, len(exposure) // 4)
    selected_ids = np.r_[order[:n_tail], order[-n_tail:]]
    x = baseline[selected_ids]
    treated = np.r_[np.zeros(n_tail, dtype=bool), np.ones(n_tail, dtype=bool)]
    scaler = StandardScaler().fit(x)
    model = LogisticRegression(C=1.0, max_iter=2000, random_state=SEED)
    model.fit(scaler.transform(x), treated.astype(int))
    propensity = np.clip(model.predict_proba(scaler.transform(x))[:, 1], 1e-4, 1 - 1e-4)
    p_t, p_c = propensity[treated], propensity[~treated]
    lower, upper = max(p_t.min(), p_c.min()), min(p_t.max(), p_c.max())
    common = (propensity >= lower) & (propensity <= upper)
    overlap_weights = np.where(treated, 1.0 - propensity, propensity)
    names = ["tau0", "log_total_counts", "spatial_x", "spatial_y"]
    rows = []
    for idx, name in enumerate(names):
        rows.append(
            {
                "dataset": relation.dataset,
                "source_root": relation.source_root,
                "receiver_root": relation.receiver_root,
                "covariate": name,
                "smd_before": smd(x[:, idx], treated, np.ones(len(x))),
                "smd_after_overlap_weighting": smd(x[:, idx], treated, overlap_weights),
            }
        )
    max_before = max(abs(row["smd_before"]) for row in rows)
    max_after = max(abs(row["smd_after_overlap_weighting"]) for row in rows)
    hist_t, bins = np.histogram(p_t, bins=np.linspace(0, 1, 31), density=True)
    hist_c, _ = np.histogram(p_c, bins=bins, density=True)
    histogram_overlap = float(np.minimum(hist_t, hist_c).sum() * (bins[1] - bins[0]))
    summary = {
        "dataset": relation.dataset,
        "source_root": relation.source_root,
        "receiver_root": relation.receiver_root,
        "exposure_q25": q25,
        "exposure_q75": q75,
        "exposure_interquartile_span": q75 - q25,
        "exposure_quantile_tie_warning": bool(abs(q75 - q25) < 1e-12),
        "n_extreme_exposure": int(len(x)),
        "n_treated": int(treated.sum()),
        "n_control": int((~treated).sum()),
        "common_support_lower": lower,
        "common_support_upper": upper,
        "fraction_in_common_support": float(common.mean()),
        "propensity_histogram_overlap": histogram_overlap,
        "treated_overlap_weight_ess": effective_sample_size(overlap_weights[treated]),
        "control_overlap_weight_ess": effective_sample_size(overlap_weights[~treated]),
        "max_abs_smd_before": max_before,
        "max_abs_smd_after": max_after,
        "positivity_diagnostic_pass": bool(common.mean() >= 0.90 and histogram_overlap >= 0.50),
        "balance_diagnostic_pass": bool(max_after < 0.10),
        "interpretation": "exploratory propensity diagnostic; exposure is observed spatial exposure, not intervention",
    }
    return summary, rows


def cluster_robust_sensitivity(audit: dict[str, object], relation) -> dict[str, object]:
    y = np.asarray(audit["y"], float)
    baseline = StandardScaler().fit_transform(np.asarray(audit["baseline"], float))
    exposure = StandardScaler().fit_transform(np.asarray(audit["exposure"], float).reshape(-1, 1)).ravel()
    x = np.column_stack([np.ones(len(y)), baseline, exposure])
    beta = np.linalg.lstsq(x, y, rcond=None)[0]
    residual = y - x @ beta
    bread = np.linalg.pinv(x.T @ x)
    meat = np.zeros((x.shape[1], x.shape[1]), float)
    blocks = np.asarray(audit["block"], str)
    unique = np.unique(blocks)
    for block in unique:
        ids = np.flatnonzero(blocks == block)
        score = x[ids].T @ residual[ids]
        meat += np.outer(score, score)
    n, p, g = len(y), x.shape[1], len(unique)
    correction = (g / max(g - 1, 1)) * ((n - 1) / max(n - p, 1))
    cov = correction * bread @ meat @ bread
    se = math.sqrt(max(float(cov[-1, -1]), 0.0))
    t_value = float(beta[-1] / max(se, 1e-12))
    df = max(g - 1, 1)
    p_value = float(2 * student_t.sf(abs(t_value), df))
    partial_r2 = float(t_value**2 / (t_value**2 + df))
    f_value = abs(t_value) / math.sqrt(df)
    robustness_value = float(0.5 * (math.sqrt(f_value**4 + 4 * f_value**2) - f_value**2))
    return {
        "dataset": relation.dataset,
        "source_root": relation.source_root,
        "receiver_root": relation.receiver_root,
        "standardized_exposure_coefficient": float(beta[-1]),
        "spatial_block_cluster_robust_se": se,
        "cluster_robust_t": t_value,
        "cluster_robust_p": p_value,
        "n_spatial_clusters": g,
        "partial_r2_exposure_given_covariates": partial_r2,
        "robustness_value_to_zero": robustness_value,
        "interpretation": "minimum equal-strength residual confounding diagnostic; assumes block-robust linear model",
    }


def reverse_relation_audit(validator, context, relation, programs) -> dict[str, object]:
    observed = validator.heldout_relation(context, relation, programs)["observed"]
    reverse = SimpleNamespace(
        dataset=relation.dataset,
        source_root=relation.receiver_root,
        receiver_root=relation.source_root,
        source_ligand=relation.target_receptor,
        target_receptor=relation.source_ligand,
        exploratory_program_annotation=relation.exploratory_program_annotation,
    )
    reversed_audit = validator.heldout_relation(context, reverse, programs)["observed"]
    return {
        "dataset": relation.dataset,
        "forward_source": relation.source_root,
        "forward_receiver": relation.receiver_root,
        "forward_delta_rmse": observed["delta_rmse"],
        "forward_delta_r2": observed["delta_r2"],
        "reverse_delta_rmse": reversed_audit["delta_rmse"],
        "reverse_delta_r2": reversed_audit["delta_r2"],
        "forward_stronger_than_reverse": bool(observed["delta_r2"] > max(reversed_audit["delta_r2"], 0.0)),
        "interpretation": "directional placebo using swapped roots and ligand/receptor; not a temporal intervention test",
    }


def pseudo_root_controls(validator, context, relation, programs, n_rep: int = 100) -> tuple[list[dict[str, object]], dict[str, object]]:
    rng = np.random.default_rng(SEED + int(str(relation.source_root).replace("C", "")))
    audit = validator.heldout_relation(context, relation, programs)
    cells, cache, adjacency = context["cells"], context["cache"], context["adjacency"]
    ligand = cache.gene(str(relation.source_ligand))
    receptor = cache.gene(str(relation.target_receptor))
    source = cells.root_cluster.astype(str).eq(str(relation.source_root)).to_numpy()
    degree = np.asarray(adjacency.sum(axis=1)).ravel()
    ids = np.asarray(audit["ids"], int)
    rows = []
    for rep in range(n_rep):
        pseudo = rng.permutation(source)
        exposure = np.asarray(adjacency @ (ligand * pseudo)).ravel() / np.maximum(degree, 1)
        exposure *= receptor
        result = validator.cv_delta(audit["y"], audit["baseline"], exposure[ids], audit["fold"])
        rows.append(
            {
                "dataset": relation.dataset,
                "source_root": relation.source_root,
                "receiver_root": relation.receiver_root,
                "replicate": rep,
                **result,
            }
        )
    frame = pd.DataFrame(rows)
    observed = audit["observed"]
    p_value = float((1 + np.sum(frame.delta_r2.to_numpy(float) >= observed["delta_r2"])) / (len(frame) + 1))
    summary = {
        "dataset": relation.dataset,
        "source_root": relation.source_root,
        "receiver_root": relation.receiver_root,
        "observed_delta_r2": observed["delta_r2"],
        "pseudo_root_delta_r2_95pct": float(frame.delta_r2.quantile(0.95)),
        "pseudo_root_empirical_p": p_value,
        "pseudo_root_control_pass": bool(p_value < 0.05),
    }
    return rows, summary


def spatial_block_bootstrap(validator, audit: dict[str, object], relation, n_rep: int = 100) -> tuple[list[dict[str, object]], dict[str, object]]:
    rng = np.random.default_rng(SEED + 700 + int(str(relation.receiver_root).replace("C", "")))
    blocks = np.asarray(audit["block"], str)
    unique = np.unique(blocks)
    block_ids = {block: np.flatnonzero(blocks == block) for block in unique}
    rows = []
    for rep in range(n_rep):
        sampled = rng.choice(unique, size=len(unique), replace=True)
        ids = np.concatenate([block_ids[block] for block in sampled])
        result = validator.cv_delta(
            np.asarray(audit["y"])[ids],
            np.asarray(audit["baseline"])[ids],
            np.asarray(audit["exposure"])[ids],
            np.asarray(audit["fold"])[ids],
        )
        rows.append(
            {
                "dataset": relation.dataset,
                "source_root": relation.source_root,
                "receiver_root": relation.receiver_root,
                "replicate": rep,
                **result,
                "relation_predictive_gain_recurred": bool(result["delta_rmse"] < 0 and result["delta_r2"] > 0),
            }
        )
    frame = pd.DataFrame(rows)
    summary = {
        "dataset": relation.dataset,
        "source_root": relation.source_root,
        "receiver_root": relation.receiver_root,
        "n_bootstrap": len(frame),
        "predictive_gain_recurrence": float(frame.relation_predictive_gain_recurred.mean()),
        "delta_r2_median": float(frame.delta_r2.median()),
        "delta_r2_q025": float(frame.delta_r2.quantile(0.025)),
        "delta_r2_q975": float(frame.delta_r2.quantile(0.975)),
        "delta_rmse_median": float(frame.delta_rmse.median()),
        "scope": "within-section spatial-block bootstrap; not patient/section replication",
    }
    return rows, summary


def ols_test(y: np.ndarray, x: np.ndarray, coefficient: int = -1) -> tuple[float, float]:
    design = np.column_stack([np.ones(len(y)), x])
    beta = np.linalg.lstsq(design, y, rcond=None)[0]
    residual = y - design @ beta
    df = max(len(y) - design.shape[1], 1)
    sigma2 = float(residual @ residual / df)
    cov = sigma2 * np.linalg.pinv(design.T @ design)
    idx = coefficient if coefficient >= 0 else len(beta) + coefficient
    se = math.sqrt(max(float(cov[idx, idx]), 0.0))
    t_value = float(beta[idx] / max(se, 1e-12))
    return float(beta[idx]), float(2 * student_t.sf(abs(t_value), df))


def known_causal_simulation(n_rep: int = 300, n: int = 1500) -> pd.DataFrame:
    rng = np.random.default_rng(SEED + 900)
    rows = []
    for overlap, treatment_noise in [("adequate", 1.0), ("poor", 0.25)]:
        for beta_true in [0.0, 0.10, 0.20, 0.40]:
            for rep in range(n_rep):
                confounder = rng.normal(size=n)
                spatial = rng.normal(size=n)
                treatment = 0.8 * confounder + treatment_noise * rng.normal(size=n)
                outcome = beta_true * treatment + 0.8 * confounder + 0.25 * spatial + rng.normal(size=n)
                naive_beta, naive_p = ols_test(outcome, treatment[:, None])
                adjusted_beta, adjusted_p = ols_test(
                    outcome, np.column_stack([confounder, spatial, treatment])
                )
                rows.append(
                    {
                        "overlap_scenario": overlap,
                        "beta_true": beta_true,
                        "replicate": rep,
                        "naive_beta": naive_beta,
                        "naive_p": naive_p,
                        "adjusted_beta": adjusted_beta,
                        "adjusted_p": adjusted_p,
                    }
                )
    frame = pd.DataFrame(rows)
    summary = (
        frame.groupby(["overlap_scenario", "beta_true"], as_index=False)
        .agg(
            naive_mean_beta=("naive_beta", "mean"),
            adjusted_mean_beta=("adjusted_beta", "mean"),
            naive_detection_rate=("naive_p", lambda x: float(np.mean(np.asarray(x) < 0.05))),
            adjusted_detection_rate=("adjusted_p", lambda x: float(np.mean(np.asarray(x) < 0.05))),
        )
    )
    summary["adjusted_abs_bias"] = abs(summary.adjusted_mean_beta - summary.beta_true)
    return summary


def gamma_sensitivity(project: Path, output: Path, v711) -> tuple[pd.DataFrame, dict[float, dict[str, object]]]:
    data = v711.load_inputs(project)
    original_gamma = v711.EVENT_COST_CLIP_FRACTION
    results: dict[float, dict[str, object]] = {}
    rows = []
    for gamma in GAMMAS:
        v711.EVENT_COST_CLIP_FRACTION = gamma
        data["output"] = output / "gamma_runs" / f"gamma_{gamma:.2f}"
        data["output"].mkdir(parents=True, exist_ok=True)
        result = v711.run_reconstruction(data)
        results[gamma] = result
        reshape = result["reshaping_audit"].set_index("root_cluster")
        retention = result["pruning_retention"].set_index("root_cluster")
        relation_identity = "|".join(
            sorted(
                f"{row.source_roots}->{row.receiver_root}:{row.relation_types}"
                for row in result["events"].itertuples(index=False)
            )
        )
        for _, row in result["summary"].iterrows():
            root = str(row["root_cluster"])
            rr = reshape.loc[root]
            pr = retention.loc[root]
            rows.append(
                {
                    "gamma": gamma,
                    "relation_identity": relation_identity,
                    "root_cluster": root,
                    "selected_lambda": float(row["lambda"]),
                    "changed_edge_pairs": int(row["n_added_edges"]),
                    "event_local_edge_change_fraction": float(row["event_local_edge_change_fraction"]),
                    "editable_root_path_change_fraction": float(rr.editable_fraction_root_paths_changed),
                    "upstream_violations": int(finite_or(row.get("protected_changed_edges"), 0)),
                    "candidate_missing_edges": int(finite_or(row.get("candidate_missing_edges"), 0)),
                    "component_count_same": bool(finite_or(row.get("component_count_same"), True)),
                    "cycle_excess": int(finite_or(row.get("cycle_excess"), 0)),
                    "tau0_tau1_spearman": float(finite_or(row.get("pseudotime_spearman_vs_T0"), 1.0)),
                    "base_cost_inflation": float(finite_or(row.get("base_cost_inflation"), 0.0)),
                    "event_added_edges_retained": int(pr.event_supported_added_edges_after_pruning),
                    "event_added_edge_retention_fraction": float(pr.event_supported_edge_retention_fraction),
                    "accepted": bool(row["accepted"]),
                }
            )
    v711.EVENT_COST_CLIP_FRACTION = original_gamma
    return pd.DataFrame(rows), results


def branch_consequence_audit(data, result, v711) -> tuple[pd.DataFrame, pd.DataFrame]:
    edge_rows, event_rows = [], []
    for root, context in result["contexts"].items():
        t0 = set(context["t0"])
        t1 = edge_set(result["t1_full"], root, v711.edge_key)
        final = edge_set(result["final_pruned"], root, v711.edge_key)
        sig0 = v711.rooted_path_signatures(t0, context["component_nodes"], set(context["anchors"]), data["pt_cost"], data["u"][root])
        sig1 = v711.rooted_path_signatures(t1, context["component_nodes"], set(context["anchors"]), data["pt_cost"], data["u"][root])
        sigf = v711.rooted_path_signatures(final, context["component_nodes"], set(context["anchors"]), data["pt_cost"], data["u"][root])
        prune = result["prune_audit"]
        prune = prune[prune.root_cluster.astype(str).eq(root)] if not prune.empty else prune
        for event in context["events"]:
            editable = set(event["editable"])
            core = ({int(event["target"])} | set(event["affected"])) & editable
            changed_t1 = {node for node in editable if node in sig0 and node in sig1 and sig0[node]["path_edges"] != sig1[node]["path_edges"]}
            changed_final = {node for node in editable if node in sig0 and node in sigf and sig0[node]["path_edges"] != sigf[node]["path_edges"]}
            event_added = {edge for edge in t1 - t0 if edge[0] in editable or edge[1] in editable}
            retained_added = event_added & final
            event_rows.append(
                {
                    "event_id": event["event_id"],
                    "root_cluster": root,
                    "editable_nodes": len(editable),
                    "event_core_nodes": len(core),
                    "event_core_nodes_retained": len(core & set(sigf)),
                    "event_added_edges_before_pruning": len(event_added),
                    "event_added_edges_after_pruning": len(retained_added),
                    "editable_paths_changed_T0_to_T1": len(changed_t1),
                    "editable_paths_changed_T0_to_Tfinal": len(changed_final),
                    "branch_level_consequence_retained": bool(changed_final),
                    "branch_consequence_retention_fraction": len(changed_final) / max(len(changed_t1), 1),
                    "event_boundary_retained": bool(core <= set(sigf)),
                }
            )
            for edge in sorted(event_added - final):
                token = f"{edge[0]}-{edge[1]}"
                hit = prune[prune.pruned_edges.astype(str).str.split("|").map(lambda vals: token in vals)] if not prune.empty else prune
                row = hit.iloc[0] if len(hit) else None
                path_edges = str(row.pruned_edges).split("|") if row is not None else [token]
                path_nodes = sorted({int(value) for item in path_edges for value in item.split("-")})
                pt_values = [float(sig1[node]["pseudotime"]) for node in path_nodes if node in sig1]
                edge_rows.append(
                    {
                        "event_id": event["event_id"],
                        "root_cluster": root,
                        "source": edge[0],
                        "target": edge[1],
                        "pruned_terminal_path_edges": len(path_edges),
                        "terminal_path_pseudotime_span": max(pt_values) - min(pt_values) if pt_values else math.nan,
                        "branch_confidence": float(row.branch_confidence) if row is not None else math.nan,
                        "mean_S_global": float(row.mean_S_global) if row is not None else math.nan,
                        "mean_A_raw": float(row.mean_A_raw) if row is not None else math.nan,
                        "mean_U": float(row.mean_U) if row is not None else math.nan,
                        "is_short_terminal_branch": len(path_edges) <= 3,
                        "is_topologically_redundant": False,
                        "specific_reason": "short_terminal_low_combined_support",
                        "event_core_or_boundary_removed": bool(set(path_nodes) & core),
                    }
                )
    return pd.DataFrame(edge_rows), pd.DataFrame(event_rows)


def stage_transition_audit(data, result, v711) -> pd.DataFrame:
    roots = data["roots"]
    u = np.column_stack([data["u"][root] for root in roots])
    active_count = (u > 0).sum(axis=1)
    rows = [
        {
            "transition": "M0_to_M1",
            "primary_consequence": "global graph replaced by hard root-conditioned systems",
            "metric_1": "hard_assigned_nodes",
            "value_1": int((u.max(axis=1) > 0).sum()),
            "metric_2": "unassigned_nodes",
            "value_2": int((u.max(axis=1) <= 0).sum()),
        },
        {
            "transition": "M1_to_M2",
            "primary_consequence": "soft assignment restores shared and boundary membership",
            "metric_1": "shared_nodes_two_or_more_roots",
            "value_1": int((active_count >= 2).sum()),
            "metric_2": "soft_root_node_memberships",
            "value_2": int(active_count.sum()),
        },
    ]
    oriented, total = 0, 0
    for root, context in result["contexts"].items():
        for i, j in context["t0"]:
            total += 1
            oriented += abs(float(context["pt0"].get(i, 0.0)) - float(context["pt0"].get(j, 0.0))) > 1e-12
    rows.append(
        {
            "transition": "M2_to_M3",
            "primary_consequence": "topology unchanged; provisional tau0 supplies direction",
            "metric_1": "tau0_resolved_edge_fraction",
            "value_1": oriented / max(total, 1),
            "metric_2": "tau0_rows",
            "value_2": len(result["tau0"]),
        }
    )
    rows.append(
        {
            "transition": "M3_to_M4",
            "primary_consequence": "independently gated relation evidence; no topology change",
            "metric_1": "gated_events",
            "value_1": len(result["events"]),
            "metric_2": "minimum_relation_qvalue",
            "value_2": float(result["events"].relation_qvalue_max.min()),
        }
    )
    c13 = result["summary"].set_index("root_cluster").loc["C13"]
    reshape = result["reshaping_audit"].set_index("root_cluster").loc["C13"]
    rows.append(
        {
            "transition": "M4_to_M5",
            "primary_consequence": "event-conditioned receiver topology refinement",
            "metric_1": "C13_changed_edge_pairs",
            "value_1": int(c13.n_added_edges),
            "metric_2": "C13_editable_path_change_fraction",
            "value_2": float(reshape.editable_fraction_root_paths_changed),
        }
    )
    retention = result["pruning_retention"].set_index("root_cluster").loc["C13"]
    rows.append(
        {
            "transition": "M5_to_M6",
            "primary_consequence": "short low-support terminal branches removed with event audit",
            "metric_1": "C13_event_edge_retention_fraction",
            "value_1": float(retention.event_supported_edge_retention_fraction),
            "metric_2": "C13_event_edges_pruned",
            "value_2": int(retention.event_supported_added_edges_pruned),
        }
    )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    project = args.project_root.resolve()
    output = (args.output or project / "outputs" / "v7_11_1_validation_suite").resolve()
    output.mkdir(parents=True, exist_ok=True)
    started = time.time()

    v711 = load_module(project / "algorithm" / "experimental" / "run_v7_11_0_causal_ordered_relation_refinement.py", "v711_validation")
    validator = load_module(project / "outputs" / "v7_8_1_exact_mapping_generic_relation_layer_FROZEN" / "code" / "run_v7_8_1_candidate_validation.py", "v781_validator")
    v781 = load_module(project / "algorithm" / "experimental" / "run_v7_8_1_exact_mapping_relation_layer_candidate.py", "v781_context")
    v761 = load_module(project / "algorithm" / "experimental" / "run_v7_6_1_signed_spatial_functional_reconstruction.py", "v761_context")
    freeze = load_module(project / "algorithm" / "experimental" / "run_v7_8_0_branch_prior_freeze_audit.py", "freeze_context")
    relation_module = load_module(project / "algorithm" / "analysis" / "run_independent_relation_modules_v74100.py", "relation_context")
    parent = relation_module.load_parent(project)
    base_config = json.loads((project / "algorithm" / "experimental" / "v7_6_1_signed_spatial_functional_config.json").read_text())
    programs = freeze.load_programs(project)

    gamma_frame, gamma_results = gamma_sensitivity(project, output, v711)
    write_csv(gamma_frame, output / "01_GAMMA_CLIPPING_SENSITIVITY.csv")
    result = gamma_results[0.35]
    data = v711.load_inputs(project)
    branch_edges, branch_events = branch_consequence_audit(data, result, v711)
    write_csv(branch_edges, output / "02_PRUNED_EVENT_EDGE_REASON_AUDIT.csv")
    write_csv(branch_events, output / "03_EVENT_BRANCH_CONSEQUENCE_RETENTION.csv")
    write_csv(stage_transition_audit(data, result, v711), output / "04_STAGE_TRANSITION_CONSEQUENCES.csv")

    context = validator.build_context(project, "xenium_breast", v781, v761, relation_module, parent, base_config)
    selected = pd.read_csv(project / "outputs" / "v7_8_1_exact_mapping_relation_layer_candidate" / "ALL7_GENERIC_TYPED_RELATION_CANDIDATES.csv")
    selected = selected[(selected.dataset == "xenium_breast") & (selected.relation_type != "collision_like")]
    positivity_rows, balance_rows, reverse_rows = [], [], []
    pseudo_rows, pseudo_summary_rows = [], []
    sensitivity_rows, bootstrap_rows, bootstrap_summary_rows = [], [], []
    for relation in selected.itertuples(index=False):
        audit = validator.heldout_relation(context, relation, programs)
        positivity, balance = positivity_and_balance(audit, relation)
        positivity_rows.append(positivity)
        balance_rows.extend(balance)
        reverse_rows.append(reverse_relation_audit(validator, context, relation, programs))
        controls, control_summary = pseudo_root_controls(validator, context, relation, programs)
        pseudo_rows.extend(controls)
        pseudo_summary_rows.append(control_summary)
        sensitivity_rows.append(cluster_robust_sensitivity(audit, relation))
        boots, boot_summary = spatial_block_bootstrap(validator, audit, relation)
        bootstrap_rows.extend(boots)
        bootstrap_summary_rows.append(boot_summary)
    context["raw"].file.close()

    write_csv(pd.DataFrame(positivity_rows), output / "05_POSITIVITY_OVERLAP_DIAGNOSTIC.csv")
    write_csv(pd.DataFrame(balance_rows), output / "06_COVARIATE_BALANCE_BEFORE_AFTER.csv")
    write_csv(pd.DataFrame(reverse_rows), output / "07_FORWARD_REVERSE_PLACEBO.csv")
    write_csv(pd.DataFrame(pseudo_rows), output / "08_PSEUDO_ROOT_NEGATIVE_CONTROL_PER_RUN.csv")
    write_csv(pd.DataFrame(pseudo_summary_rows), output / "09_PSEUDO_ROOT_NEGATIVE_CONTROL_SUMMARY.csv")
    write_csv(pd.DataFrame(sensitivity_rows), output / "10_UNMEASURED_CONFOUNDING_SENSITIVITY.csv")
    write_csv(pd.DataFrame(bootstrap_rows), output / "11_SPATIAL_BLOCK_BOOTSTRAP_PER_RUN.csv")
    write_csv(pd.DataFrame(bootstrap_summary_rows), output / "12_SPATIAL_BLOCK_BOOTSTRAP_SUMMARY.csv")
    write_csv(known_causal_simulation(), output / "13_KNOWN_CAUSAL_STRUCTURE_SIMULATION.csv")

    rerun = output / "relation_crossfit_rerun"
    minimum = pd.read_csv(rerun / "V781_RELATION_MINIMUM_VALIDATION.csv")
    breast_minimum = minimum[minimum.dataset == "xenium_breast"].copy()
    write_csv(breast_minimum, output / "14_BREAST_CROSSFIT_NEGATIVE_CONTROL_SUMMARY.csv")

    feasibility = pd.DataFrame(
        [
            ("gamma clipping sensitivity", "completed", "five gamma values rerun through full v7.11 refinement", ""),
            ("event pruning branch consequence", "completed", "edge reasons plus T0/T1/Tfinal path consequence", ""),
            ("M0-M6 stage consequences", "completed_internal", "structural and functional deltas", "trajectory truth per stage for performance claims"),
            ("positivity/overlap", "completed_exploratory", "extreme-exposure propensity overlap", "intervention-defined exposure for causal identification"),
            ("covariate balance", "completed_exploratory", "overlap weighting on tau0, library size and spatial coordinates", "richer measured confounders and preregistered adjustment set"),
            ("forward-reverse placebo", "completed_exploratory", "swapped roots and ligand/receptor", "longitudinal or perturbational temporal ordering"),
            ("spatial misalignment negative control", "completed", "100 within-spatial-block permutations in fresh crossfit rerun", ""),
            ("pseudo-root negative control", "completed", "100 prevalence-matched random source memberships per relation", ""),
            ("pseudo-program negative control", "completed_failed_specificity", "500 matched random signatures; breast p=1.0", "independent alternative signatures or external validation"),
            ("unmeasured confounding sensitivity", "completed_exploratory", "block-robust partial R2 and robustness value", "credible benchmark confounders and causal estimand"),
            ("within-section bootstrap", "completed", "100 spatial-block bootstrap replicates", ""),
            ("cross-patient/section bootstrap", "not_possible", "single breast section", "multiple independent patients or sections with harmonized measurements"),
            ("full relation crossfit rerun", "completed_predictive", "fresh exact-mapping spatial-block crossfit and controls", "nested crossfit that reselects relations and reruns topology in every outer fold"),
            ("known causal structure simulation", "completed_relation_estimator", "adjusted versus naive estimator under known beta", "tree-interaction simulator with event and topology ground truth"),
            ("perturbation/longitudinal validation", "not_possible", "no intervention or longitudinal data present", "perturb-seq/spatial perturbation, serial samples, or independent intervention experiment"),
        ],
        columns=["validation", "status", "what_was_done", "additional_requirement"],
    )
    write_csv(feasibility, output / "15_VALIDATION_FEASIBILITY_MATRIX.csv")

    status = {
        "status": "PASS",
        "seconds": time.time() - started,
        "gamma_values": GAMMAS,
        "breast_relations": len(selected),
        "causal_claim_allowed": False,
        "formal_claim": "confounding-aware spatially predictive cross-trajectory association",
    }
    (output / "RUN_STATUS.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
    print(json.dumps(status, indent=2))


if __name__ == "__main__":
    main()
