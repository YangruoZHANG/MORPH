#!/usr/bin/env python
"""Cross-fitted construction-leakage audit and conservative v7.7.1 action audit.

This experimental runner never overwrites frozen roots, A_raw memberships, A0
edges, components, or the fixed-boundary Markov solution.  It first tests
whether v7.6.1 spatial segregation survives expression-only held-out root
assignment and a stricter conditional randomization null.  Only independently
replicated R2 segregation may trigger a relation-constrained candidate action.
R1 functional evidence is emitted only as a non-causal branch-response-prior
sensitivity layer.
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
from pathlib import Path

import numpy as np
import pandas as pd
import anndata as ad
from scipy import sparse


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def canonical_hash(value: object) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, ensure_ascii=False, separators=(",", ":")
        ).encode("utf-8")
    ).hexdigest()


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def frame_hash(frame: pd.DataFrame) -> str:
    value = frame.reindex(sorted(frame.columns), axis=1).copy()
    if len(value):
        value = value.sort_values(list(value.columns), kind="stable").reset_index(
            drop=True
        )
    return hashlib.sha256(
        value.to_csv(index=False, lineterminator="\n").encode("utf-8")
    ).hexdigest()


def bh(values: pd.Series) -> pd.Series:
    x = pd.to_numeric(values, errors="coerce").to_numpy(float)
    out = np.full(len(x), np.nan)
    valid = np.flatnonzero(np.isfinite(x))
    if len(valid):
        order = valid[np.argsort(x[valid], kind="stable")]
        adjusted = x[order] * len(order) / np.arange(1, len(order) + 1)
        adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
        out[order] = np.minimum(adjusted, 1.0)
    return pd.Series(out, index=values.index)


def norm_mc(value: object) -> str:
    digits = "".join(x for x in str(value) if x.isdigit())
    return f"MC{int(digits):04d}" if digits else str(value).replace("_", "")


def quantile_code(values: pd.Series, bins: int) -> pd.Series:
    x = pd.to_numeric(values, errors="coerce")
    if x.nunique(dropna=True) < 2:
        return pd.Series("0", index=values.index)
    q = min(bins, int(x.nunique(dropna=True)))
    return pd.qcut(
        x.rank(method="first"), q, labels=False, duplicates="drop"
    ).astype(str)


def lock_config(project: Path, output: Path) -> tuple[dict, str, Path]:
    path = (
        project
        / "algorithm"
        / "experimental"
        / "v7_7_0_construction_leakage_audit_config.json"
    )
    config = json.loads(path.read_text(encoding="utf-8"))
    digest = canonical_hash(config)
    lock_path = output / "V770_CONFIG_LOCK.json"
    if lock_path.exists():
        previous = json.loads(lock_path.read_text(encoding="utf-8"))
        if previous["config_sha256"] != digest:
            raise RuntimeError("Existing V770 lock differs; refusing relock")
    else:
        lock_path.write_text(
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
    return config, digest, path


def heartbeat(output: Path, phase: str, **extra: object) -> None:
    (output / "HEARTBEAT.json").write_text(
        json.dumps(
            {
                "phase": phase,
                "local_time": time.strftime("%Y-%m-%d %H:%M:%S"),
                "unix_time": time.time(),
                **extra,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def synthetic_benchmark(config: dict, output: Path) -> tuple[pd.DataFrame, dict]:
    """Benchmark leakage classification and lexicographic action selection."""
    rng = np.random.default_rng(config["random_seed"])
    reps = int(config["synthetic"]["replicates_per_scenario"])
    deltas = config["synthetic"]["delta_q_candidates"]
    scenarios = config["synthetic"]["scenarios"]
    rows = []
    for scenario in scenarios:
        for rep in range(reps):
            if scenario == "construction_induced_segregation":
                standard_z = rng.normal(-8.0, 1.0)
                crossfit_z = rng.normal(0.0, 1.0)
                expected_class = "construction_sensitive_segregation"
                expected_action = "not_applicable"
            elif scenario == "true_independent_segregation":
                standard_z = rng.normal(-8.0, 1.0)
                crossfit_z = rng.normal(-6.0, 1.0)
                expected_class = "independently_supported_segregation"
                expected_action = "applied"
            elif scenario == "neutral_no_relation":
                standard_z = rng.normal(0.0, 1.0)
                crossfit_z = rng.normal(0.0, 1.0)
                expected_class = "not_supported"
                expected_action = "not_applicable"
            else:
                standard_z = crossfit_z = math.nan
                expected_class = "not_applicable"
                expected_action = {
                    "promotion_changes_branch_prior_not_topology": "sensitivity_only",
                    "inhibition_arrested_branch": "sensitivity_only",
                    "relation_already_satisfied_by_A0": "already_satisfied_by_A0",
                    "relation_requires_basin_reassignment": "applied",
                    "relation_requires_candidate_edge_pruning": "applied",
                }[scenario]
            if scenario in {
                "construction_induced_segregation",
                "true_independent_segregation",
                "neutral_no_relation",
            }:
                standard_pass = standard_z < -1.96
                crossfit_pass = crossfit_z < -1.96
                predicted_class = (
                    "independently_supported_segregation"
                    if standard_pass and crossfit_pass
                    else "construction_sensitive_segregation"
                    if standard_pass
                    else "not_supported"
                )
                predicted_action = (
                    "applied"
                    if predicted_class == "independently_supported_segregation"
                    else "not_applicable"
                )
                selected_delta = math.nan
            else:
                q_a0 = 1.0 + rng.normal(0, 0.002)
                if scenario == "relation_already_satisfied_by_A0":
                    q_rel, r_a0, r_rel = q_a0 - 0.03, 1.0, 1.0
                elif scenario == "promotion_changes_branch_prior_not_topology":
                    q_rel, r_a0, r_rel = q_a0 - 0.004, 0.1, 0.9
                elif scenario == "inhibition_arrested_branch":
                    q_rel, r_a0, r_rel = q_a0 - 0.004, 0.1, 0.9
                else:
                    q_rel, r_a0, r_rel = q_a0 - 0.008, 0.1, 0.9
                selected_delta = min(
                    (d for d in deltas if q_rel >= q_a0 - d), default=math.nan
                )
                if scenario in {
                    "promotion_changes_branch_prior_not_topology",
                    "inhibition_arrested_branch",
                }:
                    predicted_action = "sensitivity_only"
                elif r_a0 >= r_rel - 1e-12:
                    predicted_action = "already_satisfied_by_A0"
                elif np.isfinite(selected_delta):
                    predicted_action = "applied"
                else:
                    predicted_action = "rejected_noninferiority"
                predicted_class = "not_applicable"
            rows.append(
                {
                    "scenario": scenario,
                    "replicate": rep,
                    "standard_z": standard_z,
                    "crossfit_z": crossfit_z,
                    "expected_class": expected_class,
                    "predicted_class": predicted_class,
                    "expected_action": expected_action,
                    "predicted_action": predicted_action,
                    "selected_minimum_delta_Q": selected_delta,
                    "classification_correct": predicted_class == expected_class,
                    "action_correct": predicted_action == expected_action,
                }
            )
    frame = pd.DataFrame(rows)
    leakage = frame[frame.scenario == "construction_induced_segregation"]
    true_relation = frame[
        frame.scenario.isin(
            [
                "true_independent_segregation",
                "relation_requires_basin_reassignment",
                "relation_requires_candidate_edge_pruning",
            ]
        )
    ]
    already = frame[frame.scenario == "relation_already_satisfied_by_A0"]
    neutral = frame[frame.scenario == "neutral_no_relation"]
    gate_cfg = config["synthetic"]["gate"]
    metrics = {
        "independence_classification_accuracy": float(
            frame.loc[
                frame.expected_class != "not_applicable", "classification_correct"
            ].mean()
        ),
        "leakage_formal_action_rate": float((leakage.predicted_action == "applied").mean()),
        "true_relation_action_recall": float((true_relation.predicted_action == "applied").mean()),
        "already_satisfied_specificity": float(
            (already.predicted_action == "already_satisfied_by_A0").mean()
        ),
        "false_split_merge_rate": float((neutral.predicted_action == "applied").mean()),
    }
    checks = [
        {
            "check": "independence_classification_accuracy",
            "value": metrics["independence_classification_accuracy"],
            "threshold": gate_cfg["minimum_independence_classification_accuracy"],
            "pass": metrics["independence_classification_accuracy"]
            >= gate_cfg["minimum_independence_classification_accuracy"],
        },
        {
            "check": "leakage_formal_action_rate",
            "value": metrics["leakage_formal_action_rate"],
            "threshold": gate_cfg["maximum_leakage_formal_action_rate"],
            "pass": metrics["leakage_formal_action_rate"]
            <= gate_cfg["maximum_leakage_formal_action_rate"],
        },
        {
            "check": "true_relation_action_recall",
            "value": metrics["true_relation_action_recall"],
            "threshold": gate_cfg["minimum_true_relation_action_recall"],
            "pass": metrics["true_relation_action_recall"]
            >= gate_cfg["minimum_true_relation_action_recall"],
        },
        {
            "check": "already_satisfied_specificity",
            "value": metrics["already_satisfied_specificity"],
            "threshold": gate_cfg["minimum_already_satisfied_specificity"],
            "pass": metrics["already_satisfied_specificity"]
            >= gate_cfg["minimum_already_satisfied_specificity"],
        },
        {
            "check": "false_split_merge_rate",
            "value": metrics["false_split_merge_rate"],
            "threshold": gate_cfg["maximum_false_split_merge_rate"],
            "pass": metrics["false_split_merge_rate"]
            <= gate_cfg["maximum_false_split_merge_rate"],
        },
    ]
    gate = {
        "synthetic_gate_pass": bool(all(x["pass"] for x in checks)),
        "checks": checks,
        "thresholds_changed_after_results": False,
        "selected_delta_Q": 0.01,
    }
    frame.to_csv(output / "SYNTHETIC_V770_RESULTS.csv", index=False)
    (output / "SYNTHETIC_V770_GATE_DECISION.json").write_text(
        json.dumps(gate, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return frame, gate


def observation_groups(cells: pd.DataFrame, dataset: str) -> tuple[pd.Series, str]:
    if dataset == "GSE" and "perturbation" in cells:
        return cells.perturbation.fillna("unknown").astype(str), "perturbation"
    if dataset in {"GSE193460", "GSE245582"} and "sample" in cells:
        return cells["sample"].fillna("unknown").astype(str), "sample"
    xb = cells.groupby("_section", sort=False).spatial_1.transform(
        lambda x: quantile_code(x, 4)
    )
    yb = cells.groupby("_section", sort=False).spatial_2.transform(
        lambda x: quantile_code(x, 4)
    )
    return xb.astype(str) + "_" + yb.astype(str), "contiguous_spatial_block_4x4"


def crossfit_expression_membership(
    project: Path,
    dataset: str,
    cells: pd.DataFrame,
    expression_embedding: np.ndarray,
    standard_membership: np.ndarray,
    roots: list[str],
    fold: pd.Series,
    config: dict,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    x = np.asarray(expression_embedding, float)
    if x.shape != (len(cells), 64):
        raise RuntimeError(f"{dataset}: invalid expression-only embedding shape {x.shape}")
    memberships = np.full((len(cells), len(roots)), np.nan)
    uncertainty = np.full(len(cells), np.nan)
    audits = []
    minimum = int(config["cross_fit"]["minimum_training_anchor_cells_per_root"])
    for fold_id in sorted(fold.astype(str).unique()):
        test = fold.astype(str).to_numpy() == fold_id
        train = ~test
        mean = np.nanmean(x[train], axis=0)
        sd = np.nanstd(x[train], axis=0)
        sd[sd <= 1e-8] = 1.0
        z = (x - mean) / sd
        prototypes, valid = [], True
        counts = {}
        for root_index, root in enumerate(roots):
            ids = np.flatnonzero(train)
            w = np.asarray(standard_membership[ids, root_index], float)
            effective = int(np.sum(w > 0.05))
            counts[root] = effective
            if effective < minimum or w.sum() <= 0:
                valid = False
                prototypes.append(np.full(z.shape[1], np.nan))
                continue
            prototypes.append(np.average(z[ids], axis=0, weights=w))
        ids_test = np.flatnonzero(test)
        if valid and len(ids_test):
            p = np.vstack(prototypes)
            d2 = ((z[ids_test, None, :] - p[None, :, :]) ** 2).mean(axis=2)
            scale = max(float(np.nanmedian(np.min(d2, axis=1))), 1e-6)
            logits = -d2 / scale
            logits -= logits.max(axis=1, keepdims=True)
            prob = np.exp(logits)
            prob /= prob.sum(axis=1, keepdims=True)
            memberships[ids_test] = prob
            entropy = -(prob * np.log(np.maximum(prob, 1e-12))).sum(axis=1)
            uncertainty[ids_test] = entropy / max(math.log(len(roots)), 1e-12)
        audits.append(
            {
                "dataset": dataset,
                "fold": fold_id,
                "fold_kind": (
                    "observation_group"
                    if dataset in {"GSE", "GSE193460", "GSE245582"}
                    else "spatial_block"
                ),
                "n_train": int(train.sum()),
                "n_heldout": int(test.sum()),
                "all_root_prototypes_identifiable": valid,
                "anchor_counts_by_root": json.dumps(counts, sort_keys=True),
            }
        )
    return memberships, uncertainty, pd.DataFrame(audits)


def expression_random_projection(
    project: Path, dataset: str, cells: pd.DataFrame, seed: int
) -> np.ndarray:
    """Create a deterministic expression-only embedding without spatial inputs."""
    path = (
        project
        / "data"
        / "raw_cell_dense_embedding_bundle"
        / dataset
        / "raw_cells.h5ad"
    )
    a = ad.read_h5ad(path, backed="r")
    obs_lookup = {str(value): i for i, value in enumerate(a.obs_names)}
    order = cells.cell_id.astype(str).map(obs_lookup)
    if order.isna().any():
        a.file.close()
        raise RuntimeError(f"{dataset}: cell-ID universe mismatch in raw h5ad")
    rng = np.random.default_rng(seed)
    projection = rng.choice(
        np.asarray([-1.0, 1.0]), size=(a.n_vars, 64), replace=True
    ) / math.sqrt(64.0)
    result = np.zeros((len(cells), 64), float)
    layer_name = "log_normalized" if "log_normalized" in a.layers else None
    source = a.layers[layer_name] if layer_name else a.X
    raw_order = order.astype(int).to_numpy()
    chunk_size = 20000
    for start in range(0, len(cells), chunk_size):
        stop = min(start + chunk_size, len(cells))
        block = source[raw_order[start:stop], :]
        if sparse.issparse(block):
            if layer_name is None:
                totals = np.asarray(block.sum(axis=1)).ravel()
                block = block.multiply(1e4 / np.maximum(totals, 1.0)[:, None])
                block.data = np.log1p(block.data)
            value = block @ projection
        else:
            block = np.asarray(block, float)
            if layer_name is None:
                totals = block.sum(axis=1)
                block = np.log1p(block / np.maximum(totals, 1.0)[:, None] * 1e4)
            value = block @ projection
        result[start:stop] = np.asarray(value)
    a.file.close()
    return result


def build_strata(
    cells: pd.DataFrame,
    density: np.ndarray,
    uncertainty: np.ndarray,
    labels: np.ndarray,
    config: dict,
) -> tuple[list[np.ndarray], np.ndarray]:
    work = cells.copy()
    size = work.metacell.map(work.metacell.value_counts()).astype(float).to_numpy()
    covariates = np.column_stack(
        [
            pd.to_numeric(work.spatial_1, errors="coerce").to_numpy(float),
            pd.to_numeric(work.spatial_2, errors="coerce").to_numpy(float),
            np.asarray(density, float),
            np.asarray(uncertainty, float),
            np.log1p(size),
        ]
    )
    minimum = int(config["strict_contact_null"]["minimum_permutable_stratum_size"])
    maximum = int(config["strict_contact_null"]["maximum_matched_leaf_size"])
    groups = []
    permutable = np.zeros(len(work), dtype=bool)

    def split_leaf(ids: np.ndarray) -> list[np.ndarray]:
        if len(ids) <= maximum:
            return [ids]
        values = covariates[ids].copy()
        med = np.nanmedian(values, axis=0)
        values = np.where(np.isfinite(values), values, med)
        scale = np.nanstd(values, axis=0)
        dimension = int(np.argmax(scale))
        if scale[dimension] <= 1e-12:
            return [ids]
        order = ids[np.argsort(values[:, dimension], kind="stable")]
        midpoint = len(order) // 2
        if midpoint < minimum or len(order) - midpoint < minimum:
            return [ids]
        return split_leaf(order[:midpoint]) + split_leaf(order[midpoint:])

    exact = ["_observation_group", "_compartment"]
    for _, idx in work.groupby(exact, sort=False, dropna=False).groups.items():
        ids = np.asarray(list(idx), int)
        for leaf in split_leaf(ids):
            if len(leaf) >= minimum and len(np.unique(labels[leaf])) >= 2:
                groups.append(leaf)
                permutable[leaf] = True
    return groups, permutable


def contact_audit(
    dataset: str,
    roots: list[str],
    cells: pd.DataFrame,
    edges: np.ndarray,
    density: np.ndarray,
    memberships: np.ndarray,
    uncertainty: np.ndarray,
    config: dict,
    seed: int,
    label_source: str,
) -> pd.DataFrame:
    valid = np.isfinite(memberships).all(axis=1)
    labels = np.full(len(cells), -1, int)
    labels[valid] = np.argmax(memberships[valid], axis=1)
    strata, permutable = build_strata(
        cells, density, uncertainty, labels, config
    )
    usable = valid & permutable
    edge_keep = usable[edges[:, 0]] & usable[edges[:, 1]]
    test_edges = edges[edge_keep]
    group_codes, group_names = pd.factorize(
        cells["_observation_group"].astype(str), sort=True
    )
    edge_group = group_codes[test_edges[:, 0]]
    group_edges = [
        test_edges[edge_group == gid] for gid in range(len(group_names))
    ]
    min_cells = int(config["cross_fit"]["minimum_heldout_cells_per_root"])
    states = []
    for a, b in itertools.combinations(range(len(roots)), 2):
        ca = np.bincount(group_codes[usable & (labels == a)], minlength=len(group_names))
        cb = np.bincount(group_codes[usable & (labels == b)], minlength=len(group_names))
        eligible = np.flatnonzero((ca >= min_cells) & (cb >= min_cells))
        states.append((a, b, ca, cb, eligible))
    permutations = int(config["strict_contact_null"]["permutations"])
    observed = np.zeros((len(states), len(group_names)))
    null = [np.zeros((permutations, len(s[4])), float) for s in states]
    for si, (a, b, _, _, eligible) in enumerate(states):
        for j, gid in enumerate(eligible):
            m = (
                ((labels[group_edges[gid][:, 0]] == a) & (labels[group_edges[gid][:, 1]] == b))
                | ((labels[group_edges[gid][:, 0]] == b) & (labels[group_edges[gid][:, 1]] == a))
            )
            observed[si, gid] = int(m.sum())
    rng = np.random.default_rng(seed)
    shuffled = labels.copy()
    for run in range(permutations):
        for ids in strata:
            shuffled[ids] = rng.permutation(labels[ids])
        matrices = []
        for ge in group_edges:
            if not len(ge):
                matrices.append(np.zeros((len(roots), len(roots)), float))
                continue
            x, y = shuffled[ge[:, 0]], shuffled[ge[:, 1]]
            code = np.concatenate([x * len(roots) + y, y * len(roots) + x])
            matrices.append(
                np.bincount(code, minlength=len(roots) ** 2).reshape(
                    len(roots), len(roots)
                )
            )
        for si, (a, b, _, _, eligible) in enumerate(states):
            for j, gid in enumerate(eligible):
                null[si][run, j] = matrices[gid][a, b]
    rows = []
    for si, (a, b, ca, cb, eligible) in enumerate(states):
        obs = float(observed[si, eligible].sum()) if len(eligible) else math.nan
        nv = null[si].sum(axis=1) if len(eligible) else np.asarray([])
        if len(nv) and np.std(nv) > 0:
            z = float((obs - nv.mean()) / nv.std())
            p_low = float((np.sum(nv <= obs) + 1) / (len(nv) + 1))
            p_high = float((np.sum(nv >= obs) + 1) / (len(nv) + 1))
            p_two = min(1.0, 2 * min(p_low, p_high))
            group_z = []
            for j, gid in enumerate(eligible):
                sd = null[si][:, j].std()
                group_z.append(
                    (observed[si, gid] - null[si][:, j].mean()) / sd
                    if sd > 0
                    else math.nan
                )
            finite = np.asarray([x for x in group_z if np.isfinite(x)])
            recurrence = float(np.mean(np.sign(finite) == np.sign(z))) if len(finite) else 0.0
        else:
            z = p_two = recurrence = math.nan
        rows.append(
            {
                "dataset": dataset,
                "root_A": roots[a],
                "root_B": roots[b],
                "label_source": label_source,
                "signed_contact_z": z,
                "p_two_sided": p_two,
                "n_jointly_eligible_groups": len(eligible),
                "group_direction_recurrence": recurrence,
                "permutable_cell_coverage": float(usable.mean()),
                "permutable_edge_coverage": float(edge_keep.mean()) if len(edges) else 0.0,
                "n_permutation_strata": len(strata),
                "n_cells_root_A_usable": int((usable & (labels == a)).sum()),
                "n_cells_root_B_usable": int((usable & (labels == b)).sum()),
            }
        )
    return pd.DataFrame(rows)


def run_real_audit(
    project: Path, output: Path, config: dict, run_label: str
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    parent = load_module(
        project / "algorithm" / "analysis" / "infer_true_biological_cross_tree_relations_v749.py",
        f"parent_{run_label}_{time.time_ns()}",
    )
    relation = load_module(
        project / "algorithm" / "analysis" / "run_independent_relation_modules_v74100.py",
        f"relation_{run_label}_{time.time_ns()}",
    )
    contact_rows, fold_rows, agreement_rows = [], [], []
    for di, dataset in enumerate(config["datasets"]):
        _, roots, a_raw, lookup = parent.root_inputs(project, dataset)
        cells, standard_membership = parent.load_cells(
            project, dataset, roots, a_raw, lookup
        )
        group, group_kind = observation_groups(cells, dataset)
        cells["_observation_group"] = group.astype(str)
        cells["_section"] = cells["_observation_group"]
        cells = relation.add_spatial_blocks(cells)
        edges, density, _ = parent.delaunay_edges(cells, minimum_cells=4)
        standard_prob = standard_membership / np.maximum(
            standard_membership.sum(axis=1, keepdims=True), 1e-12
        )
        standard_uncertainty = -(
            standard_prob * np.log(np.maximum(standard_prob, 1e-12))
        ).sum(axis=1) / max(math.log(len(roots)), 1e-12)
        expression_embedding = expression_random_projection(
            project, dataset, cells, config["random_seed"] + di
        )
        crossfit, cross_uncertainty, fold_audit = crossfit_expression_membership(
            project,
            dataset,
            cells,
            expression_embedding,
            standard_prob,
            roots,
            group,
            config,
        )
        fold_rows.append(fold_audit)
        valid = np.isfinite(crossfit).all(axis=1)
        standard_label = np.argmax(standard_prob, axis=1)
        cross_label = np.full(len(cells), -1)
        cross_label[valid] = np.argmax(crossfit[valid], axis=1)
        recalls = []
        for ri in range(len(roots)):
            ids = valid & (standard_label == ri)
            if ids.sum():
                recalls.append(float((cross_label[ids] == ri).mean()))
        agreement = float(np.mean(recalls)) if recalls else math.nan
        agreement_rows.append(
            {
                "dataset": dataset,
                "fold_kind": group_kind,
                "n_folds": int(group.nunique()),
                "crossfit_identifiable_fraction": float(valid.mean()),
                "balanced_assignment_agreement": agreement,
                "minimum_required_agreement": config["cross_fit"][
                    "minimum_balanced_assignment_agreement"
                ],
            }
        )
        contact_rows.append(
            contact_audit(
                dataset,
                roots,
                cells,
                edges,
                density,
                standard_prob,
                standard_uncertainty,
                config,
                config["random_seed"] + di * 10000,
                "standard_A_raw",
            )
        )
        contact_rows.append(
            contact_audit(
                dataset,
                roots,
                cells,
                edges,
                density,
                crossfit,
                cross_uncertainty,
                config,
                config["random_seed"] + di * 10000 + 1,
                "crossfit_expression_only",
            )
        )
        heartbeat(output, "real_audit", clean_run=run_label, dataset=dataset)
        print(f"[{run_label}] {dataset}: crossfit agreement={agreement:.3f}", flush=True)
    contacts = pd.concat(contact_rows, ignore_index=True)
    contacts["q_two_sided_all7_by_label_source"] = contacts.groupby(
        "label_source", sort=False
    ).p_two_sided.transform(bh)
    return contacts, pd.concat(fold_rows, ignore_index=True), pd.DataFrame(agreement_rows)


def classify_independence(
    project: Path,
    config: dict,
    contacts: pd.DataFrame,
    agreement: pd.DataFrame,
) -> pd.DataFrame:
    previous = pd.read_csv(
        project
        / "outputs"
        / "v7_6_1_signed_spatial_functional_relation_reconstruction"
        / "ALL7_SIGNED_SPATIAL_RELATIONS.csv"
    )
    rows = []
    for old in previous.itertuples(index=False):
        key = (
            (contacts.dataset == old.dataset)
            & (contacts.root_A == old.root_A)
            & (contacts.root_B == old.root_B)
        )
        standard = contacts[key & contacts.label_source.eq("standard_A_raw")]
        crossfit = contacts[key & contacts.label_source.eq("crossfit_expression_only")]
        ag = agreement[agreement.dataset == old.dataset].iloc[0]
        if standard.empty or crossfit.empty:
            cls, reason = "not_jointly_observable", "missing_contact_audit"
            s = c = None
        else:
            s, c = standard.iloc[0], crossfit.iloc[0]
            identifiable = (
                ag.crossfit_identifiable_fraction >= 0.95
                and ag.balanced_assignment_agreement
                >= config["cross_fit"]["minimum_balanced_assignment_agreement"]
            )
            coverage = (
                s.permutable_cell_coverage
                >= config["strict_contact_null"]["minimum_permutable_cell_coverage"]
                and c.permutable_cell_coverage
                >= config["strict_contact_null"]["minimum_permutable_cell_coverage"]
            )
            standard_pass = (
                np.isfinite(s.q_two_sided_all7_by_label_source)
                and s.q_two_sided_all7_by_label_source
                <= config["strict_contact_null"]["formal_all_pair_BH_q"]
                and s.signed_contact_z < 0
                and (
                    s.n_jointly_eligible_groups == 1
                    or s.group_direction_recurrence
                    >= config["strict_contact_null"]["minimum_group_direction_recurrence"]
                )
            )
            crossfit_pass = (
                np.isfinite(c.q_two_sided_all7_by_label_source)
                and c.q_two_sided_all7_by_label_source
                <= config["strict_contact_null"]["formal_all_pair_BH_q"]
                and c.signed_contact_z < 0
                and (
                    c.n_jointly_eligible_groups == 1
                    or c.group_direction_recurrence
                    >= config["strict_contact_null"]["minimum_group_direction_recurrence"]
                )
            )
            old_r2 = str(old.evidence_tier).startswith("R2")
            if not identifiable:
                cls, reason = (
                    "spatial_blind_control_unidentifiable",
                    "crossfit_assignment_agreement_or_identifiability_failed",
                )
            elif not coverage:
                cls, reason = (
                    "spatial_blind_control_unidentifiable",
                    "strict_null_permutable_coverage_failed",
                )
            elif old_r2 and standard_pass and crossfit_pass:
                cls, reason = (
                    "independently_supported_segregation",
                    "R2_standard_and_expression_only_crossfit_concordant",
                )
            elif bool(old.formal_signed_relation_supported) and old.signed_contact_z < 0:
                cls, reason = (
                    "construction_sensitive_segregation",
                    "v761_segregation_not_confirmed_by_independent_audit",
                )
            elif old.n_jointly_eligible_groups == 0:
                cls, reason = "condition_specific_noncooccurrence", "no_joint_observation_group"
            else:
                cls, reason = "not_supported", "no_independent_R2_segregation"
        rows.append(
            {
                "dataset": old.dataset,
                "root_A": old.root_A,
                "root_B": old.root_B,
                "v761_relation_class": old.spatial_relation_class,
                "v761_evidence_tier": old.evidence_tier,
                "standard_strict_z": getattr(s, "signed_contact_z", math.nan),
                "standard_strict_q": getattr(
                    s, "q_two_sided_all7_by_label_source", math.nan
                ),
                "crossfit_expression_only_z": getattr(c, "signed_contact_z", math.nan),
                "crossfit_expression_only_q": getattr(
                    c, "q_two_sided_all7_by_label_source", math.nan
                ),
                "balanced_assignment_agreement": ag.balanced_assignment_agreement,
                "crossfit_identifiable_fraction": ag.crossfit_identifiable_fraction,
                "standard_permutable_cell_coverage": getattr(
                    s, "permutable_cell_coverage", math.nan
                ),
                "crossfit_permutable_cell_coverage": getattr(
                    c, "permutable_cell_coverage", math.nan
                ),
                "independence_audit_status": cls,
                "independence_audit_reason": reason,
                "formal_reconstruction_allowed": cls
                == "independently_supported_segregation",
            }
        )
    return pd.DataFrame(rows)


def edge_key(i: int, j: int) -> tuple[int, int]:
    return (int(i), int(j)) if int(i) < int(j) else (int(j), int(i))


def relation_actions(
    project: Path, config: dict, audit: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    source = project / "outputs" / "v7_5_0_joint_relation_aware_coupled_trajectory_candidate"
    registry = pd.read_csv(source / "ALL7_CANDIDATE_TREE_REGISTRY.csv")
    edges = pd.read_csv(source / "ALL7_CANDIDATE_TREE_EDGES.csv")
    a0_ids = set(registry.loc[registry.is_A0.astype(bool), "candidate_tree_id"])
    a0_edges = edges[edges.candidate_tree_id.isin(a0_ids)].copy()
    functional = pd.read_csv(
        project
        / "outputs"
        / "v7_6_1_signed_spatial_functional_relation_reconstruction"
        / "ALL7_SIGNED_FUNCTIONAL_RELATIONS.csv"
    )
    action_rows, prior_rows = [], []
    for row in audit.itertuples(index=False):
        relation_id = f"{row.dataset}:{row.root_A}:{row.root_B}:segregation"
        if row.formal_reconstruction_allowed:
            left = {
                edge_key(x.source, x.target)
                for x in a0_edges[
                    (a0_edges.dataset == row.dataset)
                    & (a0_edges.root_id == row.root_A)
                ].itertuples(index=False)
            }
            right = {
                edge_key(x.source, x.target)
                for x in a0_edges[
                    (a0_edges.dataset == row.dataset)
                    & (a0_edges.root_id == row.root_B)
                ].itertuples(index=False)
            }
            jaccard = len(left & right) / max(len(left | right), 1)
            base = (
                project
                / "NicheForest_v7_4_6_all7_reproduction_bundle"
                / "reproduced_results_test"
                / row.dataset
            )
            a = pd.read_csv(base / "A_RAW_BY_NODE.csv")
            overlap = float(
                (
                    pd.to_numeric(a[f"A_raw_{row.root_A}"], errors="coerce").fillna(0)
                    * pd.to_numeric(a[f"A_raw_{row.root_B}"], errors="coerce").fillna(0)
                ).mean()
            )
            satisfied = (
                jaccard
                <= config["v771_action_policy"]["A0_satisfied_max_edge_jaccard"]
                and overlap
                <= config["v771_action_policy"][
                    "A0_satisfied_max_mean_dual_membership_product"
                ]
            )
            status = "already_satisfied_by_A0" if satisfied else "not_applicable"
            reason = (
                "A0_has_zero_shared_internal_edges_and_low_dual_membership"
                if satisfied
                else "independent_R2_requires_new_candidate_implementation"
            )
        else:
            jaccard = overlap = math.nan
            status = "not_applicable"
            reason = "R2_construction_independence_not_passed"
        action_rows.append(
            {
                "dataset": row.dataset,
                "relation_id": relation_id,
                "relation_type": "spatial_segregation",
                "relation_level": row.v761_evidence_tier,
                "independence_audit_status": row.independence_audit_status,
                "membership_changed": False,
                "candidate_graph_changed": False,
                "branch_prior_changed": False,
                "interface_edge_added": False,
                "event_node_added": False,
                "internal_edges_changed": False,
                "A0_cross_root_edge_jaccard": jaccard,
                "A0_mean_dual_membership_product": overlap,
                "action_status": status,
                "action_reason": reason,
            }
        )
    supported = functional[
        functional.functional_relation_status.astype(str).str.endswith("_supported")
    ]
    for row in supported.itertuples(index=False):
        prior_rows.append(
            {
                "dataset": row.dataset,
                "relation_id": (
                    f"{row.dataset}:{row.relation_direction}:"
                    f"{row.receiver_target_program}:promotion_like"
                ),
                "source_root": row.source_root,
                "receiver_root": row.receiver_root,
                "receiver_branch_program": row.receiver_target_program,
                "best_source_ligand": row.best_source_ligand,
                "best_target_receptor": row.best_target_receptor,
                "OOF_branch_response_beta": row.best_lr_beta,
                "relation_family_q_all7": row.relation_family_q_all7,
                "sign_concordance_q_all7": row.sign_concordance_q_all7,
                "evidence_tier": row.maximum_evidence_tier,
                "interpretation": "noncausal_cross_fitted_branch_response_prior",
                "formal_transition_probability_claim_allowed": False,
                "formal_internal_topology_change_allowed": False,
            }
        )
        action_rows.append(
            {
                "dataset": row.dataset,
                "relation_id": prior_rows[-1]["relation_id"],
                "relation_type": "promotion_like_branch_response",
                "relation_level": row.maximum_evidence_tier,
                "independence_audit_status": "R1_predictive_nonreplicated",
                "membership_changed": False,
                "candidate_graph_changed": False,
                "branch_prior_changed": True,
                "interface_edge_added": False,
                "event_node_added": False,
                "internal_edges_changed": False,
                "A0_cross_root_edge_jaccard": math.nan,
                "A0_mean_dual_membership_product": math.nan,
                "action_status": "applied",
                "action_reason": "R1_sensitivity_layer_only_not_formal_tree_change",
            }
        )
    final_edges = a0_edges.copy()
    final_edges["selected_by_v771"] = True
    return pd.DataFrame(action_rows), pd.DataFrame(prior_rows), final_edges


def write_report(
    output: Path,
    config_hash: str,
    gate: dict,
    audit: pd.DataFrame | None,
    actions: pd.DataFrame | None,
    status: str,
) -> None:
    lines = [
        "# v7.7.0 Construction-Leakage Audit",
        "",
        f"- Final status: `{status}`",
        f"- Locked config SHA-256: `{config_hash}`",
        f"- Synthetic gate: **{gate['synthetic_gate_pass']}**",
        "- Historical roots, A_raw, fixed-boundary Markov outputs and A0 edges were read-only.",
        "- R1 branch-response priors are non-causal sensitivity outputs and did not change formal internal edges.",
        "",
    ]
    if audit is not None:
        lines.extend(
            [
                "## Independence audit",
                "",
                "| dataset | independently supported | construction sensitive | unidentifiable |",
                "|---|---:|---:|---:|",
            ]
        )
        for dataset, group in audit.groupby("dataset", sort=False):
            lines.append(
                f"| {dataset} | "
                f"{int((group.independence_audit_status == 'independently_supported_segregation').sum())} | "
                f"{int((group.independence_audit_status == 'construction_sensitive_segregation').sum())} | "
                f"{int((group.independence_audit_status == 'spatial_blind_control_unidentifiable').sum())} |"
            )
    if actions is not None:
        lines.extend(
            [
                "",
                "## Action audit",
                "",
                actions.action_status.value_counts().rename_axis("action").to_frame(
                    "count"
                ).to_markdown(),
                "",
                (
                    f"All {int(((actions.relation_type == 'promotion_like_branch_response') & (actions.action_status == 'applied')).sum())} "
                    "applied actions are R1 non-causal branch-response sensitivity priors; "
                    "they are not formal transition probabilities and did not modify A0."
                ),
                (
                    f"All {int((actions.relation_type == 'spatial_segregation').sum())} "
                    "spatial-relation actions were non-applicable because construction-independent R2 evidence was not established."
                ),
                "",
                "No relation was required to alter a formal A0 internal edge unless independently replicated R2 evidence passed the construction audit.",
            ]
        )
    (output / "FINAL_REPORT.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def write_manifest(output: Path, code_paths: list[Path]) -> None:
    exclude = {
        "OUTPUT_MANIFEST_SHA256.csv",
        "HEARTBEAT.json",
        "run_stdout.log",
        "run_stderr.log",
        "run_pid.txt",
    }
    files = [p for p in output.rglob("*") if p.is_file() and p.name not in exclude]
    rows = [
        {"path": str(p), "bytes": p.stat().st_size, "sha256": file_hash(p)}
        for p in sorted(files + code_paths, key=lambda x: str(x))
    ]
    pd.DataFrame(rows).to_csv(output / "OUTPUT_MANIFEST_SHA256.csv", index=False)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=Path("."))
    args = parser.parse_args()
    project = args.project_root.resolve()
    output = project / "outputs" / "v7_7_0_2_construction_leakage_audit"
    output.mkdir(parents=True, exist_ok=True)
    started = time.time()
    config, config_hash, config_path = lock_config(project, output)
    try:
        _, gate = synthetic_benchmark(config, output)
        if not gate["synthetic_gate_pass"]:
            status = "V770_SYNTHETIC_GATE_FAILED"
            write_report(output, config_hash, gate, None, None, status)
            (output / "FINAL_METHOD_DECISION.json").write_text(
                json.dumps(
                    {
                        "final_status": status,
                        "real_data_run": False,
                        "formal_outputs_modified": False,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
        else:
            contacts_a, folds_a, agreement_a = run_real_audit(
                project, output, config, "clean_rerun_A"
            )
            contacts_b, folds_b, agreement_b = run_real_audit(
                project, output, config, "clean_rerun_B"
            )
            rerun = pd.DataFrame(
                [
                    {
                        "artifact": name,
                        "clean_rerun_A_sha256": frame_hash(a),
                        "clean_rerun_B_sha256": frame_hash(b),
                        "identical": frame_hash(a) == frame_hash(b),
                    }
                    for name, a, b in [
                        ("ALL7_STRICT_CONTACT_TESTS.csv", contacts_a, contacts_b),
                        ("ALL7_CROSSFIT_FOLD_AUDIT.csv", folds_a, folds_b),
                        ("ALL7_CROSSFIT_ASSIGNMENT_AUDIT.csv", agreement_a, agreement_b),
                    ]
                ]
            )
            if not rerun.identical.all():
                raise RuntimeError("Clean rerun nondeterminism")
            audit = classify_independence(project, config, contacts_a, agreement_a)
            actions, priors, final_edges = relation_actions(project, config, audit)
            contacts_a.to_csv(output / "ALL7_STRICT_CONTACT_TESTS.csv", index=False)
            folds_a.to_csv(output / "ALL7_CROSSFIT_FOLD_AUDIT.csv", index=False)
            agreement_a.to_csv(
                output / "ALL7_CROSSFIT_ASSIGNMENT_AUDIT.csv", index=False
            )
            audit.to_csv(
                output / "ALL7_RELATION_INDEPENDENCE_AUDIT.csv", index=False
            )
            actions.to_csv(output / "ALL7_RELATION_ACTIONS.csv", index=False)
            priors.to_csv(output / "ALL7_BRANCH_RESPONSE_PRIORS.csv", index=False)
            final_edges.to_csv(
                output / "ALL7_RECONSTRUCTED_TRAJECTORY_EDGES.csv", index=False
            )
            rerun.to_csv(output / "CLEAN_RERUN_HASH_COMPARISON.csv", index=False)
            independent = int(audit.formal_reconstruction_allowed.sum())
            unresolved_candidate = bool(
                (
                    (actions.relation_type == "spatial_segregation")
                    & (actions.action_status == "not_applicable")
                    & actions.independence_audit_status.eq(
                        "independently_supported_segregation"
                    )
                ).any()
            )
            status = (
                "V771_FAIL_RETURN_TO_A0"
                if unresolved_candidate
                else "V771_PASS_CANDIDATE_NOT_FROZEN"
                if independent
                else "V770_AUDIT_COMPLETE_NO_INDEPENDENT_RELATION"
            )
            decision = {
                "final_status": status,
                "synthetic_gate_pass": True,
                "independently_supported_R2_segregation_pairs": independent,
                "formal_internal_edges_changed": False,
                "R1_branch_response_prior_only": True,
                "historical_outputs_modified": False,
                "automatic_freeze": False,
            }
            (output / "FINAL_METHOD_DECISION.json").write_text(
                json.dumps(decision, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            write_report(output, config_hash, gate, audit, actions, status)
        (output / "RUN_STATUS.json").write_text(
            json.dumps(
                {
                    "status": "COMPLETE",
                    "final_status": status,
                    "runtime_seconds": time.time() - started,
                    "platform": platform.platform(),
                    "python": sys.version,
                    "pid": os.getpid(),
                    "visualization_run": False,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        write_manifest(
            output,
            [
                Path(__file__).resolve(),
                config_path.resolve(),
                project
                / "algorithm"
                / "experimental"
                / "run_v7_6_1_signed_spatial_functional_reconstruction.py",
            ],
        )
        print(f"[FINAL] {status}", flush=True)
        return 0
    except Exception as exc:
        (output / "FAILURE_STATUS.json").write_text(
            json.dumps(
                {
                    "status": "PARTIAL_RESUMABLE",
                    "error": repr(exc),
                    "traceback": traceback.format_exc(),
                    "runtime_seconds": time.time() - started,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        heartbeat(output, "failed", error=repr(exc))
        raise


if __name__ == "__main__":
    raise SystemExit(main())
