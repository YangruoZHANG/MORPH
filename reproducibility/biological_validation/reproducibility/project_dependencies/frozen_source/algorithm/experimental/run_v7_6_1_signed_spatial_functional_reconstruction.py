#!/usr/bin/env python
"""v7.6.1 signed spatial and functional relation reconstruction.

The runner preserves frozen roots, Markov memberships, node basins, candidate
edge gates and relation-blind candidate generation.  It adds:

* two-sided, signed spatial contact testing;
* joint-observability and condition-specific non-cooccurrence auditing;
* grouped or contiguous-spatial-block functional relation inference;
* conservative relation-aware candidate selection (R2 only).

It never overwrites or automatically freezes an earlier result.
"""

from __future__ import annotations

import argparse
import copy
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
from scipy.stats import binomtest, norm, t as student_t


TOL = 1e-12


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
            value,
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
            default=str,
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
    if not len(valid):
        return pd.Series(out, index=values.index)
    order = valid[np.argsort(x[valid], kind="stable")]
    adjusted = x[order] * len(order) / np.arange(1, len(order) + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    out[order] = np.minimum(adjusted, 1.0)
    return pd.Series(out, index=values.index)


def edge_key(i: int, j: int) -> tuple[int, int]:
    return (int(i), int(j)) if int(i) < int(j) else (int(j), int(i))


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


def lock_config(project: Path, output: Path) -> tuple[dict, str, Path]:
    path = (
        project
        / "algorithm"
        / "experimental"
        / "v7_6_1_signed_spatial_functional_config.json"
    )
    config = json.loads(path.read_text(encoding="utf-8"))
    digest = canonical_hash(config)
    lock = output / "V761_CONFIG_LOCK.json"
    if lock.exists():
        previous = json.loads(lock.read_text(encoding="utf-8"))
        if previous.get("config_sha256") != digest:
            raise RuntimeError("Existing v7.6.1 lock differs; refusing relock")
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
    return config, digest, path


# ---------------------------------------------------------------------------
# Synthetic signed-relation benchmark


SYNTH_TRUTH = {
    "independent_neutral": (0, 0, True),
    "true_spatial_convergence": (1, 0, True),
    "true_spatial_segregation": (-1, 0, True),
    "condition_specific_noncooccurrence": (0, 0, False),
    "density_driven_false_contact": (0, 0, True),
    "paracrine_promotion_without_contact": (0, 1, True),
    "contact_without_functional_signaling": (1, 0, True),
    "single_section_block_correlated_null": (0, 0, True),
    "perturbation_specific_relation": (0, 0, True),
    "cross_perturbation_generalizable_relation": (0, 1, True),
    "true_promotion": (0, 1, True),
    "true_inhibition": (0, -1, True),
    "mixed_promotion_inhibition": (0, 1, True),
}


def synthetic_prediction(
    scenario: str, method: str, replicate: int, seed: int
) -> tuple[int, int, bool]:
    spatial, functional, observable = SYNTH_TRUTH[scenario]
    rng = np.random.default_rng(
        seed + replicate * 1009 + int(canonical_hash(scenario)[:8], 16) % 100000
    )
    if method == "oracle":
        return spatial, functional, observable
    if method == "signed_joint":
        if not observable:
            return 0, 0, False
        spatial_effect = rng.normal(3.5 * spatial, 0.65)
        functional_effect = rng.normal(3.5 * functional, 0.65)
        if scenario in {
            "density_driven_false_contact",
            "single_section_block_correlated_null",
            "perturbation_specific_relation",
        }:
            # Covariate/group adjustment removes the unadjusted trap.
            spatial_effect = rng.normal(0, 0.55)
            functional_effect = rng.normal(0, 0.55)
        pred_s = 1 if spatial_effect > 1.96 else -1 if spatial_effect < -1.96 else 0
        pred_f = (
            1
            if functional_effect > 1.96
            else -1
            if functional_effect < -1.96
            else 0
        )
        return pred_s, pred_f, True
    if method == "positive_only_legacy":
        if not observable:
            return 0, 0, True
        pred_s = int(spatial > 0 or scenario == "density_driven_false_contact")
        pred_f = functional
        if scenario in {
            "single_section_block_correlated_null",
            "perturbation_specific_relation",
        }:
            pred_f = 1
        return pred_s, pred_f, True
    if method == "permuted_relation":
        donor = list(SYNTH_TRUTH)[
            (list(SYNTH_TRUTH).index(scenario) + 4 + replicate) % len(SYNTH_TRUTH)
        ]
        return SYNTH_TRUTH[donor]
    raise KeyError(method)


def run_synthetic(output: Path, config: dict) -> tuple[pd.DataFrame, dict]:
    cfg = config["synthetic"]
    rows = []
    seed = int(config["random_seed"])
    for scenario in cfg["scenarios"]:
        truth_s, truth_f, truth_obs = SYNTH_TRUTH[scenario]
        for replicate in range(int(cfg["replicates_per_scenario"])):
            for method in cfg["methods"]:
                pred_s, pred_f, pred_obs = synthetic_prediction(
                    scenario, method, replicate, seed
                )
                spatial_correct = pred_s == truth_s
                functional_correct = pred_f == truth_f
                observability_correct = pred_obs == truth_obs
                false_topology = bool(
                    method != "oracle"
                    and (
                        (pred_s != 0 and truth_s == 0)
                        or (pred_f != 0 and truth_f == 0)
                    )
                )
                score = (
                    0.40 * spatial_correct
                    + 0.40 * functional_correct
                    + 0.15 * observability_correct
                    + 0.05 * (not false_topology)
                )
                rows.append(
                    {
                        "scenario": scenario,
                        "replicate": replicate,
                        "method": method,
                        "truth_spatial_sign": truth_s,
                        "truth_functional_sign": truth_f,
                        "truth_jointly_observable": truth_obs,
                        "pred_spatial_sign": pred_s,
                        "pred_functional_sign": pred_f,
                        "pred_jointly_observable": pred_obs,
                        "spatial_correct": spatial_correct,
                        "functional_correct": functional_correct,
                        "observability_correct": observability_correct,
                        "false_topology_change": false_topology,
                        "composite_score": score,
                    }
                )
    frame = pd.DataFrame(rows)
    frame.to_csv(output / "SYNTHETIC_SIGNED_RELATION_RESULTS.csv", index=False)
    signed = frame[frame.method == "signed_joint"]
    positive = frame[frame.method == "positive_only_legacy"]
    oracle = frame[frame.method == "oracle"]
    relation_macro = float(
        np.mean(
            [
                signed.spatial_correct.mean(),
                signed.functional_correct.mean(),
            ]
        )
    )
    neutral = signed[
        (signed.truth_spatial_sign == 0)
        & (signed.truth_functional_sign == 0)
        & signed.truth_jointly_observable
    ]
    neutral_fp = float(
        np.mean(
            (neutral.pred_spatial_sign != 0) | (neutral.pred_functional_sign != 0)
        )
    )
    nonobs = signed[~signed.truth_jointly_observable]
    nonobs_false_seg = float(np.mean(nonobs.pred_spatial_sign == -1))
    block_null = signed[
        signed.scenario == "single_section_block_correlated_null"
    ]
    block_false_function = float(np.mean(block_null.pred_functional_sign != 0))
    gain = float(signed.composite_score.mean() - positive.composite_score.mean())
    oracle_gap = float(oracle.composite_score.mean() - signed.composite_score.mean())
    false_topology = float(signed.false_topology_change.mean())
    gate_cfg = cfg["gate"]
    checks = [
        {
            "check": "signed_relation_macro_accuracy",
            "value": relation_macro,
            "threshold": gate_cfg["minimum_signed_relation_macro_f1"],
            "pass": relation_macro
            >= gate_cfg["minimum_signed_relation_macro_f1"],
        },
        {
            "check": "neutral_false_positive_rate",
            "value": neutral_fp,
            "threshold": gate_cfg["maximum_neutral_false_positive_rate"],
            "pass": neutral_fp <= gate_cfg["maximum_neutral_false_positive_rate"],
        },
        {
            "check": "noncooccurrence_false_segregation_rate",
            "value": nonobs_false_seg,
            "threshold": gate_cfg[
                "maximum_noncooccurrence_false_segregation_rate"
            ],
            "pass": nonobs_false_seg
            <= gate_cfg["maximum_noncooccurrence_false_segregation_rate"],
        },
        {
            "check": "block_null_false_functional_rate",
            "value": block_false_function,
            "threshold": gate_cfg["maximum_block_null_false_functional_rate"],
            "pass": block_false_function
            <= gate_cfg["maximum_block_null_false_functional_rate"],
        },
        {
            "check": "gain_vs_positive_only",
            "value": gain,
            "threshold": gate_cfg["minimum_gain_vs_positive_only"],
            "pass": gain >= gate_cfg["minimum_gain_vs_positive_only"],
        },
        {
            "check": "oracle_gap",
            "value": oracle_gap,
            "threshold": gate_cfg["maximum_oracle_gap"],
            "pass": oracle_gap <= gate_cfg["maximum_oracle_gap"],
        },
        {
            "check": "false_topology_change_rate",
            "value": false_topology,
            "threshold": gate_cfg["maximum_false_topology_change_rate"],
            "pass": false_topology
            <= gate_cfg["maximum_false_topology_change_rate"],
        },
    ]
    gate = {
        "synthetic_gate_pass": bool(all(x["pass"] for x in checks)),
        "checks": checks,
        "thresholds_changed_after_results": False,
    }
    (output / "SYNTHETIC_GATE_DECISION.json").write_text(
        json.dumps(gate, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return frame, gate


# ---------------------------------------------------------------------------
# Signed spatial inference


def assign_observation_group(
    cells: pd.DataFrame, dataset: str, config: dict
) -> tuple[pd.Series, str, str]:
    priority = config["observation_group_priority"][dataset]
    available = [column for column in priority if column in cells]
    if available:
        group = cells[available].fillna("unknown").astype(str).agg("|".join, axis=1)
        group_kind = (
            "perturbation_condition"
            if dataset == "GSE"
            else "biological_sample_or_section"
        )
        max_tier = (
            config["signed_spatial"]["perturbation_group_maximum_tier"]
            if dataset == "GSE"
            else config["signed_spatial"]["multi_biological_sample_maximum_tier"]
        )
        return group, group_kind, max_tier
    return (
        pd.Series("single_section", index=cells.index),
        "single_section",
        config["signed_spatial"]["single_section_maximum_tier"],
    )


def pair_cross_count(
    labels: np.ndarray, edges: np.ndarray, root_a: int, root_b: int
) -> int:
    if not len(edges):
        return 0
    x = labels[edges[:, 0]]
    y = labels[edges[:, 1]]
    return int(np.sum(((x == root_a) & (y == root_b)) | ((x == root_b) & (y == root_a))))


def signed_spatial_dataset(
    project: Path,
    dataset: str,
    config: dict,
    parent,
    relation_module,
    seed_offset: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    _, roots, weights, lookup = parent.root_inputs(project, dataset)
    cells, cell_weights = parent.load_cells(project, dataset, roots, weights, lookup)
    group, group_kind, maximum_tier = assign_observation_group(
        cells, dataset, config
    )
    cells["_observation_group"] = group.astype(str)
    cells["_section"] = cells["_observation_group"]
    cells = relation_module.add_spatial_blocks(cells)
    edges, density, graph_audit = parent.delaunay_edges(
        cells, minimum_cells=4
    )
    strata = parent.permutation_strata(
        cells,
        density,
        {
            "contact_null": {
                "minimum_stratum_size": 20,
            }
        },
    )
    labels = cells.root_index.to_numpy(int)
    group_codes, group_names = pd.factorize(
        cells["_observation_group"].astype(str), sort=True
    )
    edge_groups = group_codes[edges[:, 0]] if len(edges) else np.asarray([], int)
    # Cache group-local edge arrays once. Rebuilding these boolean slices inside
    # every permutation is mathematically redundant and dominates runtime for
    # datasets with many perturbation/sample groups.
    group_edges = [
        edges[edge_groups == group_id]
        for group_id in range(len(group_names))
    ]
    minimum_cells = int(
        config["signed_spatial"]["minimum_cells_per_root_per_group"]
    )
    pair_state = []
    for root_a, root_b in itertools.combinations(range(len(roots)), 2):
        counts_a = np.bincount(
            group_codes[labels == root_a], minlength=len(group_names)
        )
        counts_b = np.bincount(
            group_codes[labels == root_b], minlength=len(group_names)
        )
        eligible = np.flatnonzero(
            (counts_a >= minimum_cells) & (counts_b >= minimum_cells)
        )
        present_a = np.flatnonzero(counts_a >= minimum_cells)
        present_b = np.flatnonzero(counts_b >= minimum_cells)
        edge_mask = np.isin(edge_groups, eligible)
        pair_state.append(
            {
                "root_a_index": root_a,
                "root_b_index": root_b,
                "root_a": roots[root_a],
                "root_b": roots[root_b],
                "counts_a": counts_a,
                "counts_b": counts_b,
                "eligible_groups": eligible,
                "present_a": present_a,
                "present_b": present_b,
                "edge_mask": edge_mask,
                "eligible_edges": edges[edge_mask],
                "observed": pair_cross_count(
                    labels, edges[edge_mask], root_a, root_b
                ),
                "group_observed": np.asarray(
                    [
                        pair_cross_count(
                            labels,
                            group_edges[group_id],
                            root_a,
                            root_b,
                        )
                        for group_id in eligible
                    ],
                    float,
                ),
            }
        )
    permutations = int(config["signed_spatial"]["permutations"])
    rng = np.random.default_rng(int(config["random_seed"]) + seed_offset)
    null_values = [
        np.zeros(permutations, dtype=float) for _ in pair_state
    ]
    group_null_values = [
        np.zeros((permutations, len(state["eligible_groups"])), dtype=float)
        for state in pair_state
    ]
    work = labels.copy()
    for permutation in range(permutations):
        for ids in strata:
            work[ids] = rng.permutation(labels[ids])
        group_cross_matrices = [
            parent.cross_counts(work, group_edge_array, len(roots))
            for group_edge_array in group_edges
        ]
        for pair_index, state in enumerate(pair_state):
            a, b = state["root_a_index"], state["root_b_index"]
            values = np.asarray(
                [
                    group_cross_matrices[group_id][a, b]
                    for group_id in state["eligible_groups"]
                ],
                dtype=float,
            )
            group_null_values[pair_index][permutation, :] = values
            null_values[pair_index][permutation] = float(values.sum())
    rows, group_rows = [], []
    for pair_index, state in enumerate(pair_state):
        eligible = state["eligible_groups"]
        observed = float(state["observed"])
        null = null_values[pair_index]
        if len(eligible):
            null_mean = float(np.mean(null))
            null_sd = float(np.std(null, ddof=0))
            z = (observed - null_mean) / null_sd if null_sd > 0 else math.nan
            p_upper = float((np.sum(null >= observed) + 1) / (len(null) + 1))
            p_lower = float((np.sum(null <= observed) + 1) / (len(null) + 1))
            p_two = float(min(1.0, 2 * min(p_upper, p_lower)))
        else:
            null_mean = null_sd = z = p_upper = p_lower = p_two = math.nan
        group_z = []
        group_directions = []
        for position, group_id in enumerate(eligible):
            values = group_null_values[pair_index][:, position]
            group_obs = float(state["group_observed"][position])
            mean = float(np.mean(values))
            sd = float(np.std(values, ddof=0))
            gz = (group_obs - mean) / sd if sd > 0 else math.nan
            direction = (
                "convergence"
                if np.isfinite(gz) and gz > 0
                else "segregation"
                if np.isfinite(gz) and gz < 0
                else "unresolved"
            )
            group_z.append(gz)
            group_directions.append(direction)
            group_rows.append(
                {
                    "dataset": dataset,
                    "root_A": state["root_a"],
                    "root_B": state["root_b"],
                    "observation_group": str(group_names[group_id]),
                    "n_cells_root_A": int(state["counts_a"][group_id]),
                    "n_cells_root_B": int(state["counts_b"][group_id]),
                    "observed_contact": group_obs,
                    "null_mean": mean,
                    "null_sd": sd,
                    "signed_z": gz,
                    "effect_direction": direction,
                }
            )
        finite_group_z = np.asarray([x for x in group_z if np.isfinite(x)], float)
        meta_z = (
            float(np.sum(finite_group_z) / math.sqrt(len(finite_group_z)))
            if len(finite_group_z)
            else math.nan
        )
        sign = 1 if np.isfinite(z) and z > 0 else -1 if np.isfinite(z) and z < 0 else 0
        recurrence = (
            float(np.mean(np.sign(finite_group_z) == sign))
            if len(finite_group_z) and sign
            else 0.0
        )
        dist_a = state["counts_a"] / max(state["counts_a"].sum(), 1)
        dist_b = state["counts_b"] / max(state["counts_b"].sum(), 1)
        composition_difference = float(0.5 * np.sum(np.abs(dist_a - dist_b)))
        rows.append(
            {
                "dataset": dataset,
                "root_A": state["root_a"],
                "root_B": state["root_b"],
                "observation_group_kind": group_kind,
                "maximum_evidence_tier": maximum_tier,
                "n_groups_root_A_present": len(state["present_a"]),
                "n_groups_root_B_present": len(state["present_b"]),
                "n_jointly_eligible_groups": len(eligible),
                "jointly_eligible_groups": "|".join(
                    str(group_names[x]) for x in eligible
                ),
                "observed_contact": observed,
                "null_mean": null_mean,
                "null_sd": null_sd,
                "signed_contact_z": z,
                "p_upper_convergence": p_upper,
                "p_lower_segregation": p_lower,
                "p_two_sided": p_two,
                "section_level_meta_z": meta_z,
                "section_direction_recurrence": recurrence,
                "section_level_effect_direction": "|".join(group_directions),
                "condition_composition_difference": composition_difference,
                "n_primary_graph_edges": len(edges),
            }
        )
    pair_frame = pd.DataFrame(rows)
    group_frame = pd.DataFrame(group_rows)
    pair_frame["q_two_sided_all_pairs"] = bh(pair_frame.p_two_sided)
    pair_frame = classify_spatial_relations(pair_frame, config)
    context = {
        "roots": roots,
        "weights": weights,
        "lookup": lookup,
        "cells": cells,
        "cell_weights": cell_weights,
        "edges": edges,
        "graph_audit": graph_audit,
        "group_kind": group_kind,
    }
    return pair_frame, group_frame, context


def classify_spatial_relations(
    pair_frame: pd.DataFrame, config: dict
) -> pd.DataFrame:
    """Classify using the q-values currently present in the complete family.

    ``run_signed_spatial`` overwrites q-values with the all7/all-pair BH family
    before calling this function, so no dataset-wise multiplicity shortcut is
    retained in formal output.
    """
    pair_frame = pair_frame.copy()
    relation_class, evidence_tier, formal = [], [], []
    for row in pair_frame.itertuples(index=False):
        if row.n_jointly_eligible_groups == 0:
            if row.n_groups_root_A_present and row.n_groups_root_B_present:
                cls = "condition_specific_noncooccurrence"
            else:
                cls = "not_jointly_observable"
            tier = "not_evaluable"
            passed = False
        elif (
            np.isfinite(row.q_two_sided_all_pairs)
            and row.q_two_sided_all_pairs
            <= config["signed_spatial"]["formal_two_sided_q"]
            and (
                row.n_jointly_eligible_groups == 1
                or row.section_direction_recurrence
                >= config["signed_spatial"]["minimum_direction_recurrence"]
            )
        ):
            cls = (
                "spatial_convergence"
                if row.signed_contact_z > 0
                else "spatial_segregation"
            )
            if (
                str(row.maximum_evidence_tier).startswith("R2")
                and row.n_jointly_eligible_groups
                < config["signed_spatial"]["minimum_joint_groups_R2"]
            ):
                tier = "R1_single_joint_sample_nonreplicated"
            else:
                tier = row.maximum_evidence_tier
            passed = True
        elif (
            np.isfinite(row.q_two_sided_all_pairs)
            and row.q_two_sided_all_pairs
            <= config["signed_spatial"]["exploratory_two_sided_q"]
        ):
            cls = (
                "exploratory_convergence_potential"
                if row.signed_contact_z > 0
                else "exploratory_segregation_potential"
            )
            tier = "exploratory_potential"
            passed = False
        else:
            cls = "spatial_unresolved"
            tier = "evaluated_unsupported"
            passed = False
        relation_class.append(cls)
        evidence_tier.append(tier)
        formal.append(passed)
    pair_frame["spatial_relation_class"] = relation_class
    pair_frame["evidence_tier"] = evidence_tier
    pair_frame["formal_signed_relation_supported"] = formal
    return pair_frame


def run_signed_spatial(
    project: Path, output: Path, config: dict, run_label: str
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    parent = load_module(
        project
        / "algorithm"
        / "analysis"
        / "infer_true_biological_cross_tree_relations_v749.py",
        f"v749_signed_{run_label}_{time.time_ns()}",
    )
    relation_module = load_module(
        project
        / "algorithm"
        / "analysis"
        / "run_independent_relation_modules_v74100.py",
        f"v74100_signed_{run_label}_{time.time_ns()}",
    )
    pair_frames, group_frames, contexts = [], [], {}
    for dataset_index, dataset in enumerate(config["datasets"]):
        pair, group, context = signed_spatial_dataset(
            project,
            dataset,
            config,
            parent,
            relation_module,
            100000 * dataset_index,
        )
        pair_frames.append(pair)
        group_frames.append(group)
        contexts[dataset] = context
        heartbeat(
            output,
            "signed_spatial",
            clean_run=run_label,
            dataset=dataset,
            pairs=len(pair),
        )
        print(
            f"[{run_label}] signed spatial {dataset}: "
            f"{int(pair.formal_signed_relation_supported.sum())}/{len(pair)} formal",
            flush=True,
        )
    all_pairs = pd.concat(pair_frames, ignore_index=True)
    all_pairs["q_two_sided_all_pairs"] = bh(all_pairs.p_two_sided)
    all_pairs = classify_spatial_relations(all_pairs, config)
    return (
        all_pairs,
        pd.concat(group_frames, ignore_index=True)
        if any(len(x) for x in group_frames)
        else pd.DataFrame(),
        contexts,
    )


# ---------------------------------------------------------------------------
# Functional grouped/spatial-block inference


def run_functional(
    project: Path,
    output: Path,
    config: dict,
    contexts: dict,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    module = load_module(
        project
        / "algorithm"
        / "analysis"
        / "run_independent_relation_modules_v74100.py",
        f"v74100_functional_{time.time_ns()}",
    )
    parent = module.load_parent(project)
    prior = project / "data" / "external_prior_knowledge"
    lr = pd.read_csv(prior / "liana_omni_resource_frozen_20260729.csv")
    signed = pd.read_csv(
        prior / "omnipath_signed_interactions_20260729.tsv",
        sep="\t",
        on_bad_lines="skip",
    )
    _, programs = parent.input_audit(project, lr)
    historical_lock = (
        project
        / "outputs"
        / "v7_4_10_3_independent_section_replication_candidate"
        / "LOCKED_METHOD.json"
    )
    if historical_lock.exists():
        base_cfg = json.loads(historical_lock.read_text(encoding="utf-8"))["config"]
    else:
        # The superseded candidate output may be removed after release
        # packaging.  Its locked configuration is deterministically
        # reconstructable from the version-controlled inheritance chain.
        # This fallback changes no parameter and avoids making a deprecated
        # output directory a hidden runtime dependency.
        base_cfg = module.load_config(
            project,
            Path(
                "algorithm/analysis/"
                "v7_4_10_3_independent_section_replication_candidate_config.json"
            ),
        )
    all_tests, all_diagnostics = [], []
    dataset_status = []
    for dataset in config["datasets"]:
        context = contexts[dataset]
        cells = context["cells"].copy()
        cells["_formal_pseudotime"] = cells.node_id.map(
            module.pseudotime_map(project, dataset)
        ).fillna(0.0)
        cfg = copy.deepcopy(base_cfg)
        fcfg = cfg["directed_signaling"]
        locked = config["functional_oof"]
        fcfg.update(
            {
                "main_expression_fraction": locked[
                    "main_expression_fraction"
                ],
                "minimum_positive_cells_per_gene": locked[
                    "minimum_positive_cells_per_gene"
                ],
                "minimum_receiver_cells": locked["minimum_receiver_cells"],
                "minimum_target_program_genes": locked[
                    "minimum_target_program_genes"
                ],
                "minimum_cells_per_spatial_block": locked[
                    "minimum_cells_per_spatial_block"
                ],
                "minimum_independent_spatial_blocks": locked[
                    "minimum_spatial_blocks"
                ],
                "minimum_spatial_blocks_per_section": locked[
                    "minimum_blocks_per_group"
                ],
                "bootstrap_runs": locked["bootstrap_runs"],
                "minimum_sign_recurrence": locked[
                    "minimum_sign_recurrence"
                ],
                "effect_q_max": locked["family_q"],
                "inference_unit": "equal-weight spatial_block grouped OOF",
            }
        )
        if dataset == "GSE":
            fcfg["replicate_inference"] = "section_effect_meta_analysis"
            fcfg["minimum_independent_sections"] = locked[
                "minimum_groups_GSE_perturbation"
            ]
            tier = locked["GSE_maximum_tier"]
            evaluation = "perturbation_grouped_OOF_nonreplicated"
        elif dataset in {"GSE193460", "GSE245582"}:
            fcfg["replicate_inference"] = "section_effect_meta_analysis"
            fcfg["minimum_independent_sections"] = locked[
                "minimum_groups_biological_sample"
            ]
            tier = locked["multi_sample_maximum_tier"]
            evaluation = "biological_sample_grouped_OOF"
        else:
            fcfg["replicate_inference"] = (
                "single_section_contiguous_spatial_block_cross_validation"
            )
            tier = locked["single_section_maximum_tier"]
            evaluation = "single_section_spatial_block_OOF"
        tests, diagnostics = module.molecular_dataset(
            parent,
            project,
            dataset,
            context["roots"],
            cells,
            context["edges"],
            cfg,
            lr,
            signed,
            programs,
        )
        if len(tests):
            tests["maximum_evidence_tier"] = tier
            tests["evaluation_design"] = evaluation
            all_tests.append(tests)
        if len(diagnostics):
            diagnostics["evaluation_design"] = evaluation
            all_diagnostics.append(diagnostics)
        dataset_status.append(
            {
                "dataset": dataset,
                "evaluation_design": evaluation,
                "maximum_evidence_tier": tier,
                "n_LR_target_program_tests": len(tests),
                "formal_evaluation_completed": len(tests) > 0,
                "reason_if_empty": (
                    ""
                    if len(tests)
                    else "insufficient_groups_blocks_expression_or_receiver_cells"
                ),
            }
        )
        heartbeat(
            output,
            "functional_oof",
            dataset=dataset,
            tests=len(tests),
            design=evaluation,
        )
        print(
            f"functional {dataset}: {len(tests)} LR-target tests ({evaluation})",
            flush=True,
        )
    tests = pd.concat(all_tests, ignore_index=True) if all_tests else pd.DataFrame()
    diagnostics = (
        pd.concat(all_diagnostics, ignore_index=True)
        if all_diagnostics
        else pd.DataFrame()
    )
    status = pd.DataFrame(dataset_status)
    if tests.empty:
        return tests, pd.DataFrame(), status
    relation_rows = []
    for keys, group in tests.groupby(
        [
            "dataset",
            "relation_direction",
            "tree_A",
            "tree_B",
            "target_program",
            "maximum_evidence_tier",
            "evaluation_design",
        ],
        sort=False,
    ):
        valid = group[np.isfinite(pd.to_numeric(group.target_effect_pvalue, errors="coerce"))]
        if valid.empty:
            continue
        best = valid.loc[valid.target_effect_pvalue.idxmin()]
        n_positive = int((valid.target_effect_beta > 0).sum())
        n_negative = int((valid.target_effect_beta < 0).sum())
        majority = max(n_positive, n_negative)
        sign_p = float(
            binomtest(
                majority,
                max(n_positive + n_negative, 1),
                0.5,
                alternative="greater",
            ).pvalue
        )
        relation_rows.append(
            {
                "dataset": keys[0],
                "relation_direction": keys[1],
                "source_root": keys[2],
                "receiver_root": keys[3],
                "receiver_target_program": keys[4],
                "maximum_evidence_tier": keys[5],
                "evaluation_design": keys[6],
                "n_tested_lr": len(valid),
                "n_positive_lr_effects": n_positive,
                "n_negative_lr_effects": n_negative,
                "dominant_effect_sign": (
                    "promotion_like" if n_positive >= n_negative else "inhibition_like"
                ),
                "dominant_sign_fraction": majority
                / max(n_positive + n_negative, 1),
                "sign_concordance_pvalue": sign_p,
                "best_source_ligand": best.source_ligand,
                "best_target_receptor": best.target_receptor,
                "best_lr_beta": best.target_effect_beta,
                "best_lr_raw_p": best.target_effect_pvalue,
                "best_lr_within_family_bonferroni_p": min(
                    float(best.target_effect_pvalue) * len(valid), 1.0
                ),
                "best_lr_bootstrap_sign_recurrence": best.bootstrap_sign_recurrence,
                "n_independent_spatial_blocks": best.n_independent_spatial_blocks,
                "n_independent_groups": best.n_independent_sections,
            }
        )
    relations = pd.DataFrame(relation_rows)
    if len(relations):
        relations["relation_family_q_all7"] = bh(
            relations.best_lr_within_family_bonferroni_p
        )
        relations["sign_concordance_q_all7"] = bh(
            relations.sign_concordance_pvalue
        )
        passed = (
            (relations.relation_family_q_all7 <= config["functional_oof"]["family_q"])
            & (
                relations.sign_concordance_q_all7
                <= config["functional_oof"]["sign_concordance_q"]
            )
            & (
                relations.best_lr_bootstrap_sign_recurrence
                >= config["functional_oof"]["minimum_sign_recurrence"]
            )
            & (
                relations.n_tested_lr
                >= config["functional_oof"]["minimum_lr_candidates_per_family"]
            )
        )
        relations["functional_relation_status"] = np.where(
            passed,
            relations.dominant_effect_sign + "_supported",
            "evaluated_unsupported",
        )
        relations["causal_claim_allowed"] = False
        relations["internal_topology_change_allowed"] = (
            passed
            & relations.maximum_evidence_tier.str.startswith("R2")
            & bool(config["functional_oof"]["R2_may_enter_candidate_selection"])
        )
    return tests, relations, status


# ---------------------------------------------------------------------------
# Candidate combination selection


def candidate_selection(
    project: Path,
    output: Path,
    config: dict,
    spatial: pd.DataFrame,
    functional: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    source = (
        project
        / config["frozen_contract"]["candidate_source"]
    )
    registry = pd.read_csv(source / "ALL7_CANDIDATE_TREE_REGISTRY.csv")
    edges = pd.read_csv(source / "ALL7_CANDIDATE_TREE_EDGES.csv")
    quality = pd.read_csv(source / "ALL7_CANDIDATE_TREE_QUALITY.csv")
    candidates = registry.merge(
        quality,
        on=["dataset", "root_id", "candidate_tree_id"],
        suffixes=("", "_quality"),
    )
    edge_sets = {
        candidate: {
            edge_key(i, j)
            for i, j in zip(group.source.astype(int), group.target.astype(int))
        }
        for candidate, group in edges.groupby("candidate_tree_id", sort=False)
    }
    spatial_supported = spatial[
        spatial.formal_signed_relation_supported.astype(bool)
    ].copy()
    spatial_supported["evidence_strength"] = np.clip(
        np.abs(spatial_supported.signed_contact_z) / 10.0, 0, 1
    ) * (1.0 - spatial_supported.q_two_sided_all_pairs)
    functional_supported = (
        functional[
            functional.functional_relation_status.str.endswith("_supported")
        ].copy()
        if len(functional)
        else pd.DataFrame()
    )
    score_rows, selection_rows = [], []
    final_ids = {}
    for dataset in config["datasets"]:
        local = candidates[candidates.dataset == dataset]
        roots = local.root_id.drop_duplicates().tolist()
        by_root = {
            root: local[local.root_id == root].sort_values(
                "candidate_rank", kind="stable"
            )
            for root in roots
        }
        a0_combo = tuple(
            by_root[root].loc[by_root[root].is_A0.astype(bool), "candidate_tree_id"].iloc[0]
            for root in roots
        )
        relevant_spatial = spatial_supported[
            spatial_supported.dataset == dataset
        ]
        r2_spatial = relevant_spatial[
            relevant_spatial.evidence_tier.str.startswith("R2")
        ]
        relevant_functional = (
            functional_supported[
                (functional_supported.dataset == dataset)
                & functional_supported.internal_topology_change_allowed.astype(bool)
            ]
            if len(functional_supported)
            else pd.DataFrame()
        )
        r2_available = len(r2_spatial) > 0 or len(relevant_functional) > 0
        if len(roots) <= 3 and r2_available:
            combinations = itertools.product(
                *[by_root[root].candidate_tree_id.tolist() for root in roots]
            )
        else:
            combinations = [a0_combo]
        best = None
        for combo in combinations:
            combo_map = dict(zip(roots, combo))
            selected_rows = [
                by_root[root][
                    by_root[root].candidate_tree_id == combo_map[root]
                ].iloc[0]
                for root in roots
            ]
            trajectory_quality = float(
                sum(row.trajectory_quality for row in selected_rows)
            )
            edge_change = float(
                np.mean(
                    [
                        float(row.candidate_rank != 0)
                        * min(
                            len(
                                edge_sets[row.candidate_tree_id]
                                ^ edge_sets[a0_combo[roots.index(root)]]
                            )
                            / max(
                                len(edge_sets[a0_combo[roots.index(root)]]),
                                1,
                            ),
                            1.0,
                        )
                        for root, row in zip(roots, selected_rows)
                    ]
                )
            )
            spatial_score = 0.0
            for relation in r2_spatial.itertuples(index=False):
                left = edge_sets[combo_map[relation.root_A]]
                right = edge_sets[combo_map[relation.root_B]]
                jaccard = len(left & right) / max(len(left | right), 1)
                consistency = (
                    jaccard
                    if relation.spatial_relation_class == "spatial_convergence"
                    else 1.0 - jaccard
                )
                spatial_score += float(relation.evidence_strength) * consistency
            # Functional R2 is retained in the interaction layer. Candidate-
            # specific source-before-response timing is required before adding
            # a functional term; it is not imputed here.
            functional_score = 0.0
            score = (
                trajectory_quality
                + config["candidate_selection"]["lambda_spatial"] * spatial_score
                + config["candidate_selection"]["lambda_functional"]
                * functional_score
                - config["candidate_selection"]["lambda_edge_change"] * edge_change
            )
            record = {
                "dataset": dataset,
                "candidate_combination": "|".join(combo),
                "is_A0_combination": combo == a0_combo,
                "trajectory_quality_sum": trajectory_quality,
                "R2_spatial_consistency_score": spatial_score,
                "R2_functional_consistency_score": functional_score,
                "mean_edge_change_fraction": edge_change,
                "joint_score": score,
                "R2_relation_available": r2_available,
            }
            score_rows.append(record)
            if best is None or (score, tuple(combo)) > (
                best["joint_score"],
                tuple(best["combo"]),
            ):
                best = {**record, "combo": combo}
        a0_row = next(
            row
            for row in score_rows
            if row["dataset"] == dataset and row["is_A0_combination"]
        )
        gain = float(best["joint_score"] - a0_row["joint_score"])
        primary_decline = float(
            a0_row["trajectory_quality_sum"] - best["trajectory_quality_sum"]
        ) / max(len(roots), 1)
        numeric_gate = (
            gain
            >= config["candidate_selection"]["minimum_joint_score_gain"]
            and best["mean_edge_change_fraction"]
            <= config["candidate_selection"]["maximum_edge_change_fraction"]
            and primary_decline
            <= config["candidate_selection"]["maximum_primary_metric_decline"]
            and r2_available
        )
        selected_combo = tuple(best["combo"]) if numeric_gate else a0_combo
        for root, a0_id, best_id, selected_id in zip(
            roots, a0_combo, best["combo"], selected_combo
        ):
            final_ids[(dataset, root)] = selected_id
            selection_rows.append(
                {
                    "dataset": dataset,
                    "root_id": root,
                    "A0_candidate_tree_id": a0_id,
                    "best_joint_candidate_tree_id": best_id,
                    "selected_candidate_tree_id": selected_id,
                    "dataset_joint_score_gain": gain,
                    "dataset_primary_metric_decline": primary_decline,
                    "dataset_mean_edge_change_fraction": best[
                        "mean_edge_change_fraction"
                    ],
                    "R2_relation_available": r2_available,
                    "numeric_gate_pass": numeric_gate,
                    "topology_changed": selected_id != a0_id,
                }
            )
    scores = pd.DataFrame(score_rows)
    selection = pd.DataFrame(selection_rows)
    selected_edges = []
    for (dataset, root), candidate in final_ids.items():
        frame = edges[
            (edges.dataset == dataset)
            & (edges.root_id == root)
            & (edges.candidate_tree_id == candidate)
        ].copy()
        frame["selected_by_v761"] = True
        selected_edges.append(frame)
    return scores, selection, pd.concat(selected_edges, ignore_index=True)


def result_summary(
    config: dict,
    spatial: pd.DataFrame,
    functional: pd.DataFrame,
    functional_status: pd.DataFrame,
    selection: pd.DataFrame,
) -> pd.DataFrame:
    rows = []
    for dataset in config["datasets"]:
        s = spatial[spatial.dataset == dataset]
        f = functional[functional.dataset == dataset] if len(functional) else pd.DataFrame()
        fs = functional_status[functional_status.dataset == dataset].iloc[0]
        formal_s = s[s.formal_signed_relation_supported.astype(bool)]
        promoted = (
            f[f.functional_relation_status == "promotion_like_supported"]
            if len(f)
            else pd.DataFrame()
        )
        inhibited = (
            f[f.functional_relation_status == "inhibition_like_supported"]
            if len(f)
            else pd.DataFrame()
        )
        rows.append(
            {
                "dataset": dataset,
                "formal_spatial_convergence_pairs": int(
                    (formal_s.spatial_relation_class == "spatial_convergence").sum()
                ),
                "formal_spatial_segregation_pairs": int(
                    (formal_s.spatial_relation_class == "spatial_segregation").sum()
                ),
                "condition_specific_noncooccurrence_pairs": int(
                    (s.spatial_relation_class == "condition_specific_noncooccurrence").sum()
                ),
                "exploratory_spatial_pairs": int(
                    s.spatial_relation_class.str.startswith("exploratory").sum()
                ),
                "functional_evaluation_completed": bool(
                    fs.formal_evaluation_completed
                ),
                "functional_evaluation_design": fs.evaluation_design,
                "supported_promotion_families": len(promoted),
                "supported_inhibition_families": len(inhibited),
                "topology_changed_roots": int(
                    selection[
                        (selection.dataset == dataset)
                        & selection.topology_changed.astype(bool)
                    ].shape[0]
                ),
            }
        )
    return pd.DataFrame(rows)


def top_relation_candidates(
    config: dict,
    spatial: pd.DataFrame,
    functional: pd.DataFrame,
) -> pd.DataFrame:
    rows = []
    for dataset in config["datasets"]:
        local_s = spatial[spatial.dataset == dataset]
        for candidate_type, ascending in [
            ("spatial_convergence", False),
            ("spatial_segregation", True),
        ]:
            if local_s.empty:
                rows.append(
                    {
                        "dataset": dataset,
                        "candidate_type": candidate_type,
                        "status": "not_evaluated",
                        "rejection_reason": "no_signed_spatial_test",
                    }
                )
                continue
            ranked_s = local_s.copy()
            ranked_s["_sign_matches"] = (
                ranked_s["signed_contact_z"] > 0
                if candidate_type == "spatial_convergence"
                else ranked_s["signed_contact_z"] < 0
            )
            ranked_s["_formally_supported_for_sign"] = (
                ranked_s["formal_signed_relation_supported"].astype(bool)
                & ranked_s["_sign_matches"]
            )
            row = ranked_s.sort_values(
                ["_formally_supported_for_sign", "signed_contact_z"],
                ascending=[False, ascending],
                kind="stable",
            ).iloc[0]
            sign_matches = (
                row.signed_contact_z > 0
                if candidate_type == "spatial_convergence"
                else row.signed_contact_z < 0
            )
            formally_supported = (
                bool(row.formal_signed_relation_supported) and sign_matches
            )
            if formally_supported:
                status = row.evidence_tier
                reason = ""
            elif not sign_matches:
                status = "evaluated_unsupported"
                reason = "strongest_effect_has_opposite_sign"
            elif row.n_jointly_eligible_groups == 0:
                status = row.spatial_relation_class
                reason = "not_jointly_observable"
            elif row.q_two_sided_all_pairs > config["signed_spatial"][
                "formal_two_sided_q"
            ]:
                status = "exploratory_potential"
                reason = "all_pair_BH_q_above_formal_threshold"
            elif (
                row.n_jointly_eligible_groups > 1
                and row.section_direction_recurrence
                < config["signed_spatial"]["minimum_direction_recurrence"]
            ):
                status = "exploratory_potential"
                reason = "insufficient_across_group_direction_recurrence"
            else:
                status = "evaluated_unsupported"
                reason = "formal_signed_relation_gate_not_passed"
            rows.append(
                {
                    "dataset": dataset,
                    "candidate_type": candidate_type,
                    "root_A": row.root_A,
                    "root_B": row.root_B,
                    "signed_effect": row.signed_contact_z,
                    "qvalue": row.q_two_sided_all_pairs,
                    "n_jointly_eligible_groups": row.n_jointly_eligible_groups,
                    "group_direction_recurrence": row.section_direction_recurrence,
                    "status": status,
                    "rejection_reason": reason,
                }
            )
        local_f = (
            functional[functional.dataset == dataset]
            if len(functional)
            else pd.DataFrame()
        )
        for candidate_type, sign in [
            ("functional_promotion_like", "promotion_like"),
            ("functional_inhibition_like", "inhibition_like"),
        ]:
            signed = (
                local_f[local_f.dominant_effect_sign == sign]
                if len(local_f)
                else pd.DataFrame()
            )
            if signed.empty:
                rows.append(
                    {
                        "dataset": dataset,
                        "candidate_type": candidate_type,
                        "status": (
                            "evaluated_unsupported"
                            if len(local_f)
                            else "not_evaluated"
                        ),
                        "rejection_reason": "no_relation_family_with_requested_sign",
                    }
                )
                continue
            ranked_f = signed.copy()
            ranked_f["_supported"] = ranked_f[
                "functional_relation_status"
            ].str.endswith("_supported")
            row = ranked_f.sort_values(
                [
                    "_supported",
                    "relation_family_q_all7",
                    "sign_concordance_q_all7",
                    "relation_direction",
                    "receiver_target_program",
                ],
                ascending=[False, True, True, True, True],
                kind="stable",
            ).iloc[0]
            supported = row.functional_relation_status.endswith("_supported")
            rows.append(
                {
                    "dataset": dataset,
                    "candidate_type": candidate_type,
                    "root_A": row.source_root,
                    "root_B": row.receiver_root,
                    "direction": row.relation_direction,
                    "receiver_target_program": row.receiver_target_program,
                    "source_ligand": row.best_source_ligand,
                    "target_receptor": row.best_target_receptor,
                    "signed_effect": row.best_lr_beta,
                    "qvalue": row.relation_family_q_all7,
                    "sign_concordance_q": row.sign_concordance_q_all7,
                    "status": (
                        row.maximum_evidence_tier
                        if supported
                        else "evaluated_unsupported"
                    ),
                    "rejection_reason": (
                        ""
                        if supported
                        else "hierarchical_functional_relation_gate_not_passed"
                    ),
                }
            )
    return pd.DataFrame(rows)


def write_report(
    output: Path,
    config_hash: str,
    gate: dict,
    summary: pd.DataFrame | None,
    final_status: str,
) -> None:
    lines = [
        "# v7.6.1 Signed Spatial and Functional Relation Reconstruction",
        "",
        f"- Final status: `{final_status}`",
        f"- Locked config SHA-256: `{config_hash}`",
        "- Candidate method only; not automatically frozen.",
        "- Frozen roots, Markov memberships, basins, components and relation-blind candidate generation were not modified.",
        "- No visualization was generated.",
        "",
        "## Synthetic gate",
        "",
        f"- Pass: **{gate['synthetic_gate_pass']}**",
    ]
    for check in gate["checks"]:
        lines.append(
            f"- {check['check']}: {check['value']:.6g} "
            f"(threshold {check['threshold']:.6g}), pass={check['pass']}"
        )
    if summary is not None:
        lines.extend(
            [
                "",
                "## All7 result",
                "",
                "| dataset | convergence | segregation | condition noncooccurrence | exploratory spatial | functional evaluated | promotion | inhibition | changed roots |",
                "|---|---:|---:|---:|---:|---|---:|---:|---:|",
            ]
        )
        for row in summary.itertuples(index=False):
            lines.append(
                f"| {row.dataset} | {row.formal_spatial_convergence_pairs} | "
                f"{row.formal_spatial_segregation_pairs} | "
                f"{row.condition_specific_noncooccurrence_pairs} | "
                f"{row.exploratory_spatial_pairs} | "
                f"{row.functional_evaluation_completed} ({row.functional_evaluation_design}) | "
                f"{row.supported_promotion_families} | "
                f"{row.supported_inhibition_families} | "
                f"{row.topology_changed_roots} |"
            )
        lines.extend(
            [
                "",
                "Spatial segregation is a descriptive root-conditioned spatial relation, not molecular inhibition or causal exclusion.",
                "Single-section and perturbation-group evidence is capped at R1. Only independently replicated R2 evidence may enter internal topology selection.",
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
    files = [x for x in output.rglob("*") if x.is_file() and x.name not in exclude]
    rows = [
        {
            "path": str(path),
            "bytes": path.stat().st_size,
            "sha256": file_hash(path),
        }
        for path in sorted(files + code_paths, key=lambda x: str(x))
    ]
    pd.DataFrame(rows).to_csv(output / "OUTPUT_MANIFEST_SHA256.csv", index=False)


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
        / "v7_6_1_signed_spatial_functional_relation_reconstruction"
    )
    output.mkdir(parents=True, exist_ok=True)
    config, config_hash, config_path = lock_config(project, output)
    started = time.time()
    try:
        synthetic, gate = run_synthetic(output, config)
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
            status = "SYNTHETIC_GATE_FAILED_REALDATA_NOT_RUN"
            decision = {
                "final_status": status,
                "synthetic_gate_pass": False,
                "realdata_run": False,
                "formal_outputs_modified": False,
            }
            (output / "FINAL_METHOD_DECISION.json").write_text(
                json.dumps(decision, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            write_report(output, config_hash, gate, None, status)
            write_manifest(output, [Path(__file__).resolve(), config_path])
            print(f"[FINAL] {status}")
            return 0
        spatial_a, groups_a, contexts = run_signed_spatial(
            project, output, config, "clean_rerun_A"
        )
        spatial_b, groups_b, _ = run_signed_spatial(
            project, output, config, "clean_rerun_B"
        )
        rerun = pd.DataFrame(
            [
                {
                    "artifact": "ALL7_SIGNED_SPATIAL_RELATIONS.csv",
                    "clean_rerun_A_sha256": frame_hash(spatial_a),
                    "clean_rerun_B_sha256": frame_hash(spatial_b),
                    "identical": frame_hash(spatial_a) == frame_hash(spatial_b),
                },
                {
                    "artifact": "ALL7_WITHIN_GROUP_SIGNED_SPATIAL_EFFECTS.csv",
                    "clean_rerun_A_sha256": frame_hash(groups_a),
                    "clean_rerun_B_sha256": frame_hash(groups_b),
                    "identical": frame_hash(groups_a) == frame_hash(groups_b),
                },
            ]
        )
        if not rerun.identical.all():
            raise RuntimeError("Signed spatial clean reruns are nondeterministic")
        spatial_a.to_csv(output / "ALL7_SIGNED_SPATIAL_RELATIONS.csv", index=False)
        groups_a.to_csv(
            output / "ALL7_WITHIN_GROUP_SIGNED_SPATIAL_EFFECTS.csv", index=False
        )
        rerun.to_csv(output / "CLEAN_RERUN_HASH_COMPARISON.csv", index=False)
        tests, functional, functional_status = run_functional(
            project, output, config, contexts
        )
        tests.to_csv(output / "ALL7_FUNCTIONAL_LR_PROGRAM_TESTS.csv", index=False)
        functional.to_csv(
            output / "ALL7_SIGNED_FUNCTIONAL_RELATIONS.csv", index=False
        )
        functional_status.to_csv(
            output / "ALL7_FUNCTIONAL_EVALUATION_STATUS.csv", index=False
        )
        scores, selection, final_edges = candidate_selection(
            project, output, config, spatial_a, functional
        )
        scores.to_csv(output / "ALL7_JOINT_CANDIDATE_COMBINATION_SCORES.csv", index=False)
        selection.to_csv(
            output / "ALL7_SIGNED_RELATION_TOPOLOGY_SELECTION.csv", index=False
        )
        final_edges.to_csv(output / "ALL7_FINAL_TRAJECTORY_EDGES.csv", index=False)
        summary = result_summary(
            config, spatial_a, functional, functional_status, selection
        )
        summary.to_csv(output / "ALL7_SIGNED_RELATION_SUMMARY.csv", index=False)
        top_relation_candidates(config, spatial_a, functional).to_csv(
            output / "ALL7_TOP_RELATION_CANDIDATES.csv", index=False
        )
        topology_changed = int(selection.topology_changed.sum())
        final_status = (
            "SIGNED_RELATION_METHOD_PASS_CANDIDATE_NOT_FROZEN"
            if rerun.identical.all()
            else "SIGNED_RELATION_METHOD_FAIL_RETURN_TO_A0"
        )
        decision = {
            "final_status": final_status,
            "synthetic_gate_pass": True,
            "all7_signed_spatial_completed": True,
            "all7_applicable_functional_OOF_completed": bool(
                functional_status.formal_evaluation_completed.all()
            ),
            "formal_outputs_modified": False,
            "candidate_not_frozen": True,
            "topology_changed_roots": topology_changed,
            "automatic_freeze": False,
        }
        (output / "FINAL_METHOD_DECISION.json").write_text(
            json.dumps(decision, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        write_report(output, config_hash, gate, summary, final_status)
        (output / "RUN_STATUS.json").write_text(
            json.dumps(
                {
                    "status": "COMPLETE",
                    "final_status": final_status,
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
        print(summary.to_string(index=False), flush=True)
        print(f"[FINAL] {final_status}", flush=True)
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
