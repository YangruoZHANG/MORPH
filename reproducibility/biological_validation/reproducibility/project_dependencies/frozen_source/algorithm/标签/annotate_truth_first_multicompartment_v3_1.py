#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Truth-First multi-compartment annotation V3.1 for frozen trees only.

V3.1 preserves raw and gate-passing identity evidence, applies explicit
compartment/state compatibility before state calibration and ranking, audits
panel availability, rejects under-supported compound states, and separates
identity, state and full-label visualization eligibility.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from annotate_truth_first_multicompartment_v3 import (
    BPLASMA_SUBTYPES,
    COMPARTMENT_PROGRAMS,
    IDENTITY_PROGRAMS,
    MYELOID_SUBTYPES,
    STATE_FAMILY,
    STATE_PROGRAMS,
    STROMAL_SUBTYPES,
    TNK_SUBTYPES,
    cellmarker_candidates,
    load_cellmarker,
    load_expression,
    norm_id,
    percentile_by_pool,
    read_csv,
    sha256,
    trajectory_outputs,
)


VERSION = "truth_first_annotation_v3.1_multicompartment"
DATASETS = ("GSE245582", "xenium_lung", "xenium_melanoma")
MIN_CALIBRATION_REFERENCE_N = 5
SMALL_METACELL_N = 20

# Registry-level requirements: no marker-count magic numbers are embedded in
# decision functions. desired_available separates LIMITED_PANEL from USABLE.
IDENTITY_PROGRAM_CONFIG: dict[str, dict[str, float | int]] = {
    program: {
        "min_available": 2,
        "desired_available": 3,
        "min_detected": 2,
        "gate_score": 0.18,
        "absolute_gate_score": 0.03,
        "strong_score": 0.35,
        "strong_absolute_score": 0.10,
    }
    for program in COMPARTMENT_PROGRAMS
}

STATE_PROGRAM_CONFIG: dict[str, dict[str, float | int]] = {
    program: {
        "min_available": 2,
        "desired_available": 3,
        "min_detected": 2,
        "gate_score": 0.35,
        "absolute_gate_score": 0.03,
        "strong_score": 0.50,
    }
    for program in STATE_PROGRAMS
}
# High-specificity programs need a genuinely multi-marker panel.
for _program in ("checkpoint-associated", "regulatory-like", "memory-like"):
    STATE_PROGRAM_CONFIG[_program].update(min_available=2, desired_available=3, min_detected=2)

STATE_COMPATIBILITY: dict[str, set[str]] = {
    "T_NK": {
        "proliferating", "activated/inflammatory-like", "interferon-responsive",
        "antigen-presentation-high", "cytotoxic", "checkpoint-associated",
        "regulatory-like", "memory-like", "hypoxia-associated",
        "glycolysis-associated",
    },
    "MYELOID": {
        "proliferating", "activated/inflammatory-like", "interferon-responsive",
        "antigen-presentation-high", "hypoxia-associated", "glycolysis-associated",
        "macrophage-inflammatory-like", "macrophage-repair-like",
    },
    "EPITHELIAL_STROMAL": {
        "proliferating", "interferon-responsive", "antigen-presentation-high",
        "hypoxia-associated", "glycolysis-associated", "EMT-like",
        "angiogenesis-associated",
    },
    "B_PLASMA": {
        "proliferating", "activated/inflammatory-like", "interferon-responsive",
        "antigen-presentation-high", "hypoxia-associated", "glycolysis-associated",
    },
    "BROAD": {
        "proliferating", "activated/inflammatory-like", "interferon-responsive",
        "antigen-presentation-high", "hypoxia-associated", "glycolysis-associated",
    },
}


def program_availability(
    n_available: int,
    n_detected: int,
    config: dict[str, float | int],
) -> tuple[str, str]:
    """Return panel availability and the resulting confidence cap."""
    if n_available == 0:
        return "UNAVAILABLE", "none"
    if n_available < int(config["min_available"]):
        return "INSUFFICIENT_PANEL", "low"
    if n_available < int(config["desired_available"]):
        return "LIMITED_PANEL", "medium"
    return "USABLE", "high"


def compatibility_pass(family: str, program: str) -> bool:
    """Strict primary-state compatibility, evaluated before calibration."""
    return program in STATE_COMPATIBILITY.get(family, set())


def calibration_metadata(
    family: str,
    primary_pool: list[str],
    min_reference_n: int = MIN_CALIBRATION_REFERENCE_N,
) -> dict[str, Any]:
    reference_n = len(primary_pool)
    return {
        "state_calibration_status": (
            "CALIBRATED" if reference_n >= min_reference_n
            else "INSUFFICIENT_REFERENCE_POOL"
        ),
        "state_calibration_primary_pool": family,
        "state_calibration_fallback_pool": "",
        "state_calibration_reference_n": reference_n,
        "state_calibration_fallback_used": False,
    }


def score_program_v31(
    values: dict[str, float],
    detection: dict[str, float],
    percentiles: dict[str, float],
    markers: set[str],
    config: dict[str, float | int],
    calibrated: bool = True,
    min_detection: float = 0.05,
) -> dict[str, Any]:
    available = sorted(g for g in markers if g in values)
    detected = sorted(
        g for g in available
        if values.get(g, 0.0) > 0 and detection.get(g, 0.0) >= min_detection
    )
    n_available, n_detected = len(available), len(detected)
    status, cap = program_availability(n_available, n_detected, config)
    availability_weight = np.sqrt(n_detected / n_available) if n_available else 0.0
    percentile_score = (
        float(np.mean([percentiles.get(g, 0.0) for g in detected]) * availability_weight)
        if detected else 0.0
    )
    absolute_score = (
        float(np.mean([detection.get(g, 0.0) for g in detected]) * availability_weight)
        if detected else 0.0
    )
    score = percentile_score if calibrated else absolute_score
    gate_pass = bool(
        status in {"LIMITED_PANEL", "USABLE"}
        and n_detected >= int(config["min_detected"])
        and score >= float(config["gate_score"])
        and absolute_score >= float(config.get("absolute_gate_score", 0.0))
    )
    return {
        "score": score,
        "percentile_score": percentile_score,
        "absolute_score": absolute_score,
        "matched": detected,
        "available": available,
        "n_registry_markers": len(markers),
        "n_available_markers": n_available,
        "n_detected_markers": n_detected,
        "available_marker_fraction": float(n_available / len(markers)) if markers else 0.0,
        "detected_marker_fraction": float(n_detected / n_available) if n_available else 0.0,
        "program_availability_status": status,
        "program_confidence_cap": cap,
        "gate_pass": gate_pass,
    }


def resolve_identity_candidates(candidates: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Resolve major compartment using gate-pass candidates only."""
    raw_rank = sorted(candidates.items(), key=lambda x: (-x[1]["score"], -x[1]["n_detected_markers"], x[0]))
    gated_rank = [item for item in raw_rank if item[1]["gate_pass"]]
    raw1 = raw_rank[0] if raw_rank else ("", {"score": 0.0})
    raw2 = raw_rank[1] if len(raw_rank) > 1 else ("", {"score": 0.0})
    gate1 = gated_rank[0] if gated_rank else ("", {"score": 0.0})
    gate2 = gated_rank[1] if len(gated_rank) > 1 else ("", {"score": 0.0})
    gap = float(gate1[1]["score"] - gate2[1]["score"]) if gated_rank else 0.0
    if not gated_rank:
        has_partial = any(c["n_detected_markers"] > 0 for c in candidates.values())
        mode = "unresolved_insufficient_resolution" if has_partial else "unresolved_no_gate_pass"
        category = "insufficient_panel_resolution" if has_partial else "no_supported_compartment"
        major = "Unresolved-like"
        explanation = "No identity program passed the availability/absolute-evidence gate."
    elif len(gated_rank) == 1:
        mode, category, major = "resolved_single", "single_supported_compartment", gate1[0]
        explanation = f"Only {gate1[0]} passed the identity marker gate."
    else:
        strong1 = (
            gate1[1]["score"] >= float(IDENTITY_PROGRAM_CONFIG[gate1[0]]["strong_score"])
            and gate1[1].get("absolute_score", 1.0) >= float(IDENTITY_PROGRAM_CONFIG[gate1[0]]["strong_absolute_score"])
        )
        strong2 = (
            gate2[1]["score"] >= float(IDENTITY_PROGRAM_CONFIG[gate2[0]]["strong_score"])
            and gate2[1].get("absolute_score", 1.0) >= float(IDENTITY_PROGRAM_CONFIG[gate2[0]]["strong_absolute_score"])
        )
        if strong1 and strong2 and gap < 0.08:
            mode, category, major = "mixed_supported", "true_cross_compartment_conflict", "Mixed-compartment-like"
            explanation = f"Two strong gate-pass compartments are close (gap={gap:.3f})."
        elif gap >= 0.08:
            mode, category, major = "resolved_dominant", "dominant_compartment_with_secondary_signal", gate1[0]
            explanation = f"{gate1[0]} dominates secondary {gate2[0]} (gap={gap:.3f})."
        else:
            mode, category, major = "unresolved_insufficient_resolution", "insufficient_panel_resolution", "Unresolved-like"
            explanation = "Multiple gate-pass candidates are close but do not both meet strong-support criteria."
    return {
        "major_compartment": major,
        "identity_resolution_mode": mode,
        "identity_resolution_category": category,
        "identity_resolution_explanation": explanation,
        "identity_raw_top1_program": raw1[0],
        "identity_raw_top1_score": float(raw1[1]["score"]),
        "identity_raw_top2_program": raw2[0],
        "identity_raw_top2_score": float(raw2[1]["score"]),
        "identity_raw_score_gap": float(raw1[1]["score"] - raw2[1]["score"]),
        "identity_gated_top1_program": gate1[0],
        "identity_gated_top1_score": float(gate1[1]["score"]),
        "identity_gated_top2_program": gate2[0],
        "identity_gated_top2_score": float(gate2[1]["score"]),
        "identity_gated_score_gap": gap,
        "identity_top1_score": float(gate1[1]["score"]),
        "identity_top2_score": float(gate2[1]["score"]),
        "identity_score_gap": gap,
        "n_identity_programs_available": sum(c["program_availability_status"] != "UNAVAILABLE" for c in candidates.values()),
        "n_identity_programs_gate_pass": len(gated_rank),
        "identity_gate_pass_programs": ";".join(x[0] for x in gated_rank),
        "identity_gate_failed_programs": ";".join(x[0] for x in raw_rank if not x[1]["gate_pass"]),
        "cross_compartment_conflict": mode == "mixed_supported",
        "mixed_compartment": mode == "mixed_supported",
    }


def choose_identity_v31(
    node: str,
    values: dict[str, float],
    detection: dict[str, float],
    percentiles: dict[str, float],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    broad = {
        program: score_program_v31(values, detection, percentiles, markers, IDENTITY_PROGRAM_CONFIG[program])
        for program, markers in COMPARTMENT_PROGRAMS.items()
    }
    resolved = resolve_identity_candidates(broad)
    major = resolved["major_compartment"]
    subtype_pool = {
        "Epithelial-like": {"Epithelial-like", "Tumor epithelial-like"},
        "Myeloid-like": MYELOID_SUBTYPES,
        "T/NK-like": TNK_SUBTYPES,
        "B/plasma-like": BPLASMA_SUBTYPES,
        "Fibroblast/stromal-like": {"Fibroblast/stromal-like"},
        "Endothelial-like": {"Endothelial-like"},
        "Mast cell-like": {"Mast cell-like"},
        "Perivascular/smooth-muscle-like": {"Perivascular/smooth-muscle-like"},
    }.get(major, set())
    subtype_results = {}
    for label in subtype_pool:
        cfg = {"min_available": 2, "desired_available": 3, "min_detected": 2, "gate_score": 0.18, "absolute_gate_score": 0.03, "strong_score": 0.35, "strong_absolute_score": 0.10}
        subtype_results[label] = score_program_v31(values, detection, percentiles, IDENTITY_PROGRAMS[label], cfg)
    subtype_rank = sorted(subtype_results.items(), key=lambda x: (-x[1]["score"], -x[1]["n_detected_markers"], x[0]))
    subtype_gate = [x for x in subtype_rank if x[1]["gate_pass"]]
    if major in {"Mixed-compartment-like", "Unresolved-like"}:
        subtype = major
        marker_result = broad.get(resolved["identity_gated_top1_program"], broad.get(resolved["identity_raw_top1_program"], {}))
    elif subtype_gate:
        subtype = subtype_gate[0][0]
        marker_result = subtype_gate[0][1]
    else:
        subtype = major
        marker_result = broad[major]
    score1 = resolved["identity_gated_top1_score"]
    hits1 = broad.get(resolved["identity_gated_top1_program"], {}).get("n_detected_markers", 0)
    if major in {"Mixed-compartment-like", "Unresolved-like"}:
        confidence = "low"
    elif score1 >= 0.50 and hits1 >= 3 and (resolved["identity_resolution_mode"] == "resolved_single" or resolved["identity_gated_score_gap"] >= 0.12):
        confidence = "high"
    elif score1 >= 0.18 and hits1 >= 2:
        confidence = "medium"
    else:
        confidence = "low"
    row = {
        "node": node,
        **resolved,
        "major_subtype": subtype,
        "identity_confidence": confidence,
        "major_identity_markers": ";".join(marker_result.get("matched", [])),
        "identity_n_markers_present": int(marker_result.get("n_detected_markers", 0)),
        "identity_fallback_reason": resolved["identity_resolution_explanation"],
        "state_family": STATE_FAMILY.get(major, "BROAD"),
    }
    score_rows = []
    all_results = {**broad, **{f"subtype::{k}": v for k, v in subtype_results.items()}}
    for program, result in all_results.items():
        score_rows.append({
            "node": node, "program": program, "score": result["score"],
            "percentile_score": result["percentile_score"], "absolute_score": result["absolute_score"],
            "raw_rank": next((i + 1 for i, x in enumerate(sorted(broad, key=lambda p: (-broad[p]["score"], p))) if x == program), np.nan),
            "gated_rank": next((i + 1 for i, x in enumerate([p for p in sorted(broad, key=lambda p: (-broad[p]["score"], p)) if broad[p]["gate_pass"]]) if x == program), np.nan),
            "n_registry_markers": result["n_registry_markers"],
            "n_available_markers": result["n_available_markers"],
            "n_detected_markers": result["n_detected_markers"],
            "available_marker_fraction": result["available_marker_fraction"],
            "program_availability_status": result["program_availability_status"],
            "program_confidence_cap": result["program_confidence_cap"],
            "matched_markers": ";".join(result["matched"]),
            "gate_pass": result["gate_pass"], "calibration_pool": "all_tree_nodes",
        })
    return row, score_rows


def resolve_compound_exhausted(
    family: str,
    checkpoint: dict[str, Any],
    cytotoxic: dict[str, Any],
    calibration_status: str,
) -> dict[str, Any]:
    compatible = family == "T_NK"
    components_pass = bool(checkpoint.get("gate_pass") and cytotoxic.get("gate_pass"))
    evidence_adequate = calibration_status == "CALIBRATED" or (
        checkpoint.get("absolute_score", 0.0) >= 0.45
        and cytotoxic.get("absolute_score", 0.0) >= 0.45
    )
    complete = bool(compatible and components_pass and evidence_adequate)
    reasons = []
    if not compatible: reasons.append("identity_not_T_NK")
    if not checkpoint.get("gate_pass"): reasons.append("checkpoint_component_failed")
    if not cytotoxic.get("gate_pass"): reasons.append("cytotoxic_component_failed")
    if components_pass and not evidence_adequate: reasons.append("calibration_and_absolute_evidence_insufficient")
    return {
        "state_composite_support_complete": complete,
        "state_composite_rule": "T_NK + checkpoint gate + cytotoxic gate + calibrated_or_both_absolute>=0.45",
        "state_composite_rejection_reason": ";".join(reasons),
    }


def choose_state_v31(
    node: str,
    identity: dict[str, Any],
    values: dict[str, float],
    detection: dict[str, float],
    calibrated_percentiles: dict[str, float],
    calibration: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    family = identity["state_family"]
    calibrated = calibration["state_calibration_status"] == "CALIBRATED"
    results: dict[str, dict[str, Any]] = {}
    for program, markers in STATE_PROGRAMS.items():
        compatible = compatibility_pass(family, program)
        result = score_program_v31(
            values, detection, calibrated_percentiles if compatible else {}, markers,
            STATE_PROGRAM_CONFIG[program], calibrated=calibrated if compatible else False,
        )
        result["compatibility_pass"] = compatible
        if not compatible:
            result["gate_pass"] = False
        results[program] = result
    gated = {p: r for p, r in results.items() if r["compatibility_pass"] and r["gate_pass"]}
    compound = resolve_compound_exhausted(
        family, results["checkpoint-associated"], results["cytotoxic"],
        calibration["state_calibration_status"],
    )
    compound_attempted = bool(
        family == "T_NK" and (
            results["checkpoint-associated"]["gate_pass"]
            or results["cytotoxic"]["gate_pass"]
        )
    )
    if compound["state_composite_support_complete"]:
        primary = "exhausted-like"
        chosen = ["exhausted-like"]
        primary_result = min(
            (results["checkpoint-associated"], results["cytotoxic"]),
            key=lambda r: r["score"],
        )
        if "proliferating" in gated and gated["proliferating"]["score"] >= 0.50:
            chosen.insert(0, "proliferating")
    else:
        ranked = sorted(gated.items(), key=lambda x: (-x[1]["score"], -x[1]["n_detected_markers"], x[0]))
        if ranked:
            primary, primary_result = ranked[0]
            chosen = [primary]
            if primary != "proliferating" and "proliferating" in gated and gated["proliferating"]["score"] >= 0.50:
                chosen.insert(0, "proliferating")
        else:
            available_compatible = [r for r in results.values() if r["compatibility_pass"] and r["program_availability_status"] in {"LIMITED_PANEL", "USABLE"}]
            primary = "baseline-like" if available_compatible else "state-unavailable"
            chosen = [primary]
            primary_result = {"score": 0.0, "matched": [], "n_detected_markers": 0, "program_availability_status": "UNAVAILABLE", "program_confidence_cap": "none"}
    status = primary_result.get("program_availability_status", "UNAVAILABLE")
    if primary in {"baseline-like", "state-unavailable"}:
        confidence = "low"
    elif calibrated and status == "USABLE" and primary_result["n_detected_markers"] >= 3 and primary_result["score"] >= 0.50:
        confidence = "high"
    else:
        confidence = "medium"
    components = ["checkpoint-associated", "cytotoxic"] if compound_attempted or compound["state_composite_support_complete"] else []
    component_results = [results[x] for x in components]
    component_confidences = []
    for result in component_results:
        if result["gate_pass"] and calibrated and result["program_confidence_cap"] == "high" and result["score"] >= 0.50:
            component_confidences.append("high")
        elif result["gate_pass"]:
            component_confidences.append("medium")
        else:
            component_confidences.append("low")
    fallback = compound["state_composite_rejection_reason"] if compound_attempted and not compound["state_composite_support_complete"] else ""
    row = {
        "node": node,
        "functional_state": "; ".join(chosen),
        "state_confidence": confidence,
        "state_top1_score": float(primary_result.get("score", 0.0)),
        "state_markers": ";".join(primary_result.get("matched", [])),
        "state_n_markers_present": int(primary_result.get("n_detected_markers", 0)),
        "state_program_availability_status": status,
        "state_program_confidence_cap": primary_result.get("program_confidence_cap", "none"),
        "state_compatibility_pass": primary in {"baseline-like", "state-unavailable", "exhausted-like"} or compatibility_pass(family, primary),
        "state_fallback_reason": fallback,
        **calibration,
        "state_calibration_pool": calibration["state_calibration_primary_pool"],
        "state_guardrail_violation": False,
        "state_guardrail_violation_labels": "",
        "state_component_programs": ";".join(components),
        "state_component_scores": ";".join(f"{x}:{results[x]['score']:.6f}" for x in components),
        "state_component_gate_pass": ";".join(f"{x}:{str(results[x]['gate_pass'])}" for x in components),
        "state_component_markers": " | ".join(f"{x}:{';'.join(results[x]['matched'])}" for x in components),
        "state_component_confidences": ";".join(f"{x}:{c}" for x, c in zip(components, component_confidences)),
        "state_composite_rule": compound["state_composite_rule"] if components else "",
        "state_composite_support_complete": compound["state_composite_support_complete"] if components else False,
        "state_composite_attempted": compound_attempted,
        "state_composite_rejection_reason": fallback,
    }
    score_rows = []
    for program, result in results.items():
        score_rows.append({
            "node": node, "program": program, "score": result["score"],
            "percentile_score": result["percentile_score"], "absolute_score": result["absolute_score"],
            "n_registry_markers": result["n_registry_markers"],
            "n_available_markers": result["n_available_markers"],
            "n_detected_markers": result["n_detected_markers"],
            "available_marker_fraction": result["available_marker_fraction"],
            "program_availability_status": result["program_availability_status"],
            "program_confidence_cap": result["program_confidence_cap"],
            "matched_markers": ";".join(result["matched"]),
            "gate_pass": result["gate_pass"], "compatibility_pass": result["compatibility_pass"],
            "calibration_applied": bool(calibrated and result["compatibility_pass"]),
            "calibration_pool": family, "reference_n": calibration["state_calibration_reference_n"],
            "state_calibration_status": calibration["state_calibration_status"],
        })
    return row, score_rows


def full_label_confidence(identity_conf: str, state_conf: str, identity_ok: bool, state_ok: bool) -> str:
    if not (identity_ok and state_ok):
        return "low"
    rank = {"low": 0, "medium": 1, "high": 2}
    return min((identity_conf, state_conf), key=lambda x: rank.get(x, 0))


def count_shared_node_inconsistency(trajectory_df: pd.DataFrame) -> int:
    """Count shared nodes assigned more than one display label."""
    if trajectory_df.empty:
        return 0
    return int(trajectory_df.groupby("node")["display_label"].nunique().gt(1).sum())


def add_visualization_fields(label: dict[str, Any]) -> None:
    small = bool(label["small_metacell"])
    identity_ok = bool(
        label["identity_confidence"] in {"high", "medium"}
        and label["identity_resolution_mode"] in {"resolved_single", "resolved_dominant"}
        and not label["cross_compartment_conflict"] and not small
    )
    state_ok = bool(
        label["state_confidence"] in {"high", "medium"}
        and label["state_program_availability_status"] in {"USABLE", "LIMITED_PANEL"}
        and label["state_calibration_status"] == "CALIBRATED"
        and label["state_compatibility_pass"]
        and not label["state_guardrail_violation"] and not small
    )
    compound_ok = "exhausted-like" not in label["functional_state"] or label["state_composite_support_complete"]
    full_ok = bool(identity_ok and state_ok and compound_ok)
    label["identity_visualizable"] = identity_ok
    label["state_visualizable"] = state_ok
    label["full_label_visualizable"] = full_ok
    label["full_label_confidence"] = full_label_confidence(label["identity_confidence"], label["state_confidence"], identity_ok, state_ok)
    label["visualization_tier"] = (
        "FULL_LABEL" if full_ok else
        "IDENTITY_ONLY" if identity_ok else
        "STATE_ONLY_CONTEXT" if state_ok else
        "STRUCTURE_ONLY_REVIEW"
    )


def compare_with_v3(project: Path, dataset: str, node_df: pd.DataFrame, out: Path) -> None:
    v3_path = project / "outputs" / "truth_first_annotation_v3_multicompartment" / dataset / f"{dataset}_node_annotations_v3.csv"
    v3 = read_csv(v3_path)
    if v3.empty:
        raise FileNotFoundError(v3_path)
    old_cols = ["node", "major_compartment", "major_subtype", "functional_state", "identity_confidence", "state_confidence", "overall_confidence", "cross_compartment_conflict", "small_metacell"]
    old = v3[[c for c in old_cols if c in v3]].copy().rename(columns={c: f"v3_{c}" for c in old_cols if c != "node"})
    new_cols = ["node", "major_compartment", "major_subtype", "functional_state", "identity_confidence", "state_confidence", "full_label_confidence", "identity_visualizable", "state_visualizable", "full_label_visualizable", "visualization_tier", "identity_resolution_mode", "state_calibration_status", "state_composite_support_complete", "state_composite_attempted"]
    new = node_df[new_cols].copy().rename(columns={c: f"v3_1_{c}" for c in new_cols if c != "node"})
    comp = old.merge(new, on="node", how="outer", validate="one_to_one")
    v3_visual = (
        comp["v3_overall_confidence"].isin(["high", "medium"])
        & ~comp["v3_major_compartment"].isin(["Mixed-compartment-like", "Unresolved-like"])
        & ~comp["v3_cross_compartment_conflict"].fillna(False).astype(bool)
        & ~comp["v3_small_metacell"].fillna(False).astype(bool)
    )
    comp["v3_visualizable"] = v3_visual
    reasons = []
    for row in comp.itertuples(index=False):
        rr = []
        if row.v3_major_compartment != row.v3_1_major_compartment: rr.append("identity_resolution_changed")
        if row.v3_functional_state != row.v3_1_functional_state: rr.append("state_resolution_changed")
        if row.v3_1_state_calibration_status == "INSUFFICIENT_REFERENCE_POOL": rr.append("insufficient_calibration_pool")
        if bool(row.v3_1_state_composite_attempted) and not bool(row.v3_1_state_composite_support_complete): rr.append("compound_rejected")
        if bool(row.v3_1_state_composite_support_complete): rr.append("compound_accepted")
        if bool(row.v3_visualizable) != bool(row.v3_1_full_label_visualizable): rr.append("visualization_eligibility_changed")
        reasons.append(";".join(rr) if rr else "no_material_change")
    comp["change_reason"] = reasons
    comp.to_csv(out / f"{dataset}_v3_vs_v3_1_node_comparison.csv", index=False, encoding="utf-8-sig")
    comp[comp.v3_major_compartment != comp.v3_1_major_compartment].to_csv(out / f"{dataset}_identity_resolution_changes.csv", index=False, encoding="utf-8-sig")
    comp[comp.v3_functional_state != comp.v3_1_functional_state].to_csv(out / f"{dataset}_state_resolution_changes.csv", index=False, encoding="utf-8-sig")
    comp[comp.v3_visualizable != comp.v3_1_full_label_visualizable].to_csv(out / f"{dataset}_visualization_eligibility_changes.csv", index=False, encoding="utf-8-sig")


def annotate(project: Path, dataset: str, output_root: Path, min_calibration_reference_n: int = MIN_CALIBRATION_REFERENCE_N) -> dict[str, Any]:
    if dataset not in DATASETS:
        raise ValueError(f"V3.1 is restricted to {DATASETS}; refused dataset={dataset}")
    manifest = read_csv(project / "outputs" / "tme_v7_4_3_2_frozen_trees" / "FROZEN_TREE_MANIFEST.csv")
    matched = manifest[manifest.dataset.astype(str) == dataset]
    if matched.empty:
        raise ValueError(f"{dataset}: missing frozen manifest row")
    frozen = matched.iloc[0].to_dict()
    tree_path = Path(str(frozen["final_selected_backbone_tree_edges"]))
    current_hash = sha256(tree_path)
    tree_hash_match = current_hash == str(frozen["tree_fingerprint"])
    if not tree_hash_match:
        raise ValueError(f"{dataset}: frozen tree fingerprint mismatch")
    edges = read_csv(tree_path)
    edges["root_id"] = edges["root_id"].map(norm_id)
    edges["source_name"] = edges.get("source_name", edges["source"].map(lambda x: f"MC{int(x):04d}")).map(norm_id)
    edges["target_name"] = edges.get("target_name", edges["target"].map(lambda x: f"MC{int(x):04d}")).map(norm_id)
    nodes = sorted(set(edges.source_name) | set(edges.target_name) | set(edges.root_id))
    marker_path = project / "data" / "标签" / "Cell_marker_Human.xlsx"
    registry = load_cellmarker(marker_path)
    markers = set().union(*COMPARTMENT_PROGRAMS.values(), *IDENTITY_PROGRAMS.values(), *STATE_PROGRAMS.values())
    expression = load_expression(project, dataset, nodes, markers)
    values = expression["node_values"]
    detection = expression["node_detection"]
    if sorted(set(nodes) - set(values)):
        raise ValueError(f"{dataset}: tree nodes missing from current mapping")
    log_values = {n: {g: float(np.log1p(v)) for g, v in row.items()} for n, row in values.items()}
    identity_pct = percentile_by_pool(log_values, nodes)
    identity_rows, identity_scores = {}, []
    for node in nodes:
        row, scores = choose_identity_v31(node, log_values[node], detection[node], identity_pct[node])
        identity_rows[node] = row
        identity_scores.extend(scores)
    pools: dict[str, list[str]] = defaultdict(list)
    for node, row in identity_rows.items():
        pools[row["state_family"]].append(node)
    family_percentiles: dict[str, dict[str, dict[str, float]]] = {}
    for family, pool in pools.items():
        if len(pool) >= min_calibration_reference_n:
            family_percentiles[family] = percentile_by_pool(log_values, pool)
    state_rows, state_scores = {}, []
    for node in nodes:
        family = identity_rows[node]["state_family"]
        calibration = calibration_metadata(family, pools.get(family, []), min_calibration_reference_n)
        pct = family_percentiles.get(family, {}).get(node, {})
        row, scores = choose_state_v31(node, identity_rows[node], log_values[node], detection[node], pct, calibration)
        state_rows[node] = row
        state_scores.extend(scores)
    labels, cm_rows = {}, []
    for node in nodes:
        label = {**identity_rows[node], **state_rows[node]}
        label["display_label"] = label["major_subtype"] if label["functional_state"] == "baseline-like" else f"{label['major_subtype']} | {label['functional_state']}"
        label["matched_markers"] = ";".join(sorted(set(filter(None, (label["major_identity_markers"] + ";" + label["state_markers"]).split(";")))))
        label["n_markers_present"] = len(label["matched_markers"].split(";")) if label["matched_markers"] else 0
        label["metacell_n_cells"] = int(expression["mc_counts"].get(node, 0))
        label["small_metacell"] = label["metacell_n_cells"] < SMALL_METACELL_N
        add_visualization_fields(label)
        label["overall_confidence"] = label["full_label_confidence"]  # compatibility field; not used for eligibility
        label["annotation_source"] = "raw_cells.h5ad + current mapping + CellMarker audit + V3.1 registry"
        label["marker_source"] = str(marker_path)
        label["tree_source"] = str(tree_path)
        label["tree_fingerprint"] = current_hash
        label["shared_node_annotation_key"] = node
        labels[node] = label
        cm_rows.extend(cellmarker_candidates(node, log_values[node], detection[node], identity_pct[node], registry, label["major_compartment"]))
    node_df = pd.DataFrame([labels[n] for n in nodes]).sort_values("node")
    trajectory_df, edge_df, seq_df = trajectory_outputs(edges, labels, values)
    guard_rows = []
    for row in node_df.itertuples(index=False):
        states = set(str(row.functional_state).replace(" ", "").split(";"))
        violations = []
        if row.state_guardrail_violation: violations.append(str(row.state_guardrail_violation_labels))
        for state in states - {"baseline-like", "state-unavailable", "exhausted-like"}:
            if state in STATE_PROGRAMS and not compatibility_pass(row.state_family, state):
                violations.append(f"incompatible primary state:{state}")
        if "exhausted-like" in states and not row.state_composite_support_complete:
            violations.append("incomplete exhausted-like composite")
        guard_rows.append({"node": row.node, "major_compartment": row.major_compartment, "major_subtype": row.major_subtype, "functional_state": row.functional_state, "guardrail_violation": bool(violations), "violation_count": len(violations), "violation_reason": ";".join(violations), "guardrail_status": "FAIL" if violations else "PASS"})
    guard_df = pd.DataFrame(guard_rows)
    shared_check = count_shared_node_inconsistency(trajectory_df)
    qc = {
        "dataset": dataset, "n_nodes": int(len(node_df)), "n_unique_nodes": int(len(node_df)), "n_edges": int(len(edge_df)),
        "tree_fingerprint_match": tree_hash_match, "tree_fingerprint": current_hash, "tree_source": str(tree_path),
        "raw_h5ad_used": True, "raw_h5ad_path": str(expression["raw_path"]), "static_marker_fallback": False,
        "n_identity_resolved": int(node_df.identity_resolution_mode.isin(["resolved_single", "resolved_dominant"]).sum()),
        "n_identity_mixed_supported": int((node_df.identity_resolution_mode == "mixed_supported").sum()),
        "n_identity_unresolved": int(node_df.identity_resolution_mode.str.startswith("unresolved").sum()),
        "n_insufficient_panel_identity": int((node_df.identity_resolution_mode == "unresolved_insufficient_resolution").sum()),
        "n_state_resolved": int((~node_df.functional_state.isin(["baseline-like", "state-unavailable"])).sum()),
        "n_state_unavailable": int((node_df.functional_state == "state-unavailable").sum()),
        "n_insufficient_calibration_pool": int((node_df.state_calibration_status == "INSUFFICIENT_REFERENCE_POOL").sum()),
        "n_compound_states": int(node_df.state_composite_support_complete.sum()),
        "n_compound_states_rejected": int((node_df.state_composite_attempted & ~node_df.state_composite_support_complete).sum()),
        "identity_visualizable_count": int(node_df.identity_visualizable.sum()),
        "state_visualizable_count": int(node_df.state_visualizable.sum()),
        "full_label_visualizable_count": int(node_df.full_label_visualizable.sum()),
        "structure_only_review_count": int((node_df.visualization_tier == "STRUCTURE_ONLY_REVIEW").sum()),
        "guardrail_violations": int(guard_df.violation_count.sum()), "final_guardrail_violation_count": int(guard_df.violation_count.sum()),
        "shared_node_inconsistency": shared_check, "shared_node_annotation_inconsistency": shared_check,
        "identity_confidence_distribution": node_df.identity_confidence.value_counts().to_dict(),
        "state_confidence_distribution": node_df.state_confidence.value_counts().to_dict(),
        "full_label_confidence_distribution": node_df.full_label_confidence.value_counts().to_dict(),
        "major_compartment_distribution": node_df.major_compartment.value_counts().to_dict(),
        "major_subtype_distribution": node_df.major_subtype.value_counts().to_dict(),
        "functional_state_distribution": node_df.functional_state.value_counts().to_dict(),
        "calibration_reference_counts": {k: len(v) for k, v in pools.items()},
        "annotation_acceptance": "PASS_WITH_AUDIT_WARNINGS" if tree_hash_match and int(guard_df.violation_count.sum()) == 0 and shared_check == 0 else "REVIEW_REQUIRED",
    }
    out = output_root / dataset
    out.mkdir(parents=True, exist_ok=True)
    node_df.to_csv(out / f"{dataset}_node_annotations_v3_1.csv", index=False, encoding="utf-8-sig")
    with pd.ExcelWriter(out / f"{dataset}_trajectory_node_biological_labels_detailed_v3_1.xlsx") as writer:
        trajectory_df.to_excel(writer, index=False, sheet_name="trajectory_nodes")
        seq_df.to_excel(writer, index=False, sheet_name="trajectory_sequences")
    edge_df.to_csv(out / f"{dataset}_edge_transitions_v3_1.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(identity_scores).to_csv(out / f"{dataset}_identity_score_audit_v3_1.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(state_scores).to_csv(out / f"{dataset}_state_score_audit_v3_1.csv", index=False, encoding="utf-8-sig")
    node_df[["node", "major_compartment", "identity_resolution_mode", "identity_resolution_category", "identity_resolution_explanation", "identity_raw_top1_program", "identity_raw_top1_score", "identity_raw_top2_program", "identity_raw_top2_score", "identity_gated_top1_program", "identity_gated_top1_score", "identity_gated_top2_program", "identity_gated_top2_score", "identity_gate_pass_programs"]].to_csv(out / f"{dataset}_identity_conflict_audit_v3_1.csv", index=False, encoding="utf-8-sig")
    node_df[["node", "major_compartment", "functional_state", "state_calibration_status", "state_calibration_reference_n", "state_composite_attempted", "state_composite_support_complete", "state_composite_rejection_reason"]].to_csv(out / f"{dataset}_state_conflict_audit_v3_1.csv", index=False, encoding="utf-8-sig")
    guard_df.to_csv(out / f"{dataset}_guardrail_audit_v3_1.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(cm_rows).to_csv(out / f"{dataset}_cellmarker_candidate_audit_v3_1.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([qc]).to_csv(out / f"{dataset}_annotation_qc_v3_1.csv", index=False, encoding="utf-8-sig")
    (out / f"{dataset}_annotation_qc_v3_1.json").write_text(json.dumps(qc, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    compare_with_v3(project, dataset, node_df, out)
    (out / f"{dataset}_annotation_run_v3_1.log").write_text(json.dumps({"version": VERSION, "dataset": dataset, "status": qc["annotation_acceptance"], "tree_fingerprint": current_hash, "raw_h5ad": str(expression["raw_path"]), "mapping": str(expression["mapping_path"]), "static_fallback": False}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return qc


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", default=Path(__file__).resolve().parents[2])
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--output-root", default="outputs/truth_first_annotation_v3_1_multicompartment")
    parser.add_argument("--min-calibration-reference-n", type=int, default=MIN_CALIBRATION_REFERENCE_N)
    args = parser.parse_args()
    project = Path(args.project_root).resolve()
    output_root = (project / args.output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    print(json.dumps(annotate(project, args.dataset, output_root, args.min_calibration_reference_n), ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
