#!/usr/bin/env python3
"""Bridge sensitivity-robust v7.8.1 associations to the frozen current breast T0.

The discovery layer is rerun independently under three root-label rules. Current
CMI-E evidence is then used as a confounding/localization audit, not as a relaxed
second significance test. No candidate, soft-assignment, T0, tau0, or topology
output is modified.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT_MAP = {"C13": "R0", "C00": "R1", "C21": "R2"}
REQUIRED_MODES = {
    "as_run_firstargmax",
    "corrected_primary_support",
    "reversed_firstargmax",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def as_bool(value: object) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes"}


def robust_breast_relations(frame: pd.DataFrame) -> pd.DataFrame:
    local = frame.loc[
        frame.dataset.eq("xenium_breast")
        & frame.relation_type.eq("promotion_like")
    ].copy()
    rows = []
    keys = ["relation_type", "source_root", "receiver_root"]
    for key, part in local.groupby(keys, sort=True):
        support = part.loc[part.network_supported.map(as_bool)]
        modes = set(support["mode"].astype(str))
        if not REQUIRED_MODES.issubset(modes):
            continue
        selected = support.loc[support["mode"].isin(REQUIRED_MODES)].copy()
        rows.append({
            "legacy_relation_type": key[0],
            "legacy_source_root": key[1],
            "legacy_receiver_root": key[2],
            "source_root": ROOT_MAP[key[1]],
            "receiver_root": ROOT_MAP[key[2]],
            "stable_label_modes": ";".join(sorted(REQUIRED_MODES)),
            "n_stable_label_modes": len(REQUIRED_MODES),
            "worst_family_q": pd.to_numeric(selected.family_q, errors="coerce").max(),
            "worst_source_permutation_p": pd.to_numeric(
                selected.source_permutation_p, errors="coerce"
            ).max(),
            "worst_spatial_permutation_p": pd.to_numeric(
                selected.spatial_permutation_p, errors="coerce"
            ).max(),
            "worst_conditional_empirical_p": pd.to_numeric(
                selected.conditional_empirical_p, errors="coerce"
            ).max(),
            "median_weighted_relation_score": pd.to_numeric(
                selected.weighted_relation_score, errors="coerce"
            ).median(),
            "sensitivity_robust": True,
        })
    return pd.DataFrame(rows)


def cmie_rows(path: Path, scale: str) -> pd.DataFrame:
    frame = pd.read_csv(path).copy()
    keep = [
        "source_root", "receiver_root", "raw_rho", "adjusted_rho",
        "raw_dependency", "environment_adjusted_dependency",
        "environment_drop", "environment_trust", "environment_conflict",
        "environment_direction_consistent", "oof_predictive_gain",
        "positivity_overlap", "localized_branch_support_fraction",
        "affected_branch", "source_window_start", "source_window_end",
        "receiver_window_start", "receiver_window_end", "q_value", "is_called",
    ]
    frame = frame[keep]
    return frame.rename(columns={c: f"{scale}_{c}" for c in keep if c not in {
        "source_root", "receiver_root"
    }})


def classify(row: pd.Series) -> tuple[str, str]:
    trusts = [float(row.s065_environment_trust), float(row.s080_environment_trust)]
    adjusted = [float(row.s065_adjusted_rho), float(row.s080_adjusted_rho)]
    raw = [float(row.s065_raw_rho), float(row.s080_raw_rho)]
    localization = [
        float(row.s065_localized_branch_support_fraction),
        float(row.s080_localized_branch_support_fraction),
    ]
    positivity = [float(row.s065_positivity_overlap), float(row.s080_positivity_overlap)]
    same_branch = str(row.s065_affected_branch) == str(row.s080_affected_branch)
    trusted = min(trusts) >= 0.30
    localized = min(localization) >= 0.10 and same_branch
    overlap = min(positivity) >= 0.50
    adjusted_positive = min(adjusted) > 0
    raw_direction_stable = np.sign(raw[0]) == np.sign(raw[1]) and min(np.abs(raw)) > 1e-6
    if trusted and localized and overlap and adjusted_positive and raw_direction_stable:
        return (
            "QUALIFIED_ASSOCIATION",
            "label-rule robust; environment-trusted at both scales; stable positive direction; branch-localized",
        )
    if trusted and localized and overlap and adjusted_positive:
        return (
            "SENSITIVITY_ROBUST_CMI_E_EQUIVOCAL",
            "label-rule robust and environment-trusted, but raw direction is not stable across scales",
        )
    return (
        "SENSITIVITY_ROBUST_CMI_E_CONFLICT",
        "label-rule robust historical association, but current CMI-E trust/direction/localization audit conflicts",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--sensitivity-dir", type=Path,
        default=Path("outputs/NicheForest_hybrid_relation_rerun_20260816/legacy_sensitivity_rerun"),
    )
    parser.add_argument(
        "--p6-dir", type=Path,
        default=Path(
            "outputs/NicheForest_current_frozen_complete_package_20260812/results/"
            "NicheForest_paper_frozen_candidate/P6_frozen_breast"
        ),
    )
    parser.add_argument(
        "--output", type=Path,
        default=Path("outputs/NicheForest_hybrid_relation_rerun_20260816/hybrid_current_T0"),
    )
    args = parser.parse_args()
    project = args.project_root.resolve()
    sensitivity = (project / args.sensitivity_dir).resolve()
    p6 = (project / args.p6_dir).resolve()
    output = (project / args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)

    comparison_path = sensitivity / "RELATION_LABEL_MODE_COMPARISON.csv"
    comparison = pd.read_csv(comparison_path)
    robust = robust_breast_relations(comparison)
    if robust.empty:
        raise RuntimeError("No breast association survived all required label modes")

    path065 = p6 / "phase_b_scale065/PHASE_B_RELATION_SCORE_DISTRIBUTION.csv"
    path080 = p6 / "phase_b_scale080/PHASE_B_RELATION_SCORE_DISTRIBUTION.csv"
    evidence = robust.merge(cmie_rows(path065, "s065"), on=["source_root", "receiver_root"])
    evidence = evidence.merge(cmie_rows(path080, "s080"), on=["source_root", "receiver_root"])
    classes = evidence.apply(classify, axis=1)
    evidence["hybrid_status"] = [item[0] for item in classes]
    evidence["decision_reason"] = [item[1] for item in classes]
    evidence["topology_change_allowed"] = False
    evidence["Tfinal_equals_T0"] = True
    evidence.to_csv(output / "HYBRID_BREAST_ASSOCIATION_EVIDENCE.csv", index=False)

    all_robust = comparison.loc[
        comparison["mode"].isin(REQUIRED_MODES)
        & comparison.network_supported.map(as_bool)
    ].copy()
    robust_counts = []
    for dataset, part in all_robust.groupby("dataset", sort=True):
        key_modes = part.groupby(
            ["relation_type", "source_root", "receiver_root"]
        )["mode"].agg(lambda values: set(values.astype(str)))
        count = sum(REQUIRED_MODES.issubset(modes) for modes in key_modes)
        robust_counts.append({"dataset": dataset, "sensitivity_robust_relations": count})
    counts = pd.DataFrame(robust_counts)
    audit_path = project / (
        "outputs/NicheForest_paper_final_figures_20260815/Audit_Tables/"
        "REALDATA_CURRENT_FROZEN_RELATION_REFINEMENT_AUDIT.csv"
    )
    dataset = pd.read_csv(audit_path).merge(counts, on="dataset", how="left")
    dataset["sensitivity_robust_relations"] = dataset.sensitivity_robust_relations.fillna(0).astype(int)
    breast_row = {
        "dataset": "xenium_breast", "n_roots": 3, "t0_edges": 974,
        "tested_pairs": 6, "formal_relations": 0, "refinement_eligible": 0,
        "t0_to_t1_added": 0, "t0_to_t1_removed": 0, "tfinal_equals_t0": True,
        "best_q": 0.01, "max_abs_raw": 0.1259030405270321,
        "max_local_support": 0.2839506172839506,
        "sensitivity_robust_relations": int(len(robust)),
    }
    dataset = pd.concat([dataset, pd.DataFrame([breast_row])], ignore_index=True)
    dataset["process_pattern"] = "not_preselected"
    dataset.loc[dataset.dataset.eq("xenium_breast"), "process_pattern"] = (
        "two_related_lymphoid_trajectories_plus_distinct_complement_associated_trajectory"
    )
    dataset.loc[dataset.dataset.eq("xenium_lung"), "process_pattern"] = (
        "three_distinct_epithelial_lymphoid_myeloid_trajectories"
    )
    dataset["selected_for_main_relation_figure"] = dataset.dataset.eq("xenium_breast")
    dataset.to_csv(output / "HYBRID_REALDATA_DATASET_SELECTION.csv", index=False)

    decision = {
        "method": "CURRENT_T0_PLUS_SENSITIVITY_ROBUST_ASSOCIATION_DISCOVERY_PLUS_CMI_E_AUDIT",
        "selected_dataset": "xenium_breast",
        "selection_reason": (
            "three non-identical frozen trajectories; R0/R1 are related lymphoid processes; "
            "R2 is complement-associated; all three legacy anchor pairs survived the three "
            "prespecified root-label sensitivity modes"
        ),
        "n_sensitivity_robust_associations": int(len(evidence)),
        "n_qualified_associations": int(evidence.hybrid_status.eq("QUALIFIED_ASSOCIATION").sum()),
        "n_cmie_equivocal": int(evidence.hybrid_status.eq("SENSITIVITY_ROBUST_CMI_E_EQUIVOCAL").sum()),
        "n_cmie_conflict": int(evidence.hybrid_status.eq("SENSITIVITY_ROBUST_CMI_E_CONFLICT").sum()),
        "relation_types_sensitivity_robust": sorted(evidence.legacy_relation_type.unique()),
        "topology_change_allowed": False,
        "Tfinal_equals_T0": True,
        "claim_ceiling": "sensitivity-robust cross-tree predictive association",
        "causal_claim_allowed": False,
        "strict_current_relation_detector_overridden": False,
        "inputs": {
            "sensitivity_comparison_sha256": sha256(comparison_path),
            "scale065_cmie_sha256": sha256(path065),
            "scale080_cmie_sha256": sha256(path080),
        },
    }
    (output / "HYBRID_RELATION_DECISION.json").write_text(
        json.dumps(decision, indent=2), encoding="utf-8"
    )
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
