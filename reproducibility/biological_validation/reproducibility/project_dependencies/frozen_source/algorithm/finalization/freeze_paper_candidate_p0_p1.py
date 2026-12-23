#!/usr/bin/env python3
"""Freeze the T0-primary paper candidate and audit existing evidence assets."""

from __future__ import annotations

import csv
import hashlib
import json
import platform
import shutil
import sys
from pathlib import Path

import importlib.metadata as metadata


REPO = Path(__file__).resolve().parents[2]
SOURCE = REPO / "outputs" / "NicheForest_paper_candidate_method"
OUTPUT = REPO / "outputs" / "NicheForest_paper_frozen_candidate"
DEV = REPO / "algorithm" / "experimental" / "final_tree_method_development"
GOLD = REPO / "algorithm" / "experimental" / "cross_trajectory_gold_standard"
PERTURB = (
    REPO
    / "outputs"
    / "final_tree_method_development"
    / "phase_f_v1_perturbmap_silver_standard"
)
LOCKED = (
    REPO
    / "outputs"
    / "final_tree_method_development"
    / "phase_e_v3_locked_benchmark"
)

CONFIRMATION_SEEDS = [
    {"replicate": 31, "seed": 7142371},
    {"replicate": 32, "seed": 7143380},
    {"replicate": 33, "seed": 7144389},
    {"replicate": 34, "seed": 7145398},
    {"replicate": 35, "seed": 7146407},
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write empty table: {path}")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def package_version(name: str) -> str:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "not_installed"


def copy_candidate_assets() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for source in sorted(SOURCE.iterdir()):
        if source.is_file() and source.name != "SHA256_MANIFEST.csv":
            shutil.copy2(source, OUTPUT / source.name)


def write_scope_lock() -> None:
    text = """# NicheForest frozen paper-candidate scope

## Primary trajectory object

The branch-scale `T0` is the primary trajectory object for baseline comparison,
multi-tree biological interpretation and multi-tree versus single-tree analysis.
`T1_full` and `Tfinal` are secondary sensitivity objects used only to audit the
optional local correction and pruning stages.

## Frozen method order

Candidate -> soft assignment -> T0 -> tau0 -> CMI-E evidence -> multiscale
cross-trajectory association -> optional candidate-legal local correction ->
T1_full -> tau1 -> pruning -> Tfinal.

## Claim hierarchy

1. Candidate, soft decomposition and branch-scale T0 are the core trajectory method.
2. CMI-E supports an environment-adjusted evidence channel, not causal identification.
3. The relation detector is high-specificity, abstention-enabled and low-recall.
4. Relation-conditioned rewiring is an optional conservative local correction.
5. Causal topology recovery is not supported because the locked Phase C oracle gate failed.

## Frozen-analysis rules

- Do not tune gamma, FDR, support thresholds, generator or topology operators.
- Do not use Tfinal as the primary comparator against public trajectory methods.
- Freeze breast T0 and step boundaries before enrichment or negative-control results are read.
- Construction-gene enrichment is post hoc interpretation, not independent validation.
- A significant relation may abstain from rewiring.
- Only implementation or data-mapping bugs permit a rerun with changed code.
"""
    (OUTPUT / "METHOD_SCOPE_LOCK.md").write_text(text, encoding="utf-8")


def write_baseline_contract() -> None:
    rows = [
        {
            "comparison_tier": "PRIMARY",
            "method": "current branch-scale T0",
            "root_contract": "fixed roots shared with root-conditioned MSF",
            "trajectory_object": "T0",
            "forest_metrics": "eligible",
            "root_F1": "not scored; roots supplied",
            "role": "proposed core method",
        },
        {
            "comparison_tier": "PRIMARY",
            "method": "root-conditioned MSF",
            "root_contract": "same fixed roots as current T0",
            "trajectory_object": "root-conditioned MSF",
            "forest_metrics": "eligible",
            "root_F1": "not scored; roots supplied",
            "role": "main ablation baseline",
        },
        {
            "comparison_tier": "CONTEXTUAL",
            "method": "global MSF/MST",
            "root_contract": "native root-free topology; root metrics N/A",
            "trajectory_object": "native output",
            "forest_metrics": "capability-aware",
            "root_F1": "N/A",
            "role": "simple global baseline",
        },
        {
            "comparison_tier": "CONTEXTUAL",
            "method": "PAGA+DPT",
            "root_contract": "native DPT requires an iroot; supplied only in root-conditioned lane",
            "trajectory_object": "native PAGA graph plus DPT",
            "forest_metrics": "only metrics represented by native output",
            "root_F1": "N/A when root supplied",
            "role": "public contextual baseline",
        },
        {
            "comparison_tier": "CONTEXTUAL",
            "method": "CellRank-on-DPT",
            "root_contract": "DPT root supplied; label must disclose pseudotime dependency",
            "trajectory_object": "PseudotimeKernel/GPCCA over DPT",
            "forest_metrics": "only metrics represented by native output",
            "root_F1": "N/A when root supplied",
            "role": "public contextual baseline; not independent pseudotime",
        },
        {
            "comparison_tier": "CONTEXTUAL",
            "method": "Palantir",
            "root_contract": "Palantir early_cell supplied in root-conditioned lane",
            "trajectory_object": "native pseudotime and fate probabilities",
            "forest_metrics": "explicit graph topology N/A",
            "root_F1": "N/A when early cell supplied",
            "role": "public contextual baseline",
        },
        {
            "comparison_tier": "CONTEXTUAL",
            "method": "stLearn",
            "root_contract": "stLearn root cluster supplied in root-conditioned lane",
            "trajectory_object": "native spatial trajectory pseudotime",
            "forest_metrics": "only metrics represented by native output",
            "root_F1": "N/A when root supplied",
            "role": "public spatial contextual baseline",
        },
        {
            "comparison_tier": "CONTEXTUAL",
            "method": "Slingshot",
            "root_contract": "start cluster only if native interface and R runtime are available",
            "trajectory_object": "native lineages and curve pseudotime",
            "forest_metrics": "capability-aware",
            "root_F1": "N/A when start cluster supplied",
            "role": "excluded until an R runtime is available",
        },
    ]
    write_csv(OUTPUT / "BASELINE_COMPARISON_CONTRACT.csv", rows)


def write_multiseed_preregistration() -> None:
    preregistration = {
        "version": "NICHEFOREST_MULTI_SEED_CONFIRMATION_V1",
        "frozen_before_execution": True,
        "replicates": CONFIRMATION_SEEDS,
        "n_core_scenarios_per_seed": 30,
        "phases_to_run": ["A", "B", "D"],
        "phase_c_run": False,
        "primary_comparison": "current branch-scale T0 versus root-conditioned MSF",
        "primary_endpoints": {
            "T0": [
                "branch_ARI_rootwise",
                "topology_F1",
                "pseudotime_spearman",
                "candidate_legality",
                "root_support_connected",
            ],
            "relation": ["event_precision", "null_false_call_rate"],
            "correction": [
                "negative_topology_gain_rate",
                "null_false_rewire_rate",
                "illegal_edge_rate",
                "disconnection_rate",
                "cycle_rate",
                "upstream_violation_rate",
            ],
        },
        "secondary_endpoints": [
            "event_recall",
            "affected_branch_accuracy",
            "abstention_rate",
            "positive_topology_gain_rate",
            "total_topology_gain",
        ],
        "pass_rules": {
            "core_T0_integrity": (
                "candidate legality, acyclicity and root-support connectivity must each be 100%"
            ),
            "core_T0_increment": (
                "paired current-T0 minus root-conditioned-MSF Branch ARI must have a "
                "two-sided seed-cluster bootstrap 95% CI excluding 0 on the positive side; "
                "topology F1 and pseudotime are co-primary no-harm endpoints with lower CI >= -0.05"
            ),
            "relation_qualified_pass": (
                "pooled event precision >= 0.60 and null false-call rate <= 0.05; "
                "recall is reported without a pass threshold"
            ),
            "local_correction_safety": (
                "negative topology-gain rate <= 0.05, null false-rewire rate <= 0.05, "
                "and illegal/disconnected/cyclic/upstream-violation rates all equal 0"
            ),
        },
        "reporting": [
            "all scenarios and seeds retained",
            "per-seed and per-scenario results",
            "mean, median, seed-cluster bootstrap 95% CI and failure rate",
            "no threshold or method changes after results are observed",
        ],
    }
    (OUTPUT / "MULTISEED_CONFIRMATION_PREREGISTRATION.json").write_text(
        json.dumps(preregistration, indent=2), encoding="utf-8"
    )
    write_csv(OUTPUT / "MULTISEED_CONFIRMATION_SEEDS.csv", CONFIRMATION_SEEDS)


def write_biology_contract() -> None:
    rows = [
        {
            "evidence_class": "independent_validation",
            "source": "Hallmark/Reactome/GO and predeclared external signatures",
            "construction_genes_allowed": False,
            "assignment_frozen": True,
            "allowed_interpretation": "external functional coherence",
        },
        {
            "evidence_class": "independent_validation",
            "source": "cell-type composition and spatial coordinates",
            "construction_genes_allowed": "not_applicable",
            "assignment_frozen": True,
            "allowed_interpretation": "composition/spatial coherence",
        },
        {
            "evidence_class": "post_hoc_interpretation",
            "source": "markers/program genes used during T0 construction",
            "construction_genes_allowed": True,
            "assignment_frozen": True,
            "allowed_interpretation": "interpretation only; not independent validation",
        },
        {
            "evidence_class": "leave_construction_genes_out_sensitivity",
            "source": "DEG/enrichment/signature analysis after removing construction genes",
            "construction_genes_allowed": False,
            "assignment_frozen": True,
            "allowed_interpretation": "sensitivity of downstream biological conclusions",
        },
    ]
    write_csv(OUTPUT / "BIOLOGICAL_VALIDATION_CONTRACT.csv", rows)


def audit_assets() -> list[dict[str, object]]:
    stage_ablation = SOURCE / "FINAL_STAGE_ABLATION.csv"
    perturb_summary = PERTURB / "PHASE_F_PERTURBMAP_SUMMARY.csv"
    assets = [
        ("candidate_method_package", SOURCE, True, "reuse", "candidate package exists"),
        ("locked_phase_A_D_grid", LOCKED, True, "reuse", "replicate 25 evidence exists"),
        ("M0_M6_stage_ablation", stage_ablation, True, "reuse_then_gap_check", "30 cases x M0-M6"),
        ("Perturb-map_lesion_summary", perturb_summary, True, "reuse", "lesion/mouse/section/CI present"),
        (
            "current_T0_public_benchmark",
            SOURCE / "FINAL_CURRENT_METHOD_BASELINE_BENCHMARK.csv",
            False,
            "must_run_after_P2",
            "old public benchmark is context-only",
        ),
        (
            "frozen_breast_current_pipeline",
            SOURCE / "FINAL_BREAST_FROZEN_T0.csv",
            False,
            "must_run_later",
            "old C13/C21 outputs cannot be promoted to current frozen result",
        ),
        (
            "multi_tree_independent_biology",
            SOURCE / "FINAL_MULTITREE_BIOLOGICAL_VALIDATION.csv",
            False,
            "must_run_later",
            "independent enrichment and construction-gene sensitivity absent",
        ),
        (
            "formal_final_runner",
            REPO / "algorithm" / "run_nicheforest_paper_final.py",
            False,
            "create_at_P12",
            "candidate runner exists; final runner intentionally not frozen yet",
        ),
    ]
    rows = []
    for name, path, expected, action, note in assets:
        exists = path.exists()
        rows.append(
            {
                "asset": name,
                "path": str(path),
                "exists": exists,
                "expected_now": expected,
                "audit_status": "PASS" if exists == expected else "REVIEW",
                "action": action,
                "note": note,
            }
        )
    return rows


def write_layered_decision_template() -> None:
    canonical = OUTPUT / "PAPER_READY_DECISION.json"
    if canonical.exists():
        shutil.copy2(canonical, OUTPUT / "PAPER_READY_DECISION_LEGACY_STRICT.json")
    decision = {
        "decision_schema": "NICHEFOREST_LAYERED_PAPER_READY_V1",
        "core_trajectory_method": "PENDING_CURRENT_T0_BASELINE_AND_MULTI_SEED",
        "cross_trajectory_association": "QUALIFIED_PASS_SINGLE_LOCKED_SEED",
        "optional_local_correction": "SAFE_LOCAL_CORRECTION_SINGLE_LOCKED_SEED",
        "causal_topology_recovery": "NOT_SUPPORTED",
        "biological_validation": "PENDING",
        "real_data_validation": "PARTIAL_PERTURBMAP_PASS_BREAST_PENDING",
        "reproducibility": "PENDING_FINAL_CLEAN_RERUN",
        "paper_ready": "PENDING",
        "paper_ready_rule": (
            "core trajectory PASS AND biological validation acceptable AND real-data "
            "validation acceptable AND reproducibility PASS"
        ),
        "secondary_modules_need_not_all_pass": True,
    }
    payload = json.dumps(decision, indent=2)
    canonical.write_text(payload, encoding="utf-8")
    (OUTPUT / "PAPER_READY_DECISION_LAYERED.json").write_text(payload, encoding="utf-8")


def write_environment() -> None:
    rows = [
        {"component": "python", "version": platform.python_version()},
        {"component": "platform", "version": platform.platform()},
    ]
    for package in (
        "numpy",
        "scipy",
        "pandas",
        "anndata",
        "scanpy",
        "cellrank",
        "palantir",
        "stlearn",
        "scvelo",
    ):
        rows.append({"component": package, "version": package_version(package)})
    write_csv(OUTPUT / "P0_ENVIRONMENT_SNAPSHOT.csv", rows)


def write_manifest() -> None:
    paths = [
        REPO / "algorithm" / "run_nicheforest_paper_candidate.py",
        DEV / "run_phase_a_case_v7_state_constrained_fine.py",
        DEV / "diagnose_phase_a_hierarchical_v10.py",
        DEV / "run_phase_b_multichannel_detector_v6.py",
        DEV / "run_phase_b_multiscale_consensus_v1.py",
        DEV / "run_phase_d_inferred_refinement_v3.py",
        DEV / "run_phase_d_stage_ablation_v1.py",
        DEV / "run_phase_f_perturbmap_silver_standard_v1.py",
        GOLD / "protocol_v1" / "CORE_SCENARIOS_V1.csv",
        GOLD / "protocol_v1" / "CORE_SEEDS_V1.csv",
    ]
    paths.extend(sorted(path for path in OUTPUT.iterdir() if path.is_file()))
    rows = []
    for path in paths:
        if path.exists() and path.name != "P0_P1_SHA256_MANIFEST.csv":
            rows.append(
                {
                    "path": str(path.relative_to(REPO)),
                    "sha256": sha256(path),
                    "bytes": path.stat().st_size,
                }
            )
    write_csv(OUTPUT / "P0_P1_SHA256_MANIFEST.csv", rows)


def main() -> None:
    if not SOURCE.exists():
        raise FileNotFoundError(SOURCE)
    copy_candidate_assets()
    write_scope_lock()
    write_baseline_contract()
    write_multiseed_preregistration()
    write_biology_contract()
    write_csv(OUTPUT / "P1_ASSET_AUDIT.csv", audit_assets())
    write_layered_decision_template()
    write_environment()
    write_manifest()
    result = {
        "status": "complete",
        "scope": "P0_P1_ONLY",
        "output": str(OUTPUT),
        "primary_trajectory_object": "T0",
        "long_benchmarks_started": False,
        "confirmation_seeds_frozen": CONFIRMATION_SEEDS,
    }
    (OUTPUT / "P0_P1_STATUS.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
