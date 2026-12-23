#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[2])
    args = parser.parse_args()
    output = args.project_root.resolve() / "outputs" / "v7_11_1_validation_suite"

    gamma = pd.read_csv(output / "01_GAMMA_CLIPPING_SENSITIVITY.csv")
    branch = pd.read_csv(output / "03_EVENT_BRANCH_CONSEQUENCE_RETENTION.csv")
    stages = pd.read_csv(output / "04_STAGE_TRANSITION_CONSEQUENCES.csv")
    positivity = pd.read_csv(output / "05_POSITIVITY_OVERLAP_DIAGNOSTIC.csv")
    reverse = pd.read_csv(output / "07_FORWARD_REVERSE_PLACEBO.csv")
    pseudo = pd.read_csv(output / "09_PSEUDO_ROOT_NEGATIVE_CONTROL_SUMMARY.csv")
    confounding = pd.read_csv(output / "10_UNMEASURED_CONFOUNDING_SENSITIVITY.csv")
    bootstrap = pd.read_csv(output / "12_SPATIAL_BLOCK_BOOTSTRAP_SUMMARY.csv")
    simulation = pd.read_csv(output / "13_KNOWN_CAUSAL_STRUCTURE_SIMULATION.csv")
    crossfit = pd.read_csv(output / "14_BREAST_CROSSFIT_NEGATIVE_CONTROL_SUMMARY.csv")
    feasibility = pd.read_csv(output / "15_VALIDATION_FEASIBILITY_MATRIX.csv")

    assumptions = pd.DataFrame(
        [
            ("causal estimand", "not_identified", "predictive program gain and topology response are defined, but no intervention contrast is defined", "define intervention on source exposure/program and receiver outcome"),
            ("consistency", "not_established", "observed ligand-root exposure is heterogeneous and not a unique treatment", "well-defined perturbation dose and treatment version"),
            ("positivity", "failed", "all three exposure IQRs are zero and propensity histogram overlap is below 0.5", "more exposed and unexposed neighborhoods across comparable covariate strata"),
            ("conditional exchangeability", "not_established", "tau0, library size and spatial coordinates were adjusted; unmeasured TME state remains plausible", "richer preregistered confounders or randomized/quasi-random intervention"),
            ("interference/exposure mapping", "partial", "adjacency-weighted source exposure defines a local interference mapping", "validated radius/kernel and sensitivity to alternative interference neighborhoods"),
            ("temporal precedence", "not_established", "tau0 is structural pseudotime rather than observed longitudinal time", "serial sampling or perturbation before/after measurements"),
            ("measurement validity", "partial", "exact cell-to-metacell mapping was rerun, but program specificity controls failed", "independent program assays and alternative validated signatures"),
            ("model specification", "partial", "spatial-block crossfit, permutations and known-structure simulation passed predictive checks", "nonlinear/preregistered estimators and nested relation-selection crossfit"),
            ("independent replication", "failed_for_breast", "only one breast section is available", "multiple independent patients and sections"),
        ],
        columns=["assumption", "status", "current_evidence", "requirement_to_satisfy"],
    )
    assumptions.to_csv(output / "16_CAUSAL_IDENTIFICATION_ASSUMPTION_AUDIT.csv", index=False)

    c13 = gamma[gamma.root_cluster == "C13"].copy()
    branch_c13 = branch[branch.event_id == "C13:E0"].iloc[0]
    decision = {
        "causal_claim_allowed": False,
        "quasi_causal_upgrade_allowed": False,
        "supported_claim": "confounding-aware spatially predictive cross-trajectory association",
        "gamma_relation_identity_stable": c13.relation_identity.nunique() == 1,
        "gamma_changed_edge_pair_range": [int(c13.changed_edge_pairs.min()), int(c13.changed_edge_pairs.max())],
        "gamma_all_structural_constraints_pass": bool(
            (c13.upstream_violations == 0).all()
            and (c13.candidate_missing_edges == 0).all()
            and c13.component_count_same.all()
            and (c13.cycle_excess == 0).all()
        ),
        "gamma_035_is_stability_plateau": False,
        "C13_branch_consequence_retained_after_pruning": bool(branch_c13.branch_level_consequence_retained),
        "C13_branch_consequence_retention_fraction": float(branch_c13.branch_consequence_retention_fraction),
        "positivity_passed_relations": int(positivity.positivity_diagnostic_pass.sum()),
        "balance_passed_relations": int(positivity.balance_diagnostic_pass.sum()),
        "reverse_forward_stronger_relations": int(reverse.forward_stronger_than_reverse.sum()),
        "pseudo_root_passed_relations": int(pseudo.pseudo_root_control_pass.sum()),
        "matched_random_signature_passed_relations": int((crossfit.matched_random_signature_p < 0.05).sum()),
        "median_loo_branch_stability": float(crossfit.loo_branch_stability.median()),
        "spatial_block_bootstrap_stable_relations": int((bootstrap.predictive_gain_recurrence >= 0.90).sum()),
        "main_blockers": [
            "sparse exposure and failed positivity overlap",
            "two of three pseudo-root controls failed",
            "reverse-direction predictive gains remain non-negligible",
            "matched random signatures equal or exceed observed branch effects",
            "single breast section without patient-level replication",
            "no perturbation or longitudinal intervention",
        ],
    }
    (output / "VALIDATION_DECISION.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")

    report = f"""# v7.11.1 validation report

## Decision

The validation suite does **not** support a causal or quasi-causal upgrade. The
formal claim remains: **confounding-aware spatially predictive cross-trajectory
association**. Causal intervention language is not allowed.

## Gamma clipping sensitivity

The inferred relation identity is stable across gamma = 0.10, 0.20, 0.25, 0.35,
and 0.50, and every run preserves upstream invariance, candidate legality,
component count, and acyclicity. However, C13 changes range from
{int(c13.changed_edge_pairs.min())} to {int(c13.changed_edge_pairs.max())} edge
pairs and editable path change ranges from
{c13.editable_root_path_change_fraction.min():.3%} to
{c13.editable_root_path_change_fraction.max():.3%}. Therefore gamma = 0.35 is
not an empirically identified stability plateau. Numerical remodeling magnitude
must be reported as sensitivity-dependent.

{c13.to_markdown(index=False)}

## Pruning consequence

C13 retains {int(branch_c13.editable_paths_changed_T0_to_Tfinal)} of
{int(branch_c13.editable_paths_changed_T0_to_T1)} changed editable root paths
after pruning ({branch_c13.branch_consequence_retention_fraction:.2%}). All three
event-core nodes and the event boundary remain present. Thus the four removed
relation-added edges reduce, but do not erase, the branch-level consequence.

{branch.to_markdown(index=False)}

## Stage consequences

{stages.to_markdown(index=False)}

These are internal structural/functional consequences, not truth-based stage
performance scores. M3 and M4 intentionally change information state without
changing topology.

## Quasi-causal diagnostics

### Positivity and balance

All three relations fail the positivity diagnostic. Their exposure 25th and
75th percentiles are both zero, indicating highly sparse exposure. Overlap
weighting reduces measured-covariate SMD below 0.001, but balance after weighting
cannot repair absent exposure support.

{positivity.to_markdown(index=False)}

### Direction and negative controls

Forward prediction is stronger than the swapped-direction placebo for all three
relations, but reverse delta-R2 remains positive. Only one of three pseudo-root
controls passes. All three matched-random-signature tests fail specificity
(p = 1.0), and median leave-one-gene-out branch stability is 0.4.

{reverse.to_markdown(index=False)}

{pseudo.to_markdown(index=False)}

### Sensitivity and recurrence

Cluster-robust linear sensitivity statistics are strong, but they depend on a
16-block linear model and do not overcome failed positivity or negative
controls. Within-section spatial-block bootstrap recurrence is 100% for all
three predictive relations; this establishes within-section stability, not
cross-patient replication.

{confounding.to_markdown(index=False)}

{bootstrap.to_markdown(index=False)}

## Known-structure simulation

The adjusted estimator controls false positives and recovers the known effect
under adequate overlap. Power degrades under poor overlap. This validates the
diagnostic estimator, not NicheForest topology refinement or a biological
mechanism.

{simulation.to_markdown(index=False)}

## Feasibility and missing evidence

{feasibility.to_markdown(index=False)}

## Causal identification assumptions

{assumptions.to_markdown(index=False)}
"""
    (output / "VALIDATION_REPORT.md").write_text(report, encoding="utf-8")
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
