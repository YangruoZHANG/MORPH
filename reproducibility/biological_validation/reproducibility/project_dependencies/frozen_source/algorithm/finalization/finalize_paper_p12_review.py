#!/usr/bin/env python3
"""Assemble the layered P12 review without overriding failed paper gates."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate-dir", type=Path, required=True)
    parser.add_argument("--repo", type=Path, required=True)
    args = parser.parse_args()
    base = args.candidate_dir

    p4_path = base / "P4_root_conditioned_benchmark" / "P4_DECISION.json"
    p6_path = base / "P6_frozen_breast" / "P6_BREAST_DECISION.json"
    p65_path = base / "P6_frozen_breast" / "P65_COVERAGE_DECISION.json"
    p7_path = base / "P7_breast_abstention_robustness" / "P7_DECISION.json"
    p8_path = base / "P8_breast_biological_validation" / "P8_DECISION.json"
    p9_path = base / "P9_multitree_vs_singletree" / "P9_DECISION.json"
    p10_path = base / "P10_perturbmap_asset_audit" / "P10_DECISION.json"
    phase_path = base / "FINAL_PHASE_DECISIONS.csv"
    p11_claim_path = base / "P11_paper_evidence_figures" / "P11_CLAIM_EVIDENCE_TABLE.csv"
    p9_repro_path = base / "P9_multitree_vs_singletree" / "P9_REPRODUCIBILITY_CHECK.csv"
    p11_repro_path = base / "P11_paper_evidence_figures" / "P11_REPRODUCIBILITY_CHECK.csv"

    p4, p6, p65, p7, p8, p9, p10 = map(
        read_json, [p4_path, p6_path, p65_path, p7_path, p8_path, p9_path, p10_path]
    )
    phase = pd.read_csv(phase_path)
    p9_repro = pd.read_csv(p9_repro_path)
    p11_repro = pd.read_csv(p11_repro_path)

    stage_rows = [
        ["candidate_topology", "PASS", "Phase A: 30/30 candidate-legal connected root supports"],
        ["soft_assignment", "PASS_INTERNAL", "Frozen root-conditioned support; 99.77% positive-support retention in breast"],
        ["core_T0_superiority", "FAIL", (
            f"P4: branch ARI improved in {p4['paired_delta_summary']['n_positive_branch_ARI']}/7; "
            f"mean topology F1 delta {p4['paired_delta_summary']['mean_topology_F1']:+.4f}; "
            f"mean pseudotime delta {p4['paired_delta_summary']['mean_pseudotime']:+.4f}"
        )],
        ["CMI_E_relation_evidence", "QUALIFIED_PASS", "Synthetic precision 0.692, recall 0.321, null false-call 0; breast abstained"],
        ["optional_local_correction", "SAFE_LOCAL_CORRECTION", "Held-out inferred gains were sparse and non-negative; not a topology-recovery claim"],
        ["causal_topology_recovery", "NOT_SUPPORTED", "Phase C oracle coarse topology gain gate failed"],
        ["breast_execution", p6["core_T0_structural_execution"], "883 metacells; lymphoid root-scoped subset, not whole TME"],
        ["breast_abstention", p7["decision"], "No official, replay, or spatial-misalignment relation calls"],
        ["branch_biology", p8["decision"], "2/3 root pairs, 7/7 specialized branches, 7/7 ordered branches"],
        ["multitree_superiority", p9["decision"], "Separation and purity favorable; functional continuity significantly unfavorable"],
        ["perturbmap_silver_standard", p10["decision"], "Tgfbr2 and Ifngr2 directional lesion-level concordance"],
        ["reproducibility", "QUALIFIED_PASS", "P9 and P11 clean hashes identical; legacy P6 permutation seed was not serialized"],
    ]
    status = pd.DataFrame(stage_rows, columns=["component", "decision", "evidence"])
    status.to_csv(base / "P12_STAGE_STATUS.csv", index=False)

    core_pass = p4.get("primary_decision") == "PASS"
    biology_acceptable = p8.get("decision") == "PASS"
    real_acceptable = p10.get("decision") == "PASS_REUSE_EXISTING_ASSETS"
    reproducibility_full = bool(p9_repro.identical.astype(bool).all() and p11_repro.identical.astype(bool).all())
    paper_ready = bool(core_pass and biology_acceptable and real_acceptable and reproducibility_full)

    layered = {
        "decision_schema": "NICHEFOREST_LAYERED_PAPER_READY_V2",
        "candidate_topology": "PASS",
        "soft_multi_root_decomposition": "PASS_INTERNAL",
        "core_trajectory_method": "FAIL_PRIMARY_SUPERIORITY_GATE",
        "cross_trajectory_association": "QUALIFIED_PASS_SYNTHETIC_NULL_SAFE_REAL_BREAST_ABSTAIN",
        "optional_local_correction": "SAFE_LOCAL_CORRECTION_ONLY",
        "causal_topology_recovery": "NOT_SUPPORTED",
        "biological_validation": "QUALIFIED_PASS_BRANCH_STRUCTURE_BUT_NOT_MULTITREE_SUPERIORITY",
        "real_data_validation": "QUALIFIED_PASS_BREAST_STRUCTURE_AND_PERTURBMAP_SILVER_STANDARD",
        "reproducibility": "QUALIFIED_PASS_LEGACY_P6_SEED_LIMITATION",
        "paper_ready": "PASS" if paper_ready else "FAIL",
        "paper_ready_rule": "core trajectory PASS AND biological validation acceptable AND real-data validation acceptable AND reproducibility PASS",
        "secondary_modules_need_not_all_pass": True,
        "method_retuned_after_failed_gates": False,
    }
    (base / "PAPER_READY_DECISION_LAYERED.json").write_text(
        json.dumps(layered, indent=2), encoding="utf-8"
    )

    final = {
        "decision": "PASS" if paper_ready else "FAIL",
        "failed_stage": "P4_CORE_T0_SUPERIORITY_AND_P9_MULTITREE_SUPERIORITY",
        "reason": (
            "Frozen branch-scale T0 did not meet the pre-registered stable-improvement gate versus root-conditioned MSF, "
            "and the multi-tree representation had significantly lower functional continuity than the complexity-matched single tree."
        ),
        "recommended_action": (
            "Do not retune the frozen trees. Reframe the current package as a qualified multi-root representation with strong branch specialization, "
            "association-aware abstention, and optional local correction; a future superiority claim requires a new pre-registered development cycle and validation set."
        ),
        "final_method_directory_created": False,
        "candidate_method_directory": str(base.resolve()),
    }
    (base / "PAPER_READY_DECISION.json").write_text(json.dumps(final, indent=2), encoding="utf-8")
    (base / "P12_FREEZE_STATUS.json").write_text(json.dumps({
        "paper_final_freeze_created": False,
        "reason": "PAPER_READY_DECISION is FAIL",
        "frozen_candidate_preserved": True,
        "experimental_files_deleted": False,
        "primary_real_data_trajectory_object": "T0",
        "T1_Tfinal_role": "secondary_optional_local_correction",
    }, indent=2), encoding="utf-8")

    claims = pd.read_csv(p11_claim_path)
    extra_claims = pd.DataFrame([
        ["branch-scale T0 stably outperforms root-conditioned MSF", "NOT_SUPPORTED", "P4 primary decision FAIL"],
        ["CMI-E relation detector is null-safe in frozen synthetic benchmark", "SUPPORTED_SYNTHETIC", "zero null false calls; precision 0.692"],
        ["CMI-E relation detector has high event sensitivity", "NOT_SUPPORTED", "synthetic recall 0.321"],
        ["breast contains a reproducible formal cross-tree relation", "NOT_SUPPORTED", "P6/P7 formal abstention"],
        ["breast trajectories cover the whole tumor microenvironment", "NOT_SUPPORTED", "16.34% whole-tissue versus 88.3% lymphoid coverage"],
    ], columns=claims.columns)
    pd.concat([claims, extra_claims], ignore_index=True).to_csv(
        base / "P12_FINAL_CLAIM_EVIDENCE_MAP.csv", index=False
    )

    key_paths = [
        p4_path, p6_path, p65_path, p7_path, p8_path, p9_path, p10_path,
        phase_path, p11_claim_path, p9_repro_path, p11_repro_path,
        args.repo / "algorithm" / "run_nicheforest_paper_candidate.py",
        args.repo / "algorithm" / "validation" / "run_paper_p90_global_controls.py",
        args.repo / "algorithm" / "validation" / "run_paper_p9_multitree_vs_singletree.py",
        args.repo / "algorithm" / "validation" / "audit_paper_p10_perturbmap_assets.py",
        args.repo / "algorithm" / "visualization" / "make_paper_p11_evidence_figures.py",
    ]
    pd.DataFrame([
        {"file": str(path.resolve()), "sha256": sha256(path)} for path in key_paths
    ]).to_csv(base / "P12_SHA256_MANIFEST.csv", index=False)

    review = [
        "# P12 final paper-ready review",
        "",
        "## Decision",
        "",
        "**FAIL under the pre-registered paper-ready rule.**",
        "",
        "This is not a software-execution failure. It is an evidence-gate failure: the frozen method runs legally and reproducibly, but its primary superiority claims are not supported.",
        "",
        "## What remains supported",
        "",
        "- Provenance-preserving multi-resolution candidate construction and soft multi-root support.",
        "- A frozen branch-scale T0 as an interpretable multi-root representation, without a stable superiority claim over root-conditioned MSF.",
        "- Event-local CMI-E as a conservative evidence channel with high precision, low recall, null safety, and explicit abstention.",
        "- Optional, sparse local correction as a secondary module; not causal topology recovery.",
        "- Breast branch specialization and ordered branch-associated functional changes within a lymphoid root-scoped subset.",
        "- Better program separation and purity than a seven-program global control, paired with worse functional continuity.",
        "- Directional Tgfbr2/Ifngr2 perturbational concordance in GSE193460 as an external silver standard.",
        "",
        "## Gates that failed",
        "",
        "- P4: current branch-scale T0 did not stably outperform root-conditioned MSF across seven synthetic datasets.",
        "- Phase C: oracle relation-conditioned operator did not recover coarse causal topology.",
        "- P9: multi-tree functional continuity was lower than the complexity-matched single-tree control despite higher separation and purity.",
        "",
        "## Freeze action",
        "",
        "The candidate package and all experimental files are preserved. No paper-final PASS directory or final-method runner is created because the required gates did not pass.",
    ]
    (base / "P12_FINAL_REVIEW.md").write_text("\n".join(review) + "\n", encoding="utf-8")

    addendum = [
        "# P12 method-status addendum",
        "",
        "This addendum supersedes any earlier package wording that treats branch-scale T0 or the multi-tree representation as generally superior.",
        "",
        "The implemented pipeline remains fixed as Candidate -> Soft assignment -> branch-scale T0/tau0 -> event-local CMI-E -> conservative relation inference -> optional local correction.",
        "",
        "Its validated status is narrower:",
        "",
        "- Candidate construction, soft support, structural legality, and deterministic execution are usable.",
        "- T0 is the primary interpretable trajectory object, but P4 does not establish stable superiority over root-conditioned MSF.",
        "- CMI-E and relation inference are conservative association evidence channels with null safety and low recall.",
        "- Relation-conditioned topology change is optional and local; causal topology recovery is not supported.",
        "- Breast branches show biological specialization and ordered changes, but P9 does not support overall multi-tree superiority because functional continuity is lower than the matched single-tree control.",
        "- Perturb-map supports directional perturbational program concordance only.",
    ]
    (base / "P12_METHOD_STATUS_ADDENDUM.md").write_text("\n".join(addendum) + "\n", encoding="utf-8")

    commands = [
        "# Exact P9-P12 commands",
        "",
        "```powershell",
        "python algorithm/validation/run_paper_p90_global_controls.py --p6-dir outputs/NicheForest_paper_frozen_candidate/P6_frozen_breast --p9-dir outputs/NicheForest_paper_frozen_candidate/P9_multitree_vs_singletree",
        "python algorithm/validation/run_paper_p9_multitree_vs_singletree.py --p8-dir outputs/NicheForest_paper_frozen_candidate/P8_breast_biological_validation --p9-dir outputs/NicheForest_paper_frozen_candidate/P9_multitree_vs_singletree --output outputs/NicheForest_paper_frozen_candidate/P9_multitree_vs_singletree",
        "python algorithm/validation/audit_paper_p10_perturbmap_assets.py --input data/原始数据/GSE193460.h5ad --source-script algorithm/experimental/final_tree_method_development/run_phase_f_perturbmap_silver_standard_v1.py --result-dir outputs/final_tree_method_development/phase_f_v1_perturbmap_silver_standard --provenance-dir outputs/cross_trajectory_gold_standard/GSE193460_perturbmap_audit --output outputs/NicheForest_paper_frozen_candidate/P10_perturbmap_asset_audit",
        "python algorithm/visualization/make_paper_p11_evidence_figures.py --p8-dir outputs/NicheForest_paper_frozen_candidate/P8_breast_biological_validation --p9-dir outputs/NicheForest_paper_frozen_candidate/P9_multitree_vs_singletree --p10-dir outputs/NicheForest_paper_frozen_candidate/P10_perturbmap_asset_audit --output outputs/NicheForest_paper_frozen_candidate/P11_paper_evidence_figures",
        "python algorithm/finalization/finalize_paper_p12_review.py --candidate-dir outputs/NicheForest_paper_frozen_candidate --repo .",
        "```",
        "",
        "The primary candidate runner remains `algorithm/run_nicheforest_paper_candidate.py`.",
        "No `algorithm/run_nicheforest_paper_final.py` was created because the final decision is FAIL.",
    ]
    (base / "P12_EXACT_COMMANDS.md").write_text("\n".join(commands) + "\n", encoding="utf-8")
    print(json.dumps(final, indent=2))


if __name__ == "__main__":
    main()
