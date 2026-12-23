"""Assemble the qualified current analysis release without changing P6."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
AUDIT = ROOT / "outputs/Manuscript_method_biology_alignment_20261022"
P6 = ROOT / "outputs/NicheForest_paper_frozen_candidate/P6_frozen_breast"
OUT = ROOT / "outputs/NicheForest_breast_current_20261023"
for folder in [OUT, OUT / "data", OUT / "evidence", OUT / "manuscript"]:
    folder.mkdir(parents=True, exist_ok=True)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


verified = json.loads((AUDIT / "PUBLISHED_CELL_IDENTITY_EXPRESSION_VERIFICATION.json").read_text(encoding="utf-8"))
if not verified["published_cell_ids_verified_by_all_gene_counts"]:
    raise AssertionError("Published identities have not been expression-verified")

sources = {}
copy_map = {
    P6 / "phase_a/T0_STATE_NODE_ASSIGNMENTS.csv": OUT / "data/T0_STATE_NODE_ASSIGNMENTS.csv",
    P6 / "phase_a/T0_FINE_TRAJECTORY_EDGES.csv": OUT / "data/T0_FINE_TRAJECTORY_EDGES.csv",
    P6 / "phase_d/M6_TFINAL_PRUNED.csv": OUT / "data/TFINAL_FINE_EDGES.csv",
    P6 / "phase_a/P6_FROZEN_SOFT_MEMBERSHIP.csv": OUT / "data/SOFT_ROOT_MEMBERSHIP.csv",
    AUDIT / "CONNECTED_STATE_COMPONENT_NODES.csv": OUT / "data/CONNECTED_STATE_COMPONENT_NODES.csv",
    AUDIT / "CONNECTED_STATE_COMPONENT_EDGES.csv": OUT / "data/CONNECTED_STATE_COMPONENT_EDGES.csv",
    AUDIT / "METACELL_PUBLISHED_TYPE_FRACTIONS.csv": OUT / "data/METACELL_PUBLISHED_TYPE_FRACTIONS.csv",
    AUDIT / "BRANCH_STAGE_PROGRAM_AND_TUMOR_CONTEXT.csv": OUT / "data/BRANCH_STAGE_PROGRAM_AND_TUMOR_CONTEXT.csv",
    AUDIT / "BRANCH_STAGE_PUBLISHED_CELL_COMPOSITION.csv": OUT / "data/BRANCH_STAGE_PUBLISHED_CELL_COMPOSITION.csv",
    AUDIT / "BRANCH_PROGRAM_TRANSCRIPT_ATTRIBUTION.csv": OUT / "data/BRANCH_PROGRAM_TRANSCRIPT_ATTRIBUTION.csv",
    ROOT / "outputs/Current_frozen_figures_corrected_20261021/source_data/expression_only_umap.csv": OUT / "data/EXPRESSION_ONLY_DISPLAY_UMAP.csv",
    AUDIT / "PUBLISHED_CELL_IDENTITY_EXPRESSION_VERIFICATION.json": OUT / "evidence/PUBLISHED_CELL_IDENTITY_EXPRESSION_VERIFICATION.json",
    AUDIT / "PUBLISHED_ANNOTATION_PROVENANCE.json": OUT / "evidence/PUBLISHED_ANNOTATION_PROVENANCE.json",
    AUDIT / "INPUT_MAPPING_AND_MARKER_AUDIT.json": OUT / "evidence/INPUT_MAPPING_AND_MARKER_AUDIT.json",
    AUDIT / "TUMOR_CONTEXT_PROGRAM_ASSOCIATIONS.csv": OUT / "evidence/TUMOR_CONTEXT_PROGRAM_ASSOCIATIONS.csv",
    AUDIT / "identity_conditioned_candidates/THRESHOLD_RESULT_SUMMARY.csv": OUT / "evidence/IDENTITY_SENSITIVITY_COUNTS.csv",
    AUDIT / "identity_conditioned_candidates/IDENTITY_THRESHOLD_STABILITY.csv": OUT / "evidence/IDENTITY_SENSITIVITY_STABILITY.csv",
    AUDIT / "Breast_biological_evidence_review.png": OUT / "evidence/Breast_biological_evidence_review.png",
    AUDIT / "Breast_biological_evidence_review.pdf": OUT / "evidence/Breast_biological_evidence_review.pdf",
    AUDIT / "Breast_biological_evidence_review.svg": OUT / "evidence/Breast_biological_evidence_review.svg",
    AUDIT / "论文方法核对与版本选择.md": OUT / "manuscript/论文方法核对与版本选择.md",
    AUDIT / "METHODS_RESULTS_ALIGNMENT_REPLACEMENTS.tex": OUT / "manuscript/METHODS_RESULTS_ALIGNMENT_REPLACEMENTS.tex",
    ROOT / "outputs/NicheForest_paper_frozen_candidate/P12_FREEZE_STATUS.json": OUT / "evidence/ORIGINAL_P12_FREEZE_STATUS.json",
}
for source, destination in copy_map.items():
    shutil.copy2(source, destination)
    sources[str(destination.relative_to(OUT)).replace("\\", "/")] = {"source": str(source.relative_to(ROOT)).replace("\\", "/"), "source_sha256": sha(source), "release_sha256": sha(destination)}

nodes = pd.read_csv(OUT / "data/T0_STATE_NODE_ASSIGNMENTS.csv")
fractions = pd.read_csv(AUDIT / "METACELL_PUBLISHED_TYPE_FRACTIONS.csv").rename(columns={"metacell_id": "unit_id"})
fractions = fractions.rename(columns={c: f"published::{c}" for c in fractions if c != "unit_id"})
identity = pd.read_csv(AUDIT / "METACELL_PUBLISHED_BROAD_IDENTITY.csv").rename(columns={"unit_id": "unit_id"})
identity = identity.rename(columns={c: f"published_broad::{c}" for c in identity if c != "unit_id"})
programs = pd.read_csv(AUDIT / "ALL_METACELL_MARKER_PROGRAMS.csv")
programs = programs[["unit_id", "spatial_x", "spatial_y", "n_cells"] + [c for c in programs if c.startswith(("identity::", "state::"))]]
context = pd.read_csv(AUDIT / "METACELL_TUMOR_NEIGHBORHOOD.csv")
context = context[["unit_id"] + [c for c in context if c.startswith(("all_tumor_", "invasive_only_", "nearest_published_"))]]
annotated = nodes.merge(fractions, on="unit_id", validate="many_to_one").merge(identity, on="unit_id", validate="many_to_one").merge(programs, on="unit_id", validate="many_to_one").merge(context, on="unit_id", validate="many_to_one")
annotated.to_csv(OUT / "data/NODES_WITH_VERIFIED_IDENTITY_AND_CONTEXT.csv", index=False)
pd.read_csv(AUDIT / "FINE_EDGE_STATE_CONSTRAINT_AUDIT.csv").to_csv(OUT / "data/EDGES_WITH_STATE_AND_CONNECTOR_ROLES.csv", index=False)

roots = annotated.loc[annotated.is_root.astype(str).str.lower().eq("true")].copy()
roots["legacy_root_cluster"] = roots.root_id.map({"R0": "C13", "R1": "C00", "R2": "C21"})
roots["interpretation"] = roots.root_id.map({"R0": "T-cell-enriched mixed tumor-interface anchor", "R1": "T-cell-enriched anchor", "R2": "Mixed T-cell and myeloid immune anchor"})
roots.to_csv(OUT / "data/LOCKED_ROOTS_WITH_PUBLISHED_IDENTITY.csv", index=False)

version = {
    "version": "NicheForest_breast_current_20261023",
    "status": "QUALIFIED_CURRENT_ANALYSIS_FREEZE",
    "original_topology_generated": "2026-08-12",
    "interpretation_release": "2026-10-23",
    "trajectory_method": "P6 PHASE_A_v7_1_state_constrained_fine_all_eligible_attach",
    "trajectory_source": "outputs/NicheForest_paper_frozen_candidate/P6_frozen_breast",
    "roots": {"R0": "MC1011", "R1": "MC0241", "R2": "MC2015"},
    "n_unique_metacells": int(nodes.unit_id.nunique()),
    "n_node_root_rows": len(nodes), "n_fine_edges": 974,
    "n_branches": int(nodes.branch_id.nunique()), "n_logical_states": 21,
    "n_connected_state_components": 44, "n_component_edges": 41,
    "n_connectivity_only_fallback_edges": 3,
    "Tfinal_equals_T0": True,
    "n_formal_cross_tree_calls": 0,
    "raw_count_identity_verification": verified,
    "semantics": "Root-conditioned state programs and tissue-neighborhood composition; not direct cell-type ancestry",
    "original_P12_decision": "FAIL, preserved; no paper-ready PASS has been created",
    "selection_reason": [
        "Exact P6 T0 nodes, fine edges, state abstraction inputs and soft memberships reproduced in an isolated rerun",
        "Existing branch-specific program trends retained under the completed sensitivity diagnostics",
        "Identity-filtered alternatives lose most support and do not stabilize R2 branch count; they remain exploratory",
        "Published annotations improve interpretation and tumor localization without changing roots or topology",
    ],
    "not_claimed": ["global optimality", "observed biological lineage", "cancer-caused new cell lineage", "uniform superiority on all metrics"],
    "source_manifest": sources,
    "expression_inputs": {
        "metacell_adata": {"file": "outputs/tme_v7_4_3_3_anchor_bridge_all7/xenium_breast/metacell_adata.h5ad", "sha256": sha(ROOT / "outputs/tme_v7_4_3_3_anchor_bridge_all7/xenium_breast/metacell_adata.h5ad")},
        "real_raw_cells": {"file": "outputs/NicheForest_paper_frozen_candidate/P6_frozen_breast/relation_input/event/synthetic.h5ad", "sha256": sha(P6 / "relation_input/event/synthetic.h5ad")},
    },
}
code_paths = [
    "algorithm/validation/run_paper_p6_breast_phase_a_no_truth.py",
    "algorithm/experimental/final_tree_method_development/diagnose_phase_a_hierarchical_v10.py",
    "algorithm/experimental/final_tree_method_development/branch_program_estimator_v9.py",
    "algorithm/validation/audit_manuscript_breast_identity_20261022.py",
    "algorithm/validation/align_published_breast_annotations_20261023.py",
    "algorithm/validation/verify_author_cell_identity_20261023.py",
    "algorithm/validation/evaluate_breast_biological_context_20261023.py",
    "algorithm/validation/decompose_breast_branch_marker_signals_20261023.py",
    "algorithm/validation/run_breast_identity_conditioned_candidates_20261023.py",
    "algorithm/visualization/plot_breast_biological_evidence_review_20261023.py",
    "algorithm/finalization/freeze_breast_current_analysis_20261023.py",
]
version["code_sha256"] = {path: sha(ROOT / path) for path in code_paths}
(OUT / "CURRENT_VERSION.json").write_text(json.dumps(version, ensure_ascii=False, indent=2), encoding="utf-8")

manifest = []
for path in sorted(OUT.rglob("*")):
    if path.is_file() and path.name != "RELEASE_SHA256.csv":
        manifest.append({"file": str(path.relative_to(OUT)).replace("\\", "/"), "bytes": path.stat().st_size, "sha256": sha(path)})
pd.DataFrame(manifest).to_csv(OUT / "RELEASE_SHA256.csv", index=False)
print(json.dumps({k: version[k] for k in ["version", "status", "n_unique_metacells", "n_fine_edges", "n_branches", "n_connected_state_components", "n_connectivity_only_fallback_edges"]}, indent=2), flush=True)
