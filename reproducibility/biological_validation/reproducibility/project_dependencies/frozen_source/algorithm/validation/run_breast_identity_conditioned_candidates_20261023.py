"""Prespecified application-level identity restriction, with fixed P6 roots.

This is an exploratory sensitivity candidate. Published labels are an input
prior here and cannot simultaneously validate its identity purity.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import anndata as ad
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from run_paper_p6_breast_phase_a_no_truth import load_module, tree_audit


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/Manuscript_method_biology_alignment_20261022/identity_conditioned_candidates"
OUT.mkdir(parents=True, exist_ok=True)
P6 = ROOT / "outputs/NicheForest_paper_frozen_candidate/P6_frozen_breast"
METHOD = ROOT / "outputs/tme_v7_4_3_3_anchor_bridge_all7/xenium_breast"
PROTOCOL = {
    "primary_T_cell_fraction": 0.5,
    "sensitivity_thresholds": [0.4, 0.6],
    "identity_prior": "Original-paper supervised CD4+ and CD8+ T-cell fractions in each existing metacell",
    "roots": "Keep original exact P6 metacell anchors; flag any anchor below the T-cell threshold",
    "other_model_parameters": "Original frozen Phase A constructor, unchanged",
    "soft_assignment": "Inherited P6 weights; apply identity restriction only to structural eligibility",
    "selection": "No threshold chosen by program scores, plot geometry, or cancer association",
    "scope": "Application-level sensitivity; not a replacement end-to-end benchmark or independent biological validation",
}
(OUT / "PROTOCOL.json").write_text(json.dumps(PROTOCOL, indent=2), encoding="utf-8")

meta = ad.read_h5ad(METHOD / "metacell_adata.h5ad")
module = load_module(ROOT / "algorithm/experimental/final_tree_method_development/diagnose_phase_a_hierarchical_v10.py", "p6_identity_candidate_v1")
module.METHOD_VERSION = "P6_identity_prior_application_sensitivity_20261023"
module.PRODUCTION_CASE = "hierarchical_branch_program_state_fine"
membership, roots, original_support = module.V2.P.inferred_membership(METHOD, meta.n_obs)
full_candidate = pd.read_csv(P6 / "phase_a/C1_MULTIRESOLUTION_CANDIDATE_EDGES.csv")
existing_candidate = module.V2.P.current_candidate(METHOD)
build = pd.read_csv(P6 / "phase_a/CANDIDATE_BUILD_AUDIT.csv").iloc[0]
counts = module.dense_counts(meta)
identity = pd.read_csv(OUT.parent / "METACELL_PUBLISHED_BROAD_IDENTITY.csv").set_index("unit_id").reindex(meta.obs_names)
results, summaries = {}, []
for threshold in (0.4, 0.5, 0.6):
    path = OUT / f"T_fraction_{threshold:.1f}"
    path.mkdir(exist_ok=True)
    eligible = set(np.flatnonzero(identity.T_cell.to_numpy(float) >= threshold))
    supports = {}
    anchor_flags = []
    for root in roots:
        root_id, anchor = str(root["root_id"]), int(root["root_index"])
        supports[root_id] = (set(original_support[root_id]) & eligible) | {anchor}
        anchor_flags.append({"root_id": root_id, "node_id": anchor, "published_T_cell_fraction": float(identity.iloc[anchor].T_cell), "anchor_exception": bool(anchor not in eligible)})
    cache = {str(root["root_id"]): module.BRANCH.stable_hvg_kmeans(counts, sorted(supports[str(root["root_id"])])) for root in roots}
    result = module.construct_variant(meta, full_candidate, existing_candidate, membership, roots, supports, cache, (float(build.bridge_expression_guard_q95), float(build.bridge_spatial_guard_q975)), module.PRODUCTION_CASE)
    for name, frame in result.items():
        if isinstance(frame, pd.DataFrame):
            frame.to_csv(path / f"{name}.csv", index=False)
    audit = tree_audit(result["nodes"], result["edges"], result["backbone"])
    audit.to_csv(path / "STRUCTURAL_AUDIT.csv", index=False)
    pd.DataFrame(anchor_flags).to_csv(path / "ANCHOR_IDENTITY_AUDIT.csv", index=False)
    for root_id, group in result["nodes"].groupby("root_id"):
        local_edges = result["edges"].loc[result["edges"].root_id.eq(root_id)]
        summaries.append({"threshold": threshold, "root_id": root_id, "n_nodes": len(group), "n_edges": len(local_edges), "n_branches": group.branch_id.nunique(), "median_T_cell_fraction": float(identity.loc[group.unit_id].T_cell.median()), "n_eligible_before_connectivity_guard": len(supports[root_id])})
    results[threshold] = result["nodes"]
    print(f"Finished T-cell-fraction threshold {threshold:.1f}: {result['nodes'].unit_id.nunique()} unique metacells", flush=True)

pd.DataFrame(summaries).to_csv(OUT / "THRESHOLD_RESULT_SUMMARY.csv", index=False)
stability = []
for root_id in ["R0", "R1", "R2"]:
    primary = results[0.5].loc[results[0.5].root_id.eq(root_id)].set_index("unit_id")
    for threshold in (0.4, 0.6):
        other = results[threshold].loc[results[threshold].root_id.eq(root_id)].set_index("unit_id")
        common = primary.index.intersection(other.index)
        union = primary.index.union(other.index)
        stability.append({"root_id": root_id, "other_threshold": threshold, "n_common_metacells": len(common), "support_jaccard": len(common) / len(union), "branch_ARI_on_common_nodes": adjusted_rand_score(primary.loc[common].branch_id, other.loc[common].branch_id) if len(common) >= 2 else np.nan, "n_primary_branches": primary.branch_id.nunique(), "n_other_branches": other.branch_id.nunique()})
pd.DataFrame(stability).to_csv(OUT / "IDENTITY_THRESHOLD_STABILITY.csv", index=False)
print(pd.DataFrame(summaries).to_string(index=False), flush=True)
print(pd.DataFrame(stability).to_string(index=False), flush=True)
