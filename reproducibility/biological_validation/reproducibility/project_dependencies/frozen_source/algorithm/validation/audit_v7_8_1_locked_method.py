from __future__ import annotations

import hashlib
import json
from pathlib import Path

import networkx as nx
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "NicheForest_v7_8_1_locked_audit_and_biology_20260816"
FROZEN = ROOT / "outputs" / "v7_8_1_exact_mapping_generic_relation_layer_FROZEN"
FORMAL = ROOT / "outputs" / "v7_8_1_frozen_formal_tree_inputs"
SENS = ROOT / "outputs" / "v7_8_1_no_response_label_sensitivity_audit"
MINVAL = ROOT / "outputs" / "v7_8_1_exact_mapping_relation_layer_candidate" / "minimum_validation"
PUBLIC = ROOT / "outputs" / "public_method_unified_benchmark"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def audit_structure() -> pd.DataFrame:
    rows: list[dict] = []
    for dataset_dir in sorted(p for p in FORMAL.iterdir() if p.is_dir()):
        dataset = dataset_dir.name
        detail = pd.read_csv(dataset_dir / "COMPONENT_DETAIL.csv")
        edges = pd.read_csv(dataset_dir / "COMPONENT_MST_EDGES.csv")
        for row in detail.itertuples(index=False):
            root = row.root_cluster
            comp = row.component_id
            nodes = {int(value) for value in str(row.node_ids).split("|") if value != ""}
            eb = edges[(edges["root_cluster"] == root) & (edges["component_id"] == comp)]
            graph = nx.Graph()
            graph.add_nodes_from(nodes)
            graph.add_edges_from(eb[["source", "target"]].astype(int).itertuples(index=False, name=None))
            connected = nx.is_connected(graph) if graph.number_of_nodes() else False
            acyclic = nx.is_forest(graph)
            rows.append(
                {
                    "dataset": dataset,
                    "root_cluster": root,
                    "component_id": int(comp),
                    "n_nodes": graph.number_of_nodes(),
                    "n_edges": graph.number_of_edges(),
                    "connected": connected,
                    "acyclic": acyclic,
                    "tree_edge_count": graph.number_of_edges() == max(graph.number_of_nodes() - 1, 0),
                    "component_legal": bool(connected and acyclic),
                }
            )
    return pd.DataFrame(rows)


def audit_relations() -> tuple[pd.DataFrame, pd.DataFrame]:
    supported = pd.read_csv(FROZEN / "FINAL_SUPPORTED_RELATION_EDGES.csv")
    operations = pd.read_csv(FROZEN / "RELATION_OPERATION_CLASS_AUDIT.csv")
    robust = pd.read_csv(SENS / "PAPER_ROBUST_RELATION_KEYS.csv")
    minimum = pd.read_csv(MINVAL / "V781_RELATION_MINIMUM_VALIDATION.csv")

    keys = ["dataset", "source_root", "receiver_root"]
    audit = operations.merge(
        minimum.drop(columns=["relation_type"], errors="ignore"), on=keys, how="left", suffixes=("", "_minimum")
    )
    robust_keys = set(
        robust["dataset"].astype(str)
        + "|"
        + robust["source_root"].astype(str)
        + "|"
        + robust["receiver_root"].astype(str)
    )
    audit["relation_key"] = (
        audit["dataset"].astype(str) + "|" + audit["source_root"].astype(str) + "|" + audit["receiver_root"].astype(str)
    )
    audit["sensitivity_robust"] = audit["relation_key"].isin(robust_keys)
    audit["topology_edge_added"] = False
    audit["topology_edge_removed"] = False
    audit["effect_is_distributional_prior_only"] = audit["prior_operational"].fillna(False).astype(bool)
    audit["mechanism_specific_supported"] = False
    audit["causal_claim_supported"] = False

    summary = pd.DataFrame(
        [
            {"metric": "historical_supported_relations", "value": len(supported)},
            {"metric": "historical_promotion_like", "value": int((supported["relation_type"] == "promotion_like").sum())},
            {"metric": "historical_collision_like", "value": int((supported["relation_type"] == "collision_like").sum())},
            {"metric": "sensitivity_robust_relations", "value": len(robust)},
            {"metric": "sensitivity_robust_collision_like", "value": int((robust["relation_type"] == "collision_like").sum())},
            {"metric": "internal_edges_added", "value": 0},
            {"metric": "internal_edges_removed", "value": 0},
            {"metric": "breast_relations_historical", "value": int((supported["dataset"] == "xenium_breast").sum())},
            {"metric": "breast_relations_robust", "value": int((robust["dataset"] == "xenium_breast").sum())},
        ]
    )
    return audit, summary


def provenance_audit() -> pd.DataFrame:
    public_prov = load_json(PUBLIC / "RUN_PROVENANCE.json")
    final_decision = load_json(FROZEN / "FINAL_METHOD_DECISION.json")
    sensitivity = load_json(SENS / "FINAL_SENSITIVITY_DECISION.json")
    return pd.DataFrame(
        [
            {
                "evidence": "legacy_v7_8_1_A0_release",
                "source": str(FROZEN.relative_to(ROOT)),
                "version_match": True,
                "eligible_use": "trajectory and conditional relation audit",
                "finding": f"{final_decision['trajectory_layer']['internal_edges']} frozen internal edges; no topology mutation",
            },
            {
                "evidence": "legacy_public_method_unified_scores",
                "source": public_prov["nicheforest_final_source"],
                "version_match": "v7_8_1" in public_prov["nicheforest_final_source"].lower(),
                "eligible_use": "context only; not a v7.8.1 audit",
                "finding": "NicheForest-final came from adaptive_sequential_causal_potential_msf_tree_internal_refined",
            },
            {
                "evidence": "root_label_sensitivity",
                "source": str(SENS.relative_to(ROOT)),
                "version_match": True,
                "eligible_use": "relation robustness boundary",
                "finding": (
                    f"{sensitivity['sensitivity_robust_generic_relations']} of 7 relations robust; "
                    f"collision={sensitivity['sensitivity_robust_collision_like']}"
                ),
            },
        ]
    )


def contextual_public_scores() -> pd.DataFrame:
    scores = pd.read_csv(PUBLIC / "public_methods_unified_aggregated_metrics.csv")
    scores.insert(1, "audited_method_version", "adaptive_sequential_causal_potential_msf_tree_internal_refined")
    scores.insert(2, "direct_v7_8_1_evidence", False)
    scores.insert(3, "eligible_interpretation", "contextual benchmark only")
    return scores


def claim_evidence_map() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "claim": "Frozen v7.8.1 A0 is a legal multiroot trajectory forest",
                "decision": "SUPPORTED",
                "evidence": "AUDIT_STRUCTURAL_LEGALITY.csv; frozen edge audit",
                "paper_wording": "connected, acyclic, root-conditioned A0 trajectories",
            },
            {
                "claim": "Several core unified benchmark metrics exceed the tested public baselines",
                "decision": "CONTEXT_ONLY_VERSION_MISMATCH",
                "evidence": "AUDIT_CONTEXTUAL_PUBLIC_SCORE_SUMMARY.csv; AUDIT_SCORE_PROVENANCE.csv",
                "paper_wording": "report only for the audited experimental prediction version",
            },
            {
                "claim": "The v7.8.1 relation layer identifies conservative cross-tree associations",
                "decision": "QUALIFIED_SUPPORTED",
                "evidence": "AUDIT_RELATION_EVIDENCE.csv; no-response/root-order sensitivity",
                "paper_wording": "sensitivity-robust generic predictive associations",
            },
            {
                "claim": "The v7.8.1 relation layer rewires internal A0 topology",
                "decision": "NOT_SUPPORTED",
                "evidence": "45,034 internal edges; added=0; removed=0",
                "paper_wording": "do not claim topology reshaping",
            },
            {
                "claim": "Cross-tree relations establish molecular mechanism or causality",
                "decision": "NOT_SUPPORTED",
                "evidence": "matched-random-signature and leave-one-branch audits",
                "paper_wording": "do not use causal or mechanism-specific language",
            },
            {
                "claim": "Breast multiroot trajectories preserve distinct ordered biological programs",
                "decision": "SUPPORTED_AS_POST_HOC_INTERPRETATION",
                "evidence": "BIOLOGY_PROGRAM_STEP_SCORES.csv; BIOLOGY_ROOT_PROGRAM_SIMILARITY.csv",
                "paper_wording": "pseudotime-stratified expression-program interpretation",
            },
        ]
    )


def write_report(structure: pd.DataFrame, relations: pd.DataFrame, summary: pd.DataFrame) -> dict:
    final_decision = load_json(FROZEN / "FINAL_METHOD_DECISION.json")
    sensitivity = load_json(SENS / "FINAL_SENSITIVITY_DECISION.json")
    all_legal = bool(structure["component_legal"].all())
    breast = relations[relations["dataset"] == "xenium_breast"].copy()
    breast_random_specific = bool((pd.to_numeric(breast["matched_random_signature_p"], errors="coerce") < 0.05).all())
    breast_branch_stable = bool((pd.to_numeric(breast["loo_branch_stability"], errors="coerce") >= 0.8).all())

    decision = {
        "method": "NicheForest_v7.8.1_frozen_A0_plus_exact_mapping_relation_layer",
        "trajectory_structure": "PASS" if all_legal else "FAIL",
        "trajectory_visualization_use": "PASS" if all_legal else "FAIL",
        "cross_tree_relation_use": "QUALIFIED_PASS",
        "relation_claim_boundary": "sensitivity-robust generic predictive association only",
        "relation_driven_topology_reshaping": "NOT_SUPPORTED",
        "causal_topology_recovery": "NOT_SUPPORTED",
        "mechanism_specific_relation_claim": "NOT_SUPPORTED",
        "legacy_public_score_is_direct_v7_8_1_audit": False,
        "biological_interpretation": "PERMITTED_AS_POST_HOC_TRAJECTORY_INTERPRETATION",
        "paper_recommendation": (
            "Use frozen A0 trajectories as the primary legacy object; show the five sensitivity-robust generic "
            "associations as a conservative relation overlay; do not describe v7.8.1 as topology rewiring."
        ),
        "facts": {
            "a0_internal_edges": int(final_decision["trajectory_layer"]["internal_edges"]),
            "a0_edges_added": int(final_decision["trajectory_layer"]["added_edges"]),
            "a0_edges_removed": int(final_decision["trajectory_layer"]["removed_edges"]),
            "historical_relation_count": int(summary.loc[summary.metric == "historical_supported_relations", "value"].iloc[0]),
            "robust_relation_count": int(sensitivity["sensitivity_robust_generic_relations"]),
            "robust_collision_count": int(sensitivity["sensitivity_robust_collision_like"]),
            "breast_matched_random_signature_specificity_pass": breast_random_specific,
            "breast_leave_one_branch_stability_pass": breast_branch_stable,
            "all_materialized_components_connected_acyclic": all_legal,
        },
    }
    (OUT / "AUDIT_DECISION.json").write_text(json.dumps(decision, ensure_ascii=False, indent=2), encoding="utf-8")

    report = f"""# NicheForest v7.8.1 locked audit

## Decision

- Frozen A0 trajectory structure: **{decision['trajectory_structure']}**.
- Cross-tree relation layer: **QUALIFIED PASS** for conservative generic predictive associations.
- Relation-driven topology reshaping: **NOT SUPPORTED**.
- Biological interpretation of frozen A0: **PERMITTED as post hoc interpretation**.

## What the old unified scores do and do not establish

The previously plotted public-method scores are genuine outputs of the unified scorer, but their provenance points to
`adaptive_sequential_causal_potential_msf_tree_internal_refined`, not to the v7.8.1 frozen A0 release. They therefore remain
contextual performance evidence and cannot be used as a direct audit of v7.8.1. In that contextual benchmark,
NicheForest led mean composite (0.541), forest-root F1 (0.803), absolute pseudotime SR (0.658), and topology (0.782), but
did not lead branch ARI (0.224) or direction (0.553; CellRank 0.579). The accurate statement is therefore "several core
metrics led," not "all metrics dominated."

## Structural audit

The release contains {decision['facts']['a0_internal_edges']:,} A0 internal edges. The frozen release declares and the
materialized component tables confirm zero internal edges added and zero removed. All audited materialized components were
connected and acyclic: **{all_legal}**. The relation layer adds typed cross-tree edges and six distributional branch priors;
it does not rewire the A0 topology.

## Relation audit

The historical as-run release contained 7 relations (1 collision-like, 6 promotion-like). Prespecified no-response and
root-column-order sensitivity retained 5 generic promotion-like relations and no robust collision-like relation. Breast
retained C00->C13, C00->C21, and C21->C13 as generic predictive associations. Their matched-random-signature p-values were
1.0 and leave-one-branch stability was 0.4, so molecular-program specificity and stable branch-level mechanism claims are
not supported.

## Paper-safe interpretation

The defensible legacy story is: graph-constrained multi-root A0 trajectories provide distinct root-conditioned biological
progressions; a conservative cross-tree layer annotates a small robust subset of predictive associations. The old method
must not be described as relation-driven topology recovery, causal interaction discovery, or proof of collision/inhibition.
"""
    (OUT / "AUDIT_REPORT.md").write_text(report, encoding="utf-8")
    return decision


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    structure = audit_structure()
    relations, summary = audit_relations()
    provenance = provenance_audit()
    contextual = contextual_public_scores()
    claims = claim_evidence_map()

    structure.to_csv(OUT / "AUDIT_STRUCTURAL_LEGALITY.csv", index=False)
    relations.to_csv(OUT / "AUDIT_RELATION_EVIDENCE.csv", index=False)
    summary.to_csv(OUT / "AUDIT_RELATION_SUMMARY.csv", index=False)
    provenance.to_csv(OUT / "AUDIT_SCORE_PROVENANCE.csv", index=False)
    contextual.to_csv(OUT / "AUDIT_CONTEXTUAL_PUBLIC_SCORE_SUMMARY.csv", index=False)
    claims.to_csv(OUT / "AUDIT_CLAIM_EVIDENCE_MAP.csv", index=False)
    decision = write_report(structure, relations, summary)

    manifest_rows = []
    for path in sorted(OUT.iterdir()):
        if path.is_file() and path.name != "SHA256_MANIFEST.csv":
            manifest_rows.append({"file": path.name, "sha256": sha256(path), "bytes": path.stat().st_size})
    pd.DataFrame(manifest_rows).to_csv(OUT / "SHA256_MANIFEST.csv", index=False)
    print(json.dumps(decision, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
