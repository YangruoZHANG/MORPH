from __future__ import annotations

import hashlib
import json
import shutil
import stat
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


RELEASE_NAME = "v7_8_1_exact_mapping_generic_relation_layer_FROZEN"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def copy_file(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)


def relation_key(frame: pd.DataFrame) -> pd.Series:
    return (
        frame["dataset"].astype(str)
        + "|"
        + frame["source_root"].astype(str)
        + "|"
        + frame["receiver_root"].astype(str)
    )


def build_release(project: Path, release: Path) -> dict:
    candidate = project / "outputs" / "v7_8_1_exact_mapping_relation_layer_candidate"
    network = candidate / "network_independence_audit"
    a0_source = (
        project
        / "outputs"
        / "v7_8_0_latent_relation_guided_coupled_reconstruction"
        / "BASELINE_A0_TRAJECTORY_EDGES.csv"
    )

    a0 = pd.read_csv(a0_source)
    supported = pd.read_csv(network / "ALL7_SUPPORTED_INDEPENDENT_RELATION_EDGES.csv")
    latent = pd.read_csv(network / "ALL7_LATENT_OR_REDUNDANT_RELATION_EDGES.csv")
    operation = pd.read_csv(network / "V781_RELATION_OPERATION_CLASS_AUDIT.csv")
    prior = pd.read_csv(candidate / "ALL7_VALIDATED_GENERIC_BRANCH_PRIOR_AUDIT.csv")
    transitions = pd.read_csv(candidate / "ALL7_VALIDATED_BRANCH_TRANSITION_ALLOCATIONS.csv")
    terminals = pd.read_csv(candidate / "ALL7_VALIDATED_TERMINAL_ALLOCATIONS.csv")
    mapping = pd.read_csv(candidate / "V781_ALL7_MAPPING_CONTRACT_AUDIT.csv")
    multiplicity = pd.read_csv(network / "V781_RELATION_MULTIPLICITY_AUDIT.csv")
    network_decision = json.loads(
        (network / "FINAL_NETWORK_AUDIT_DECISION.json").read_text(encoding="utf-8")
    )

    assert len(a0) == 45034
    assert a0[["dataset", "root_id"]].drop_duplicates().shape[0] == 20
    assert len(supported) == 7
    assert len(latent) == 1
    assert int((supported["relation_type"] == "collision_like").sum()) == 1
    assert int((supported["relation_type"] == "promotion_like").sum()) == 6
    assert int((supported["relation_type"] == "inhibition_like").sum()) == 0
    assert supported["network_status"].eq("supported_independent").all()
    assert bool(mapping["contract_pass"].all())
    assert bool(multiplicity["audit_pass"].all())
    assert network_decision["clean_rerun_core_hashes_identical"]
    assert network_decision["A0_integrity_pass"]
    assert network_decision["freeze_candidate_audit_pass"]

    release.mkdir(parents=True, exist_ok=False)

    a0.to_csv(release / "A0_TRAJECTORY_EDGES_READONLY.csv", index=False)
    supported = supported.copy()
    supported["candidate_not_frozen"] = False
    supported.insert(0, "release_status", "FROZEN_SUPPORTED_GENERIC_RELATION")
    supported.to_csv(release / "FINAL_SUPPORTED_RELATION_EDGES.csv", index=False)

    latent_release = latent.copy()
    latent_release = latent_release.rename(
        columns={"candidate_not_frozen": "source_candidate_not_frozen"}
    )
    latent_release["release_status"] = "LATENT_NOT_IN_FORMAL_COUPLED_GRAPH"
    latent_release["formal_release_relation"] = False
    latent_release["branch_prior_applied"] = False
    latent_release.to_csv(
        release / "FINAL_LATENT_OR_REDUNDANT_RELATIONS.csv", index=False
    )

    supported_keys = set(relation_key(supported))
    operational_supported = supported.loc[
        supported["relation_operation_class"].eq(
            "typed_relation_edge_plus_operational_prior"
        )
    ].copy()
    operational_keys = set(relation_key(operational_supported))
    assert len(operational_supported) == 6

    prior = prior.copy()
    prior["_relation_key"] = relation_key(prior)
    operation = operation.copy()
    operation["_relation_key"] = relation_key(operation)
    frozen_prior = prior.loc[prior["_relation_key"].isin(operational_keys)].copy()
    frozen_prior = frozen_prior.merge(
        operation[
            [
                "_relation_key",
                "numeric_prior_candidate",
                "prior_operational",
                "relation_operation_class",
                "affected_cells",
                "transition_probability_change",
            ]
        ],
        on="_relation_key",
        how="left",
        validate="one_to_one",
    )
    frozen_prior = frozen_prior.drop(columns=["_relation_key"])
    frozen_prior = frozen_prior.rename(
        columns={"prior_status": "pre_freeze_prior_status"}
    )
    frozen_prior.insert(0, "release_status", "FROZEN_OPERATIONAL_BRANCH_PRIOR")
    assert len(frozen_prior) == 6
    assert frozen_prior["prior_operational"].all()
    frozen_prior.to_csv(
        release / "FINAL_OPERATIONAL_BRANCH_PRIORS.csv", index=False
    )

    transitions = transitions.copy()
    transitions["_relation_key"] = relation_key(transitions)
    frozen_transitions = transitions.loc[
        transitions["_relation_key"].isin(operational_keys)
    ].drop(columns=["_relation_key"])
    frozen_transitions.insert(
        0, "release_status", "FROZEN_OPERATIONAL_BRANCH_PRIOR"
    )
    assert set(relation_key(frozen_transitions)) == operational_keys
    frozen_transitions.to_csv(
        release / "FINAL_BRANCH_TRANSITION_ALLOCATIONS.csv", index=False
    )

    terminals = terminals.copy()
    terminals["_relation_key"] = relation_key(terminals)
    frozen_terminals = terminals.loc[
        terminals["_relation_key"].isin(operational_keys)
    ].drop(columns=["_relation_key"])
    frozen_terminals.insert(
        0, "release_status", "FROZEN_OPERATIONAL_BRANCH_PRIOR"
    )
    assert set(relation_key(frozen_terminals)) == operational_keys
    frozen_terminals.to_csv(release / "FINAL_TERMINAL_ALLOCATIONS.csv", index=False)

    coupled_columns = [
        "dataset",
        "edge_layer",
        "root_id",
        "candidate_tree_id",
        "source",
        "target",
        "base_edge_cost",
        "edge_generation_recurrence",
        "selected_by_v781",
        "relation_type",
        "source_root",
        "receiver_root",
        "direction",
        "formal_label",
        "relation_operation_class",
        "weighted_relation_score",
        "confidence_level",
        "qvalue",
    ]
    coupled_a0 = pd.DataFrame(index=a0.index, columns=coupled_columns)
    coupled_a0["dataset"] = a0["dataset"]
    coupled_a0["edge_layer"] = "A0_internal_trajectory"
    coupled_a0["root_id"] = a0["root_id"]
    coupled_a0["candidate_tree_id"] = a0["candidate_tree_id"]
    coupled_a0["source"] = a0["source"]
    coupled_a0["target"] = a0["target"]
    coupled_a0["base_edge_cost"] = a0["base_edge_cost"]
    coupled_a0["edge_generation_recurrence"] = a0["edge_generation_recurrence"]
    coupled_a0["selected_by_v781"] = True
    coupled_a0["source_root"] = a0["root_id"]
    coupled_a0["receiver_root"] = a0["root_id"]

    coupled_relation = pd.DataFrame(index=supported.index, columns=coupled_columns)
    coupled_relation["dataset"] = supported["dataset"]
    coupled_relation["edge_layer"] = "supported_typed_cross_tree_relation"
    coupled_relation["source"] = supported["source_root"]
    coupled_relation["target"] = supported["receiver_root"]
    coupled_relation["selected_by_v781"] = True
    coupled_relation["relation_type"] = supported["relation_type"]
    coupled_relation["source_root"] = supported["source_root"]
    coupled_relation["receiver_root"] = supported["receiver_root"]
    coupled_relation["direction"] = supported["direction"].fillna("undirected")
    coupled_relation["formal_label"] = supported["formal_label"]
    coupled_relation["relation_operation_class"] = supported[
        "relation_operation_class"
    ]
    coupled_relation["weighted_relation_score"] = supported[
        "weighted_relation_score"
    ]
    coupled_relation["confidence_level"] = supported["confidence_level"]
    coupled_relation["qvalue"] = supported["qvalue"]
    coupled = pd.concat([coupled_a0, coupled_relation], ignore_index=True)
    assert len(coupled) == 45041
    assert int(
        coupled["edge_layer"].eq("supported_typed_cross_tree_relation").sum()
    ) == 7
    coupled.to_csv(release / "FINAL_COUPLED_GRAPH_EDGES.csv", index=False)

    copy_file(
        candidate / "V781_ALL7_MAPPING_CONTRACT_AUDIT.csv",
        release / "MAPPING_CONTRACT_AUDIT.csv",
    )
    copy_file(
        network / "V781_NETWORK_CONDITIONAL_INDEPENDENCE_AUDIT.csv",
        release / "NETWORK_INDEPENDENCE_AUDIT.csv",
    )
    copy_file(
        network / "V781_RELATION_MULTIPLICITY_AUDIT.csv",
        release / "RELATION_MULTIPLICITY_AUDIT.csv",
    )
    copy_file(
        network / "V781_RELATION_OPERATION_CLASS_AUDIT.csv",
        release / "RELATION_OPERATION_CLASS_AUDIT.csv",
    )
    copy_file(
        network / "V781_NETWORK_AUDIT_CLEAN_RERUN_HASH_COMPARISON.csv",
        release / "CLEAN_RERUN_HASH_COMPARISON.csv",
    )
    copy_file(
        network / "V780_FROZEN_MANIFEST_INTEGRITY_AUDIT.csv",
        release / "HISTORICAL_FROZEN_INPUT_INTEGRITY_AUDIT.csv",
    )

    code_sources = [
        project
        / "algorithm"
        / "experimental"
        / "run_v7_8_1_exact_mapping_relation_layer_candidate.py",
        project
        / "algorithm"
        / "experimental"
        / "v7_8_1_exact_mapping_relation_layer_config.json",
        project / "algorithm" / "validation" / "run_v7_8_1_candidate_validation.py",
        project
        / "algorithm"
        / "validation"
        / "run_v7_8_1_network_independence_audit.py",
        project
        / "algorithm"
        / "validation"
        / "v7_8_1_network_independence_audit_config.json",
        project
        / "algorithm"
        / "validation"
        / "finalize_v7_8_1_network_independence_audit.py",
        Path(__file__).resolve(),
    ]
    for source in code_sources:
        copy_file(source, release / "code" / source.name)

    counts = (
        supported.groupby(["dataset", "relation_type"])
        .size()
        .rename("n_supported_relations")
        .reset_index()
    )
    all_datasets = pd.DataFrame(
        {
            "dataset": [
                "GSE",
                "GSE193460",
                "GSE245582",
                "xenium_breast",
                "xenium_lung",
                "xenium_melanoma",
                "xenium_pancreatic",
            ]
        }
    )
    count_wide = (
        counts.pivot(index="dataset", columns="relation_type", values="n_supported_relations")
        .fillna(0)
        .astype(int)
        .reset_index()
    )
    count_wide = all_datasets.merge(count_wide, on="dataset", how="left").fillna(0)
    for column in ["collision_like", "promotion_like", "inhibition_like"]:
        if column not in count_wide:
            count_wide[column] = 0
        count_wide[column] = count_wide[column].astype(int)
    count_wide["total_supported_relations"] = count_wide[
        ["collision_like", "promotion_like", "inhibition_like"]
    ].sum(axis=1)
    count_wide.to_csv(release / "FINAL_RELATION_COUNT_BY_DATASET.csv", index=False)

    frozen_at = datetime.now(timezone.utc).isoformat()
    decision = {
        "final_status": "V7_8_1_EXACT_MAPPING_GENERIC_RELATION_LAYER_FROZEN",
        "release_name": RELEASE_NAME,
        "frozen_at_utc": frozen_at,
        "trajectory_layer": {
            "version": "A0",
            "status": "frozen",
            "root_conditioned_trajectory_systems": 20,
            "internal_edges": 45034,
            "added_edges": 0,
            "removed_edges": 0,
            "sha256": sha256(a0_source),
            "root_branch_pseudotime_topology_modified": False,
        },
        "relation_layer": {
            "version": "v7.8.1",
            "status": "frozen",
            "exact_mapping_contract": "passed",
            "supported_relations": 7,
            "supported_collision_like": 1,
            "supported_promotion_like": 6,
            "supported_inhibition_like": 0,
            "operational_branch_priors": 6,
            "typed_edge_only": 1,
            "formal_mechanism_labels": 0,
        },
        "network_audit": {
            "reciprocal_edges_conditionally_supported": 2,
            "breast_independent_edges_retained": 3,
            "downgraded_latent_edges": 1,
            "full_family_multiplicity": "passed",
        },
        "reproducibility": {
            "clean_rerun_core_hashes": "identical",
            "historical_A0_modified": False,
            "historical_v7_8_0_overwritten": False,
            "candidate_directory_overwritten": False,
        },
        "interpretation_boundary": {
            "causal_claims_allowed": False,
            "mechanism_specific_claims_allowed": False,
            "exploratory_annotations_are_formal_labels": False,
            "zero_inhibition_means_absence_of_biological_inhibition": False,
        },
    }
    (release / "FINAL_METHOD_DECISION.json").write_text(
        json.dumps(decision, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    report = f"""# NicheForest v7.8.1 exact-mapping generic relation layer — FROZEN

`[FINAL] V7_8_1_EXACT_MAPPING_GENERIC_RELATION_LAYER_FROZEN`

## Frozen object

The final coupled graph is:

`G_final = (V, E_trajectory, E_relation, Pi_branch)`

- A0 trajectory layer: 20 root-conditioned systems and 45,034 internal edges.
- Internal trajectory edges added/removed: 0/0.
- Formal relation layer: 7 independent generic typed cross-tree relations.
- Relation composition: 1 collision-like, 6 promotion-like, 0 inhibition-like.
- Operational branch priors: 6 promotion-like relations.
- Formal mechanism-specific labels: 0.

## Network-level decisions

- Melanoma C03→C15 and C15→C03: reciprocal branch-response associations that
  remain independently predictive after conditioning; not a proven molecular loop.
- Breast C00→C13, C00→C21 and C21→C13: all retained. C00→C13 retains 96.14%
  of its predictive gain after conditioning on C21; these are not established
  molecular regulatory mechanisms.
- GSE245582 C41→C00: downgraded to `latent_shared_source_context`; excluded
  from the formal coupled graph and receives no operational branch prior.
- GSE C47–C29: undirected collision-like spatial convergence; not a claim of
  literal physical collision or trajectory merging.

## Scientific boundary

The relation labels are generic model-supported structural/predictive relations.
CAF, EMT, M2 macrophage and ligand–receptor fields remain exploratory annotations.
The release does not establish molecular causality, physical collision, experimental
fate probabilities, or absence of biological inhibition.

## Integrity

- Exact cell–metacell–formal graph-node mapping contract: PASS for all seven datasets.
- Complete-family multiplicity audit: PASS.
- Network conditional-independence audit: PASS.
- Independent clean-rerun core hashes: identical.
- A0 integrity: PASS.
- Historical v7.8.0 outputs and candidate directory: not overwritten.
"""
    (release / "FINAL_FREEZE_REPORT.md").write_text(report, encoding="utf-8")

    readme = """# NicheForest v7.8.1 frozen relation-layer release

This directory is the canonical frozen release of the exact-mapping generic
cross-tree relation layer. It must not be used to retune roots, thresholds,
candidate families, the fixed-boundary Markov model, or the A0 topology.

## What is frozen

- `A0_TRAJECTORY_EDGES_READONLY.csv`: 45,034 validated internal trajectory edges.
- `FINAL_SUPPORTED_RELATION_EDGES.csv`: seven independently supported typed relations.
- `FINAL_COUPLED_GRAPH_EDGES.csv`: A0 edges plus the seven supported relation edges.
- `FINAL_OPERATIONAL_BRANCH_PRIORS.csv`: six supported promotion-like priors.
- `FINAL_BRANCH_TRANSITION_ALLOCATIONS.csv`: transition allocations for those six priors.
- `FINAL_TERMINAL_ALLOCATIONS.csv`: terminal allocations for those six priors.
- `FINAL_LATENT_OR_REDUNDANT_RELATIONS.csv`: excluded relations; never apply their priors.

## Required interpretation rules

1. `collision_like` means spatial convergence between root-conditioned systems;
   it is undirected and does not prove literal collision or tree merging.
2. `promotion_like` means a positive, held-out predictive branch-response
   association. It does not prove molecular activation or causality.
3. `inhibition_like = 0` does not mean inhibition is biologically absent.
4. Exploratory annotations such as CAF, EMT and M2 macrophage are not formal
   mechanism labels.
5. Component count, relation count and trajectory count are different quantities.

## Reproduction order

Run from the NicheForest project root with the environment used by the project:

1. `python code/run_v7_8_1_exact_mapping_relation_layer_candidate.py`
2. `python code/run_v7_8_1_candidate_validation.py`
3. `python code/run_v7_8_1_network_independence_audit.py`

The copied scripts retain their original project-relative dependency assumptions.
For complete reproduction, place this release inside the full NicheForest repository
or use the synchronized reproduction bundle. Do not rerun AMCP or annotation.

## Verification

1. Recompute SHA-256 for every file listed in `FROZEN_MANIFEST_SHA256.csv`.
2. Confirm `FINAL_METHOD_DECISION.json` has the frozen status.
3. Confirm `FINAL_COUPLED_GRAPH_EDGES.csv` contains 45,034 A0 rows and seven
   `supported_typed_cross_tree_relation` rows.
4. Confirm the latent C41→C00 relation is absent from the coupled graph and has
   `branch_prior_applied=False`.
5. Confirm all rows of `MAPPING_CONTRACT_AUDIT.csv`,
   `RELATION_MULTIPLICITY_AUDIT.csv`, and
   `CLEAN_RERUN_HASH_COMPARISON.csv` pass.

## Release policy

v7.8.1 is the formal relation release. The historical v7.8.0 relation release is
deprecated because its relation mapping was not based on the corrected exact formal
node contract. Historical v7.8.0 files remain unchanged for provenance. The A0
trajectory layer itself remains valid and frozen.
"""
    (release / "README.md").write_text(readme, encoding="utf-8")

    validation = {
        "release_status": "PASS",
        "a0_rows": len(a0),
        "root_conditioned_systems": int(
            a0[["dataset", "root_id"]].drop_duplicates().shape[0]
        ),
        "coupled_graph_rows": len(coupled),
        "supported_relation_rows": len(supported),
        "operational_prior_rows": len(frozen_prior),
        "branch_transition_allocation_rows": len(frozen_transitions),
        "terminal_allocation_rows": len(frozen_terminals),
        "latent_rows": len(latent_release),
        "mapping_contract_all7_pass": bool(mapping["contract_pass"].all()),
        "multiplicity_all_families_pass": bool(multiplicity["audit_pass"].all()),
        "clean_rerun_all_core_hashes_identical": bool(
            pd.read_csv(
                network / "V781_NETWORK_AUDIT_CLEAN_RERUN_HASH_COMPARISON.csv"
            )["identical"].all()
        ),
        "supported_relation_keys": sorted(supported_keys),
        "operational_relation_keys": sorted(operational_keys),
    }
    (release / "FREEZE_VALIDATION_REPORT.json").write_text(
        json.dumps(validation, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    release_status = project / "outputs" / "RELATION_LAYER_RELEASE_STATUS.md"
    release_status.write_text(
        "# NicheForest relation-layer release status\n\n"
        "- **Current formal release:** `v7.8.1 exact-mapping generic relation layer`\n"
        "- **Status:** `FROZEN`\n"
        "- **Historical v7.8.0 relation release:** `DEPRECATED_RELATION_RELEASE`\n"
        "- v7.8.0 remains unchanged for provenance; its relation mapping must not be "
        "used for scientific conclusions.\n"
        "- The frozen A0 internal trajectory layer remains valid and unchanged.\n",
        encoding="utf-8",
    )

    return decision


def write_manifest(release: Path) -> None:
    files = sorted(
        [
            path
            for path in release.rglob("*")
            if path.is_file() and path.name != "FROZEN_MANIFEST_SHA256.csv"
        ],
        key=lambda path: str(path.relative_to(release)).lower(),
    )
    manifest = pd.DataFrame(
        [
            {
                "relative_path": str(path.relative_to(release)),
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
            for path in files
        ]
    )
    manifest.to_csv(release / "FROZEN_MANIFEST_SHA256.csv", index=False)


def validate_manifest(release: Path) -> None:
    manifest = pd.read_csv(release / "FROZEN_MANIFEST_SHA256.csv")
    checks = []
    for row in manifest.itertuples(index=False):
        path = release / row.relative_path
        checks.append(
            path.exists()
            and path.stat().st_size == int(row.bytes)
            and sha256(path) == row.sha256
        )
    if not all(checks):
        raise RuntimeError("Frozen manifest validation failed")


def make_read_only(root: Path) -> None:
    for path in root.rglob("*"):
        if path.is_file():
            path.chmod(stat.S_IREAD)


def main() -> None:
    project = Path(__file__).resolve().parents[2]
    release = project / "outputs" / RELEASE_NAME
    bundle_release = (
        project
        / "NicheForest_v7_4_6_all7_reproduction_bundle"
        / "formal_relation_layer_v7_8_1_FROZEN"
    )
    if release.exists() or bundle_release.exists():
        raise FileExistsError(
            "Refusing to overwrite an existing frozen release: "
            f"{release} or {bundle_release}"
        )

    decision = build_release(project, release)
    write_manifest(release)
    validate_manifest(release)

    shutil.copytree(release, bundle_release, copy_function=shutil.copy2)
    validate_manifest(bundle_release)

    make_read_only(release)
    make_read_only(bundle_release)

    print(json.dumps(decision, indent=2, ensure_ascii=False))
    print(f"canonical_release={release}")
    print(f"bundle_release={bundle_release}")


if __name__ == "__main__":
    main()
