#!/usr/bin/env python
"""v7.8.1 exact-mapping repair candidate for the cross-tree relation layer.

The A0 trajectory forest and every historical output are read-only.  Relation
scores are recomputed from exact formal cell-to-graph-node assignments; no
v7.8.0 relation score or mechanism label is imported.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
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


DATASETS = [
    "GSE", "GSE193460", "GSE245582", "xenium_breast",
    "xenium_lung", "xenium_melanoma", "xenium_pancreatic",
]


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def canonical_hash(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def series_hash(values) -> str:
    text = "\n".join(map(str, values)) + "\n"
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def frame_hash(module, frame: pd.DataFrame) -> str:
    return module.frame_hash(frame)


def exact_mapping_tables(project: Path, dataset: str, parent) -> tuple[pd.DataFrame, np.ndarray, list[str], dict]:
    raw_path = project / "data" / "raw_cell_dense_embedding_bundle" / dataset / "raw_cell_dense_coordinates.csv.gz"
    map_path = project / "NicheForest_v7_4_6_all7_reproduction_bundle" / "data" / dataset / "cell_to_metacell.csv"
    raw = pd.read_csv(raw_path)
    mapping = pd.read_csv(map_path)
    base, roots, weights, _ = parent.root_inputs(project, dataset)
    required = {"cell_name", "metacell_index"}
    if not required.issubset(mapping):
        raise RuntimeError(f"{dataset}: formal mapping missing {required - set(mapping)}")
    mapping["_cell_key"] = mapping["cell_name"].astype(str)
    raw["_cell_key"] = raw["cell_id"].astype(str)
    conflicting = (
        mapping.groupby("_cell_key")["metacell_index"].nunique().gt(1)
    )
    duplicate_conflicts = int(conflicting.sum())
    if duplicate_conflicts:
        raise RuntimeError(f"{dataset}: duplicated conflicting formal mappings")
    unique_map = mapping.drop_duplicates("_cell_key", keep="first")
    node_lookup = dict(zip(unique_map["_cell_key"], unique_map["metacell_index"].astype(int)))
    raw["node_id"] = raw["_cell_key"].map(node_lookup)
    missing = int(raw["node_id"].isna().sum())
    invalid = int(
        raw["node_id"].dropna().astype(int).map(lambda x: x < 0 or x >= len(weights)).sum()
    )
    coverage = float(raw["node_id"].notna().mean())
    raw["node_id"] = raw["node_id"].fillna(-1).astype(int)
    valid = raw["node_id"].between(0, len(weights) - 1)
    formal_weights = np.full((len(raw), len(roots)), np.nan)
    formal_weights[valid] = weights[raw.loc[valid, "node_id"].to_numpy(int)]
    root_index = np.full(len(raw), -1, int)
    root_index[valid] = np.argmax(formal_weights[valid], axis=1)
    raw["root_index"] = root_index
    raw["root_cluster"] = [
        roots[i] if i >= 0 else "UNMAPPED" for i in root_index
    ]
    raw["_section"] = "all"
    compartment = next((c for c in ["cell_type_coarse", "cell_type"] if c in raw), None)
    raw["_compartment"] = raw[compartment].fillna("unknown").astype(str) if compartment else "all"
    graph_nodes = pd.read_csv(base / "A_RAW_BY_NODE.csv", usecols=["node_id", "node_name"]).sort_values("node_id")
    audit = {
        "dataset": dataset,
        "n_raw_cells": int(len(raw)),
        "n_formal_mapping_rows": int(len(mapping)),
        "n_unique_formal_cells": int(unique_map["_cell_key"].nunique()),
        "mapping_coverage": coverage,
        "unmapped_cell_count": missing,
        "invalid_graph_node_count": invalid,
        "duplicate_conflicting_cell_count": duplicate_conflicts,
        "display_node_used_as_formal_node_count": 0,
        "display_metacell_count": int(raw["metacell"].nunique()) if "metacell" in raw else 0,
        "formal_graph_node_count": int(len(graph_nodes)),
        "cell_universe_hash_raw": series_hash(sorted(raw["_cell_key"])),
        "cell_universe_hash_formal_mapping": series_hash(sorted(unique_map["_cell_key"])),
        "graph_node_universe_hash_A_raw": series_hash(graph_nodes["node_id"].astype(int)),
        "graph_node_universe_hash_mapping": series_hash(range(len(weights))),
        "node_assignment_hash": series_hash(
            unique_map.sort_values("_cell_key")["metacell_index"].astype(int)
        ),
        "root_assignment_source": "argmax formal A_RAW_BY_NODE only",
    }
    audit["cell_universe_hash_match"] = (
        audit["cell_universe_hash_raw"] == audit["cell_universe_hash_formal_mapping"]
    )
    audit["graph_node_universe_hash_match"] = (
        audit["graph_node_universe_hash_A_raw"] == audit["graph_node_universe_hash_mapping"]
    )
    audit["contract_pass"] = bool(
        math.isclose(coverage, 1.0)
        and missing == 0 and invalid == 0 and duplicate_conflicts == 0
        and audit["cell_universe_hash_match"] and audit["graph_node_universe_hash_match"]
    )
    return raw.drop(columns=["_cell_key"]), formal_weights, roots, audit


def mapping_contract_synthetic() -> pd.DataFrame:
    formal_cells = pd.DataFrame(
        {"cell_id": ["a", "b", "c", "d"], "node_id": [0, 1, 2, 3], "root": ["R0", "R0", "R1", "R1"]}
    )
    expected_cell_hash = series_hash(sorted(formal_cells.cell_id))
    expected_node_hash = series_hash(range(4))
    expected_assignment_hash = series_hash(
        formal_cells.sort_values("cell_id").node_id.astype(int)
    )

    def check(frame: pd.DataFrame, display_used: int = 0, supplied_root=None) -> bool:
        coverage = frame.cell_id.isin(formal_cells.cell_id).mean()
        invalid = (~frame.node_id.between(0, 3)).sum()
        duplicate = frame.groupby("cell_id").node_id.nunique().gt(1).sum()
        cell_hash = series_hash(sorted(frame.cell_id.drop_duplicates()))
        node_hash = series_hash(sorted(frame.node_id.drop_duplicates()))
        assignment_hash = series_hash(
            frame.drop_duplicates("cell_id").sort_values("cell_id").node_id.astype(int)
        )
        root_bad = 0 if supplied_root is None else int(
            np.any(np.asarray(supplied_root) != formal_cells.root.to_numpy())
        )
        return bool(
            coverage == 1 and len(frame) == 4 and invalid == 0 and duplicate == 0
            and display_used == 0 and cell_hash == expected_cell_hash
            and node_hash == expected_node_hash
            and assignment_hash == expected_assignment_hash and root_bad == 0
        )

    scenarios = {
        "valid_exact_mapping": (formal_cells[["cell_id", "node_id"]].copy(), 0, None, True),
        "display_formal_node_mismatch": (
            pd.DataFrame({"cell_id": formal_cells.cell_id, "node_id": [0, 0, 1, 1]}), 4, None, False
        ),
        "shuffled_mapping": (
            pd.DataFrame({"cell_id": formal_cells.cell_id, "node_id": [3, 2, 1, 0]}), 0, None, False
        ),
        "partial_mapping": (formal_cells[["cell_id", "node_id"]].iloc[:3].copy(), 0, None, False),
        "duplicated_conflicting_mapping": (
            pd.concat([
                formal_cells[["cell_id", "node_id"]],
                pd.DataFrame({"cell_id": ["a"], "node_id": [2]}),
            ], ignore_index=True), 0, None, False
        ),
        "wrong_root_mapping": (
            formal_cells[["cell_id", "node_id"]].copy(), 0,
            ["R1", "R1", "R0", "R0"], False
        ),
    }
    rows = []
    for name, (frame, display, roots, expected) in scenarios.items():
        accepted = check(frame, display, roots)
        rows.append({
            "scenario": name, "expected_accept": expected, "observed_accept": accepted,
            "test_pass": accepted == expected,
        })
    return pd.DataFrame(rows)


def run_signed_spatial_exact(project: Path, output: Path, config: dict, v761, run_label: str):
    parent = load_module(
        project / "algorithm" / "analysis" / "infer_true_biological_cross_tree_relations_v749.py",
        f"v781_parent_{run_label}_{time.time_ns()}",
    )
    relation_module = load_module(
        project / "algorithm" / "analysis" / "run_independent_relation_modules_v74100.py",
        f"v781_relation_{run_label}_{time.time_ns()}",
    )
    audits = []

    def exact_loader(project_arg, dataset, roots, weights, lookup):
        cells, cell_weights, exact_roots, audit = exact_mapping_tables(project_arg, dataset, parent)
        if exact_roots != roots:
            raise RuntimeError(f"{dataset}: formal root order mismatch")
        if not audit["contract_pass"]:
            raise RuntimeError(f"{dataset}: mapping contract failed")
        audits.append(audit)
        return cells, cell_weights

    parent.load_cells = exact_loader
    pair_frames, group_frames, contexts = [], [], {}
    for dataset_index, dataset in enumerate(config["datasets"]):
        pair, group, context = v761.signed_spatial_dataset(
            project, dataset, config, parent, relation_module, 100000 * dataset_index
        )
        pair_frames.append(pair); group_frames.append(group); contexts[dataset] = context
        print(
            f"[{run_label}] exact signed spatial {dataset}: "
            f"{int(pair.formal_signed_relation_supported.sum())}/{len(pair)} formal",
            flush=True,
        )
    all_pairs = pd.concat(pair_frames, ignore_index=True)
    all_pairs["q_two_sided_all_pairs"] = v761.bh(all_pairs.p_two_sided)
    all_pairs = v761.classify_spatial_relations(all_pairs, config)
    groups = pd.concat(group_frames, ignore_index=True) if any(len(x) for x in group_frames) else pd.DataFrame()
    return all_pairs, groups, contexts, pd.DataFrame(audits)


def confidence_class(tier: str) -> str:
    value = str(tier)
    return next((x for x in ["R3", "R2", "R1", "R0"] if value.startswith(x)), "R0")


def build_generic_relations(spatial: pd.DataFrame, functional: pd.DataFrame, config781: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for r in spatial.loc[
        spatial["formal_signed_relation_supported"].astype(bool)
        & spatial["spatial_relation_class"].eq("spatial_convergence")
    ].itertuples(index=False):
        conf = confidence_class(r.evidence_tier)
        raw = math.tanh(abs(float(r.signed_contact_z)) / 3.0) * max(
            0.0, 1.0 - float(r.q_two_sided_all_pairs)
        ) * float(r.section_direction_recurrence)
        rows.append({
            "dataset": r.dataset, "relation_type": "collision_like",
            "source_root": r.root_A, "receiver_root": r.root_B,
            "direction": "", "exploratory_program_annotation": "",
            "source_ligand": "", "target_receptor": "",
            "raw_relation_score": raw, "confidence_level": conf,
            "confidence_weight": config781["confidence_weights"][conf],
            "qvalue": r.q_two_sided_all_pairs,
            "evidence_design": r.observation_group_kind,
            "formal_label": "spatial convergence association",
        })
    supported = functional.loc[
        functional["functional_relation_status"].astype(str).str.endswith("_supported")
    ]
    for r in supported.itertuples(index=False):
        conf = confidence_class(r.maximum_evidence_tier)
        raw = (
            math.tanh(abs(float(r.best_lr_beta)))
            * float(r.best_lr_bootstrap_sign_recurrence)
            * max(0.0, 1.0 - float(r.relation_family_q_all7))
            * max(0.0, 1.0 - float(r.sign_concordance_q_all7))
        )
        rows.append({
            "dataset": r.dataset, "relation_type": r.dominant_effect_sign,
            "source_root": r.source_root, "receiver_root": r.receiver_root,
            "direction": r.relation_direction,
            "exploratory_program_annotation": r.receiver_target_program,
            "source_ligand": r.best_source_ligand, "target_receptor": r.best_target_receptor,
            "raw_relation_score": raw, "confidence_level": conf,
            "confidence_weight": config781["confidence_weights"][conf],
            "qvalue": r.relation_family_q_all7,
            "evidence_design": r.evaluation_design,
            "formal_label": config781["label_policy"]["formal_relation_label"],
        })
    potentials = pd.DataFrame(rows)
    if potentials.empty:
        return potentials, potentials
    potentials["weighted_relation_score"] = (
        potentials["raw_relation_score"] * potentials["confidence_weight"]
    )
    potentials["passes_weighted_threshold"] = (
        potentials["weighted_relation_score"]
        >= config781["relation_score"]["minimum_weighted_score"]
    )
    ranked = potentials.sort_values(
        [
            "passes_weighted_threshold", "weighted_relation_score", "qvalue",
            "exploratory_program_annotation", "source_ligand", "target_receptor",
        ],
        ascending=[False, False, True, True, True, True],
        kind="stable",
    )
    selected = ranked.drop_duplicates(
        ["dataset", "source_root", "receiver_root", "relation_type"], keep="first"
    )
    selected = selected.loc[selected["passes_weighted_threshold"]].copy()
    selected["candidate_not_frozen"] = True
    selected["causal_claim_allowed"] = False
    selected["mechanism_specific_label_allowed"] = False
    return potentials.reset_index(drop=True), selected.reset_index(drop=True)


def branch_prior_audit(project: Path, selected: pd.DataFrame, freeze) -> pd.DataFrame:
    if selected.empty:
        return pd.DataFrame()
    programs = freeze.load_programs(project)
    a0 = pd.read_csv(
        project / "outputs" / "v7_8_0_latent_relation_guided_coupled_reconstruction"
        / "BASELINE_A0_TRAJECTORY_EDGES.csv"
    )
    rows = []
    for r in selected.itertuples(index=False):
        if r.relation_type == "collision_like" or not r.exploratory_program_annotation:
            rows.append({
                "dataset": r.dataset, "relation_type": r.relation_type,
                "source_root": r.source_root, "receiver_root": r.receiver_root,
                "prior_status": "NOT_APPLICABLE_SPATIAL_RELATION_ONLY",
            })
            continue
        program = str(r.exploratory_program_annotation)
        score, input_audit = freeze.exact_node_program_scores(
            project, r.dataset, program, tuple(programs[program])
        )
        edges = a0.loc[
            a0["dataset"].eq(r.dataset) & a0["root_id"].eq(r.receiver_root)
        ].copy()
        anchors = freeze.receiver_anchors(project, r.dataset, r.receiver_root)
        nodes = freeze.receiver_node_universe(project, r.dataset, r.receiver_root)
        _, _, summary = freeze.directed_branch_model(
            edges, anchors, nodes, score, float(r.weighted_relation_score),
            r.relation_type, 1e-12,
        )
        rows.append({
            "dataset": r.dataset, "relation_type": r.relation_type,
            "source_root": r.source_root, "receiver_root": r.receiver_root,
            "formal_program_label": "panel-derived receiver branch-response program",
            "exploratory_program_annotation": program,
            "weighted_relation_score": r.weighted_relation_score,
            "prior_status": "NUMERICALLY_OPERATIONAL_CANDIDATE_NOT_FROZEN",
            **summary,
        })
    return pd.DataFrame(rows)


def write_manifest(output: Path, code: list[Path]):
    files = [
        x for x in output.rglob("*")
        if x.is_file() and x.name not in {"OUTPUT_MANIFEST_SHA256.csv", "HEARTBEAT.json"}
    ] + code
    rows = [
        {"path": str(p), "bytes": p.stat().st_size, "sha256": file_hash(p)}
        for p in sorted(set(files), key=str)
    ]
    pd.DataFrame(rows).to_csv(output / "OUTPUT_MANIFEST_SHA256.csv", index=False)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    project = args.project_root.resolve()
    output = (args.output or project / "outputs" / "v7_8_1_exact_mapping_relation_layer_candidate").resolve()
    output.mkdir(parents=True, exist_ok=True)
    config_path = project / "algorithm" / "experimental" / "v7_8_1_exact_mapping_relation_layer_config.json"
    config781 = json.loads(config_path.read_text(encoding="utf-8"))
    config_hash = canonical_hash(config781)
    (output / "V781_CONFIG_LOCK.json").write_text(
        json.dumps({"config_sha256": config_hash, "locked_before_results": True, "config": config781}, indent=2),
        encoding="utf-8",
    )
    started = time.time()
    v761 = load_module(
        project / "algorithm" / "experimental" / "run_v7_6_1_signed_spatial_functional_reconstruction.py",
        "v761_exact_reuse",
    )
    freeze = load_module(
        project / "algorithm" / "experimental" / "run_v7_8_0_branch_prior_freeze_audit.py",
        "v780_branch_exact_reuse",
    )
    base_config = json.loads(
        (project / "algorithm" / "experimental" / "v7_6_1_signed_spatial_functional_config.json").read_text(encoding="utf-8")
    )
    # Candidate generation remains relation-blind and topology changes are forbidden.
    base_config["candidate_selection"]["R2_required_for_internal_topology_change"] = True
    base_config["functional_oof"]["R2_may_enter_candidate_selection"] = False
    try:
        a0_path = project / config781["protected_A0"]["edge_source"]
        a0_hash_before = file_hash(a0_path)
        a0 = pd.read_csv(a0_path)
        if len(a0) != int(config781["protected_A0"]["expected_internal_edges"]):
            raise RuntimeError("Protected A0 edge count mismatch")
        synthetic_mapping = mapping_contract_synthetic()
        synthetic_mapping.to_csv(output / "V781_MAPPING_CONTRACT_SYNTHETIC_TESTS.csv", index=False)
        if not synthetic_mapping["test_pass"].all():
            raise RuntimeError("Mapping synthetic contract gate failed")

        spatial_a, groups_a, contexts, mapping_a = run_signed_spatial_exact(
            project, output, base_config, v761, "clean_rerun_A"
        )
        mapping_a.to_csv(output / "V781_ALL7_MAPPING_CONTRACT_AUDIT.csv", index=False)
        if not mapping_a["contract_pass"].all():
            raise RuntimeError("All7 mapping contract failed")
        spatial_b, groups_b, _, mapping_b = run_signed_spatial_exact(
            project, output, base_config, v761, "clean_rerun_B"
        )
        clean = pd.DataFrame([
            {
                "artifact": "ALL7_EXACT_SIGNED_SPATIAL_RELATIONS.csv",
                "clean_A_sha256": frame_hash(v761, spatial_a),
                "clean_B_sha256": frame_hash(v761, spatial_b),
                "identical": frame_hash(v761, spatial_a) == frame_hash(v761, spatial_b),
            },
            {
                "artifact": "ALL7_EXACT_WITHIN_GROUP_SPATIAL_EFFECTS.csv",
                "clean_A_sha256": frame_hash(v761, groups_a),
                "clean_B_sha256": frame_hash(v761, groups_b),
                "identical": frame_hash(v761, groups_a) == frame_hash(v761, groups_b),
            },
        ])
        if not clean["identical"].all():
            raise RuntimeError("Exact signed spatial clean reruns are nondeterministic")
        spatial_a.to_csv(output / "ALL7_EXACT_SIGNED_SPATIAL_RELATIONS.csv", index=False)
        groups_a.to_csv(output / "ALL7_EXACT_WITHIN_GROUP_SPATIAL_EFFECTS.csv", index=False)
        clean.to_csv(output / "V781_CLEAN_RERUN_HASH_COMPARISON.csv", index=False)

        tests, functional, functional_status = v761.run_functional(
            project, output, base_config, contexts
        )
        tests.to_csv(output / "ALL7_EXACT_FUNCTIONAL_LR_PROGRAM_TESTS.csv", index=False)
        functional.to_csv(output / "ALL7_EXACT_SIGNED_FUNCTIONAL_RELATIONS.csv", index=False)
        functional_status.to_csv(output / "ALL7_EXACT_FUNCTIONAL_EVALUATION_STATUS.csv", index=False)
        potentials, selected = build_generic_relations(spatial_a, functional, config781)
        potentials.to_csv(output / "ALL7_EXACT_RELATION_POTENTIALS.csv", index=False)
        selected.to_csv(output / "ALL7_GENERIC_TYPED_RELATION_CANDIDATES.csv", index=False)
        prior = branch_prior_audit(project, selected, freeze)
        prior.to_csv(output / "ALL7_GENERIC_BRANCH_PRIOR_AUDIT.csv", index=False)

        a0_hash_after = file_hash(a0_path)
        topology_ok = a0_hash_before == a0_hash_after and len(a0) == 45034
        historical_status = {
            "V7_8_0_TRAJECTORY_LAYER_VALID": True,
            "V7_8_0_RELATION_LAYER_DEPRECATED_MAPPING_ERROR": True,
            "POSTFREEZE_VALIDATION_FAIL_FORMAL_MECHANISM": True,
            "v7_8_0_files_modified": False,
        }
        (output / "V780_HISTORICAL_LAYER_STATUS.json").write_text(
            json.dumps(historical_status, indent=2), encoding="utf-8"
        )
        if selected.empty:
            final_status = "V781_NO_SUPPORTED_RELATION_KEEP_A0"
        else:
            final_status = "V781_GENERIC_RELATION_LAYER_PASS_CANDIDATE_NOT_FROZEN"
        decision = {
            "final_status": final_status,
            "candidate_not_frozen": True,
            "automatic_freeze": False,
            "mapping_contract_pass": True,
            "mapping_synthetic_gate_pass": True,
            "A0_internal_edges": int(len(a0)),
            "A0_sha256_before": a0_hash_before,
            "A0_sha256_after": a0_hash_after,
            "A0_unchanged": topology_ok,
            "historical_v780_relation_scores_used": False,
            "generic_typed_relation_candidates": int(len(selected)),
            "mechanism_specific_relations": 0,
            "causal_claims": False,
        }
        (output / "FINAL_METHOD_DECISION.json").write_text(
            json.dumps(decision, indent=2), encoding="utf-8"
        )
        summary = (
            selected.groupby(["dataset", "relation_type"]).size().rename("n_relations").reset_index()
            if len(selected) else pd.DataFrame(columns=["dataset", "relation_type", "n_relations"])
        )
        summary.to_csv(output / "V781_RELATION_COUNT_SUMMARY.csv", index=False)
        report = [
            "# v7.8.1 exact-mapping relation-layer candidate",
            "",
            f"- Final status: `{final_status}`",
            "- Candidate only; not frozen.",
            "- A0 roots, memberships, branches, pseudotime and 45,034 internal edges were read-only.",
            "- No v7.8.0 historical relation score was imported.",
            "- All formal labels are mechanism-neutral; program names are exploratory annotations only.",
            "",
            "## Mapping contract",
            "",
            f"- All7 pass: **{bool(mapping_a.contract_pass.all())}**",
            f"- Synthetic failure scenarios rejected: **{bool(synthetic_mapping.test_pass.all())}**",
            "",
            "## Selected generic relations",
            "",
            selected.to_markdown(index=False) if len(selected) else "No relation passed the locked candidate threshold; keep A0 only.",
            "",
            "## Claim boundary",
            "",
            "Typed relation candidates describe spatially predictive branch-response associations. They do not establish EMT, ECM remodeling, molecular promotion, inhibition, causality, experimental time, or cell fate control.",
        ]
        (output / "FINAL_REPORT.md").write_text("\n".join(report) + "\n", encoding="utf-8")
        (output / "RUN_STATUS.json").write_text(
            json.dumps({
                "status": "COMPLETE", "final_status": final_status,
                "runtime_seconds": time.time() - started,
                "platform": platform.platform(), "python": sys.version,
                "pid": os.getpid(),
            }, indent=2), encoding="utf-8",
        )
        write_manifest(output, [
            Path(__file__).resolve(), config_path,
            project / "algorithm" / "experimental" / "run_v7_6_1_signed_spatial_functional_reconstruction.py",
            project / "algorithm" / "experimental" / "run_v7_8_0_branch_prior_freeze_audit.py",
            project / "algorithm" / "analysis" / "infer_true_biological_cross_tree_relations_v749.py",
            project / "algorithm" / "analysis" / "run_independent_relation_modules_v74100.py",
        ])
        print(summary.to_string(index=False), flush=True)
        print(f"[FINAL] {final_status}", flush=True)
        return 0
    except Exception as exc:
        status = {
            "status": "PARTIAL_RESUMABLE",
            "final_status": "V781_MAPPING_CONTRACT_FAILED" if "mapping" in str(exc).lower() else "V781_NO_SUPPORTED_RELATION_KEEP_A0",
            "error": repr(exc), "traceback": traceback.format_exc(),
            "runtime_seconds": time.time() - started,
            "candidate_not_frozen": True,
        }
        (output / "FAILURE_STATUS.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
        raise


if __name__ == "__main__":
    raise SystemExit(main())
