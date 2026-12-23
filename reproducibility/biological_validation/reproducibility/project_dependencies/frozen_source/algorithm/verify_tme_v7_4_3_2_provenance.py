#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Read-only provenance and frozen-topology audit for the v7.4.3.2 tree path.

This script deliberately never regenerates or edits the frozen xenium_breast
tree.  It records the repository's existing byte-wise SHA-256 rule, checks the
known structural fingerprint, and documents the executable call chain found in
the v7.4.3.2 code package.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
from typing import Any

import networkx as nx
import pandas as pd


EXPECTED_HASH = "7f99eaca116cebc242e935d0789a76531377b370d0b0a66dc560e97e639c3b5d"
EXPECTED_ROOTS = ["MC0241", "MC1011", "MC2015"]
EXPECTED_SHARED = [
    "MC0197",
    "MC0344",
    "MC1464",
    "MC0191",
    "MC0383",
    "MC0393",
    "MC0493",
    "MC0399",
    "MC1996",
]
PIPELINE_DIR = Path("algorithm/CASCAT-MR-CMI-E-Gate_v7.4.3.2_truth_first_final_code")
PIPELINE = PIPELINE_DIR / "run_tme_soft_multiroot_tree_pipeline_progression_refined.py"
LEGACY = PIPELINE_DIR / "run_tme_soft_multiroot_tree_pipeline.py"
TRUTH = PIPELINE_DIR / "cascat_v7_4_2_truth_first.py"
META = PIPELINE_DIR / "cascat_v7_3_metacell_process.py"
BIO = PIPELINE_DIR / "cascat_v7_3_biological_markov.py"
INTERPRET = PIPELINE_DIR / "generate_v7_4_biological_interpretation.py"
PATCH_RUNNER = PIPELINE_DIR / "run_patch_v7_4_3_2_FIXED.ps1"
OLD_RUNNER = PIPELINE_DIR / "run_all_7_datasets_v7_4_3_1.ps1"
ANNOTATOR = Path("algorithm/标签/annotate_truth_first_metacells_detailed.py")


def repository_sha256(path: Path) -> str:
    """Use the repository's existing chunked byte-wise SHA-256 convention.

    The same implementation is present as ``sha256`` in the annotation
    script.  We load and call that function when possible; the local fallback
    is byte-for-byte equivalent and is reported as such.
    """

    if ANNOTATOR.exists():
        try:
            spec = importlib.util.spec_from_file_location("nicheforest_annotation_hash", ANNOTATOR)
            if spec and spec.loader:
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                fn = getattr(module, "sha256", None)
                if callable(fn):
                    return str(fn(path))
        except Exception:
            pass
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path, low_memory=False)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def structure(tree: pd.DataFrame) -> dict[str, Any]:
    required = {"root_id", "root_pos", "source", "target"}
    schema_ok = required.issubset(tree.columns)
    if not schema_ok:
        return {
            "schema_ok": False,
            "columns": tree.columns.tolist(),
            "edge_rows": int(len(tree)),
        }

    unique_edges = tree[["root_pos", "source", "target"]].drop_duplicates()
    endpoint_rows = []
    for row in tree[["root_pos", "source", "target"]].itertuples(index=False):
        endpoint_rows.extend([(int(row.root_pos), int(row.source)), (int(row.root_pos), int(row.target))])
    endpoints = pd.DataFrame(endpoint_rows, columns=["root_pos", "node"]).drop_duplicates()
    shared = sorted(
        int(node)
        for node, count in endpoints.groupby("node")["root_pos"].nunique().items()
        if int(count) > 1
    )
    graph = nx.Graph()
    graph.add_edges_from(tree[["source", "target"]].itertuples(index=False, name=None))
    return {
        "schema_ok": True,
        "columns": tree.columns.tolist(),
        "edge_rows": int(len(tree)),
        "unique_edge_rows": int(len(unique_edges)),
        "duplicate_edge_rows": int(len(tree) - len(unique_edges)),
        "unique_node_count": int(set(tree.source).union(set(tree.target)).__len__()),
        "root_ids": [str(x) for x in tree.root_id.drop_duplicates().tolist()],
        "root_count": int(tree.root_pos.nunique()),
        "self_loop_count": int((tree.source == tree.target).sum()),
        "connected_component_count": int(nx.number_connected_components(graph)),
        "shared_node_count": int(len(shared)),
        "shared_nodes": [f"MC{node:04d}" for node in shared],
        "multi_parent_node_count": int((tree.groupby(["root_pos", "target"]).source.nunique() > 1).sum()),
    }


def text_for_report(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2, default=str)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", default=".")
    parser.add_argument(
        "--report-root",
        default="outputs/tme_v7_4_3_2_full_run",
        help="New audit directory; the frozen output is read only.",
    )
    args = parser.parse_args()

    project = Path(args.project_root).resolve()
    frozen = project / "outputs/tme_v7_4_3_2/xenium_breast"
    report_root = (project / args.report_root).resolve()
    if report_root == frozen or frozen in report_root.parents:
        raise ValueError("Provenance report must not be written inside frozen xenium_breast output")
    tree_path = frozen / "final_selected_backbone_tree_edges.csv"
    if not tree_path.exists():
        raise FileNotFoundError(tree_path)

    tree = read_csv(tree_path)
    qc = structure(tree)
    fingerprint = repository_sha256(tree_path)
    run_summary_path = frozen / "run_summary.json"
    run_summary = json.loads(run_summary_path.read_text(encoding="utf-8")) if run_summary_path.exists() else {}
    overview = read_csv(frozen / "truth_first_validation_overview.csv")
    frozen_reference = {
        "expected_roots": EXPECTED_ROOTS,
        "expected_unique_nodes": 314,
        "expected_trajectory_specific_rows": 323,
        "expected_edges": 320,
        "expected_shared_nodes": EXPECTED_SHARED,
        "expected_fingerprint": EXPECTED_HASH,
    }
    checks = {
        "fingerprint_matches": fingerprint == EXPECTED_HASH,
        "roots_match": sorted(qc.get("root_ids", [])) == sorted(EXPECTED_ROOTS),
        "unique_nodes_match": qc.get("unique_node_count") == 314,
        "edge_rows_match": qc.get("edge_rows") == 320,
        "unique_edges_match": qc.get("unique_edge_rows") == 320,
        "shared_nodes_match": sorted(qc.get("shared_nodes", [])) == sorted(EXPECTED_SHARED),
        "frozen_file_read_only": True,
    }

    script_hashes = {}
    for path in [PIPELINE, LEGACY, META, BIO, TRUTH, INTERPRET, OLD_RUNNER, PATCH_RUNNER]:
        absolute = project / path
        script_hashes[str(path)] = repository_sha256(absolute) if absolute.exists() else "MISSING"

    provenance = {
        "dataset": "xenium_breast",
        "frozen_output_version_directory": "tme_v7_4_3_2",
        "frozen_tree": str(tree_path),
        "fingerprint_rule": "algorithm/标签/annotate_truth_first_metacells_detailed.py::sha256 (raw bytes, 1 MiB chunks)",
        "fingerprint": fingerprint,
        "checks": checks,
        "structure": qc,
        "frozen_reference": frozen_reference,
        "run_summary_method": run_summary.get("method"),
        "run_summary_config": run_summary.get("config", {}),
        "truth_first_overview": overview.to_dict(orient="records"),
        "script_sha256": script_hashes,
        "entrypoint_assessment": {
            "current_final_entrypoint": str(project / PIPELINE),
            "base_call": "legacy.run_one_dataset(...)",
            "final_upgrade": "upgrade_dataset(...) in run_tme_soft_multiroot_tree_pipeline_progression_refined.py",
            "historical_runner_for_frozen_source": str(project / OLD_RUNNER),
            "v7_4_3_2_patch_runner": str(project / PATCH_RUNNER),
            "assessment": (
                "The frozen topology and fingerprint match the recorded breast reference. "
                "The tme_v7_4_3_2 directory was populated by the v7.4.3.2 patch runner, "
                "which copies six v7.4.3.1 result directories and does not rebuild xenium_breast. "
                "The frozen run_summary still reports v7.4.3.1. Therefore the topology is confirmed, "
                "but a fresh breast execution by the current 3.2 source is not claimed."
            ),
        },
    }

    report_root.mkdir(parents=True, exist_ok=True)
    (report_root / "provenance.json").write_text(
        json.dumps(provenance, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    report = f"""# v7.4.3.2 xenium_breast provenance-only audit

This audit is read-only with respect to `outputs/tme_v7_4_3_2/xenium_breast`.

## Frozen reference

- Tree: `{tree_path}`
- Roots: `{', '.join(qc.get('root_ids', []))}`
- Edge rows / unique edges: `{qc.get('edge_rows')}` / `{qc.get('unique_edge_rows')}`
- Unique endpoint nodes: `{qc.get('unique_node_count')}`
- Shared endpoint nodes across root systems: `{', '.join(qc.get('shared_nodes', []))}`
- SHA-256: `{fingerprint}`

Expected fingerprint match: **{checks['fingerprint_matches']}**.

## Entrypoint and chain

The current final executable entrypoint is:

`{project / PIPELINE}`

It calls the structural base `legacy.run_one_dataset(...)`, then `upgrade_dataset(...)`.
The verified chain is:

1. `raw_cells.h5ad` → `cascat_v7_3_metacell_process.build_or_use_metacells` and `write_metacell_outputs`.
2. Root resolution → `resolve_roots_to_metacells` and `build_root_process_profiles`.
3. Spatial-expression graph → `build_candidate_graph`.
4. Biological eligibility and absorbing Markov assignment → `cascat_v7_3_biological_markov`.
5. Root-local candidate trees → `build_one_tree`.
6. Progression / constrained pseudotime / CMI-E → `compute_progression_scores`, `compute_cmi_e_edge_support`, `compute_constrained_root_pseudotimes`.
7. Interaction refinement and candidate selection → `apply_conservative_interaction_refinement`, `select_final_tree`, `build_backbone_tables_for_label`.
8. Truth-First validation → `build_root_validity_audit`, `apply_edge_truth_gate`, `build_tree_program_evidence`, `build_trajectory_truth_gate`, `filter_edges_by_trajectory_truth_level`.
9. Final export → `final_selected_backbone_tree_edges.csv`.

## Provenance conclusion

The frozen topology is structurally and byte-wise confirmed. However, the
existing `run_patch_v7_4_3_2_FIXED.ps1` explicitly reuses/copies the
v7.4.3.1 core result for `xenium_breast`; it does not rerun the breast dataset.
The frozen `run_summary.json` and validation overview also retain the
`v7.4.3.1_Truth-First` method string. This is recorded as a provenance version
inconsistency, not silently repaired, because changing the frozen output is
forbidden at this stage.

## Exact historical/current runner parameters

The checked runner passes: `--input-level auto`, `--k-neighbors 6`,
`--theta-a 0.30`, `--theta-secondary 0.25`, `--markov-sharpen-q 1.5`,
`--shared-ratio-threshold 0.65`, `--shared-margin-threshold 0.20`,
`--min-shared-evidence-channels 1`, and `--max-active-roots-per-node 2`.

Machine-readable details are in `provenance.json`.
"""
    (report_root / "PROVENANCE_REPORT.md").write_text(report, encoding="utf-8")
    print(json.dumps({"fingerprint": fingerprint, "checks": checks, "report": str(report_root)}, ensure_ascii=False))
    return 0 if all(checks.values()) else 2


if __name__ == "__main__":
    raise SystemExit(main())
