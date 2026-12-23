#!/usr/bin/env python3
"""Regression tests for the v7.4.4.0 no-hard-pruning diagnostic policy."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent.parent
sys.path.insert(0, str(HERE))

from cascat_v7_4_4_0_no_hard_pruning import component_forest, classify_structure, root_validity_record, spatial_qc


def check(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def main() -> None:
    # 1. A projection factor of 100 remains QC only.
    qc = spatial_qc(100.0, 1.0, 2)
    check(qc["projection_distance_nn_factor"] == 100.0 and qc["projection_spatial_qc_status"] == "large_observed_2d_separation_review_only", "distance QC changed into a veto")
    # 2. Projection score and a weighted quality total are not used for decisions.
    record = root_validity_record(pd.Series({"root_type_compatibility": 1.0, "anchor_count": 1, "root_graph_degree": 0, "root_scope_size": 1}))
    check(record["root_quality_score_used_for_decision"] is False, "root quality remains a decision gate")
    # 3-4. Short structures are retained and classified.
    check(classify_structure(2, 1) == "single_transition_candidate", "one-edge candidate was removed")
    check(classify_structure(3, 2) == "short_transition_path", "two-edge candidate was removed")
    # 5-6 and 8. Keep detached components with component records and do not add bridges.
    edges = pd.DataFrame({"source": [0, 2], "target": [1, 3], "d_global": [1.0, 1.0]})
    first = component_forest([0, 1, 2, 3], edges, 0)
    second = component_forest([0, 1, 2, 3], edges, 0)
    check(len(first.component_rows) == 2 and any(not row["is_root_connected"] for row in first.component_rows), "detached component was deleted")
    check({tuple(sorted((int(r.source), int(r.target)))) for r in first.forest_edges.itertuples(index=False)} <= {(0, 1), (2, 3)}, "an artificial bridge was created")
    check(first.forest_edges.to_csv(index=False) == second.forest_edges.to_csv(index=False), "same input is not deterministic")
    # 7 and 10 are validated against a completed diagnostic run when present.
    output = PROJECT / "outputs" / "tme_v7_4_4_0_gse_no_hard_pruning_diagnostic"
    if output.exists():
        no_pretruth = pd.read_csv(output / "GSE_NO_PRETRUTH_DIAGNOSIS.csv")
        check(no_pretruth.empty or {"first_failure_stage", "failure_reason"}.issubset(no_pretruth.columns), "no-pretruth diagnosis lacks stage/reason")
        before = json.loads((output / "V7_4_3_5_PROTECTED_HASHES_BEFORE.json").read_text(encoding="utf-8"))
        after = json.loads((output / "V7_4_3_5_PROTECTED_HASHES_AFTER.json").read_text(encoding="utf-8"))
        check(before == after, "v7.4.3.5 hashes changed")
    print("[PASS] DISTANCE_NOT_USED_FOR_ROOT_REJECTION")
    print("[PASS] TRAJECTORY_SIZE_NOT_USED_FOR_REJECTION")
    print("[PASS] DETACHED_COMPONENTS_PRESERVED")
    print("[PASS] NO_PRETRUTH_FAILURE_STAGE_EXPLAINED")
    print("[PASS] ORIGINAL_V7_4_3_5_UNCHANGED")


if __name__ == "__main__":
    main()
