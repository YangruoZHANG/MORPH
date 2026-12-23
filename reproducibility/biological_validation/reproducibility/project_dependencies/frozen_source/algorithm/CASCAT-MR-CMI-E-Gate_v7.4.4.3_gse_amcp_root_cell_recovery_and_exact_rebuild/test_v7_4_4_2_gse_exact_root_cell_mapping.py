#!/usr/bin/env python3
"""Focused contract tests for v7.4.4.2 exact AMCP root membership resolution."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cascat_v7_3_metacell_process import normalize_canonical_cell_id, resolve_root_cell_to_metacell_exact


def main() -> None:
    assignment = pd.DataFrame({
        "cell_name": ["Cell_2", "Cell_1", "Cell_3"],
        "metacell_id": ["MC0001", "MC0000", "MC0001"],
        "metacell_index": [1, 0, 1],
        "spatial_x": [9000.0, -9000.0, 0.0],
    })
    exact = resolve_root_cell_to_metacell_exact("Cell_1", assignment)
    assert exact["mapping_method"] == "exact_cell_membership_lookup"
    assert exact["exact_metacell_id"] == "MC0000"
    assert exact["root_cell_in_metacell"] is True
    # Spatial coordinates, centroids and assignment row order cannot affect lookup.
    shifted = assignment.copy(); shifted["spatial_x"] += 1e12
    assert resolve_root_cell_to_metacell_exact("Cell_1", shifted)["exact_metacell_id"] == "MC0000"
    assert resolve_root_cell_to_metacell_exact("Cell_1", shifted.sample(frac=1, random_state=7))["exact_metacell_id"] == "MC0000"
    # A cluster label is not a root-cell ID; there is no fallback.
    cluster_label = resolve_root_cell_to_metacell_exact("C08", assignment)
    assert cluster_label["mapping_method"] == "unresolved_root_cell_missing"
    assert cluster_label["exact_metacell_id"] == ""
    # Missing and duplicated IDs are explicit errors, never proxy assignments.
    assert resolve_root_cell_to_metacell_exact("Cell_missing", assignment)["mapping_status"] == "unresolved"
    duplicate = pd.concat([assignment, assignment.iloc[[1]]], ignore_index=True)
    assert resolve_root_cell_to_metacell_exact("Cell_1", duplicate)["mapping_method"] == "unresolved_duplicate_cell_id"
    normalized, audit = normalize_canonical_cell_id(" Cell_1 ")
    assert normalized == "Cell_1" and audit["normalization_reversible"] is True
    assert not any("nearest" in str(v).lower() for v in exact.values())
    print("[PASS] exact membership is invariant to spatial values and row order")
    print("[PASS] missing, cluster-label and duplicate IDs remain unresolved without fallback")


if __name__ == "__main__":
    main()
