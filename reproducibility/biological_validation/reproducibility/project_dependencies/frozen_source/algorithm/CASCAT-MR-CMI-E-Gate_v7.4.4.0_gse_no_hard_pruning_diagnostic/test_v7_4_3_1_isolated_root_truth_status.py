#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Regression tests for corrected isolated-root and root-truth status semantics."""
from __future__ import annotations

from types import SimpleNamespace
import numpy as np
import pandas as pd

import cascat_v7_3_biological_markov as bio
import cascat_v7_4_2_truth_first as truth


def cfg_truth():
    return SimpleNamespace(
        truth_min_trajectory_edges=3,
        truth_min_trajectory_nodes=4,
        truth_require_external_process_evidence_for_level2=True,
    )


def empty_program_summary(root_pos: int = 0) -> pd.DataFrame:
    return pd.DataFrame({
        "root_pos": [root_pos],
        "program_evidence_status": ["unavailable"],
        "program_coherence_pass": [False],
        "interface_support_pass": [False],
        "interface_support_rate": [0.0],
        "root_process_scope": ["tumor_epithelial"],
        "external_process_supported": [False],
    })


def validity(degree: int, status: str = "usable_with_review", hard: str = "") -> pd.DataFrame:
    return pd.DataFrame({
        "root_pos": [0],
        "root_index": [2],
        "root_name": ["node2"],
        "original_root_id": ["root2"],
        "root_process_scope": ["tumor_epithelial"],
        "root_validity_status": [status],
        "root_hard_fail_reasons": [hard],
        "root_quality_score": [0.7],
        "root_graph_degree": [degree],
        "root_isolated_in_trajectory_graph": [degree <= 0],
    })


def test_zero_truth_edges_are_not_local_state_system():
    gate = truth.build_trajectory_truth_gate(
        final_edges=pd.DataFrame(), roots=[2], root_validity=validity(degree=3),
        program_summary=empty_program_summary(), cfg=cfg_truth(),
    )
    assert gate.loc[0, "root_truth_status"] == "INSUFFICIENT_SUPPORT"
    assert gate.loc[0, "trajectory_truth_status"] == "insufficient_support"


def test_one_truth_edge_can_be_local_state_system():
    edges = pd.DataFrame({"root_pos": [0], "source": [2], "target": [3]})
    gate = truth.build_trajectory_truth_gate(
        final_edges=edges, roots=[2], root_validity=validity(degree=1),
        program_summary=empty_program_summary(), cfg=cfg_truth(),
    )
    assert gate.loc[0, "root_truth_status"] == "LOCAL_STATE_SYSTEM"
    assert int(gate.loc[0, "truth_level"]) == 0


def test_invalid_mapping_is_invalid_root():
    gate = truth.build_trajectory_truth_gate(
        final_edges=pd.DataFrame(), roots=[2],
        root_validity=validity(degree=0, status="invalid", hard="projection_too_far_from_root_prior"),
        program_summary=empty_program_summary(), cfg=cfg_truth(),
    )
    assert gate.loc[0, "root_truth_status"] == "INVALID_ROOT"


def test_isolated_root_does_not_crash_markov():
    cfg = SimpleNamespace(
        eps=1e-9, beta_transition=4.0,
        root_node_compatibility_threshold=0.20,
        root_competition_jaccard_threshold=0.50,
        root_local_affinity_threshold=0.42,
        root_local_affinity_power=1.5,
        root_local_min_nodes=1,
    )
    node_domains = pd.DataFrame({
        "node_id": [0, 1, 2],
        "major_compartment": ["tumor_epithelial"] * 3,
    })
    edges = pd.DataFrame({"source": [0], "target": [1], "S_global": [1.0]})
    A_raw, root_mask, component_audit, root_scope = bio.process_constrained_absorbing_markov(
        n_nodes=3, roots=[0, 2], trajectory_edges=edges,
        node_domains=node_domains, cfg=cfg, root_profiles=None,
        root_anchor_sets=None, root_local_affinity=np.ones((3, 2), dtype=float),
    )
    assert A_raw[2, 1] == 1.0
    assert bool(root_mask[2, 1])
    isolated = root_scope.loc[root_scope["root_pos"].astype(int) == 1].iloc[0]
    assert bool(isolated["root_isolated_in_trajectory_graph"])
    assert "isolated_root_local_state_no_trajectory_edges" in set(component_audit["assignment_status"])


def main() -> int:
    tests = [
        test_zero_truth_edges_are_not_local_state_system,
        test_one_truth_edge_can_be_local_state_system,
        test_invalid_mapping_is_invalid_root,
        test_isolated_root_does_not_crash_markov,
    ]
    for fn in tests:
        fn()
        print(f"[PASS] {fn.__name__}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
