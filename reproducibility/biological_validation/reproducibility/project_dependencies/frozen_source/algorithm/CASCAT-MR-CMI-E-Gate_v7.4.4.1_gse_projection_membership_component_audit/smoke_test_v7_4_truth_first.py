#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Synthetic smoke tests for CASCAT v7.4.2 Truth-First evidence gates."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import tempfile

import numpy as np
import pandas as pd

import cascat_v7_4_2_truth_first as truth


class MockAdata:
    def __init__(self, X: np.ndarray, var_names: list[str], obs_names: list[str], spatial: np.ndarray):
        self.X = X
        self.var_names = np.asarray(var_names, dtype=object)
        self.obs_names = np.asarray(obs_names, dtype=object)
        self.n_obs = len(obs_names)
        self.obs = pd.DataFrame(index=self.obs_names)
        self.obsm = {"spatial": np.asarray(spatial, dtype=float)}


def cfg():
    return SimpleNamespace(
        core_edge_confidence_quantile=0.60,
        core_edge_confidence_floor=0.45,
        truth_min_root_quality=0.50,
        truth_root_max_projection_nn_factor=6.0,
        truth_min_trajectory_edges=3,
        truth_min_trajectory_nodes=4,
        truth_rescue_min_confidence=0.55,
        truth_rescue_min_stability=0.80,
        truth_min_edge_stability=0.60,
        truth_min_s_global_floor=0.03,
        truth_s_global_quantile_floor=0.05,
        truth_max_cost_median_factor=8.0,
        truth_max_cmi_conflict=0.25,
        truth_program_min_genes=2,
        truth_min_program_nodes=4,
        truth_min_program_spearman=0.40,
        truth_max_program_q=0.10,
        truth_interface_min_mass=0.10,
        truth_min_interface_support_rate=0.10,
        truth_distinct_program_distance=0.25,
        truth_distinct_max_program_diff=0.50,
    )


def main() -> int:
    # 8 metacells, two programs, one monotonic program progression.
    n = 8
    genes = ["MKI67", "TOP2A", "PCNA", "HIF1A", "VEGFA", "CA9"]
    X = np.zeros((n, len(genes)), dtype=float)
    X[:, 0:3] = np.arange(n)[:, None]
    X[:, 3:6] = np.arange(n)[::-1, None]
    adata = MockAdata(X, genes, [f"MC{i:04d}" for i in range(n)], np.c_[np.arange(n), np.zeros(n)])

    program_scores, availability = truth.compute_process_program_scores(adata, min_genes=2)
    assert availability["program_available"].sum() >= 2
    assert program_scores["program__Proliferation"].notna().all()

    # Root 0 has a deliberately fake rescue connector 0-1; root 4 has a valid chain.
    edges = pd.DataFrame([
        {"root_pos": 0, "source": 0, "target": 1, "source_name": "MC0000", "target_name": "MC0001", "edge_confidence": 0.20, "core_threshold": 0.70, "S_global": 0.001, "cost_final": 100.0, "cmi_env_conflict": 0.0, "core_selected_reason": "root_path_rescue"},
        {"root_pos": 0, "source": 1, "target": 2, "source_name": "MC0001", "target_name": "MC0002", "edge_confidence": 0.90, "core_threshold": 0.70, "S_global": 0.90, "cost_final": 1.0, "cmi_env_conflict": 0.0, "core_selected_reason": "above_adaptive_confidence_threshold"},
        {"root_pos": 0, "source": 2, "target": 3, "source_name": "MC0002", "target_name": "MC0003", "edge_confidence": 0.91, "core_threshold": 0.70, "S_global": 0.90, "cost_final": 1.0, "cmi_env_conflict": 0.0, "core_selected_reason": "above_adaptive_confidence_threshold"},
        {"root_pos": 1, "source": 4, "target": 5, "source_name": "MC0004", "target_name": "MC0005", "edge_confidence": 0.90, "core_threshold": 0.82, "S_global": 0.80, "cost_final": 1.0, "cmi_env_conflict": 0.0, "core_selected_reason": "above_adaptive_confidence_threshold", "pseudotime_source": 0.0, "pseudotime_target": 0.33},
        {"root_pos": 1, "source": 5, "target": 6, "source_name": "MC0005", "target_name": "MC0006", "edge_confidence": 0.91, "core_threshold": 0.82, "S_global": 0.80, "cost_final": 1.0, "cmi_env_conflict": 0.0, "core_selected_reason": "above_adaptive_confidence_threshold", "pseudotime_source": 0.33, "pseudotime_target": 0.66},
        {"root_pos": 1, "source": 6, "target": 7, "source_name": "MC0006", "target_name": "MC0007", "edge_confidence": 0.92, "core_threshold": 0.82, "S_global": 0.80, "cost_final": 1.0, "cmi_env_conflict": 0.0, "core_selected_reason": "above_adaptive_confidence_threshold", "pseudotime_source": 0.66, "pseudotime_target": 1.0},
    ])
    passed, audit = truth.apply_edge_truth_gate(edges, [0, 4], cfg())
    fake = audit.loc[(audit["root_pos"] == 0) & (audit["source"] == 0)].iloc[0]
    assert not bool(fake["edge_truth_gate_pass"])
    assert "rescue_confidence_below_hard_floor" in str(fake["edge_truth_gate_reasons"])
    assert len(passed.loc[passed["root_pos"] == 0]) == 0  # downstream edges disconnected after veto
    assert len(passed.loc[passed["root_pos"] == 1]) == 3

    with tempfile.TemporaryDirectory() as td:
        out = Path(td)
        pd.DataFrame({
            "root_pos": [0, 1],
            "root_process_scope": ["tumor_epithelial_process", "tumor_epithelial_process"],
            "root_allowed_compartments": ["tumor_epithelial", "tumor_epithelial"],
        }).to_csv(out / "root_process_scope.csv", index=False)
        pd.DataFrame({
            "metacell_id": adata.obs_names,
            "frac_tumor_epithelial": np.ones(n),
            "frac_lymphoid": np.zeros(n),
            "frac_myeloid": np.zeros(n),
        }).to_csv(out / "metacell_summary.csv", index=False)

        final_pseudo = pd.DataFrame({
            "root_pos": [1, 1, 1, 1],
            "node_id": [4, 5, 6, 7],
            "pseudotime": [0.0, 0.33, 0.66, 1.0],
        })
        detail, summary = truth.build_tree_program_evidence(
            program_scores, availability, passed, final_pseudo, [0, 4], out, cfg()
        )
        assert len(summary) == 2

        root_validity = pd.DataFrame([
            {"root_pos": 0, "root_index": 0, "root_name": "MC0000", "original_root_id": "R0", "root_process_scope": "tumor_epithelial_process", "root_validity_status": "strong", "root_quality_score": 0.9},
            {"root_pos": 1, "root_index": 4, "root_name": "MC0004", "original_root_id": "R1", "root_process_scope": "tumor_epithelial_process", "root_validity_status": "strong", "root_quality_score": 0.9},
        ])
        gate = truth.build_trajectory_truth_gate(passed, [0, 4], root_validity, summary, cfg())
        assert int(gate.loc[gate.root_pos == 0, "truth_level"].iloc[0]) == 0
        assert int(gate.loc[gate.root_pos == 1, "truth_level"].iloc[0]) >= 1

    print("v7.4.2 Truth-First smoke tests passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
