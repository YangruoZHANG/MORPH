#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Minimal regression tests for the v7.4.3.2 correctness patch."""
from __future__ import annotations

import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

import cascat_v7_3_metacell_process as meta
import cascat_v7_4_2_truth_first as truth
import generate_v7_4_biological_interpretation as biointerp


class MockAdata:
    def __init__(self, obs: pd.DataFrame, spatial: np.ndarray):
        self.obs = obs.copy()
        self.obs_names = self.obs.index.astype(str)
        self.obsm = {"spatial": np.asarray(spatial, dtype=float)}
        self.n_obs = len(obs)


def test_unrecognized_root_type_is_unavailable_not_incompatible() -> None:
    obs = pd.DataFrame(
        {
            "metacell_id": ["MC0", "MC1"],
            "source_cluster_id": ["A", "B"],
            "major_compartment": ["tumor_epithelial", "myeloid"],
            "frac_tumor_epithelial": [1.0, 0.0],
            "frac_myeloid": [0.0, 1.0],
        },
        index=["MC0", "MC1"],
    )
    adata = MockAdata(obs, np.array([[0.0, 0.0], [10.0, 0.0]]))
    roots_df = pd.DataFrame(
        {
            "root_id": ["C17"],
            "root_type": ["Stem_Progenitor-like"],
            "x": [0.5],
            "y": [0.0],
        }
    )
    roots, resolved = meta.resolve_roots_to_metacells(
        adata_meta=adata,
        roots_df=roots_df,
        dataset_name="GSE193460",
        cfg=SimpleNamespace(root_projection_top_k=2, root_projection_type_weight=0.35),
    )
    assert roots == [0]
    assert bool(resolved.loc[0, "root_type_evidence_available"]) is False
    assert resolved.loc[0, "root_type_evidence_status"] == "unrecognized_type_evidence_unavailable"
    assert float(resolved.loc[0, "root_projection_type_weight_effective"]) == 0.0


def _write_root_audit_inputs(base: Path, *, type_available: bool, type_compat: float) -> MockAdata:
    obs = pd.DataFrame(index=["MC0", "MC1"])
    adata = MockAdata(obs, np.array([[0.0, 0.0], [1.0, 0.0]]))
    pd.DataFrame(
        {
            "root_id": ["C17"],
            "original_root_value": ["C17"],
            "root_type_used": ["Stem_Progenitor-like" if not type_available else "Myeloid-like"],
            "root_allowed_compartments": ["" if not type_available else "myeloid"],
            "root_type_evidence_available": [type_available],
            "root_type_evidence_status": ["unrecognized_type_evidence_unavailable" if not type_available else "recognized_compartment_evidence"],
            "projection_distance": [0.1],
            "root_type_compatibility": [type_compat],
        }
    ).to_csv(base / "resolved_roots.csv", index=False)
    pd.DataFrame(
        {
            "root_pos": [0],
            "root_process_scope": ["tumor_epithelial_process"],
            "root_allowed_compartments": ["tumor_epithelial"],
            "root_scope_size": [10],
        }
    ).to_csv(base / "root_process_scope.csv", index=False)
    pd.DataFrame({"root_pos": [0], "anchor_score": [1.0]}).to_csv(base / "root_anchor_sets.csv", index=False)
    return adata


def test_unrecognized_type_does_not_hard_fail_root_validity() -> None:
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        adata = _write_root_audit_inputs(base, type_available=False, type_compat=0.0)
        audit = truth.build_root_validity_audit(
            adata=adata,
            roots=[0],
            results_dir=base,
            trajectory_edges=pd.DataFrame({"source": [0], "target": [1]}),
            cfg=SimpleNamespace(truth_root_max_projection_nn_factor=6.0, truth_min_root_quality=0.50),
        )
        assert "root_type_incompatible" not in str(audit.loc[0, "root_hard_fail_reasons"])
        assert audit.loc[0, "root_validity_status"] != "invalid"
        assert bool(audit.loc[0, "root_type_evidence_available"]) is False
        assert "root_type_unrecognized" in str(audit.loc[0, "root_validity_notes"])


def test_recognized_incompatible_type_still_hard_fails() -> None:
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        adata = _write_root_audit_inputs(base, type_available=True, type_compat=0.0)
        audit = truth.build_root_validity_audit(
            adata=adata,
            roots=[0],
            results_dir=base,
            trajectory_edges=pd.DataFrame({"source": [0], "target": [1]}),
            cfg=SimpleNamespace(truth_root_max_projection_nn_factor=6.0, truth_min_root_quality=0.50),
        )
        assert audit.loc[0, "root_validity_status"] == "invalid"
        assert "root_type_incompatible" in str(audit.loc[0, "root_hard_fail_reasons"])


def test_empty_authoritative_final_tree_never_falls_back() -> None:
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        pd.DataFrame(columns=["root_pos", "source", "target"]).to_csv(
            base / "final_selected_backbone_tree_edges.csv", index=False
        )
        pd.DataFrame({"root_pos": [0], "source": [0], "target": [1]}).to_csv(
            base / "root_specific_tree_edges.csv", index=False
        )
        loaded = biointerp._load_final_edges(base)
        assert loaded.empty


def test_legacy_fallback_only_when_authoritative_file_missing() -> None:
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        pd.DataFrame({"root_pos": [0], "source": [0], "target": [1]}).to_csv(
            base / "root_specific_tree_edges.csv", index=False
        )
        loaded = biointerp._load_final_edges(base)
        assert len(loaded) == 1


def main() -> int:
    tests = [
        test_unrecognized_root_type_is_unavailable_not_incompatible,
        test_unrecognized_type_does_not_hard_fail_root_validity,
        test_recognized_incompatible_type_still_hard_fails,
        test_empty_authoritative_final_tree_never_falls_back,
        test_legacy_fallback_only_when_authoritative_file_missing,
    ]
    for test in tests:
        test()
        print(f"[PASS] {test.__name__}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
