#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Twenty pre-freeze invariants for Truth-First annotation V3.2."""

from __future__ import annotations

import hashlib
import inspect
import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from annotate_truth_first_multicompartment_v3 import read_csv, sha256
from annotate_truth_first_multicompartment_v3_2 import (
    CORE_MARKERS,
    DATASETS,
    MAJOR_PROGRAMS,
    STATE_COMPATIBILITY,
    STATE_PROGRAMS,
    apply_stability_and_visualization,
    build_edge_outputs,
    canonical_node_id,
    cell_level_purity,
    compute_state_scores,
    count_shared_node_inconsistency,
    identity_components,
    marker_role,
    orthogonal_concordance,
    read_tree,
    resolve_major,
    resolve_state,
    semantic_qc_counts,
    simplified_identity_from_cells,
)


PROJECT = next(
    (
        parent
        for parent in Path(__file__).resolve().parents
        if (parent / "data").is_dir() and (parent / "outputs").is_dir()
    ),
    Path(__file__).resolve().parents[1],
)


def identity_candidate(score: float, gate: bool, strong: bool = False, core_available: int = 1) -> dict:
    return {"final_identity_score": score, "n_core_detected": int(gate), "n_core_available": core_available, "gate_pass": gate, "strong_gate_pass": strong, "program_availability_status": "USABLE" if core_available else "INSUFFICIENT_PANEL"}


def state_row(program: str, family: str, gate: bool = False, score: float = 0.0, status: str = "USABLE", calibration: str = "CALIBRATED_ALL_METACELLS") -> dict:
    compatible = program in STATE_COMPATIBILITY[family]
    return {"program": program, "compatibility_pass": compatible, "gate_pass": gate if compatible else False, "calibrated_score": score, "n_detected_markers": 3 if gate else 0, "detected_markers": "A;B;C" if gate else "", "program_availability_status": status, "program_confidence_cap": "high" if status == "USABLE" else "none", "calibration_status": calibration if compatible else "NOT_CALIBRATED_INCOMPATIBLE", "reference_source": "all_dataset_metacells", "primary_reference_pool": family, "fallback_reference_pool": "", "reference_n": 10, "effective_reference_n": 10}


def base_visual_label(n: int = 20, compound_complete: bool = True) -> dict:
    return {"metacell_n_cells": n, "identity_confidence": "high", "state_confidence": "high", "major_compartment": "T_NK", "identity_resolution_mode": "resolved_single", "functional_state": "proliferating; cytotoxic", "state_program_availability_status": "USABLE", "state_calibration_status": "CALIBRATED_ALL_METACELLS", "state_compatibility_pass": True, "state_composite_support_complete": compound_complete, "state_guardrail_violation": False}


class V32Invariants(unittest.TestCase):
    def test_01_shared_marker_cannot_decide_compartment(self) -> None:
        genes = {"FCER1G": 0, "TYROBP": 1}
        cells = np.ones((20, 2), dtype=float)
        self.assertEqual(simplified_identity_from_cells(cells, genes), "Unresolved")

    def test_02_ubiquitous_marker_not_decisive(self) -> None:
        role, _, decisive = marker_role("Stromal", "COL1A1", {"COL1A1"})
        self.assertEqual(role, "SHARED")
        self.assertFalse(decisive)

    def test_03_high_percentile_weak_absolute_not_resolved(self) -> None:
        candidates = {p: identity_candidate(0.99 if p == "Myeloid" else 0.1, False) for p in MAJOR_PROGRAMS}
        out = resolve_major(candidates)
        self.assertEqual(out["major_compartment"], "Unresolved")

    def test_04_no_core_panel_is_unresolved_insufficient_panel(self) -> None:
        candidates = {p: identity_candidate(0.0, False, core_available=0) for p in MAJOR_PROGRAMS}
        out = resolve_major(candidates)
        self.assertEqual(out["identity_resolution_mode"], "unresolved_insufficient_panel")

    def test_05_calibration_uses_all_compatible_metacells(self) -> None:
        mcs = [f"MC{i:04d}" for i in range(6)]
        genes = sorted(set().union(*STATE_PROGRAMS.values()))
        context = {"mc_ids": mcs, "genes": genes, "mc_counts": {m: 20 for m in mcs}, "all_values": {m: {g: 1.0 for g in genes} for m in mcs}, "all_detection": {m: {g: 0.5 for g in genes} for m in mcs}, "all_detected_counts": {m: {g: 10 for g in genes} for m in mcs}}
        identity = {m: {"major_compartment": "T_NK"} for m in mcs}
        scores, pools = compute_state_scores(context, identity)
        self.assertEqual(len(pools["T_NK"]), 6)
        self.assertEqual(scores[mcs[0]]["proliferating"]["reference_source"], "all_dataset_metacells")

    def test_06_unavailable_is_not_baseline(self) -> None:
        family = "T_NK"
        scores = {p: state_row(p, family, status="UNAVAILABLE") for p in STATE_PROGRAMS}
        out = resolve_state("MC0001", {"state_family": family, "metacell_n_cells": 20}, scores, {family: 1})
        self.assertEqual(out["functional_state"], "state-unavailable")

    def test_07_master_state_unavailable_matches_nodes(self) -> None:
        df = pd.DataFrame({"functional_state": ["state-unavailable", "baseline-like", "state-unavailable"], "state_composite_attempted": [False] * 3, "state_composite_support_complete": [False] * 3})
        self.assertEqual(semantic_qc_counts(df)["n_state_unavailable"], 2)

    def test_08_complete_generic_compound_requires_all_components(self) -> None:
        family = "MYELOID"
        scores = {p: state_row(p, family) for p in STATE_PROGRAMS}
        scores["macrophage-repair-like"] = state_row("macrophage-repair-like", family, True, 0.50)
        scores["proliferating"] = state_row("proliferating", family, True, 0.40)
        out = resolve_state("MC0001", {"state_family": family, "metacell_n_cells": 20}, scores, {family: 3})
        self.assertIn(";", out["functional_state"])
        self.assertTrue(out["state_composite_support_complete"])

    def test_09_incomplete_compound_not_full_label(self) -> None:
        label = base_visual_label(compound_complete=False)
        apply_stability_and_visualization(label, {"identity_stability": 0.9, "state_stability": 0.9, "full_label_stability": 0.9})
        self.assertFalse(label["full_label_visualizable"])

    def test_10_master_compound_count_matches_semicolons(self) -> None:
        df = pd.DataFrame({"functional_state": ["a; b", "baseline-like", "c; d"], "state_composite_attempted": [True, False, True], "state_composite_support_complete": [True, False, True]})
        self.assertEqual(semantic_qc_counts(df)["n_compound_states"], 2)

    def test_11_n_cells_below_10_cannot_be_high(self) -> None:
        label = base_visual_label(n=6)
        apply_stability_and_visualization(label, {"identity_stability": 1.0, "state_stability": 1.0, "full_label_stability": 1.0})
        self.assertNotEqual(label["identity_confidence"], "high")
        self.assertNotEqual(label["state_confidence"], "high")

    def test_12_compositional_and_intrinsic_mixed_are_distinct(self) -> None:
        gene_pos = {"EPCAM": 0, "KRT8": 1, "LST1": 2, "AIF1": 3}
        base = {"gene_pos": gene_pos, "genes": list(gene_pos), "tree_spatial": {}}
        compositional = np.asarray([[1, 1, 0, 0], [1, 1, 0, 0], [0, 0, 1, 1], [0, 0, 1, 1]], dtype=float)
        intrinsic = np.asarray([[1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1]], dtype=float)
        resolved = {"major_compartment": "Mixed"}
        c1 = {**base, "tree_cell_counts": {"MC0001": compositional}}
        c2 = {**base, "tree_cell_counts": {"MC0001": intrinsic}}
        self.assertEqual(cell_level_purity("MC0001", resolved, c1, set())["mixed_evidence_mode"], "COMPOSITIONAL_MIXTURE")
        self.assertEqual(cell_level_purity("MC0001", resolved, c2, set())["mixed_evidence_mode"], "CELL_INTRINSIC_COEXPRESSION")

    def test_13_uncertain_endpoint_not_supported_transition(self) -> None:
        edges = pd.DataFrame([{"root_id": "MC0001", "source_name": "MC0001", "target_name": "MC0002"}])
        labels = {"MC0001": {"visualization_tier": "STRUCTURE_ONLY_REVIEW", "major_compartment": "Unresolved", "functional_state": "baseline-like", "identity_visualizable": False, "state_visualizable": False, "identity_stability": 0.2, "state_stability": 0.2, "full_label_stability": 0.2, "full_label_visualizable": False, "display_label": "Unresolved"}, "MC0002": {"visualization_tier": "IDENTITY_ONLY", "major_compartment": "Epithelial", "functional_state": "baseline-like", "identity_visualizable": True, "state_visualizable": False, "identity_stability": 0.9, "state_stability": 0.9, "full_label_stability": 0.5, "full_label_visualizable": False, "display_label": "Epithelial"}}
        out = build_edge_outputs(edges, labels, {}, {})
        self.assertFalse(bool(out.transition_visualizable.iloc[0]))
        self.assertIn(out.transition_resolution_mode.iloc[0], {"STRUCTURE_ONLY", "MIXED_COMPOSITION_ENDPOINT", "UNCERTAIN_ENDPOINT"})

    def test_14_canonical_node_join(self) -> None:
        self.assertEqual(canonical_node_id("MC_7"), "MC0007")
        self.assertEqual(canonical_node_id(7), "MC0007")

    def test_15_frozen_fingerprints_match(self) -> None:
        for dataset in DATASETS:
            _, _, frozen = read_tree(PROJECT, dataset)
            self.assertEqual(sha256(Path(frozen["tree_path"])), frozen["verified_fingerprint"])

    def test_16_shared_node_inconsistency_zero(self) -> None:
        rows = pd.DataFrame([{"node": "MC0001", "display_label": "A"}, {"node": "MC0001", "display_label": "A"}])
        self.assertEqual(count_shared_node_inconsistency(rows), 0)

    def test_17_json_schema(self) -> None:
        required = {"dataset", "pipeline_integrity_status", "annotation_evidence_status", "visualization_readiness", "trajectory_interpretation_readiness", "n_state_unavailable", "n_compound_states"}
        out = PROJECT / "outputs" / "truth_first_annotation_v3_2_multicompartment"
        for dataset in DATASETS:
            path = out / dataset / f"{dataset}_annotation_qc_v3_2.json"
            if path.exists():
                self.assertTrue(required <= set(json.loads(path.read_text(encoding="utf-8"))))

    def test_18_original_v3_and_v31_files_unchanged(self) -> None:
        expected = {
            "annotate_truth_first_multicompartment_v3.py": "449e4418d0dbcbdb5b9733605c27fec6291f6d887cc2e6cedeff0a404a2a8fd7",
            "annotate_truth_first_multicompartment_v3_1.py": "2f40984917a67d217d1a099a56b5c84693c961a1601bf922ec15ddd2fa877ef3",
            "audit_marker_availability_v3_1.py": "4a790fec5a83a089b7c474bb14b7bcd062da22a710f818534820a64a3326242f",
            "summarize_truth_first_annotation_v3_1.py": "20110991c900ae3751bc68148af19e0385a83c821d01bbb0a7a52e76b8a7802a",
            "run_truth_first_annotation_v3_1.py": "2cbd0e591539897f1583bd09b0e13293a19a3b570061d556ad3714b41c3db329",
            "test_truth_first_annotation_v3_1.py": "6e7d152f6b1f178f2d86319f1e285e08c959668b360d264bad6ab91b8d6dae23",
        }
        folder = PROJECT / "algorithm" / "标签"
        for name, digest in expected.items():
            self.assertEqual(hashlib.sha256((folder / name).read_bytes()).hexdigest(), digest)

    def test_19_xenium_breast_hash_unchanged(self) -> None:
        path = PROJECT / "outputs" / "tme_v7_4_3_2" / "xenium_breast" / "final_selected_backbone_tree_edges.csv"
        self.assertEqual(sha256(path), "7f99eaca116cebc242e935d0789a76531377b370d0b0a66dc560e97e639c3b5d")

    def test_20_metadata_is_audit_only(self) -> None:
        self.assertNotIn("summary", inspect.getsource(identity_components))
        self.assertNotIn("summary", inspect.getsource(resolve_major))
        self.assertIn("AUDIT_ONLY_NOT_USED_FOR_LABEL_GENERATION", inspect.getsource(orthogonal_concordance))


if __name__ == "__main__":
    unittest.main(verbosity=2)
