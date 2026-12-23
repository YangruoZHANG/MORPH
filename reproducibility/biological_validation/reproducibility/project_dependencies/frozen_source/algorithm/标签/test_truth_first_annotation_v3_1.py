#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Unit tests for Truth-First annotation V3.1 decision invariants."""

from __future__ import annotations

import unittest

import pandas as pd

from annotate_truth_first_multicompartment_v3_1 import (
    calibration_metadata,
    choose_state_v31,
    compatibility_pass,
    count_shared_node_inconsistency,
    program_availability,
    resolve_compound_exhausted,
    resolve_identity_candidates,
)


def candidate(score: float, gate: bool, hits: int = 2, status: str = "USABLE") -> dict:
    return {
        "score": score, "gate_pass": gate, "n_detected_markers": hits,
        "program_availability_status": status,
    }


def state_component(gate: bool, absolute: float = 0.6) -> dict:
    return {"gate_pass": gate, "absolute_score": absolute}


class IdentityResolutionTests(unittest.TestCase):
    def test_zero_gate_pass_is_unresolved_not_mixed(self) -> None:
        out = resolve_identity_candidates({"T/NK-like": candidate(0.4, False), "Myeloid-like": candidate(0.39, False)})
        self.assertEqual(out["major_compartment"], "Unresolved-like")
        self.assertNotEqual(out["identity_resolution_mode"], "mixed_supported")

    def test_two_close_strong_gate_pass_are_mixed(self) -> None:
        out = resolve_identity_candidates({"T/NK-like": candidate(0.51, True), "Myeloid-like": candidate(0.47, True)})
        self.assertEqual(out["major_compartment"], "Mixed-compartment-like")
        self.assertEqual(out["identity_resolution_mode"], "mixed_supported")

    def test_one_gate_pass_is_selected(self) -> None:
        out = resolve_identity_candidates({"T/NK-like": candidate(0.51, True), "Myeloid-like": candidate(0.50, False)})
        self.assertEqual(out["major_compartment"], "T/NK-like")
        self.assertEqual(out["identity_resolution_mode"], "resolved_single")

    def test_mixed_and_unresolved_scores_are_preserved(self) -> None:
        mixed = resolve_identity_candidates({"T/NK-like": candidate(0.51, True), "Myeloid-like": candidate(0.47, True)})
        unresolved = resolve_identity_candidates({"T/NK-like": candidate(0.31, False), "Myeloid-like": candidate(0.29, False)})
        self.assertGreater(mixed["identity_raw_top1_score"], 0)
        self.assertGreater(mixed["identity_gated_top2_score"], 0)
        self.assertGreater(unresolved["identity_raw_top1_score"], 0)
        self.assertEqual(unresolved["identity_gated_top1_score"], 0)


class StateInvariantTests(unittest.TestCase):
    def test_tnk_macrophage_repair_is_incompatible(self) -> None:
        self.assertFalse(compatibility_pass("T_NK", "macrophage-repair-like"))

    def test_myeloid_exhausted_never_final(self) -> None:
        identity = {"state_family": "MYELOID"}
        calibration = calibration_metadata("MYELOID", [f"MC{i:04d}" for i in range(5)])
        values = {"PDCD1": 2.0, "LAG3": 2.0, "NKG7": 2.0, "GNLY": 2.0}
        detection = {g: 0.9 for g in values}
        pct = {g: 0.9 for g in values}
        row, audit = choose_state_v31("MC0001", identity, values, detection, pct, calibration)
        self.assertNotIn("exhausted-like", row["functional_state"])
        cp = next(x for x in audit if x["program"] == "checkpoint-associated")
        self.assertFalse(cp["compatibility_pass"])

    def test_zero_available_is_unavailable(self) -> None:
        status, cap = program_availability(0, 0, {"min_available": 2, "desired_available": 3})
        self.assertEqual(status, "UNAVAILABLE")
        self.assertEqual(cap, "none")

    def test_two_reference_nodes_are_insufficient(self) -> None:
        meta = calibration_metadata("T_NK", ["MC0001", "MC0002"])
        self.assertEqual(meta["state_calibration_status"], "INSUFFICIENT_REFERENCE_POOL")

    def test_exhausted_requires_both_components(self) -> None:
        missing_checkpoint = resolve_compound_exhausted("T_NK", state_component(False), state_component(True), "CALIBRATED")
        missing_cytotoxic = resolve_compound_exhausted("T_NK", state_component(True), state_component(False), "CALIBRATED")
        self.assertFalse(missing_checkpoint["state_composite_support_complete"])
        self.assertFalse(missing_cytotoxic["state_composite_support_complete"])


class SharedNodeTests(unittest.TestCase):
    def test_shared_node_consistency_zero(self) -> None:
        trajectory = pd.DataFrame([
            {"node": "MC0001", "display_label": "T cell-like"},
            {"node": "MC0001", "display_label": "T cell-like"},
            {"node": "MC0002", "display_label": "Myeloid-like"},
        ])
        self.assertEqual(count_shared_node_inconsistency(trajectory), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
