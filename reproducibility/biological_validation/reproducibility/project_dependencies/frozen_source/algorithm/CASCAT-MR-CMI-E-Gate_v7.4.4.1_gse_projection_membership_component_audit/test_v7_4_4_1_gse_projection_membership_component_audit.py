#!/usr/bin/env python3
"""Output-level regression checks for the v7.4.4.1 read-only audit."""
from __future__ import annotations
import json
from pathlib import Path
import pandas as pd

PROJECT = Path(__file__).resolve().parents[2]
OUT = PROJECT / "outputs" / "tme_v7_4_4_1_gse_projection_membership_component_audit"

def check(ok: bool, message: str) -> None:
    if not ok: raise AssertionError(message)

def main() -> None:
    required = ["GSE_AMCP_TO_METACELL_PROJECTION_AUDIT.csv","GSE_AMCP_ROOT_PROJECTION_TOP10.csv","GSE_MEMBERSHIP_STAGE_BY_NODE.csv","GSE_ROOT_COMPETITION_AUDIT.csv","GSE_COMPONENT_WISE_MST_SUMMARY.csv","GSE_COMPONENT_WISE_MST_EDGES.csv"]
    check(all((OUT / x).exists() for x in required), "required audit output missing")
    top = pd.read_csv(OUT / "GSE_AMCP_ROOT_PROJECTION_TOP10.csv")
    check((top.groupby("amcp_root_id").size() >= 10).all(), "each AMCP root needs at least ten overlap candidates")
    collapse = pd.read_csv(OUT / "GSE_MEMBERSHIP_COLLAPSE_SUMMARY.csv")
    check({"first_membership_collapse_stage","exact_collapse_reason","nodes_before","nodes_after"}.issubset(collapse.columns), "collapse fields missing")
    mst = pd.read_csv(OUT / "GSE_COMPONENT_WISE_MST_SUMMARY.csv")
    check(mst.tree_invariant.astype(bool).all(), "component MST invariant failed")
    before=json.loads((OUT / "PROTECTED_HASHES_BEFORE.json").read_text(encoding="utf-8"));after=json.loads((OUT / "PROTECTED_HASHES_AFTER.json").read_text(encoding="utf-8"))
    check(before == after, "an existing result changed")
    print("[PASS] ROOT_PROJECTION_CANDIDATES_AUDITED")
    print("[PASS] MEMBERSHIP_COLLAPSE_STAGE_IDENTIFIED")
    print("[PASS] ROOT_COMPETITION_AUDITED")
    print("[PASS] COMPONENT_OVERLAP_AUDITED")
    print("[PASS] COMPONENT_WISE_MST_PASS")
    print("[FINAL] GSE_V7_4_4_1_AUDIT_PASS")
if __name__ == "__main__": main()
