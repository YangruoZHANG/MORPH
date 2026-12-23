#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Validate CASCAT-MR-CMI-E-Gate v7.4 Truth-First outputs.

The validator checks method contracts rather than claiming experimental truth.
It fails when unsupported roots appear in the final backbone, when rejected
rescue edges leak into the final forest, or when a pair is labelled as distinct
biological processes without Level-2 molecular-program support.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import pandas as pd


REQUIRED = [
    "root_validity_audit.csv",
    "process_program_availability.csv",
    "pre_truth_gate_backbone_tree_edges.csv",
    "edge_truth_gate_audit.csv",
    "trajectory_truth_gate_by_root.csv",
    "process_distinctness_matrix.csv",
    "truth_first_validation_overview.csv",
    "final_selected_backbone_tree_edges.csv",
]


def _read(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def validate(outdir: Path) -> dict[str, object]:
    errors: list[str] = []
    warnings: list[str] = []
    missing = [name for name in REQUIRED if not (outdir / name).exists()]
    if missing:
        errors.append("missing required files: " + ", ".join(missing))
        return {"status": "FAIL", "errors": errors, "warnings": warnings, "missing": missing}

    gate = _read(outdir / "trajectory_truth_gate_by_root.csv")
    final_edges = _read(outdir / "final_selected_backbone_tree_edges.csv")
    audit = _read(outdir / "edge_truth_gate_audit.csv")
    distinct = _read(outdir / "process_distinctness_matrix.csv")
    bio_audit = _read(outdir / "biological_compatibility_audit_final.csv") if (outdir / "biological_compatibility_audit_final.csv").exists() else pd.DataFrame()

    if gate.empty:
        errors.append("trajectory_truth_gate_by_root.csv is empty")
    else:
        levels = pd.to_numeric(gate["truth_level"], errors="coerce").fillna(0).astype(int)
        level0 = set(gate.loc[levels == 0, "root_pos"].astype(int).tolist())
        level1plus = set(gate.loc[levels >= 1, "root_pos"].astype(int).tolist())
        if not final_edges.empty:
            roots_in_final = set(pd.to_numeric(final_edges["root_pos"], errors="coerce").dropna().astype(int).tolist())
            leaked = sorted(roots_in_final & level0)
            if leaked:
                errors.append(f"Level-0 roots leaked into final backbone: {leaked}")
            unknown = sorted(roots_in_final - level1plus)
            if unknown:
                errors.append(f"final backbone contains roots without Level>=1 support: {unknown}")

    if not audit.empty and "edge_truth_gate_pass" in audit.columns and not final_edges.empty:
        key_cols = ["root_pos", "source", "target"]
        final_keys = final_edges[key_cols].copy()
        # undirected canonical key
        final_keys["u"] = final_keys[["source", "target"]].min(axis=1).astype(int)
        final_keys["v"] = final_keys[["source", "target"]].max(axis=1).astype(int)
        aud = audit.copy()
        aud["u"] = aud[["source", "target"]].min(axis=1).astype(int)
        aud["v"] = aud[["source", "target"]].max(axis=1).astype(int)
        merged = final_keys[["root_pos", "u", "v"]].merge(
            aud[["root_pos", "u", "v", "edge_truth_gate_pass", "edge_truth_gate_reasons"]],
            on=["root_pos", "u", "v"],
            how="left",
        )
        failed = merged.loc[~merged["edge_truth_gate_pass"].fillna(False).astype(bool)]
        if len(failed):
            errors.append(f"{len(failed)} final edge(s) did not pass the Truth-First edge gate")

    if not bio_audit.empty and "is_forbidden_trajectory_edge" in bio_audit.columns:
        n_forbidden = int(bio_audit["is_forbidden_trajectory_edge"].astype(bool).sum())
        if n_forbidden:
            errors.append(f"{n_forbidden} forbidden biological trajectory edge(s) in final backbone")

    if not distinct.empty and "distinct_process_supported" in distinct.columns:
        claims = distinct.loc[distinct["distinct_process_supported"].astype(bool)].copy()
        if len(claims):
            bad = claims.loc[
                (pd.to_numeric(claims["root_k_truth_level"], errors="coerce").fillna(0) < 2)
                | (pd.to_numeric(claims["root_l_truth_level"], errors="coerce").fillna(0) < 2)
            ]
            if len(bad):
                errors.append("distinct-process claim exists without Level-2 support for both trees")

    if not gate.empty:
        n_level0 = int((pd.to_numeric(gate["truth_level"], errors="coerce").fillna(0).astype(int) == 0).sum())
        if n_level0:
            warnings.append(f"{n_level0} root(s) explicitly make no trajectory claim (Level 0); this is allowed by design")
        n_level2 = int((pd.to_numeric(gate["truth_level"], errors="coerce").fillna(0).astype(int) >= 2).sum())
        if n_level2 == 0:
            warnings.append("no root reached Level 2 process-supported status; do not make process-level biological claims")

    status = "PASS" if not errors else "FAIL"
    return {
        "status": status,
        "errors": errors,
        "warnings": warnings,
        "n_final_edges": int(len(final_edges)),
        "n_roots": int(len(gate)),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", required=True)
    args = parser.parse_args()
    outdir = Path(args.results_dir)
    report = validate(outdir)
    (outdir / "v7_4_truth_first_validation_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
