#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compare a new GSE245582 run with the confirmed v7.4.2 upstream regression reference.

This guard checks execution-path consistency, not biological truth. It is designed to
catch accidental use of a pre-aggregated metacell input, a different root table, or a
different preprocessing path before launching the remaining six datasets.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import pandas as pd
import numpy as np


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def audit_value(df: pd.DataFrame, metric: str) -> str:
    if df.empty or "metric" not in df.columns or "value" not in df.columns:
        return ""
    hit = df.loc[df["metric"].astype(str) == metric, "value"]
    return str(hit.iloc[0]) if len(hit) else ""


def unordered_edge_mask(df: pd.DataFrame, a: str, b: str) -> pd.Series:
    if df.empty or not {"source_name", "target_name"}.issubset(df.columns):
        return pd.Series(False, index=df.index)
    s = df["source_name"].astype(str)
    t = df["target_name"].astype(str)
    return ((s == a) & (t == b)) | ((s == b) & (t == a))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reference-dir", required=True)
    ap.add_argument("--new-dir", required=True)
    args = ap.parse_args()

    ref = Path(args.reference_dir)
    new = Path(args.new_dir)
    errors: list[str] = []

    ref_roots = read_csv(ref / "resolved_roots.csv")
    new_roots = read_csv(new / "resolved_roots.csv")

    key = "root_id" if "root_id" in ref_roots.columns and "root_id" in new_roots.columns else None
    if key is None:
        errors.append("resolved_roots.csv lacks root_id")
    else:
        r = ref_roots.set_index(key)
        n = new_roots.set_index(key)
        if set(r.index.astype(str)) != set(n.index.astype(str)):
            errors.append(f"root IDs differ: reference={list(r.index)} new={list(n.index)}")
        else:
            for rid in r.index:
                for col in ["resolved_metacell_id", "resolution_mode"]:
                    if col in r.columns and col in n.columns:
                        rv, nv = str(r.loc[rid, col]), str(n.loc[rid, col])
                        if rv != nv:
                            errors.append(f"{rid}: {col} changed: {rv} -> {nv}")
                if "projection_distance" in r.columns and "projection_distance" in n.columns:
                    rv = float(r.loc[rid, "projection_distance"])
                    nv = float(n.loc[rid, "projection_distance"])
                    if not np.isclose(rv, nv, rtol=1e-7, atol=1e-6, equal_nan=True):
                        errors.append(f"{rid}: projection_distance changed: {rv:.9g} -> {nv:.9g}")

    ref_build = read_csv(ref / "metacell_build_audit.csv")
    new_build = read_csv(new / "metacell_build_audit.csv")
    for metric in ["source_mode", "source_group_key", "n_raw_cells", "n_metacells"]:
        rv, nv = audit_value(ref_build, metric), audit_value(new_build, metric)
        if rv and nv and rv != nv:
            errors.append(f"metacell_build_audit {metric} changed: {rv} -> {nv}")

    # Confirm the two previously diagnosed low-quality edges remain rejected whenever
    # those exact metacell IDs are present in the new run.
    audit = read_csv(new / "edge_truth_gate_audit.csv")
    for a, b in [("MC0053", "MC0067"), ("MC0842", "MC0841")]:
        hit = audit.loc[unordered_edge_mask(audit, a, b)]
        if len(hit):
            passed = hit["edge_truth_gate_pass"].astype(str).str.lower().isin({"true", "1", "yes"})
            if passed.any():
                errors.append(f"known rejected edge was reintroduced: {a}<->{b}")

    if errors:
        print("[REGRESSION FAIL] GSE245582 execution path/output changed from confirmed v7.4.2 reference:")
        for e in errors:
            print(f"  - {e}")
        return 1

    print("[REGRESSION PASS] GSE245582 upstream metacell/root mapping matches v7.4.2 reference.")
    print("[REGRESSION PASS] No known rejected edge was reintroduced.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
