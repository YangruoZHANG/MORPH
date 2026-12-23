#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Aggregate v7.4 Truth-First outputs across dataset subdirectories."""
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd

FILES = [
    "truth_first_validation_overview.csv",
    "trajectory_truth_gate_by_root.csv",
    "process_distinctness_matrix.csv",
    "root_validity_audit.csv",
]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-outdir", required=True)
    args = parser.parse_args()
    base = Path(args.base_outdir)
    for filename in FILES:
        parts = []
        for path in sorted(base.glob(f"*/{filename}")):
            try:
                df = pd.read_csv(path)
            except pd.errors.EmptyDataError:
                continue
            if len(df):
                if "dataset" not in df.columns:
                    df.insert(0, "dataset", path.parent.name)
                parts.append(df)
        out = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
        out.to_csv(base / f"all_datasets_{filename}", index=False)
        print(f"{filename}: {len(out)} row(s)")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
