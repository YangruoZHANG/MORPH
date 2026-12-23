"""Compare isolated clean P6 Phase A rerun with its frozen source."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
ORIG = ROOT / "outputs/NicheForest_paper_frozen_candidate/P6_frozen_breast/phase_a"
RERUN = ROOT / "outputs/P6_freeze_audit_20261022/phase_a_clean_rerun"
OUT = ROOT / "outputs/P6_freeze_audit_20261022"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


files = [
    "T0_STATE_NODE_ASSIGNMENTS.csv",
    "T0_FINE_TRAJECTORY_EDGES.csv",
    "T0_STATE_BACKBONE_EDGES.csv",
    "P6_FROZEN_SOFT_MEMBERSHIP.csv",
    "C1_MULTIRESOLUTION_CANDIDATE_EDGES.csv",
]
hash_rows = [
    {"file": name, "original_sha256": sha(ORIG / name), "clean_rerun_sha256": sha(RERUN / name)}
    for name in files
]
for row in hash_rows:
    row["byte_identical"] = row["original_sha256"] == row["clean_rerun_sha256"]
pd.DataFrame(hash_rows).to_csv(OUT / "CLEAN_RERUN_HASH_COMPARISON.csv", index=False)

numeric_columns = {
    "D_expression", "D_spatial", "D_joint", "S_global", "d_global", "joint_distance_ecdf"
}
row_count = 0
categorical_mismatch_rows = 0
numeric_outside_1e_10_rows = 0
max_numeric_abs_difference = {col: 0.0 for col in numeric_columns}
left_iter = pd.read_csv(ORIG / files[-1], chunksize=50_000)
right_iter = pd.read_csv(RERUN / files[-1], chunksize=50_000)
for left, right in zip(left_iter, right_iter, strict=True):
    if list(left.columns) != list(right.columns) or len(left) != len(right):
        raise AssertionError("Candidate table shape/columns differ")
    row_count += len(left)
    mismatch = np.zeros(len(left), dtype=bool)
    numeric_drift = np.zeros(len(left), dtype=bool)
    for col in left:
        if col in numeric_columns:
            delta = np.abs(left[col].to_numpy(float) - right[col].to_numpy(float))
            max_numeric_abs_difference[col] = max(max_numeric_abs_difference[col], float(np.nanmax(delta)))
            numeric_drift |= ~np.isclose(left[col], right[col], atol=1e-10, rtol=0, equal_nan=True)
        else:
            mismatch |= ~left[col].fillna("__NA__").eq(right[col].fillna("__NA__")).to_numpy()
    categorical_mismatch_rows += int(mismatch.sum())
    numeric_outside_1e_10_rows += int(numeric_drift.sum())

summary = {
    "n_candidate_rows": row_count,
    "categorical_or_edge_identity_mismatch_rows": categorical_mismatch_rows,
    "numeric_difference_over_1e_10_rows": numeric_outside_1e_10_rows,
    "max_numeric_abs_difference": max_numeric_abs_difference,
    "selected_T0_nodes_edges_soft_membership_byte_identical": all(row["byte_identical"] for row in hash_rows[:4]),
    "candidate_table_byte_identical": hash_rows[-1]["byte_identical"],
}
(OUT / "CLEAN_RERUN_COMPARISON.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2))
