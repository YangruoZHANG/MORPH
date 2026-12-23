#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compare two complete v7.4.3.3 all-dataset runs for reproducibility.

The script is read-only. It does not rebuild trees or modify either run.
It compares:
  * run status and configuration;
  * cell-to-metacell assignments (exact agreement and ARI);
  * resolved root provenance;
  * final root/edge counts and canonical edge fingerprints;
  * Truth-First levels;
  * anchor-bridge rescue decisions.

Example (PowerShell, from the NicheForest project root):

python .\\algorithm\\compare_v7_4_3_3_replicates.py `
  --run-a .\\outputs\\tme_v7_4_3_3_anchor_bridge_all7 `
  --run-b .\\outputs\\tme_v7_4_3_3_anchor_bridge_all7_rep2 `
  --output-dir .\\outputs\\tme_v7_4_3_3_reproducibility_audit
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score


DEFAULT_DATASETS = (
    "GSE",
    "GSE193460",
    "GSE245582",
    "xenium_breast",
    "xenium_lung",
    "xenium_melanoma",
    "xenium_pancreatic",
)


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path, low_memory=False)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8-sig") as handle:
        return json.load(handle)


def bool_count(series: pd.Series) -> int:
    return int(series.astype(str).str.strip().str.lower().isin({"true", "1", "yes"}).sum())


def mapping_columns(df: pd.DataFrame) -> tuple[str, str]:
    lower = {str(c).strip().lower(): str(c) for c in df.columns}
    cell = next(
        (lower[x] for x in ("cell_name", "cell_id", "barcode", "obs_name", "cell") if x in lower),
        None,
    )
    meta = next(
        (lower[x] for x in ("metacell_id", "metacell", "metacell_name", "cluster_id") if x in lower),
        None,
    )
    if cell is None or meta is None:
        raise KeyError(f"Cannot identify cell/metacell columns: {list(df.columns)}")
    return cell, meta


def compare_mapping(a: pd.DataFrame, b: pd.DataFrame) -> dict[str, Any]:
    if a.empty or b.empty:
        return {
            "mapping_available": False,
            "same_cell_set": False,
            "mapping_matched_cells": 0,
            "mapping_exact_rate": np.nan,
            "mapping_ari": np.nan,
            "metacells_a": 0 if a.empty else np.nan,
            "metacells_b": 0 if b.empty else np.nan,
        }
    ac, am = mapping_columns(a)
    bc, bm = mapping_columns(b)
    aa = a[[ac, am]].copy()
    bb = b[[bc, bm]].copy()
    aa.columns = ["cell", "meta_a"]
    bb.columns = ["cell", "meta_b"]
    aa["cell"] = aa["cell"].astype(str)
    bb["cell"] = bb["cell"].astype(str)
    aa["meta_a"] = aa["meta_a"].astype(str)
    bb["meta_b"] = bb["meta_b"].astype(str)
    aa = aa.drop_duplicates("cell")
    bb = bb.drop_duplicates("cell")
    merged = aa.merge(bb, on="cell", how="inner")
    same_cell_set = len(merged) == len(aa) == len(bb)
    if merged.empty:
        exact = np.nan
        ari = np.nan
    else:
        exact = float((merged["meta_a"] == merged["meta_b"]).mean())
        ari = float(adjusted_rand_score(merged["meta_a"], merged["meta_b"]))
    return {
        "mapping_available": True,
        "same_cell_set": bool(same_cell_set),
        "mapping_matched_cells": int(len(merged)),
        "mapping_exact_rate": exact,
        "mapping_ari": ari,
        "metacells_a": int(aa["meta_a"].nunique()),
        "metacells_b": int(bb["meta_b"].nunique()),
    }


def canonical_edge_hash(df: pd.DataFrame) -> str:
    if df.empty:
        return hashlib.sha256(b"").hexdigest()
    required = [c for c in ("root_pos", "root_id", "source", "target") if c in df.columns]
    if not {"source", "target"}.issubset(required):
        return "SCHEMA_MISSING"
    frame = df[required].copy()
    for col in required:
        frame[col] = frame[col].astype(str)
    payload = frame.sort_values(required).to_csv(index=False, lineterminator="\n")
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def final_root_original_ids(ds_dir: Path, final_edges: pd.DataFrame) -> str:
    if final_edges.empty or "root_id" not in final_edges.columns:
        return ""
    selected = set(final_edges["root_id"].dropna().astype(str))
    resolved = read_csv(ds_dir / "resolved_roots.csv")
    if resolved.empty:
        return "|".join(sorted(selected))
    name_col = "resolved_obs_name" if "resolved_obs_name" in resolved.columns else "resolved_metacell_id"
    orig_col = "original_root_value" if "original_root_value" in resolved.columns else "root_id"
    mapped = resolved[resolved[name_col].astype(str).isin(selected)]
    vals = mapped[orig_col].dropna().astype(str).tolist()
    return "|".join(vals)


def bridge_original_ids(ds_dir: Path) -> str:
    audit = read_csv(ds_dir / "root_connectivity_audit.csv")
    if audit.empty or "bridge_edge_count" not in audit.columns:
        return ""
    rescued = audit[pd.to_numeric(audit["bridge_edge_count"], errors="coerce").fillna(0) > 0]
    if rescued.empty:
        return ""
    names = set(rescued["root_name"].dropna().astype(str))
    resolved = read_csv(ds_dir / "resolved_roots.csv")
    if resolved.empty:
        return "|".join(sorted(names))
    name_col = "resolved_obs_name" if "resolved_obs_name" in resolved.columns else "resolved_metacell_id"
    orig_col = "original_root_value" if "original_root_value" in resolved.columns else "root_id"
    mapped = resolved[resolved[name_col].astype(str).isin(names)]
    return "|".join(mapped[orig_col].dropna().astype(str).tolist())


def truth_signature(ds_dir: Path) -> str:
    frame = read_csv(ds_dir / "trajectory_truth_gate_by_root.csv")
    if frame.empty:
        return ""
    cols = [c for c in ("original_root_id", "root_name", "truth_level", "n_truth_gate_edges") if c in frame.columns]
    work = frame[cols].copy()
    for col in cols:
        work[col] = work[col].astype(str)
    return work.sort_values(cols).to_csv(index=False, lineterminator=";")


def config_signature(run_summary: dict[str, Any]) -> str:
    config = run_summary.get("config", {})
    return json.dumps(config, sort_keys=True, ensure_ascii=False, allow_nan=True)


def compare_dataset(dataset: str, run_a: Path, run_b: Path) -> dict[str, Any]:
    da = run_a / dataset
    db = run_b / dataset
    sa = read_json(da / "run_summary.json")
    sb = read_json(db / "run_summary.json")
    ea = read_csv(da / "final_selected_backbone_tree_edges.csv")
    eb = read_csv(db / "final_selected_backbone_tree_edges.csv")
    ma = read_csv(da / "cell_to_metacell_mapping.csv")
    mb = read_csv(db / "cell_to_metacell_mapping.csv")
    mapping = compare_mapping(ma, mb)

    qa = read_csv(run_a / "MASTER_TREE_QC.csv")
    qb = read_csv(run_b / "MASTER_TREE_QC.csv")
    qra = qa[qa["dataset"].astype(str) == dataset].iloc[0].to_dict() if not qa.empty and dataset in set(qa["dataset"].astype(str)) else {}
    qrb = qb[qb["dataset"].astype(str) == dataset].iloc[0].to_dict() if not qb.empty and dataset in set(qb["dataset"].astype(str)) else {}

    hash_a = canonical_edge_hash(ea)
    hash_b = canonical_edge_hash(eb)
    roots_a = int(ea["root_id"].nunique()) if not ea.empty and "root_id" in ea.columns else 0
    roots_b = int(eb["root_id"].nunique()) if not eb.empty and "root_id" in eb.columns else 0

    row: dict[str, Any] = {
        "dataset": dataset,
        "status_a": str(qra.get("status", "MISSING")),
        "status_b": str(qrb.get("status", "MISSING")),
        "same_status": str(qra.get("status", "MISSING")) == str(qrb.get("status", "MISSING")),
        "same_config": config_signature(sa) == config_signature(sb),
        "n_obs_a": sa.get("n_obs", np.nan),
        "n_obs_b": sb.get("n_obs", np.nan),
        "final_roots_a": roots_a,
        "final_roots_b": roots_b,
        "final_edges_a": int(len(ea)),
        "final_edges_b": int(len(eb)),
        "edge_hash_a": hash_a,
        "edge_hash_b": hash_b,
        "same_final_edge_hash": hash_a == hash_b,
        "selected_original_roots_a": final_root_original_ids(da, ea),
        "selected_original_roots_b": final_root_original_ids(db, eb),
        "same_selected_original_roots": final_root_original_ids(da, ea) == final_root_original_ids(db, eb),
        "bridge_original_roots_a": bridge_original_ids(da),
        "bridge_original_roots_b": bridge_original_ids(db),
        "same_bridge_decisions": bridge_original_ids(da) == bridge_original_ids(db),
        "same_truth_signature": truth_signature(da) == truth_signature(db),
    }
    row.update(mapping)

    exact_mapping = (
        bool(row["mapping_available"])
        and bool(row["same_cell_set"])
        and np.isfinite(row["mapping_exact_rate"])
        and float(row["mapping_exact_rate"]) >= 1.0 - 1e-12
        and np.isfinite(row["mapping_ari"])
        and float(row["mapping_ari"]) >= 1.0 - 1e-12
    )
    row["exact_metacell_reproduction"] = bool(exact_mapping)
    row["dataset_reproducibility_pass"] = bool(
        row["same_status"]
        and row["same_config"]
        and exact_mapping
        and row["same_final_edge_hash"]
        and row["same_selected_original_roots"]
        and row["same_bridge_decisions"]
        and row["same_truth_signature"]
    )
    return row


def fmt_num(value: Any, digits: int = 6) -> str:
    try:
        val = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not np.isfinite(val):
        return "NA"
    return f"{val:.{digits}f}"


def write_report(frame: pd.DataFrame, run_a: Path, run_b: Path, outdir: Path) -> None:
    passed = int(frame["dataset_reproducibility_pass"].sum())
    total = int(len(frame))
    overall = "PASS" if passed == total else "FAIL"
    lines = [
        "# v7.4.3.3 reproducibility comparison",
        "",
        f"- Run A: `{run_a}`",
        f"- Run B: `{run_b}`",
        f"- Overall: **{overall}** ({passed}/{total} datasets exact)",
        "",
        "## Dataset summary",
        "",
        "| Dataset | Metacell exact | ARI | Final edges A/B | Edge hash | Roots A/B | Bridge decisions | Result |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in frame.iterrows():
        lines.append(
            f"| {r['dataset']} | {bool(r['exact_metacell_reproduction'])} | "
            f"{fmt_num(r['mapping_ari'])} | {int(r['final_edges_a'])}/{int(r['final_edges_b'])} | "
            f"{bool(r['same_final_edge_hash'])} | {int(r['final_roots_a'])}/{int(r['final_roots_b'])} | "
            f"{bool(r['same_bridge_decisions'])} | "
            f"{'PASS' if bool(r['dataset_reproducibility_pass']) else 'FAIL'} |"
        )
    lines.extend([
        "",
        "## Decision rule",
        "",
        "A dataset passes only when the configuration, cell-to-metacell mapping, final edge fingerprint, "
        "selected original roots, Truth-First root summary, and bridge-rescue decisions are identical.",
        "",
        "If any dataset fails, do not freeze biological annotation from the new tree run. First determine "
        "whether the difference originates in metacell construction, root projection, candidate graph construction, "
        "or the Truth-First connectivity layer.",
    ])
    (outdir / "REPRODUCIBILITY_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-a", required=True, type=Path)
    parser.add_argument("--run-b", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--datasets", nargs="*", default=list(DEFAULT_DATASETS))
    args = parser.parse_args()

    run_a = args.run_a.resolve()
    run_b = args.run_b.resolve()
    outdir = args.output_dir.resolve()
    if not run_a.exists():
        raise FileNotFoundError(f"Run A does not exist: {run_a}")
    if not run_b.exists():
        raise FileNotFoundError(f"Run B does not exist: {run_b}")
    outdir.mkdir(parents=True, exist_ok=True)

    rows = [compare_dataset(ds, run_a, run_b) for ds in args.datasets]
    frame = pd.DataFrame(rows)
    frame.to_csv(outdir / "REPRODUCIBILITY_COMPARISON.csv", index=False)
    write_report(frame, run_a, run_b, outdir)

    passed = int(frame["dataset_reproducibility_pass"].sum())
    total = int(len(frame))
    print(frame[[
        "dataset",
        "exact_metacell_reproduction",
        "mapping_ari",
        "same_final_edge_hash",
        "same_bridge_decisions",
        "dataset_reproducibility_pass",
    ]].to_string(index=False))
    print(f"\nOverall: {'PASS' if passed == total else 'FAIL'} ({passed}/{total})")
    print(f"Report: {outdir / 'REPRODUCIBILITY_REPORT.md'}")
    if passed != total:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
