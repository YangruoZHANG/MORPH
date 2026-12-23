#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Aggregate v7.4.3.2 Truth-First outputs into explicit cross-dataset audit tables."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from typing import Iterable

import pandas as pd


REQUIRED_PER_DATASET = (
    "root_validity_audit.csv",
    "trajectory_truth_gate_by_root.csv",
    "edge_truth_gate_audit.csv",
    "final_selected_backbone_tree_edges.csv",
    "truth_first_validation_overview.csv",
)


def _read(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path) if path.exists() else pd.DataFrame()
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def _count_string(values: Iterable[object]) -> str:
    counts = Counter(str(v) for v in values if str(v) not in {"", "nan", "None"})
    return ";".join(f"{k}:{counts[k]}" for k in sorted(counts))


def _dataset_dirs(base: Path) -> list[Path]:
    return sorted(
        p for p in base.iterdir()
        if p.is_dir() and not p.name.startswith("_") and (p / "trajectory_truth_gate_by_root.csv").exists()
    )


def _first_numeric(df: pd.DataFrame, candidates: tuple[str, ...], default: float = 0.0) -> float:
    for col in candidates:
        if col in df.columns and len(df):
            value = pd.to_numeric(pd.Series([df.iloc[0][col]]), errors="coerce").iloc[0]
            if pd.notna(value):
                return float(value)
    return float(default)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-outdir", required=True)
    args = parser.parse_args()

    base = Path(args.base_outdir)
    if not base.exists():
        raise FileNotFoundError(base)

    dataset_dirs = _dataset_dirs(base)
    if not dataset_dirs:
        raise RuntimeError(f"No dataset result directories found under {base}")

    all_roots: list[pd.DataFrame] = []
    validated_trees: list[pd.DataFrame] = []
    unsupported_roots: list[pd.DataFrame] = []
    all_tree_labels: list[pd.DataFrame] = []
    dataset_rows: list[dict[str, object]] = []
    batch_rows: list[dict[str, object]] = []

    for ds_dir in dataset_dirs:
        dataset = ds_dir.name
        gate = _read(ds_dir / "trajectory_truth_gate_by_root.csv")
        root_validity = _read(ds_dir / "root_validity_audit.csv")
        final_edges = _read(ds_dir / "final_selected_backbone_tree_edges.csv")
        edge_audit = _read(ds_dir / "edge_truth_gate_audit.csv")
        overview = _read(ds_dir / "truth_first_validation_overview.csv")
        bio_overview = _read(ds_dir / "final_biological_validation_overview.csv")
        membership_summary = _read(ds_dir / "multi_root_membership_summary.csv")
        bio = _read(ds_dir / "final_biological_process_tree_summary.csv")

        missing = [name for name in REQUIRED_PER_DATASET if not (ds_dir / name).exists()]
        batch_rows.append({
            "dataset": dataset,
            "status": "PASS" if not missing else "FAIL",
            "missing_required_files": "|".join(missing),
            "truth_summary_exists": bool((ds_dir / "truth_first_validation_overview.csv").exists()),
            "biological_interpretation_exists": bool((ds_dir / "final_biological_process_tree_summary.csv").exists()),
        })

        if not gate.empty:
            g = gate.copy()
            if "dataset" in g.columns:
                g["dataset"] = dataset
            else:
                g.insert(0, "dataset", dataset)
            all_roots.append(g)

            levels = pd.to_numeric(gate.get("truth_level", pd.Series(0, index=gate.index)), errors="coerce").fillna(0).astype(int)
            unsupported = gate.loc[levels == 0].copy()
            if not unsupported.empty:
                unsupported.insert(0, "dataset", dataset)
                unsupported_roots.append(unsupported)
        else:
            levels = pd.Series(dtype=int)

        if not bio.empty:
            b = bio.copy()
            if "dataset" in b.columns:
                b["dataset"] = dataset
            else:
                b.insert(0, "dataset", dataset)
            all_tree_labels.append(b)
            bio_levels = pd.to_numeric(b.get("truth_level", pd.Series(float("nan"), index=b.index)), errors="coerce")
            validated = b.loc[bio_levels >= 1].copy()
            if not validated.empty:
                validated_trees.append(validated)

        rejected_readded = 0
        if not edge_audit.empty and "edge_truth_gate_pass" in edge_audit.columns:
            passed = edge_audit["edge_truth_gate_pass"].astype(str).str.lower().isin({"true", "1", "yes"})
            final_pairs = set()
            if not final_edges.empty and {"root_pos", "source", "target"}.issubset(final_edges.columns):
                final_pairs = set(
                    zip(
                        pd.to_numeric(final_edges["root_pos"], errors="coerce").fillna(-1).astype(int),
                        pd.to_numeric(final_edges["source"], errors="coerce").fillna(-1).astype(int),
                        pd.to_numeric(final_edges["target"], errors="coerce").fillna(-1).astype(int),
                    )
                )
            for row in edge_audit.loc[~passed].itertuples(index=False):
                key = (int(row.root_pos), int(row.source), int(row.target))
                if key in final_pairs:
                    rejected_readded += 1

        root_status_col = "root_truth_status" if "root_truth_status" in gate.columns else "trajectory_truth_status"
        dataset_rows.append({
            "dataset": dataset,
            "roots_with_status": int(len(gate)),
            "root_truth_status_counts": _count_string(gate[root_status_col]) if root_status_col in gate.columns else "",
            "truth_level_counts": _count_string([f"L{x}" for x in levels.tolist()]),
            "level0_roots": int((levels == 0).sum()) if len(levels) else 0,
            "level1_roots": int((levels == 1).sum()) if len(levels) else 0,
            "level2_roots": int((levels == 2).sum()) if len(levels) else 0,
            "level3_roots": int((levels == 3).sum()) if len(levels) else 0,
            "final_edges": int(len(final_edges)),
            "forbidden_final_edges": int(_first_numeric(bio_overview, ("forbidden_final_trajectory_edges", "forbidden_final_edges", "n_forbidden_final_edges"), 0)),
            "max_active_roots": int(
                pd.to_numeric(membership_summary.get("mean_active_roots", pd.Series(dtype=float)), errors="coerce").max()
                if not membership_summary.empty and "mean_active_roots" in membership_summary.columns
                else 0
            ),
            "rejected_edges_readded": int(rejected_readded),
            "all_required_outputs_exist": not missing,
            "truth_first_summary_exists": bool((ds_dir / "truth_first_validation_overview.csv").exists()),
        })

    def concat(parts: list[pd.DataFrame]) -> pd.DataFrame:
        return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()

    roots_df = concat(all_roots)
    datasets_df = pd.DataFrame(dataset_rows).sort_values("dataset").reset_index(drop=True)
    validated_df = concat(validated_trees)
    unsupported_df = concat(unsupported_roots)
    labels_df = concat(all_tree_labels)
    batch_df = pd.DataFrame(batch_rows).sort_values("dataset").reset_index(drop=True)

    roots_df.to_csv(base / "all_roots_truth_status.csv", index=False)
    datasets_df.to_csv(base / "all_datasets_truth_first_summary.csv", index=False)
    validated_df.to_csv(base / "all_validated_trees_biological_interpretation.csv", index=False)
    unsupported_df.to_csv(base / "all_unsupported_roots_explanation.csv", index=False)
    labels_df.to_csv(base / "all_tree_biological_labels.csv", index=False)
    batch_df.to_csv(base / "batch_run_summary.csv", index=False)
    datasets_df.to_csv(base / "v7_4_3_2_validation_summary.csv", index=False)

    print(f"Datasets: {len(datasets_df)}")
    print(f"Roots: {len(roots_df)}")
    print(f"Validated trees (Level >= 1): {len(validated_df)}")
    print(f"Unsupported roots (Level 0): {len(unsupported_df)}")
    print(f"Output: {base}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
