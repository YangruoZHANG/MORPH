#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Run a compact parameter sensitivity grid for the TME soft tree pipeline."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from summarize_tme_soft_tree_outputs import summarize_dataset


def combo_name(theta_a: float, beta: float) -> str:
    return f"thetaA_{theta_a:.2f}_beta_{int(beta) if float(beta).is_integer() else beta}"


def run_pipeline_combo(args, theta_a: float, beta: float, outdir: Path) -> None:
    cmd = [
        sys.executable,
        "algorithms/run_tme_soft_multiroot_tree_pipeline.py",
        "--run-defaults",
        "--roots-csv",
        args.roots_csv,
        "--dataset-col",
        args.dataset_col,
        "--root-col",
        args.root_col,
        "--outdir",
        str(outdir),
        "--k-neighbors",
        str(args.k_neighbors),
        "--theta-a",
        str(theta_a),
        "--beta-transition",
        str(beta),
        "--theta-entropy",
        str(args.theta_entropy),
        "--theta-margin",
        str(args.theta_margin),
        "--theta-secondary",
        str(args.theta_secondary),
    ]
    subprocess.run(cmd, check=True)


def summarize_combo(outdir: Path, theta_a: float, beta: float, theta_entropy: float, theta_margin: float) -> pd.DataFrame:
    rows = []
    for dataset_dir in sorted([p for p in outdir.iterdir() if p.is_dir()]):
        summary, _ = summarize_dataset(
            dataset_dir,
            theta_secondary=0.25,
            theta_entropy=theta_entropy,
            theta_margin=theta_margin,
        )
        rows.append(
            {
                "dataset": summary["dataset"],
                "theta_A": theta_a,
                "beta_transition": beta,
                "theta_entropy": theta_entropy,
                "theta_margin": theta_margin,
                "unique_shared_nodes_v1": summary["unique_shared_nodes_v1"],
                "unique_shared_nodes_v2": summary["unique_shared_nodes_v2"],
                "shared_loose_rate": summary["shared_loose_rate"],
                "shared_moderate_rate": summary["shared_moderate_rate"],
                "shared_strict_rate": summary["shared_strict_rate"],
                "unique_convergence_nodes": summary["unique_convergence_nodes"],
                "unique_collision_nodes": summary["unique_collision_nodes"],
                "median_entropy": summary["median_entropy"],
                "median_top1_top2_margin": summary["median_top1_top2_margin"],
                "assignment_too_diffuse": summary["assignment_too_diffuse"],
                "primary_root_collapse": summary["primary_root_collapse"],
                "tree_edge_events": summary["tree_edge_events"],
                "unique_tree_edges": summary["unique_tree_edges"],
                "cells_used": summary["cells_used"],
                "shared_v2_rate": summary["shared_v2_rate"],
                "collision_unique_rate": summary["collision_unique_rate"],
                "convergence_unique_rate": summary["convergence_unique_rate"],
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(outdir / "sensitivity_summary.csv", index=False)
    return df


def aggregate_trace_files(base: Path, all_df: pd.DataFrame, args) -> None:
    subset_rows = []
    root_rows = []
    config = {}
    for row in all_df[["theta_A", "beta_transition", "theta_entropy", "theta_margin"]].drop_duplicates().itertuples(index=False):
        theta_a = float(row.theta_A)
        beta = float(row.beta_transition)
        run_id = combo_name(theta_a, beta)
        run_dir = base / run_id
        config[run_id] = {
            "theta_A": theta_a,
            "beta_transition": beta,
            "theta_entropy": float(row.theta_entropy),
            "theta_margin": float(row.theta_margin),
            "theta_secondary": float(args.theta_secondary),
            "shared_rule": "loose=A_top2>0.25; moderate=A_top2>0.30 and entropy>0.85 and margin<0.15; strict=A_top2>0.32 and entropy>0.90 and margin<0.10",
            "cell_subset_strategy": "all input nodes retained; no count cap",
            "root_resolution_strategy": "obs_name, row_index, cluster label, then nearest x/y from root table",
        }
        for dataset_dir in sorted([p for p in run_dir.iterdir() if p.is_dir()]):
            dataset = dataset_dir.name
            subset_path = dataset_dir / "cell_subset_mapping.csv"
            if subset_path.exists():
                sub = pd.read_csv(subset_path)
                for r in sub.itertuples(index=False):
                    subset_rows.append(
                        {
                            "dataset": dataset,
                            "run_id": run_id,
                            "theta_A": theta_a,
                            "beta_transition": beta,
                            "theta_entropy": float(row.theta_entropy),
                            "theta_margin": float(row.theta_margin),
                            "theta_secondary": float(args.theta_secondary),
                            "original_node_id": int(r.original_index),
                            "subset_node_id": int(r.subset_index),
                            "original_node_name": str(r.obs_name),
                            "used_in_sensitivity": True,
                        }
                    )
            roots_path = dataset_dir / "resolved_roots.csv"
            if roots_path.exists():
                roots = pd.read_csv(roots_path)
                for pos, r in enumerate(roots.itertuples(index=False)):
                    root_original = getattr(r, "original_root_value", "")
                    root_subset = getattr(r, "subset_index", np.nan)
                    root_subset_name = getattr(r, "subset_obs_name", "")
                    root_rows.append(
                        {
                            "dataset": dataset,
                            "run_id": run_id,
                            "theta_A": theta_a,
                            "beta_transition": beta,
                            "root_pos": pos,
                            "root_original_id": root_original,
                            "root_resolved_index_full": getattr(r, "resolved_index", ""),
                            "root_resolved_name_full": getattr(r, "resolved_obs_name", ""),
                            "root_resolved_index_subset": root_subset,
                            "root_resolved_name_subset": root_subset_name,
                            "root_in_subset": pd.notna(root_subset),
                        }
                    )
    pd.DataFrame(subset_rows).to_csv(base / "sensitivity_cell_subset_mapping.csv", index=False)
    pd.DataFrame(root_rows).to_csv(base / "sensitivity_resolved_roots.csv", index=False)
    (base / "sensitivity_rule_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")


def add_stability_v2(all_df: pd.DataFrame, full_summary_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    full = pd.read_csv(full_summary_path) if full_summary_path.exists() else pd.DataFrame()
    rows = []
    for dataset, group in all_df.groupby("dataset"):
        shared_range = float(group["shared_moderate_rate"].max() - group["shared_moderate_rate"].min())
        collision_range = float(group["collision_unique_rate"].max() - group["collision_unique_rate"].min())
        convergence_range = float(group["convergence_unique_rate"].max() - group["convergence_unique_rate"].min())
        sens_mean = float(group["shared_moderate_rate"].mean())
        sens_min = float(group["shared_moderate_rate"].min())
        sens_max = float(group["shared_moderate_rate"].max())
        full_rate = np.nan
        if not full.empty and dataset in set(full["dataset"]):
            full_rate = float(full.loc[full["dataset"] == dataset, "shared_moderate_rate"].iloc[0])
        inconsistent = False
        if np.isfinite(full_rate):
            inconsistent = abs(full_rate - sens_mean) > 0.30 or (full_rate > 0.80 and sens_max < 0.20)
        if inconsistent:
            stability_v2 = "inconsistent_with_full_run"
        elif shared_range < 0.20 and collision_range < 0.20 and sens_mean < 0.20:
            stability_v2 = "stable_low_overlap"
        elif shared_range < 0.20 and collision_range < 0.20 and sens_mean >= 0.60:
            stability_v2 = "stable_high_overlap"
        else:
            stability_v2 = "unstable"
        note = (
            "Sensitivity mean differs from full run; standardize sampling/root mapping."
            if inconsistent
            else "Sensitivity and full run are not flagged as inconsistent."
        )
        rows.append(
            {
                "dataset": dataset,
                "full_shared_moderate_rate": full_rate,
                "sens_shared_moderate_mean": sens_mean,
                "sens_shared_moderate_min": sens_min,
                "sens_shared_moderate_max": sens_max,
                "shared_rate_range": shared_range,
                "collision_rate_range": collision_range,
                "convergence_rate_range": convergence_range,
                "parameter_stability_v1": str(group["parameter_stability"].iloc[0]) if "parameter_stability" in group else "",
                "parameter_stability_v2": stability_v2,
                "stability_note": note,
            }
        )
    dataset_summary = pd.DataFrame(rows)
    out = all_df.merge(dataset_summary[["dataset", "parameter_stability_v2"]], on="dataset", how="left")
    return out, dataset_summary


def add_stability(all_df: pd.DataFrame) -> pd.DataFrame:
    stable_rows = []
    for dataset, group in all_df.groupby("dataset"):
        shared_range = float(group["shared_v2_rate"].max() - group["shared_v2_rate"].min())
        collision_range = float(group["collision_unique_rate"].max() - group["collision_unique_rate"].min())
        convergence_range = float(group["convergence_unique_rate"].max() - group["convergence_unique_rate"].min())
        if shared_range < 0.20 and collision_range < 0.20:
            stability = "stable"
        elif shared_range < 0.40:
            stability = "moderate"
        else:
            stability = "unstable"
        stable_rows.append(
            {
                "dataset": dataset,
                "shared_rate_range": shared_range,
                "collision_rate_range": collision_range,
                "convergence_rate_range": convergence_range,
                "parameter_stability": stability,
            }
        )
    stable = pd.DataFrame(stable_rows)
    return all_df.merge(stable, on="dataset", how="left")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--roots-csv", default="outputs/final_roots_by_score/final_selected_roots_all_datasets.csv")
    parser.add_argument("--dataset-col", default="dataset")
    parser.add_argument("--root-col", default="root_id")
    parser.add_argument("--outdir", default="outputs/tme_soft_multiroot_tree_sensitivity")
    parser.add_argument("--theta-a-grid", default="0.25,0.35,0.45")
    parser.add_argument("--beta-grid", default="4,8,12")
    parser.add_argument("--theta-entropy", type=float, default=0.60)
    parser.add_argument("--theta-margin", type=float, default=0.20)
    parser.add_argument("--theta-secondary", type=float, default=0.25)
    parser.add_argument("--full-summary", default="outputs/tme_soft_multiroot_tree/final_diagnostic_summary_v2.csv")
    parser.add_argument("--k-neighbors", type=int, default=15)
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    base = Path(args.outdir)
    base.mkdir(parents=True, exist_ok=True)
    theta_values = [float(x) for x in args.theta_a_grid.split(",") if x.strip()]
    beta_values = [float(x) for x in args.beta_grid.split(",") if x.strip()]
    all_parts = []
    for theta_a in theta_values:
        for beta in beta_values:
            out = base / combo_name(theta_a, beta)
            if not args.skip_existing or not (out / "sensitivity_summary.csv").exists():
                run_pipeline_combo(args, theta_a, beta, out)
            df = summarize_combo(out, theta_a, beta, args.theta_entropy, args.theta_margin)
            all_parts.append(df)
    all_df = pd.concat(all_parts, ignore_index=True) if all_parts else pd.DataFrame()
    all_df = add_stability(all_df) if not all_df.empty else all_df
    all_df.to_csv(base / "all_sensitivity_summary.csv", index=False)
    if not all_df.empty:
        aggregate_trace_files(base, all_df, args)
        v2, dataset_summary = add_stability_v2(all_df, Path(args.full_summary))
        v2_cols = [
            "dataset",
            "theta_A",
            "beta_transition",
            "theta_entropy",
            "theta_margin",
            "shared_loose_rate",
            "shared_moderate_rate",
            "shared_strict_rate",
            "convergence_unique_rate",
            "collision_unique_rate",
            "median_entropy",
            "median_top1_top2_margin",
            "assignment_too_diffuse",
            "primary_root_collapse",
            "parameter_stability_v2",
        ]
        v2[[c for c in v2_cols if c in v2.columns]].to_csv(base / "all_sensitivity_summary_v2.csv", index=False)
        dataset_summary.to_csv(base / "sensitivity_dataset_summary_v2.csv", index=False)
    print(f"Wrote {base / 'all_sensitivity_summary.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
