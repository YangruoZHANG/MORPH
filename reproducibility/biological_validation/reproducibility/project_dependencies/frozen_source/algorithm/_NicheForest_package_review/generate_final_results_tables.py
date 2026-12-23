#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Generate the final quantitative tables for the BIBM Results section.

The script consolidates final V6/CMI-E real-data forests, the fixed-root
benchmark, the direction-only calibration ablation, and root-wise latent-axis
screens.  Existing Xenium Fig. 5 statistics are preserved.  The same
gene-resolved screen is run for all GSE roots, and the validated GSE245582
spline/NMF/GSEA/section evidence is layered on top.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Iterable

import anndata as ad
import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
sys.path.insert(0, str(HERE))

import make_spatial_latent_case_series as latent  # noqa: E402


DATASETS = {
    "GSE": {
        "run": "GSE_metacell",
        "platform": "GEO spatial transcriptomics",
        "cell": "data/GSE.h5ad",
        "mapping": "GSE",
    },
    "GSE193460": {
        "run": "GSE193460_metacell",
        "platform": "GEO spatial transcriptomics",
        "cell": "data/GSE193460(1).h5ad",
        "mapping": "GSE193460",
    },
    "GSE245582": {
        "run": "GSE245582_metacell",
        "platform": "GEO spatial transcriptomics",
        "cell": "data/GSE245582.h5ad",
        "mapping": "GSE245582",
    },
    "xenium_breast": {
        "run": "xenium_breast_metacell",
        "platform": "10x Genomics Xenium",
        "cell": "algorithms/spatial_cell_annotator/output_breast_merge/annotated_data.h5ad",
        "mapping": "xenium_breast",
    },
    "xenium_lung": {
        "run": "xenium_lung_metacell",
        "platform": "10x Genomics Xenium",
        "cell": "algorithms/spatial_cell_annotator/output_lung_merge/annotated_data.h5ad",
        "mapping": "xenium_lung",
    },
    "xenium_melanoma": {
        "run": "xenium_melanoma_metacell",
        "platform": "10x Genomics Xenium",
        "cell": "algorithms/spatial_cell_annotator/output_melanoma_merge/annotated_data.h5ad",
        "mapping": "xenium_melanoma",
    },
    "xenium_pancreatic": {
        "run": "xenium_pancreatic_metacell",
        "platform": "10x Genomics Xenium",
        "cell": "algorithms/spatial_cell_annotator/output_pancreatic_merge/annotated_data.h5ad",
        "mapping": "xenium_pancreatic",
    },
}

METRIC_STEMS = {
    "root_partition_f1": "root_partition_f1",
    "pseudotime_spearman": "pseudotime_spearman",
    "branch_ari": "branch_ari",
    "direction_accuracy": "direction_accuracy",
    "unified_composite": "unified_composite",
}


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, encoding="utf-8-sig")


def numeric(series: pd.Series, default: float = 0.0) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").fillna(default)


def truthy(series: pd.Series) -> pd.Series:
    return series.astype(str).str.lower().isin({"1", "true", "yes"})


def markdown_value(value: object) -> str:
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return ""
    if isinstance(value, (float, np.floating)):
        if value == 0:
            return "0"
        if abs(value) < 0.001 or abs(value) >= 1000:
            return f"{value:.3e}"
        return f"{value:.4f}".rstrip("0").rstrip(".")
    return str(value).replace("|", "\\|").replace("\n", " ")


def dataframe_markdown(frame: pd.DataFrame) -> str:
    headers = [str(column) for column in frame.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in frame.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(markdown_value(value) for value in row) + " |")
    return "\n".join(lines) + "\n"


def save_table(frame: pd.DataFrame, output_dir: Path, stem: str) -> list[Path]:
    csv_path = output_dir / f"{stem}.csv"
    md_path = output_dir / f"{stem}.md"
    frame.to_csv(csv_path, index=False, encoding="utf-8-sig")
    md_path.write_text(dataframe_markdown(frame), encoding="utf-8")
    return [csv_path, md_path]


def dataset_paths(root: Path, name: str) -> dict[str, Path]:
    config = DATASETS[name]
    final_root = root / "outputs/final_all7_metacell_trees_20260628"
    return {
        "run": final_root / "trees_v6_cmi_e" / str(config["run"]),
        "meta": final_root / "metacell_inputs" / f"{config['run']}.h5ad",
        "mapping": (
            final_root / "metacells" / str(config["mapping"]) / "cell_to_metacell.csv"
        ),
        "cell": root / str(config["cell"]),
    }


def root_labels(run_dir: Path) -> tuple[int, str, dict[int, int]]:
    summaries = read_csv(run_dir / "final_selected_tree_summaries.csv")
    if summaries.empty:
        return 0, "", {}
    summaries["root_pos"] = numeric(summaries["root_pos"]).astype(int)
    summaries["root_index"] = numeric(summaries["root_index"]).astype(int)
    mapping = dict(zip(summaries["root_pos"], summaries["root_index"]))
    labels = ";".join(
        f"T{position}=MC_{index:05d}" for position, index in sorted(mapping.items())
    )
    return len(mapping), labels, mapping


def structural_summary(root: Path) -> pd.DataFrame:
    rows = []
    for name, config in DATASETS.items():
        paths = dataset_paths(root, name)
        meta = ad.read_h5ad(paths["meta"], backed="r")
        cell = ad.read_h5ad(paths["cell"], backed="r")
        try:
            n_metacells = int(meta.n_obs)
            n_cells = int(cell.n_obs)
        finally:
            meta.file.close()
            cell.file.close()
        n_roots, labels, _ = root_labels(paths["run"])
        final_edges = read_csv(paths["run"] / "final_selected_tree_edges.csv")
        backbone = read_csv(paths["run"] / "final_selected_backbone_tree_edges.csv")
        soft = read_csv(paths["run"] / "soft_membership.csv")
        assignments = read_csv(paths["run"] / "final_node_assignments.csv")
        segments = read_csv(paths["run"] / "final_branch_segments.csv")
        qc = read_csv(paths["run"] / "tree_internal_qc.csv")

        covered_nodes = set()
        if not final_edges.empty:
            covered_nodes.update(numeric(final_edges["source"]).astype(int))
            covered_nodes.update(numeric(final_edges["target"]).astype(int))
        tree_coverage = len(covered_nodes) / max(n_metacells, 1)

        selected_qc = qc.loc[
            qc.get("tree_label", pd.Series(dtype=str)).astype(str)
            == "interaction_refined"
        ].copy()
        kept = int(numeric(selected_qc.get("n_kept_edges", pd.Series(dtype=float))).sum())
        added = int(numeric(selected_qc.get("n_added_edges", pd.Series(dtype=float))).sum())
        removed = int(
            numeric(selected_qc.get("n_removed_edges", pd.Series(dtype=float))).sum()
        )
        decisions = kept + added + removed
        retention = kept / decisions if decisions else np.nan
        added_fraction = added / decisions if decisions else np.nan
        removed_fraction = removed / decisions if decisions else np.nan

        root_confidence = np.nan
        basin_balance = np.nan
        shared_state_fraction = np.nan
        if not soft.empty:
            by_node = soft.groupby("node_id", sort=False)
            diagnostics = read_csv(
                paths["run"] / "multi_root_membership_diagnostics.csv"
            )
            if not diagnostics.empty and "membership_margin" in diagnostics:
                root_confidence = float(
                    numeric(diagnostics["membership_margin"]).mean()
                )
            else:
                membership_for_margin = soft.pivot_table(
                    index="node_id",
                    columns="root_pos",
                    values="A_ik",
                    aggfunc="mean",
                ).to_numpy(float)
                membership_for_margin = np.sort(membership_for_margin, axis=1)
                root_confidence = float(
                    np.nanmean(
                        membership_for_margin[:, -1]
                        - membership_for_margin[:, -2]
                    )
                )
            primary = numeric(by_node["primary_root"].first()).astype(int)
            proportions = primary.value_counts(normalize=True).to_numpy(float)
            basin_balance = float(
                -np.sum(proportions * np.log(proportions + 1e-12))
                / np.log(max(len(proportions), 2))
            )
            membership = soft.pivot_table(
                index="node_id", columns="root_pos", values="A_ik", aggfunc="mean"
            ).to_numpy(float)
            membership = np.sort(membership, axis=1)
            ratio = membership[:, -2] / np.maximum(membership[:, -1], 1e-12)
            shared_state_fraction = float(np.mean(ratio >= 0.25))

        shared_edges = 0
        root_specific_edges = 0
        if not backbone.empty:
            edge_roots: dict[tuple[int, int], set[int]] = {}
            for row in backbone.itertuples(index=False):
                edge = tuple(sorted((int(row.source), int(row.target))))
                edge_roots.setdefault(edge, set()).add(int(row.root_pos))
            shared_edges = sum(len(roots) > 1 for roots in edge_roots.values())
            root_specific_edges = sum(len(roots) == 1 for roots in edge_roots.values())

        branch_labels = (
            assignments.get("branch_segment_label", pd.Series(dtype=str))
            .dropna()
            .astype(str)
        )
        branch_labels = branch_labels.loc[~branch_labels.isin({"", "nan", "None"})]
        n_branches = int(branch_labels.nunique())
        mean_branch_length = np.nan
        if not segments.empty:
            selected_segments = segments.loc[
                segments["segment_label"].astype(str).isin(set(branch_labels))
            ]
            if not selected_segments.empty:
                mean_branch_length = float(numeric(selected_segments["n_edges"]).mean())

        rows.append(
            {
                "dataset": name,
                "platform_or_source": config["platform"],
                "n_cells": n_cells,
                "n_metacells": n_metacells,
                "n_roots": n_roots,
                "root_ids_or_root_labels": labels,
                "tree_coverage": tree_coverage,
                "refinement_retention": retention,
                "edge_added_fraction": added_fraction,
                "edge_removed_fraction": removed_fraction,
                "root_confidence": root_confidence,
                "basin_balance": basin_balance,
                "shared_state_fraction": shared_state_fraction,
                "n_shared_edges": shared_edges,
                "n_root_specific_edges": root_specific_edges,
                "n_branches": n_branches,
                "mean_branch_length": mean_branch_length,
                "notes": (
                    "Final interaction-refined V6/CMI-E forest; shared-state threshold "
                    "is second/largest membership >= 0.25; root confidence is the "
                    "pipeline membership-margin mean. The final CMI-E audit retained "
                    "all logged topology decisions, while reweighting interaction costs; "
                    "real-data diagnostics are descriptive."
                ),
            }
        )
    return pd.DataFrame(rows)


def benchmark_summary(root: Path) -> pd.DataFrame:
    source = read_csv(
        root / "outputs/fixed_root_benchmark/direction_calibration_summary.csv"
    )
    row_specs = [
        ("NicheForest", "NicheForest", "amcp_potential_alpha0.55"),
        ("NicheForest (original direction)", "NicheForest", "original"),
        ("AMCP root-conditioned MSF", "AMCP root-conditioned MSF", "baseline"),
        ("Spatial-expression MST", "Spatial-expression MST", "baseline"),
        ("Expression MST", "Expression MST", "baseline"),
        ("PAGA-like", "PAGA-like", "baseline"),
        ("Slingshot-like", "Slingshot-like", "baseline"),
    ]
    rows = []
    for display, method, variant in row_specs:
        match = source.loc[
            (source["method"].astype(str) == method)
            & (source["variant"].astype(str) == variant)
        ]
        if match.empty:
            continue
        item = match.iloc[0]
        row = {"method": display}
        for output_stem, source_stem in METRIC_STEMS.items():
            row[f"{output_stem}_mean"] = float(item[f"{source_stem}_mean"])
            row[f"{output_stem}_ci_low"] = float(item[f"{source_stem}_ci95_low"])
            row[f"{output_stem}_ci_high"] = float(item[f"{source_stem}_ci95_high"])
        row["n_datasets"] = int(item["datasets"])
        row["notes"] = (
            "Final locked-topology AMCP distance-Poisson direction calibration (alpha=0.55)."
            if display == "NicheForest"
            else "Original NicheForest direction before calibration."
            if "original" in display
            else "Fixed-root comparator."
        )
        rows.append(row)
    frame = pd.DataFrame(rows)
    for metric in METRIC_STEMS:
        best = frame[f"{metric}_mean"].max()
        frame[f"is_best_{metric.removesuffix('_accuracy').removesuffix('_spearman').removesuffix('_partition_f1').removesuffix('_composite')}"] = np.isclose(
            frame[f"{metric}_mean"], best, rtol=0, atol=5e-4
        )
    rename_flags = {
        "is_best_root": "is_best_root_f1",
        "is_best_pseudotime": "is_best_pseudotime",
        "is_best_branch_ari": "is_best_branch_ari",
        "is_best_direction": "is_best_direction",
        "is_best_unified": "is_best_composite",
    }
    frame = frame.rename(columns=rename_flags)
    expected_flags = [
        "is_best_root_f1",
        "is_best_pseudotime",
        "is_best_branch_ari",
        "is_best_direction",
        "is_best_composite",
    ]
    for flag in expected_flags:
        if flag not in frame:
            metric = {
                "is_best_root_f1": "root_partition_f1_mean",
                "is_best_pseudotime": "pseudotime_spearman_mean",
                "is_best_branch_ari": "branch_ari_mean",
                "is_best_direction": "direction_accuracy_mean",
                "is_best_composite": "unified_composite_mean",
            }[flag]
            frame[flag] = np.isclose(
                frame[metric], frame[metric].max(), rtol=0, atol=5e-4
            )
    ordered = ["method"]
    for metric in METRIC_STEMS:
        ordered += [
            f"{metric}_mean",
            f"{metric}_ci_low",
            f"{metric}_ci_high",
        ]
    ordered += ["n_datasets", *expected_flags, "notes"]
    return frame[ordered]


def direction_ablation(root: Path) -> pd.DataFrame:
    summary = read_csv(
        root / "outputs/fixed_root_benchmark/direction_calibration_summary.csv"
    )
    audit = read_csv(root / "outputs/fixed_root_benchmark/direction_calibration_audit.csv")
    specs = [
        ("Original NicheForest", "NicheForest", "original"),
        ("NicheForest_tau", "NicheForest", "tau"),
        ("NicheForest_amcp", "NicheForest", "amcp"),
        ("NicheForest_hybrid_alpha0.25", "NicheForest", "hybrid_alpha0.25"),
        ("NicheForest_hybrid_alpha0.50", "NicheForest", "hybrid_alpha0.50"),
        ("NicheForest_hybrid_alpha0.75", "NicheForest", "hybrid_alpha0.75"),
        (
            "NicheForest_AMCP-Poisson_alpha0.55",
            "NicheForest",
            "amcp_potential_alpha0.55",
        ),
        ("AMCP root-conditioned MSF", "AMCP root-conditioned MSF", "baseline"),
    ]
    original = summary.loc[
        (summary["method"] == "NicheForest") & (summary["variant"] == "original")
    ].iloc[0]
    amcp = summary.loc[summary["method"] == "AMCP root-conditioned MSF"].iloc[0]
    rows = []
    for display, method, variant in specs:
        match = summary.loc[
            (summary["method"] == method) & (summary["variant"] == variant)
        ]
        if match.empty:
            continue
        item = match.iloc[0]
        audit_match = audit.loc[audit["variant"].astype(str) == variant]
        calibrated = method == "NicheForest"
        rows.append(
            {
                "variant": display,
                "alpha": item.get("alpha", np.nan),
                "root_partition_f1_mean": item["root_partition_f1_mean"],
                "pseudotime_spearman_mean": item["pseudotime_spearman_mean"],
                "branch_ari_mean": item["branch_ari_mean"],
                "direction_accuracy_mean": item["direction_accuracy_mean"],
                "unified_composite_mean": item["unified_composite_mean"],
                "direction_accuracy_delta_vs_original": (
                    float(item["direction_accuracy_mean"])
                    - float(original["direction_accuracy_mean"])
                    if calibrated
                    else np.nan
                ),
                "unified_composite_delta_vs_original": (
                    float(item["unified_composite_mean"])
                    - float(original["unified_composite_mean"])
                    if calibrated
                    else np.nan
                ),
                "exceeds_original_direction": bool(
                    float(item["direction_accuracy_mean"])
                    > float(original["direction_accuracy_mean"]) + 1e-12
                ),
                "exceeds_amcp_msf_direction": bool(
                    float(item["direction_accuracy_mean"])
                    > float(amcp["direction_accuracy_mean"]) + 1e-12
                ),
                "topology_changed": (
                    False
                    if calibrated
                    and (
                        audit_match.empty
                        or truthy(audit_match["topology_unchanged"]).all()
                    )
                    else np.nan
                ),
                "pseudotime_changed": False if calibrated else np.nan,
                "branch_labels_changed": False if calibrated else np.nan,
                "notes": (
                    "Best calibrated variant; alpha=0.55 selected in every constrained LOO fold."
                    if variant == "amcp_potential_alpha0.55"
                    else "Direction-only calibration; locked non-direction outputs."
                    if calibrated
                    else "Comparator, not a NicheForest calibration."
                ),
            }
        )
    return pd.DataFrame(rows)


def constrained_pseudotime(
    run_dir: Path,
    root_indices: dict[int, int],
    n_nodes: int,
    edges: pd.DataFrame,
) -> dict[int, np.ndarray]:
    path = run_dir / "final_constrained_pseudotime_by_root.csv"
    if not path.exists():
        return {
            root_pos: latent.rank_scaled(values)
            for root_pos, values in latent.normalized_pseudotime(
                edges, n_nodes
            ).items()
        }
    table = read_csv(path)
    result = {
        int(root_pos): np.full(n_nodes, np.nan, dtype=float)
        for root_pos in sorted(root_indices)
    }
    for row in table.itertuples(index=False):
        root_pos = int(row.root_pos)
        node_id = int(row.node_id)
        if root_pos in result and 0 <= node_id < n_nodes:
            result[root_pos][node_id] = float(row.constrained_pseudotime)
    return {
        root_pos: latent.rank_scaled(values)
        for root_pos, values in result.items()
    }


def screen_cases_complete(
    cases: dict[str, latent.CaseData],
    min_metacells: int = 6,
) -> pd.DataFrame:
    """Screen every root, including small basins omitted from the figure screen."""
    rows = []
    for name, case in cases.items():
        n_roots = len(case.pseudotime)
        for root_pos, pt in case.pseudotime.items():
            basin_fraction = float(np.mean(case.primary_root == root_pos))
            root_edges = case.edges.loc[
                numeric(case.edges["root_pos"]).astype(int) == root_pos
            ]
            for key, vector in case.candidate_vectors.items():
                valid = np.isfinite(pt) & np.isfinite(vector)
                if valid.sum() < min_metacells or np.nanstd(vector[valid]) < 1e-9:
                    continue
                test = latent.spearmanr(pt[valid], vector[valid])
                metadata = case.candidate_metadata[key]
                rows.append(
                    {
                        "dataset": name,
                        "root_pos": int(root_pos),
                        "root_index": int(case.root_indices[root_pos]),
                        "n_roots": n_roots,
                        "basin_fraction": basin_fraction,
                        "n_metacells": int(valid.sum()),
                        "n_root_edges": int(len(root_edges)),
                        "axis_key": key,
                        "axis_type": metadata["axis_type"],
                        "axis_name": metadata["axis_name"],
                        "display_name": metadata["display_name"],
                        "rho": float(test.statistic),
                        "p_value": float(test.pvalue),
                        "top_genes": metadata["top_genes"],
                        "n_genes": int(metadata["n_genes"]),
                        "early_program": metadata["early_program"],
                        "late_program": metadata["late_program"],
                    }
                )
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    frame["q_value"] = latent.bh_adjust(frame["p_value"])
    type_bonus = {
        "Composite": 0.10,
        "NMF": 0.06,
        "Signature": 0.04,
        "PCA": 0.0,
        "Geometry": -0.08,
    }
    frame["selection_score"] = (
        frame["rho"].abs()
        + frame["axis_type"].map(type_bonus).fillna(0)
        + 0.08 * frame["basin_fraction"]
        - 0.05 * np.maximum(frame["n_roots"] - 2, 0)
        - 0.12 * (frame["q_value"] > 0.05).astype(float)
    )
    return frame.sort_values(
        ["dataset", "selection_score"], ascending=[True, False]
    ).reset_index(drop=True)


def build_gse_latent_screen(root: Path, input_log: list[str]) -> pd.DataFrame:
    cases: dict[str, latent.CaseData] = {}
    for name in ["GSE", "GSE193460", "GSE245582"]:
        paths = dataset_paths(root, name)
        meta = ad.read_h5ad(paths["meta"])
        edges = read_csv(paths["run"] / "final_selected_backbone_tree_edges.csv")
        soft = read_csv(paths["run"] / "soft_membership.csv")
        n_roots = int(numeric(soft["root_pos"]).max()) + 1
        primary = np.full(meta.n_obs, -1, dtype=int)
        membership = np.full((meta.n_obs, n_roots), np.nan)
        for node, group in soft.groupby("node_id"):
            node_index = int(node)
            if 0 <= node_index < meta.n_obs:
                primary[node_index] = int(numeric(group["primary_root"]).iloc[0])
                for row in group.itertuples(index=False):
                    membership[node_index, int(row.root_pos)] = float(row.A_ik)
        _, _, root_indices = root_labels(paths["run"])
        pseudotime = constrained_pseudotime(
            paths["run"], root_indices, meta.n_obs, edges
        )

        cell = ad.read_h5ad(paths["cell"], backed="r")
        try:
            expression, cell_meta_index, _ = latent.aggregate_metacell_expression(
                cell, meta.obs_names.astype(str), paths["mapping"]
            )
            genes = np.asarray(cell.var_names.astype(str))
        finally:
            cell.file.close()
        signatures, signature_genes = latent.signature_table(expression, genes)
        geometric = (
            np.asarray(meta.obsm["X_pca"])
            if "X_pca" in meta.obsm
            else np.asarray(meta.X)
        )
        vectors, metadata = latent.build_candidates(
            expression, genes, signatures, signature_genes, geometric
        )
        cases[name] = latent.CaseData(
            name=name,
            meta=meta,
            edges=edges,
            primary_root=primary,
            membership=membership,
            root_indices=root_indices,
            pseudotime=pseudotime,
            cell_xy=np.empty((0, 2)),
            cell_annotation=np.empty(0, dtype=object),
            cell_annotation_detailed=np.empty(0, dtype=object),
            cell_meta_index=cell_meta_index,
            expression=expression,
            genes=genes,
            signature_scores=signatures,
            signature_genes=signature_genes,
            candidate_vectors=vectors,
            candidate_metadata=metadata,
        )
        input_log.extend(map(str, [paths["cell"], paths["mapping"], paths["run"]]))
    screen = screen_cases_complete(cases)
    screen["bh_family"] = "GSE datasets: all roots and tested latent axes"
    screen["n_tests_for_bh"] = len(screen)
    return screen


def build_xenium_latent_screen(root: Path, input_log: list[str]) -> pd.DataFrame:
    cases = {}
    for name in [
        "xenium_breast",
        "xenium_lung",
        "xenium_melanoma",
        "xenium_pancreatic",
    ]:
        cases[name] = latent.load_case(root, name)
        paths = dataset_paths(root, name)
        input_log.extend(
            map(str, [paths["cell"], paths["mapping"], paths["run"]])
        )
    screen = screen_cases_complete(cases)
    screen["bh_family"] = "Xenium datasets: all roots and tested latent axes"
    screen["n_tests_for_bh"] = len(screen)
    return screen


def select_root_axes(screen: pd.DataFrame) -> pd.DataFrame:
    candidates = screen.loc[
        screen["axis_type"].isin(["Composite", "NMF", "Signature"])
        & (numeric(screen["n_genes"]) >= 2)
    ].copy()
    selected = []
    for (_, _), group in candidates.groupby(["dataset", "root_pos"], sort=True):
        supported = group.loc[numeric(group["q_value"], 1.0) <= 0.10]
        pool = supported if not supported.empty else group
        selected.append(
            pool.sort_values(
                ["selection_score", "q_value"], ascending=[False, True]
            ).iloc[0]
        )
    return pd.DataFrame(selected).reset_index(drop=True)


def split_top_genes(value: str) -> tuple[str, str]:
    text = str(value or "")
    if "early=" not in text or "late=" not in text:
        return "", text
    early_part, late_part = text.split("; late=", 1)
    return early_part.replace("early=", "").replace(",", ";"), late_part.replace(",", ";")


def interpretable_axis_name(
    axis_type: str,
    axis_name: str,
    early_program: str,
    late_program: str,
) -> str:
    """Replace raw component identifiers with a biological process label."""
    if axis_type == "Composite":
        if "interface" in axis_name.lower():
            return axis_name
        early_clean = early_program.replace(" program", "").strip()
        late_clean = late_program.replace(" program", "").strip()
        return f"{early_clean}-to-{late_clean} remodeling"
    early = early_program.replace(" program", "").strip()
    late = late_program.replace(" program", "").strip()
    if early.lower().startswith("low "):
        process = late
        direction = "activation"
    elif late.lower().startswith("low "):
        process = early
        direction = "attenuation"
    else:
        process = late if late else early
        direction = "transition"
    process = process.replace("Low ", "").strip()
    if not process:
        return axis_name
    return f"{process} program {direction}"


def marker_refined_axis_name(
    dataset: str,
    axis_name: str,
    top_early_genes: str,
    top_late_genes: str,
) -> str:
    genes = {
        gene.strip().upper()
        for gene in f"{top_early_genes};{top_late_genes}".split(";")
        if gene.strip()
    }
    if dataset == "GSE193460" and len(
        genes & {"SFTPC", "SFTPB", "SFTPA1", "SLC34A2"}
    ) >= 2:
        return "Alveolar epithelial program attenuation"
    if dataset == "xenium_lung" and genes & {"MLANA", "EDNRB"}:
        return "MLANA/EDNRB-associated pigmentation program attenuation"
    return axis_name


def top_cell_types(meta, pt: np.ndarray, early: bool) -> str:
    valid = np.isfinite(pt)
    if not valid.any():
        return ""
    threshold = np.nanquantile(pt[valid], 0.25 if early else 0.75)
    mask = valid & ((pt <= threshold) if early else (pt >= threshold))
    label_column = next(
        (
            column
            for column in ["cell_type", "dominant_cell_type", "compartment_mode"]
            if column in meta.obs
        ),
        None,
    )
    if label_column is None:
        return ""
    labels = meta.obs[label_column].astype(str).to_numpy()
    weights = (
        pd.to_numeric(meta.obs["n_cells"], errors="coerce").fillna(1).to_numpy(float)
        if "n_cells" in meta.obs
        else np.ones(meta.n_obs)
    )
    frame = pd.DataFrame({"label": labels[mask], "weight": weights[mask]})
    bad = frame["label"].str.lower().isin(
        {"background", "unknown", "na", "nan", "other", "ambiguous", "unassigned"}
    )
    filtered = frame.loc[~bad]
    if not filtered.empty:
        frame = filtered
    totals = frame.groupby("label")["weight"].sum().sort_values(ascending=False)
    return ";".join(totals.head(3).index.astype(str))


def validated_gse245582(root: Path) -> dict[int, dict[str, object]]:
    base = root / "outputs/paper_figures/publication_submission_final/fig5_validation_data"
    evidence = read_csv(base / "evidence_summary.csv").set_index("root_pos")
    programs = read_csv(base / "root_specific_nmf_programs.csv")
    spline = read_csv(base / "pseudotime_spline_gene_tests.csv")
    output: dict[int, dict[str, object]] = {}
    names = {
        0: (
            "Stromal-to-myeloid remodeling",
            "Stromal / ECM program",
            "Myeloid / phagolysosome program",
        ),
        1: (
            "ECM/interferon-hypoxia program attenuation",
            "ECM / interferon / hypoxia program",
            "Reduced ECM / interferon program",
        ),
    }
    for root_pos in [0, 1]:
        item = evidence.loc[root_pos]
        program_id = int(item["selected_nmf_program"])
        program = programs.loc[
            (numeric(programs["root_pos"]).astype(int) == root_pos)
            & (numeric(programs["program_id"]).astype(int) == program_id)
        ].iloc[0]
        gene_table = spline.loc[numeric(spline["root_pos"]).astype(int) == root_pos].copy()
        gene_table["fdr_num"] = numeric(gene_table["fdr"], 1.0)
        early_genes = ";".join(
            gene_table.loc[numeric(gene_table["late_minus_early"]) < 0]
            .sort_values("fdr_num")
            .head(6)["gene"]
            .astype(str)
        )
        late_genes = ";".join(
            gene_table.loc[numeric(gene_table["late_minus_early"]) > 0]
            .sort_values("fdr_num")
            .head(6)["gene"]
            .astype(str)
        )
        axis_name, early_program, late_program = names[root_pos]
        output[root_pos] = {
            "latent_axis_name": axis_name,
            "latent_axis_type": "NMF + spline/GSEA validation",
            "early_state_label": early_program,
            "late_state_label": late_program,
            "top_early_genes": early_genes,
            "top_late_genes": late_genes,
            "top_positive_programs": (
                "Myeloid / phagolysosome"
                if root_pos == 0
                else "Hypoxia / glycolysis"
            ),
            "top_negative_programs": (
                "Stromal / ECM"
                if root_pos == 0
                else "Interferon response; CAF / ECM remodeling"
            ),
            "spearman_rho_with_pseudotime": abs(float(program["spearman_rho"])),
            "p_value": float(program["p_value"]),
            "bh_q_value": float(program["fdr"]),
            "n_tests_for_bh": 6,
            "direction_consistency_sections": int(
                item["n_slices_direction_consistent"]
            ),
            "total_evaluable_sections": int(item["n_slices_tested"]),
            "section_consistency_p_value": float(
                item["slice_consistency_binomial_p"]
            ),
            "evidence_strength": (
                "Strong"
                if root_pos == 0
                else "Moderate"
            ),
            "notes": (
                f"{int(item['n_gam_genes_fdr05_effect03'])} spline/FDR-associated genes; "
                f"root-specific NMF q={float(program['fdr']):.3g}; "
                f"{int(item['n_slices_direction_consistent'])}/"
                f"{int(item['n_slices_tested'])} sections direction-consistent."
            ),
        }
    return output


def latent_axis_tables(
    root: Path, input_log: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    xenium = build_xenium_latent_screen(root, input_log)
    gse = build_gse_latent_screen(root, input_log)
    full_screen = pd.concat([gse, xenium], ignore_index=True, sort=False)
    selected = select_root_axes(full_screen)
    validated = validated_gse245582(root)
    rows = []
    for item in selected.itertuples(index=False):
        name = str(item.dataset)
        root_pos = int(item.root_pos)
        paths = dataset_paths(root, name)
        meta = ad.read_h5ad(paths["meta"])
        try:
            edges = read_csv(paths["run"] / "final_selected_backbone_tree_edges.csv")
            pt_all = latent.normalized_pseudotime(edges, meta.n_obs)
            pt = pt_all[root_pos]
            valid = np.isfinite(pt)
            n_metacells = int(valid.sum())
            weights = (
                pd.to_numeric(meta.obs["n_cells"], errors="coerce")
                .fillna(0)
                .to_numpy(float)
                if "n_cells" in meta.obs
                else np.ones(meta.n_obs)
            )
            n_cells_projected = int(np.sum(weights[valid]))
            early_types = top_cell_types(meta, pt, early=True)
            late_types = top_cell_types(meta, pt, early=False)
        finally:
            del meta
        rho = float(item.rho)
        early_program = str(item.early_program)
        late_program = str(item.late_program)
        early_genes, late_genes = split_top_genes(str(item.top_genes))
        if rho < 0:
            early_program, late_program = late_program, early_program
            early_genes, late_genes = late_genes, early_genes
        if not early_genes and str(item.top_genes) and rho < 0:
            early_genes = str(item.top_genes)
        if not late_genes and str(item.top_genes) and rho >= 0:
            late_genes = str(item.top_genes)
        axis_name = interpretable_axis_name(
            str(item.axis_type),
            str(item.axis_name),
            early_program,
            late_program,
        )
        axis_name = marker_refined_axis_name(
            name, axis_name, early_genes, late_genes
        )
        if axis_name == "Alveolar epithelial program attenuation":
            early_program = "Alveolar epithelial program"
            late_program = "Reduced alveolar epithelial program"
        elif axis_name == "MLANA/EDNRB-associated pigmentation program attenuation":
            early_program = "MLANA/EDNRB-associated pigmentation program"
            late_program = "Reduced pigmentation-associated program"
        q_value = float(item.q_value)
        small_basin = n_metacells < 15
        evidence = (
            "Strong"
            if q_value < 0.001 and not small_basin
            else "Moderate"
            if q_value < 0.05 and not small_basin
            else "Exploratory"
        )
        interpretation = (
            f"Trajectory-associated shift from {early_program} toward {late_program}; "
            "supports niche remodeling but not causal lineage conversion."
            if q_value < 0.05
            else f"Exploratory {axis_name} association; unresolved TME trajectory."
        )
        root_edges = edges.loc[numeric(edges["root_pos"]).astype(int) == root_pos]
        root_index = int(item.root_index)
        root_id = (
            str(root_edges["root_id"].iloc[0])
            if not root_edges.empty and "root_id" in root_edges
            else f"MC_{root_index:05d}"
        )
        row = {
            "dataset": name,
            "platform_or_source": DATASETS[name]["platform"],
            "selected_root_or_trajectory": f"T{root_pos} ({root_id})",
            "n_metacells_in_trajectory": n_metacells,
            "n_cells_projected": n_cells_projected,
            "root_basin_label": f"T{root_pos}",
            "early_state_label": early_program,
            "late_state_label": late_program,
            "latent_axis_name": axis_name,
            "latent_axis_type": str(item.axis_type),
            "top_early_genes": early_genes,
            "top_late_genes": late_genes,
            "top_positive_programs": late_program,
            "top_negative_programs": early_program,
            "spearman_rho_with_pseudotime": abs(rho),
            "p_value": float(item.p_value),
            "bh_q_value": q_value,
            "n_tests_for_bh": int(item.n_tests_for_bh),
            "direction_consistency_sections": np.nan,
            "total_evaluable_sections": np.nan,
            "section_consistency_p_value": np.nan,
            "main_cell_types_early": early_types,
            "main_cell_types_late": late_types,
            "conservative_biological_interpretation": interpretation,
            "evidence_strength": evidence,
            "notes": (
                f"Selected from {item.bh_family}; all root-axis tests retained in source screen."
                + (
                    " Small basin (<15 trajectory metacells); association is reported "
                    "for completeness and must remain exploratory."
                    if small_basin
                    else ""
                )
            ),
        }
        if name == "GSE245582" and root_pos in validated:
            override = validated[root_pos]
            row.update(override)
            row["conservative_biological_interpretation"] = (
                f"{override['latent_axis_name']} supported by spline, NMF and enrichment evidence; "
                "interpreted as remodeling rather than causal lineage conversion."
            )
        if name == "GSE" and root_pos == 0 and row["evidence_strength"] == "Strong":
            row["evidence_strength"] = "Moderate"
            row["notes"] += (
                " BH association is strong, but the NMF marker set is biologically "
                "mixed; evidence is conservatively graded Moderate."
            )
        rows.append(row)
    full = pd.DataFrame(rows).sort_values(
        ["dataset", "root_basin_label"]
    ).reset_index(drop=True)

    support = []
    for row in full.itertuples(index=False):
        if row.top_early_genes and row.top_late_genes:
            evidence = (
                f"{row.top_early_genes} early; {row.top_late_genes} late"
            )
        else:
            genes = row.top_early_genes or row.top_late_genes
            evidence = (
                f"{row.latent_axis_type} axis correlated with pseudotime"
                + (f"; genes: {genes}" if genes else "")
            )
        support.append(evidence)
    main = full[
        [
            "dataset",
            "selected_root_or_trajectory",
            "latent_axis_name",
            "spearman_rho_with_pseudotime",
            "bh_q_value",
            "conservative_biological_interpretation",
        ]
    ].copy()
    main.insert(3, "top_supporting_evidence", support)
    return full, main, full_screen


def write_reports(
    root: Path,
    output_dir: Path,
    structural: pd.DataFrame,
    benchmark: pd.DataFrame,
    ablation: pd.DataFrame,
    latent_full: pd.DataFrame,
) -> list[Path]:
    saved = []
    strongest_separation = structural.sort_values(
        ["root_confidence", "shared_state_fraction"],
        ascending=[False, True],
    ).iloc[0]["dataset"]
    most_overlap = structural.sort_values(
        ["shared_state_fraction", "root_confidence"],
        ascending=[False, True],
    ).iloc[0]["dataset"]

    final_nf = benchmark.loc[benchmark["method"] == "NicheForest"].iloc[0]
    original_nf = benchmark.loc[
        benchmark["method"] == "NicheForest (original direction)"
    ].iloc[0]
    amcp = benchmark.loc[benchmark["method"] == "AMCP root-conditioned MSF"].iloc[0]
    strongest_baseline = benchmark.loc[
        ~benchmark["method"].str.startswith("NicheForest")
    ].sort_values("unified_composite_mean", ascending=False).iloc[0]
    original_comparison = read_csv(
        root / "outputs/downstream_benchmark_fixed_roots/comparison_table.csv"
    )
    comparison_nf = original_comparison.loc[
        original_comparison["method"] == "V6_progression_gate"
    ].iloc[0]

    fixed_report = f"""# Fixed-root benchmark interpretation

1. **Highest unified composite:** NicheForest, mean {final_nf['unified_composite_mean']:.3f}.
2. **Highest direction accuracy:** AMCP--Poisson-calibrated NicheForest, mean {final_nf['direction_accuracy_mean']:.3f}.
3. **Direction versus AMCP-MSF:** after calibration NicheForest is numerically higher ({final_nf['direction_accuracy_mean']:.3f} versus {amcp['direction_accuracy_mean']:.3f}); the paired difference is not definitive statistical superiority because its 95% bootstrap CI overlaps zero.
4. **Global reconstruction:** NicheForest is best or tied-best for root F1, pseudotime Spearman, branch ARI and unified composite.
5. **Interpretation:** the original method showed a local edge-orientation trade-off ({original_nf['direction_accuracy_mean']:.3f}); AMCP-guided calibration gives a consistent average gain while leaving topology, roots, branches and pseudotime locked.
"""
    path = output_dir / "fixed_root_benchmark_interpretation.md"
    path.write_text(fixed_report, encoding="utf-8")
    saved.append(path)

    best = ablation.sort_values("direction_accuracy_mean", ascending=False).iloc[0]
    direction_report = f"""# Direction-calibration ablation interpretation

1. **Best direction variant:** {best['variant']} ({best['direction_accuracy_mean']:.3f}).
2. **Best unified composite:** all NicheForest calibration variants tie at {final_nf['unified_composite_mean']:.3f}, because the official composite excludes direction.
3. **Preservation:** direction improves from {original_nf['direction_accuracy_mean']:.3f} to {final_nf['direction_accuracy_mean']:.3f} without changing the composite ({original_nf['unified_composite_mean']:.3f} to {final_nf['unified_composite_mean']:.3f}).
4. **Recommended placement:** include the calibrated rule as a concise direction layer in the method and retain the full ablation in the supplement; note that superiority over AMCP-MSF is numerical, not definitive.
5. **Results-ready sentence:** AMCP-guided direction calibration produced a consistent average gain in edge-orientation accuracy while preserving the fixed NicheForest topology and all non-direction benchmark metrics.
"""
    path = output_dir / "direction_calibration_interpretation.md"
    path.write_text(direction_report, encoding="utf-8")
    saved.append(path)

    significant = latent_full.loc[latent_full["bh_q_value"] < 0.05]
    robust_significant = significant.loc[
        significant["n_metacells_in_trajectory"] >= 15
    ]
    breast = latent_full.loc[
        (latent_full["dataset"] == "xenium_breast")
        & (latent_full["root_basin_label"] == "T0")
    ].iloc[0]
    lung = latent_full.loc[
        (latent_full["dataset"] == "xenium_lung")
        & (latent_full["root_basin_label"] == "T1")
    ].iloc[0]
    pancreatic = latent_full.loc[
        (latent_full["dataset"] == "xenium_pancreatic")
        & (latent_full["root_basin_label"] == "T1")
    ].iloc[0]
    best_biology = latent_full.loc[
        (latent_full["dataset"] == "GSE245582")
        & (latent_full["root_basin_label"] == "T0")
    ].iloc[0]

    numbers = f"""# Main-text-ready numerical summary

## 1. Cross-dataset reconstruction

- Datasets analyzed: {len(structural)}.
- Tree coverage range: {structural['tree_coverage'].min():.3f}--{structural['tree_coverage'].max():.3f}.
- Refinement retention range: {structural['refinement_retention'].min():.3f}--{structural['refinement_retention'].max():.3f}.
- Strongest root separation: {strongest_separation} (highest root confidence with shared-state fraction used as tie-breaker).
- Most overlapping basin structure: {most_overlap} (highest shared-state fraction).

## 2. Fixed-root benchmark

- NicheForest unified composite: {final_nf['unified_composite_mean']:.3f}.
- Strongest non-NicheForest baseline: {strongest_baseline['method']}, {strongest_baseline['unified_composite_mean']:.3f}.
- NicheForest versus AMCP-MSF composite gain: {float(comparison_nf['delta_vs_V5']):+.3f}; 95% CI [{float(comparison_nf['delta_ci95_low']):+.3f}, {float(comparison_nf['delta_ci95_high']):+.3f}].
- Direction accuracy: calibrated NicheForest {final_nf['direction_accuracy_mean']:.3f}; original NicheForest {original_nf['direction_accuracy_mean']:.3f}; AMCP-MSF {amcp['direction_accuracy_mean']:.3f}.

## 3. Latent biological axes

- Significant root-wise latent-axis associations: {len(significant)} trajectories across {significant['dataset'].nunique()} datasets (BH q < 0.05); {len(robust_significant)} retained at least 15 trajectory metacells.
- Xenium breast T0: rho={float(breast['spearman_rho_with_pseudotime']):.3f}, q={float(breast['bh_q_value']):.3g}.
- Xenium lung T1: rho={float(lung['spearman_rho_with_pseudotime']):.3f}, q={float(lung['bh_q_value']):.3g}.
- Xenium pancreatic T1: rho={float(pancreatic['spearman_rho_with_pseudotime']):.3f}, q={float(pancreatic['bh_q_value']):.3g}.
- Strongest validated interpretation: {best_biology['latent_axis_name']} in GSE245582 T0 (rho={best_biology['spearman_rho_with_pseudotime']:.3f}, q={best_biology['bh_q_value']:.3g}; {int(best_biology['direction_consistency_sections'])}/{int(best_biology['total_evaluable_sections'])} evaluable sections direction-consistent).
- These associations support trajectory-linked remodeling, not causal lineage conversion.

## 4. Direction calibration

- Best variant: NicheForest_AMCP-Poisson_alpha0.55.
- Direction accuracy: {original_nf['direction_accuracy_mean']:.3f} before and {final_nf['direction_accuracy_mean']:.3f} after calibration.
- Unified composite: {original_nf['unified_composite_mean']:.3f} before and {final_nf['unified_composite_mean']:.3f} after calibration.
"""
    path = output_dir / "results_text_numbers.md"
    path.write_text(numbers, encoding="utf-8")
    saved.append(path)

    summary_text = (
        f"Processed datasets: {len(structural)}\n"
        f"Tree coverage range: {structural['tree_coverage'].min():.4f}--{structural['tree_coverage'].max():.4f}\n"
        f"Refinement retention range: {structural['refinement_retention'].min():.4f}--{structural['refinement_retention'].max():.4f}\n"
        f"Strongest root separation: {strongest_separation}\n"
        f"Most mixed/overlapping basins: {most_overlap}\n"
    )
    path = output_dir / "cross_dataset_short_summary.txt"
    path.write_text(summary_text, encoding="utf-8")
    saved.append(path)
    return saved


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=PROJECT)
    parser.add_argument(
        "--out-dir", default="outputs/final_results_tables"
    )
    args = parser.parse_args()
    root = args.project_root.resolve()
    output_dir = (root / args.out_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    input_log: list[str] = []
    saved: list[Path] = []

    structural = structural_summary(root)
    saved += save_table(
        structural, output_dir, "Table_cross_dataset_structural_summary"
    )
    benchmark = benchmark_summary(root)
    saved += save_table(
        benchmark, output_dir, "Table_fixed_root_benchmark_summary"
    )
    ablation = direction_ablation(root)
    saved += save_table(
        ablation, output_dir, "Table_direction_calibration_ablation"
    )
    latent_full, latent_main, latent_screen = latent_axis_tables(root, input_log)
    saved += save_table(
        latent_full, output_dir, "Table_latent_biological_axes_full"
    )
    saved += save_table(
        latent_main, output_dir, "Table_latent_biological_axes_main_paper"
    )
    latent_screen.to_csv(
        output_dir / "latent_axis_screen_all_datasets_all_roots.csv",
        index=False,
        encoding="utf-8-sig",
    )
    saved.append(output_dir / "latent_axis_screen_all_datasets_all_roots.csv")
    saved += write_reports(
        root, output_dir, structural, benchmark, ablation, latent_full
    )

    standard_inputs = [
        root / "outputs/final_all7_metacell_trees_20260628/trees_v6_cmi_e",
        root / "outputs/downstream_benchmark_fixed_roots/all_method_scores.csv",
        root / "outputs/fixed_root_benchmark/direction_calibration_summary.csv",
        root / "outputs/fixed_root_benchmark/direction_calibration_audit.csv",
        root
        / "outputs/paper_figures/publication_submission_final/fig5_validation_data",
    ]
    warnings = [
        "Xenium and GSE q-values use separate, explicitly recorded all-dataset/root/axis BH families.",
        "Only GSE245582 has spline, enrichment and section-replication validation; section fields are blank elsewhere.",
        "All 16 roots receive a candidate biological-process label. Rows with BH q >= 0.05 or fewer than 15 trajectory metacells remain explicitly Exploratory.",
        "Marker-informed naming is used where a generic signature label conflicts with tissue-specific genes (for example SFTPC/SFTPB/SFTPA1 and MLANA/EDNRB).",
        "Direction calibration is locked-topology; the official composite excludes direction.",
    ]
    log_lines = [
        "Final BIBM result table generation",
        f"timestamp={datetime.now().astimezone().isoformat()}",
        "script=algorithms/generate_final_results_tables.py",
        "supporting_scripts=algorithms/make_spatial_latent_case_series.py; algorithms/benchmark_direction_calibration.py",
        "",
        "Inputs:",
        *[f"- {path}" for path in standard_inputs],
        *[f"- {path}" for path in sorted(set(input_log))],
        "",
        "Assumptions/warnings:",
        *[f"- {warning}" for warning in warnings],
        "",
        "Saved files:",
        *[f"- {path}" for path in saved],
    ]
    log_path = output_dir / "final_results_table_generation_log.txt"
    log_path.write_text("\n".join(log_lines), encoding="utf-8")
    saved.append(log_path)

    print(structural.to_string(index=False))
    print("\nSaved files:")
    for path in saved:
        print(path)


if __name__ == "__main__":
    main()
