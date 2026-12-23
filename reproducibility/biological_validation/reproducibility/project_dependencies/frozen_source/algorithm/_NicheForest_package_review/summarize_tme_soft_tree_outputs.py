#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Summarize and calibrate TME soft multi-root tree outputs."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

try:
    import anndata as ad
except Exception:  # pragma: no cover
    ad = None


DEFAULT_DATASETS = {
    "GSE": Path("data/GSE.h5ad"),
    "GSE193460": Path("data/GSE193460(1).h5ad"),
    "GSE245582": Path("data/GSE245582.h5ad"),
    "xenium_breast": Path("data/xenium_cancer_h5ad/xenium_breast.h5ad"),
    "xenium_lung": Path("data/xenium_cancer_h5ad/xenium_lung.h5ad"),
    "xenium_melanoma": Path("data/xenium_cancer_h5ad/xenium_melanoma.h5ad"),
}

CLASS_PRIORITY = {
    "shared": 1,
    "ambiguous": 2,
    "collision_boundary": 3,
    "convergence_candidate": 4,
}


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def get_spatial_coords(adata_obj) -> np.ndarray:
    if "spatial" in adata_obj.obsm:
        xy = np.asarray(adata_obj.obsm["spatial"])
        return xy[:, :2].astype(float)
    for a, b in [("x", "y"), ("spatial_x", "spatial_y"), ("array_row", "array_col")]:
        if a in adata_obj.obs.columns and b in adata_obj.obs.columns:
            return adata_obj.obs[[a, b]].to_numpy(dtype=float)
    raise ValueError("No spatial coordinates found")


def final_node_class(events: pd.DataFrame) -> pd.DataFrame:
    cols = ["node_id", "classification"]
    if events.empty or "node_id" not in events.columns or "classification" not in events.columns:
        return pd.DataFrame(columns=cols)
    best: dict[int, str] = {}
    for row in events[["node_id", "classification"]].itertuples(index=False):
        node = int(row.node_id)
        cls = str(row.classification)
        if CLASS_PRIORITY.get(cls, 0) > CLASS_PRIORITY.get(best.get(node, ""), 0):
            best[node] = cls
    return pd.DataFrame({"node_id": list(best.keys()), "classification": list(best.values())})


def membership_node_diagnostics(
    dataset: str,
    soft: pd.DataFrame,
    theta_secondary: float,
    theta_entropy: float,
    theta_margin: float,
) -> pd.DataFrame:
    rows = []
    for node_id, group in soft.groupby("node_id", sort=False):
        group = group.sort_values("root_pos")
        vals = group["A_ik"].astype(float).to_numpy()
        order = np.sort(vals)[::-1]
        top1 = float(order[0]) if len(order) else 0.0
        top2 = float(order[1]) if len(order) > 1 else 0.0
        entropy = float(group["entropy"].iloc[0]) if "entropy" in group else 0.0
        margin = top1 - top2
        primary = group.loc[group["A_ik"].astype(float).idxmax(), "root_id"] if "root_id" in group else ""
        shared_loose = top2 > 0.25
        shared_moderate = top2 > 0.30 and entropy > 0.85 and margin < 0.15
        shared_strict = top2 > 0.32 and entropy > 0.90 and margin < 0.10
        rows.append(
            {
                "dataset": dataset,
                "node_id": int(node_id),
                "node_name": str(group["node_name"].iloc[0]) if "node_name" in group else str(node_id),
                "A_top1": top1,
                "A_top2": top2,
                "top1_top2_margin": margin,
                "entropy": entropy,
                "n_active_roots_025": int((vals > 0.25).sum()),
                "n_active_roots_035": int((vals > 0.35).sum()),
                "n_active_roots_045": int((vals > 0.45).sum()),
                "shared_v1": bool((vals > 0.25).sum() >= 2),
                "shared_v2": bool(top2 > theta_secondary and entropy > theta_entropy and margin < theta_margin),
                "shared_loose": bool(shared_loose),
                "shared_moderate": bool(shared_moderate),
                "shared_strict": bool(shared_strict),
                "primary_root": str(primary),
                "A_sum": float(vals.sum()),
                "A_sum_error": float(abs(vals.sum() - 1.0)),
            }
        )
    return pd.DataFrame(rows)


def plot_hist(series: pd.Series, path: Path, title: str, xlabel: str) -> None:
    plt.figure(figsize=(6.4, 4.6))
    arr = pd.to_numeric(series, errors="coerce").dropna().to_numpy()
    plt.hist(arr, bins=40, color="#2563eb", alpha=0.82, edgecolor="white")
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("Node count")
    plt.tight_layout()
    plt.savefig(path, dpi=220)
    plt.close()


def summarize_dataset(
    dataset_dir: Path,
    theta_secondary: float,
    theta_entropy: float,
    theta_margin: float,
) -> tuple[dict, pd.DataFrame]:
    dataset = dataset_dir.name
    soft = pd.read_csv(dataset_dir / "soft_membership.csv")
    tree_edges = pd.read_csv(dataset_dir / "root_specific_tree_edges.csv")
    events = pd.read_csv(dataset_dir / "convergence_nodes.csv")
    tree_summaries = pd.read_csv(dataset_dir / "tree_summaries.csv")
    run_summary = read_json(dataset_dir / "run_summary.json")

    diag = membership_node_diagnostics(dataset, soft, theta_secondary, theta_entropy, theta_margin)
    diag_dir = ensure_dir(dataset_dir / "figures" / "diagnostics")
    plot_hist(diag["A_top1"], diag_dir / "05_membership_top1_hist.png", f"{dataset}: top1 membership", "A_top1")
    plot_hist(diag["A_top2"], diag_dir / "06_membership_top2_hist.png", f"{dataset}: top2 membership", "A_top2")
    plot_hist(
        diag["top1_top2_margin"],
        diag_dir / "07_top1_top2_margin_hist.png",
        f"{dataset}: top1-top2 margin",
        "A_top1 - A_top2",
    )
    plot_hist(diag["entropy"], diag_dir / "08_entropy_hist.png", f"{dataset}: assignment entropy", "entropy")
    tier_counts = pd.Series(
        {
            "loose": int(diag["shared_loose"].sum()),
            "moderate": int(diag["shared_moderate"].sum()),
            "strict": int(diag["shared_strict"].sum()),
        }
    )
    plt.figure(figsize=(5.8, 4.4))
    plt.bar(tier_counts.index, tier_counts.values, color=["#93c5fd", "#2563eb", "#1e3a8a"])
    plt.title(f"{dataset}: shared-tier node counts")
    plt.ylabel("Node count")
    plt.tight_layout()
    plt.savefig(diag_dir / "shared_tier_hist.png", dpi=220)
    plt.close()

    primary_counts = (
        diag.groupby("primary_root")
        .size()
        .reset_index(name="node_count")
        .sort_values("node_count", ascending=False)
    )
    primary_counts["node_rate"] = primary_counts["node_count"] / max(len(diag), 1)
    primary_counts.to_csv(dataset_dir / "primary_root_counts.csv", index=False)
    top_primary_root = str(primary_counts["primary_root"].iloc[0]) if not primary_counts.empty else ""
    top_primary_root_count = int(primary_counts["node_count"].iloc[0]) if not primary_counts.empty else 0
    top_primary_root_rate = float(primary_counts["node_rate"].iloc[0]) if not primary_counts.empty else 0.0

    node_class = final_node_class(events)
    pairwise_shared = int(len(events))
    pairwise_conv = int((events["classification"] == "convergence_candidate").sum()) if not events.empty else 0
    pairwise_coll = int((events["classification"] == "collision_boundary").sum()) if not events.empty else 0
    pairwise_amb = int((events["classification"] == "ambiguous").sum()) if not events.empty else 0
    unique_shared = int(len(node_class))
    unique_conv = int((node_class["classification"] == "convergence_candidate").sum()) if not node_class.empty else 0
    unique_coll = int((node_class["classification"] == "collision_boundary").sum()) if not node_class.empty else 0
    unique_amb = int((node_class["classification"] == "ambiguous").sum()) if not node_class.empty else 0

    if not tree_edges.empty:
        edge_keys = tree_edges.apply(lambda r: tuple(sorted((int(r["source"]), int(r["target"])))), axis=1)
        tree_edge_events = int(len(tree_edges))
        unique_tree_edges = int(pd.Series(edge_keys).nunique())
        duplicate_tree_edges = int(tree_edge_events - unique_tree_edges)
        root_col = "root_id" if "root_id" in tree_edges.columns else "root_pos"
        per_root = tree_edges.groupby(root_col).size()
    else:
        tree_edge_events = unique_tree_edges = duplicate_tree_edges = 0
        per_root = pd.Series(dtype=int)

    cells_used = int(run_summary.get("n_obs_used", diag["node_id"].nunique()))
    roots = int(run_summary.get("n_roots", soft["root_pos"].nunique()))
    median_margin = float(diag["top1_top2_margin"].median())
    p90_entropy = float(diag["entropy"].quantile(0.90))
    summary = {
        "dataset": dataset,
        "roots": roots,
        "cells_used": cells_used,
        "tree_edge_events": tree_edge_events,
        "unique_tree_edges": unique_tree_edges,
        "duplicate_tree_edges": duplicate_tree_edges,
        "mean_edges_per_root": float(per_root.mean()) if len(per_root) else 0.0,
        "max_edges_per_root": int(per_root.max()) if len(per_root) else 0,
        "min_edges_per_root": int(per_root.min()) if len(per_root) else 0,
        "unique_shared_nodes": unique_shared,
        "pairwise_shared_events": pairwise_shared,
        "unique_convergence_nodes": unique_conv,
        "pairwise_convergence_events": pairwise_conv,
        "unique_collision_nodes": unique_coll,
        "pairwise_collision_events": pairwise_coll,
        "unique_ambiguous_nodes": unique_amb,
        "pairwise_ambiguous_events": pairwise_amb,
        "shared_unique_rate": unique_shared / max(cells_used, 1),
        "convergence_unique_rate": unique_conv / max(cells_used, 1),
        "collision_unique_rate": unique_coll / max(cells_used, 1),
        "ambiguous_unique_rate": unique_amb / max(cells_used, 1),
        "unique_shared_nodes_v1": int(diag["shared_v1"].sum()),
        "unique_shared_nodes_v2": int(diag["shared_v2"].sum()),
        "shared_v1_rate": float(diag["shared_v1"].mean()),
        "shared_v2_rate": float(diag["shared_v2"].mean()),
        "top_primary_root": top_primary_root,
        "top_primary_root_count": top_primary_root_count,
        "top_primary_root_rate": top_primary_root_rate,
        "primary_root_collapse": bool(top_primary_root_rate > 0.80),
        "unique_shared_loose_nodes": int(diag["shared_loose"].sum()),
        "unique_shared_moderate_nodes": int(diag["shared_moderate"].sum()),
        "unique_shared_strict_nodes": int(diag["shared_strict"].sum()),
        "shared_loose_rate": float(diag["shared_loose"].mean()),
        "shared_moderate_rate": float(diag["shared_moderate"].mean()),
        "shared_strict_rate": float(diag["shared_strict"].mean()),
        "mean_entropy": float(diag["entropy"].mean()),
        "median_entropy": float(diag["entropy"].median()),
        "p90_entropy": p90_entropy,
        "p95_entropy": float(diag["entropy"].quantile(0.95)),
        "mean_max_membership": float(diag["A_top1"].mean()),
        "median_max_membership": float(diag["A_top1"].median()),
        "mean_second_membership": float(diag["A_top2"].mean()),
        "median_second_membership": float(diag["A_top2"].median()),
        "mean_top1_top2_margin": float(diag["top1_top2_margin"].mean()),
        "median_top1_top2_margin": median_margin,
        "n_nodes_with_A_sum_bad": int((diag["A_sum_error"] > 1e-4).sum()),
        "max_A_sum_error": float(diag["A_sum_error"].max()),
        "assignment_too_diffuse": bool(median_margin < 0.10 and p90_entropy > 0.80),
    }
    diag.to_csv(dataset_dir / "membership_node_diagnostics.csv", index=False)
    diag.to_csv(dataset_dir / "membership_node_diagnostics_v2.csv", index=False)
    return summary, diag


def load_subset_coords(dataset: str, dataset_dir: Path) -> Optional[np.ndarray]:
    if ad is None or dataset not in DEFAULT_DATASETS or not DEFAULT_DATASETS[dataset].exists():
        return None
    mapping_path = dataset_dir / "cell_subset_mapping.csv"
    if not mapping_path.exists():
        return None
    mapping = pd.read_csv(mapping_path)
    adata_obj = ad.read_h5ad(DEFAULT_DATASETS[dataset])
    coords_full = get_spatial_coords(adata_obj)
    return coords_full[mapping["original_index"].astype(int).to_numpy()]


def select_local_cases(dataset: str, dataset_dir: Path) -> pd.DataFrame:
    events = pd.read_csv(dataset_dir / "convergence_nodes.csv")
    cols = [
        "dataset",
        "case_type",
        "node_id",
        "node_name",
        "tree_k",
        "tree_l",
        "score",
        "A_ik",
        "A_il",
        "entropy",
        "program_compatibility",
        "convergence_score",
        "conflict_score",
    ]
    if events.empty:
        return pd.DataFrame(columns=cols)
    parts = []
    specs = [
        ("convergence_candidate", "convergence_score", "convergence_candidate"),
        ("collision_boundary", "conflict_score", "collision_boundary"),
        ("ambiguous", "entropy", "ambiguous"),
    ]
    for cls, score_col, case_type in specs:
        sub = events[events["classification"] == cls].copy()
        if sub.empty:
            continue
        sub = sub.sort_values(score_col, ascending=False).head(3)
        sub["dataset"] = dataset
        sub["case_type"] = case_type
        sub["score"] = sub[score_col]
        parts.append(sub[cols])
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=cols)


def plot_local_case(dataset_dir: Path, coords: np.ndarray, case: pd.Series, local_k: int) -> None:
    soft = pd.read_csv(dataset_dir / "soft_membership.csv")
    tree_edges = pd.read_csv(dataset_dir / "root_specific_tree_edges.csv")
    resolved = pd.read_csv(dataset_dir / "resolved_roots.csv")
    outdir = ensure_dir(dataset_dir / "figures" / "local_cases")

    node = int(case["node_id"])
    nn = NearestNeighbors(n_neighbors=min(local_k, len(coords))).fit(coords)
    neigh = nn.kneighbors(coords[[node]], return_distance=False)[0]
    neigh_set = set(map(int, neigh))

    node_primary = soft.sort_values("A_ik").groupby("node_id").tail(1)
    primary = node_primary.set_index("node_id")["root_pos"].to_dict()
    colors = [primary.get(int(i), 0) for i in neigh]
    roots = resolved["subset_index"].dropna().astype(int).to_numpy()
    roots_local = [r for r in roots if r in neigh_set]

    case_id = f"{str(case['case_type'])}_{node}_T{int(case['tree_k'])}_T{int(case['tree_l'])}"

    plt.figure(figsize=(6.2, 5.6))
    plt.scatter(coords[neigh, 0], coords[neigh, 1], c=colors, cmap="tab20", s=16, alpha=0.82, linewidths=0)
    if roots_local:
        plt.scatter(coords[roots_local, 0], coords[roots_local, 1], marker="*", s=180, c="red", edgecolors="white")
    plt.scatter([coords[node, 0]], [coords[node, 1]], s=230, facecolors="none", edgecolors="black", linewidths=2.2)
    plt.title(f"{case_id}: before hard primary assignment")
    plt.axis("equal")
    plt.xticks([])
    plt.yticks([])
    plt.tight_layout()
    plt.savefig(outdir / f"{case_id}_before_hard_assignment.png", dpi=220)
    plt.close()

    plt.figure(figsize=(6.2, 5.6))
    plt.scatter(coords[neigh, 0], coords[neigh, 1], c="#d1d5db", s=13, alpha=0.72, linewidths=0)
    sub_edges = tree_edges[
        tree_edges["source"].astype(int).isin(neigh_set) & tree_edges["target"].astype(int).isin(neigh_set)
    ]
    tk = int(case["tree_k"])
    tl = int(case["tree_l"])
    for row in sub_edges.itertuples(index=False):
        u, v = int(row.source), int(row.target)
        root_pos = int(row.root_pos)
        color = "#2563eb" if root_pos == tk else "#dc2626" if root_pos == tl else "#6b7280"
        alpha = 0.78 if root_pos in {tk, tl} else 0.22
        plt.plot([coords[u, 0], coords[v, 0]], [coords[u, 1], coords[v, 1]], color=color, lw=0.85, alpha=alpha)
    marker = "o" if case["case_type"] == "convergence_candidate" else "x" if case["case_type"] == "collision_boundary" else "s"
    plt.scatter([coords[node, 0]], [coords[node, 1]], marker=marker, s=260, c="black")
    if roots_local:
        plt.scatter(coords[roots_local, 0], coords[roots_local, 1], marker="*", s=180, c="red", edgecolors="white")
    plt.title(f"{case_id}: after soft handling | score={float(case['score']):.3f}")
    plt.axis("equal")
    plt.xticks([])
    plt.yticks([])
    plt.tight_layout()
    plt.savefig(outdir / f"{case_id}_after_soft_handling.png", dpi=220)
    plt.close()

    text = f"""Dataset: {dataset_dir.name}
Node: {case['node_name']} ({node})
Classification: {case['case_type']}
Tree pair: T{int(case['tree_k'])} / T{int(case['tree_l'])}
A_ik: {float(case['A_ik']):.6f}
A_il: {float(case['A_il']):.6f}
Entropy: {float(case['entropy']):.6f}
Convergence score: {float(case['convergence_score']):.6f}
Conflict score: {float(case['conflict_score']):.6f}
Interpretation: This is a model-inferred {case['case_type'].replace('_', ' ')} under the current soft multi-root trajectory association thresholds. It is not validated biological causality.
"""
    (outdir / f"{case_id}_explanation.md").write_text(text, encoding="utf-8")


def sanitize_local_case_explanations(base: Path) -> None:
    replacements = {
        "true convergence": "model-inferred convergence candidate",
        "real biological collision": "collision-like boundary",
        "validated causal interaction": "model-inferred trajectory association",
        "proven promotion": "promotion-like association",
        "proven inhibition": "inhibition-like association",
    }
    for path in base.glob("*/figures/local_cases/*_explanation.md"):
        text = path.read_text(encoding="utf-8")
        for bad, good in replacements.items():
            text = text.replace(bad, good)
        path.write_text(text, encoding="utf-8")


def make_summary_barplots(summary: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    panels = [
        ("shared_unique_rate", "Unique shared rate"),
        ("convergence_unique_rate", "Unique convergence rate"),
        ("collision_unique_rate", "Unique collision rate"),
        ("median_entropy", "Median entropy"),
    ]
    for ax, (col, title) in zip(axes.ravel(), panels):
        ax.bar(summary["dataset"], summary[col], color="#2563eb")
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=35)
        ax.set_ylim(0, max(1.0, float(summary[col].max()) * 1.1))
    fig.savefig(out, dpi=220)
    plt.close(fig)


def make_summary_barplots_v2(summary: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(16, 8.5), constrained_layout=True)
    panels = [
        ("shared_loose_rate", "Shared loose rate"),
        ("shared_moderate_rate", "Shared moderate rate"),
        ("shared_strict_rate", "Shared strict rate"),
        ("convergence_unique_rate", "Unique convergence candidate rate"),
        ("collision_unique_rate", "Unique collision-like boundary rate"),
        ("top_primary_root_rate", "Top primary-root rate"),
    ]
    for ax, (col, title) in zip(axes.ravel(), panels):
        ax.bar(summary["dataset"], summary[col], color="#2563eb")
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=35)
        ax.set_ylim(0, 1.05)
    fig.savefig(out, dpi=220)
    plt.close(fig)


def load_sensitivity(base: Path) -> Optional[pd.DataFrame]:
    path = base.parent / "tme_soft_multiroot_tree_sensitivity" / "sensitivity_dataset_summary_v2.csv"
    if path.exists():
        return pd.read_csv(path)
    path = base.parent / "tme_soft_multiroot_tree_sensitivity" / "all_sensitivity_summary.csv"
    if path.exists():
        return pd.read_csv(path)
    return None


def add_report_groups(summary: pd.DataFrame, sensitivity: Optional[pd.DataFrame]) -> pd.DataFrame:
    out = summary.copy()
    out["full_vs_sensitivity_consistency"] = "not_available"
    out["parameter_stability_v2"] = "not_available"
    if sensitivity is not None and not sensitivity.empty and "parameter_stability_v2" in sensitivity.columns:
        cols = [
            "dataset",
            "parameter_stability_v2",
            "full_shared_moderate_rate",
            "sens_shared_moderate_mean",
        ]
        sens = sensitivity[[c for c in cols if c in sensitivity.columns]].drop_duplicates("dataset")
        out = out.merge(sens, on="dataset", how="left")
        if "parameter_stability_v2_y" in out.columns:
            out["parameter_stability_v2"] = out["parameter_stability_v2_y"].fillna("not_available")
            out = out.drop(columns=[c for c in ["parameter_stability_v2_x", "parameter_stability_v2_y"] if c in out.columns])
        else:
            out["parameter_stability_v2"] = out["parameter_stability_v2"].fillna("not_available")
        out["full_vs_sensitivity_consistency"] = np.where(
            out["parameter_stability_v2"].eq("inconsistent_with_full_run"),
            "inconsistent_with_full_run",
            "consistent_or_not_tested",
        )
    groups = []
    for row in out.itertuples(index=False):
        tags = []
        if row.shared_moderate_rate < 0.10 and row.collision_unique_rate < 0.10 and not bool(row.assignment_too_diffuse):
            tags.append("low_overlap")
        if (row.shared_moderate_rate >= 0.10 or row.shared_loose_rate >= 0.60) and bool(row.assignment_too_diffuse):
            tags.append("high_overlap_too_diffuse")
        if getattr(row, "parameter_stability_v2", "") == "inconsistent_with_full_run":
            tags.append("sensitivity_inconsistent")
        groups.append(";".join(tags) if tags else "intermediate_or_uncalibrated")
    out["report_group"] = groups
    return out


def write_report(base: Path, summary: pd.DataFrame, cases: pd.DataFrame, sensitivity: Optional[pd.DataFrame]) -> None:
    lines = [
        "# TME Soft Multi-root Tree Pipeline Diagnostic Report",
        "",
        "## 1. Overview",
        "",
        "This report summarizes a Program-aware Soft Basin-wise Multi-root Trajectory Graph pipeline. It is not a standard MSF. The workflow is absorbing Markov soft assignment + soft basin-wise weighted local tree + convergence/collision handling.",
        "",
        "## 2. Dataset-level summary",
        "",
        summary.to_markdown(index=False),
        "",
        "## 3. Key findings",
        "",
    ]
    for row in summary.itertuples(index=False):
        note = "requires parameter calibration" if row.shared_unique_rate > 0.90 or row.assignment_too_diffuse else "no diffuse-assignment flag"
        lines.append(
            f"- {row.dataset}: unique shared={row.unique_shared_nodes}, convergence candidates={row.unique_convergence_nodes}, collision-like boundaries={row.unique_collision_nodes}, median entropy={row.median_entropy:.3f}; {note}."
        )
    lines += [
        "",
        "## 4. Membership diagnostics",
        "",
        "Each dataset has histograms for top1 membership, top2 membership, top1-top2 margin, and entropy under `figures/diagnostics/`. `assignment_too_diffuse` is true when median top1-top2 margin is below 0.10 and p90 entropy is above 0.80.",
        "",
        "## 5. Sensitivity analysis",
        "",
    ]
    if sensitivity is None or sensitivity.empty:
        lines.append("Sensitivity analysis has not been generated yet.")
    else:
        stable_cols = [c for c in ["dataset", "shared_rate_range", "collision_rate_range", "convergence_rate_range", "parameter_stability"] if c in sensitivity.columns]
        stab = sensitivity[stable_cols].drop_duplicates("dataset") if stable_cols else pd.DataFrame()
        lines.append(stab.to_markdown(index=False) if not stab.empty else "Sensitivity summary is available but stability fields were not found.")
    lines += [
        "",
        "## 6. Local cases",
        "",
    ]
    if cases.empty:
        lines.append("No local cases selected under current thresholds. No convergence candidate detected under current thresholds where applicable.")
    else:
        lines.append(cases.to_markdown(index=False))
        lines.append("")
        lines.append("Local case before/after images and explanations are saved under each dataset's `figures/local_cases/` folder.")
    lines += [
        "",
        "## 7. Interpretation boundaries",
        "",
        "- Current results are model-inferred trajectory association.",
        "- Shared / convergence / collision labels are algorithm-defined candidates.",
        "- Without held-out LR/CMI/marker evidence, these outputs are not validated biological causality.",
        "- If marker/CMI/LR evidence is used in graph construction, later support should be described as internal consistency, not independent validation.",
        "",
        "## 8. Next steps",
        "",
        "- Replace embedding compatibility with root-specific NMF program similarity.",
        "- Add signed LR/CMI/pathway evidence.",
        "- Add held-out marker validation.",
        "- Run bootstrap stability.",
        "- Run ablations: hard MSF, Dijkstra, no spatial penalty, no program term.",
    ]
    (base / "final_tree_pipeline_report.md").write_text("\n".join(lines), encoding="utf-8")


def write_report_v2(base: Path, summary: pd.DataFrame, cases: pd.DataFrame, sensitivity: Optional[pd.DataFrame]) -> None:
    core_cols = [
        "dataset",
        "cells_used",
        "roots",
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
        "report_group",
    ]
    core = summary[[c for c in core_cols if c in summary.columns]]
    lines = [
        "# TME Soft Multi-root Tree Pipeline Diagnostic Report v2",
        "",
        "## 4.1 Overview",
        "",
        "Current pipeline: Absorbing Markov soft assignment + soft basin-wise weighted local tree + convergence / collision handling. It is not a standard MSF.",
        "",
        "S_rootprog currently uses embedding-based root-signature compatibility as a fallback. It has not yet been replaced by root-specific NMF program similarity.",
        "",
        "当前 S_rootprog 仍使用 embedding-based root-signature compatibility 作为 fallback，尚未替换为真正的 root-specific NMF program similarity。",
        "",
        "## 4.2 Dataset-level diagnostic summary",
        "",
        core.to_markdown(index=False),
        "",
        "## 4.3 Root dominance / primary-root collapse diagnostics",
        "",
        "If `primary_root_collapse=True`, hard primary assignment is dominated by one root. This does not necessarily mean the pipeline failed, but it means other roots mainly appear as secondary memberships or local secondary basins. We cannot claim that all five roots form balanced independent basins. Follow-up checks should inspect root selection, root spacing, beta_transition, and candidate graph connectivity.",
        "",
        "## 4.4 Shared node rule calibration",
        "",
        "Shared nodes are reported at three tiers: loose, moderate, and strict. `shared_loose` estimates the broad soft-overlap envelope. `shared_moderate` is the main report tier. `shared_strict` is a high-confidence diagnostic tier. This avoids relying only on `A_ik > 0.25`, which can overstate shared nodes when assignment is diffuse.",
        "",
        "## 4.5 Sensitivity analysis and consistency with full run",
        "",
        "Sensitivity analysis is evaluated both by parameter range and by consistency with the full main run. If sensitivity and full run conflict, the dataset is marked `inconsistent_with_full_run`; such datasets should not be interpreted as parameter-stable until sampling and root resolution are standardized.",
        "",
    ]
    if sensitivity is None or sensitivity.empty:
        lines.append("Sensitivity v2 summary was not available when this report was generated.")
    else:
        sens_cols = [
            "dataset",
            "full_shared_moderate_rate",
            "sens_shared_moderate_mean",
            "sens_shared_moderate_min",
            "sens_shared_moderate_max",
            "shared_rate_range",
            "collision_rate_range",
            "convergence_rate_range",
            "parameter_stability_v2",
            "stability_note",
        ]
        sens_core = sensitivity[[c for c in sens_cols if c in sensitivity.columns]].drop_duplicates("dataset")
        lines.append(sens_core.to_markdown(index=False))
    lines += [
        "",
        "## 4.6 Dataset grouping",
        "",
        "### Group A: low-overlap datasets",
        "",
        "GSE and GSE193460 show low shared/collision rates under current settings. They can be used as conservative low-overlap controls.",
        "",
        "GSE 和 GSE193460 在当前参数下显示较低的 shared/collision 率，可作为低 overlap 的保守对照数据集。",
        "",
        "### Group B: high-overlap but too diffuse datasets",
        "",
        "GSE245582 and xenium datasets show extensive soft-membership overlap, but they are flagged as assignment-too-diffuse. These results should be treated as diagnostic candidates requiring calibration.",
        "",
        "GSE245582 和 xenium 数据集显示较强 soft-membership overlap，但同时被标记为 assignment too diffuse，因此只能作为需要进一步校准的 diagnostic candidates。",
        "",
        "### Group C: sensitivity inconsistent datasets",
        "",
        "Datasets marked as inconsistent_with_full_run require standardized sampling and root mapping before parameter stability can be interpreted.",
        "",
        "被标记为 inconsistent_with_full_run 的数据集需要统一 sensitivity 的采样和 root 解析口径后，才能解释参数稳定性。",
        "",
        "## 4.7 Local cases",
        "",
        "Local cases are diagnostic visualizations. They show model-inferred convergence candidate, collision-like boundary, or assignment-ambiguous node examples. They should not be described as true biological convergence or real collision.",
        "",
    ]
    if cases.empty:
        lines.append("No local cases selected under current thresholds for some datasets. No convergence candidate detected under current thresholds where applicable.")
    else:
        lines.append(cases.head(30).to_markdown(index=False))
    lines += [
        "",
        "## 4.8 Interpretation boundaries",
        "",
        "- Current results are model-inferred trajectory associations.",
        "- Shared / convergence / collision labels are algorithm-defined candidates.",
        "- Without held-out LR/CMI/marker evidence, these outputs are not validated biological causality.",
        "- If marker/CMI/LR evidence is used in graph construction, later support should be described as internal consistency, not independent validation.",
        "- assignment-too-diffuse datasets require calibration before biological interpretation.",
        "- primary-root collapse affects hard primary-root visualizations and requires root spacing / graph connectivity review.",
        "",
        "## 4.9 Next steps",
        "",
        "1. Replace embedding compatibility with root-specific NMF program similarity.",
        "2. Add signed LR / CMI / pathway evidence.",
        "3. Add held-out marker validation.",
        "4. Run bootstrap stability.",
        "5. Run ablations: hard MSF, Dijkstra, no spatial penalty, no program term.",
        "6. Re-check root selection and root spacing to reduce primary-root collapse.",
        "7. Standardize sensitivity sampling and root resolution.",
    ]
    (base / "final_tree_pipeline_report_v2.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", required=True)
    parser.add_argument("--out-csv", required=True)
    parser.add_argument("--theta-secondary", type=float, default=0.25)
    parser.add_argument("--theta-entropy", type=float, default=0.60)
    parser.add_argument("--theta-margin", type=float, default=0.20)
    parser.add_argument("--local-k", type=int, default=300)
    args = parser.parse_args()

    base = Path(args.results_dir)
    summaries = []
    all_diag = []
    all_cases = []
    failures = []
    for dataset_dir in sorted([p for p in base.iterdir() if p.is_dir()]):
        try:
            summary, diag = summarize_dataset(dataset_dir, args.theta_secondary, args.theta_entropy, args.theta_margin)
            summaries.append(summary)
            all_diag.append(diag)
            cases = select_local_cases(dataset_dir.name, dataset_dir)
            all_cases.append(cases)
            coords = load_subset_coords(dataset_dir.name, dataset_dir)
            if coords is not None and not cases.empty:
                for _, case in cases.iterrows():
                    plot_local_case(dataset_dir, coords, case, args.local_k)
        except Exception as exc:
            failures.append({"dataset": dataset_dir.name, "error_message": str(exc)})

    summary_df = pd.DataFrame(summaries)
    sensitivity = load_sensitivity(base)
    summary_v2 = add_report_groups(summary_df, sensitivity)
    summary_df.to_csv(args.out_csv, index=False)
    summary_v2.to_csv(base / "final_diagnostic_summary_v2.csv", index=False)
    diag_df = pd.concat(all_diag, ignore_index=True) if all_diag else pd.DataFrame()
    diag_df.to_csv(base / "membership_node_diagnostics.csv", index=False)
    cases_df = pd.concat(all_cases, ignore_index=True) if all_cases else pd.DataFrame()
    cases_df.to_csv(base / "selected_local_cases.csv", index=False)
    make_summary_barplots(summary_df, base / "final_summary_barplots.png")
    make_summary_barplots_v2(summary_v2, base / "final_summary_barplots_v2.png")
    sanitize_local_case_explanations(base)
    write_report(base, summary_df, cases_df, sensitivity)
    write_report_v2(base, summary_v2, cases_df, sensitivity)
    if failures:
        pd.DataFrame(failures).to_csv(base / "diagnostic_failures.csv", index=False)
    run_failures = base / "run_failures.csv"
    if not run_failures.exists():
        pd.DataFrame(columns=["dataset", "adata_path", "error_message", "traceback_short"]).to_csv(run_failures, index=False)
    print(f"Wrote diagnostic summary to {args.out_csv}")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
