#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Final pre-freeze Truth-First multi-compartment annotation V3.2.

Only frozen-tree annotation is performed. Structural metadata is loaded for an
orthogonal concordance audit after labels have been generated and is never an
input to identity or state assignment.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd

from annotate_truth_first_multicompartment_v3 import (
    IDENTITY_PROGRAMS,
    STATE_PROGRAMS,
    load_cellmarker,
    read_csv,
    sha256,
)


VERSION = "truth_first_annotation_v3.2_multicompartment_final"
DATASETS = ("GSE245582", "xenium_lung", "xenium_melanoma")
MIN_CALIBRATION_REFERENCE_N = 5
BOOTSTRAP_N = 50

MAJOR_PROGRAMS: dict[str, set[str]] = {
    "Epithelial": {"EPCAM", "KRT8", "KRT18", "KRT19", "KRT7", "KRT5", "KRT14", "KRT17", "MUC1", "KRT4", "KRT13"},
    "Myeloid": {"LST1", "AIF1", "CTSS", "LILRB1", "SPI1", "CYBA", "FCN1", "S100A8", "S100A9", "LYZ", "C1QA", "C1QB", "C1QC", "APOC1", "CD68", "CSF1R", "FCER1G", "TYROBP", "CTSD", "APOE", "CD74", "HLA-DRA"},
    "T_NK": {"CD3D", "CD3E", "CD3G", "TRAC", "TRBC1", "TRBC2", "CD2", "NKG7", "GNLY", "KLRD1", "CCL5", "FCER1G", "TYROBP"},
    "B_PLASMA": {"MS4A1", "CD79A", "CD79B", "CD74", "CD37", "CD22", "CD19", "MZB1", "JCHAIN", "SDC1", "XBP1", "IGKC", "IGLC1", "IGHG1", "HLA-DRA"},
    "Stromal": {"COL1A1", "COL1A2", "COL3A1", "DCN", "LUM", "PDGFRA", "FAP", "CFD", "COL6A1", "VIM"},
    "Endothelial": {"PECAM1", "VWF", "KDR", "EMCN", "ESAM", "RAMP2", "ENG", "PLVAP"},
    "Mast": {"KIT", "TPSAB1", "TPSB2", "HDC", "MS4A2", "CPA3", "GATA2"},
    "Perivascular": {"ACTA2", "TAGLN", "RGS5", "PDGFRB", "CSPG4", "MCAM", "MYH11", "DES"},
}

CORE_MARKERS: dict[str, set[str]] = {
    "Epithelial": {"EPCAM", "KRT8", "KRT18", "KRT19", "KRT7", "KRT5", "KRT14", "KRT17", "MUC1"},
    "Myeloid": {"LST1", "AIF1", "CTSS", "LILRB1", "SPI1", "FCN1", "S100A8", "S100A9", "LYZ", "C1QA", "C1QB", "C1QC", "CD68", "CSF1R"},
    "T_NK": {"CD3D", "CD3E", "CD3G", "TRAC", "TRBC1", "TRBC2", "CD2", "NKG7", "GNLY", "KLRD1", "CCL5"},
    "B_PLASMA": {"MS4A1", "CD79A", "CD79B", "CD37", "CD22", "CD19", "MZB1", "JCHAIN", "SDC1", "XBP1", "IGKC"},
    "Stromal": {"COL1A1", "COL1A2", "COL3A1", "DCN", "LUM", "PDGFRA", "FAP", "CFD", "COL6A1"},
    "Endothelial": {"PECAM1", "VWF", "KDR", "EMCN", "ESAM", "RAMP2", "ENG", "PLVAP"},
    "Mast": {"KIT", "TPSAB1", "TPSB2", "HDC", "MS4A2", "CPA3"},
    "Perivascular": {"ACTA2", "TAGLN", "RGS5", "PDGFRB", "CSPG4", "MCAM", "MYH11", "DES"},
}

KNOWN_SHARED = {"FCER1G", "TYROBP", "CD74", "HLA-DRA", "B2M", "IFITM3", "CTSD", "APOE", "VIM"}
CONTEXT_ONLY = {"B2M", "IFITM3", "ISG15", "STAT1", "JUN", "FOS", "NFKBIA"}

SUBTYPE_POOLS: dict[str, set[str]] = {
    "Epithelial": {"Epithelial-like", "Tumor epithelial-like"},
    "Myeloid": {"Myeloid-like", "Monocyte-like", "Macrophage-like", "Dendritic-like"},
    "T_NK": {"T/NK-like", "T cell-like", "CD4 T-like", "CD8 T-like", "NK-like"},
    "B_PLASMA": {"B cell-like", "Plasma cell-like"},
    "Stromal": {"Fibroblast/stromal-like"},
    "Endothelial": {"Endothelial-like"},
    "Mast": {"Mast cell-like"},
    "Perivascular": {"Perivascular/smooth-muscle-like"},
}

STATE_COMPATIBILITY: dict[str, set[str]] = {
    "T_NK": {"proliferating", "activated/inflammatory-like", "interferon-responsive", "antigen-presentation-high", "cytotoxic", "checkpoint-associated", "regulatory-like", "memory-like", "hypoxia-associated", "glycolysis-associated"},
    "MYELOID": {"proliferating", "activated/inflammatory-like", "interferon-responsive", "antigen-presentation-high", "hypoxia-associated", "glycolysis-associated", "macrophage-inflammatory-like", "macrophage-repair-like"},
    "EPITHELIAL_STROMAL": {"proliferating", "interferon-responsive", "antigen-presentation-high", "hypoxia-associated", "glycolysis-associated", "EMT-like", "angiogenesis-associated"},
    "B_PLASMA": {"proliferating", "activated/inflammatory-like", "interferon-responsive", "antigen-presentation-high", "hypoxia-associated", "glycolysis-associated"},
    "BROAD": {"proliferating", "activated/inflammatory-like", "interferon-responsive", "antigen-presentation-high", "hypoxia-associated", "glycolysis-associated"},
}

MAJOR_TO_FAMILY = {
    "T_NK": "T_NK", "Myeloid": "MYELOID", "B_PLASMA": "B_PLASMA",
    "Epithelial": "EPITHELIAL_STROMAL", "Stromal": "EPITHELIAL_STROMAL",
    "Endothelial": "EPITHELIAL_STROMAL", "Perivascular": "EPITHELIAL_STROMAL",
    "Mast": "BROAD", "Mixed": "BROAD", "Unresolved": "BROAD",
}

METADATA_MAP = {
    "Epithelial": "tumor_epithelial", "Myeloid": "myeloid", "T_NK": "lymphoid",
    "B_PLASMA": "lymphoid", "Mast": "lymphoid", "Stromal": "stromal_fibroblast",
    "Endothelial": "endothelial_vascular", "Perivascular": "perivascular_smooth_muscle",
}


def canonical_node_id(value: object) -> str:
    text = str(value).strip().upper().replace("MC_", "MC")
    match = re.search(r"(\d+)$", text)
    if not match:
        raise ValueError(f"Invalid metacell ID: {value!r}")
    return f"MC{int(match.group(1)):04d}"


def norm_gene(value: object) -> str:
    return re.sub(r"[^A-Z0-9_-]", "", str(value).strip().upper())


def wilson_lower(k: float, n: float, z: float = 1.64) -> float:
    if n <= 0:
        return 0.0
    p = max(0.0, min(1.0, float(k) / float(n)))
    denom = 1.0 + z * z / n
    center = p + z * z / (2.0 * n)
    spread = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)
    return max(0.0, (center - spread) / denom)


def rank_percentiles(values: dict[str, float]) -> dict[str, float]:
    if not values:
        return {}
    keys = list(values)
    arr = np.asarray([values[k] for k in keys], dtype=float)
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty(len(arr), dtype=float)
    ranks[order] = np.arange(len(arr), dtype=float)
    if len(arr) > 1:
        ranks /= len(arr) - 1
    return dict(zip(keys, ranks))


def cap_confidence(confidence: str, cap: str) -> str:
    rank = {"low": 0, "medium": 1, "high": 2}
    return confidence if rank[confidence] <= rank[cap] else cap


def semantic_qc_counts(node_df: pd.DataFrame) -> dict[str, int]:
    """Compute state/compound counts directly from final node semantics."""
    semicolon = node_df.functional_state.astype(str).str.contains(";", regex=False)
    attempted = node_df.state_composite_attempted.astype(str).str.lower().isin(["true", "1"])
    complete = node_df.state_composite_support_complete.astype(str).str.lower().isin(["true", "1"])
    return {
        "n_state_unavailable": int((node_df.functional_state == "state-unavailable").sum()),
        "n_compound_states": int(semicolon.sum()),
        "n_compound_states_rejected": int((attempted & ~complete).sum()),
    }


def count_shared_node_inconsistency(rows: pd.DataFrame) -> int:
    if rows.empty or "node" not in rows or "display_label" not in rows:
        return 0
    return int(rows.groupby("node")["display_label"].nunique().gt(1).sum())


def read_tree(
    project: Path,
    dataset: str,
    tree_path: Path | None = None,
) -> tuple[pd.DataFrame, list[str], dict[str, Any]]:
    if tree_path is None:
        manifest = read_csv(project / "outputs" / "tme_v7_4_3_2_frozen_trees" / "FROZEN_TREE_MANIFEST.csv")
        row = manifest[manifest.dataset.astype(str) == dataset]
        if row.empty:
            raise ValueError(f"{dataset}: no frozen-tree manifest row")
        frozen = row.iloc[0].to_dict()
        tree_path = Path(str(frozen["final_selected_backbone_tree_edges"]))
        current = sha256(tree_path)
        if current != str(frozen["tree_fingerprint"]):
            raise ValueError(f"{dataset}: frozen tree fingerprint mismatch")
        frozen["tree_validation_status"] = "FROZEN_TRUTH_FIRST_TREE"
    else:
        tree_path = Path(tree_path).resolve()
        if not tree_path.exists():
            raise FileNotFoundError(f"{dataset}: external structure-only tree not found: {tree_path}")
        current = sha256(tree_path)
        frozen = {
            "dataset": dataset,
            "final_selected_backbone_tree_edges": str(tree_path),
            "tree_fingerprint": current,
            "tree_validation_status": "EXTERNAL_STRUCTURE_ONLY_CANDIDATE",
        }
    edges = read_csv(tree_path)
    edges["root_id"] = edges["root_id"].map(canonical_node_id)
    if "source_name" in edges:
        edges["source_name"] = edges["source_name"].map(canonical_node_id)
    else:
        edges["source_name"] = edges["source"].map(canonical_node_id)
    if "target_name" in edges:
        edges["target_name"] = edges["target_name"].map(canonical_node_id)
    else:
        edges["target_name"] = edges["target"].map(canonical_node_id)
    nodes = sorted(set(edges.source_name) | set(edges.target_name) | set(edges.root_id))
    frozen.update(tree_path=tree_path, verified_fingerprint=current)
    return edges, nodes, frozen


def _dense(block: Any) -> np.ndarray:
    return np.asarray(block.toarray() if hasattr(block, "toarray") else block, dtype=np.float32)


def load_dataset_context(
    project: Path,
    dataset: str,
    tree_nodes: list[str],
    run_dir: Path | None = None,
) -> dict[str, Any]:
    """Load all metacells; retain cell matrices only for frozen-tree nodes."""
    raw_path = project / "data" / "raw_cell_dense_embedding_bundle" / dataset / "raw_cells.h5ad"
    run_dir = Path(run_dir).resolve() if run_dir is not None else project / "outputs" / "tme_v7_4_3_2_full_run" / dataset
    mapping_path = run_dir / "cell_to_metacell_mapping.csv"
    summary_path = run_dir / "metacell_summary.csv"
    a = ad.read_h5ad(raw_path, backed="r")
    if dataset == "GSE245582" and "log_normalized" in a.layers and "counts" in a.layers:
        expression_matrix, count_matrix = a.layers["log_normalized"], a.layers["counts"]
        expression_source, count_source, data_scale = "layers/log_normalized", "layers/counts", "log-normalized"
    else:
        expression_matrix, count_matrix = a.X, a.X
        expression_source, count_source, data_scale = "X(log1p for scoring)", "X", "raw counts"
    mapping = read_csv(mapping_path).sort_values("cell_index").reset_index(drop=True)
    mapping["metacell_id"] = mapping["metacell_id"].map(canonical_node_id)
    summary = read_csv(summary_path)
    summary["metacell_id"] = summary["metacell_id"].map(canonical_node_id)
    summary = summary.drop_duplicates("metacell_id").set_index("metacell_id", drop=False)
    obs_names = np.asarray(a.obs_names.astype(str))
    mapping_index_aligned = bool(len(mapping) == a.n_obs and np.array_equal(mapping.cell_index.to_numpy(dtype=int), np.arange(a.n_obs)))
    mapping_name_aligned = bool(len(mapping) == a.n_obs and np.array_equal(mapping.cell_name.astype(str).to_numpy(), obs_names))
    if not mapping_index_aligned or not mapping_name_aligned:
        raise ValueError(f"{dataset}: mapping is not aligned to h5ad cell index/name")
    raw_genes = [norm_gene(x) for x in a.var_names]
    duplicate_symbols = sorted(k for k, v in Counter(raw_genes).items() if v > 1)
    gene_to_index: dict[str, int] = {}
    for i, gene in enumerate(raw_genes):
        gene_to_index.setdefault(gene, i)
    all_markers = set().union(*MAJOR_PROGRAMS.values(), *IDENTITY_PROGRAMS.values(), *STATE_PROGRAMS.values())
    genes = sorted(all_markers & set(gene_to_index))
    indices = [gene_to_index[g] for g in genes]
    gene_pos = {g: i for i, g in enumerate(genes)}
    mc_ids = sorted(mapping.metacell_id.unique())
    mc_pos = {mc: i for i, mc in enumerate(mc_ids)}
    codes = mapping.metacell_id.map(mc_pos).to_numpy(dtype=int)
    n_mc = len(mc_ids)
    sums = np.zeros((n_mc, len(genes)), dtype=np.float64)
    detected = np.zeros((n_mc, len(genes)), dtype=np.int64)
    cell_detected = np.zeros(len(genes), dtype=np.int64)
    tree_set = set(tree_nodes)
    tree_expr_parts: dict[str, list[np.ndarray]] = defaultdict(list)
    tree_count_parts: dict[str, list[np.ndarray]] = defaultdict(list)
    tree_index_parts: dict[str, list[np.ndarray]] = defaultdict(list)
    negative_count = 0
    integer_total = integer_match = 0
    for start in range(0, a.n_obs, 5000):
        stop = min(start + 5000, a.n_obs)
        expr = _dense(expression_matrix[start:stop, indices])
        counts = _dense(count_matrix[start:stop, indices])
        if data_scale == "raw counts":
            scored = np.log1p(expr)
        else:
            scored = expr
        positive = counts > 0
        negative_count += int((expr < 0).sum())
        integer_total += int(counts.size)
        integer_match += int(np.isclose(counts, np.round(counts)).sum())
        np.add.at(sums, codes[start:stop], scored)
        np.add.at(detected, codes[start:stop], positive.astype(np.int64))
        cell_detected += positive.sum(axis=0).astype(np.int64)
        block_mc = mapping.metacell_id.iloc[start:stop].to_numpy()
        for mc in sorted(set(block_mc) & tree_set):
            mask = block_mc == mc
            tree_expr_parts[mc].append(scored[mask])
            tree_count_parts[mc].append(counts[mask])
            tree_index_parts[mc].append(np.arange(start, stop)[mask])
    mc_counts_arr = np.bincount(codes, minlength=n_mc).astype(int)
    means = sums / np.maximum(mc_counts_arr[:, None], 1)
    det_frac = detected / np.maximum(mc_counts_arr[:, None], 1)
    all_values = {mc: {g: float(means[i, gene_pos[g]]) for g in genes} for mc, i in mc_pos.items()}
    all_detection = {mc: {g: float(det_frac[i, gene_pos[g]]) for g in genes} for mc, i in mc_pos.items()}
    all_detected_counts = {mc: {g: int(detected[i, gene_pos[g]]) for g in genes} for mc, i in mc_pos.items()}
    tree_cell_expr = {mc: np.vstack(tree_expr_parts.get(mc, [np.empty((0, len(genes)), dtype=np.float32)])) for mc in tree_nodes}
    tree_cell_counts = {mc: np.vstack(tree_count_parts.get(mc, [np.empty((0, len(genes)), dtype=np.float32)])) for mc in tree_nodes}
    tree_cell_indices = {mc: np.concatenate(tree_index_parts.get(mc, [np.asarray([], dtype=int)])) for mc in tree_nodes}
    obsm_keys = list(a.obsm.keys())
    tree_spatial = {}
    if "spatial" in obsm_keys:
        spatial = np.asarray(a.obsm["spatial"])
        tree_spatial = {mc: spatial[idx] for mc, idx in tree_cell_indices.items()}
    summary_n_match = True
    for mc, n in zip(mc_ids, mc_counts_arr):
        if mc not in summary.index or int(float(summary.loc[mc, "n_cells"])) != int(n):
            summary_n_match = False
            break
    return {
        "adata": a, "raw_path": raw_path, "mapping_path": mapping_path, "summary_path": summary_path,
        "mapping": mapping, "summary": summary, "expression_source": expression_source,
        "count_source": count_source, "data_scale": data_scale, "negative_value_count": negative_count,
        "count_integer_fraction": float(integer_match / integer_total) if integer_total else 0.0,
        "gene_case": "mixed" if any(g != g.upper() for g in map(str, a.var_names)) else "uppercase",
        "duplicate_symbols": duplicate_symbols, "mapping_index_aligned": mapping_index_aligned,
        "mapping_name_aligned": mapping_name_aligned,
        "mapping_duplicate_cell_index": int(mapping.cell_index.duplicated().sum()),
        "mapping_duplicate_cell_name": int(mapping.cell_name.astype(str).duplicated().sum()),
        "summary_n_cells_match": summary_n_match, "n_cells": int(a.n_obs), "n_genes": int(a.n_vars),
        "n_metacells": n_mc, "mc_ids": mc_ids, "mc_counts": dict(zip(mc_ids, mc_counts_arr)),
        "genes": genes, "gene_pos": gene_pos, "cell_fraction": {g: float(cell_detected[gene_pos[g]] / a.n_obs) for g in genes},
        "all_values": all_values, "all_detection": all_detection, "all_detected_counts": all_detected_counts,
        "tree_cell_expr": tree_cell_expr, "tree_cell_counts": tree_cell_counts,
        "tree_cell_indices": tree_cell_indices, "tree_spatial": tree_spatial, "obsm_keys": obsm_keys,
    }


def marker_role(program: str, gene: str, ubiquitous: set[str]) -> tuple[str, float, bool]:
    memberships = sum(gene in genes for genes in MAJOR_PROGRAMS.values())
    if gene in CONTEXT_ONLY:
        return "CONTEXT_ONLY", 0.0, False
    if gene in KNOWN_SHARED or memberships > 1 or gene in ubiquitous:
        return "SHARED", 0.2, False
    if gene in CORE_MARKERS[program]:
        return "CORE", 1.0, True
    return "SUPPORTIVE", 0.5, False


def identity_components(
    mc: str,
    program: str,
    context: dict[str, Any],
    ubiquitous: set[str],
) -> dict[str, Any]:
    values = context["all_values"][mc]
    fractions = context["all_detection"][mc]
    counts = context["all_detected_counts"][mc]
    n_cells = int(context["mc_counts"][mc])
    markers = MAJOR_PROGRAMS[program]
    available = sorted(markers & set(values))
    roles = {g: marker_role(program, g, ubiquitous) for g in available}
    decisive_core_available = [g for g in available if roles[g][0] == "CORE" and roles[g][2]]
    detected = [g for g in available if counts[g] >= (2 if n_cells >= 5 else 1) and fractions[g] >= 0.05]
    decisive_core_detected = [g for g in detected if roles[g][0] == "CORE" and roles[g][2]]
    supportive_detected = [g for g in detected if roles[g][0] == "SUPPORTIVE"]
    shared_detected = [g for g in detected if roles[g][0] == "SHARED"]
    lbs = {g: wilson_lower(counts[g], n_cells) for g in available}
    weight_sum = sum(roles[g][1] for g in available)
    weighted_support = sum(roles[g][1] * lbs[g] for g in detected) / weight_sum if weight_sum else 0.0
    core_support = float(np.mean([lbs[g] for g in decisive_core_available])) if decisive_core_available else 0.0
    supportive_support = float(np.mean([lbs[g] for g in available if roles[g][0] == "SUPPORTIVE"])) if any(roles[g][0] == "SUPPORTIVE" for g in available) else 0.0
    decisive_weight = sum(roles[g][1] for g in available if roles[g][2] or roles[g][0] == "SUPPORTIVE")
    specificity = sum(roles[g][1] * lbs[g] for g in detected if roles[g][2] or roles[g][0] == "SUPPORTIVE") / decisive_weight if decisive_weight else 0.0
    mean_expression = float(np.mean([values[g] for g in detected])) if detected else 0.0
    expression_support = mean_expression / (mean_expression + 0.5) if mean_expression > 0 else 0.0
    absolute = weighted_support
    base = 0.35 * specificity + 0.35 * core_support + 0.20 * absolute + 0.10 * expression_support
    if not available:
        availability = "UNAVAILABLE"
    elif not decisive_core_available:
        availability = "INSUFFICIENT_PANEL"
    elif len(decisive_core_available) == 1:
        availability = "LIMITED_PANEL"
    else:
        availability = "USABLE"
    min_expressing_cells = 2 if n_cells >= 5 else 1
    return {
        "node": mc, "program": program, "n_cells": n_cells,
        "n_registry_markers": len(markers), "n_available_markers": len(available),
        "n_detected_markers": len(detected), "n_core_available": len(decisive_core_available),
        "n_core_detected": len(decisive_core_detected), "n_supportive_detected": len(supportive_detected),
        "n_shared_detected": len(shared_detected), "available_markers": ";".join(available),
        "detected_markers": ";".join(detected), "core_detected_markers": ";".join(decisive_core_detected),
        "shared_detected_markers": ";".join(shared_detected), "program_availability_status": availability,
        "percentile_score": 0.0, "absolute_expression_score": absolute,
        "weighted_marker_support": weighted_support, "core_marker_support": core_support,
        "supportive_marker_support": supportive_support, "specificity_adjusted_score": specificity,
        "mean_expression": mean_expression, "base_score": base, "final_identity_score": 0.0,
        "minimum_expressing_cells": min_expressing_cells,
    }


def compute_all_identity_scores(context: dict[str, Any]) -> tuple[dict[str, dict[str, dict[str, Any]]], set[str]]:
    ubiquitous = {g for g, frac in context["cell_fraction"].items() if frac >= 0.50}
    scores: dict[str, dict[str, dict[str, Any]]] = {mc: {} for mc in context["mc_ids"]}
    for mc in context["mc_ids"]:
        for program in MAJOR_PROGRAMS:
            scores[mc][program] = identity_components(mc, program, context, ubiquitous)
    for program in MAJOR_PROGRAMS:
        pct = rank_percentiles({mc: scores[mc][program]["base_score"] for mc in context["mc_ids"]})
        for mc in context["mc_ids"]:
            row = scores[mc][program]
            row["percentile_score"] = pct[mc]
            row["final_identity_score"] = float(0.80 * row["base_score"] + 0.20 * pct[mc])
            row["gate_pass"] = bool(
                row["program_availability_status"] == "USABLE"
                and row["n_core_detected"] >= 2
                and row["core_marker_support"] >= 0.05
                and row["absolute_expression_score"] >= 0.04
                and row["specificity_adjusted_score"] >= 0.05
                and row["final_identity_score"] >= 0.12
                and row["n_detected_markers"] >= 2
            )
            row["strong_gate_pass"] = bool(
                row["gate_pass"] and row["n_core_detected"] >= 2
                and row["core_marker_support"] >= 0.08
                and row["absolute_expression_score"] >= 0.06
                and row["final_identity_score"] >= 0.16
            )
            row["shared_only_evidence"] = bool(row["n_detected_markers"] > 0 and row["n_core_detected"] == 0 and row["n_supportive_detected"] == 0)
    return scores, ubiquitous


def resolve_major(scores: dict[str, dict[str, Any]]) -> dict[str, Any]:
    raw = sorted(scores.items(), key=lambda x: (-x[1]["final_identity_score"], -x[1]["n_core_detected"], x[0]))
    gated = [x for x in raw if x[1]["gate_pass"]]
    raw1 = raw[0] if raw else ("", {"final_identity_score": 0.0})
    raw2 = raw[1] if len(raw) > 1 else ("", {"final_identity_score": 0.0})
    g1 = gated[0] if gated else ("", {"final_identity_score": 0.0})
    g2 = gated[1] if len(gated) > 1 else ("", {"final_identity_score": 0.0})
    gap = float(g1[1]["final_identity_score"] - g2[1]["final_identity_score"]) if gated else 0.0
    any_core_available = any(x["n_core_available"] > 0 for x in scores.values())
    if not gated:
        major = "Unresolved"
        mode = "unresolved_insufficient_resolution" if any_core_available else "unresolved_insufficient_panel"
        category = "no_core_aware_gate_pass" if any_core_available else "no_compartment_core_marker_in_panel"
    elif len(gated) == 1:
        major, mode, category = g1[0], "resolved_single", "single_core_aware_gate_pass"
    elif g1[1]["strong_gate_pass"] and g2[1]["strong_gate_pass"] and gap < 0.07:
        major, mode, category = "Mixed", "mixed_provisional", "two_close_core_aware_strong_gates"
    elif gap >= 0.07:
        major, mode, category = g1[0], "resolved_dominant", "dominant_core_aware_gate_with_secondary"
    else:
        major, mode, category = "Unresolved", "unresolved_insufficient_resolution", "close_but_not_two_strong_core_gates"
    return {
        "major_compartment": major, "identity_resolution_mode": mode,
        "identity_resolution_category": category,
        "identity_raw_top1_program": raw1[0], "identity_raw_top1_score": float(raw1[1]["final_identity_score"]),
        "identity_raw_top2_program": raw2[0], "identity_raw_top2_score": float(raw2[1]["final_identity_score"]),
        "identity_raw_score_gap": float(raw1[1]["final_identity_score"] - raw2[1]["final_identity_score"]),
        "identity_gated_top1_program": g1[0], "identity_gated_top1_score": float(g1[1]["final_identity_score"]),
        "identity_gated_top2_program": g2[0], "identity_gated_top2_score": float(g2[1]["final_identity_score"]),
        "identity_gated_score_gap": gap, "identity_top1_score": float(g1[1]["final_identity_score"]),
        "identity_top2_score": float(g2[1]["final_identity_score"]), "identity_score_gap": gap,
        "n_identity_programs_available": sum(x["program_availability_status"] != "UNAVAILABLE" for x in scores.values()),
        "n_identity_programs_gate_pass": len(gated),
        "identity_gate_pass_programs": ";".join(x[0] for x in gated),
        "identity_gate_failed_programs": ";".join(x[0] for x in raw if not x[1]["gate_pass"]),
        "identity_strong_gate_programs": ";".join(x[0] for x in gated if x[1]["strong_gate_pass"]),
    }


def cell_level_purity(node: str, resolved: dict[str, Any], context: dict[str, Any], ubiquitous: set[str]) -> dict[str, Any]:
    cells = context["tree_cell_counts"][node]
    n = cells.shape[0]
    gene_pos = context["gene_pos"]
    support = np.zeros((n, len(MAJOR_PROGRAMS)), dtype=bool)
    programs = list(MAJOR_PROGRAMS)
    available_core_counts = []
    for j, program in enumerate(programs):
        core = [g for g in CORE_MARKERS[program] if g in gene_pos and marker_role(program, g, ubiquitous)[2]]
        available_core_counts.append(len(core))
        if len(core) >= 2:
            idx = [gene_pos[g] for g in core]
            support[:, j] = (cells[:, idx] > 0).sum(axis=1) >= 2
    fractions = support.mean(axis=0) if n else np.zeros(len(programs))
    order = np.argsort(-fractions)
    dominant, second = programs[order[0]], programs[order[1]]
    dominant_fraction, second_fraction = float(fractions[order[0]]), float(fractions[order[1]])
    total = fractions.sum()
    probabilities = fractions / total if total > 0 else fractions
    entropy = float(-np.sum(probabilities[probabilities > 0] * np.log(probabilities[probabilities > 0])) / np.log(len(programs))) if total > 0 else 0.0
    coexpression = float((support.sum(axis=1) >= 2).mean()) if n else 0.0
    heterogeneity = float(1.0 - dominant_fraction)
    spatial = context["tree_spatial"].get(node)
    spatial_dispersion = float(np.mean(np.linalg.norm(spatial - spatial.mean(axis=0), axis=1))) if spatial is not None and len(spatial) else np.nan
    if sum(x > 0 for x in available_core_counts) < 2:
        mode = "INSUFFICIENT_PANEL"
    elif dominant_fraction >= 0.15 and second_fraction >= 0.15:
        mode = "CELL_INTRINSIC_COEXPRESSION" if coexpression >= 0.15 else "COMPOSITIONAL_MIXTURE"
    elif resolved["major_compartment"] in {"Mixed", "Unresolved"}:
        mode = "AMBIGUOUS_LOW_RESOLUTION"
    else:
        mode = "NOT_MIXED"
    return {
        "node": node, "n_cells": n, "dominant_cell_compartment": dominant,
        "dominant_compartment_cell_fraction": dominant_fraction,
        "second_cell_compartment": second, "second_compartment_cell_fraction": second_fraction,
        "composition_entropy": entropy, "per_cell_cross_compartment_coexpression_fraction": coexpression,
        "metacell_purity": dominant_fraction, "heterogeneity": heterogeneity,
        "spatial_dispersion": spatial_dispersion, "spatial_dispersion_available": not pd.isna(spatial_dispersion),
        "mixed_evidence_mode": mode,
        "cell_fraction_by_compartment": ";".join(f"{p}:{fractions[i]:.6f}" for i, p in enumerate(programs)),
    }


def finalize_tree_identity(
    node: str,
    resolved: dict[str, Any],
    purity: dict[str, Any],
    scores: dict[str, dict[str, Any]],
    context: dict[str, Any],
) -> dict[str, Any]:
    row = dict(resolved)
    if row["identity_resolution_mode"] == "mixed_provisional":
        if purity["mixed_evidence_mode"] in {"CELL_INTRINSIC_COEXPRESSION", "COMPOSITIONAL_MIXTURE"}:
            row["identity_resolution_mode"] = "mixed_supported"
            row["identity_resolution_category"] = "core_aware_scores_and_cell_level_purity_support_mixture"
        else:
            row["major_compartment"] = "Unresolved"
            row["identity_resolution_mode"] = "unresolved_insufficient_resolution"
            row["identity_resolution_category"] = "score_conflict_not_supported_by_cell_level_purity"
    major = row["major_compartment"]
    subtype = major
    subtype_score = 0.0
    subtype_markers: list[str] = []
    if major in SUBTYPE_POOLS:
        candidates = []
        for label in SUBTYPE_POOLS[major]:
            markers = IDENTITY_PROGRAMS[label] & set(context["genes"])
            detected = [g for g in markers if context["all_detected_counts"][node][g] >= (2 if context["mc_counts"][node] >= 5 else 1) and context["all_detection"][node][g] >= 0.05]
            score = float(np.mean([wilson_lower(context["all_detected_counts"][node][g], context["mc_counts"][node]) for g in detected])) if detected else 0.0
            candidates.append((label, score, detected))
        candidates.sort(key=lambda x: (-x[1], -len(x[2]), x[0]))
        if candidates and len(candidates[0][2]) >= 2 and candidates[0][1] >= 0.025:
            subtype, subtype_score, subtype_markers = candidates[0]
        else:
            subtype = {"Epithelial": "Epithelial-like", "Myeloid": "Myeloid-like", "T_NK": "T/NK-like", "B_PLASMA": "B/plasma-like", "Stromal": "Fibroblast/stromal-like", "Endothelial": "Endothelial-like", "Mast": "Mast cell-like", "Perivascular": "Perivascular/smooth-muscle-like"}[major]
    elif major == "Mixed":
        subtype = "Mixed-compartment-like"
    else:
        subtype = "Unresolved-like"
    top_program = row["identity_gated_top1_program"] or row["identity_raw_top1_program"]
    top = scores.get(top_program, {})
    n_cells = int(context["mc_counts"][node])
    if major in {"Mixed", "Unresolved"}:
        confidence = "low"
    elif top.get("strong_gate_pass") and row["identity_gated_score_gap"] >= 0.10 and n_cells >= 10:
        confidence = "high"
    elif top.get("gate_pass") and n_cells >= 5:
        confidence = "medium"
    else:
        confidence = "low"
    row.update({
        "node": node, "major_subtype": subtype, "subtype_score": subtype_score,
        "major_identity_markers": ";".join(subtype_markers or top.get("core_detected_markers", "").split(";")),
        "identity_n_markers_present": int(top.get("n_detected_markers", 0)),
        "identity_confidence_pre_stability": confidence, "identity_confidence": confidence,
        "state_family": MAJOR_TO_FAMILY.get(major, "BROAD"),
        "cross_compartment_conflict": major == "Mixed", "mixed_compartment": major == "Mixed",
        "identity_resolution_explanation": row["identity_resolution_category"],
        "mixed_evidence_mode": purity["mixed_evidence_mode"],
    })
    return row


def state_availability(program: str, context: dict[str, Any]) -> tuple[str, str]:
    n_available = len(STATE_PROGRAMS[program] & set(context["genes"]))
    if n_available == 0:
        return "UNAVAILABLE", "none"
    if n_available == 1:
        return "INSUFFICIENT_PANEL", "low"
    if n_available == 2:
        return "LIMITED_PANEL", "medium"
    return "USABLE", "high"


def state_base_components(mc: str, program: str, context: dict[str, Any]) -> dict[str, Any]:
    markers = STATE_PROGRAMS[program]
    available = sorted(markers & set(context["genes"]))
    counts = context["all_detected_counts"][mc]
    fractions = context["all_detection"][mc]
    values = context["all_values"][mc]
    n_cells = int(context["mc_counts"][mc])
    min_cells = 2 if n_cells >= 5 else 1
    detected = [g for g in available if counts[g] >= min_cells and fractions[g] >= 0.05]
    lower = {g: wilson_lower(counts[g], n_cells) for g in available}
    weights = {g: 0.25 if g in CONTEXT_ONLY or g in KNOWN_SHARED else 1.0 for g in available}
    denom = sum(weights.values())
    weighted_fraction = sum(weights[g] * lower[g] for g in detected) / denom if denom else 0.0
    mean_expression = float(np.mean([values[g] for g in detected])) if detected else 0.0
    expression_support = mean_expression / (mean_expression + 0.5) if mean_expression > 0 else 0.0
    absolute_support = 0.70 * weighted_fraction + 0.30 * expression_support
    status, cap = state_availability(program, context)
    return {
        "node": mc, "program": program, "n_cells": n_cells,
        "n_registry_markers": len(markers), "n_available_markers": len(available),
        "n_detected_markers": len(detected), "weighted_marker_fraction": weighted_fraction,
        "mean_expression": mean_expression, "robust_expression_z": 0.0,
        "background_percentile": 0.0, "absolute_support": absolute_support,
        "specificity_weighted_score": weighted_fraction,
        "calibrated_score": 0.0, "gate_pass": False,
        "program_availability_status": status, "program_confidence_cap": cap,
        "available_markers": ";".join(available), "detected_markers": ";".join(detected),
        "minimum_detected_cells": min_cells,
    }


def provisional_family(major: str) -> str:
    return MAJOR_TO_FAMILY.get(major, "BROAD")


def compute_state_scores(
    context: dict[str, Any],
    all_identity: dict[str, dict[str, Any]],
) -> tuple[dict[str, dict[str, dict[str, Any]]], dict[str, list[str]]]:
    pools: dict[str, list[str]] = defaultdict(list)
    for mc, identity in all_identity.items():
        family = provisional_family(identity["major_compartment"])
        if identity["major_compartment"] not in {"Mixed", "Unresolved"} and context["mc_counts"][mc] >= 3:
            pools[family].append(mc)
    scores: dict[str, dict[str, dict[str, Any]]] = {mc: {} for mc in context["mc_ids"]}
    base_cache: dict[str, dict[str, dict[str, Any]]] = {mc: {} for mc in context["mc_ids"]}
    for mc in context["mc_ids"]:
        for program in STATE_PROGRAMS:
            base_cache[mc][program] = state_base_components(mc, program, context)
    for family, allowed in STATE_COMPATIBILITY.items():
        pool = pools.get(family, [])
        for program in allowed:
            pool_values = np.asarray([base_cache[mc][program]["absolute_support"] for mc in pool], dtype=float)
            median = float(np.median(pool_values)) if len(pool_values) else 0.0
            mad = float(np.median(np.abs(pool_values - median))) if len(pool_values) else 0.0
            sorted_values = np.sort(pool_values)
            for mc in context["mc_ids"]:
                if provisional_family(all_identity[mc]["major_compartment"]) != family:
                    continue
                row = dict(base_cache[mc][program])
                value = row["absolute_support"]
                row["robust_expression_z"] = float((value - median) / max(1.4826 * mad, 0.05))
                row["background_percentile"] = float(np.searchsorted(sorted_values, value, side="right") / len(sorted_values)) if len(sorted_values) else 0.0
                calibrated = len(pool) >= MIN_CALIBRATION_REFERENCE_N
                row["calibrated_score"] = float(0.45 * row["specificity_weighted_score"] + 0.25 * row["absolute_support"] + 0.30 * row["background_percentile"])
                row["compatibility_pass"] = True
                row["calibration_status"] = "CALIBRATED_ALL_METACELLS" if calibrated else "INSUFFICIENT_REFERENCE_POOL"
                row["reference_source"] = "all_dataset_metacells"
                row["primary_reference_pool"] = family
                row["fallback_reference_pool"] = ""
                row["reference_n"] = len(pool)
                row["effective_reference_n"] = len(pool)
                row["tree_node_reference_fraction"] = np.nan
                if calibrated:
                    row["gate_pass"] = bool(
                        row["program_availability_status"] in {"LIMITED_PANEL", "USABLE"}
                        and row["n_detected_markers"] >= 2
                        and row["absolute_support"] >= 0.03
                        and row["background_percentile"] >= 0.65
                        and row["robust_expression_z"] >= 0.20
                        and row["calibrated_score"] >= 0.20
                    )
                else:
                    row["gate_pass"] = bool(
                        row["program_availability_status"] in {"LIMITED_PANEL", "USABLE"}
                        and row["n_detected_markers"] >= 2 and row["absolute_support"] >= 0.15
                    )
                scores[mc][program] = row
    for mc in context["mc_ids"]:
        family = provisional_family(all_identity[mc]["major_compartment"])
        pool = pools.get(family, [])
        for program in STATE_PROGRAMS:
            if program in scores[mc]:
                continue
            row = dict(base_cache[mc][program])
            row.update({
                "compatibility_pass": False, "gate_pass": False,
                "calibration_status": "NOT_CALIBRATED_INCOMPATIBLE",
                "reference_source": "excluded_before_calibration",
                "primary_reference_pool": family, "fallback_reference_pool": "",
                "reference_n": len(pool), "effective_reference_n": len(pool),
                "tree_node_reference_fraction": np.nan,
            })
            scores[mc][program] = row
    return scores, pools


def resolve_state(
    node: str,
    identity: dict[str, Any],
    scores: dict[str, dict[str, Any]],
    tree_reference_counts: dict[str, int],
) -> dict[str, Any]:
    family = identity["state_family"]
    compatible = [r for r in scores.values() if r["compatibility_pass"]]
    measurable = [r for r in compatible if r["program_availability_status"] in {"LIMITED_PANEL", "USABLE"}]
    gated = sorted([(p, r) for p, r in scores.items() if r["compatibility_pass"] and r["gate_pass"]], key=lambda x: (-x[1]["calibrated_score"], -x[1]["n_detected_markers"], x[0]))
    components: list[str] = []
    attempted = False
    complete = False
    rejection = ""
    if not measurable:
        functional = "state-unavailable"
        primary = "state-unavailable"
        primary_row = {"calibrated_score": 0.0, "detected_markers": "", "n_detected_markers": 0, "program_availability_status": "UNAVAILABLE", "program_confidence_cap": "none", "calibration_status": "NOT_APPLICABLE", "reference_n": 0, "effective_reference_n": 0, "primary_reference_pool": family, "fallback_reference_pool": "", "reference_source": "all_dataset_metacells"}
    else:
        checkpoint = scores["checkpoint-associated"]
        cytotoxic = scores["cytotoxic"]
        exhausted_complete = bool(family == "T_NK" and checkpoint["gate_pass"] and cytotoxic["gate_pass"] and checkpoint["calibration_status"] == "CALIBRATED_ALL_METACELLS" and cytotoxic["calibration_status"] == "CALIBRATED_ALL_METACELLS")
        if family == "T_NK" and (checkpoint["gate_pass"] or cytotoxic["gate_pass"]):
            attempted = True
            components = ["checkpoint-associated", "cytotoxic"]
            if exhausted_complete:
                primary = "exhausted-like"
                primary_row = min((checkpoint, cytotoxic), key=lambda r: r["calibrated_score"])
                complete = True
            else:
                rejection = "checkpoint_and_cytotoxic_components_not_both_complete"
                primary, primary_row = gated[0] if gated else ("baseline-like", measurable[0])
        elif not gated:
            primary, primary_row = "baseline-like", max(measurable, key=lambda r: (r["program_availability_status"] == "USABLE", r["n_available_markers"]))
        elif len(gated) >= 2 and gated[0][1]["calibrated_score"] - gated[1][1]["calibrated_score"] < 0.03 and gated[0][0] != "proliferating" and gated[1][0] != "proliferating":
            primary, primary_row = "state-unresolved", gated[0][1]
        else:
            primary, primary_row = gated[0]
        functional = primary
        proliferating = scores["proliferating"]
        if primary not in {"baseline-like", "state-unavailable", "state-unresolved", "proliferating"} and proliferating["gate_pass"]:
            attempted = True
            components = ["proliferating", primary]
            complete = bool(
                primary_row.get("gate_pass", primary == "exhausted-like")
                and proliferating["gate_pass"]
                and proliferating["calibration_status"] == "CALIBRATED_ALL_METACELLS"
                and primary_row["calibration_status"] == "CALIBRATED_ALL_METACELLS"
                and (primary != "exhausted-like" or exhausted_complete)
            )
            if complete:
                functional = f"proliferating; {primary}"
            else:
                rejection = rejection or "generic_compound_component_incomplete"
                functional = primary
        elif primary == "exhausted-like":
            functional = primary
    n_cells = int(identity["metacell_n_cells"] if "metacell_n_cells" in identity else 0)
    if functional in {"baseline-like", "state-unavailable", "state-unresolved"}:
        confidence = "low"
    elif primary_row["calibration_status"] == "CALIBRATED_ALL_METACELLS" and primary_row["calibrated_score"] >= 0.45 and primary_row["n_detected_markers"] >= 3 and n_cells >= 10:
        confidence = "high"
    elif primary_row.get("gate_pass", primary in {"exhausted-like"}) and n_cells >= 5:
        confidence = "medium"
    else:
        confidence = "low"
    if n_cells < 10:
        confidence = cap_confidence(confidence, "medium")
    if n_cells < 5:
        confidence = "low"
    component_rows = [scores[p] if p in scores else primary_row for p in components]
    component_conf = ["high" if r["gate_pass"] and r["calibration_status"] == "CALIBRATED_ALL_METACELLS" and r["calibrated_score"] >= 0.45 else ("medium" if r["gate_pass"] else "low") for r in component_rows]
    reference_n = int(primary_row.get("reference_n", 0))
    tree_n = int(tree_reference_counts.get(family, 0))
    return {
        "node": node, "functional_state": functional,
        "state_confidence_pre_stability": confidence, "state_confidence": confidence,
        "state_top1_score": float(primary_row.get("calibrated_score", 0.0)),
        "state_markers": primary_row.get("detected_markers", ""),
        "state_n_markers_present": int(primary_row.get("n_detected_markers", 0)),
        "state_program_availability_status": primary_row.get("program_availability_status", "UNAVAILABLE"),
        "state_program_confidence_cap": primary_row.get("program_confidence_cap", "none"),
        "state_compatibility_pass": primary in {"baseline-like", "state-unavailable", "state-unresolved", "exhausted-like"} or primary in STATE_COMPATIBILITY.get(family, set()),
        "state_calibration_status": primary_row.get("calibration_status", "NOT_APPLICABLE"),
        "reference_source": primary_row.get("reference_source", "all_dataset_metacells"),
        "state_calibration_primary_pool": primary_row.get("primary_reference_pool", family),
        "state_calibration_fallback_pool": primary_row.get("fallback_reference_pool", ""),
        "state_calibration_reference_n": reference_n, "state_calibration_effective_reference_n": int(primary_row.get("effective_reference_n", reference_n)),
        "tree_node_reference_fraction": float(tree_n / reference_n) if reference_n else 0.0,
        "state_calibration_fallback_used": False,
        "state_component_programs": ";".join(components),
        "state_component_scores": ";".join(f"{p}:{r['calibrated_score']:.6f}" for p, r in zip(components, component_rows)),
        "state_component_markers": " | ".join(f"{p}:{r['detected_markers']}" for p, r in zip(components, component_rows)),
        "state_component_availability": ";".join(f"{p}:{r['program_availability_status']}" for p, r in zip(components, component_rows)),
        "state_component_gate_pass": ";".join(f"{p}:{r['gate_pass']}" for p, r in zip(components, component_rows)),
        "state_component_calibration_status": ";".join(f"{p}:{r['calibration_status']}" for p, r in zip(components, component_rows)),
        "state_component_confidence": ";".join(f"{p}:{c}" for p, c in zip(components, component_conf)),
        "state_component_confidences": ";".join(f"{p}:{c}" for p, c in zip(components, component_conf)),
        "state_composite_attempted": attempted, "state_composite_support_complete": complete,
        "state_composite_rejection_reason": rejection,
        "state_composite_rule": "all listed components gate-pass, calibrated, available, compatible; exhausted additionally requires checkpoint+cytotoxic",
        "state_guardrail_violation": False, "state_guardrail_violation_labels": "",
    }


def simplified_identity_from_cells(cells: np.ndarray, gene_pos: dict[str, int], multiplier: float = 1.0, omit: str = "") -> str:
    if len(cells) == 0:
        return "Unresolved"
    scored = []
    for program in MAJOR_PROGRAMS:
        core = [g for g in CORE_MARKERS[program] if g in gene_pos and g != omit and g not in KNOWN_SHARED]
        if not core:
            continue
        fractions = (cells[:, [gene_pos[g] for g in core]] > 0).mean(axis=0)
        evidence = float(np.mean(fractions[fractions >= 0.05 * multiplier])) if np.any(fractions >= 0.05 * multiplier) else 0.0
        detected = int((fractions >= 0.05 * multiplier).sum())
        if evidence >= 0.05 * multiplier and detected >= 1:
            scored.append((program, evidence, detected))
    scored.sort(key=lambda x: (-x[1], -x[2], x[0]))
    if not scored:
        return "Unresolved"
    if len(scored) >= 2 and scored[0][2] >= 2 and scored[1][2] >= 2 and scored[0][1] - scored[1][1] < 0.07 * multiplier:
        return "Mixed"
    return scored[0][0] if len(scored) == 1 or scored[0][1] - scored[1][1] >= 0.04 * multiplier else "Unresolved"


def simplified_state_from_cells(cells: np.ndarray, gene_pos: dict[str, int], family: str, multiplier: float = 1.0) -> str:
    if len(cells) == 0:
        return "state-unavailable"
    candidates = []
    for program in STATE_COMPATIBILITY.get(family, set()):
        markers = [g for g in STATE_PROGRAMS[program] if g in gene_pos]
        if len(markers) < 2:
            continue
        fractions = (cells[:, [gene_pos[g] for g in markers]] > 0).mean(axis=0)
        detected = fractions >= 0.05 * multiplier
        if detected.sum() >= 2:
            candidates.append((program, float(fractions[detected].mean())))
    candidates.sort(key=lambda x: (-x[1], x[0]))
    return candidates[0][0] if candidates and candidates[0][1] >= 0.05 * multiplier else "baseline-like"


def stability_audits(
    node: str,
    identity: dict[str, Any],
    state: dict[str, Any],
    context: dict[str, Any],
    n_bootstrap: int,
    seed: int,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    cells = context["tree_cell_counts"][node]
    rng = np.random.default_rng(seed)
    identity_calls, state_calls = [], []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, len(cells), len(cells)) if len(cells) else np.asarray([], dtype=int)
        sample = cells[idx] if len(cells) else cells
        identity_calls.append(simplified_identity_from_cells(sample, context["gene_pos"]))
        state_calls.append(simplified_state_from_cells(sample, context["gene_pos"], identity["state_family"]))
    target_identity = identity["major_compartment"]
    target_state = str(state["functional_state"]).split("; ")[-1]
    identity_stability = float(np.mean(np.asarray(identity_calls) == target_identity)) if identity_calls else 0.0
    state_stability = float(np.mean(np.asarray(state_calls) == target_state)) if state_calls else 0.0
    full_stability = min(identity_stability, state_stability)
    alt_i = Counter(x for x in identity_calls if x != target_identity).most_common(1)
    alt_s = Counter(x for x in state_calls if x != target_state).most_common(1)
    threshold_rows = []
    for multiplier in (0.8, 1.0, 1.2):
        threshold_rows.append({"node": node, "threshold_multiplier": multiplier, "identity_call": simplified_identity_from_cells(cells, context["gene_pos"], multiplier), "state_call": simplified_state_from_cells(cells, context["gene_pos"], identity["state_family"], multiplier)})
    loco_rows = []
    major = identity["major_compartment"]
    if major in CORE_MARKERS:
        for gene in sorted(CORE_MARKERS[major] & set(context["genes"])):
            loco_rows.append({"node": node, "major_compartment": major, "omitted_core_marker": gene, "identity_call_without_marker": simplified_identity_from_cells(cells, context["gene_pos"], omit=gene), "stable_to_omission": simplified_identity_from_cells(cells, context["gene_pos"], omit=gene) == major})
    return {
        "node": node, "bootstrap_n": n_bootstrap, "identity_stability": identity_stability,
        "state_stability": state_stability, "full_label_stability": full_stability,
        "dominant_alternative_identity": alt_i[0][0] if alt_i else "",
        "dominant_alternative_identity_fraction": float(alt_i[0][1] / n_bootstrap) if alt_i else 0.0,
        "dominant_alternative_state": alt_s[0][0] if alt_s else "",
        "dominant_alternative_state_fraction": float(alt_s[0][1] / n_bootstrap) if alt_s else 0.0,
    }, threshold_rows, loco_rows


def apply_stability_and_visualization(label: dict[str, Any], stability: dict[str, Any]) -> None:
    label.update(stability)
    n = int(label["metacell_n_cells"])
    if n < 10:
        label["identity_confidence"] = cap_confidence(label["identity_confidence"], "medium")
        label["state_confidence"] = cap_confidence(label["state_confidence"], "medium")
    if stability["identity_stability"] < 0.80:
        label["identity_confidence"] = cap_confidence(label["identity_confidence"], "medium")
    if stability["identity_stability"] < 0.60:
        label["identity_confidence"] = "low"
    if stability["state_stability"] < 0.80:
        label["state_confidence"] = cap_confidence(label["state_confidence"], "medium")
    if stability["state_stability"] < 0.60:
        label["state_confidence"] = "low"
    if n < 5:
        label["identity_confidence"] = "low"
        label["state_confidence"] = "low"
    identity_ok = bool(
        n >= 5 and label["identity_confidence"] in {"high", "medium"}
        and label["major_compartment"] not in {"Mixed", "Unresolved"}
        and label["identity_resolution_mode"] in {"resolved_single", "resolved_dominant"}
        and stability["identity_stability"] >= 0.60
    )
    state_ok = bool(
        n >= 5 and label["state_confidence"] in {"high", "medium"}
        and label["functional_state"] not in {"baseline-like", "state-unavailable", "state-unresolved"}
        and label["state_program_availability_status"] in {"LIMITED_PANEL", "USABLE"}
        and label["state_calibration_status"] == "CALIBRATED_ALL_METACELLS"
        and label["state_compatibility_pass"] and stability["state_stability"] >= 0.60
    )
    compound = ";" in str(label["functional_state"])
    compound_ok = not compound or bool(label["state_composite_support_complete"])
    full_ok = bool(identity_ok and state_ok and compound_ok and stability["full_label_stability"] >= 0.60)
    label["identity_visualizable"] = identity_ok
    label["state_visualizable"] = state_ok
    label["full_label_visualizable"] = full_ok
    label["full_label_confidence"] = (
        "high" if full_ok and label["identity_confidence"] == label["state_confidence"] == "high"
        else "medium" if full_ok else "low"
    )
    label["visualization_tier"] = (
        "STRUCTURE_ONLY_REVIEW" if n < 5 else
        "FULL_LABEL" if full_ok else "IDENTITY_ONLY" if identity_ok else
        "STATE_ONLY_CONTEXT" if state_ok else "STRUCTURE_ONLY_REVIEW"
    )
    label["small_metacell"] = n < 10
    label["very_small_metacell"] = n < 5
    label["size_confidence_cap"] = "low" if n < 5 else ("medium" if n < 10 else "high")


def build_edge_outputs(
    edges: pd.DataFrame,
    labels: dict[str, dict[str, Any]],
    identity_scores: dict[str, dict[str, dict[str, Any]]],
    state_scores: dict[str, dict[str, dict[str, Any]]],
) -> pd.DataFrame:
    rows = []
    for edge in edges.itertuples(index=False):
        source, target = edge.source_name, edge.target_name
        s, t = labels[source], labels[target]
        structure_only = s["visualization_tier"] == "STRUCTURE_ONLY_REVIEW" or t["visualization_tier"] == "STRUCTURE_ONLY_REVIEW"
        mixed_endpoint = s["major_compartment"] in {"Mixed", "Unresolved"} or t["major_compartment"] in {"Mixed", "Unresolved"}
        low_stability = min(s["identity_stability"], t["identity_stability"], s["state_stability"], t["state_stability"]) < 0.60
        identity_change = s["major_compartment"] != t["major_compartment"]
        state_change = s["functional_state"] != t["functional_state"]
        s_prog = s["major_compartment"] if s["major_compartment"] in MAJOR_PROGRAMS else ""
        t_prog = t["major_compartment"] if t["major_compartment"] in MAJOR_PROGRAMS else ""
        identity_support = 0.0
        if s_prog and t_prog:
            identity_support = float(max(
                identity_scores[target][t_prog]["final_identity_score"] - identity_scores[source][t_prog]["final_identity_score"],
                identity_scores[source][s_prog]["final_identity_score"] - identity_scores[target][s_prog]["final_identity_score"],
            ))
        s_state = str(s["functional_state"]).split("; ")[-1]
        t_state = str(t["functional_state"]).split("; ")[-1]
        state_support = 0.0
        if s_state in STATE_PROGRAMS and t_state in STATE_PROGRAMS:
            state_support = float(max(
                state_scores[target][t_state]["calibrated_score"] - state_scores[source][t_state]["calibrated_score"],
                state_scores[source][s_state]["calibrated_score"] - state_scores[target][s_state]["calibrated_score"],
            ))
        if structure_only:
            mode = "STRUCTURE_ONLY"
        elif mixed_endpoint:
            mode = "MIXED_COMPOSITION_ENDPOINT"
        elif low_stability:
            mode = "UNCERTAIN_ENDPOINT"
        elif ";" in s["functional_state"] or ";" in t["functional_state"]:
            mode = "SUPPORTED_COMPOUND_CHANGE" if state_change and s["state_visualizable"] and t["state_visualizable"] and state_support >= 0.03 else "NO_SIGNIFICANT_CHANGE"
        elif identity_change and s["identity_visualizable"] and t["identity_visualizable"] and identity_support >= 0.03:
            mode = "SUPPORTED_IDENTITY_SHIFT"
        elif state_change and s["state_visualizable"] and t["state_visualizable"] and state_support >= 0.03:
            mode = "SUPPORTED_STATE_SHIFT"
        else:
            mode = "NO_SIGNIFICANT_CHANGE"
        visualizable = mode in {"SUPPORTED_IDENTITY_SHIFT", "SUPPORTED_STATE_SHIFT", "SUPPORTED_COMPOUND_CHANGE", "NO_SIGNIFICANT_CHANGE"} and not structure_only and not mixed_endpoint and not low_stability
        endpoint_reliability = "HIGH" if min(s["full_label_stability"], t["full_label_stability"]) >= 0.80 and s["full_label_visualizable"] and t["full_label_visualizable"] else ("MEDIUM" if not structure_only and not mixed_endpoint and not low_stability else "LOW")
        rows.append({
            "trajectory": f"Trajectory root {edge.root_id}", "root_id": edge.root_id,
            "source": source, "target": target,
            "source_label": s["display_label"], "target_label": t["display_label"],
            "source_identity_visualizable": s["identity_visualizable"], "target_identity_visualizable": t["identity_visualizable"],
            "source_state_visualizable": s["state_visualizable"], "target_state_visualizable": t["state_visualizable"],
            "source_stability": s["full_label_stability"], "target_stability": t["full_label_stability"],
            "endpoint_reliability": endpoint_reliability,
            "identity_marker_change_support": identity_support, "state_score_change_support": state_support,
            "transition_confidence": "high" if visualizable and endpoint_reliability == "HIGH" else ("medium" if visualizable else "low"),
            "transition_visualizable": visualizable, "transition_resolution_mode": mode,
            "transition_interpretation": (
                "quantitatively supported endpoint comparison" if visualizable
                else "structure retained without specific biological transition interpretation"
            ),
            "pseudotime_source": getattr(edge, "pseudotime_source", np.nan),
            "pseudotime_target": getattr(edge, "pseudotime_target", np.nan),
            "edge_confidence": getattr(edge, "edge_confidence", np.nan),
            "edge_truth_gate_pass": getattr(edge, "edge_truth_gate_pass", np.nan),
        })
    return pd.DataFrame(rows)


def longest_reliable_segment(edges: pd.DataFrame, labels: dict[str, dict[str, Any]]) -> int:
    adjacency: dict[str, set[str]] = defaultdict(set)
    reliable = {n for n, x in labels.items() if x["identity_visualizable"] and x["identity_stability"] >= 0.60}
    for row in edges.itertuples(index=False):
        if row.source_name in reliable and row.target_name in reliable:
            adjacency[row.source_name].add(row.target_name)
            adjacency[row.target_name].add(row.source_name)
    seen, best = set(), 0
    for node in reliable:
        if node in seen:
            continue
        stack, size = [node], 0
        while stack:
            current = stack.pop()
            if current in seen:
                continue
            seen.add(current); size += 1
            stack.extend(adjacency[current] - seen)
        best = max(best, size)
    return best


def orthogonal_concordance(
    dataset: str,
    labels: dict[str, dict[str, Any]],
    context: dict[str, Any],
) -> pd.DataFrame:
    rows = []
    for node, label in labels.items():
        metadata = context["summary"].loc[node]
        structural = str(metadata.get("major_compartment", "unknown"))
        predicted = METADATA_MAP.get(label["major_compartment"], "unresolved")
        concordant = bool(predicted == structural)
        if concordant:
            discordance = "CONCORDANT"
            explanation = "independent expression evidence agrees with structural metadata"
        elif not context["mapping_name_aligned"]:
            discordance, explanation = "MAPPING_MISMATCH", "mapping mismatch"
        elif label["identity_resolution_mode"] == "unresolved_insufficient_panel":
            discordance, explanation = "MARKER_PANEL_INSUFFICIENCY", "marker-panel insufficiency"
        elif label["mixed_evidence_mode"] == "COMPOSITIONAL_MIXTURE":
            discordance, explanation = "COMPOSITIONAL_METACELL", "compositional metacell"
        elif label["mixed_evidence_mode"] == "CELL_INTRINSIC_COEXPRESSION":
            discordance, explanation = "POSSIBLE_AMBIENT_OR_TRUE_DISCORDANCE", "ambient RNA or true biological discordance"
        elif label["identity_resolution_mode"].startswith("unresolved"):
            discordance, explanation = "UNRESOLVED", "unresolved; possible marker registry overlap or panel limitation"
        else:
            discordance, explanation = "EXPRESSION_METADATA_DISCORDANCE", "possible ambient RNA, registry overlap, or true biological discordance"
        evidence = f"gated={label['identity_gate_pass_programs']}; top={label['identity_gated_top1_program']}:{label['identity_gated_top1_score']:.4f}; core={label['major_identity_markers']}"
        rows.append({
            "dataset": dataset, "node": node,
            "structural_metadata_annotation_label": metadata.get("annotation_label", ""),
            "structural_metadata_compartment": structural,
            "structural_metadata_purity": float(metadata.get("compartment_purity", np.nan)),
            "structural_metadata_process_scope": metadata.get("process_scope", ""),
            "v3_2_compartment": label["major_compartment"], "concordant": concordant,
            "discordance_type": discordance, "identity_evidence": evidence,
            "possible_explanations": explanation,
            "metadata_role": "AUDIT_ONLY_NOT_USED_FOR_LABEL_GENERATION",
        })
    return pd.DataFrame(rows)


def compare_v31(
    project: Path,
    dataset: str,
    nodes: pd.DataFrame,
    purity: pd.DataFrame,
    edges: pd.DataFrame,
    out: Path,
) -> None:
    old_nodes = read_csv(project / "outputs" / "truth_first_annotation_v3_1_multicompartment" / dataset / f"{dataset}_node_annotations_v3_1.csv")
    old_edges = read_csv(project / "outputs" / "truth_first_annotation_v3_1_multicompartment" / dataset / f"{dataset}_edge_transitions_v3_1.csv")
    old = old_nodes[["node", "major_compartment", "major_subtype", "functional_state", "identity_confidence", "state_confidence", "identity_visualizable", "state_visualizable", "full_label_visualizable", "visualization_tier", "small_metacell"]].rename(columns={c: f"v3_1_{c}" for c in old_nodes.columns if c != "node"})
    selected = ["node", "major_compartment", "major_subtype", "functional_state", "identity_confidence", "state_confidence", "identity_visualizable", "state_visualizable", "full_label_visualizable", "visualization_tier", "small_metacell", "identity_resolution_mode", "mixed_evidence_mode", "state_composite_support_complete", "state_composite_attempted"]
    new = nodes[selected].rename(columns={c: f"v3_2_{c}" for c in selected if c != "node"})
    comp = old.merge(new, on="node", how="outer", validate="one_to_one")
    old_major_map = {
        "Epithelial-like": "Epithelial", "Myeloid-like": "Myeloid",
        "T/NK-like": "T_NK", "B/plasma-like": "B_PLASMA",
        "Fibroblast/stromal-like": "Stromal", "Endothelial-like": "Endothelial",
        "Mast cell-like": "Mast", "Perivascular/smooth-muscle-like": "Perivascular",
        "Mixed-compartment-like": "Mixed", "Unresolved-like": "Unresolved",
    }
    comp["v3_1_major_compartment_normalized"] = comp.v3_1_major_compartment.map(old_major_map).fillna(comp.v3_1_major_compartment)
    comp["v3_2_major_compartment_normalized"] = comp.v3_2_major_compartment
    comp["change_reason"] = comp.apply(lambda r: ";".join([
        x for x, yes in [
            ("identity_changed", r.v3_1_major_compartment_normalized != r.v3_2_major_compartment_normalized),
            ("state_changed", r.v3_1_functional_state != r.v3_2_functional_state),
            ("small_n_confidence_downgrade", bool(r.v3_2_small_metacell) and (r.v3_1_identity_confidence == "high" or r.v3_1_state_confidence == "high") and (r.v3_2_identity_confidence != "high" and r.v3_2_state_confidence != "high")),
            ("visualization_changed", bool(r.v3_1_full_label_visualizable) != bool(r.v3_2_full_label_visualizable)),
            ("compound_rejected", bool(r.v3_2_state_composite_attempted) and not bool(r.v3_2_state_composite_support_complete)),
        ] if yes
    ]) or "no_material_change", axis=1)
    comp.to_csv(out / f"{dataset}_v3_1_vs_v3_2_node_comparison.csv", index=False, encoding="utf-8-sig")
    comp[comp.v3_1_major_compartment_normalized != comp.v3_2_major_compartment_normalized].to_csv(out / f"{dataset}_identity_changes_v3_2.csv", index=False, encoding="utf-8-sig")
    comp[comp.v3_1_functional_state != comp.v3_2_functional_state].to_csv(out / f"{dataset}_state_changes_v3_2.csv", index=False, encoding="utf-8-sig")
    mixed_nodes = comp[(comp.v3_1_major_compartment.isin(["Mixed-compartment-like", "Unresolved-like"])) | (comp.v3_2_major_compartment.isin(["Mixed", "Unresolved"]))]
    mixed_nodes.merge(purity, on="node", how="left").to_csv(out / f"{dataset}_mixed_decomposition_changes_v3_2.csv", index=False, encoding="utf-8-sig")
    comp[(comp.v3_1_functional_state.str.contains(";", na=False)) | (comp.v3_2_functional_state.str.contains(";", na=False)) | comp.v3_2_state_composite_attempted.astype(bool)].to_csv(out / f"{dataset}_compound_changes_v3_2.csv", index=False, encoding="utf-8-sig")
    edge_compare = pd.DataFrame({"source": edges.source, "target": edges.target, "v3_2_transition_resolution_mode": edges.transition_resolution_mode, "v3_2_transition_visualizable": edges.transition_visualizable})
    if not old_edges.empty:
        old_edge = old_edges.rename(columns={"transition_type": "v3_1_transition_type", "transition_interpretation": "v3_1_transition_interpretation"})
        edge_compare = edge_compare.merge(old_edge[[c for c in ["source", "target", "v3_1_transition_type", "v3_1_transition_interpretation"] if c in old_edge]], on=["source", "target"], how="left")
    edge_compare.to_csv(out / f"{dataset}_transition_reliability_changes_v3_2.csv", index=False, encoding="utf-8-sig")
    comp[(comp.v3_1_visualization_tier != comp.v3_2_visualization_tier) | (comp.v3_1_full_label_visualizable != comp.v3_2_full_label_visualizable)].to_csv(out / f"{dataset}_visualization_readiness_changes_v3_2.csv", index=False, encoding="utf-8-sig")


def annotate(
    project: Path,
    dataset: str,
    output_root: Path,
    n_bootstrap: int = BOOTSTRAP_N,
    *,
    tree_path: Path | None = None,
    run_dir: Path | None = None,
    structure_only: bool = False,
    skip_v31_comparison: bool = False,
) -> dict[str, Any]:
    if dataset not in DATASETS and not structure_only:
        raise ValueError(f"V3.2 refuses non-target dataset {dataset}")
    if structure_only and tree_path is None:
        raise ValueError("structure-only annotation requires an explicit --tree-path")
    if not structure_only and tree_path is not None:
        raise ValueError("external tree paths are permitted only with --structure-only")
    edges, tree_nodes, frozen = read_tree(project, dataset, tree_path=tree_path)
    context = load_dataset_context(project, dataset, tree_nodes, run_dir=run_dir)
    if set(tree_nodes) - set(context["mc_ids"]):
        raise ValueError(f"{dataset}: frozen tree node missing from mapping")
    identity_scores, ubiquitous = compute_all_identity_scores(context)
    all_identity = {mc: resolve_major(identity_scores[mc]) for mc in context["mc_ids"]}
    purity_rows = []
    tree_identity: dict[str, dict[str, Any]] = {}
    for node in tree_nodes:
        purity = cell_level_purity(node, all_identity[node], context, ubiquitous)
        purity_rows.append(purity)
        identity = finalize_tree_identity(node, all_identity[node], purity, identity_scores[node], context)
        identity["metacell_n_cells"] = int(context["mc_counts"][node])
        tree_identity[node] = identity
    # Use all metacells for lineage-compatible calibration. Tree-only labels are
    # substituted only for final tree output, not for construction of pools.
    state_scores, pools = compute_state_scores(context, all_identity)
    tree_reference_counts = Counter(x["state_family"] for x in tree_identity.values() if x["major_compartment"] not in {"Mixed", "Unresolved"})
    tree_state = {node: resolve_state(node, tree_identity[node], state_scores[node], tree_reference_counts) for node in tree_nodes}
    labels: dict[str, dict[str, Any]] = {}
    stability_rows, threshold_rows, loco_rows = [], [], []
    for i, node in enumerate(tree_nodes):
        label = {**tree_identity[node], **tree_state[node]}
        stability, thresholds, loco = stability_audits(node, label, label, context, n_bootstrap, 32000 + i)
        apply_stability_and_visualization(label, stability)
        label["display_label"] = label["major_subtype"] if label["functional_state"] == "baseline-like" else f"{label['major_subtype']} | {label['functional_state']}"
        label["matched_markers"] = ";".join(sorted(set(filter(None, (label["major_identity_markers"] + ";" + label["state_markers"]).split(";")))))
        label["n_markers_present"] = len(label["matched_markers"].split(";")) if label["matched_markers"] else 0
        label["overall_confidence"] = label["full_label_confidence"]
        label["annotation_source"] = "V3.2 expression evidence only; orthogonal metadata excluded from label generation"
        label["expression_source"] = context["expression_source"]
        label["count_source"] = context["count_source"]
        label["tree_source"] = str(frozen["tree_path"])
        label["tree_fingerprint"] = frozen["verified_fingerprint"]
        label["tree_validation_status"] = frozen.get("tree_validation_status", "FROZEN_TRUTH_FIRST_TREE")
        label["trajectory_interpretation_allowed"] = not structure_only
        label["shared_node_annotation_key"] = node
        labels[node] = label
        stability_rows.append(stability); threshold_rows.extend(thresholds); loco_rows.extend(loco)
    node_df = pd.DataFrame([labels[n] for n in tree_nodes]).sort_values("node")
    purity_df = pd.DataFrame(purity_rows).sort_values("node")
    mixed_df = purity_df[purity_df.node.isin(node_df[node_df.major_compartment.isin(["Mixed", "Unresolved"])].node)].copy()
    edge_df = build_edge_outputs(edges, labels, identity_scores, state_scores)
    if structure_only and not edge_df.empty:
        edge_df["transition_visualizable"] = False
        edge_df["transition_resolution_mode"] = "STRUCTURE_ONLY_UNVALIDATED_TREE"
        edge_df["transition_confidence"] = "low"
        edge_df["transition_interpretation"] = "unvalidated candidate structure; no biological transition or progression claim"
        edge_df["edge_truth_gate_pass"] = False
    concordance = orthogonal_concordance(dataset, labels, context)
    discordance = concordance[~concordance.concordant.astype(bool)].copy()
    state_audit_rows = []
    identity_audit_rows = []
    for node in tree_nodes:
        for program, row in identity_scores[node].items():
            identity_audit_rows.append({**row, "final_major_compartment": labels[node]["major_compartment"], "identity_resolution_mode": labels[node]["identity_resolution_mode"]})
        for program, row in state_scores[node].items():
            state_audit_rows.append({**row, "final_functional_state": labels[node]["functional_state"]})
    state_audit = pd.DataFrame(state_audit_rows)
    identity_audit = pd.DataFrame(identity_audit_rows)
    semantic_counts = semantic_qc_counts(node_df)
    state_unavailable = semantic_counts["n_state_unavailable"]
    semicolon_count = semantic_counts["n_compound_states"]
    incomplete_semicolon = int((node_df.functional_state.str.contains(";", regex=False) & ~node_df.state_composite_support_complete.astype(bool)).sum())
    guardrail = incomplete_semicolon + int(((node_df.functional_state == "baseline-like") & (node_df.state_program_availability_status == "UNAVAILABLE")).sum())
    discordance_fraction = float((~concordance.concordant.astype(bool)).mean())
    identity_fraction = float(node_df.identity_visualizable.mean())
    state_fraction = float(node_df.state_visualizable.mean())
    full_fraction = float(node_df.full_label_visualizable.mean())
    transition_fraction = float(edge_df.transition_visualizable.mean()) if len(edge_df) else 0.0
    roots = sorted(set(edges.root_id))
    root_rows = []
    for root in roots:
        label = labels[root]
        purity = purity_df[purity_df.node == root].iloc[0]
        reliable = bool(label["identity_visualizable"] and label["identity_stability"] >= 0.80 and label["metacell_n_cells"] >= 10)
        root_rows.append({
            "dataset": dataset, "root": root, "n_cells": label["metacell_n_cells"],
            "identity_evidence": f"{label['identity_gated_top1_program']}:{label['identity_gated_top1_score']:.4f}; markers={label['major_identity_markers']}",
            "state_evidence": f"{label['functional_state']}:{label['state_top1_score']:.4f}; markers={label['state_markers']}",
            "panel_coverage": identity_scores[root][label["identity_gated_top1_program"]]["program_availability_status"] if label["identity_gated_top1_program"] else "INSUFFICIENT_PANEL",
            "purity": purity.metacell_purity, "bootstrap_stability": label["identity_stability"],
            "root_annotation_reliable": reliable,
            "root_interpretation_allowed": reliable and label["visualization_tier"] != "STRUCTURE_ONLY_REVIEW" and not structure_only,
            "tree_validation_status": frozen.get("tree_validation_status", "FROZEN_TRUTH_FIRST_TREE"),
        })
    root_df = pd.DataFrame(root_rows)
    root_reliable = bool(root_df.root_annotation_reliable.all()) if len(root_df) else False
    longest = longest_reliable_segment(edges, labels)
    if structure_only:
        trajectory_readiness = "STRUCTURE_ONLY_UNVALIDATED_TREE"
    elif full_fraction >= 0.50 and transition_fraction >= 0.40 and root_reliable:
        trajectory_readiness = "READY_FOR_CAUTIOUS_INTERPRETATION"
    elif longest >= 3:
        trajectory_readiness = "PARTIAL_SEGMENTS_ONLY"
    elif identity_fraction >= 0.25:
        trajectory_readiness = "IDENTITY_CONTEXT_ONLY"
    elif state_fraction >= 0.25:
        trajectory_readiness = "STATE_CONTEXT_ONLY"
    elif identity_fraction == 0 and state_fraction == 0:
        trajectory_readiness = "STRUCTURE_ONLY"
    else:
        trajectory_readiness = "INSUFFICIENT_LABEL_COVERAGE"
    annotation_status = "INSUFFICIENT" if discordance_fraction >= 0.90 else ("VERY_LIMITED" if discordance_fraction >= 0.70 or full_fraction < 0.10 else ("LIMITED" if discordance_fraction >= 0.30 or full_fraction < 0.50 else "ADEQUATE"))
    visualization_readiness = "FULL_LABEL_READY" if full_fraction >= 0.50 else ("PARTIAL_LABEL_READY" if identity_fraction > 0 or state_fraction > 0 else "STRUCTURE_ONLY")
    shared_inconsistency = count_shared_node_inconsistency(node_df)
    qc = {
        "dataset": dataset, "version": VERSION, "n_nodes": len(node_df), "n_edges": len(edge_df),
        "tree_fingerprint_match": True, "tree_fingerprint": frozen["verified_fingerprint"],
        "raw_h5ad_used": True, "raw_h5ad_path": str(context["raw_path"]), "expression_source": context["expression_source"],
        "count_source": context["count_source"], "static_marker_fallback": False,
        "all_metacell_reference_n": context["n_metacells"], "calibration_reference_counts": {k: len(v) for k, v in pools.items()},
        "n_identity_resolved": int(node_df.identity_resolution_mode.isin(["resolved_single", "resolved_dominant"]).sum()),
        "n_identity_mixed_supported": int((node_df.identity_resolution_mode == "mixed_supported").sum()),
        "n_identity_unresolved": int(node_df.identity_resolution_mode.str.startswith("unresolved").sum()),
        "n_identity_unresolved_insufficient_panel": int((node_df.identity_resolution_mode == "unresolved_insufficient_panel").sum()),
        "n_state_resolved": int((~node_df.functional_state.isin(["baseline-like", "state-unavailable", "state-unresolved"])).sum()),
        "n_state_baseline": int((node_df.functional_state == "baseline-like").sum()),
        "n_state_unresolved": int((node_df.functional_state == "state-unresolved").sum()),
        "n_state_unavailable": state_unavailable,
        "n_compound_states": semicolon_count, "n_compound_states_rejected": semantic_counts["n_compound_states_rejected"],
        "small_metacell_count": int(node_df.small_metacell.sum()), "very_small_metacell_count": int(node_df.very_small_metacell.sum()),
        "small_metacell_high_identity_count": int((node_df.small_metacell & (node_df.identity_confidence == "high")).sum()),
        "small_metacell_high_state_count": int((node_df.small_metacell & (node_df.state_confidence == "high")).sum()),
        "identity_visualizable_count": int(node_df.identity_visualizable.sum()), "state_visualizable_count": int(node_df.state_visualizable.sum()),
        "full_label_visualizable_count": int(node_df.full_label_visualizable.sum()), "transition_visualizable_count": int(edge_df.transition_visualizable.sum()),
        "identity_visualizable_fraction": identity_fraction, "state_visualizable_fraction": state_fraction,
        "full_label_visualizable_fraction": full_fraction, "transition_visualizable_fraction": transition_fraction,
        "root_annotation_reliable": root_reliable, "longest_reliable_connected_segment": longest,
        "metadata_discordance_count": len(discordance), "metadata_discordance_fraction": discordance_fraction,
        "guardrail_violations": guardrail, "shared_node_inconsistency": shared_inconsistency,
        "pipeline_integrity_status": "PASS" if guardrail == 0 and shared_inconsistency == 0 else "FAIL",
        "annotation_evidence_status": annotation_status,
        "visualization_readiness": visualization_readiness,
        "trajectory_interpretation_readiness": trajectory_readiness,
        "metadata_used_for_label_generation": False,
        "tree_validation_status": frozen.get("tree_validation_status", "FROZEN_TRUTH_FIRST_TREE"),
        "structure_only_mode": structure_only,
        "trajectory_claim_allowed": not structure_only,
    }
    out = output_root / dataset
    out.mkdir(parents=True, exist_ok=True)
    node_df.to_csv(out / f"{dataset}_node_annotations_v3_2.csv", index=False, encoding="utf-8-sig")
    identity_audit.to_csv(out / f"{dataset}_identity_score_audit_v3_2.csv", index=False, encoding="utf-8-sig")
    state_audit.to_csv(out / f"{dataset}_state_score_audit_v3_2.csv", index=False, encoding="utf-8-sig")
    state_audit.to_csv(out / f"{dataset}_program_score_decomposition_v3_2.csv", index=False, encoding="utf-8-sig")
    purity_df.to_csv(out / f"{dataset}_metacell_compartment_purity_v3_2.csv", index=False, encoding="utf-8-sig")
    mixed_df.to_csv(out / f"{dataset}_mixed_compartment_decomposition_v3_2.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(stability_rows).to_csv(out / f"{dataset}_annotation_bootstrap_stability_v3_2.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(threshold_rows).to_csv(out / f"{dataset}_threshold_sensitivity_audit_v3_2.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(loco_rows).to_csv(out / f"{dataset}_leave_one_core_marker_out_v3_2.csv", index=False, encoding="utf-8-sig")
    edge_df.to_csv(out / f"{dataset}_edge_transitions_v3_2.csv", index=False, encoding="utf-8-sig")
    root_df.to_csv(out / f"{dataset}_root_annotation_audit_v3_2.csv", index=False, encoding="utf-8-sig")
    concordance.to_csv(out / f"{dataset}_orthogonal_compartment_concordance_v3_2.csv", index=False, encoding="utf-8-sig")
    discordance.to_csv(out / f"{dataset}_orthogonal_compartment_discordance_review.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([qc]).to_csv(out / f"{dataset}_annotation_qc_v3_2.csv", index=False, encoding="utf-8-sig")
    (out / f"{dataset}_annotation_qc_v3_2.json").write_text(json.dumps(qc, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    if not skip_v31_comparison:
        compare_v31(project, dataset, node_df, purity_df, edge_df, out)
    (out / f"{dataset}_annotation_run_v3_2.log").write_text(json.dumps({"dataset": dataset, "version": VERSION, "tree_fingerprint": frozen["verified_fingerprint"], "expression_source": context["expression_source"], "count_source": context["count_source"], "metadata_used_for_labels": False, "outputs": [str(p) for p in sorted(out.iterdir())]}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return qc


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", default=Path(__file__).resolve().parents[2])
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output-root", default="outputs/truth_first_annotation_v3_2_multicompartment")
    parser.add_argument("--bootstrap-n", type=int, default=BOOTSTRAP_N)
    parser.add_argument("--tree-path", default=None, help="Explicit candidate edge table; allowed only in structure-only mode.")
    parser.add_argument("--run-dir", default=None, help="Explicit tree-run directory containing mapping and metacell summary.")
    parser.add_argument("--structure-only", action="store_true", help="Annotate candidate nodes while prohibiting trajectory claims.")
    parser.add_argument("--skip-v31-comparison", action="store_true")
    args = parser.parse_args()
    project = Path(args.project_root).resolve()
    out = (project / args.output_root).resolve()
    out.mkdir(parents=True, exist_ok=True)
    print(json.dumps(annotate(
        project,
        args.dataset,
        out,
        args.bootstrap_n,
        tree_path=Path(args.tree_path) if args.tree_path else None,
        run_dir=Path(args.run_dir) if args.run_dir else None,
        structure_only=args.structure_only,
        skip_v31_comparison=args.skip_v31_comparison,
    ), ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
