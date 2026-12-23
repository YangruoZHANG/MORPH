#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Evidence-first multi-compartment annotation for frozen v7.4.3.2 trees.

This module never rebuilds a tree. It verifies the recorded frozen-tree
fingerprint, reads the real raw-cell h5ad and current cell-to-metacell mapping,
and emits node identity, functional-state, edge-transition, guardrail and QC
audits. Structural position is used only for trajectory membership/order; it
never determines identity or state.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import anndata as ad
import numpy as np
import pandas as pd


IDENTITY_PROGRAMS: dict[str, set[str]] = {
    "Epithelial-like": {"EPCAM", "KRT8", "KRT18", "KRT19", "KRT7", "KRT5", "KRT14", "KRT17", "MUC1", "KRT4", "KRT13"},
    "Tumor epithelial-like": {"EPCAM", "KRT19", "MUC1", "MSLN", "CEACAM5", "CEACAM6", "KRT8", "KRT18", "MUC20", "WFDC2"},
    "Myeloid-like": {"LST1", "TYROBP", "FCER1G", "AIF1", "CTSS", "LILRB1", "SPI1", "CYBA"},
    "Monocyte-like": {"LST1", "CTSS", "FCN1", "S100A8", "S100A9", "LYZ", "LGALS3", "VCAN", "CTSD"},
    "Macrophage-like": {"C1QA", "C1QB", "C1QC", "APOC1", "APOE", "CD68", "MSR1", "MARCO", "MRC1", "CSF1R"},
    "Dendritic-like": {"FCER1A", "CLEC10A", "CD1C", "CLEC9A", "IRF8", "GZMB", "CCL22", "CD74", "HLA-DRA"},
    "T/NK-like": {"CD3D", "CD3E", "CD3G", "TRAC", "CD2", "NKG7", "GNLY", "KLRD1", "TYROBP", "FCER1G"},
    "T cell-like": {"CD3D", "CD3E", "CD3G", "TRAC", "TRBC1", "TRBC2", "CD2"},
    "CD4 T-like": {"CD3D", "CD3E", "TRAC", "CD2", "CD4", "IL7R", "LTB"},
    "CD8 T-like": {"CD3D", "CD3E", "TRAC", "CD2", "CD8A", "CD8B", "CCL5"},
    "NK-like": {"NKG7", "GNLY", "KLRD1", "FCER1G", "TYROBP", "TRAC"},
    "B cell-like": {"MS4A1", "CD79A", "CD79B", "CD74", "HLA-DRA", "CD37", "CD22", "CD19"},
    "Plasma cell-like": {"MZB1", "JCHAIN", "SDC1", "XBP1", "IGKC", "IGLC1", "IGHG1"},
    "Fibroblast/stromal-like": {"COL1A1", "COL1A2", "COL3A1", "DCN", "LUM", "PDGFRA", "FAP", "CFD", "COL6A1"},
    "Endothelial-like": {"PECAM1", "VWF", "KDR", "EMCN", "ESAM", "RAMP2", "ENG", "PLVAP", "KDR"},
    "Mast cell-like": {"KIT", "TPSAB1", "TPSB2", "HDC", "MS4A2", "CPA3", "GATA2"},
    "Perivascular/smooth-muscle-like": {"ACTA2", "TAGLN", "RGS5", "PDGFRB", "CSPG4", "MCAM", "MYH11", "DES"},
}

COMPARTMENT_PROGRAMS: dict[str, set[str]] = {
    "Epithelial-like": IDENTITY_PROGRAMS["Epithelial-like"] | {"MUC1", "KRT19"},
    "Myeloid-like": IDENTITY_PROGRAMS["Myeloid-like"] | IDENTITY_PROGRAMS["Monocyte-like"] | IDENTITY_PROGRAMS["Macrophage-like"] | IDENTITY_PROGRAMS["Dendritic-like"],
    "T/NK-like": IDENTITY_PROGRAMS["T/NK-like"] | IDENTITY_PROGRAMS["T cell-like"] | IDENTITY_PROGRAMS["NK-like"],
    "B/plasma-like": IDENTITY_PROGRAMS["B cell-like"] | IDENTITY_PROGRAMS["Plasma cell-like"],
    "Fibroblast/stromal-like": IDENTITY_PROGRAMS["Fibroblast/stromal-like"],
    "Endothelial-like": IDENTITY_PROGRAMS["Endothelial-like"],
    "Mast cell-like": IDENTITY_PROGRAMS["Mast cell-like"],
    "Perivascular/smooth-muscle-like": IDENTITY_PROGRAMS["Perivascular/smooth-muscle-like"],
}

STATE_PROGRAMS: dict[str, set[str]] = {
    "proliferating": {"MKI67", "TOP2A", "UBE2C", "STMN1", "BIRC5", "TYMS", "CENPF", "PCNA"},
    "activated/inflammatory-like": {"IL1B", "TNF", "CXCL8", "NFKBIA", "JUN", "FOS", "CCL2", "CCL3", "CCL4", "S100A8", "S100A9"},
    "interferon-responsive": {"ISG15", "IFIT1", "IFIT2", "IFIT3", "MX1", "OAS1", "IFITM1", "IFITM3", "STAT1"},
    "antigen-presentation-high": {"HLA-DRA", "HLA-DPA1", "HLA-DPB1", "CD74", "HLA-DQB1", "HLA-DQA1", "B2M", "HLA-DRB1"},
    "cytotoxic": {"NKG7", "GNLY", "PRF1", "GZMB", "GZMK", "CCL5", "GZMA"},
    "checkpoint-associated": {"PDCD1", "LAG3", "TIGIT", "CTLA4", "TOX", "HAVCR2", "ENTPD1"},
    "regulatory-like": {"FOXP3", "IL2RA", "CTLA4", "IKZF2", "TIGIT"},
    "hypoxia-associated": {"CA9", "VEGFA", "HIF1A", "LDHA", "ADM", "BNIP3", "EGLN3"},
    "glycolysis-associated": {"ENO1", "LDHA", "ALDOA", "PKM", "PGK1", "PFKP", "SLC2A1", "GPI"},
    "EMT-like": {"VIM", "SNAI1", "SNAI2", "ZEB1", "ZEB2", "CDH2", "FN1", "MMP2", "COL1A1"},
    "angiogenesis-associated": {"KDR", "EMCN", "PECAM1", "VWF", "ANGPT2", "ESM1", "RAMP2", "PLVAP"},
    "macrophage-inflammatory-like": {"IL1B", "TNF", "CXCL8", "CCL2", "CCL3", "S100A8", "S100A9", "FCN1"},
    "macrophage-repair-like": {"MRC1", "CD163", "MSR1", "C1QC", "APOC1", "TGFB1", "VSIG4", "MARCO"},
    "memory-like": {"IL7R", "CCR7", "SELL", "TCF7", "LEF1", "MAL", "LTB"},
}

STATE_FAMILY = {
    "T/NK-like": "T_NK", "B/plasma-like": "B_PLASMA", "Myeloid-like": "MYELOID",
    "Epithelial-like": "EPITHELIAL_STROMAL", "Fibroblast/stromal-like": "EPITHELIAL_STROMAL",
    "Endothelial-like": "EPITHELIAL_STROMAL", "Perivascular/smooth-muscle-like": "EPITHELIAL_STROMAL",
    "Mast cell-like": "BROAD", "Mixed-compartment-like": "BROAD", "Unresolved-like": "BROAD",
}
STATE_ALLOWED = {
    "T_NK": set(STATE_PROGRAMS),
    "B_PLASMA": {"proliferating", "activated/inflammatory-like", "interferon-responsive", "antigen-presentation-high", "hypoxia-associated", "glycolysis-associated"},
    "MYELOID": {"proliferating", "activated/inflammatory-like", "interferon-responsive", "antigen-presentation-high", "hypoxia-associated", "glycolysis-associated", "macrophage-inflammatory-like", "macrophage-repair-like", "angiogenesis-associated"},
    "EPITHELIAL_STROMAL": {"proliferating", "activated/inflammatory-like", "interferon-responsive", "antigen-presentation-high", "hypoxia-associated", "glycolysis-associated", "EMT-like", "angiogenesis-associated"},
    "BROAD": {"proliferating", "activated/inflammatory-like", "interferon-responsive", "hypoxia-associated", "glycolysis-associated"},
}
TNK_SUBTYPES = {"T/NK-like", "T cell-like", "CD4 T-like", "CD8 T-like", "NK-like"}
BPLASMA_SUBTYPES = {"B cell-like", "Plasma cell-like"}
MYELOID_SUBTYPES = {"Myeloid-like", "Monocyte-like", "Macrophage-like", "Dendritic-like"}
STROMAL_SUBTYPES = {"Epithelial-like", "Tumor epithelial-like", "Fibroblast/stromal-like", "Endothelial-like", "Perivascular/smooth-muscle-like"}
CHECKPOINT_CORE = {"PDCD1", "LAG3", "TIGIT", "CTLA4", "TOX", "HAVCR2"}
CYTOTOXIC_CORE = {"NKG7", "GNLY", "PRF1", "GZMB", "CCL5"}


def norm_gene(value: object) -> str:
    return re.sub(r"[^A-Z0-9_-]", "", str(value).strip().upper())


def norm_id(value: object) -> str:
    text = str(value).strip()
    text = text.replace("MC_", "MC")
    return text if text.startswith("MC") else f"MC{int(float(text)):04d}"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path, low_memory=False)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def score_program(values: dict[str, float], detection: dict[str, float], percentiles: dict[str, float], markers: set[str], min_detection: float = 0.05) -> dict[str, Any]:
    available = sorted(g for g in markers if g in values)
    matched = sorted(g for g in available if values[g] > 0 and detection.get(g, 0.0) >= min_detection)
    score = float(np.mean([percentiles.get(g, 0.0) for g in matched]) * np.sqrt(len(matched) / len(available))) if matched else 0.0
    return {"score": score, "matched": matched, "available": available, "n_hits": len(matched), "marker_fraction": float(len(matched) / len(available)) if available else 0.0}


def percentile_by_pool(values_by_node: dict[str, dict[str, float]], pool: list[str]) -> dict[str, dict[str, float]]:
    genes = sorted(set().union(*(values_by_node[n].keys() for n in pool))) if pool else []
    result = {n: {} for n in values_by_node}
    for gene in genes:
        arr = np.asarray([values_by_node[n].get(gene, 0.0) for n in pool], dtype=float)
        order = np.sort(arr)
        for n, value in values_by_node.items():
            left = np.searchsorted(order, value.get(gene, 0.0), side="left")
            right = np.searchsorted(order, value.get(gene, 0.0), side="right")
            result[n][gene] = float((left + right - 1) / max(2 * (len(arr) - 1), 1)) if len(arr) > 1 else 0.0
    return result


def load_cellmarker(marker_path: Path) -> dict[str, set[str]]:
    table = pd.read_excel(marker_path, sheet_name=0, usecols=["cell_name", "marker", "Symbol"])
    table["_label"] = table["cell_name"].fillna("").astype(str).str.strip()
    symbol = table["Symbol"].map(norm_gene)
    fallback = table["marker"].map(norm_gene)
    table["_gene"] = symbol.where(symbol.str.len() > 0, fallback)
    table = table[(table["_label"] != "") & (table["_gene"] != "")]
    return {str(label): set(group["_gene"]) for label, group in table.groupby("_label") if len(set(group["_gene"])) >= 2}


def load_expression(project: Path, dataset: str, nodes: list[str], markers: set[str]) -> dict[str, Any]:
    raw_path = project / "data" / "raw_cell_dense_embedding_bundle" / dataset / "raw_cells.h5ad"
    run_dir = project / "outputs" / "tme_v7_4_3_2_full_run" / dataset
    mapping_path = run_dir / "cell_to_metacell_mapping.csv"
    summary_path = run_dir / "metacell_summary.csv"
    raw = ad.read_h5ad(raw_path, backed="r")
    mapping = read_csv(mapping_path,).sort_values("cell_index").reset_index(drop=True)
    mapping["metacell_id"] = mapping["metacell_id"].map(norm_id)
    if len(mapping) != raw.n_obs or not np.array_equal(mapping.cell_index.to_numpy(), np.arange(raw.n_obs)):
        raise ValueError(f"{dataset}: cell_to_metacell_mapping.csv is not aligned to raw_cells.h5ad")
    summary = read_csv(summary_path)
    summary["metacell_id"] = summary["metacell_id"].map(norm_id)
    summary = summary.drop_duplicates("metacell_id").set_index("metacell_id", drop=False)
    mc_ids = sorted(mapping.metacell_id.unique())
    mc_index = {mc: i for i, mc in enumerate(mc_ids)}
    codes = mapping.metacell_id.map(mc_index).to_numpy(dtype=int)
    raw_genes = [norm_gene(g) for g in raw.var_names]
    gene_to_idx: dict[str, int] = {}
    for i, gene in enumerate(raw_genes):
        gene_to_idx.setdefault(gene, i)
    selected_genes = sorted(g for g in markers if g in gene_to_idx)
    indices = [gene_to_idx[g] for g in selected_genes]
    n_mc = len(mc_ids)
    sums = np.zeros((n_mc, len(selected_genes)), dtype=np.float64)
    detected = np.zeros_like(sums)
    cell_detected = np.zeros(len(selected_genes), dtype=np.int64)
    for start in range(0, raw.n_obs, 5000):
        stop = min(start + 5000, raw.n_obs)
        block = raw.X[start:stop, indices]
        dense = np.asarray(block.toarray() if hasattr(block, "toarray") else block, dtype=np.float32)
        positive = dense > 0
        np.add.at(sums, codes[start:stop], dense)
        np.add.at(detected, codes[start:stop], positive)
        cell_detected += positive.sum(axis=0).astype(np.int64)
    mc_counts = np.bincount(codes, minlength=n_mc).astype(np.int64)
    means = sums / np.maximum(mc_counts[:, None], 1)
    det_frac = detected / np.maximum(mc_counts[:, None], 1)
    gene_position = {g: i for i, g in enumerate(selected_genes)}
    node_index = {node: mc_index[node] for node in nodes if node in mc_index}
    node_values = {node: {g: float(means[i, gene_position[g]]) for g in selected_genes} for node, i in node_index.items()}
    node_detection = {node: {g: float(det_frac[i, gene_position[g]]) for g in selected_genes} for node, i in node_index.items()}
    cell_fraction = {g: float(cell_detected[i] / raw.n_obs) for i, g in enumerate(selected_genes)}
    mc_detected = {g: int((detected[:, i] > 0).sum()) for i, g in enumerate(selected_genes)}
    return {"raw_path": raw_path, "mapping_path": mapping_path, "summary_path": summary_path, "n_cells": int(raw.n_obs), "n_metacells": n_mc, "mc_ids": mc_ids, "mc_counts": dict(zip(mc_ids, mc_counts.astype(int))), "selected_genes": selected_genes, "cell_fraction": cell_fraction, "mc_detected": mc_detected, "node_values": node_values, "node_detection": node_detection, "summary": summary}


def broad_family_scores(values: dict[str, float], detection: dict[str, float], percentiles: dict[str, float]) -> dict[str, dict[str, Any]]:
    return {family: score_program(values, detection, percentiles, markers) for family, markers in COMPARTMENT_PROGRAMS.items()}


def choose_identity(node: str, values: dict[str, float], detection: dict[str, float], percentiles: dict[str, float]) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    broad = broad_family_scores(values, detection, percentiles)
    broad_rank = sorted(broad.items(), key=lambda x: (-x[1]["score"], -x[1]["n_hits"], x[0]))
    top_family, top_result = broad_rank[0]
    second_score = broad_rank[1][1]["score"] if len(broad_rank) > 1 else 0.0
    broad_gate = top_result["n_hits"] >= 2 and top_result["score"] >= 0.18
    cross_conflict = bool(broad_gate and broad_rank[1][1]["n_hits"] >= 2 and second_score >= 0.18 and top_result["score"] - second_score < 0.08)
    major = "Mixed-compartment-like" if cross_conflict else (top_family if broad_gate else "Unresolved-like")
    family = "BROAD" if major in {"Mixed-compartment-like", "Unresolved-like"} else STATE_FAMILY[major]
    subtype_pool = {
        "Epithelial-like": {"Epithelial-like", "Tumor epithelial-like"},
        "Myeloid-like": MYELOID_SUBTYPES,
        "T/NK-like": TNK_SUBTYPES,
        "B/plasma-like": BPLASMA_SUBTYPES,
        "Fibroblast/stromal-like": {"Fibroblast/stromal-like"},
        "Endothelial-like": {"Endothelial-like"},
        "Mast cell-like": {"Mast cell-like"},
        "Perivascular/smooth-muscle-like": {"Perivascular/smooth-muscle-like"},
    }.get(major, set())
    subtype_scores = {label: score_program(values, detection, percentiles, IDENTITY_PROGRAMS[label]) for label in subtype_pool}
    subtype_rank = sorted(subtype_scores.items(), key=lambda x: (-x[1]["score"], -x[1]["n_hits"], x[0]))
    chosen = subtype_rank[0] if subtype_rank else (major, {"score": 0.0, "matched": [], "available": [], "n_hits": 0, "marker_fraction": 0.0})
    if not broad_gate:
        subtype = "Unresolved-like"
    elif cross_conflict:
        subtype = "Mixed-compartment-like"
    elif chosen[1]["n_hits"] >= 2 and chosen[1]["score"] >= 0.18:
        subtype = chosen[0]
    else:
        subtype = major if major not in {"B/plasma-like", "T/NK-like"} else ("B cell-like" if major == "B/plasma-like" else "T/NK-like")
    identity_gap = float(chosen[1]["score"] - (subtype_rank[1][1]["score"] if len(subtype_rank) > 1 else 0.0))
    if subtype in {"Mixed-compartment-like", "Unresolved-like"}:
        identity_conf = "low"
    elif chosen[1]["n_hits"] >= 3 and chosen[1]["score"] >= 0.45 and identity_gap >= 0.10:
        identity_conf = "high"
    elif chosen[1]["n_hits"] >= 2 and chosen[1]["score"] >= 0.30 and identity_gap >= 0.06:
        identity_conf = "medium"
    else:
        identity_conf = "low"
    fallback: list[str] = []
    if not broad_gate: fallback.append("major compartment marker gate not met")
    if cross_conflict: fallback.append("top compartment scores are close; mixed label retained")
    if chosen[1]["n_hits"] < 3: fallback.append("subtype evidence is below three expressed markers")
    if identity_gap < 0.10: fallback.append("top identity scores are close")
    row = {"node": node, "major_compartment": major, "major_subtype": subtype, "identity_confidence": identity_conf, "identity_top1_score": float(chosen[1]["score"]), "identity_top2_score": float(subtype_rank[1][1]["score"] if len(subtype_rank) > 1 else 0.0), "identity_score_gap": identity_gap, "major_identity_markers": ";".join(chosen[1]["matched"]), "identity_n_markers_present": chosen[1]["n_hits"], "identity_fallback_reason": " | ".join(fallback), "cross_compartment_conflict": cross_conflict, "mixed_compartment": major == "Mixed-compartment-like", "state_family": family}
    score_rows = []
    for label, result in {**broad, **{f"subtype::{k}": v for k, v in subtype_scores.items()}}.items():
        score_rows.append({"node": node, "program": label, "score": result["score"], "n_markers_present": result["n_hits"], "n_available_markers": len(result["available"]), "marker_fraction": result["marker_fraction"], "matched_markers": ";".join(result["matched"]), "gate_pass": bool(result["n_hits"] >= 2 and result["score"] >= 0.18), "calibration_pool": "all_tree_nodes", "reference_n": np.nan})
    return row, score_rows, {"broad": broad, "rank": broad_rank}


def choose_state(node: str, identity: dict[str, Any], values: dict[str, float], detection: dict[str, float], percentiles: dict[str, float], calibration_pools: dict[str, list[str]]) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    family = identity["state_family"]
    pool_nodes = calibration_pools.get(family, []) or list(percentiles.keys())
    pool_pct = percentile_by_pool({node: values}, pool_nodes) if node not in pool_nodes else percentile_by_pool({n: values for n in pool_nodes}, pool_nodes)
    pct = pool_pct.get(node, percentiles)
    results: dict[str, dict[str, Any]] = {}
    for program, markers in STATE_PROGRAMS.items():
        results[program] = score_program(values, detection, pct, markers)
    allowed = STATE_ALLOWED.get(family, set(STATE_PROGRAMS))
    gated = {p: r for p, r in results.items() if p in allowed and r["n_hits"] >= 2 and r["score"] >= 0.35}
    tn_context = identity["major_subtype"] in TNK_SUBTYPES
    checkpoint = results["checkpoint-associated"]["n_hits"] >= 2 and results["checkpoint-associated"]["score"] >= 0.35 and tn_context
    cytotoxic = results["cytotoxic"]["n_hits"] >= 2 and results["cytotoxic"]["score"] >= 0.35 and tn_context
    regulatory = results["regulatory-like"]["n_hits"] >= 2 and results["regulatory-like"]["score"] >= 0.35 and tn_context
    if checkpoint and cytotoxic:
        chosen = ["exhausted-like"]
    elif checkpoint:
        chosen = ["checkpoint-associated"]
    elif cytotoxic:
        chosen = ["cytotoxic"]
    elif regulatory:
        chosen = ["regulatory-like"]
    else:
        eligible = sorted(gated.items(), key=lambda x: (-x[1]["score"], -x[1]["n_hits"], x[0]))
        chosen = [eligible[0][0]] if eligible else ["baseline-like"]
    if "proliferating" in gated and results["proliferating"]["score"] >= 0.50 and chosen != ["baseline-like"] and "proliferating" not in chosen:
        chosen = ["proliferating"] + chosen
    primary = chosen[-1]
    primary_result = results.get(primary, {"score": 0.0, "matched": [], "n_hits": 0, "available": []})
    state_conf = "high" if primary_result["n_hits"] >= 3 and primary_result["score"] >= 0.50 else ("medium" if primary_result["n_hits"] >= 2 and primary_result["score"] >= 0.35 else "low")
    forbidden = set()
    if not tn_context:
        forbidden |= {"checkpoint-associated", "cytotoxic", "regulatory-like", "exhausted-like"}
    if identity["major_subtype"] not in MYELOID_SUBTYPES:
        forbidden |= {"macrophage-inflammatory-like", "macrophage-repair-like"}
    if identity["major_subtype"] not in STROMAL_SUBTYPES:
        forbidden |= {"EMT-like", "angiogenesis-associated"}
    violations = sorted(s for s in chosen if s in forbidden)
    fallback = ""
    if violations:
        fallback = "guardrail removed incompatible state: " + ";".join(violations)
        chosen = ["baseline-like"]
    row = {"node": node, "functional_state": "; ".join(chosen), "state_confidence": state_conf, "state_top1_score": float(primary_result["score"]), "state_markers": ";".join(primary_result["matched"]), "state_n_markers_present": primary_result["n_hits"], "state_fallback_reason": fallback, "state_calibration_pool": family, "state_calibration_reference_n": len(pool_nodes), "state_guardrail_violation": bool(violations), "state_guardrail_violation_labels": ";".join(violations)}
    score_rows = []
    for program, result in results.items():
        score_rows.append({"node": node, "program": program, "score": result["score"], "n_markers_present": result["n_hits"], "n_available_markers": len(result["available"]), "marker_fraction": result["marker_fraction"], "matched_markers": ";".join(result["matched"]), "gate_pass": program in gated, "calibration_pool": family, "reference_n": len(pool_nodes), "compatibility_pass": program in allowed})
    return row, score_rows, {"results": results, "gated": gated}


def cellmarker_candidates(node: str, values: dict[str, float], detection: dict[str, float], percentiles: dict[str, float], registry: dict[str, set[str]], major: str) -> list[dict[str, Any]]:
    rows = []
    for label, genes in registry.items():
        result = score_program(values, detection, percentiles, genes)
        if result["n_hits"] >= 2:
            rows.append({"node": node, "cellmarker_label": label, "major_compartment_context": major, "candidate_score": result["score"], "n_database_markers": len(genes), "n_panel_markers": len(result["available"]), "n_markers_present": result["n_hits"], "matched_markers": ";".join(result["matched"]), "candidate_marker_set": ";".join(sorted(genes))})
    rows.sort(key=lambda r: (-r["candidate_score"], -r["n_markers_present"], r["cellmarker_label"]))
    return rows[:5]


def trajectory_outputs(edges: pd.DataFrame, labels: dict[str, dict[str, Any]], values: dict[str, dict[str, float]]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    node_rows: list[dict[str, Any]] = []
    edge_rows: list[dict[str, Any]] = []
    seq_rows: list[dict[str, Any]] = []
    for root_id, group in edges.groupby("root_id", sort=False):
        root_id = norm_id(root_id)
        g = group.drop_duplicates(["source_name", "target_name"]).copy()
        g["source_name"] = g["source_name"].map(norm_id)
        g["target_name"] = g["target_name"].map(norm_id)
        children: dict[str, list[str]] = defaultdict(list)
        parent: dict[str, str] = {}
        for row in g.itertuples():
            children[row.source_name].append(row.target_name)
            parent[row.target_name] = row.source_name
        nodes = {root_id} | set(g.source_name) | set(g.target_name)
        order = []
        queue = [root_id]
        while queue:
            node = queue.pop(0)
            if node in order: continue
            order.append(node)
            queue.extend(sorted(set(children.get(node, []))))
        order.extend(sorted(nodes - set(order)))
        depth = {root_id: 0}
        for node in order:
            if node in parent: depth[node] = depth.get(parent[node], 0) + 1
        order_map = {node: i + 1 for i, node in enumerate(order)}
        trajectory = f"Trajectory root {root_id}"
        for node in order:
            row = dict(labels[node])
            role = "ROOT" if node == root_id else ("TERMINAL" if len(set(children.get(node, []))) == 0 else ("BRANCH" if len(set(children.get(node, []))) > 1 else "INTERMEDIATE"))
            row.update({"trajectory": trajectory, "root_id": root_id, "tree_order": order_map[node], "tree_depth": depth.get(node, 0), "parent_node": parent.get(node, ""), "child_nodes": ";".join(sorted(set(children.get(node, [])))), "trajectory_role": role, "exploratory_small_tree": root_id == "MC0848"})
            node_rows.append(row)
        seq_rows.append({"trajectory": trajectory, "root_id": root_id, "n_nodes": len(order), "root_label": labels[root_id]["display_label"], "label_sequence": " -> ".join(labels[n]["display_label"] for n in order), "terminal_labels": "; ".join(sorted({labels[n]["display_label"] for n in order if len(set(children.get(n, []))) == 0}))})
        for row in g.itertuples():
            source, target = row.source_name, row.target_name
            source_label, target_label = labels[source], labels[target]
            identity_change = source_label["major_subtype"] != target_label["major_subtype"]
            state_change = source_label["functional_state"] != target_label["functional_state"]
            transition_type = "subtype_and_state_change" if identity_change and state_change else ("subtype_change" if identity_change else ("functional_state_change" if state_change else "state_maintenance"))
            child_markers = []
            if target in values and source in values:
                for gene in sorted(set(source_label.get("major_identity_markers", "").split(";") + target_label.get("major_identity_markers", "").split(";"))):
                    if gene and values[target].get(gene, 0.0) > values[source].get(gene, 0.0): child_markers.append(gene)
            edge_rows.append({"trajectory": trajectory, "root_id": root_id, "source": source, "target": target, "source_label": source_label["display_label"], "target_label": target_label["display_label"], "source_major_compartment": source_label["major_compartment"], "target_major_compartment": target_label["major_compartment"], "source_major_subtype": source_label["major_subtype"], "target_major_subtype": target_label["major_subtype"], "source_functional_state": source_label["functional_state"], "target_functional_state": target_label["functional_state"], "transition_type": transition_type, "transition_interpretation": f"evidence-based label comparison; {transition_type}; no tree position used to assign labels", "child_enriched_evidence_markers": ";".join(child_markers[:10]), "pseudotime_source": getattr(row, "pseudotime_source", np.nan), "pseudotime_target": getattr(row, "pseudotime_target", np.nan), "edge_confidence": getattr(row, "edge_confidence", np.nan), "edge_truth_gate_pass": getattr(row, "edge_truth_gate_pass", np.nan)})
    return pd.DataFrame(node_rows), pd.DataFrame(edge_rows), pd.DataFrame(seq_rows)


def write_code_audit(project: Path, out_root: Path, marker_registry: dict[str, set[str]]) -> None:
    old = project / "algorithm" / "标签" / "annotate_truth_first_metacells_detailed.py"
    repair = project / "algorithm" / "标签" / "repair_truth_first_annotation_v2_3_1.py"
    text = """# Existing annotation code audit

## Decision

The current `annotate_truth_first_metacells_detailed.py` and `repair_truth_first_annotation_v2_3_1.py` are not suitable as the primary annotation engine for the epithelial/myeloid-rich lung and melanoma trees, or for the mixed-compartment GSE245582 tree.

## Evidence from code

- The detailed annotator defines only T cell, CD4 T, CD8 T, NK, B and plasma identity programs and explicitly filters CellMarker candidates to lymphoid-like names.
- Its state registry is limited to activated, memory-like, cytotoxic, checkpoint-high, regulatory, proliferating and interferon-responsive; it has no explicit epithelial, myeloid, fibroblast/stromal, endothelial, mast, hypoxia, glycolysis, EMT, angiogenesis, or macrophage inflammatory/repair hierarchy.
- It carries a lymphoid default and the output plan describes the current trajectory nodes as lymphoid. That is an unsafe prior for epithelial/myeloid datasets.
- The v2.3.1 repair script repairs confidence/state/guardrails around the upstream identity call; its identity registry remains T/NK/B/plasma and therefore cannot add absent epithelial/myeloid/stromal/endothelial/mast identity evidence.
- The repair script is not run here and `repair_truth_first_annotation_v2_3_1.py` is not modified or overwritten. The frozen xenium_breast V2.3.1 output is outside this stage.

## Replacement policy

`annotate_truth_first_multicompartment_v3.py` uses the real raw h5ad, current cell-to-metacell mapping, frozen tree fingerprint, panel-aware marker availability, compartment-aware identity/state programs, lineage-aware state calibration pools, explicit guardrails, and unresolved/mixed fallback labels. Structural position is retained for trajectory membership only.

## Marker source

The CellMarker workbook is loaded for candidate evidence/audit, but exact CellMarker names are not forced as final labels. Final labels come from the explicit multi-compartment hierarchy and the measured panel evidence.
"""
    (out_root / "ANNOTATION_CODE_AUDIT.md").write_text(text + f"\nAudited files: `{old}` and `{repair}`.\nCellMarker candidate registry labels loaded: {len(marker_registry)}.\n", encoding="utf-8")


def annotate(project: Path, dataset: str, output_root: Path) -> dict[str, Any]:
    frozen_manifest = read_csv(project / "outputs" / "tme_v7_4_3_2_frozen_trees" / "FROZEN_TREE_MANIFEST.csv")
    row = frozen_manifest[frozen_manifest.dataset.astype(str) == dataset]
    if row.empty: raise ValueError(f"{dataset}: missing frozen manifest row")
    frozen = row.iloc[0].to_dict()
    tree_path = Path(str(frozen["final_selected_backbone_tree_edges"]))
    current_hash = sha256(tree_path)
    tree_hash_match = current_hash == str(frozen["tree_fingerprint"])
    if not tree_hash_match: raise ValueError(f"{dataset}: frozen tree fingerprint mismatch")
    edges = read_csv(tree_path)
    edges["root_id"] = edges["root_id"].map(norm_id)
    edges["source_name"] = edges.get("source_name", edges["source"].map(lambda x: f"MC{int(x):04d}")).map(norm_id)
    edges["target_name"] = edges.get("target_name", edges["target"].map(lambda x: f"MC{int(x):04d}")).map(norm_id)
    nodes = sorted(set(edges.source_name) | set(edges.target_name) | set(edges.root_id))
    marker_path = project / "data" / "标签" / "Cell_marker_Human.xlsx"
    registry = load_cellmarker(marker_path)
    all_markers = set().union(*IDENTITY_PROGRAMS.values(), *STATE_PROGRAMS.values())
    expression = load_expression(project, dataset, nodes, all_markers)
    values = expression["node_values"]
    detection = expression["node_detection"]
    missing_nodes = sorted(set(nodes) - set(values))
    if missing_nodes: raise ValueError(f"{dataset}: tree nodes missing from mapping: {missing_nodes[:10]}")
    log_values = {n: {g: float(np.log1p(v)) for g, v in row.items()} for n, row in values.items()}
    identity_pct = percentile_by_pool(log_values, nodes)
    identity_rows: dict[str, dict[str, Any]] = {}
    identity_scores: list[dict[str, Any]] = []
    identity_conflicts: list[dict[str, Any]] = []
    prelim_family: dict[str, str] = {}
    for node in nodes:
        row_i, scores, meta = choose_identity(node, log_values[node], detection[node], identity_pct[node])
        identity_rows[node] = row_i
        prelim_family[node] = row_i["state_family"]
        identity_scores.extend(scores)
        identity_conflicts.append({"node": node, "major_compartment": row_i["major_compartment"], "top1_score": row_i["identity_top1_score"], "top2_score": row_i["identity_top2_score"], "score_gap": row_i["identity_score_gap"], "cross_compartment_conflict": row_i["cross_compartment_conflict"], "mixed_compartment": row_i["mixed_compartment"], "identity_conflict_reason": row_i["identity_fallback_reason"]})
    pools: dict[str, list[str]] = defaultdict(list)
    for node, family in prelim_family.items(): pools[family].append(node)
    state_rows: dict[str, dict[str, Any]] = {}
    state_scores: list[dict[str, Any]] = []
    state_conflicts: list[dict[str, Any]] = []
    for node in nodes:
        row_s, scores, meta = choose_state(node, identity_rows[node], log_values[node], detection[node], identity_pct[node], pools)
        state_rows[node] = row_s
        state_scores.extend(scores)
        state_conflicts.append({"node": node, "major_compartment": identity_rows[node]["major_compartment"], "major_subtype": identity_rows[node]["major_subtype"], "functional_state": row_s["functional_state"], "state_conflict": row_s["state_guardrail_violation"], "state_conflict_reason": row_s["state_guardrail_violation_labels"], "calibration_pool": row_s["state_calibration_pool"], "calibration_reference_n": row_s["state_calibration_reference_n"]})
    labels: dict[str, dict[str, Any]] = {}
    cm_rows: list[dict[str, Any]] = []
    for node in nodes:
        label = {**identity_rows[node], **state_rows[node]}
        label["display_label"] = label["major_subtype"] if label["functional_state"] == "baseline-like" else f"{label['major_subtype']} | {label['functional_state']}"
        label["overall_confidence"] = "high" if label["identity_confidence"] == "high" and label["state_confidence"] in {"high", "medium"} else ("medium" if label["identity_confidence"] in {"high", "medium"} and label["state_confidence"] in {"medium", "low"} else "low")
        label["matched_markers"] = ";".join(sorted(set(label["major_identity_markers"].split(";") + label["state_markers"].split(";"))))
        label["n_markers_present"] = len([x for x in label["matched_markers"].split(";") if x])
        label["metacell_n_cells"] = int(expression["mc_counts"].get(node, 0))
        label["small_metacell"] = label["metacell_n_cells"] < 20
        label["annotation_source"] = "raw_cells.h5ad + current cell_to_metacell_mapping.csv + CellMarker candidate audit + v3 multi-compartment marker registry"
        label["marker_source"] = str(marker_path)
        label["tree_source"] = str(tree_path)
        label["tree_fingerprint"] = current_hash
        label["shared_node_annotation_key"] = node
        labels[node] = label
        cm_rows.extend(cellmarker_candidates(node, log_values[node], detection[node], identity_pct[node], registry, label["major_compartment"]))
    node_df = pd.DataFrame([labels[n] for n in nodes]).sort_values("node")
    trajectory_df, edge_df, seq_df = trajectory_outputs(edges, labels, values)
    guard_rows = []
    for node in nodes:
        label = labels[node]
        violations = []
        if label["major_subtype"] not in TNK_SUBTYPES and any(x in label["functional_state"].split(";") for x in ["cytotoxic", "checkpoint-associated", "exhausted-like", "regulatory-like"]): violations.append("T/NK-specific state on non-T/NK identity")
        if label["major_subtype"] not in MYELOID_SUBTYPES and any(x in label["functional_state"].split(";") for x in ["macrophage-inflammatory-like", "macrophage-repair-like"]): violations.append("macrophage state on non-myeloid identity")
        if label["major_subtype"] not in STROMAL_SUBTYPES and any(x in label["functional_state"].split(";") for x in ["EMT-like", "angiogenesis-associated"]): violations.append("EMT/angiogenesis state outside compatible pool")
        guard_rows.append({"node": node, "major_compartment": label["major_compartment"], "major_subtype": label["major_subtype"], "functional_state": label["functional_state"], "guardrail_violation": bool(violations), "violation_count": len(violations), "violation_reason": "; ".join(violations), "guardrail_status": "PASS" if not violations else "FAIL"})
    guard_df = pd.DataFrame(guard_rows)
    marker_audit = read_csv(output_root / "marker_audit" / "MARKER_AVAILABILITY_BY_DATASET.csv")
    coverage = marker_audit[marker_audit.dataset.astype(str) == dataset] if not marker_audit.empty else pd.DataFrame()
    shared_check = int(trajectory_df.groupby("node")["display_label"].nunique().gt(1).sum()) if not trajectory_df.empty else 0
    qc = {
        "dataset": dataset, "n_unique_nodes": int(len(node_df)), "n_edges": int(len(edge_df)), "raw_h5ad_used": True, "raw_h5ad_path": str(expression["raw_path"]), "static_marker_fallback": False, "tree_fingerprint": current_hash, "tree_fingerprint_match": tree_hash_match, "tree_source": str(tree_path), "final_guardrail_violation_count": int(guard_df.violation_count.sum()), "shared_node_annotation_inconsistency": shared_check, "identity_confidence_distribution": node_df.identity_confidence.value_counts().to_dict(), "state_confidence_distribution": node_df.state_confidence.value_counts().to_dict(), "overall_confidence_distribution": node_df.overall_confidence.value_counts().to_dict(), "cross_compartment_conflict_count": int(node_df.cross_compartment_conflict.sum()), "mixed_compartment_count": int(node_df.mixed_compartment.sum()), "state_conflict_count": int(sum(bool(x) for x in node_df.state_guardrail_violation)), "small_metacell_count": int(node_df.small_metacell.sum()), "major_compartment_distribution": node_df.major_compartment.value_counts().to_dict(), "major_subtype_distribution": node_df.major_subtype.value_counts().to_dict(), "functional_state_distribution": node_df.functional_state.value_counts().to_dict(), "marker_panel_coverage": coverage.groupby("program").agg(n_markers=("marker_gene", "count"), n_present=("gene_present", "sum"), n_usable=("usable_for_annotation", "sum")).reset_index().to_dict(orient="records") if not coverage.empty else [], "calibration_reference_counts": {k: len(v) for k, v in pools.items()}, "cellmarker_candidate_labels_loaded": len(registry), "exploratory_small_tree": dataset == "GSE245582", "annotation_eligibility": frozen.get("annotation_eligibility", ""), "annotation_acceptance": "PASS_WITH_AUDIT_WARNINGS" if tree_hash_match and int(guard_df.violation_count.sum()) == 0 and shared_check == 0 else "REVIEW_REQUIRED"}
    qc_df = pd.DataFrame([qc])
    out = output_root / dataset
    out.mkdir(parents=True, exist_ok=True)
    node_df.to_csv(out / f"{dataset}_node_annotations_v3.csv", index=False, encoding="utf-8-sig")
    with pd.ExcelWriter(out / f"{dataset}_trajectory_node_biological_labels_detailed_v3.xlsx") as writer:
        trajectory_df.to_excel(writer, index=False, sheet_name="trajectory_nodes")
        seq_df.to_excel(writer, index=False, sheet_name="trajectory_sequences")
    edge_df.to_csv(out / f"{dataset}_edge_transitions_v3.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(identity_scores).to_csv(out / f"{dataset}_identity_score_audit_v3.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(state_scores).to_csv(out / f"{dataset}_state_score_audit_v3.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(identity_conflicts).to_csv(out / f"{dataset}_identity_conflict_audit_v3.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(state_conflicts).to_csv(out / f"{dataset}_state_conflict_audit_v3.csv", index=False, encoding="utf-8-sig")
    guard_df.to_csv(out / f"{dataset}_guardrail_audit_v3.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(cm_rows).to_csv(out / f"{dataset}_cellmarker_candidate_audit_v3.csv", index=False, encoding="utf-8-sig")
    qc_df.to_csv(out / f"{dataset}_annotation_qc_v3.csv", index=False, encoding="utf-8-sig")
    (out / f"{dataset}_annotation_qc_v3.json").write_text(json.dumps(qc, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    (out / f"{dataset}_annotation_run.log").write_text(json.dumps({"dataset": dataset, "status": qc["annotation_acceptance"], "tree_fingerprint": current_hash, "n_nodes": len(node_df), "n_edges": len(edge_df), "outputs": [str(p) for p in sorted(out.iterdir())]}, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    return qc


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", default=Path(__file__).resolve().parents[2])
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output-root", default="outputs/truth_first_annotation_v3_multicompartment")
    args = parser.parse_args()
    project = Path(args.project_root).resolve()
    out_root = (project / args.output_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    registry = load_cellmarker(project / "data" / "标签" / "Cell_marker_Human.xlsx")
    write_code_audit(project, out_root, registry)
    print(json.dumps(annotate(project, args.dataset, out_root), ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
