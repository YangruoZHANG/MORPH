#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Truth-First metacell biological labels for the current v7.4.3.2 tree.

This script deliberately does not rebuild or edit the Truth-First tree.  It
reads the current v7 metacell expression matrix, the matching cell-to-metacell
mapping, the final selected backbone edges and the CellMarker table, then
creates an auditable three-level annotation and edge-transition tables.

The final label is evidence-first:
    major compartment -> major subtype -> functional state

Weak or conflicting evidence is retained as a broad ``*-like`` label with a
low/medium confidence and an explicit fallback reason.  A trajectory position
never changes a node label.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import defaultdict, deque
from pathlib import Path
from typing import Iterable

import anndata as ad
import numpy as np
import pandas as pd


ROOT_ORDER = {"MC0241": "Trajectory A", "MC1011": "Trajectory B", "MC2015": "Trajectory C"}

IDENTITY_PROGRAMS: dict[str, set[str]] = {
    "T cell-like": {"CD2", "CD3D", "CD3E", "CD3G", "TRAC", "TRBC1", "TRBC2"},
    "CD8 T-like": {"CD3D", "CD3E", "TRAC", "CD2", "CD8A", "CD8B"},
    "CD4 T-like": {"CD3D", "CD3E", "TRAC", "CD2", "CD4", "IL7R"},
    "NK-like": {"NKG7", "GNLY", "KLRD1", "FCER1G", "TYROBP", "TRAC"},
    "B cell-like": {"MS4A1", "CD79A", "CD79B", "CD74", "HLA-DRA", "CD37"},
    "Plasma cell-like": {"MZB1", "JCHAIN", "SDC1", "XBP1", "IGKC", "IGLC1", "IGHG1"},
}

STATE_PROGRAMS: dict[str, set[str]] = {
    "activated": {"CD69", "HLA-DRA", "HLA-DPA1", "HLA-DPB1", "IL2RA", "CD38", "CD40LG", "NR4A1"},
    "memory-like": {"IL7R", "CCR7", "SELL", "TCF7", "LEF1", "MAL", "LTB"},
    "cytotoxic": {"NKG7", "CCL5", "GZMK", "GZMB", "GNLY", "PRF1", "GZMA"},
    "checkpoint-high": {"PDCD1", "LAG3", "TIGIT", "CTLA4", "TOX", "HAVCR2", "ENTPD1"},
    "regulatory": {"FOXP3", "IL2RA", "CTLA4", "IKZF2", "TIGIT"},
    "proliferating": {"MKI67", "TOP2A", "UBE2C", "STMN1", "BIRC5", "TYMS", "CENPF"},
    "interferon-responsive": {"ISG15", "IFI6", "IFIT1", "IFIT2", "IFIT3", "MX1", "IFITM1", "IFITM3"},
}

CORE_IDENTITY = {
    "T cell-like": {"CD3D", "CD3E", "TRAC", "CD2"},
    "CD8 T-like": {"CD3D", "CD3E", "TRAC", "CD8A", "CD8B"},
    "CD4 T-like": {"CD3D", "CD3E", "TRAC", "CD4", "IL7R"},
    "NK-like": {"NKG7", "GNLY", "KLRD1", "FCER1G", "TYROBP"},
    "B cell-like": {"MS4A1", "CD79A", "CD74", "HLA-DRA"},
    "Plasma cell-like": {"MZB1", "JCHAIN", "SDC1", "XBP1", "IGKC"},
}

LYMPHOID_NAME_RE = re.compile(
    r"(?:\b(?:t|b)\s*[- ]?cell\b|\bcd[48]\+?\s*t(?:\s*cell)?\b|\bnk(?:t)?\b|\bnatural killer\b|\blymph(?:ocyte|oid)?\b|\bplasma(?:blast|\s*cell)?\b|\bmemory\s*t\b|\bnaive\s*t\b|\bcytotoxic\s*(?:t|lymphocyte)\b|\bregulatory\s*t\b|\btreg\b|\bexhaust(?:ed)?\s*t\b)",
    re.I,
)
NON_LYMPHOID_NAME_RE = re.compile(
    r"macroph|monocyte|myeloid|fibro|stromal|endothel|epithel|tumou?r|cancer cell|mast|neutroph|granul|pericyte|smooth muscle",
    re.I,
)


def norm_gene(x: object) -> str:
    s = str(x).strip().upper()
    s = re.sub(r"[^A-Z0-9_-]", "", s)
    return s


def norm_id(x: object) -> str:
    s = str(x).strip()
    s = s.replace("MC_", "MC")
    return s


def read_csv(path: Path, **kwargs: object) -> pd.DataFrame:
    return pd.read_csv(path, low_memory=False, **kwargs)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def safe_text(x: object) -> str:
    if pd.isna(x):
        return ""
    return str(x).strip()


def percentile_matrix(x: np.ndarray) -> np.ndarray:
    """Per-gene empirical percentile with ties assigned their mean rank."""
    x = np.asarray(x, dtype=float)
    out = np.zeros_like(x, dtype=float)
    if x.shape[0] <= 1:
        return out
    for j in range(x.shape[1]):
        values = x[:, j]
        ordered = np.sort(values)
        left = np.searchsorted(ordered, values, side="left")
        right = np.searchsorted(ordered, values, side="right")
        out[:, j] = (left + right - 1) / float(2 * (x.shape[0] - 1))
    return out


def score_program(values: dict[str, float], percentiles: dict[str, float], genes: Iterable[str], detection: dict[str, float] | None = None) -> tuple[float, list[str], float]:
    genes = [g for g in genes if g in values]
    if not genes:
        return 0.0, [], 0.0
    matched = [g for g in genes if values[g] > 0 and (detection is None or detection.get(g, 0.0) >= 0.05)]
    # Do not let unexpressed genes inflate a program.  The square-root factor
    # keeps a two-marker hit below a full program with the same percentile.
    score = float(np.mean([percentiles[g] for g in matched]) * np.sqrt(len(matched) / len(genes))) if matched else 0.0
    return score, matched, float(len(matched) / len(genes))


def cellmarker_candidates(marker_path: Path, genes: set[str]) -> dict[str, set[str]]:
    df = pd.read_excel(marker_path, sheet_name=0)
    symbol = df.get("Symbol", pd.Series(index=df.index, dtype=object)).map(norm_gene)
    fallback = df.get("marker", pd.Series(index=df.index, dtype=object)).map(norm_gene)
    df["_gene"] = symbol.where(symbol.str.len() > 0, fallback)
    name = df.get("cell_name", pd.Series(index=df.index, dtype=object)).fillna("").astype(str)
    ctype = df.get("cell_type", pd.Series(index=df.index, dtype=object)).fillna("").astype(str)
    # The exact candidate label itself must be lymphoid-like.  Using only
    # ``cell_type`` would admit unrelated cell_name values from mixed records.
    keep = name.str.contains(LYMPHOID_NAME_RE, na=False)
    reject = name.str.contains(NON_LYMPHOID_NAME_RE, na=False) | ctype.str.contains(NON_LYMPHOID_NAME_RE, na=False)
    df = df[keep & ~reject & df["_gene"].isin(genes)].copy()
    out: dict[str, set[str]] = {}
    for label, g in df.groupby("cell_name", dropna=True)["_gene"]:
        label = safe_text(label)
        if label:
            out[label] = set(g.dropna().astype(str))
    return {k: v for k, v in out.items() if len(v) >= 2}


def score_cellmarker_candidates(values: dict[str, float], pct: dict[str, float], candidates: dict[str, set[str]], detection: dict[str, float] | None = None, top_k: int = 10) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for label, genes in candidates.items():
        available = sorted(g for g in genes if g in values)
        if len(available) < 2:
            continue
        matched = sorted(g for g in available if values[g] > 0 and (detection is None or detection.get(g, 0.0) >= 0.05))
        score = float(np.mean([pct[g] for g in matched]) * min(1.0, np.sqrt(len(matched) / 3.0))) if matched else 0.0
        rows.append({
            "candidate_label": label,
            "candidate_score": score,
            "n_database_markers": len(genes),
            "n_panel_markers": len(available),
            "n_markers_present": len(matched),
            "matched_markers": ";".join(matched),
            "candidate_marker_set": ";".join(sorted(genes)),
        })
    rows.sort(key=lambda r: (-float(r["candidate_score"]), -int(r["n_markers_present"]), str(r["candidate_label"])))
    return rows[:top_k]


def label_one(node: str, values: dict[str, float], pct: dict[str, float], detection: dict[str, float], summary: pd.Series, cm_top: list[dict[str, object]]) -> tuple[dict[str, object], list[dict[str, object]]]:
    identity: dict[str, tuple[float, list[str], float]] = {
        k: score_program(values, pct, v, detection) for k, v in IDENTITY_PROGRAMS.items()
    }
    state: dict[str, tuple[float, list[str], float]] = {
        k: score_program(values, pct, v, detection) for k, v in STATE_PROGRAMS.items()
    }
    identity_rows = sorted(identity.items(), key=lambda kv: (-kv[1][0], -len(kv[1][1]), kv[0]))
    top_name, (top_score, top_hits, top_frac) = identity_rows[0]
    second_score = float(identity_rows[1][1][0]) if len(identity_rows) > 1 else 0.0
    gap = float(top_score - second_score)

    gates: dict[str, bool] = {}
    for k, (sc, hits, frac) in identity.items():
        gates[k] = len(set(hits) & CORE_IDENTITY[k]) >= (2 if k not in {"CD8 T-like", "CD4 T-like", "Plasma cell-like"} else 2)

    # CD8/CD4 are specializations of T cells; use them only after a T-lineage gate.
    t_gate = gates["T cell-like"] or len(set(identity["CD8 T-like"][1]) & {"CD3D", "CD3E", "TRAC", "CD2"}) >= 2 or len(set(identity["CD4 T-like"][1]) & {"CD3D", "CD3E", "TRAC", "CD2"}) >= 2
    if top_name in {"CD8 T-like", "CD4 T-like"} and not t_gate:
        top_name = "T cell-like"
        top_score, top_hits, top_frac = identity[top_name]
        gap = float(top_score - second_score)

    # Avoid forcing T versus NK when both programs are close and cytotoxic evidence is strong.
    t_score = max(identity["T cell-like"][0], identity["CD8 T-like"][0], identity["CD4 T-like"][0])
    nk_score = identity["NK-like"][0]
    cyt_hits = state["cytotoxic"][1]
    mixed_t_nk = t_gate and len(cyt_hits) >= 3 and abs(t_score - nk_score) < 0.08
    if mixed_t_nk:
        major_subtype = "T/NK-like"
        major_hits = sorted(set(identity["T cell-like"][1] + identity["NK-like"][1]))
        top_score = max(t_score, nk_score)
        second_score = min(t_score, nk_score)
        gap = abs(t_score - nk_score)
        identity_gate = True
    else:
        major_subtype = top_name if gates.get(top_name, False) else "lymphoid-like"
        major_hits = sorted(set(top_hits))
        identity_gate = gates.get(top_name, False)

    tnk_evidence = t_gate or gates["NK-like"] or major_subtype in {"T/NK-like", "T cell-like", "CD8 T-like", "CD4 T-like", "NK-like"}
    state_gate = {k: (len(v[1]) >= 2 and v[0] >= 0.35) for k, v in state.items()}
    if not tnk_evidence:
        for k in ["regulatory", "checkpoint-high", "cytotoxic", "memory-like"]:
            state_gate[k] = False
    state_labels: list[str] = []
    state_hits: list[str] = []
    checkpoint_cytotoxic = state_gate["checkpoint-high"] and state_gate["cytotoxic"]
    if checkpoint_cytotoxic:
        state_labels = ["exhausted-like"]
        state_hits = sorted(set(state["checkpoint-high"][1] + state["cytotoxic"][1]))
    else:
        state_priority = ["regulatory", "cytotoxic", "memory-like", "activated", "interferon-responsive"] if tnk_evidence else ["activated", "interferon-responsive"]
        eligible = [k for k in state_priority if state_gate[k]]
        if eligible:
            chosen = max(eligible, key=lambda k: (state[k][0], len(state[k][1])))
            state_labels = [chosen]
            state_hits = sorted(set(state[chosen][1]))
        else:
            state_labels = ["baseline-like"]
    if state_gate["proliferating"] and state_labels != ["baseline-like"] and state["proliferating"][0] >= 0.50:
        state_labels = ["proliferating"] + state_labels
        state_hits = sorted(set(state_hits + state["proliferating"][1]))

    available_markers = sorted(g for g, v in values.items() if v > 0 and detection.get(g, 0.0) >= 0.05)
    evidence_hits = sorted(set(major_hits + state_hits))
    if identity_gate and len(major_hits) >= 3 and top_score >= 0.45 and gap >= 0.10:
        confidence = "high"
    elif identity_gate and len(major_hits) >= 2 and top_score >= 0.30 and gap >= 0.06:
        confidence = "medium"
    else:
        confidence = "low"

    fallback_reasons: list[str] = []
    if not identity_gate:
        fallback_reasons.append("lineage marker gate not met; broad lymphoid label retained")
    if mixed_t_nk:
        fallback_reasons.append("T/NK scores are close under a cytotoxic program; exact lineage not forced")
    if gap < 0.10:
        fallback_reasons.append("top identity scores are close")
    if len(evidence_hits) < 3:
        fallback_reasons.append("few expressed markers in the current 313-gene panel")
    if not cm_top:
        fallback_reasons.append("no CellMarker lymphoid candidate with at least two panel markers")

    display = major_subtype if state_labels == ["baseline-like"] else f"{major_subtype} | " + "; ".join(state_labels)
    cellmarker_top = cm_top[0] if cm_top else {}
    cellmarker_second = cm_top[1] if len(cm_top) > 1 else {}
    row = {
        "node": node,
        "major_compartment": safe_text(summary.get("major_compartment", "lymphoid")) or "lymphoid",
        "major_subtype": major_subtype,
        "functional_state": "; ".join(state_labels),
        "display_label": display,
        "confidence": confidence,
        "matched_markers": ";".join(evidence_hits),
        "n_markers_present": len(evidence_hits),
        "major_identity_markers": ";".join(major_hits),
        "state_markers": ";".join(state_hits),
        "available_panel_markers_expressed": len(available_markers),
        "top1_score": float(top_score),
        "top2_score": float(second_score),
        "score_gap": float(gap),
        "identity_gate_pass": bool(identity_gate),
        "fallback_reason": " | ".join(fallback_reasons),
        "annotation_source": "current v7 metacell expression + CellMarker lymphoid candidates + canonical marker gates",
        "marker_detection_threshold": 0.05,
        "cellmarker_top_label": safe_text(cellmarker_top.get("candidate_label", "")),
        "cellmarker_top_score": float(cellmarker_top.get("candidate_score", 0.0)),
        "cellmarker_top2_label": safe_text(cellmarker_second.get("candidate_label", "")),
        "cellmarker_top2_score": float(cellmarker_second.get("candidate_score", 0.0)),
        "cellmarker_matched_markers": safe_text(cellmarker_top.get("matched_markers", "")),
        "cellmarker_candidate_count": len(cm_top),
        "metacell_n_cells": int(summary.get("n_cells", 0)),
        "metacell_source_group_key": safe_text(summary.get("source_group_key", "")),
        "process_scope": safe_text(summary.get("process_scope", "")),
        "annotation_label_before": safe_text(summary.get("annotation_label", "unknown")),
        "major_compartment_before": safe_text(summary.get("major_compartment", "unknown")),
    }
    score_rows: list[dict[str, object]] = []
    for name, (sc, hits, frac) in identity.items():
        score_rows.append({"node": node, "score_family": "identity", "program": name, "score": sc, "n_markers_present": len(hits), "marker_fraction": frac, "matched_markers": ";".join(sorted(hits)), "gate_pass": gates[name]})
    for name, (sc, hits, frac) in state.items():
        score_rows.append({"node": node, "score_family": "functional_state", "program": name, "score": sc, "n_markers_present": len(hits), "marker_fraction": frac, "matched_markers": ";".join(sorted(hits)), "gate_pass": len(hits) >= 2 and sc >= 0.35})
    return row, score_rows


def trajectory_rows(edges: pd.DataFrame, labels: dict[str, dict[str, object]], summary: pd.DataFrame, expr: dict[str, dict[str, float]], pct: dict[str, dict[str, float]]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    node_rows: list[dict[str, object]] = []
    edge_rows: list[dict[str, object]] = []
    seq_rows: list[dict[str, object]] = []
    summary_by_node = summary.set_index("metacell_id", drop=False)
    for root_id, g in edges.groupby("root_id", sort=False):
        root_id = norm_id(root_id)
        trajectory = ROOT_ORDER.get(root_id, f"Trajectory root {root_id}")
        g = g.drop_duplicates(["source_name", "target_name"]).copy()
        g["source_name"] = g["source_name"].map(norm_id)
        g["target_name"] = g["target_name"].map(norm_id)
        children: dict[str, list[str]] = defaultdict(list)
        parent: dict[str, str] = {}
        edge_lookup: dict[tuple[str, str], pd.Series] = {}
        for _, e in g.iterrows():
            s, t = e["source_name"], e["target_name"]
            children[s].append(t)
            parent[t] = s
            edge_lookup[(s, t)] = e
        nodes = {root_id} | set(g.source_name) | set(g.target_name)
        order: list[str] = []
        depth: dict[str, int] = {root_id: 0}
        q = deque([root_id])
        while q:
            n = q.popleft()
            if n in order:
                continue
            order.append(n)
            for child in sorted(set(children.get(n, []))):
                depth[child] = depth.get(n, 0) + 1
                q.append(child)
        for n in sorted(nodes - set(order)):
            order.append(n)
            depth[n] = depth.get(n, 0)
        order_map = {n: i + 1 for i, n in enumerate(order)}
        children_count = {n: len(set(children.get(n, []))) for n in nodes}
        for n in order:
            base = dict(labels[n])
            base.update({"trajectory": trajectory, "root_id": root_id, "tree_order": order_map[n], "tree_depth": depth.get(n, 0), "parent_nodes": parent.get(n, ""), "child_nodes": ";".join(sorted(set(children.get(n, [])))), "trajectory_role": "ROOT" if n == root_id else ("TERMINAL" if children_count[n] == 0 else ("BRANCH" if children_count[n] > 1 else "INTERMEDIATE"))})
            parent_id = parent.get(n, "")
            parent_info = labels.get(parent_id, {})
            parent_label = str(parent_info.get("display_label", f"unannotated:{parent_id}"))
            base["parent_label"] = "ROOT" if n == root_id else parent_label
            base["biological_transition"] = f"ROOT → {base['display_label']}" if n == root_id else f"{parent_label} → {base['display_label']}"
            # ``labels`` already carries the node-level pseudotime averaged
            # from the frozen edge table; do not overwrite it with the
            # metacell summary, which has no tree pseudotime column.
            base["pseudotime"] = float(base.get("pseudotime", np.nan))
            node_rows.append(base)
        label_seq = [str(labels[n]["display_label"]) for n in order]
        seq_rows.append({"trajectory": trajectory, "root_id": root_id, "n_nodes": len(order), "node_sequence": " → ".join(order), "label_sequence": " → ".join(label_seq), "trajectory_label_sequence": " → ".join(label_seq), "root_label": str(labels[root_id]["display_label"]), "terminal_labels": "; ".join(sorted({str(labels[n]["display_label"]) for n in order if children_count[n] == 0}))})
        for (s, t), e in edge_lookup.items():
            sl, tl = labels[s], labels[t]
            parent_states = set(str(sl["functional_state"]).split("; "))
            child_states = set(str(tl["functional_state"]).split("; "))
            parent_sub = str(sl["major_subtype"])
            child_sub = str(tl["major_subtype"])
            if parent_sub != child_sub and parent_sub.endswith("like") and child_sub.endswith("like"):
                transition_type = "subtype_change"
            elif parent_states != child_states and parent_sub == child_sub:
                transition_type = "functional_state_change"
            elif parent_sub != child_sub and parent_states != child_states:
                transition_type = "subtype_and_state_change"
            else:
                transition_type = "state_maintenance"
            changed = sorted((set(STATE_PROGRAMS.get(x, set())) for x in child_states - parent_states), key=lambda x: len(x), reverse=True)
            changed_genes = set().union(*changed) if changed else set()
            delta_rows = []
            if changed_genes and s in expr and t in expr:
                for gene in changed_genes:
                    delta_rows.append((expr[t].get(gene, 0.0) - expr[s].get(gene, 0.0), gene))
            delta_rows.sort(reverse=True)
            gained = [gene for delta, gene in delta_rows if delta > 0][:6]
            transition_text = f"{sl['display_label']} → {tl['display_label']}"
            explanation = f"{transition_type}: {parent_sub} → {child_sub}; state {sl['functional_state']} → {tl['functional_state']}"
            if gained:
                explanation += f"; child-enriched evidence: {', '.join(gained)}"
            edge_rows.append({
                "trajectory": trajectory, "root_id": root_id, "tree_order_source": order_map.get(s, np.nan), "tree_order_target": order_map.get(t, np.nan), "source": s, "target": t,
                "source_label": sl["display_label"], "target_label": tl["display_label"], "source_confidence": sl["confidence"], "target_confidence": tl["confidence"],
                "source_major_subtype": parent_sub, "target_major_subtype": child_sub, "source_functional_state": sl["functional_state"], "target_functional_state": tl["functional_state"],
                "biological_transition": transition_text, "transition_type": transition_type, "transition_interpretation": explanation, "child_enriched_evidence_markers": ";".join(gained),
                "pseudotime_source": e.get("pseudotime_source", np.nan), "pseudotime_target": e.get("pseudotime_target", np.nan), "direction": e.get("direction", ""), "edge_confidence": e.get("edge_confidence", np.nan), "edge_truth_gate_pass": e.get("edge_truth_gate_pass", np.nan),
            })
    return pd.DataFrame(node_rows), pd.DataFrame(edge_rows), pd.DataFrame(seq_rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[2])
    ap.add_argument("--dataset", default="xenium_breast")
    ap.add_argument("--version", default="tme_v7_4_3_2")
    args = ap.parse_args()
    project = args.project_root.resolve()
    out_root = project / "outputs" / args.version / f"{args.dataset}_truth_first_annotation_v1"
    out_root.mkdir(parents=True, exist_ok=True)
    current = project / "outputs" / args.version / args.dataset
    h5ad_path = current / "metacell_adata.h5ad"
    raw_h5ad_path = project / "data" / "raw_cell_dense_embedding_bundle" / args.dataset / "raw_cells.h5ad"
    mapping_path = current / "cell_to_metacell_mapping.csv"
    tree_path = current / "final_selected_backbone_tree_edges.csv"
    summary_path = current / "metacell_summary.csv"
    marker_path = project / "data" / "标签" / "Cell_marker_Human.xlsx"
    for p in [h5ad_path, mapping_path, tree_path, summary_path, marker_path]:
        if not p.exists():
            raise FileNotFoundError(p)

    edges = read_csv(tree_path)
    edges["root_id"] = edges["root_id"].map(norm_id)
    edges["source_name"] = edges["source_name"].map(norm_id)
    edges["target_name"] = edges["target_name"].map(norm_id)
    summary = read_csv(summary_path)
    summary["metacell_id"] = summary["metacell_id"].map(norm_id)
    summary = summary.drop_duplicates("metacell_id").set_index("metacell_id", drop=False)
    mapping = read_csv(mapping_path, usecols=["cell_index", "metacell_id"])
    mapping["metacell_id"] = mapping["metacell_id"].map(norm_id)
    mapping = mapping.sort_values("cell_index").reset_index(drop=True)
    mapping_counts = mapping["metacell_id"].value_counts().rename("mapping_n_cells")
    nodes = sorted(set(edges.source_name) | set(edges.target_name) | set(edges.root_id))

    if raw_h5ad_path.exists():
        expression_source = raw_h5ad_path
        raw = ad.read_h5ad(raw_h5ad_path, backed="r")
        expr_genes = [norm_gene(g) for g in raw.var_names]
        n_mc = int(mapping["metacell_id"].nunique())
        mc_ids = sorted(mapping["metacell_id"].unique())
        mc_index = {mc: i for i, mc in enumerate(mc_ids)}
        codes = mapping["metacell_id"].map(mc_index).to_numpy(dtype=int)
        sums = np.zeros((n_mc, len(expr_genes)), dtype=np.float32)
        detected = np.zeros((n_mc, len(expr_genes)), dtype=np.float32)
        counts = np.bincount(codes, minlength=n_mc).astype(np.float32)
        # Mapping is sorted by cell_index and covers the raw h5ad row range.
        if len(mapping) != raw.n_obs or not np.array_equal(mapping["cell_index"].to_numpy(), np.arange(raw.n_obs)):
            raise ValueError("Current cell_to_metacell_mapping.csv is not aligned to raw_cells.h5ad row order")
        for start in range(0, raw.n_obs, 5000):
            stop = min(start + 5000, raw.n_obs)
            block = raw.X[start:stop, :]
            dense = np.asarray(block.toarray() if hasattr(block, "toarray") else block, dtype=np.float32)
            np.add.at(sums, codes[start:stop], dense)
            np.add.at(detected, codes[start:stop], (dense > 0).astype(np.float32))
            del block, dense
        means = sums / np.maximum(counts[:, None], 1.0)
        detection_matrix = detected / np.maximum(counts[:, None], 1.0)
        node_positions = [mc_index[n] for n in nodes]
        x = means[node_positions, :]
        detection_x = detection_matrix[node_positions, :]
    else:
        expression_source = h5ad_path
        a = ad.read_h5ad(h5ad_path, backed="r")
        expr_genes = [norm_gene(g) for g in a.var_names]
        selected = a[nodes, :].to_memory()
        x = selected.X.toarray() if hasattr(selected.X, "toarray") else np.asarray(selected.X)
        detection_x = (np.asarray(x) > 0).astype(float)
    gene_index = {g: i for i, g in enumerate(expr_genes)}
    all_genes = set(expr_genes)
    candidates = cellmarker_candidates(marker_path, all_genes)
    x = np.asarray(x, dtype=float)
    pct = percentile_matrix(x)
    node_to_values: dict[str, dict[str, float]] = {}
    node_to_pct: dict[str, dict[str, float]] = {}
    node_to_detection: dict[str, dict[str, float]] = {}
    labels: dict[str, dict[str, object]] = {}
    score_rows: list[dict[str, object]] = []
    audit_rows: list[dict[str, object]] = []
    for i, node in enumerate(nodes):
        values = {g: float(x[i, j]) for j, g in enumerate(expr_genes)}
        percentiles = {g: float(pct[i, j]) for j, g in enumerate(expr_genes)}
        detection = {g: float(detection_x[i, j]) for j, g in enumerate(expr_genes)}
        node_to_values[node] = values
        node_to_pct[node] = percentiles
        node_to_detection[node] = detection
        cm_top = score_cellmarker_candidates(values, percentiles, candidates, detection=detection, top_k=10)
        s = summary.loc[node] if node in summary.index else pd.Series(dtype=object)
        row, sr = label_one(node, values, percentiles, detection, s, cm_top)
        row["mapping_n_cells"] = int(mapping_counts.get(node, 0))
        row["expression_source"] = str(expression_source)
        row["mapping_source"] = str(mapping_path)
        row["tree_source"] = str(tree_path)
        row["marker_source"] = str(marker_path)
        labels[node] = row
        score_rows.extend(sr)
        for rank, cand in enumerate(cm_top, start=1):
            audit_rows.append({"node": node, "candidate_rank": rank, **cand})

    # Add node pseudotime from the current edge table where available; duplicated roots are kept per trajectory later.
    pt = pd.concat([edges[["source_name", "pseudotime_source"]].rename(columns={"source_name": "node", "pseudotime_source": "pseudotime"}), edges[["target_name", "pseudotime_target"]].rename(columns={"target_name": "node", "pseudotime_target": "pseudotime"})], ignore_index=True)
    pt = pt.dropna(subset=["pseudotime"]).groupby("node", as_index=True)["pseudotime"].mean()
    for node, row in labels.items():
        row["pseudotime"] = float(pt.get(node, np.nan))

    node_df, edge_df, seq_df = trajectory_rows(edges, labels, summary.reset_index(drop=True), node_to_values, node_to_pct)
    node_df = node_df.sort_values(["trajectory", "tree_order", "node"]).reset_index(drop=True)
    edge_df = edge_df.sort_values(["trajectory", "tree_order_source", "tree_order_target", "source", "target"]).reset_index(drop=True)
    seq_df = seq_df.sort_values("trajectory").reset_index(drop=True)
    metacell_df = pd.DataFrame([labels[n] for n in nodes]).sort_values("node").reset_index(drop=True)
    score_df = pd.DataFrame(score_rows).sort_values(["node", "score_family", "score"], ascending=[True, True, False]).reset_index(drop=True)
    audit_df = pd.DataFrame(audit_rows).sort_values(["node", "candidate_rank"]).reset_index(drop=True)

    outputs = {
        "metacell_detailed_annotation": out_root / f"{args.dataset}_metacell_detailed_annotation.csv",
        "trajectory_node_annotation": out_root / f"{args.dataset}_trajectory_node_annotation.csv",
        "branch_label_sequences": out_root / f"{args.dataset}_branch_label_sequences.csv",
        "edge_biological_transitions": out_root / f"{args.dataset}_edge_biological_transitions.csv",
        "transition_master_table": out_root / f"{args.dataset}_biological_label_transition_master.csv",
        "program_scores": out_root / f"{args.dataset}_marker_program_scores.csv",
        "candidate_audit": out_root / f"{args.dataset}_cellmarker_candidate_audit_long.csv",
    }
    metacell_df.to_csv(outputs["metacell_detailed_annotation"], index=False, encoding="utf-8-sig")
    node_df.to_csv(outputs["trajectory_node_annotation"], index=False, encoding="utf-8-sig")
    seq_df.to_csv(outputs["branch_label_sequences"], index=False, encoding="utf-8-sig")
    edge_df.to_csv(outputs["edge_biological_transitions"], index=False, encoding="utf-8-sig")
    edge_df.to_csv(outputs["transition_master_table"], index=False, encoding="utf-8-sig")
    score_df.to_csv(outputs["program_scores"], index=False, encoding="utf-8-sig")
    audit_df.to_csv(outputs["candidate_audit"], index=False, encoding="utf-8-sig")

    plan_path = out_root / f"{args.dataset}_truth_first_labeling_plan.md"
    plan_path.write_text(f"""# {args.dataset} Truth-First metacell 打标签方案\n\n"
"本次运行冻结现有 Truth-First 树，仅对当前 v7.4.3.2 metacell 做 marker-based 生物学注释。\n\n"
"## 输出轨迹的变化\n\n"
"`metacell ID / lymphoid` → `CellMarker 候选 + canonical marker gates` → `major subtype` → `functional state` → `confidence/fallback` → `display_label` → `parent label → child label`。\n\n"
"## 执行规则\n\n"
"1. **树结构冻结**：只读取 `final_selected_backbone_tree_edges.csv`；不重新选 root、metacell、edge、pseudotime 或 topology。\n"
"2. **表达来源**：优先使用当前 mapping 对应的 `raw_cells.h5ad` 重新计算 metacell mean expression 与 expressing-cell fraction；`metacell_adata.h5ad` 作为同版本回退；当前 mapping 只用于校验节点和计数一致性。\n"
"3. **major compartment guardrail**：当前三条轨迹的 314 个节点全部为 `lymphoid`，候选严格限制为 T/NK/B/plasma/lymphoid 相关 CellMarker 标签。\n"
"4. **候选打分**：对每个 CellMarker `cell_name` 汇总 marker，在实际表达 marker 上计算当前 313-gene panel 的表达百分位均值，并乘以命中比例惩罚；保留 top-10 审计记录。\n"
"5. **亚型 gate**：T/NK/B/plasma 必须至少命中 2 个核心 lineage marker；CD8/CD4 还必须有 T-lineage 支持。\n"
"6. **state gate**：marker 必须在至少 5% 的 metacell cells 中表达，且至少命中 2 个 marker、program score ≥ 0.35；T/NK 才允许调用 memory/cytotoxic/checkpoint/regulatory，B/plasma 只保留 activated/interferon/proliferating；`exhausted-like` 还必须同时有 checkpoint 与 cytotoxic 支持。\n"
"7. **混合信号处理**：T 与 NK score 差值 < 0.08 且 cytotoxic 命中 ≥ 3 时，回退为 `T/NK-like`，不强行二选一。\n"
"8. **置信度**：high = gate 通过、至少 3 个亚型 marker、top score ≥ 0.45、top1-top2 gap ≥ 0.10；medium = gate 通过、至少 2 个 marker、score ≥ 0.30、gap ≥ 0.06；其余为 low。\n"
"9. **轨迹解释**：trajectory A/B/C 分别对应 roots `MC0241/MC1011/MC2015`；边表按现有 source→target 方向生成 `source_label → target_label`，并标记 subtype change、functional state change、subtype and state change 或 state maintenance。\n\n"
"## 结果表\n\n"
"- 节点总表：`*_trajectory_node_annotation.csv`（每条轨迹一行节点，含 root、顺序、上下游、role、pseudotime、标签和证据）。\n"
"- 变化总表：`*_biological_label_transition_master.csv`（每条 Truth-First edge 一行，含从什么到什么、变化类型和 child-enriched marker）。\n"
"- 细胞总表：`*_metacell_detailed_annotation.csv`（每个唯一 metacell 一行）。\n"
"- 审计表：`*_marker_program_scores.csv` 与 `*_cellmarker_candidate_audit_long.csv`。\n\n"
"## 输入文件\n\n"
 f"- raw expression: `{raw_h5ad_path}`\n- metacell expression fallback: `{h5ad_path}`\n- mapping: `{mapping_path}`\n- frozen tree: `{tree_path}`\n- metacell summary: `{summary_path}`\n- CellMarker: `{marker_path}`\n""", encoding="utf-8")
    manifest = {
        "dataset": args.dataset, "version": args.version, "n_unique_nodes": len(nodes), "n_edge_rows": len(edges), "n_unique_edges": int(edges[["root_id", "source_name", "target_name"]].drop_duplicates().shape[0]),
        "trajectory_summary": seq_df[["trajectory", "root_id", "n_nodes"]].to_dict(orient="records"), "confidence_counts": metacell_df["confidence"].value_counts().to_dict(),
        "tree_sha256_before": sha256(tree_path), "tree_source": str(tree_path), "expression_source": str(expression_source), "metacell_expression_fallback": str(h5ad_path), "raw_expression_available": raw_h5ad_path.exists(), "mapping_source": str(mapping_path), "marker_source": str(marker_path),
        "outputs": {k: str(v) for k, v in outputs.items()}, "plan": str(plan_path),
    }
    (out_root / f"{args.dataset}_truth_first_annotation_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
