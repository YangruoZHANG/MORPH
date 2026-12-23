#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
repair_truth_first_annotation_v2_3_1.py
===================================

对现有 Truth-First 生物学标签工作簿做“决策层”修正，不改变树拓扑，也不重新计算
原始表达聚合。它读取当前工作簿中已经保存的：

- 总表_节点标签
- 总表_边转变
- 规则与程序分数
- 候选审计

并完成：

1. 拆分 identity_confidence 与 state_confidence；
2. 修复 B/plasma 的 T/NK-specific state guardrail；
3. 显式执行 state conflict resolver；
4. 增加 identity conflict / ambiguity 审计；
5. 增加 metacell size QC；
6. 增加 rule-marker / panel-aware evidence 字段；
7. 将 biological_transition 改为 inferred_state_transition；
8. 重建 edge transition table；
9. 输出 before-vs-after、guardrail、state conflict、identity conflict 和 QC 摘要。

重要边界
--------
本脚本优先用于“第一轮标签修正 pilot”。它不重新读取 raw expression，因此：

- 不改变 major_subtype 的上游 identity call；
- 只根据现有 program score / marker hit / gate evidence 重做 confidence、state 和 guardrail；
- 若提供 --raw-h5ad，则会读取真实 panel genes，用于更精确的 marker availability 统计；
- 若不提供 --raw-h5ad，则使用当前工作簿中的规则 marker set 作为 available-rule-marker evidence。

推荐运行：

Windows CMD / PowerShell:

python algorithm\\标签\\repair_truth_first_annotation_v2_3_1.py ^
  --input-workbook "D:\\桌面\\NicheForest\\outputs\\...\\xenium_breast_trajectory_node_biological_labels_detailed.xlsx" ^
  --output-dir "D:\\桌面\\NicheForest\\outputs\\truth_first_annotation_v2\\xenium_breast" ^
  --dataset xenium_breast

如果有 raw h5ad：

python algorithm\\标签\\repair_truth_first_annotation_v2_3_1.py ^
  --input-workbook "...xlsx" ^
  --output-dir "...\\xenium_breast" ^
  --dataset xenium_breast ^
  --raw-h5ad "D:\\桌面\\NicheForest\\data\\raw_cell_dense_embedding_bundle\\xenium_breast\\raw_cells.h5ad"

输出：

- <dataset>_trajectory_node_biological_labels_detailed_v2_3_1.xlsx
- <dataset>_node_annotations_v2_3_1.csv
- <dataset>_edge_transitions_v2_3_1.csv
- <dataset>_before_after_annotation_v2_3_1.csv
- <dataset>_guardrail_audit_v2_3_1.csv
- <dataset>_state_conflict_audit_v2_3_1.csv
- <dataset>_identity_conflict_audit_v2_3_1.csv
- <dataset>_annotation_qc_v2_3_1.csv
- <dataset>_annotation_qc_v2_3_1.json

作者说明：
V2.3.1 额外保证：先做 identity resolution，再构建 lineage-aware state calibration reference pools。

本脚本不把 low confidence 当成“标签错误”。它明确区分：
- exact identity uncertainty
- functional-state evidence
- overall display-label confidence
"""

from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd


# -----------------------------------------------------------------------------
# 1. Version
# -----------------------------------------------------------------------------

ANNOTATION_RULE_VERSION = "truth_first_annotation_v2.3.1"


# -----------------------------------------------------------------------------
# 2. Canonical marker sets used by the CURRENT workbook rules
#    These sets are intentionally conservative and match the existing score table.
# -----------------------------------------------------------------------------

IDENTITY_MARKERS: dict[str, set[str]] = {
    "T cell-like": {"CD3D", "CD3E", "CD3G", "TRAC"},
    "CD4 T-like": {"CD3D", "CD3E", "CD4", "IL7R", "TRAC"},
    "CD8 T-like": {"CD3D", "CD3E", "CD8A", "CD8B", "TRAC"},
    "NK-like": {"FCER1G", "GNLY", "KLRD1", "NKG7", "TRAC", "TYROBP"},
    "B cell-like": {"CD79A", "CD79B", "MS4A1"},
    "Plasma cell-like": {"MZB1"},
}

STATE_MARKERS: dict[str, set[str]] = {
    "proliferating": {"CENPF", "MKI67", "TOP2A"},
    "activated": {"CD69", "IL2RA"},
    "regulatory": {"CTLA4", "FOXP3", "IL2RA", "TIGIT"},
    "checkpoint-high": {"CTLA4", "HAVCR2", "LAG3", "PDCD1", "TIGIT"},
    "cytotoxic": {"CCL5", "GNLY", "GZMA", "GZMB", "GZMK", "NKG7", "PRF1"},
    "memory-like": {"CCR7", "IL7R", "LTB", "SELL", "TCF7"},
    "interferon-responsive": {"ISG15", "IFIT1", "IFIT2", "IFIT3", "MX1", "OAS1", "STAT1"},
}

TNK_COMPATIBLE_SUBTYPES = {
    "T cell-like",
    "CD4 T-like",
    "CD8 T-like",
    "NK-like",
    "T/NK-like",
}

B_PLASMA_SUBTYPES = {"B cell-like", "Plasma cell-like"}

# T/NK-specific state programs forbidden for B/plasma in the current rule system.
B_PLASMA_FORBIDDEN_RAW_STATES = {
    "regulatory",
    "checkpoint-high",
    "cytotoxic",
    "memory-like",
    "exhausted-like",
}

CONFIDENCE_ORDER = {"low": 0, "medium": 1, "high": 2}

# V2.3: program-specific strict gates. These do not alter the upstream workbook scores;
# they determine whether a state is specific enough to be used as a final label.
STATE_SCORE_THRESHOLDS = {
    "proliferating": 0.45,
    "activated": 0.45,
    "regulatory": 0.45,
    "checkpoint-high": 0.40,
    "cytotoxic": 0.42,
    "memory-like": 0.50,
    "interferon-responsive": 0.45,
}

CHECKPOINT_CORE = {"HAVCR2", "LAG3", "PDCD1"}
CYTOTOXIC_CORE = {"GNLY", "GZMB", "NKG7", "PRF1"}
MEMORY_CORE = {"TCF7", "CCR7", "IL7R", "SELL"}
REGULATORY_CORE = {"FOXP3"}

# Exact T-lineage states are more conservative than broad T/NK-compatible states.
T_CELL_SUBTYPES = {"T cell-like", "CD4 T-like", "CD8 T-like"}
TNK_AMBIGUOUS_SUBTYPES = {"T/NK-like"}

# V2.3 identity-audit thresholds. These affect audit flags only; they do not
# automatically rewrite the frozen upstream major_subtype.
STRONG_CROSS_LINEAGE_GAP = 0.10
STRONG_CROSS_LINEAGE_SCORE = 0.55

# V2.3: program-specific empirical percentile calibration. Raw scores from different
# marker programs are not assumed to be directly comparable. Old-state retention is
# allowed only when the old state remains competitive after within-program calibration.
CALIBRATED_RETENTION_MARGIN = 0.10
CALIBRATED_AMBIGUITY_RETENTION_MARGIN = 0.15
CALIBRATION_MIN_N = 5


def identity_lineage_family(label: str) -> str:
    """Map annotation labels to broad lineage families for conflict auditing."""
    if label in {"T cell-like", "CD4 T-like", "CD8 T-like", "NK-like", "T/NK-like"}:
        return "T_NK"
    if label in {"B cell-like", "Plasma cell-like"}:
        return "B_PLASMA"
    if label in {"lymphoid-like", "mixed lymphoid-like"}:
        return "BROAD_LYMPHOID"
    return "OTHER"


# -----------------------------------------------------------------------------
# 3. Small helpers
# -----------------------------------------------------------------------------


def as_str(value: Any) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip()


def as_float(value: Any, default: float = float("nan")) -> float:
    try:
        x = float(value)
        return x if math.isfinite(x) else default
    except Exception:
        return default


def as_int(value: Any, default: int = 0) -> int:
    try:
        if pd.isna(value):
            return default
        return int(float(value))
    except Exception:
        return default


def split_markers(value: Any) -> set[str]:
    text = as_str(value)
    if not text:
        return set()
    return {x.strip().upper() for x in re.split(r"[;,|]", text) if x.strip()}


def join_markers(markers: Iterable[str]) -> str:
    return ";".join(sorted({str(x).strip().upper() for x in markers if str(x).strip()}))


def confidence_min(a: str, b: str) -> str:
    aa = a if a in CONFIDENCE_ORDER else "low"
    bb = b if b in CONFIDENCE_ORDER else "low"
    return aa if CONFIDENCE_ORDER[aa] <= CONFIDENCE_ORDER[bb] else bb


def bool_value(value: Any) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    return as_str(value).lower() in {"true", "1", "yes", "y", "t"}


def safe_ratio(num: float, den: float) -> float:
    if den <= 0 or not math.isfinite(den):
        return float("nan")
    return float(num / den)


# -----------------------------------------------------------------------------
# 4. Optional raw h5ad panel genes
# -----------------------------------------------------------------------------


def load_panel_genes(raw_h5ad: Path | None) -> tuple[set[str] | None, str]:
    if raw_h5ad is None:
        return None, "workbook_rule_marker_sets"
    if not raw_h5ad.is_file():
        raise FileNotFoundError(f"--raw-h5ad 不存在: {raw_h5ad}")

    try:
        import anndata as ad  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "提供了 --raw-h5ad，但当前环境没有 anndata。请先安装 anndata，"
            "或暂时不传 --raw-h5ad。"
        ) from exc

    adata = ad.read_h5ad(raw_h5ad, backed="r")
    try:
        genes = {str(x).upper() for x in adata.var_names}
    finally:
        if getattr(adata, "file", None) is not None:
            try:
                adata.file.close()
            except Exception:
                pass
    return genes, str(raw_h5ad.resolve())


# -----------------------------------------------------------------------------
# 5. Program evidence representation
# -----------------------------------------------------------------------------


@dataclass
class ProgramEvidence:
    program: str
    score: float
    n_hits: int
    marker_fraction: float
    matched_markers: set[str]
    gate_pass: bool
    n_reference_markers: int
    n_available_markers: int
    n_detected_markers: int
    panel_coverage: float
    detected_fraction_among_available: float



def build_program_lookup(
    score_df: pd.DataFrame,
    panel_genes: set[str] | None,
) -> dict[tuple[str, str], ProgramEvidence]:
    required = {
        "node",
        "score_family",
        "program",
        "score",
        "n_markers_present",
        "marker_fraction",
        "matched_markers",
        "gate_pass",
    }
    missing = required - set(score_df.columns)
    if missing:
        raise ValueError(f"规则与程序分数缺少列: {sorted(missing)}")

    lookup: dict[tuple[str, str], ProgramEvidence] = {}

    for _, row in score_df.iterrows():
        node = as_str(row["node"])
        program = as_str(row["program"])
        family = as_str(row["score_family"])
        marker_dict = IDENTITY_MARKERS if family == "identity" else STATE_MARKERS
        reference = set(marker_dict.get(program, set()))

        if panel_genes is None:
            # Current workbook already computed scores using the available rule marker set.
            # For the current known rule programs, the static sets match that rule table.
            available = set(reference)
        else:
            available = reference & panel_genes

        matched = split_markers(row.get("matched_markers"))
        detected = matched & available if available else matched

        n_ref = len(reference)
        n_avail = len(available)
        n_detected = len(detected)

        lookup[(node, program)] = ProgramEvidence(
            program=program,
            score=as_float(row.get("score"), 0.0),
            n_hits=as_int(row.get("n_markers_present"), n_detected),
            marker_fraction=as_float(row.get("marker_fraction"), 0.0),
            matched_markers=matched,
            gate_pass=bool_value(row.get("gate_pass")),
            n_reference_markers=n_ref,
            n_available_markers=n_avail,
            n_detected_markers=n_detected,
            panel_coverage=safe_ratio(n_avail, n_ref),
            detected_fraction_among_available=safe_ratio(n_detected, n_avail),
        )

    return lookup



def ev(
    lookup: dict[tuple[str, str], ProgramEvidence],
    node: str,
    program: str,
) -> ProgramEvidence:
    if (node, program) in lookup:
        return lookup[(node, program)]

    reference = IDENTITY_MARKERS.get(program, STATE_MARKERS.get(program, set()))
    return ProgramEvidence(
        program=program,
        score=0.0,
        n_hits=0,
        marker_fraction=0.0,
        matched_markers=set(),
        gate_pass=False,
        n_reference_markers=len(reference),
        n_available_markers=len(reference),
        n_detected_markers=0,
        panel_coverage=1.0 if reference else float("nan"),
        detected_fraction_among_available=0.0 if reference else float("nan"),
    )


# -----------------------------------------------------------------------------
# 6. Identity confidence and conflict
# -----------------------------------------------------------------------------


def compute_identity_call(
    node_row: pd.Series,
    lookup: dict[tuple[str, str], ProgramEvidence],
    panel_genes: set[str] | None,
) -> dict[str, Any]:
    """Audit identity in one coherent score space.

    V2.3 ranks only canonical identity programs that passed the upstream lineage gate.
    A program with a high numerical score but failed gate (for example a one-marker
    plasma program) is not allowed to become the audit top-1 identity.

    The final major_subtype remains frozen because this repair script is a decision-
    layer pilot, not a full raw-expression re-annotation pipeline.
    """
    node = as_str(node_row["node"])
    subtype = as_str(node_row.get("major_subtype")) or "unresolved"
    upstream_top1_score = as_float(node_row.get("top1_score"), 0.0)
    upstream_top2_score = as_float(node_row.get("top2_score"), 0.0)
    upstream_gap = as_float(node_row.get("score_gap"), upstream_top1_score - upstream_top2_score)
    gate_pass = bool_value(node_row.get("identity_gate_pass"))
    old_fallback = as_str(node_row.get("fallback_reason"))

    ranked_all = sorted(
        [(p, ev(lookup, node, p)) for p in IDENTITY_MARKERS],
        key=lambda x: (x[1].gate_pass, x[1].score, x[1].n_hits),
        reverse=True,
    )
    ranked_supported = [(p, e) for p, e in ranked_all if e.gate_pass]

    if ranked_supported:
        top1_label, top1_ev = ranked_supported[0]
        top2_label, top2_ev = ranked_supported[1] if len(ranked_supported) > 1 else ("", ev(lookup, node, ""))
    else:
        top1_label, top1_ev = "", ev(lookup, node, subtype)
        top2_label, top2_ev = "", ev(lookup, node, "")

    supported_gap = top1_ev.score - top2_ev.score if top2_label else top1_ev.score

    # Identity confidence is still anchored to the upstream identity decision,
    # but the independent V2.3 audit uses supported canonical programs only.
    selected_ev = ev(lookup, node, subtype) if subtype in IDENTITY_MARKERS else None
    if subtype == "T/NK-like":
        t_candidates = [ev(lookup, node, p) for p in ("T cell-like", "CD4 T-like", "CD8 T-like")]
        nk_ev = ev(lookup, node, "NK-like")
        selected_hits = max([e.n_hits for e in t_candidates] + [nk_ev.n_hits])
    elif selected_ev is not None:
        selected_hits = selected_ev.n_hits
    else:
        selected_hits = as_int(node_row.get("n_markers_present"), 0)

    if not gate_pass:
        recomputed_confidence = "low"
        recomputed_reason = "canonical lineage gate failed; broad fallback retained"
    elif selected_hits >= 3 and upstream_top1_score >= 0.45 and upstream_gap >= 0.10:
        recomputed_confidence = "high"
        recomputed_reason = "upstream identity gate passed with >=3 selected-lineage hits, score>=0.45 and gap>=0.10"
    elif selected_hits >= 2 and upstream_top1_score >= 0.30 and upstream_gap >= 0.06:
        recomputed_confidence = "medium"
        recomputed_reason = "upstream identity gate passed with >=2 selected-lineage hits, score>=0.30 and gap>=0.06"
    else:
        recomputed_confidence = "low"
        recomputed_reason = "identity evidence mixed, lineage gate weak, or supported candidates too close"

    old_identity_confidence = as_str(node_row.get("confidence")).lower()
    confidence = old_identity_confidence if old_identity_confidence in CONFIDENCE_ORDER else recomputed_confidence
    confidence_reason = (
        "preserved from current upstream identity-confidence call; "
        f"independent V2.3 audit recomputed={recomputed_confidence}"
    )

    ambiguity_types: list[str] = []
    conflict_types: list[str] = []
    if supported_gap < 0.06 and len(ranked_supported) > 1:
        ambiguity_types.append("supported_identity_scores_close")
    if "T/NK scores are close" in old_fallback or subtype == "T/NK-like":
        ambiguity_types.append("tnk_ambiguity")
    if not gate_pass:
        ambiguity_types.append("lineage_gate_failed")

    # V2.3: audit lineage-family disagreement explicitly. T/NK-like is broad within
    # the T/NK family, but it must not silently absorb a strongly supported B/plasma
    # top-1 candidate. Broad lymphoid-like remains an ambiguity fallback rather than
    # an automatic conflict because the upstream lineage gate may have deliberately
    # refused a more specific subtype.
    selected_family = identity_lineage_family(subtype)
    top1_family = identity_lineage_family(top1_label)
    top1_hits = top1_ev.n_detected_markers or top1_ev.n_hits
    cross_lineage_strong = (
        supported_gap >= STRONG_CROSS_LINEAGE_GAP
        or (top1_ev.score >= STRONG_CROSS_LINEAGE_SCORE and top1_hits >= 2)
    )

    if top1_label:
        if (
            selected_family in {"T_NK", "B_PLASMA"}
            and top1_family in {"T_NK", "B_PLASMA"}
            and selected_family != top1_family
        ):
            if cross_lineage_strong:
                conflict_types.append("cross_lineage_identity_conflict")
            else:
                ambiguity_types.append("cross_lineage_identity_ambiguity")
        elif subtype == "lymphoid-like" and top1_ev.score >= 0.55 and supported_gap >= 0.10:
            ambiguity_types.append("broad_fallback_with_strong_supported_lineage")
        elif subtype not in {"T/NK-like", "lymphoid-like", "T cell-like", "unresolved"} and subtype != top1_label:
            ambiguity_types.append("exact_subtype_differs_from_top_supported_identity")
    if confidence != recomputed_confidence:
        ambiguity_types.append("identity_confidence_rule_disagreement")
    ambiguity_types = list(dict.fromkeys(ambiguity_types))
    conflict_types = list(dict.fromkeys(conflict_types))

    # V2.3: expose a resolved display identity without overwriting the upstream call.
    # Strong B/plasma-vs-T/NK cross-lineage evidence is represented conservatively as
    # mixed lymphoid-like. This avoids silently hiding a real conflict while preserving
    # the original upstream subtype for provenance and downstream auditing.
    cross_lineage_conflict = "cross_lineage_identity_conflict" in conflict_types
    if cross_lineage_conflict:
        resolved_subtype = "mixed lymphoid-like"
        identity_resolution_reason = (
            "strong gate-supported B/plasma-vs-T/NK cross-lineage evidence; "
            "resolved display identity broadened to mixed lymphoid-like"
        )
        resolved_identity_confidence = "low"
    else:
        resolved_subtype = subtype
        identity_resolution_reason = "no strong cross-lineage conflict; upstream subtype retained"
        resolved_identity_confidence = confidence

    selected_marker_set = IDENTITY_MARKERS.get(subtype)
    if selected_marker_set is None and subtype == "T/NK-like":
        selected_marker_set = IDENTITY_MARKERS["T cell-like"] | IDENTITY_MARKERS["NK-like"]
    if selected_marker_set is None and subtype == "lymphoid-like":
        selected_marker_set = set().union(*IDENTITY_MARKERS.values())
    selected_marker_set = selected_marker_set or set()

    available_selected = selected_marker_set if panel_genes is None else selected_marker_set & panel_genes
    detected_from_row = split_markers(node_row.get("major_identity_markers"))
    selected_detected = detected_from_row & available_selected if available_selected else set()

    return {
        "identity_top1_supported_label": top1_label,
        "identity_top1_supported_score": top1_ev.score,
        "identity_top2_supported_label": top2_label,
        "identity_top2_supported_score": top2_ev.score if top2_label else float("nan"),
        "identity_supported_score_gap": supported_gap,
        "identity_upstream_top1_score": upstream_top1_score,
        "identity_upstream_top2_score": upstream_top2_score,
        "identity_upstream_score_gap": upstream_gap,
        # Backward-compatible aliases, now in the same gate-supported score space.
        "identity_top1_label_v2": top1_label,
        "identity_top1_score_v2": top1_ev.score,
        "identity_top2_label_v2": top2_label,
        "identity_top2_score_v2": top2_ev.score if top2_label else float("nan"),
        "identity_score_gap_v2": supported_gap,
        "identity_selected_family": selected_family,
        "identity_top1_supported_family": top1_family,
        "identity_cross_lineage_conflict": cross_lineage_conflict,
        "major_subtype_upstream": subtype,
        "major_subtype_resolved": resolved_subtype,
        "identity_resolution_reason": identity_resolution_reason,
        "identity_confidence": confidence,
        "identity_confidence_resolved": resolved_identity_confidence,
        "identity_confidence_reason": confidence_reason,
        "identity_confidence_recomputed": recomputed_confidence,
        "identity_confidence_rule_match": confidence == recomputed_confidence,
        "identity_ambiguity_flag": bool(ambiguity_types),
        "identity_ambiguity_type": ";".join(ambiguity_types),
        "identity_conflict_flag": bool(conflict_types),
        "identity_conflict_type": ";".join(conflict_types),
        "identity_n_reference_markers": len(selected_marker_set),
        "identity_n_available_panel_markers": len(available_selected),
        "identity_n_detected_markers": len(selected_detected),
        "identity_detected_markers_v2": join_markers(selected_detected),
        "identity_panel_coverage": safe_ratio(len(available_selected), len(selected_marker_set)),
        "identity_detected_fraction_among_available": safe_ratio(len(selected_detected), len(available_selected)),
    }


def lookup_program_names_for_node(
    lookup: dict[tuple[str, str], ProgramEvidence], node: str
) -> set[str]:
    return {program for (n, program) in lookup if n == node}


# -----------------------------------------------------------------------------
# 7. State guardrail + conflict resolver
# -----------------------------------------------------------------------------


def state_score_dict(
    lookup: dict[tuple[str, str], ProgramEvidence], node: str
) -> dict[str, ProgramEvidence]:
    return {name: ev(lookup, node, name) for name in STATE_MARKERS}


def strict_state_gate(
    program: str,
    evidence: ProgramEvidence,
) -> tuple[bool, str]:
    """V2.3 program-specific specificity gate.

    The original workbook's generic gate is preserved as raw evidence. Final state
    labels use stricter program-specific rules to prevent nearly every metacell from
    passing four to six programs simultaneously.
    """
    m = evidence.matched_markers
    score = evidence.score
    hits = evidence.n_detected_markers if evidence.n_available_markers > 0 else evidence.n_hits

    if not evidence.gate_pass:
        return False, "upstream raw gate failed"

    if program == "proliferating":
        ok = hits >= 2 and score >= STATE_SCORE_THRESHOLDS[program]
        return ok, ">=2 proliferation markers and score>=0.45" if ok else "insufficient proliferation specificity"

    if program == "activated":
        ok = {"CD69", "IL2RA"}.issubset(m) and score >= STATE_SCORE_THRESHOLDS[program]
        return ok, "CD69+IL2RA and score>=0.45" if ok else "activated gate requires CD69+IL2RA with score>=0.45"

    if program == "regulatory":
        # Exact regulatory state requires FOXP3 plus additional compatible support.
        ok = (
            "FOXP3" in m
            and len(m & {"CTLA4", "IL2RA", "TIGIT"}) >= 1
            and score >= STATE_SCORE_THRESHOLDS[program]
        )
        return ok, "FOXP3 plus >=1 support marker and score>=0.45" if ok else "regulatory gate requires FOXP3-supported evidence"

    if program == "checkpoint-high":
        core_hits = len(m & CHECKPOINT_CORE)
        ok = hits >= 3 and core_hits >= 1 and score >= STATE_SCORE_THRESHOLDS[program]
        return ok, ">=3 checkpoint markers including >=1 core and score>=0.40" if ok else "checkpoint specificity gate failed"

    if program == "cytotoxic":
        core_hits = len(m & CYTOTOXIC_CORE)
        ok = hits >= 4 and core_hits >= 2 and score >= STATE_SCORE_THRESHOLDS[program]
        return ok, ">=4 cytotoxic markers including >=2 core and score>=0.42" if ok else "cytotoxic specificity gate failed"

    if program == "memory-like":
        # TCF7 is required as a stem/memory anchor; require two additional memory genes.
        other_hits = len(m & {"CCR7", "IL7R", "LTB", "SELL"})
        ok = "TCF7" in m and other_hits >= 2 and score >= STATE_SCORE_THRESHOLDS[program]
        return ok, "TCF7 plus >=2 memory support markers and score>=0.50" if ok else "memory specificity gate failed"

    if program == "interferon-responsive":
        ok = hits >= 3 and score >= STATE_SCORE_THRESHOLDS[program]
        return ok, ">=3 interferon markers and score>=0.45" if ok else "interferon specificity gate failed"

    return False, "unknown state program"


def strict_state_calls(
    states: dict[str, ProgramEvidence],
) -> tuple[dict[str, bool], dict[str, str]]:
    passed: dict[str, bool] = {}
    reasons: dict[str, str] = {}
    for name, evidence in states.items():
        ok, reason = strict_state_gate(name, evidence)
        passed[name] = ok
        reasons[name] = reason
    return passed, reasons


def tnk_exhaustion_evidence(
    states: dict[str, ProgramEvidence],
    strict_passed: dict[str, bool],
) -> tuple[bool, float, int, set[str]]:
    checkpoint = states["checkpoint-high"]
    cytotoxic = states["cytotoxic"]
    passed = strict_passed.get("checkpoint-high", False) and strict_passed.get("cytotoxic", False)
    if not passed:
        return False, 0.0, 0, set()
    score = math.sqrt(max(checkpoint.score, 0.0) * max(cytotoxic.score, 0.0))
    hits = min(checkpoint.n_detected_markers or checkpoint.n_hits, cytotoxic.n_detected_markers or cytotoxic.n_hits)
    markers = checkpoint.matched_markers | cytotoxic.matched_markers
    return True, score, hits, markers



@dataclass
class EmpiricalStateCalibration:
    """Within-program empirical calibration for cross-program state comparison.

    Each program is calibrated only against scores from the same program among nodes
    passing the V2.3 strict gate. The checkpoint+cytotoxic composite has its own
    empirical distribution. Percentiles are descriptive ranks, not probabilities.
    """

    sorted_scores: dict[str, np.ndarray]

    def percentile(self, program: str, score: float) -> float:
        arr = self.sorted_scores.get(program)
        if arr is None or len(arr) < CALIBRATION_MIN_N or not math.isfinite(score):
            return float("nan")
        left = int(np.searchsorted(arr, score, side="left"))
        right = int(np.searchsorted(arr, score, side="right"))
        return float((left + right) / (2.0 * len(arr)))

    def n_reference(self, program: str) -> int:
        arr = self.sorted_scores.get(program)
        return 0 if arr is None else int(len(arr))


def state_calibration_program_eligible(program: str, resolved_subtype: str) -> bool:
    """Return whether a node may enter a program-specific calibration reference pool.

    V2.3.1 intentionally separates broad programs from T/NK-specific programs.
    Proliferation, activation and interferon response may be calibrated across lineages.
    Checkpoint, cytotoxic, memory, regulatory and the checkpoint+cytotoxic composite
    are calibrated only in T/NK-compatible or broad/mixed lymphoid identities.

    Percentiles remain descriptive within-program ranks, not biological probabilities.
    """
    broad_programs = {"proliferating", "activated", "interferon-responsive"}
    if program in broad_programs:
        return True

    lymphoid_tnk_reference_subtypes = (
        T_CELL_SUBTYPES
        | TNK_AMBIGUOUS_SUBTYPES
        | {"NK-like", "lymphoid-like", "mixed lymphoid-like"}
    )
    return resolved_subtype in lymphoid_tnk_reference_subtypes


def build_state_calibration(
    unique_nodes: pd.DataFrame,
    lookup: dict[tuple[str, str], ProgramEvidence],
    resolved_subtype_by_node: dict[str, str],
) -> EmpiricalStateCalibration:
    """Build lineage-aware within-program empirical score distributions.

    Identity is resolved first. Each node then enters only biologically compatible
    calibration pools. In particular, B/plasma nodes cannot shape the percentile
    distributions for checkpoint-high, cytotoxic, memory-like, regulatory, or the
    checkpoint-high+cytotoxic composite. Broad/mixed lymphoid nodes remain eligible
    for these broad lymphoid reference pools, while their final wording is still
    controlled conservatively by ``resolve_state_call``.
    """
    values: dict[str, list[float]] = {name: [] for name in STATE_MARKERS}
    values["checkpoint-high+cytotoxic"] = []

    for _, row in unique_nodes.iterrows():
        node = as_str(row["node"])
        resolved_subtype = resolved_subtype_by_node.get(node, "unresolved")
        states = state_score_dict(lookup, node)
        strict_passed, _ = strict_state_calls(states)

        for name, passed in strict_passed.items():
            score = states[name].score
            if (
                passed
                and math.isfinite(score)
                and state_calibration_program_eligible(name, resolved_subtype)
            ):
                values[name].append(float(score))

        exhaustion_evidence, exhausted_score, _, _ = tnk_exhaustion_evidence(
            states, strict_passed
        )
        if (
            exhaustion_evidence
            and math.isfinite(exhausted_score)
            and state_calibration_program_eligible(
                "checkpoint-high+cytotoxic", resolved_subtype
            )
        ):
            values["checkpoint-high+cytotoxic"].append(float(exhausted_score))

    sorted_scores = {
        name: np.sort(np.asarray(vals, dtype=float))
        for name, vals in values.items()
        if vals
    }
    return EmpiricalStateCalibration(sorted_scores=sorted_scores)


def state_ambiguity_pair(a: str, b: str) -> bool:
    pair = frozenset({a, b})
    return pair in {
        frozenset({"memory-like", "exhausted-like"}),
        frozenset({"memory-like", "cytotoxic checkpoint-associated"}),
        frozenset({"regulatory", "cytotoxic"}),
        frozenset({"regulatory-like", "cytotoxic-like"}),
    }


def detect_true_state_conflicts(
    labels: set[str],
    candidate_scores: dict[str, float],
) -> tuple[bool, list[str]]:
    """Separate biological co-activation from genuine annotation conflict.

    Proliferation and interferon are orthogonal flags. Checkpoint+cytotoxic is a
    derived exhaustion axis, not a conflict. A true conflict is reserved for pairs
    that imply competing primary-state interpretations with no clear dominant score.
    """
    reasons: list[str] = []

    def close(a: str, b: str, margin: float = 0.15) -> bool:
        return abs(candidate_scores.get(a, 0.0) - candidate_scores.get(b, 0.0)) < margin

    if "memory-like" in labels and "exhausted-like" in labels and close("memory-like", "exhausted-like"):
        reasons.append("memory_vs_exhausted_primary_state_ambiguity")
    if "memory-like" in labels and "cytotoxic checkpoint-associated" in labels and close("memory-like", "cytotoxic checkpoint-associated"):
        reasons.append("memory_vs_checkpoint_cytotoxic_ambiguity")
    if "regulatory" in labels and "cytotoxic" in labels and close("regulatory", "cytotoxic"):
        reasons.append("regulatory_vs_cytotoxic_ambiguity")
    if "regulatory-like" in labels and "cytotoxic-like" in labels and close("regulatory-like", "cytotoxic-like"):
        reasons.append("regulatory_like_vs_cytotoxic_like_ambiguity")

    return bool(reasons), reasons


def resolve_state_call(
    node_row: pd.Series,
    lookup: dict[tuple[str, str], ProgramEvidence],
    calibration: EmpiricalStateCalibration,
    resolved_subtype: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any] | None]:
    """Resolve functional state with V2.3 strict gates and calibrated ranking.

    V2.3.1 retains the V2.3 resolver and changes calibration construction only:
    1. cross-lineage mixed lymphoid identity uses broad/safe state wording;
    2. old states are retained only when competitive after within-program empirical
       percentile calibration, rather than whenever they merely pass a strict gate.
    """
    node = as_str(node_row["node"])
    upstream_subtype = as_str(node_row.get("major_subtype")) or "unresolved"
    subtype = resolved_subtype or upstream_subtype
    old_functional_state = as_str(node_row.get("functional_state")) or "baseline-like"
    states = state_score_dict(lookup, node)
    strict_passed, strict_reasons = strict_state_calls(states)

    raw_passed = {name for name, evidence in states.items() if evidence.gate_pass}
    strict_passed_set = {name for name, ok in strict_passed.items() if ok}

    suppressed: list[str] = []
    guardrail_reason = ""
    allowed = set(strict_passed_set)
    if subtype in B_PLASMA_SUBTYPES:
        suppressed = sorted(allowed & B_PLASMA_FORBIDDEN_RAW_STATES)
        allowed -= B_PLASMA_FORBIDDEN_RAW_STATES
        if suppressed:
            guardrail_reason = "B/plasma lineage guardrail removed T/NK-specific strict state programs"

    proliferation_flag = strict_passed.get("proliferating", False)
    interferon_flag = strict_passed.get("interferon-responsive", False)

    exhaustion_evidence, exhausted_score, exhausted_hits, exhausted_markers = tnk_exhaustion_evidence(states, strict_passed)

    t_support = max(
        ev(lookup, node, "T cell-like").n_hits if ev(lookup, node, "T cell-like").gate_pass else 0,
        ev(lookup, node, "CD4 T-like").n_hits if ev(lookup, node, "CD4 T-like").gate_pass else 0,
        ev(lookup, node, "CD8 T-like").n_hits if ev(lookup, node, "CD8 T-like").gate_pass else 0,
    )
    exhaustion_wording_allowed = (
        subtype in T_CELL_SUBTYPES
        or (subtype in TNK_AMBIGUOUS_SUBTYPES and t_support >= 3)
    ) and exhaustion_evidence

    candidates: list[dict[str, Any]] = []

    def add_candidate(label: str, source_program: str) -> None:
        evidence = states[source_program]
        if source_program in allowed and strict_passed.get(source_program, False):
            candidates.append({
                "label": label,
                "source_program": source_program,
                "score": float(evidence.score),
                "n_hits": evidence.n_detected_markers or evidence.n_hits,
                "markers": evidence.matched_markers,
                "gate_pass": True,
            })

    if subtype in T_CELL_SUBTYPES or subtype in TNK_AMBIGUOUS_SUBTYPES:
        if exhaustion_wording_allowed:
            candidates.append({
                "label": "exhausted-like",
                "source_program": "checkpoint-high+cytotoxic",
                "score": exhausted_score,
                "n_hits": exhausted_hits,
                "markers": exhausted_markers,
                "gate_pass": True,
            })
        elif exhaustion_evidence:
            candidates.append({
                "label": "cytotoxic checkpoint-associated",
                "source_program": "checkpoint-high+cytotoxic",
                "score": exhausted_score,
                "n_hits": exhausted_hits,
                "markers": exhausted_markers,
                "gate_pass": True,
            })
        add_candidate("regulatory", "regulatory")
        if not exhaustion_evidence:
            add_candidate("cytotoxic", "cytotoxic")
        add_candidate("memory-like", "memory-like")
        add_candidate("activated", "activated")

    elif subtype == "NK-like":
        if exhaustion_evidence:
            candidates.append({
                "label": "cytotoxic checkpoint-associated",
                "source_program": "checkpoint-high+cytotoxic",
                "score": exhausted_score,
                "n_hits": exhausted_hits,
                "markers": exhausted_markers,
                "gate_pass": True,
            })
        else:
            add_candidate("cytotoxic", "cytotoxic")
        add_candidate("activated", "activated")

    elif subtype in B_PLASMA_SUBTYPES:
        add_candidate("activated", "activated")

    else:
        # Broad/unresolved/mixed lymphoid identities use safer wording and never receive
        # exact exhausted-like or regulatory labels solely from T/NK program evidence.
        if exhaustion_evidence:
            candidates.append({
                "label": "cytotoxic checkpoint-associated",
                "source_program": "checkpoint-high+cytotoxic",
                "score": exhausted_score,
                "n_hits": exhausted_hits,
                "markers": exhausted_markers,
                "gate_pass": True,
            })
        if strict_passed.get("regulatory", False):
            e = states["regulatory"]
            candidates.append({"label":"regulatory-like","source_program":"regulatory","score":float(e.score),"n_hits":e.n_detected_markers or e.n_hits,"markers":e.matched_markers,"gate_pass":True})
        if strict_passed.get("cytotoxic", False) and not exhaustion_evidence:
            e = states["cytotoxic"]
            candidates.append({"label":"cytotoxic-like","source_program":"cytotoxic","score":float(e.score),"n_hits":e.n_detected_markers or e.n_hits,"markers":e.matched_markers,"gate_pass":True})
        add_candidate("memory-like", "memory-like")
        add_candidate("activated", "activated")

    # Deduplicate by label.
    by_label: dict[str, dict[str, Any]] = {}
    for cand in candidates:
        if cand["label"] not in by_label or cand["score"] > by_label[cand["label"]]["score"]:
            by_label[cand["label"]] = cand
    candidates = list(by_label.values())

    # V2.3: calibrate each candidate within its own source-program distribution.
    tie_priority = {
        "exhausted-like": 6,
        "cytotoxic checkpoint-associated": 5,
        "regulatory": 5,
        "cytotoxic": 4,
        "regulatory-like": 4,
        "cytotoxic-like": 4,
        "memory-like": 3,
        "activated": 2,
    }
    for cand in candidates:
        cal = calibration.percentile(str(cand["source_program"]), float(cand["score"]))
        cand["calibrated_score"] = cal
        cand["calibration_n_reference"] = calibration.n_reference(str(cand["source_program"]))
        # Fallback only for rare programs with too few calibration references.
        cand["ranking_score"] = cal if math.isfinite(cal) else float(cand["score"])

    candidates.sort(
        key=lambda c: (float(c["ranking_score"]), float(c["score"]), tie_priority.get(c["label"], 0)),
        reverse=True,
    )

    old_parts = [x.strip() for x in old_functional_state.split(";") if x.strip()]
    old_had_proliferation = "proliferating" in old_parts
    old_primary = next((x for x in old_parts if x != "proliferating"), "baseline-like")

    candidate_by_label = {str(c["label"]): c for c in candidates}
    old_valid = old_primary in candidate_by_label
    invalid_reason = ""
    if old_primary == "baseline-like":
        old_valid = len(candidates) == 0
        if not old_valid:
            invalid_reason = "one or more specific V2.3 state programs passed"
    elif not old_valid:
        invalid_reason = "old state lacks V2.3 program-specific support or violates lineage wording"

    best = candidates[0] if candidates else None
    old_candidate = candidate_by_label.get(old_primary)
    old_state_retained = False
    old_state_competitive = False
    old_state_calibrated_gap_to_best = float("nan")

    if old_candidate is not None and best is not None:
        old_cal = float(old_candidate["ranking_score"])
        best_cal = float(best["ranking_score"])
        old_state_calibrated_gap_to_best = old_cal - best_cal
        margin = (
            CALIBRATED_AMBIGUITY_RETENTION_MARGIN
            if state_ambiguity_pair(old_primary, str(best["label"]))
            else CALIBRATED_RETENTION_MARGIN
        )
        old_state_competitive = old_state_calibrated_gap_to_best >= -margin

    if old_valid and old_primary == "baseline-like":
        primary = {"label":"baseline-like","source_program":"none","score":0.0,"n_hits":0,"markers":set(),"gate_pass":False,"calibrated_score":float("nan"),"calibration_n_reference":0,"ranking_score":0.0}
        decision_reason = "no specific V2.3 state program passed; baseline-like retained only as fallback"
        old_state_retained = True
    elif old_valid and old_candidate is not None and best is not None and old_state_competitive:
        primary = old_candidate
        old_state_retained = True
        if old_candidate["label"] == best["label"]:
            decision_reason = "old functional state retained because it is calibrated top-1 and passes V2.3 strict gates"
        else:
            decision_reason = (
                "old functional state retained because it passes V2.3 strict gates and remains "
                "competitive after within-program percentile calibration"
            )
    elif old_valid and best is not None:
        primary = best
        decision_reason = (
            "old functional state passed strict gates but was not competitive after within-program "
            "percentile calibration; replaced by calibrated best-supported state"
        )
    else:
        broad_safe_map = {
            "exhausted-like": "cytotoxic checkpoint-associated",
            "regulatory": "regulatory-like",
            "cytotoxic": "cytotoxic-like",
        }
        preferred_safe = broad_safe_map.get(old_primary, "")
        preferred = candidate_by_label.get(preferred_safe)
        if preferred is not None and best is not None:
            preferred_gap = float(preferred["ranking_score"]) - float(best["ranking_score"])
        else:
            preferred_gap = float("-inf")

        if preferred is not None and (best is None or preferred_gap >= -CALIBRATED_RETENTION_MARGIN):
            primary = preferred
            decision_reason = (
                f"old state rejected ({invalid_reason}); replaced by safer supported state {preferred_safe}, "
                "which remains competitive after calibration"
            )
        elif best is not None:
            primary = best
            decision_reason = f"old state rejected ({invalid_reason}); selected calibrated best-supported compatible state"
        elif interferon_flag:
            e = states["interferon-responsive"]
            cal = calibration.percentile("interferon-responsive", float(e.score))
            primary = {"label":"interferon-responsive","source_program":"interferon-responsive","score":float(e.score),"n_hits":e.n_detected_markers or e.n_hits,"markers":e.matched_markers,"gate_pass":True,"calibrated_score":cal,"calibration_n_reference":calibration.n_reference("interferon-responsive"),"ranking_score":cal if math.isfinite(cal) else float(e.score)}
            decision_reason = f"old state rejected ({invalid_reason}); interferon-responsive used as fallback"
        else:
            primary = {"label":"baseline-like","source_program":"none","score":0.0,"n_hits":0,"markers":set(),"gate_pass":False,"calibrated_score":float("nan"),"calibration_n_reference":0,"ranking_score":0.0}
            decision_reason = f"old state rejected ({invalid_reason}); no specific strict state passed"

    secondary = next((c for c in candidates if c["label"] != primary["label"]), None)
    primary_label = str(primary["label"])
    secondary_label = str(secondary["label"]) if secondary is not None else ""
    primary_score = float(primary["score"])
    secondary_score = float(secondary["score"]) if secondary is not None else float("nan")
    primary_calibrated = float(primary.get("ranking_score", float("nan")))
    secondary_calibrated = float(secondary.get("ranking_score", float("nan"))) if secondary is not None else float("nan")

    ranked_top1 = candidates[0] if candidates else primary
    ranked_top2 = candidates[1] if len(candidates) > 1 else None
    ranked_top1_label = str(ranked_top1["label"])
    ranked_top1_score = float(ranked_top1["score"])
    ranked_top2_label = str(ranked_top2["label"]) if ranked_top2 is not None else ""
    ranked_top2_score = float(ranked_top2["score"]) if ranked_top2 is not None else float("nan")
    ranked_score_gap = ranked_top1_score - ranked_top2_score if ranked_top2 is not None else ranked_top1_score

    selected_vs_best_competitor_gap = primary_score - secondary_score if secondary is not None else primary_score
    selected_state_not_top_scoring_flag = selected_vs_best_competitor_gap < 0

    calibrated_top1_label = str(ranked_top1["label"])
    calibrated_top1_score = float(ranked_top1.get("ranking_score", float("nan")))
    calibrated_top2_label = str(ranked_top2["label"]) if ranked_top2 is not None else ""
    calibrated_top2_score = float(ranked_top2.get("ranking_score", float("nan"))) if ranked_top2 is not None else float("nan")
    calibrated_rank_gap = calibrated_top1_score - calibrated_top2_score if ranked_top2 is not None else calibrated_top1_score
    selected_vs_calibrated_top1_gap = primary_calibrated - calibrated_top1_score
    selected_state_not_calibrated_top1_flag = selected_vs_calibrated_top1_gap < -1e-12

    candidate_calibrated_scores = {str(c["label"]): float(c["ranking_score"]) for c in candidates}
    candidate_labels = set(candidate_calibrated_scores)
    true_conflict, true_conflict_reasons = detect_true_state_conflicts(candidate_labels, candidate_calibrated_scores)
    multi_program_flag = len(strict_passed_set) > 1

    n_hits = int(primary["n_hits"])
    calibrated_margin_to_secondary = primary_calibrated - secondary_calibrated if secondary is not None else primary_calibrated
    if primary_label == "baseline-like":
        state_confidence = "low"
        state_conf_reason = "baseline-like is a fallback because no specific V2.3 state passed"
        state_resolution_status = "fallback"
    elif primary["gate_pass"] and n_hits >= 3 and primary_score >= 0.55 and (secondary is None or calibrated_margin_to_secondary >= 0.10):
        state_confidence = "high"
        state_conf_reason = "strict state gate passed with >=3 markers, score>=0.55 and calibrated margin>=0.10"
        state_resolution_status = "resolved"
    elif primary["gate_pass"] and n_hits >= 2 and primary_score >= 0.45:
        state_confidence = "medium"
        state_conf_reason = "strict state gate passed with sufficient markers and score>=0.45"
        state_resolution_status = "resolved_with_overlap" if multi_program_flag else "resolved"
    else:
        state_confidence = "low"
        state_conf_reason = "state evidence remains weak or ambiguous after strict gating and calibration"
        state_resolution_status = "ambiguous"

    display_proliferation = proliferation_flag or (old_had_proliferation and states["proliferating"].gate_pass and states["proliferating"].score >= 0.40)
    if display_proliferation:
        functional_state = "proliferating" if primary_label == "baseline-like" else f"proliferating; {primary_label}"
    else:
        functional_state = primary_label

    selected_markers = set(primary["markers"])
    if display_proliferation:
        selected_markers |= states["proliferating"].matched_markers
    if interferon_flag:
        selected_markers |= states["interferon-responsive"].matched_markers

    all_raw_scores = {name: round(states[name].score, 6) for name in STATE_MARKERS if states[name].gate_pass}
    all_strict_scores = {name: round(states[name].score, 6) for name in STATE_MARKERS if strict_passed.get(name, False)}
    all_calibrated_scores = {
        str(c["label"]): round(float(c["ranking_score"]), 6)
        for c in candidates
    }

    out = {
        "raw_state_candidates": ";".join(sorted(raw_passed)),
        "strict_state_candidates": ";".join(sorted(strict_passed_set)),
        "lineage_filtered_state_candidates": ";".join(sorted(allowed)),
        "suppressed_state_candidates": ";".join(suppressed),
        "primary_state": primary_label,
        "secondary_state": secondary_label,
        "functional_state": functional_state,
        "proliferation_flag": display_proliferation,
        "interferon_flag": interferon_flag,
        "state_multi_program_flag": multi_program_flag,
        "state_multi_program_count": len(strict_passed_set),
        "state_conflict_flag": true_conflict,
        "state_conflict_reason": ";".join(true_conflict_reasons),
        "state_resolution_status": state_resolution_status,
        "state_confidence": state_confidence,
        "state_confidence_reason": state_conf_reason,
        "state_primary_score": primary_score,
        "state_secondary_score": secondary_score,
        "state_score_gap": ranked_score_gap,
        "state_ranked_top1": ranked_top1_label,
        "state_ranked_top1_score": ranked_top1_score,
        "state_ranked_top2": ranked_top2_label,
        "state_ranked_top2_score": ranked_top2_score,
        "state_ranked_score_gap": ranked_score_gap,
        "state_selected_vs_best_competitor_gap": selected_vs_best_competitor_gap,
        "selected_state_not_top_scoring_flag": selected_state_not_top_scoring_flag,
        "state_calibrated_top1": calibrated_top1_label,
        "state_calibrated_top1_score": calibrated_top1_score,
        "state_calibrated_top2": calibrated_top2_label,
        "state_calibrated_top2_score": calibrated_top2_score,
        "state_calibrated_rank_gap": calibrated_rank_gap,
        "state_selected_calibrated_score": primary_calibrated,
        "state_selected_vs_calibrated_top1_gap": selected_vs_calibrated_top1_gap,
        "selected_state_not_calibrated_top1_flag": selected_state_not_calibrated_top1_flag,
        "old_state_calibrated_gap_to_best": old_state_calibrated_gap_to_best,
        "old_state_competitive_after_calibration": old_state_competitive,
        "state_primary_source_program": primary["source_program"],
        "state_primary_n_markers": n_hits,
        "state_markers_v2_3": join_markers(selected_markers),
        "state_decision_reason": decision_reason,
        "old_state_retained": old_state_retained,
        "lineage_state_compatibility": "pass",
        "all_raw_passed_state_scores": json.dumps(all_raw_scores, ensure_ascii=False),
        "all_strict_passed_state_scores": json.dumps(all_strict_scores, ensure_ascii=False),
        "all_calibrated_candidate_scores": json.dumps(all_calibrated_scores, ensure_ascii=False),
        "strict_state_gate_reasons": json.dumps(strict_reasons, ensure_ascii=False),
    }

    guardrail_audit = {
        "node": node,
        "major_subtype_upstream": upstream_subtype,
        "major_subtype_resolved": subtype,
        "old_functional_state": old_functional_state,
        "raw_state_candidates": ";".join(sorted(raw_passed)),
        "strict_state_candidates": ";".join(sorted(strict_passed_set)),
        "suppressed_states": ";".join(suppressed),
        "guardrail_applied": bool(suppressed) or (subtype in B_PLASMA_SUBTYPES and old_primary in {"exhausted-like","regulatory","cytotoxic","memory-like"}),
        "guardrail_reason": guardrail_reason or invalid_reason,
        "final_functional_state": functional_state,
    }

    audit_row: dict[str, Any] | None = None
    if multi_program_flag or true_conflict or not old_valid or selected_state_not_calibrated_top1_flag:
        audit_row = {
            "node": node,
            "major_subtype_upstream": upstream_subtype,
            "major_subtype_resolved": subtype,
            "old_functional_state": old_functional_state,
            "raw_state_candidates": ";".join(sorted(raw_passed)),
            "strict_state_candidates": ";".join(sorted(strict_passed_set)),
            "candidate_states": ";".join(str(c["label"]) for c in candidates),
            "candidate_raw_scores": ";".join(f"{c['label']}={c['score']:.6f}" for c in candidates),
            "candidate_calibrated_scores": ";".join(f"{c['label']}={c['ranking_score']:.6f}" for c in candidates),
            "selected_primary_state": primary_label,
            "selected_secondary_state": secondary_label,
            "state_calibrated_top1": calibrated_top1_label,
            "state_calibrated_top1_score": calibrated_top1_score,
            "state_selected_calibrated_score": primary_calibrated,
            "state_selected_vs_calibrated_top1_gap": selected_vs_calibrated_top1_gap,
            "selected_state_not_calibrated_top1_flag": selected_state_not_calibrated_top1_flag,
            "state_multi_program_flag": multi_program_flag,
            "state_multi_program_count": len(strict_passed_set),
            "state_conflict_flag": true_conflict,
            "state_conflict_reason": ";".join(true_conflict_reasons),
            "state_confidence": state_confidence,
            "state_resolution_status": state_resolution_status,
            "old_state_retained": old_state_retained,
            "old_state_competitive_after_calibration": old_state_competitive,
            "old_state_calibrated_gap_to_best": old_state_calibrated_gap_to_best,
            "state_decision_reason": decision_reason,
        }

    return out, guardrail_audit, audit_row


# -----------------------------------------------------------------------------
# 8. Metacell QC
# -----------------------------------------------------------------------------


def metacell_size_flag(n: int) -> str:
    if n <= 0:
        return "unknown"
    if n < 10:
        return "very_small"
    if n < 20:
        return "small"
    return "adequate"


# -----------------------------------------------------------------------------
# 9. Display label and transition
# -----------------------------------------------------------------------------


def build_display_label(subtype: str, functional_state: str) -> str:
    subtype = subtype or "unresolved"
    functional_state = functional_state or "baseline-like"
    return f"{subtype} | {functional_state}"



def classify_transition(
    source_subtype: str,
    target_subtype: str,
    source_state: str,
    target_state: str,
) -> tuple[str, str]:
    subtype_same = source_subtype == target_subtype
    state_same = source_state == target_state

    if subtype_same and state_same:
        t = "state_maintenance"
        interpretation = "Identity annotation and functional state are maintained along the inferred edge."
    elif not subtype_same and state_same:
        t = "subtype_annotation_shift"
        interpretation = (
            "The inferred edge links nodes with different subtype annotations while the functional state is maintained; "
            "this is an annotation shift, not by itself proof of lineage conversion."
        )
    elif subtype_same and not state_same:
        t = "functional_state_change"
        interpretation = (
            "The inferred edge retains the same subtype annotation but changes the functional-state label."
        )
    else:
        t = "compound_change"
        interpretation = (
            "Both subtype annotation and functional-state label change along the inferred edge; "
            "this remains a model-inferred state transition rather than experimentally validated lineage conversion."
        )
    return t, interpretation


# -----------------------------------------------------------------------------
# 10. Workbook IO
# -----------------------------------------------------------------------------


def read_required_sheets(path: Path) -> dict[str, pd.DataFrame]:
    if not path.is_file():
        raise FileNotFoundError(path)
    xls = pd.ExcelFile(path)
    required = {"总表_节点标签", "总表_边转变", "规则与程序分数"}
    missing = required - set(xls.sheet_names)
    if missing:
        raise ValueError(f"输入工作簿缺少必要 sheet: {sorted(missing)}")
    return {name: pd.read_excel(path, sheet_name=name) for name in xls.sheet_names}



def validate_node_table(nodes: pd.DataFrame) -> None:
    required = {
        "node",
        "major_compartment",
        "major_subtype",
        "functional_state",
        "display_label",
        "top1_score",
        "top2_score",
        "score_gap",
        "identity_gate_pass",
        "metacell_n_cells",
        "trajectory",
        "root_id",
    }
    missing = required - set(nodes.columns)
    if missing:
        raise ValueError(f"总表_节点标签缺少必要列: {sorted(missing)}")


# -----------------------------------------------------------------------------
# 11. Main annotation repair
# -----------------------------------------------------------------------------


def repair_annotations(
    sheets: dict[str, pd.DataFrame],
    panel_genes: set[str] | None,
    panel_source: str,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    dict[str, Any],
]:
    nodes = sheets["总表_节点标签"].copy()
    edges = sheets["总表_边转变"].copy()
    scores = sheets["规则与程序分数"].copy()
    validate_node_table(nodes)

    lookup = build_program_lookup(scores, panel_genes)

    # One evidence row per unique node; trajectory duplicates are merged back later.
    unique_nodes = nodes.drop_duplicates(subset=["node"], keep="first").copy()

    # V2.3.1: resolve identity first, then build lineage-aware state calibration pools.
    # This prevents B/plasma nodes from shaping T/NK-specific percentile references.
    identity_by_node: dict[str, dict[str, Any]] = {}
    resolved_subtype_by_node: dict[str, str] = {}
    for _, row in unique_nodes.iterrows():
        node = as_str(row["node"])
        identity = compute_identity_call(row, lookup, panel_genes)
        identity_by_node[node] = identity
        upstream = as_str(row.get("major_subtype")) or "unresolved"
        resolved_subtype_by_node[node] = as_str(identity.get("major_subtype_resolved")) or upstream

    calibration = build_state_calibration(
        unique_nodes, lookup, resolved_subtype_by_node
    )

    node_updates: list[dict[str, Any]] = []
    guardrail_rows: list[dict[str, Any]] = []
    state_conflict_rows: list[dict[str, Any]] = []
    identity_conflict_rows: list[dict[str, Any]] = []

    for _, row in unique_nodes.iterrows():
        node = as_str(row["node"])
        identity = identity_by_node[node]
        subtype_upstream = as_str(row.get("major_subtype")) or "unresolved"
        subtype_resolved = as_str(identity.get("major_subtype_resolved")) or subtype_upstream
        state, guardrail, state_conflict = resolve_state_call(
            row, lookup, calibration, resolved_subtype=subtype_resolved
        )

        n_cells = as_int(row.get("metacell_n_cells"), 0)
        size_flag = metacell_size_flag(n_cells)

        display = build_display_label(subtype_resolved, state["functional_state"])
        overall = confidence_min(identity["identity_confidence_resolved"], state["state_confidence"])

        # Final guardrail verification uses the resolved display identity.
        final_state_lower = state["functional_state"].lower()
        forbidden_terms = ("exhausted", "regulatory", "cytotoxic", "memory-like", "checkpoint")
        final_guardrail_violation = subtype_resolved in B_PLASMA_SUBTYPES and any(
            term in final_state_lower for term in forbidden_terms
        )

        update = {
            "node": node,
            **identity,
            **state,
            "display_label_v2": display,
            "overall_annotation_confidence": overall,
            "metacell_size_flag": size_flag,
            "small_metacell_flag": size_flag in {"small", "very_small"},
            "very_small_metacell_flag": size_flag == "very_small",
            "panel_gene_source": panel_source,
            "annotation_rule_version": ANNOTATION_RULE_VERSION,
            "final_guardrail_violation": final_guardrail_violation,
        }
        node_updates.append(update)
        guardrail["final_guardrail_violation"] = final_guardrail_violation
        guardrail_rows.append(guardrail)

        if state_conflict is not None:
            state_conflict_rows.append(state_conflict)

        if identity["identity_ambiguity_flag"] or identity["identity_conflict_flag"]:
            identity_conflict_rows.append(
                {
                    "node": node,
                    "major_subtype_upstream": subtype_upstream,
                    "major_subtype_resolved": subtype_resolved,
                    "identity_top1_supported_label": identity["identity_top1_supported_label"],
                    "identity_top1_supported_score": identity["identity_top1_supported_score"],
                    "identity_top2_supported_label": identity["identity_top2_supported_label"],
                    "identity_top2_supported_score": identity["identity_top2_supported_score"],
                    "identity_supported_score_gap": identity["identity_supported_score_gap"],
                    "identity_selected_family": identity["identity_selected_family"],
                    "identity_top1_supported_family": identity["identity_top1_supported_family"],
                    "identity_cross_lineage_conflict": identity["identity_cross_lineage_conflict"],
                    "identity_confidence": identity["identity_confidence"],
                    "identity_ambiguity_flag": identity["identity_ambiguity_flag"],
                    "identity_ambiguity_type": identity["identity_ambiguity_type"],
                    "identity_conflict_flag": identity["identity_conflict_flag"],
                    "identity_conflict_type": identity["identity_conflict_type"],
                    "identity_confidence_reason": identity["identity_confidence_reason"],
                }
            )

    updates_df = pd.DataFrame(node_updates)
    guardrail_df = pd.DataFrame(guardrail_rows)
    state_conflict_df = pd.DataFrame(state_conflict_rows)
    identity_conflict_df = pd.DataFrame(identity_conflict_rows)

    # Merge V2 decisions into every trajectory-specific node row.
    nodes_v2 = nodes.merge(updates_df, on="node", how="left", validate="many_to_one")

    # Preserve original columns but expose V2 state as canonical columns.
    nodes_v2 = nodes_v2.rename(
        columns={
            "confidence": "confidence_v1",
            "functional_state_x": "functional_state_v1" if "functional_state_x" in nodes_v2.columns else "functional_state_x",
        }
    )

    # merge() only adds suffixes for overlapping update columns.
    if "functional_state_x" in nodes_v2.columns:
        nodes_v2 = nodes_v2.rename(columns={"functional_state_x": "functional_state_v1"})
    elif "functional_state" in nodes_v2.columns:
        nodes_v2 = nodes_v2.rename(columns={"functional_state": "functional_state_v1"})

    if "display_label" in nodes_v2.columns:
        nodes_v2 = nodes_v2.rename(columns={"display_label": "display_label_v1"})

    if "functional_state_y" in nodes_v2.columns:
        nodes_v2 = nodes_v2.rename(columns={"functional_state_y": "functional_state_v2"})
    elif "functional_state" in updates_df.columns and "functional_state" not in nodes_v2.columns:
        # Defensive branch; normally merge creates functional_state_y.
        nodes_v2["functional_state_v2"] = nodes_v2["node"].map(
            updates_df.set_index("node")["functional_state"]
        )

    # Canonical V2 aliases for easy downstream use.
    if "functional_state_v2" not in nodes_v2.columns:
        nodes_v2["functional_state_v2"] = nodes_v2["node"].map(
            updates_df.set_index("node")["functional_state"]
        )
    nodes_v2["functional_state"] = nodes_v2["functional_state_v2"]
    nodes_v2["display_label"] = nodes_v2["display_label_v2"]

    # Safe parent label refresh within each trajectory row using updated labels.
    node_label_map = updates_df.set_index("node")["display_label_v2"].to_dict()
    nodes_v2["parent_label_v2"] = nodes_v2["parent_nodes"].map(
        lambda x: "; ".join(node_label_map.get(n.strip(), n.strip()) for n in as_str(x).split(";") if n.strip())
    )

    # Before-after audit on unique nodes.
    unique_old = nodes.drop_duplicates("node", keep="first").set_index("node")
    unique_new = nodes_v2.drop_duplicates("node", keep="first").set_index("node")
    before_after = pd.DataFrame(index=unique_new.index)
    before_after["display_label_v1"] = unique_old["display_label"]
    before_after["display_label_v2"] = unique_new["display_label"]
    before_after["major_subtype_upstream"] = unique_new["major_subtype_upstream"]
    before_after["major_subtype_resolved"] = unique_new["major_subtype_resolved"]
    before_after["functional_state_v1"] = unique_old["functional_state"]
    before_after["functional_state_v2_3"] = unique_new["functional_state"]
    before_after["confidence_v1"] = unique_old["confidence"]
    before_after["identity_confidence_v2_3"] = unique_new["identity_confidence_resolved"]
    before_after["state_confidence_v2_3"] = unique_new["state_confidence"]
    before_after["overall_annotation_confidence_v2_3"] = unique_new["overall_annotation_confidence"]
    before_after["display_label_changed"] = before_after["display_label_v1"] != before_after["display_label_v2"]
    before_after["state_changed"] = before_after["functional_state_v1"] != before_after["functional_state_v2_3"]
    before_after["identity_resolved_changed"] = before_after["major_subtype_upstream"] != before_after["major_subtype_resolved"]
    before_after["label_changed"] = before_after["state_changed"] | before_after["identity_resolved_changed"]
    before_after["metacell_n_cells"] = unique_new["metacell_n_cells"]
    before_after["metacell_size_flag"] = unique_new["metacell_size_flag"]
    before_after = before_after.reset_index()

    # Rebuild edge table from updated node annotations.
    unique_new_reset = nodes_v2.drop_duplicates("node", keep="first").copy()
    node_info = unique_new_reset.set_index("node").to_dict(orient="index")

    edge_rows: list[dict[str, Any]] = []
    for _, row in edges.iterrows():
        source = as_str(row.get("source"))
        target = as_str(row.get("target"))
        src = node_info.get(source, {})
        tgt = node_info.get(target, {})

        source_subtype = as_str(src.get("major_subtype_resolved")) or as_str(src.get("major_subtype"))
        target_subtype = as_str(tgt.get("major_subtype_resolved")) or as_str(tgt.get("major_subtype"))
        source_state = as_str(src.get("functional_state"))
        target_state = as_str(tgt.get("functional_state"))
        transition_type, transition_interpretation = classify_transition(
            source_subtype,
            target_subtype,
            source_state,
            target_state,
        )
        inferred_transition = (
            f"{as_str(src.get('display_label'))} → {as_str(tgt.get('display_label'))}"
        )

        out = dict(row)
        out.update(
            {
                "source_label_v2": as_str(src.get("display_label")),
                "target_label_v2": as_str(tgt.get("display_label")),
                "source_identity_confidence": as_str(src.get("identity_confidence")),
                "target_identity_confidence": as_str(tgt.get("identity_confidence")),
                "source_state_confidence": as_str(src.get("state_confidence")),
                "target_state_confidence": as_str(tgt.get("state_confidence")),
                "source_major_subtype_v2_3": source_subtype,
                "target_major_subtype_v2_3": target_subtype,
                "source_functional_state_v2_3": source_state,
                "target_functional_state_v2_3": target_state,
                "inferred_state_transition": inferred_transition,
                "transition_type_v2": transition_type,
                "transition_interpretation_v2": transition_interpretation,
                "edge_internal_gate_pass": bool_value(row.get("edge_truth_gate_pass", False)),
                "edge_external_validation_status": "not externally validated",
                "annotation_rule_version": ANNOTATION_RULE_VERSION,
            }
        )
        edge_rows.append(out)

    edges_v2 = pd.DataFrame(edge_rows)

    # QC summary on unique nodes.
    unique_v2 = nodes_v2.drop_duplicates("node", keep="first")
    final_guardrail_violations = int(unique_v2["final_guardrail_violation"].fillna(False).astype(bool).sum())
    n_changed = int(before_after["label_changed"].sum())
    n_display_changed = int(before_after["display_label_changed"].sum())

    def conf_counts(col: str) -> dict[str, int]:
        vc = unique_v2[col].value_counts().to_dict()
        return {level: int(vc.get(level, 0)) for level in ["high", "medium", "low"]}

    identity_counts = conf_counts("identity_confidence")
    state_counts = conf_counts("state_confidence")
    overall_counts = conf_counts("overall_annotation_confidence")

    qc = {
        "annotation_rule_version": ANNOTATION_RULE_VERSION,
        "n_unique_nodes": int(unique_v2["node"].nunique()),
        "n_trajectory_specific_node_rows": int(len(nodes_v2)),
        "n_edges": int(len(edges_v2)),
        "n_label_changed": n_changed,
        "label_changed_fraction": float(n_changed / max(len(unique_v2), 1)),
        "n_display_label_changed": n_display_changed,
        "display_label_changed_fraction": float(n_display_changed / max(len(unique_v2), 1)),
        "identity_confidence_high": identity_counts["high"],
        "identity_confidence_medium": identity_counts["medium"],
        "identity_confidence_low": identity_counts["low"],
        "state_confidence_high": state_counts["high"],
        "state_confidence_medium": state_counts["medium"],
        "state_confidence_low": state_counts["low"],
        "overall_confidence_high": overall_counts["high"],
        "overall_confidence_medium": overall_counts["medium"],
        "overall_confidence_low": overall_counts["low"],
        "n_identity_ambiguity": int(unique_v2["identity_ambiguity_flag"].fillna(False).astype(bool).sum()),
        "n_identity_conflict": int(unique_v2["identity_conflict_flag"].fillna(False).astype(bool).sum()),
        "n_state_multi_program": int(unique_v2["state_multi_program_flag"].fillna(False).astype(bool).sum()),
        "n_state_conflict": int(unique_v2["state_conflict_flag"].fillna(False).astype(bool).sum()),
        "mean_strict_state_program_count": float(pd.to_numeric(unique_v2["state_multi_program_count"], errors="coerce").mean()),
        "state_calibration_lineage_aware": True,
        "state_calibration_reference_counts": json.dumps(
            {name: calibration.n_reference(name) for name in sorted(calibration.sorted_scores)},
            ensure_ascii=False,
            sort_keys=True,
        ),
        "n_b_plasma_nodes_excluded_from_tnk_specific_calibration": int(
            sum(1 for subtype in resolved_subtype_by_node.values() if subtype in B_PLASMA_SUBTYPES)
        ),
        "n_identity_cross_lineage_conflict": int(unique_v2["identity_cross_lineage_conflict"].fillna(False).astype(bool).sum()),
        "n_identity_resolved_mixed_lymphoid": int((unique_v2["major_subtype_resolved"] == "mixed lymphoid-like").sum()),
        "n_selected_state_not_top_scoring": int(unique_v2["selected_state_not_top_scoring_flag"].fillna(False).astype(bool).sum()),
        "n_selected_state_below_best_by_gt_0_10": int((pd.to_numeric(unique_v2["state_selected_vs_best_competitor_gap"], errors="coerce") < -0.10).sum()),
        "n_selected_state_not_calibrated_top1": int(unique_v2["selected_state_not_calibrated_top1_flag"].fillna(False).astype(bool).sum()),
        "n_old_state_retained_after_calibration": int(unique_v2["old_state_retained"].fillna(False).astype(bool).sum()),
        "n_old_state_rejected_as_noncompetitive": int((
            unique_v2["state_decision_reason"].fillna("").astype(str).str.contains("not competitive after within-program percentile calibration", regex=False)
        ).sum()),
        "n_guardrail_applied": int(guardrail_df["guardrail_applied"].fillna(False).astype(bool).sum()),
        "final_guardrail_violation_count": final_guardrail_violations,
        "n_small_metacells_lt20": int((unique_v2["metacell_n_cells"].fillna(0).astype(float) < 20).sum()),
        "n_very_small_metacells_lt10": int((unique_v2["metacell_n_cells"].fillna(0).astype(float) < 10).sum()),
        "median_metacell_n_cells": float(pd.to_numeric(unique_v2["metacell_n_cells"], errors="coerce").median()),
        "panel_gene_source": panel_source,
        "pilot_acceptance": (
            "FAIL"
            if final_guardrail_violations > 0
            else (
                "PASS_WITH_STATIC_PANEL_FALLBACK"
                if panel_source == "STATIC_RULE_MARKER_FALLBACK_NOT_TRUE_PANEL"
                else (
                    "PASS_WITH_AUDIT_WARNINGS"
                    if int(unique_v2["state_conflict_flag"].fillna(False).astype(bool).sum()) > 0
                    else "PASS"
                )
            )
        ),
    }

    return (
        nodes_v2,
        edges_v2,
        before_after,
        guardrail_df,
        state_conflict_df,
        identity_conflict_df,
        qc,
    )


# -----------------------------------------------------------------------------
# 12. Export
# -----------------------------------------------------------------------------


def style_excel_writer(writer: pd.ExcelWriter, sheet_to_df: dict[str, pd.DataFrame]) -> None:
    """Best-effort formatting. Works when xlsxwriter is available."""
    try:
        workbook = writer.book
        header_fmt = workbook.add_format(
            {
                "bold": True,
                "bg_color": "#D9EAF7",
                "border": 1,
                "text_wrap": True,
                "valign": "top",
            }
        )
        wrap_fmt = workbook.add_format({"text_wrap": True, "valign": "top"})
        for sheet_name, df in sheet_to_df.items():
            worksheet = writer.sheets[sheet_name]
            worksheet.freeze_panes(1, 0)
            worksheet.autofilter(0, 0, max(len(df), 1), max(len(df.columns) - 1, 0))
            for col_idx, col in enumerate(df.columns):
                worksheet.write(0, col_idx, col, header_fmt)
                sample = [len(str(col))]
                if len(df):
                    vals = df[col].head(200).fillna("").astype(str)
                    sample.extend(vals.map(len).tolist())
                width = min(max(sample) + 2, 42)
                worksheet.set_column(col_idx, col_idx, max(width, 10), wrap_fmt)
    except Exception:
        # Formatting must never block data export.
        pass



def export_outputs(
    output_dir: Path,
    dataset: str,
    input_sheets: dict[str, pd.DataFrame],
    nodes_v2: pd.DataFrame,
    edges_v2: pd.DataFrame,
    before_after: pd.DataFrame,
    guardrail: pd.DataFrame,
    state_conflicts: pd.DataFrame,
    identity_conflicts: pd.DataFrame,
    qc: dict[str, Any],
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)

    workbook_path = output_dir / f"{dataset}_trajectory_node_biological_labels_detailed_v2_3_1.xlsx"
    node_csv = output_dir / f"{dataset}_node_annotations_v2_3_1.csv"
    edge_csv = output_dir / f"{dataset}_edge_transitions_v2_3_1.csv"
    before_after_csv = output_dir / f"{dataset}_before_after_annotation_v2_3_1.csv"
    guardrail_csv = output_dir / f"{dataset}_guardrail_audit_v2_3_1.csv"
    state_conflict_csv = output_dir / f"{dataset}_state_conflict_audit_v2_3_1.csv"
    identity_conflict_csv = output_dir / f"{dataset}_identity_conflict_audit_v2_3_1.csv"
    qc_csv = output_dir / f"{dataset}_annotation_qc_v2_3_1.csv"
    qc_json = output_dir / f"{dataset}_annotation_qc_v2_3_1.json"

    nodes_v2.to_csv(node_csv, index=False, encoding="utf-8-sig")
    edges_v2.to_csv(edge_csv, index=False, encoding="utf-8-sig")
    before_after.to_csv(before_after_csv, index=False, encoding="utf-8-sig")
    guardrail.to_csv(guardrail_csv, index=False, encoding="utf-8-sig")
    state_conflicts.to_csv(state_conflict_csv, index=False, encoding="utf-8-sig")
    identity_conflicts.to_csv(identity_conflict_csv, index=False, encoding="utf-8-sig")
    pd.DataFrame([qc]).to_csv(qc_csv, index=False, encoding="utf-8-sig")
    qc_json.write_text(json.dumps(qc, ensure_ascii=False, indent=2), encoding="utf-8")

    # Build a concise README for the new workbook.
    readme_v2 = pd.DataFrame(
        [
            ["项目", f"{dataset} · Truth-First biological annotation V2.3.1"],
            ["规则版本", ANNOTATION_RULE_VERSION],
            ["核心变化", "cross-lineage identity resolution + lineage-aware calibrated state ranking"],
            ["状态规则", "raw program → strict gate → resolved identity → lineage-aware within-program percentile calibration → calibrated resolver → final state"],
            ["B/plasma guardrail", "禁止复用 T/NK-specific memory/cytotoxic/checkpoint/regulatory/exhausted-like labels"],
            ["树拓扑", "完全不修改；本脚本仅修正标签决策层与 edge annotation"],
            ["最终 guardrail violations", qc["final_guardrail_violation_count"]],
            ["标签发生变化的唯一节点数", qc["n_label_changed"]],
            ["pilot acceptance", qc["pilot_acceptance"]],
            ["panel gene source", qc["panel_gene_source"]],
        ],
        columns=["项目", "V2.3.1结果"],
    )

    rule_v2 = pd.DataFrame(
        [
            ["identity confidence", "high: gate pass + >=3 hits + score>=0.45 + gap>=0.10"],
            ["identity confidence", "medium: gate pass + >=2 hits + score>=0.30 + gap>=0.06"],
            ["identity confidence", "otherwise low; broad fallback retained"],
            ["state order", "raw gate → program-specific strict gate → lineage guardrail → co-activation/conflict resolver → final state"],
            ["exhausted-like", "T-lineage-compatible identity + strict checkpoint-high + strict cytotoxic; exact NK uses broader checkpoint-associated cytotoxic wording"],
            ["B/plasma", "forbid current T/NK-specific regulatory/checkpoint/cytotoxic/memory/exhausted labels"],
            ["broad lymphoid", "checkpoint+cytotoxic becomes cytotoxic checkpoint-associated, not exhausted-like"],
            ["cross-lineage identity", "strong B/plasma-vs-T/NK conflict → preserve upstream subtype + resolved display identity=mixed lymphoid-like"],
            ["state calibration", "compare candidates using lineage-aware within-program empirical percentiles; old state retained only if calibrated-competitive"],
            ["edge", "biological_transition renamed/interpreted as inferred_state_transition"],
            ["confidence", "baseline-like is low-confidence fallback; overall=min(identity_confidence,state_confidence)"],
        ],
        columns=["规则", "V2.3.1执行逻辑"],
    )

    export_sheets: dict[str, pd.DataFrame] = {
        "README_V2_3_1": readme_v2,
        "总表_节点标签_V2_3_1": nodes_v2,
        "总表_边转变_V2_3_1": edges_v2,
        "标签前后对比": before_after,
        "Guardrail审计": guardrail,
        "State冲突审计": state_conflicts,
        "Identity冲突审计": identity_conflicts,
        "QC摘要": pd.DataFrame([qc]),
        "规则说明_V2_3_1": rule_v2,
    }

    # Preserve the original audit/evidence sheets when present.
    for original_name in ["轨迹序列", "候选审计", "规则与程序分数", "输入来源", "规则说明"]:
        if original_name in input_sheets:
            safe_name = original_name if original_name not in export_sheets else f"{original_name}_V1"
            export_sheets[safe_name] = input_sheets[original_name]

    try:
        import xlsxwriter  # noqa: F401
        excel_engine = "xlsxwriter"
    except ImportError:
        excel_engine = "openpyxl"

    with pd.ExcelWriter(workbook_path, engine=excel_engine) as writer:
        for sheet_name, df in export_sheets.items():
            safe_sheet = sheet_name[:31]
            df.to_excel(writer, sheet_name=safe_sheet, index=False)
        if excel_engine == "xlsxwriter":
            style_excel_writer(writer, {k[:31]: v for k, v in export_sheets.items()})

    return workbook_path



def infer_raw_h5ad_from_workbook(
    sheets: dict[str, pd.DataFrame],
) -> Path | None:
    """Try to recover the raw h5ad path recorded in the workbook input-source sheet."""
    source = sheets.get("输入来源")
    if source is None or source.empty:
        return None
    role_col = "文件角色" if "文件角色" in source.columns else source.columns[0]
    path_col = "绝对路径" if "绝对路径" in source.columns else (source.columns[1] if len(source.columns) > 1 else None)
    if path_col is None:
        return None
    for _, row in source.iterrows():
        role = as_str(row.get(role_col)).lower()
        if "raw expression" in role or "raw" in role and "expression" in role:
            value = as_str(row.get(path_col))
            if value:
                return Path(value)
    return None


def resolve_panel_source(
    explicit_raw_h5ad: Path | None,
    sheets: dict[str, pd.DataFrame],
    allow_static_panel_fallback: bool,
) -> tuple[set[str] | None, str]:
    candidate = explicit_raw_h5ad or infer_raw_h5ad_from_workbook(sheets)
    if candidate is not None and candidate.is_file():
        return load_panel_genes(candidate)
    if candidate is not None and not candidate.is_file() and explicit_raw_h5ad is not None:
        raise FileNotFoundError(f"--raw-h5ad 不存在: {candidate}")
    if allow_static_panel_fallback:
        return None, "STATIC_RULE_MARKER_FALLBACK_NOT_TRUE_PANEL"
    recorded = str(candidate) if candidate is not None else "<not recorded>"
    raise FileNotFoundError(
        "V2.3 默认要求真实 raw h5ad 以执行 panel-aware evidence。"
        f" 工作簿记录/推断路径为: {recorded}。"
        " 请确认该文件存在，或显式传 --raw-h5ad；仅用于调试时可加 --allow-static-panel-fallback。"
    )

# -----------------------------------------------------------------------------
# 13. CLI
# -----------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Repair Truth-First metacell biological annotation decision layer (V2.3.1)."
    )
    p.add_argument("--input-workbook", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--dataset", default="xenium_breast")
    p.add_argument(
        "--raw-h5ad",
        type=Path,
        default=None,
        help="Optional explicit raw h5ad. If omitted, V2.3.1 tries the path recorded in 输入来源.",
    )
    p.add_argument(
        "--allow-static-panel-fallback",
        action="store_true",
        help="Debug only: allow static rule-marker fallback when raw h5ad is unavailable.",
    )
    return p


def main() -> int:
    args = build_parser().parse_args()

    print("[1/6] 读取输入工作簿...", flush=True)
    sheets = read_required_sheets(args.input_workbook)

    print("[2/6] 读取真实 panel genes（显式路径或工作簿输入来源）...", flush=True)
    panel_genes, panel_source = resolve_panel_source(
        args.raw_h5ad, sheets, args.allow_static_panel_fallback
    )

    print(f"[2/6] panel source: {panel_source}", flush=True)

    print("[3/6] 重算 identity confidence、state、guardrail 与 conflict...", flush=True)
    (
        nodes_v2,
        edges_v2,
        before_after,
        guardrail,
        state_conflicts,
        identity_conflicts,
        qc,
    ) = repair_annotations(sheets, panel_genes, panel_source)

    print("[4/6] 执行强制 QC...", flush=True)
    if qc["final_guardrail_violation_count"] != 0:
        raise RuntimeError(
            f"V2 guardrail 仍有 {qc['final_guardrail_violation_count']} 个违规节点，拒绝标记 PASS。"
        )

    print("[5/6] 导出 V2 工作簿与审计文件...", flush=True)
    workbook_path = export_outputs(
        output_dir=args.output_dir,
        dataset=args.dataset,
        input_sheets=sheets,
        nodes_v2=nodes_v2,
        edges_v2=edges_v2,
        before_after=before_after,
        guardrail=guardrail,
        state_conflicts=state_conflicts,
        identity_conflicts=identity_conflicts,
        qc=qc,
    )

    print("[6/6] 完成。", flush=True)
    print(json.dumps(qc, ensure_ascii=False, indent=2), flush=True)
    print(f"\nV2.3.1 workbook: {workbook_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
