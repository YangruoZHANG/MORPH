#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Shared utilities for GSE245582 post-soft biological explainability.

Only downstream explanation files are written. Frozen CASCAT outputs,
root discovery, soft assignment, CMI-E, interaction definitions, and v6.3
annotation are read-only inputs.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
import textwrap
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DATASET = "GSE245582"
LABEL_VERSION = "v6.3"
LABEL_COLUMN = "display_label"
LABEL_SOURCE_TEXT = "CellMarker v6.3 display_label"
LABEL_LOADER_REFERENCE = "algorithm\\标签\\make_soft_assignment_overview_biolabel_fast.py"
ANNOTATION_LOGIC_REFERENCE = "algorithm\\标签\\trajectory_marker_cellmarker_detailed.py"
RANDOM_SEED = 20260709

ROOT_COLORS = {
    0: "#D1495B",
    1: "#2E5EAA",
    2: "#3E8E68",
    3: "#8A5FA2",
    4: "#D9843B",
    5: "#3C8FA8",
    6: "#C06C84",
    7: "#6C757D",
}
EVENT_COLORS = {
    "collision": "#D9A441",
    "promotion": "#2E9E44",
    "inhibition": "#B64342",
}

EVIDENCE_COLUMNS = [
    "dataset",
    "node",
    "node_id",
    "node_name",
    "display_label",
    "major_label",
    "v5_detailed_label",
    "annotation_mode",
    "display_label_source",
    "detailed_confidence",
    "fallback_reason",
    "candidate_major",
    "major_compatible",
    "strong_unanchored_candidate",
    "matched_symbols",
    "present_genes",
    "state_conflict",
    "state_concordance_reason",
    "exact_cellmarker_name_verified",
    "context_specific_label",
    "context_match",
    "cancer_context_gate_active",
    "cancer_context_match",
    "cancer_context_reason",
    "state_gate_pass",
    "state_concordance_pass",
]


def common_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--project-root", required=True)
    parser.add_argument("--final-root", required=True)
    parser.add_argument("--dataset", default=DATASET)
    return parser


def normalize_path(path_text: str, kind: str) -> Path:
    p = Path(path_text)
    if p.exists():
        return p.resolve()
    fixed = str(path_text).replace("妗岄潰", "桌面")
    p2 = Path(fixed)
    if p2.exists():
        return p2.resolve()
    cwd = Path.cwd().resolve()
    if cwd.name == "BASE_CASCAT":
        if kind == "project":
            return cwd
        if kind == "final":
            return (cwd / "outputs" / "outputs").resolve()
    return p


def output_root(project_root: Path) -> Path:
    return project_root / "outputs" / "CB_figure" / "trajectory_postsoft_explainability_GSE245582_v1"


def ensure_structure(out_root: Path) -> None:
    dirs = [
        "00_manifest",
        "00_qc",
        "01_cmi_e/figures",
        "01_cmi_e/tables",
        "01_cmi_e/reports",
        "02_tree_tree_interactions/global",
        "02_tree_tree_interactions/collision/figures",
        "02_tree_tree_interactions/collision/reports",
        "02_tree_tree_interactions/promotion/figures",
        "02_tree_tree_interactions/promotion/reports",
        "02_tree_tree_interactions/inhibition/figures",
        "02_tree_tree_interactions/inhibition/reports",
        "02_tree_tree_interactions/tables",
        "02_tree_tree_interactions/reports",
        "03_tree_refinement/figures",
        "03_tree_refinement/tables",
        "03_tree_refinement/reports",
        "04_final_trajectory_biology/figures",
        "04_final_trajectory_biology/tables",
        "04_final_trajectory_biology/reports",
        "05_master_report",
    ]
    for d in dirs:
        (out_root / d).mkdir(parents=True, exist_ok=True)


def run_dir(final_root: Path, dataset: str = DATASET) -> Path:
    p = final_root / "trees_v6_cmi_e" / f"{dataset}_metacell"
    if not p.is_dir():
        raise FileNotFoundError(f"Primary final trajectory directory missing: {p}")
    return p


def annotation_file(project_root: Path, dataset: str = DATASET) -> Path:
    return (
        project_root
        / "data"
        / "标签"
        / "trajectory_marker_cellmarker_detailed"
        / dataset
        / f"{dataset}_node_cellmarker_detailed_annotation_v6_3.csv"
    )


def clean_label(value: Any) -> str:
    if pd.isna(value):
        return ""
    text = str(value).strip()
    if text.lower() in {"nan", "none", "null", "na"}:
        return ""
    return re.sub(r"\s+", " ", text)


def parse_int(value: Any) -> int | None:
    if pd.isna(value):
        return None
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)) and np.isfinite(value):
        return int(value)
    text = str(value).strip()
    if re.fullmatch(r"-?\d+(\.0+)?", text):
        return int(float(text))
    match = re.search(r"(-?\d+)$", text)
    return int(match.group(1)) if match else None


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.is_file() else pd.DataFrame()


def write_md(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(text).strip() + "\n", encoding="utf-8")


def save_fig_all(fig: plt.Figure, stem: Path, dpi: int = 300) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".png"), dpi=dpi, bbox_inches="tight", facecolor="white")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def copy_or_save_svg_for_existing_pdf(stem: Path) -> None:
    # Placeholder intentionally not converting. Wrappers monkey-patch accepted
    # matplotlib save helpers so SVGs are emitted from the original figures.
    return


def load_v63_labels(project_root: Path, dataset: str = DATASET, n_nodes: int | None = None) -> pd.DataFrame:
    """Canonical v6.3 loader following make_soft_assignment_overview_biolabel_fast_v2.

    Unlike that reference wrapper's multi-version fallback, this task requires
    v6.3 and fails if the v6.3 file or display_label is unavailable.
    """
    path = annotation_file(project_root, dataset)
    if not path.is_file():
        raise FileNotFoundError(f"Required v6.3 annotation file is missing: {path}")
    ann = pd.read_csv(path)
    node_col = next((c for c in ["node", "node_id", "metacell", "metacell_id"] if c in ann.columns), None)
    if node_col is None:
        raise ValueError("v6.3 annotation has no recognized node column")
    if LABEL_COLUMN not in ann.columns:
        raise ValueError("v6.3 annotation has no display_label column")
    ann = ann.copy()
    ann["node_id"] = pd.to_numeric(ann[node_col], errors="coerce")
    ann = ann.dropna(subset=["node_id"]).copy()
    ann["node_id"] = ann["node_id"].astype(int)
    if n_nodes is not None:
        ann = ann[(ann["node_id"] >= 0) & (ann["node_id"] < int(n_nodes))].copy()
    for col in EVIDENCE_COLUMNS:
        if col not in ann.columns:
            ann[col] = ""
    ann["display_label"] = ann["display_label"].map(clean_label)
    ann["major_label"] = ann["major_label"].map(clean_label)
    ann["label_version"] = LABEL_VERSION
    ann["label_source"] = LABEL_SOURCE_TEXT
    return ann[["node_id"] + [c for c in EVIDENCE_COLUMNS if c != "node_id"] + ["label_version", "label_source"]].drop_duplicates("node_id")


def label_map(ann: pd.DataFrame) -> dict[int, dict[str, Any]]:
    return {int(r["node_id"]): dict(r) for _, r in ann.iterrows()}


def label_for(ann_map: dict[int, dict[str, Any]], node: Any) -> str:
    nid = parse_int(node)
    if nid is None:
        return ""
    return clean_label(ann_map.get(nid, {}).get("display_label", ""))


def major_for(ann_map: dict[int, dict[str, Any]], node: Any) -> str:
    nid = parse_int(node)
    if nid is None:
        return ""
    return clean_label(ann_map.get(nid, {}).get("major_label", ""))


def markers_for(ann_map: dict[int, dict[str, Any]], node: Any, max_n: int = 5) -> str:
    nid = parse_int(node)
    raw = clean_label(ann_map.get(nid, {}).get("matched_symbols", "")) if nid is not None else ""
    parts = [p.strip() for p in re.split(r"[;,\|]", raw) if p.strip()]
    return "; ".join(parts[:max_n])


def annotation_stats(ann: pd.DataFrame) -> dict[str, int]:
    mode = ann["annotation_mode"].astype(str)
    conf = ann["detailed_confidence"].astype(str)
    exact = mode.str.contains("exact_cellmarker", case=False, na=False)
    fallback = mode.str.contains("fallback", case=False, na=False) | ann["display_label_source"].astype(str).str.contains("fallback", case=False, na=False)
    return {
        "n_annotation_nodes": int(len(ann)),
        "n_nodes_with_v6_3_label": int(ann["display_label"].astype(str).str.strip().ne("").sum()),
        "n_nodes_missing_v6_3_label": int(ann["display_label"].astype(str).str.strip().eq("").sum()),
        "n_exact_cellmarker_labels": int(exact.sum()),
        "n_v5_fallback_labels": int(fallback.sum()),
        "n_high_confidence_exact": int((exact & conf.str.contains("high", case=False, na=False)).sum()),
        "n_medium_confidence_exact": int((exact & conf.str.contains("medium", case=False, na=False)).sum()),
    }


def sanity_check_labels(ann: pd.DataFrame) -> list[str]:
    expected_nodes = [2, 10, 11, 24, 25, 40, 59]
    lookup = label_map(ann)
    errors = []
    for node in expected_nodes:
        actual_loaded = label_for(lookup, node)
        csv_actual = ann.loc[ann["node_id"] == node, "display_label"]
        if not csv_actual.empty and actual_loaded != clean_label(csv_actual.iloc[0]):
            errors.append(f"N{node} loaded label differs from v6.3 CSV")
    forbidden = {"Tumor/epi", "Inflam neut", "Matrix CAF"}
    bad = ann[ann["display_label"].astype(str).str.strip().isin(forbidden)]
    if not bad.empty:
        errors.append("shortened labels detected as loaded display_label")
    return errors


def standardize_edges(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["root_pos", "source", "target", "source_name", "target_name"])
    out = df.copy()
    s_col = next((c for c in ["source", "edge_source", "from", "parent"] if c in out.columns), None)
    t_col = next((c for c in ["target", "edge_target", "to", "child"] if c in out.columns), None)
    if s_col is None or t_col is None:
        return pd.DataFrame(columns=["root_pos", "source", "target", "source_name", "target_name"])
    out["source"] = out[s_col].map(parse_int)
    out["target"] = out[t_col].map(parse_int)
    out = out.dropna(subset=["source", "target"]).copy()
    out["source"] = out["source"].astype(int)
    out["target"] = out["target"].astype(int)
    if "root_pos" not in out.columns:
        out["root_pos"] = -1
    out["root_pos"] = pd.to_numeric(out["root_pos"], errors="coerce").fillna(-1).astype(int)
    if "source_name" not in out.columns:
        out["source_name"] = out["source"].map(lambda x: f"MC_{int(x):05d}")
    if "target_name" not in out.columns:
        out["target_name"] = out["target"].map(lambda x: f"MC_{int(x):05d}")
    return out


def edge_key(root_pos: Any, source: Any, target: Any) -> tuple[int, int, int]:
    rp = int(parse_int(root_pos) if parse_int(root_pos) is not None else -1)
    s = int(parse_int(source))
    t = int(parse_int(target))
    return (rp, min(s, t), max(s, t))


def load_roots(run_dir_: Path, soft: pd.DataFrame | None = None) -> pd.DataFrame:
    roots = read_csv(run_dir_ / "resolved_roots.csv")
    if roots.empty and soft is not None and not soft.empty:
        roots = soft[["root_pos", "root_index", "root_id"]].drop_duplicates("root_pos")
    if roots.empty:
        raise FileNotFoundError("No roots can be identified from resolved_roots.csv or soft_membership.csv")
    roots = roots.copy()
    if "root_pos" not in roots.columns:
        roots["root_pos"] = pd.to_numeric(roots.get("root_rank", pd.Series(range(1, len(roots) + 1))), errors="coerce") - 1
    if "root_index" not in roots.columns:
        roots["root_index"] = pd.to_numeric(roots.get("resolved_index", roots.get("subset_index", np.nan)), errors="coerce")
    if "root_id" not in roots.columns:
        roots["root_id"] = roots["root_index"].map(lambda x: f"MC_{int(x):05d}" if pd.notna(x) else "")
    roots["root_pos"] = pd.to_numeric(roots["root_pos"], errors="coerce")
    roots["root_index"] = pd.to_numeric(roots["root_index"], errors="coerce")
    roots = roots.dropna(subset=["root_pos", "root_index"]).copy()
    roots["root_pos"] = roots["root_pos"].astype(int)
    roots["root_index"] = roots["root_index"].astype(int)
    return roots.drop_duplicates("root_pos").sort_values("root_pos")


def load_coordinates(project_root: Path, final_root: Path, dataset: str = DATASET) -> tuple[pd.DataFrame, str]:
    candidates = [
        final_root / "trees_v6_cmi_e" / f"{dataset}_metacell" / "comparison_umap_coordinates.csv",
        final_root / "trees_v6_cmi_e" / f"{dataset}_metacell" / "layout_coords.csv",
        final_root / "trees" / f"{dataset}_metacell" / "comparison_figures" / "comparison_umap_coordinates.csv",
        final_root / "trees" / f"{dataset}_metacell" / "umap_figures" / "layout_coords.csv",
    ]
    for path in candidates:
        if path.is_file():
            df = pd.read_csv(path)
            n_col = next((c for c in ["node_id", "node", "metacell", "meta_index"] if c in df.columns), None)
            x_col = next((c for c in ["umap_1", "x", "UMAP1"] if c in df.columns), None)
            y_col = next((c for c in ["umap_2", "y", "UMAP2"] if c in df.columns), None)
            if n_col and x_col and y_col:
                out = pd.DataFrame({"node_id": df[n_col].map(parse_int), "x": pd.to_numeric(df[x_col], errors="coerce"), "y": pd.to_numeric(df[y_col], errors="coerce")}).dropna()
                out["node_id"] = out["node_id"].astype(int)
                return out.drop_duplicates("node_id"), str(path)
    raise FileNotFoundError("No accepted coordinate source found")


def wrap_label(text: str, width: int = 28) -> str:
    lines = []
    for raw in str(text).splitlines():
        line = clean_label(raw)
        if line:
            lines.extend(textwrap.wrap(line, width=width, break_long_words=False) or [line])
    return "\n".join(lines)


def add_label(ax: plt.Axes, xy: tuple[float, float], text: str, slot: int = 0, color: str = "#222222") -> None:
    offsets = [(0.25, 0.20), (-0.30, 0.22), (0.25, -0.25), (-0.30, -0.25), (0.42, 0.0), (-0.44, 0.0)]
    dx, dy = offsets[slot % len(offsets)]
    ax.annotate(
        wrap_label(text),
        xy=xy,
        xytext=(xy[0] + dx, xy[1] + dy),
        fontsize=6.4,
        ha="left" if dx >= 0 else "right",
        va="center",
        color=color,
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#C8CED8", lw=0.45, alpha=0.94),
        arrowprops=dict(arrowstyle="-", color="#AEB4BD", lw=0.45, shrinkA=0, shrinkB=3),
        zorder=20,
    )


def cmi_counts(cmi: pd.DataFrame) -> dict[str, int]:
    labels = cmi.get("cmi_e_edge_label", pd.Series(dtype=str)).astype(str)
    return {
        "total": int(len(cmi)),
        "stable": int(labels.str.contains("stable|support", case=False, na=False).sum()),
        "confounded": int(labels.str.contains("confounded", case=False, na=False).sum()),
        "weak": int(labels.str.contains("weak|ambiguous", case=False, na=False).sum()),
        "conflict": int(labels.str.contains("conflict", case=False, na=False).sum()),
    }


def join_node_evidence(prefix: str, node: Any, ann_map: dict[int, dict[str, Any]]) -> dict[str, Any]:
    nid = parse_int(node)
    src = ann_map.get(int(nid), {}) if nid is not None else {}
    fields = {
        f"{prefix}_display_label": clean_label(src.get("display_label", "")),
        f"{prefix}_major_label": clean_label(src.get("major_label", "")),
        f"{prefix}_annotation_mode": clean_label(src.get("annotation_mode", "")),
        f"{prefix}_detailed_confidence": clean_label(src.get("detailed_confidence", "")),
    }
    for col in ["matched_symbols", "present_genes", "fallback_reason", "display_label_source", "state_concordance_reason"]:
        fields[f"{prefix}_{col}"] = clean_label(src.get(col, ""))
    return fields


def confidence_weight(mode: Any, confidence: Any) -> float:
    text = (clean_label(mode) + " " + clean_label(confidence)).lower()
    if "exact" in text and "high" in text:
        return 1.0
    if "exact" in text and "medium" in text:
        return 0.85
    if "fallback" in text and "high" in text:
        return 0.75
    if "fallback" in text and "medium" in text:
        return 0.60
    return 0.40


def load_final_pseudotime(run_dir_: Path) -> tuple[pd.DataFrame, str]:
    for name in ["final_constrained_pseudotime_by_root.csv", "final_selected_pseudotime.csv", "pseudotime_table.csv", "progression_scores_long.csv"]:
        df = read_csv(run_dir_ / name)
        if df.empty:
            continue
        pt_col = next((c for c in ["constrained_pseudotime", "selected_pseudotime", "pseudotime", "hybrid_pseudotime", "progression_score_pseudotime"] if c in df.columns), None)
        if pt_col is None:
            continue
        out = df.copy()
        node_col = next((c for c in ["node_id", "node", "metacell_id"] if c in out.columns), None)
        if node_col is None:
            continue
        out["node_id"] = out[node_col].map(parse_int)
        out["root_pos"] = pd.to_numeric(out.get("root_pos", -1), errors="coerce").fillna(-1).astype(int)
        out["pseudotime"] = pd.to_numeric(out[pt_col], errors="coerce")
        out = out.dropna(subset=["node_id", "pseudotime"]).copy()
        out["node_id"] = out["node_id"].astype(int)
        return out, name
    raise FileNotFoundError("No final pseudotime source found")


def normalize_pt(pt: pd.DataFrame) -> pd.DataFrame:
    out = pt.copy()
    out["pseudotime01"] = np.nan
    out["phase_definition"] = "fixed_thirds"
    out["phase"] = ""
    for rp, sub in out.groupby("root_pos"):
        vals = pd.to_numeric(sub["pseudotime"], errors="coerce")
        mn, mx = vals.min(), vals.max()
        norm = (vals - mn) / (mx - mn) if pd.notna(mx) and mx > mn else pd.Series(0.0, index=sub.index)
        out.loc[sub.index, "pseudotime01"] = norm
        phases = pd.cut(norm, [-0.001, 1 / 3, 2 / 3, 1.001], labels=["early", "middle", "late"]).astype(str)
        if {"early", "middle", "late"} - set(phases):
            q = pd.qcut(vals.rank(method="first"), q=min(3, len(vals)), labels=False, duplicates="drop")
            phases = q.map({0: "early", 1: "middle", 2: "late"}).fillna("early").astype(str)
            out.loc[sub.index, "phase_definition"] = "rank_tertiles_fallback"
        out.loc[sub.index, "phase"] = phases
    return out


def process_class(major_counts: Counter) -> str:
    if not major_counts:
        return "mixed multicompartment trajectory association"
    top = max(major_counts, key=major_counts.get)
    total = max(1, sum(major_counts.values()))
    if len(major_counts) >= 3 and major_counts[top] / total < 0.50:
        return "mixed multicompartment trajectory association"
    low = top.lower()
    if "tumor" in low or "epithelial" in low:
        return "tumor-state progression"
    if "fibroblast" in low or "caf" in low:
        return "stromal remodeling"
    if any(x in low for x in ["t/nk", "macrophage", "granulocyte", "dendritic", "b/plasma", "mast"]):
        return "immune-state progression"
    if "endothelial" in low:
        return "microenvironmental remodeling"
    return "state transition"


def run_python_script(script: Path, project_root: Path, final_root: Path, dataset: str) -> int:
    cmd = [sys.executable, str(script), "--project-root", str(project_root), "--final-root", str(final_root), "--dataset", dataset]
    return subprocess.run(cmd, cwd=str(project_root)).returncode


def summary_path(out_root: Path) -> Path:
    return out_root / "00_qc" / "GSE245582_postsoft_summary_v1.json"


def save_summary(out_root: Path, summary: dict[str, Any]) -> None:
    summary_path(out_root).write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


def load_summary(out_root: Path) -> dict[str, Any]:
    p = summary_path(out_root)
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}


def count_ext(path: Path, ext: str) -> int:
    return len(list(path.rglob(f"*.{ext}")))
