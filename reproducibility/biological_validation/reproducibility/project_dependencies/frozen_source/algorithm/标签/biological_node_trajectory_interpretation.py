#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
biological_node_trajectory_interpretation.py

Root-wise biological interpretation figure in a more publication-style layout.

Compared with v3, this version follows the user's requested visual logic:
1) one figure per root trajectory;
2) upper-left: a marker / state landscape scatter inspired by published labeled-scatter plots;
3) upper-right: a cluster-colored trajectory map inspired by cluster-labeled trajectory figures;
4) bottom: explicit biological interpretation text for this root trajectory.

Outputs
-------
For each dataset:
  <out_root>/<dataset>/
      <dataset>_node_biological_labels_v7_2_2.csv
      <dataset>_trajectory_biological_summary_v7_2_2.csv
      trajectory_per_root/
          <dataset>_root_R0_biological_story_v7_2_2.png
          <dataset>_root_R1_biological_story_v7_2_2.png
          ...

Example
-------
python algorithm\标签\biological_node_trajectory_interpretation.py `
  --project-root D:\桌面\BASE_CASCAT `
  --final-root D:\桌面\BASE_CASCAT\outputs\outputs `
  --dense-root D:\桌面\BASE_CASCAT\outputs\raw_cell_dense_embedding_bundle `
  --datasets GSE245582
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import importlib
import re
import sys
import textwrap
from pathlib import Path
from typing import Any

ALGORITHM_ROOT = Path(__file__).resolve().parents[1]
for p in [ALGORITHM_ROOT, ALGORITHM_ROOT / "建树", ALGORITHM_ROOT / "可视化", ALGORITHM_ROOT / "标签"]:
    sp = str(p)
    if sp not in sys.path:
        sys.path.insert(0, sp)

import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import matplotlib.patheffects as pe
import numpy as np
import pandas as pd

DEFAULT_DATASETS = [
    "GSE",
    "GSE193460",
    "GSE245582",
    "xenium_breast",
    "xenium_lung",
    "xenium_melanoma",
    "xenium_pancreatic",
]

INK = "#1A1D21"
MUTED = "#5E6670"
BORDER = "#D3D8DE"
GRID = "#ECEFF3"
CONTEXT_GREY = "#B8C0CC"
ROOT_COLORS = [
    "#D1495B", "#2E5EAA", "#3E8E68", "#8A5FA2", "#D9843B",
    "#3C8FA8", "#C06C84", "#6C757D", "#B08900", "#8B5E3C",
]

BASE_COLORS = {
    "Background": "#A9B7C6",
    "Tumor/Epithelial": "#E98A2C",
    "T/NK": "#3B8BC2",
    "B/Plasma": "#8D63B8",
    "Myeloid": "#D14B61",
    "Stromal/Fibroblast": "#4F9D68",
    "Endothelial": "#3BA6A6",
    "Mast": "#B08900",
    "Mixed/ambiguous": "#7B7F86",
    "Unassigned": "#BFC5CC",
    "Other": "#D0D4DA",
}

PROGRAMS = {
    "epithelial": ["EPCAM", "KRT8", "KRT18", "KRT19", "KRT7", "KRT17", "MUC1", "TACSTD2", "CLDN3", "CLDN4"],
    "cell_cycle": ["MKI67", "TOP2A", "PCNA", "TYMS", "MCM2", "MCM5", "MCM6", "UBE2C", "CENPF", "STMN1"],
    "emt": ["VIM", "FN1", "SNAI1", "SNAI2", "ZEB1", "ZEB2", "TWIST1", "COL1A1", "COL1A2", "ITGA5", "TAGLN"],
    "hypoxia": ["CA9", "VEGFA", "LDHA", "ENO1", "SLC2A1", "DDIT3", "BNIP3", "HIF1A"],
    "ifn_inflammatory": ["ISG15", "IFI6", "IFIT1", "IFIT2", "IFIT3", "MX1", "OAS1", "OAS2", "STAT1", "CXCL10"],
    "antigen_presentation": ["HLA-DRA", "HLA-DRB1", "HLA-DPA1", "HLA-DPB1", "HLA-A", "HLA-B", "HLA-C", "B2M", "TAP1"],
    "cytotoxic_tnk": ["NKG7", "GNLY", "GZMB", "GZMA", "PRF1", "KLRD1", "CTSW", "CST7"],
    "exhausted_t": ["PDCD1", "CTLA4", "LAG3", "HAVCR2", "TIGIT", "TOX", "CXCL13"],
    "memory_t": ["IL7R", "CCR7", "TCF7", "LTB", "SELL", "LEF1"],
    "t_cell_core": ["CD3D", "CD3E", "CD2", "TRAC", "TRBC1", "TRBC2"],
    "b_plasma": ["MS4A1", "CD79A", "CD79B", "MZB1", "JCHAIN", "IGHG1", "IGKC", "SDC1", "XBP1"],
    "macrophage": ["LYZ", "LST1", "TYROBP", "FCER1G", "C1QA", "C1QB", "C1QC", "CD68", "AIF1", "MS4A7"],
    "dendritic": ["FCER1A", "CLEC10A", "CD1C", "ITGAX", "LILRA4", "GZMB", "IRF7"],
    "fibroblast": ["COL1A1", "COL1A2", "COL3A1", "DCN", "LUM", "FAP", "PDGFRA", "PDGFRB"],
    "myofibroblast": ["ACTA2", "TAGLN", "MYL9", "TPM2", "COL1A1", "COL1A2"],
    "endothelial": ["PECAM1", "VWF", "KDR", "FLT1", "ENG", "ESAM", "CLDN5", "RAMP2", "PLVAP"],
}

PROGRAM_DISPLAY = {
    "epithelial": "epithelial",
    "cell_cycle": "proliferative",
    "emt": "EMT/mesenchymal",
    "hypoxia": "hypoxic/stress",
    "ifn_inflammatory": "IFN/inflammatory",
    "antigen_presentation": "antigen presentation",
    "cytotoxic_tnk": "cytotoxic T/NK",
    "exhausted_t": "exhausted T",
    "memory_t": "memory T",
    "t_cell_core": "T-cell core",
    "b_plasma": "B/plasma",
    "macrophage": "macrophage",
    "dendritic": "dendritic",
    "fibroblast": "fibroblast",
    "myofibroblast": "myofibroblast",
    "endothelial": "endothelial",
}

GENE_BLACKLIST_PREFIXES = ("MT-", "RPL", "RPS", "MTRNR", "MALAT1")
CLUSTER_COLUMN_CANDIDATES = [
    "graph_constrained_cluster", "constrained_cluster", "cluster", "cluster_label", "cluster_name",
    "graph_cluster", "leiden", "louvain", "community", "group", "graph_group"
]


def root_color(root_pos: int) -> str:
    return ROOT_COLORS[int(root_pos) % len(ROOT_COLORS)]


def parse_datasets(values: list[str]) -> list[str]:
    out = []
    for v in values:
        if str(v).lower() == "all":
            return DEFAULT_DATASETS.copy()
        for part in str(v).split(","):
            part = part.strip()
            if part and part not in out:
                out.append(part)
    return out


def read_csv(path: Path) -> pd.DataFrame:
    if not path.is_file():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()


def require_anndata():
    try:
        import anndata as ad
        return ad
    except Exception as e:
        raise ImportError("This script needs anndata. Install it with: pip install anndata") from e


def resolve_metacell_h5ad(final_root: Path, dataset: str) -> Path:
    candidates = [
        final_root / "metacell_inputs" / f"{dataset}_metacell.h5ad",
        final_root.parent / "metacell_inputs" / f"{dataset}_metacell.h5ad",
        final_root.parent / "outputs" / "metacell_inputs" / f"{dataset}_metacell.h5ad",
    ]
    for base in [final_root, *final_root.parents]:
        candidates.insert(0, base / "data" / "metacell_inputs" / f"{dataset}_metacell.h5ad")
    for p in candidates:
        if p.is_file():
            return p
    raise FileNotFoundError("No metacell h5ad found: " + " | ".join(str(p) for p in candidates))


def resolve_tree_dir(final_root: Path, dataset: str) -> Path:
    candidates = [
        final_root / "trees_v6_cmi_e" / f"{dataset}_metacell",
        final_root / "trees" / f"{dataset}_metacell",
        final_root / f"{dataset}_metacell",
    ]
    for p in candidates:
        if p.is_dir():
            return p
    raise FileNotFoundError("No final tree directory found: " + " | ".join(str(p) for p in candidates))


def normalize_node_name(value: Any, obs_names: list[str]) -> str | None:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    s = str(value)
    if s in obs_names:
        return s
    try:
        i = int(float(s))
        if 0 <= i < len(obs_names):
            return obs_names[i]
        cand = f"MC_{i:05d}"
        if cand in obs_names:
            return cand
    except Exception:
        pass
    m = re.search(r"(\d+)", s)
    if m:
        i = int(m.group(1))
        cand = f"MC_{i:05d}"
        if cand in obs_names:
            return cand
        if 0 <= i < len(obs_names):
            return obs_names[i]
    return s if s else None


def short_node_name(node_name: str) -> str:
    m = re.search(r"(\d+)$", str(node_name))
    if m:
        return f"C{int(m.group(1)):02d}"
    return str(node_name).replace("MC_", "C")


def parse_composition(x: Any) -> dict[str, float]:
    if isinstance(x, dict):
        return {str(k): float(v) for k, v in x.items() if pd.notna(v)}
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return {}
    s = str(x).strip()
    if not s:
        return {}
    for parser in [json.loads, ast.literal_eval]:
        try:
            obj = parser(s)
            if isinstance(obj, dict):
                return {str(k): float(v) for k, v in obj.items() if pd.notna(v)}
        except Exception:
            pass
    out = {}
    for part in re.split(r"[;,|]", s):
        if ":" in part:
            k, v = part.split(":", 1)
            try:
                out[k.strip()] = float(v)
            except Exception:
                pass
    return out


def canonical_cell_type(label: str) -> str:
    s = str(label).strip()
    sl = s.lower()
    if not s:
        return "Unassigned"
    if any(k in sl for k in ["background", "bg", "empty", "low quality", "artifact"]):
        return "Background"
    if any(k in sl for k in ["tumor", "malignant", "epithelial", "cancer", "ductal", "acinar", "basal", "luminal"]):
        return "Tumor/Epithelial"
    if any(k in sl for k in ["t_cell", "t cell", "t-cell", "cd4", "cd8", "nk", "natural killer", "cytotoxic"]):
        return "T/NK"
    if any(k in sl for k in ["b_cell", "b cell", "b-cell", "plasma"]):
        return "B/Plasma"
    if any(k in sl for k in ["myeloid", "macro", "macrophage", "mono", "monocyte", "dc", "dendritic", "neutrophil"]):
        return "Myeloid"
    if any(k in sl for k in ["fibro", "stromal", "caf", "mesenchymal", "smooth muscle", "pericyte"]):
        return "Stromal/Fibroblast"
    if any(k in sl for k in ["endo", "vascular", "blood vessel", "lymphatic"]):
        return "Endothelial"
    if "mast" in sl:
        return "Mast"
    if any(k in sl for k in ["unknown", "unassigned", "ambiguous", "mixed"]):
        return "Mixed/ambiguous"
    return s


def style_axis(ax):
    ax.set_facecolor("white")
    for sp in ax.spines.values():
        sp.set_color(BORDER)
        sp.set_linewidth(0.8)


def axis_limits(coords: np.ndarray, pad: float = 0.08):
    coords = np.asarray(coords, float)
    valid = np.isfinite(coords).all(axis=1)
    if valid.sum() == 0:
        return (0, 1), (0, 1)
    x = coords[valid, 0]
    y = coords[valid, 1]
    x0, x1 = np.nanpercentile(x, [2, 98])
    y0, y1 = np.nanpercentile(y, [2, 98])
    dx = max(1e-6, x1 - x0)
    dy = max(1e-6, y1 - y0)
    return (x0 - pad * dx, x1 + pad * dx), (y0 - pad * dy, y1 + pad * dy)


def adata_to_matrix(adata) -> tuple[np.ndarray, list[str]]:
    X = adata.X
    try:
        import scipy.sparse as sp
        if sp.issparse(X):
            X = X.toarray()
    except Exception:
        try:
            X = X.toarray()
        except Exception:
            pass
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        X = np.zeros((adata.n_obs, 0), dtype=float)
    if X.size and np.nanmax(X) > 50:
        X = np.log1p(X)
    genes = list(map(str, adata.var_names))
    return X, genes



def gene_names_are_uninformative(genes: list[str]) -> bool:
    if not genes:
        return True
    bad = 0
    for g in genes:
        s = str(g).strip()
        if re.fullmatch(r"[0-9]+(\.[0-9]+)?", s) or len(s) <= 1:
            bad += 1
    return bad / max(1, len(genes)) > 0.35


def resolve_gene_names(adata, genes: list[str], dense_root: Path | None = None, dataset: str | None = None) -> list[str]:
    """Use gene symbols when var_names are numeric feature indices."""
    if not gene_names_are_uninformative(genes):
        return genes

    candidate_cols = [
        "gene_symbols", "gene_symbol", "gene_name", "gene_names", "symbol",
        "feature_name", "features", "name", "Name", "SYMBOL"
    ]
    for col in candidate_cols:
        if col in adata.var.columns:
            vals = [str(x) for x in adata.var[col].tolist()]
            if len(vals) == len(genes) and not gene_names_are_uninformative(vals):
                return vals

    # If metacell h5ad lost symbols but raw_cells.h5ad keeps them with the same var order, use it.
    if dense_root is not None and dataset is not None:
        raw_path = dense_root / dataset / "raw_cells.h5ad"
        if raw_path.is_file():
            try:
                ad = require_anndata()
                raw = ad.read_h5ad(raw_path, backed="r")
                raw_genes = [str(x) for x in raw.var_names]
                if len(raw_genes) == len(genes) and not gene_names_are_uninformative(raw_genes):
                    return raw_genes
                for col in candidate_cols:
                    if col in raw.var.columns:
                        vals = [str(x) for x in raw.var[col].tolist()]
                        if len(vals) == len(genes) and not gene_names_are_uninformative(vals):
                            return vals
            except Exception:
                pass
    return genes


def zscore_matrix(X: np.ndarray) -> np.ndarray:
    if X.size == 0:
        return X.copy()
    mu = np.nanmean(X, axis=0)
    sd = np.nanstd(X, axis=0)
    sd[sd <= 1e-9] = 1.0
    Z = (X - mu) / sd
    Z[~np.isfinite(Z)] = 0.0
    return Z


def gene_index(genes: list[str]) -> dict[str, int]:
    out = {}
    for i, g in enumerate(genes):
        gu = str(g).upper()
        if gu not in out:
            out[gu] = i
    return out


def program_scores(Z: np.ndarray, genes: list[str]) -> pd.DataFrame:
    gidx = gene_index(genes)
    scores = {}
    for prog, markers in PROGRAMS.items():
        idx = [gidx[m.upper()] for m in markers if m.upper() in gidx]
        if idx:
            scores[prog] = np.nanmean(Z[:, idx], axis=1)
        else:
            scores[prog] = np.full(Z.shape[0], np.nan)
    return pd.DataFrame(scores)


def is_good_marker_gene(g: str) -> bool:
    gu = str(g).upper().strip()
    if not gu or len(gu) < 2:
        return False
    # Reject numeric feature indices such as "26" or "45"; these are not interpretable gene names.
    if re.fullmatch(r"[0-9]+(\\.[0-9]+)?", gu):
        return False
    if gu.startswith(GENE_BLACKLIST_PREFIXES):
        return False
    if gu in {"MALAT1", "XIST", "NEAT1"}:
        return False
    return True


def top_node_markers(X: np.ndarray, Z: np.ndarray, genes: list[str], top_n: int = 6) -> list[list[str]]:
    if X.size == 0 or len(genes) == 0:
        return [[] for _ in range(X.shape[0] if X.ndim == 2 else 0)]
    expr_rank = X.copy()
    expr_rank[~np.isfinite(expr_rank)] = 0.0
    rows = []
    for i in range(X.shape[0]):
        score = Z[i, :] + 0.15 * expr_rank[i, :]
        order = np.argsort(-score)
        picked = []
        for j in order:
            g = genes[j]
            if not is_good_marker_gene(g):
                continue
            if expr_rank[i, j] <= np.nanpercentile(expr_rank[:, j], 25):
                continue
            picked.append(g)
            if len(picked) >= top_n:
                break
        if not picked:
            for j in order[:top_n]:
                if is_good_marker_gene(genes[j]):
                    picked.append(genes[j])
        rows.append(picked[:top_n])
    return rows


def program_value(scores: pd.Series, prog: str) -> float:
    v = pd.to_numeric(pd.Series([scores.get(prog, np.nan)]), errors="coerce").iloc[0]
    return float(v) if np.isfinite(v) else np.nan


def choose_state_label(base: str, scores: pd.Series, markers: list[str]) -> tuple[str, str]:
    vals = {p: program_value(scores, p) for p in PROGRAMS}
    thresh = 0.55
    def top_evidence(progs: list[str]) -> str:
        available = [(p, vals[p]) for p in progs if np.isfinite(vals.get(p, np.nan))]
        available = sorted(available, key=lambda x: x[1], reverse=True)
        if not available:
            return ", ".join(markers[:3])
        return "; ".join([f"{PROGRAM_DISPLAY[p]}={v:.2f}" for p, v in available[:2]])

    if base == "Tumor/Epithelial":
        if vals.get("cell_cycle", -999) >= thresh:
            label = "Proliferative tumor-like state"
            ev = top_evidence(["cell_cycle", "epithelial"])
        elif vals.get("emt", -999) >= thresh:
            label = "EMT/mesenchymal tumor-like state"
            ev = top_evidence(["emt", "epithelial"])
        elif vals.get("hypoxia", -999) >= thresh:
            label = "Hypoxic/stress tumor-like state"
            ev = top_evidence(["hypoxia", "epithelial"])
        elif vals.get("ifn_inflammatory", -999) >= thresh:
            label = "IFN-responsive tumor-like state"
            ev = top_evidence(["ifn_inflammatory", "epithelial"])
        else:
            label = "Epithelial tumor-like state"
            ev = top_evidence(["epithelial"])
    elif base == "T/NK":
        if vals.get("cytotoxic_tnk", -999) >= thresh:
            label = "Cytotoxic T/NK-like state"
            ev = top_evidence(["cytotoxic_tnk", "t_cell_core"])
        elif vals.get("exhausted_t", -999) >= thresh:
            label = "Exhausted T-like state"
            ev = top_evidence(["exhausted_t", "t_cell_core"])
        elif vals.get("memory_t", -999) >= thresh:
            label = "Memory/naive T-like state"
            ev = top_evidence(["memory_t", "t_cell_core"])
        else:
            label = "T-cell-like immune state"
            ev = top_evidence(["t_cell_core", "cytotoxic_tnk"])
    elif base == "Myeloid":
        if vals.get("dendritic", -999) >= thresh:
            label = "Dendritic/APC-like myeloid state"
            ev = top_evidence(["dendritic", "antigen_presentation"])
        elif vals.get("ifn_inflammatory", -999) >= thresh:
            label = "Inflammatory myeloid state"
            ev = top_evidence(["ifn_inflammatory", "macrophage"])
        else:
            label = "Macrophage/myeloid state"
            ev = top_evidence(["macrophage"])
    elif base == "Stromal/Fibroblast":
        if vals.get("myofibroblast", -999) >= thresh:
            label = "Myofibroblast/CAF-like state"
            ev = top_evidence(["myofibroblast", "fibroblast"])
        else:
            label = "Fibroblast/stromal state"
            ev = top_evidence(["fibroblast"])
    elif base == "Endothelial":
        label = "Endothelial/vascular state"
        ev = top_evidence(["endothelial"])
    elif base == "B/Plasma":
        label = "B/plasma immune state"
        ev = top_evidence(["b_plasma"])
    elif base == "Background":
        ranked = sorted([(p, v) for p, v in vals.items() if np.isfinite(v)], key=lambda x: x[1], reverse=True)
        if ranked and ranked[0][1] >= 0.8:
            label = f"Background-like node with {PROGRAM_DISPLAY[ranked[0][0]]} signal"
            ev = top_evidence([ranked[0][0]])
        else:
            label = "Low-signal/background-like node"
            ev = ", ".join(markers[:3])
    else:
        label = f"{base} state"
        ev = ", ".join(markers[:3])
    marker_text = ", ".join(markers[:4])
    if marker_text:
        ev = f"{ev}; top genes: {marker_text}"
    return label, ev


def build_node_table(adata, dense_root: Path | None = None, dataset: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, list[str]]:
    obs = adata.obs.copy()
    obs.index = obs.index.astype(str)
    obs_names = list(map(str, adata.obs_names))

    dominant_col = next((c for c in ["dominant_cell_type", "cell_type", "annotation", "predicted_cell_type"] if c in obs.columns), None)
    purity_col = next((c for c in ["cell_type_purity", "purity", "dominant_fraction"] if c in obs.columns), None)
    comp_col = next((c for c in ["cell_type_composition", "composition", "cell_type_fraction"] if c in obs.columns), None)
    cluster_col = next((c for c in CLUSTER_COLUMN_CANDIDATES if c in obs.columns), None)

    X, genes = adata_to_matrix(adata)
    genes = resolve_gene_names(adata, genes, dense_root=dense_root, dataset=dataset)
    Z = zscore_matrix(X)
    prog = program_scores(Z, genes)
    prog.index = obs_names
    markers = top_node_markers(X, Z, genes, top_n=6)

    rows = []
    comp_rows = []
    for i, node_name in enumerate(obs_names):
        row = obs.loc[node_name]
        dominant = str(row[dominant_col]) if dominant_col else "Unassigned"
        base = canonical_cell_type(dominant)
        purity = pd.to_numeric(pd.Series([row[purity_col] if purity_col else np.nan]), errors="coerce").iloc[0]
        comp = parse_composition(row[comp_col]) if comp_col else {}
        comp2 = {}
        for k, v in comp.items():
            ck = canonical_cell_type(k)
            comp2[ck] = comp2.get(ck, 0.0) + float(v)
        total = sum(v for v in comp2.values() if np.isfinite(v))
        if total > 0:
            comp2 = {k: float(v) / total for k, v in comp2.items()}
        elif dominant:
            comp2 = {base: 1.0}

        pscore = prog.loc[node_name] if node_name in prog.index else pd.Series(dtype=float)
        detailed_label, evidence = choose_state_label(base, pscore, markers[i] if i < len(markers) else [])
        rows.append({
            "node_name": node_name,
            "node_short": short_node_name(node_name),
            "dominant_cell_type": dominant,
            "canonical_cell_type": base,
            "cell_type_purity": float(purity) if np.isfinite(purity) else np.nan,
            "biological_label": detailed_label,
            "marker_evidence": evidence,
            "top_marker_genes": ", ".join(markers[i] if i < len(markers) else []),
            "cell_type_composition": json.dumps(comp2, ensure_ascii=False),
            "cluster_label": str(row[cluster_col]) if cluster_col else np.nan,
        })
        for ct, frac in comp2.items():
            comp_rows.append({"node_name": node_name, "cell_type": ct, "fraction": float(frac)})

    node_table = pd.DataFrame(rows)
    for c in prog.columns:
        node_table[f"program_{c}"] = prog[c].to_numpy()
    return node_table, pd.DataFrame(comp_rows), prog, X, Z, genes


def standardize_edges(df: pd.DataFrame, obs_names: list[str]) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame(columns=["source_name", "target_name", "root_pos"])
    out = df.copy()
    src_name_col = next((c for c in ["source_name", "source_node_name", "source_metacell", "src_name", "from_name"] if c in out.columns), None)
    tgt_name_col = next((c for c in ["target_name", "target_node_name", "target_metacell", "dst_name", "to_name"] if c in out.columns), None)
    src_col = src_name_col or next((c for c in ["source", "source_index", "source_idx", "edge_source", "src", "u", "from", "from_index"] if c in out.columns), None)
    tgt_col = tgt_name_col or next((c for c in ["target", "target_index", "target_idx", "edge_target", "dst", "v", "to", "to_index"] if c in out.columns), None)
    root_col = next((c for c in ["root_pos", "tree_pos", "root", "root_assignment", "root_index"] if c in out.columns), None)
    if src_col is None or tgt_col is None:
        return pd.DataFrame(columns=["source_name", "target_name", "root_pos"])
    out["source_name"] = out[src_col].map(lambda x: normalize_node_name(x, obs_names))
    out["target_name"] = out[tgt_col].map(lambda x: normalize_node_name(x, obs_names))
    out["root_pos"] = pd.to_numeric(out[root_col], errors="coerce") if root_col else 0
    obs_index = {name: i for i, name in enumerate(obs_names)}
    out["source_id"] = out["source_name"].map(obs_index)
    out["target_id"] = out["target_name"].map(obs_index)
    out = out.dropna(subset=["source_name", "target_name", "root_pos", "source_id", "target_id"]).copy()
    if out.empty:
        return pd.DataFrame(columns=["source_name", "target_name", "root_pos"])
    out["root_pos"] = out["root_pos"].astype(int)
    out["source_id"] = out["source_id"].astype(int)
    out["target_id"] = out["target_id"].astype(int)
    for old, new in [
        ("pseudotime_source", "pt_source"), ("source_pseudotime", "pt_source"), ("pt_source", "pt_source"),
        ("pseudotime_target", "pt_target"), ("target_pseudotime", "pt_target"), ("pt_target", "pt_target"),
    ]:
        if old in out.columns and new not in out.columns:
            out[new] = pd.to_numeric(out[old], errors="coerce")
    return out.reset_index(drop=True)


def load_final_edges(tree_dir: Path, obs_names: list[str], edge_source: str) -> tuple[pd.DataFrame, str]:
    if edge_source != "auto":
        mapping = {
            "backbone": ["progression_backbone_tree_edges.csv", "final_selected_backbone_tree_edges.csv"],
            "tree": ["progression_tree_edges.csv", "final_selected_tree_edges.csv", "tree_edges.csv"],
            "full": ["progression_full_tree_edges.csv", "progression_tree_edges.csv"],
        }
        names = mapping.get(edge_source, [edge_source])
    else:
        names = [
            "progression_backbone_tree_edges.csv", "final_selected_backbone_tree_edges.csv",
            "progression_tree_edges.csv", "final_selected_tree_edges.csv",
            "progression_full_tree_edges.csv", "tree_edges.csv",
        ]
    for name in names:
        p = tree_dir / name
        if p.is_file():
            df = standardize_edges(read_csv(p), obs_names)
            if not df.empty:
                return df, name
    return pd.DataFrame(), ""


def load_pseudotime(tree_dir: Path, obs_names: list[str]) -> pd.DataFrame:
    frames = []
    for fname in ["final_selected_pseudotime.csv", "pseudotime_table.csv", "final_constrained_pseudotime_by_root.csv"]:
        df = read_csv(tree_dir / fname)
        if df.empty:
            continue
        name_col = next((c for c in ["node_name", "metacell", "metacell_name"] if c in df.columns), None)
        id_col = next((c for c in ["node_id", "node", "metacell_id", "metacell_index"] if c in df.columns), None)
        pt_col = next((c for c in [
            "selected_pseudotime", "hybrid_pseudotime", "progression_score_pseudotime", "membership_pseudotime",
            "tree_distance_pseudotime", "normalized_tree_distance", "constrained_pseudotime", "pseudotime",
        ] if c in df.columns), None)
        if pt_col is None:
            continue
        tmp = pd.DataFrame()
        if name_col:
            tmp["node_name"] = df[name_col].map(lambda x: normalize_node_name(x, obs_names))
        elif id_col:
            tmp["node_name"] = df[id_col].map(lambda x: normalize_node_name(x, obs_names))
        else:
            continue
        tmp["pseudotime"] = pd.to_numeric(df[pt_col], errors="coerce")
        if "root_pos" in df.columns:
            tmp["root_pos"] = pd.to_numeric(df["root_pos"], errors="coerce")
        elif "root" in df.columns:
            tmp["root_pos"] = pd.to_numeric(df["root"], errors="coerce")
        else:
            tmp["root_pos"] = np.nan
        frames.append(tmp.dropna(subset=["node_name", "pseudotime"]))
    if not frames:
        return pd.DataFrame(columns=["node_name", "root_pos", "pseudotime"])
    out = pd.concat(frames, ignore_index=True)
    return out.drop_duplicates(["node_name", "root_pos"], keep="first").reset_index(drop=True)


def infer_direction_from_column(row: pd.Series) -> str | None:
    for c in ["calibrated_direction", "amcp_poisson_direction", "direction", "direction_label", "final_direction"]:
        if c not in row.index:
            continue
        v = row[c]
        if pd.isna(v):
            continue
        s = str(v).lower()
        try:
            f = float(s)
            return "forward" if f >= 0 else "reverse"
        except Exception:
            pass
        if any(k in s for k in ["reverse", "backward", "target_to_source", "target->source", "t2s"]):
            return "reverse"
        if any(k in s for k in ["forward", "source_to_target", "source->target", "s2t"]):
            return "forward"
    return None


def orient_edges(edges: pd.DataFrame) -> pd.DataFrame:
    if edges.empty:
        return edges
    out = edges.copy()
    out["draw_source"] = out["source_name"]
    out["draw_target"] = out["target_name"]
    for idx, row in out.iterrows():
        explicit = infer_direction_from_column(row)
        if explicit == "reverse":
            out.at[idx, "draw_source"] = row["target_name"]
            out.at[idx, "draw_target"] = row["source_name"]
            continue
        ps = pd.to_numeric(pd.Series([row.get("pt_source", np.nan)]), errors="coerce").iloc[0]
        pt = pd.to_numeric(pd.Series([row.get("pt_target", np.nan)]), errors="coerce").iloc[0]
        if np.isfinite(ps) and np.isfinite(pt) and pt < ps:
            out.at[idx, "draw_source"] = row["target_name"]
            out.at[idx, "draw_target"] = row["source_name"]
    return out


def add_pseudotime_to_edges(edges: pd.DataFrame, pt: pd.DataFrame) -> pd.DataFrame:
    if edges.empty:
        return edges
    out = edges.copy()
    if "pt_source" in out.columns and "pt_target" in out.columns and out[["pt_source", "pt_target"]].notna().any().any():
        return orient_edges(out)
    if pt.empty:
        out["pt_source"] = np.nan
        out["pt_target"] = np.nan
        return orient_edges(out)
    root_pt = pt.dropna(subset=["root_pos"]).copy()
    if not root_pt.empty:
        root_pt["root_pos"] = root_pt["root_pos"].astype(int)
        left = root_pt[["root_pos", "node_name", "pseudotime"]].rename(columns={"node_name": "source_name", "pseudotime": "pt_source"})
        right = root_pt[["root_pos", "node_name", "pseudotime"]].rename(columns={"node_name": "target_name", "pseudotime": "pt_target"})
        out = out.merge(left, on=["root_pos", "source_name"], how="left")
        out = out.merge(right, on=["root_pos", "target_name"], how="left")
        if out[["pt_source", "pt_target"]].notna().any().any():
            return orient_edges(out)
    global_pt = pt.groupby("node_name", as_index=False)["pseudotime"].mean()
    out = out.merge(global_pt.rename(columns={"node_name": "source_name", "pseudotime": "pt_source"}), on="source_name", how="left")
    out = out.merge(global_pt.rename(columns={"node_name": "target_name", "pseudotime": "pt_target"}), on="target_name", how="left")
    return orient_edges(out)


def attach_root_stage(node_table: pd.DataFrame, edges: pd.DataFrame, pt: pd.DataFrame) -> pd.DataFrame:
    out = node_table.copy()
    root_rows = []
    if not edges.empty:
        for rp, sub in edges.groupby("root_pos"):
            nodes = sorted(set(sub["source_name"]).union(set(sub["target_name"])))
            for n in nodes:
                root_rows.append({"node_name": n, "root_pos": int(rp)})
    root_df = pd.DataFrame(root_rows)
    if not root_df.empty:
        display = root_df.groupby("node_name")["root_pos"].min().rename("root_pos_display").reset_index()
        nroots = root_df.groupby("node_name")["root_pos"].nunique().rename("n_roots_containing_node").reset_index()
        out = out.merge(display, on="node_name", how="left").merge(nroots, on="node_name", how="left")
    else:
        out["root_pos_display"] = np.nan
        out["n_roots_containing_node"] = 0
    if not pt.empty:
        pt_mean = pt.groupby("node_name", as_index=False)["pseudotime"].mean().rename(columns={"pseudotime": "pseudotime_display"})
        out = out.merge(pt_mean, on="node_name", how="left")
    else:
        out["pseudotime_display"] = np.nan
    if not edges.empty:
        rows = []
        for _, r in edges.iterrows():
            if pd.notna(r.get("pt_source", np.nan)):
                rows.append({"node_name": r["source_name"], "pt_edge": r["pt_source"]})
            if pd.notna(r.get("pt_target", np.nan)):
                rows.append({"node_name": r["target_name"], "pt_edge": r["pt_target"]})
        if rows:
            edge_pt = pd.DataFrame(rows).groupby("node_name", as_index=False)["pt_edge"].mean()
            out = out.merge(edge_pt, on="node_name", how="left")
            out["pseudotime_display"] = out["pseudotime_display"].fillna(out["pt_edge"])
            out = out.drop(columns=["pt_edge"])
    fallback = out["node_name"].map(lambda x: int(re.search(r"(\d+)$", str(x)).group(1)) if re.search(r"(\d+)$", str(x)) else np.nan)
    out["pseudotime_display"] = pd.to_numeric(out["pseudotime_display"], errors="coerce").fillna(fallback)
    stages = []
    for _, row in out.iterrows():
        rp = row.get("root_pos_display", np.nan)
        if pd.isna(rp):
            stages.append("unassigned")
            continue
        sub = out[out["root_pos_display"] == rp]
        vals = pd.to_numeric(sub["pseudotime_display"], errors="coerce").dropna()
        val = row["pseudotime_display"]
        if vals.empty or not np.isfinite(val):
            stages.append("unresolved")
            continue
        q1, q2 = np.nanquantile(vals, [1/3, 2/3])
        if val <= q1:
            stages.append("early")
        elif val <= q2:
            stages.append("intermediate")
        else:
            stages.append("late")
    out["trajectory_stage"] = stages
    return out



def try_load_cluster_projection(project_root: Path, final_root: Path, dense_root: Path, dataset: str, node_table: pd.DataFrame, random_state: int, min_clusters: int, max_clusters: int):
    """Load the same cluster UMAP used in earlier accepted figures.

    Returns (bg, node_coords, labels_by_metacell). Empty dataframes on failure.
    """
    try:
        algorithm_root = project_root / "algorithm"
        for p in [project_root, algorithm_root, algorithm_root / "建树", algorithm_root / "可视化", algorithm_root / "标签"]:
            sp = str(p)
            if sp not in sys.path:
                sys.path.insert(0, sp)
        latent_mod = importlib.import_module("make_spatial_latent_case_series")
        cluster_mod = importlib.import_module("run_all_cb_cluster_umap_and_visualization_all7_auto_k_detailed")
        try:
            cluster_mod.FINAL_ROOT_OVERRIDE = final_root
        except Exception:
            pass
        cluster_data = cluster_mod.load_cluster_inputs(
            project_root, dataset, None, latent_mod, int(min_clusters), int(max_clusters), int(random_state)
        )
        labels_meta = np.asarray(cluster_data["labels"], dtype=int)
        projection = cluster_mod.load_umap_projection_for_dataset(project_root, dense_root, dataset, labels_meta)
        if projection is None:
            return pd.DataFrame(), pd.DataFrame(), None
        coords = np.asarray(projection["coords"], dtype=float)
        labels = np.asarray(projection["labels"], dtype=int)
        valid = np.isfinite(coords).all(axis=1) & (labels >= 0)
        bg = pd.DataFrame({
            "umap_1": coords[valid, 0],
            "umap_2": coords[valid, 1],
            "cluster_label": [f"Cluster {int(x)}" for x in labels[valid]],
        })
        # node coords from dense raw-cell coordinate file for exact metacell positions
        dense_path = dense_root / dataset / "raw_cell_dense_coordinates.csv.gz"
        if not dense_path.is_file():
            dense_path = dense_root / dataset / "raw_cell_dense_coordinates.csv"
        node_coords = pd.DataFrame()
        if dense_path.is_file():
            raw = pd.read_csv(dense_path, usecols=lambda c: c in {"metacell", "metacell_id", "metacell_name", "meta_index", "umap_1", "umap_2"})
            x_col = "umap_1" if "umap_1" in raw.columns else None
            y_col = "umap_2" if "umap_2" in raw.columns else None
            mc_col = next((c for c in ["metacell", "metacell_id", "metacell_name", "meta_index"] if c in raw.columns), None)
            if x_col and y_col and mc_col:
                obs_names = node_table["node_name"].tolist()
                raw["node_name"] = raw[mc_col].map(lambda x: normalize_node_name(x, obs_names))
                raw[x_col] = pd.to_numeric(raw[x_col], errors="coerce")
                raw[y_col] = pd.to_numeric(raw[y_col], errors="coerce")
                node_coords = raw.dropna(subset=["node_name", x_col, y_col]).groupby("node_name")[[x_col, y_col]].mean().reset_index()
                node_coords = node_coords.rename(columns={x_col: "umap_1", y_col: "umap_2"})
        if node_coords.empty and "meta_xy" in cluster_data:
            arr = np.asarray(cluster_data["meta_xy"], dtype=float)
            if arr.ndim == 2 and arr.shape[0] == len(node_table) and arr.shape[1] >= 2:
                node_coords = pd.DataFrame({"node_name": node_table["node_name"].tolist(), "umap_1": arr[:, 0], "umap_2": arr[:, 1]})
        return bg, node_coords, labels_meta
    except Exception as exc:
        print(f"[WARN] could not load cluster projection for {dataset}: {type(exc).__name__}: {exc}", flush=True)
        return pd.DataFrame(), pd.DataFrame(), None


def load_dense_background(dense_root: Path, dataset: str, node_table: pd.DataFrame, max_points: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    dense_dir = dense_root / dataset
    path = dense_dir / "raw_cell_dense_coordinates.csv.gz"
    if not path.is_file():
        path = dense_dir / "raw_cell_dense_coordinates.csv"
    if not path.is_file():
        return pd.DataFrame(), pd.DataFrame()
    try:
        df = pd.read_csv(path)
    except Exception:
        return pd.DataFrame(), pd.DataFrame()
    x_col = next((c for c in ["umap_1", "UMAP1", "x", "X_umap_1"] if c in df.columns), None)
    y_col = next((c for c in ["umap_2", "UMAP2", "y", "X_umap_2"] if c in df.columns), None)
    mc_col = next((c for c in ["metacell", "metacell_id", "metacell_name", "meta_index"] if c in df.columns), None)
    if x_col is None or y_col is None:
        return pd.DataFrame(), pd.DataFrame()
    obs_names = node_table["node_name"].tolist()
    out = pd.DataFrame({
        "umap_1": pd.to_numeric(df[x_col], errors="coerce"),
        "umap_2": pd.to_numeric(df[y_col], errors="coerce"),
    })
    if mc_col:
        out["node_name"] = df[mc_col].map(lambda x: normalize_node_name(x, obs_names))
    else:
        out["node_name"] = np.nan
    ct_map = node_table.set_index("node_name")["canonical_cell_type"].to_dict()
    out["cell_type"] = out["node_name"].map(ct_map).fillna("Unassigned")
    # Try to keep existing cluster result from dense file.
    dense_cluster_col = next((c for c in CLUSTER_COLUMN_CANDIDATES if c in df.columns), None)
    if dense_cluster_col:
        out["cluster_label"] = df[dense_cluster_col].astype(str)
    else:
        node_cluster_map = node_table.set_index("node_name")["cluster_label"].to_dict() if "cluster_label" in node_table.columns else {}
        out["cluster_label"] = out["node_name"].map(node_cluster_map)
    out = out[np.isfinite(out["umap_1"]) & np.isfinite(out["umap_2"])].copy()
    if len(out) > max_points:
        out = out.sample(n=max_points, random_state=seed).copy()
    node_coords = out.dropna(subset=["node_name"]).groupby("node_name")[["umap_1", "umap_2"]].mean().reset_index()
    return out, node_coords


def fallback_node_coords(adata, node_table: pd.DataFrame) -> pd.DataFrame:
    obs_names = node_table["node_name"].tolist()
    for key in ["X_umap", "umap", "spatial", "X_spatial", "X_pca"]:
        if key in adata.obsm:
            arr = np.asarray(adata.obsm[key])
            if arr.ndim == 2 and arr.shape[0] == len(obs_names) and arr.shape[1] >= 2:
                return pd.DataFrame({"node_name": obs_names, "umap_1": arr[:, 0], "umap_2": arr[:, 1]})
    theta = np.linspace(0, 2 * np.pi, len(obs_names), endpoint=False)
    return pd.DataFrame({"node_name": obs_names, "umap_1": np.cos(theta), "umap_2": np.sin(theta)})


def attach_coords(node_table: pd.DataFrame, node_coords: pd.DataFrame) -> pd.DataFrame:
    return node_table.merge(node_coords[["node_name", "umap_1", "umap_2"]], on="node_name", how="left")


def trajectory_nodes(root_pos: int, edges: pd.DataFrame, node_table: pd.DataFrame) -> pd.DataFrame:
    if edges.empty:
        return pd.DataFrame()
    sub = edges[edges["root_pos"] == int(root_pos)]
    nodes = sorted(set(sub["source_name"]).union(set(sub["target_name"])))
    tab = node_table[node_table["node_name"].isin(nodes)].copy()
    tab["pt_key"] = pd.to_numeric(tab.get("pseudotime_display", np.nan), errors="coerce").fillna(999)
    return tab.sort_values(["pt_key", "node_name"]).reset_index(drop=True)


def detect_cluster_background(bg: pd.DataFrame, node_table: pd.DataFrame) -> pd.DataFrame:
    out = bg.copy()
    if out.empty:
        return out

    # Cluster-projection background may only contain umap_1/umap_2/cluster_label.
    # Dense-coordinate background may contain node_name/cell_type. Make the columns safe.
    if "cell_type" not in out.columns:
        out["cell_type"] = "Unassigned"
    if "node_name" not in out.columns:
        out["node_name"] = np.nan

    if "cluster_label" not in out.columns or out["cluster_label"].isna().all():
        node_cluster = node_table.set_index("node_name")["cluster_label"].to_dict() if "cluster_label" in node_table.columns else {}
        out["cluster_label"] = out["node_name"].map(node_cluster)
    if "cluster_label" not in out.columns or out["cluster_label"].isna().all():
        out["cluster_label"] = out["cell_type"].fillna("Unassigned")
    out["cluster_label"] = out["cluster_label"].fillna(out["cell_type"]).fillna("Unassigned").astype(str)
    # Attach representative biological label per cluster.
    node_clusters = node_table[["node_name", "cluster_label", "biological_label", "canonical_cell_type"]].copy()
    node_clusters["cluster_label"] = node_clusters["cluster_label"].fillna(node_clusters["canonical_cell_type"]).astype(str)
    rep = []
    if not node_clusters.empty:
        for cl, sub in node_clusters.groupby("cluster_label"):
            # majority biological label, fallback canonical type
            if sub["biological_label"].notna().any():
                lab = sub["biological_label"].value_counts().idxmax()
            elif sub["canonical_cell_type"].notna().any():
                lab = sub["canonical_cell_type"].value_counts().idxmax()
            else:
                lab = cl
            rep.append({"cluster_label": cl, "cluster_state_label": lab})
    rep_df = pd.DataFrame(rep)
    if not rep_df.empty:
        out = out.merge(rep_df, on="cluster_label", how="left")
    else:
        out["cluster_state_label"] = out["cluster_label"]
    return out


def cluster_palette(labels: list[str]) -> dict[str, Any]:
    labels = list(labels)
    cmap = plt.get_cmap("tab20")
    return {lab: cmap(i % 20) for i, lab in enumerate(labels)}


def safe_corr(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 4:
        return np.nan
    xv = x[m]
    yv = y[m]
    if np.nanstd(xv) <= 1e-9 or np.nanstd(yv) <= 1e-9:
        return np.nan
    return float(np.corrcoef(xv, yv)[0, 1])


def marker_landscape_for_root(root_pos: int, traj: pd.DataFrame, node_table: pd.DataFrame, X: np.ndarray, genes: list[str]) -> pd.DataFrame:
    idx_map = {n: i for i, n in enumerate(node_table["node_name"].tolist())}
    traj_nodes = [n for n in traj["node_name"].tolist() if n in idx_map]
    if len(traj_nodes) < 3:
        return pd.DataFrame(columns=["gene", "pt_corr", "root_specificity", "mean_expr", "gene_class", "is_program"])

    traj_idx = np.array([idx_map[n] for n in traj_nodes], dtype=int)
    other_idx = np.array([i for i in range(len(node_table)) if i not in set(traj_idx)], dtype=int)
    pt = traj.set_index("node_name").loc[traj_nodes, "pseudotime_display"].to_numpy(float)

    rows = []
    if X.size and len(genes) == X.shape[1]:
        Xt = X[traj_idx, :]
        Xo = X[other_idx, :] if len(other_idx) else np.zeros((0, X.shape[1]))
        mean_t = np.nanmean(Xt, axis=0)
        mean_o = np.nanmean(Xo, axis=0) if len(other_idx) else np.zeros(X.shape[1])
        diff = mean_t - mean_o
        corr = np.array([safe_corr(Xt[:, j], pt) for j in range(X.shape[1])])
        for j, g in enumerate(genes):
            if not is_good_marker_gene(g):
                continue
            if not (np.isfinite(corr[j]) and np.isfinite(diff[j]) and np.isfinite(mean_t[j])):
                continue
            gclass = "other"
            gu = str(g).upper()
            for prog, markers in PROGRAMS.items():
                if gu in {m.upper() for m in markers}:
                    gclass = PROGRAM_DISPLAY.get(prog, prog)
                    break
            rows.append({
                "gene": str(g),
                "pt_corr": float(corr[j]),
                "root_specificity": float(diff[j]),
                "mean_expr": float(mean_t[j]),
                "gene_class": gclass,
                "is_program": False,
            })
    df = pd.DataFrame(rows)

    # Fallback/additional program points. These are much clearer when gene symbols are unavailable.
    prog_cols = [c for c in node_table.columns if c.startswith("program_")]
    if df.empty or len(df) < 20:
        prog_rows = []
        for col in prog_cols:
            p = col.replace("program_", "")
            vals = pd.to_numeric(node_table[col], errors="coerce").to_numpy(float)
            vt = vals[traj_idx]
            vo = vals[other_idx] if len(other_idx) else np.zeros(0)
            corr = safe_corr(vt, pt)
            spec = float(np.nanmean(vt) - np.nanmean(vo)) if len(vo) else float(np.nanmean(vt))
            meanv = float(np.nanmean(vt))
            if np.isfinite(corr) and np.isfinite(spec) and np.isfinite(meanv):
                prog_rows.append({
                    "gene": PROGRAM_DISPLAY.get(p, p),
                    "pt_corr": corr,
                    "root_specificity": spec,
                    "mean_expr": meanv,
                    "gene_class": "program",
                    "is_program": True,
                })
        if prog_rows:
            if df.empty:
                df = pd.DataFrame(prog_rows)
            else:
                df = pd.concat([df, pd.DataFrame(prog_rows)], ignore_index=True)
    return df

def choose_marker_labels(df: pd.DataFrame, top_n_each: int = 5) -> pd.DataFrame:
    if df.empty:
        return df
    # Label program points always; then add strongest genes on both trajectory ends.
    parts = []
    if "is_program" in df.columns:
        parts.append(df[df["is_program"] == True].copy())
    parts.append(df.sort_values(["pt_corr", "root_specificity", "mean_expr"], ascending=[False, False, False]).head(top_n_each))
    parts.append(df.sort_values(["pt_corr", "root_specificity"], ascending=[True, False]).head(top_n_each))
    parts.append(df.sort_values(["root_specificity", "mean_expr"], ascending=[False, False]).head(top_n_each))
    out = pd.concat(parts, ignore_index=True).drop_duplicates("gene")
    return out.head(24)


def root_celltype_fractions(traj: pd.DataFrame, comp: pd.DataFrame, node_table: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Aggregate node-level cell-type fractions for a trajectory."""
    all_types = []
    if not comp.empty:
        all_types = comp.groupby("cell_type")["fraction"].sum().sort_values(ascending=False).index.tolist()
    if not all_types:
        all_types = node_table["canonical_cell_type"].dropna().astype(str).value_counts().index.tolist()
    # Prefer biologically informative axes; avoid Background if alternatives exist.
    non_bg = [x for x in all_types if x not in {"Background", "Unassigned", "Mixed/ambiguous"}]
    axis_types = non_bg[:2] if len(non_bg) >= 2 else all_types[:2]
    if len(axis_types) == 1:
        axis_types.append("Background" if axis_types[0] != "Background" else "Tumor/Epithelial")
    if len(axis_types) == 0:
        axis_types = ["Tumor/Epithelial", "T/NK"]

    rows = []
    nodes = traj["node_name"].tolist()
    for n in nodes:
        rec = {"node_name": n}
        for ct in all_types:
            hit = comp[(comp["node_name"] == n) & (comp["cell_type"] == ct)]
            rec[ct] = float(hit["fraction"].sum()) if not hit.empty else 0.0
        rows.append(rec)
    return pd.DataFrame(rows), axis_types


def cluster_level_composition(node_table: pd.DataFrame, comp: pd.DataFrame) -> pd.DataFrame:
    """One row per cluster, with representative state and cell-type fractions."""
    tab = node_table.copy()
    if "cluster_label" not in tab.columns or tab["cluster_label"].isna().all():
        tab["cluster_label"] = tab["canonical_cell_type"].fillna("Unassigned").astype(str)
    tab["cluster_label"] = tab["cluster_label"].fillna(tab["canonical_cell_type"]).fillna("Unassigned").astype(str)

    if comp.empty:
        return pd.DataFrame()
    tmp = comp.merge(tab[["node_name", "cluster_label", "biological_label", "canonical_cell_type", "cell_type_purity"]], on="node_name", how="left")
    frac = tmp.groupby(["cluster_label", "cell_type"], as_index=False)["fraction"].mean()
    wide = frac.pivot(index="cluster_label", columns="cell_type", values="fraction").fillna(0.0).reset_index()

    reps = []
    for cl, sub in tab.groupby("cluster_label"):
        if sub["biological_label"].notna().any():
            state = sub["biological_label"].value_counts().idxmax()
        elif sub["canonical_cell_type"].notna().any():
            state = sub["canonical_cell_type"].value_counts().idxmax()
        else:
            state = cl
        base = sub["canonical_cell_type"].value_counts().idxmax() if sub["canonical_cell_type"].notna().any() else "Unassigned"
        reps.append({
            "cluster_label": cl,
            "cluster_state_label": state,
            "canonical_cell_type": base,
            "n_nodes": len(sub),
            "mean_purity": pd.to_numeric(sub["cell_type_purity"], errors="coerce").mean(),
        })
    out = pd.DataFrame(reps).merge(wide, on="cluster_label", how="left").fillna(0.0)
    return out



def short_state_label(label: str) -> str:
    s = str(label)
    repl = {
        "Low-signal/background-like node": "Background-like",
        "Epithelial tumor-like state": "Epithelial tumor",
        "T-cell-like immune state": "T-cell immune",
        "Cytotoxic T/NK-like state": "Cytotoxic T/NK",
        "Proliferative tumor-like state": "Proliferative tumor",
        "EMT/mesenchymal tumor-like state": "EMT-like tumor",
        "Hypoxic/stress tumor-like state": "Hypoxic tumor",
        "IFN-responsive tumor-like state": "IFN-responsive tumor",
        "Macrophage/myeloid state": "Myeloid/macrophage",
        "Fibroblast/stromal state": "Fibroblast/stromal",
    }
    return repl.get(s, s.replace("-like state", "").replace(" state", ""))


def draw_root_state_distribution_landscape(ax, root_pos: int, traj: pd.DataFrame, node_table: pd.DataFrame, comp: pd.DataFrame):
    """Readable A panel: node/cluster state distribution along root pseudotime.

    This replaces the failed composition-corner scatter. It directly answers:
    which biological states/clusters are visited by this root, and in which order.
    """
    style_axis(ax)
    ax.set_title("A  State / cell-type distribution along this root trajectory", loc="left", fontsize=10.8, weight="bold")
    if traj.empty:
        ax.text(0.5, 0.5, "No trajectory nodes", ha="center", va="center", transform=ax.transAxes)
        return

    t = traj.copy()
    t["pt"] = pd.to_numeric(t["pseudotime_display"], errors="coerce")
    if t["pt"].notna().sum() >= 2 and (t["pt"].max() - t["pt"].min()) > 1e-9:
        t["pt_norm"] = (t["pt"] - t["pt"].min()) / (t["pt"].max() - t["pt"].min())
    else:
        t["pt_norm"] = np.linspace(0, 1, len(t))

    # Ordered biological states by first appearance along pseudotime.
    ordered_states = []
    for lab in t.sort_values(["pt_norm", "node_name"])["biological_label"].astype(str):
        lab2 = short_state_label(lab)
        if lab2 not in ordered_states:
            ordered_states.append(lab2)
    if not ordered_states:
        ordered_states = ["Unresolved state"]
    y_map = {lab: i for i, lab in enumerate(ordered_states)}
    t["state_short"] = t["biological_label"].map(short_state_label)
    t["y"] = t["state_short"].map(y_map).astype(float)

    # Stage background bands.
    stage_bands = [
        (0.00, 1/3, "early", "#F7FBFF"),
        (1/3, 2/3, "intermediate", "#FFFBF0"),
        (2/3, 1.00, "late", "#FBF7FF"),
    ]
    for x0, x1, name, col in stage_bands:
        ax.axvspan(x0, x1, color=col, zorder=0)
        ax.text((x0 + x1) / 2, 1.02, name, ha="center", va="bottom", fontsize=7.2,
                color=MUTED, transform=ax.get_xaxis_transform())

    # Draw ordered transition line.
    tt = t.sort_values(["pt_norm", "node_name"]).copy()
    ax.plot(tt["pt_norm"], tt["y"], color=root_color(root_pos), lw=1.6, alpha=0.75, zorder=2)

    # Scatter nodes; color by major cell class, size by purity. 
    colors = [BASE_COLORS.get(str(x), "#BFC5CC") for x in tt["canonical_cell_type"]]
    purity = pd.to_numeric(tt["cell_type_purity"], errors="coerce").fillna(0.65).to_numpy(float)
    sizes = 55 + 85 * np.clip(purity, 0, 1)
    ax.scatter(tt["pt_norm"], tt["y"], s=sizes, c=colors, edgecolors="white", linewidths=0.7, alpha=0.96, zorder=4)

    # Label every trajectory node, but in direct black text with white halo, no boxes.
    for i, r in tt.iterrows():
        cl = str(r.get("cluster_label", ""))
        cl_txt = cl.replace("Cluster ", "Cl") if cl and cl != "nan" else ""
        node_txt = str(r["node_short"])
        if cl_txt:
            label = f"{node_txt}/{cl_txt}"
        else:
            label = node_txt
        # Alternate label offsets to reduce collisions.
        off = 0.12 if (i % 2 == 0) else -0.16
        ax.text(float(r["pt_norm"]), float(r["y"]) + off, label, fontsize=6.5, color="black",
                ha="center", va="center", path_effects=[pe.withStroke(linewidth=2.4, foreground="white")], zorder=6)

    ax.set_xlim(-0.04, 1.04)
    ax.set_ylim(-0.7, max(0.7, len(ordered_states) - 0.3))
    ax.set_yticks(np.arange(len(ordered_states)))
    ax.set_yticklabels([textwrap.fill(s, 22) for s in ordered_states], fontsize=7.2)
    ax.set_xlabel("Root pseudotime  (early → late)", fontsize=8.3)
    ax.set_ylabel("Biological state label", fontsize=8.3)
    ax.grid(color=GRID, linewidth=0.55, alpha=0.85, zorder=1)

    # Compact legend for base cell classes used in this trajectory.
    used = []
    for c in tt["canonical_cell_type"].astype(str):
        if c not in used:
            used.append(c)
    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=BASE_COLORS.get(c, "#BFC5CC"),
               markeredgecolor="white", markersize=7, label=c)
        for c in used
    ]
    if handles:
        ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False, fontsize=6.7)

    # Add a concise trajectory state sequence inside panel.
    seq = []
    for s in tt["state_short"].tolist():
        if not seq or seq[-1] != s:
            seq.append(s)
    seq_txt = " → ".join(seq[:5]) + (" → ..." if len(seq) > 5 else "")
    ax.text(0.02, -0.20, f"State sequence: {seq_txt}", transform=ax.transAxes,
            ha="left", va="top", fontsize=7.2, color=INK)

def draw_celltype_composition_landscape(ax, root_pos: int, traj: pd.DataFrame, node_table: pd.DataFrame, comp: pd.DataFrame):
    """Figure-2-like landscape but based on cell-type/state composition rather than unavailable gene symbols.

    Each point is a cluster/state aggregate. X/Y are fractions of the two dominant non-background
    cell classes in this dataset/trajectory. Clusters touched by the current root are highlighted
    and labeled directly in black.
    """
    style_axis(ax)
    ax.set_title("A  Cell-type/state composition landscape for this trajectory", loc="left", fontsize=10.8, weight="bold")
    cdf = cluster_level_composition(node_table, comp)
    if cdf.empty:
        ax.text(0.5, 0.5, "No composition table available", ha="center", va="center", transform=ax.transAxes)
        return

    all_types = [c for c in cdf.columns if c not in {"cluster_label", "cluster_state_label", "canonical_cell_type", "n_nodes", "mean_purity"}]
    totals = cdf[all_types].sum(axis=0).sort_values(ascending=False)
    non_bg = [x for x in totals.index.tolist() if x not in {"Background", "Unassigned", "Mixed/ambiguous"}]
    axis_types = non_bg[:2] if len(non_bg) >= 2 else totals.index.tolist()[:2]
    if len(axis_types) == 1:
        axis_types.append("Background" if axis_types[0] != "Background" else "Tumor/Epithelial")
    if len(axis_types) == 0:
        axis_types = ["Tumor/Epithelial", "T/NK"]
    for ct in axis_types:
        if ct not in cdf.columns:
            cdf[ct] = 0.0

    xct, yct = axis_types[0], axis_types[1]
    root_nodes = set(traj["node_name"].tolist())
    root_clusters = set(node_table[node_table["node_name"].isin(root_nodes)]["cluster_label"].fillna("").astype(str).tolist())
    cdf["in_root"] = cdf["cluster_label"].astype(str).isin(root_clusters)

    colors = [BASE_COLORS.get(ct, "#A0A0A0") for ct in cdf["canonical_cell_type"].astype(str)]
    sizes = 45 + 28 * pd.to_numeric(cdf["n_nodes"], errors="coerce").fillna(1).to_numpy(float)
    ax.scatter(cdf[xct], cdf[yct], s=sizes, c=colors, alpha=0.52, edgecolors="white", linewidths=0.5, zorder=2)
    hi = cdf[cdf["in_root"]].copy()
    if not hi.empty:
        ax.scatter(hi[xct], hi[yct], s=(55 + 32 * hi["n_nodes"].astype(float)), facecolors="none",
                   edgecolors=root_color(root_pos), linewidths=1.7, zorder=4)
        # Label all clusters touched by this root, directly in black with white outline.
        for _, r in hi.iterrows():
            label = f"{r['cluster_label']}\\n{r['cluster_state_label']}"
            ax.text(r[xct], r[yct], label, fontsize=7.0, color="black", ha="center", va="center",
                    path_effects=[pe.withStroke(linewidth=2.6, foreground="white")], zorder=6)

    # Label a few major non-root clusters so the landscape is interpretable.
    for _, r in cdf[~cdf["in_root"]].sort_values("n_nodes", ascending=False).head(6).iterrows():
        label = f"{r['cluster_label']}\\n{r['cluster_state_label']}"
        ax.text(r[xct], r[yct], label, fontsize=6.2, color="black", ha="center", va="center",
                path_effects=[pe.withStroke(linewidth=2.4, foreground="white")], zorder=5)

    ax.set_xlabel(f"{xct} fraction", fontsize=8.4)
    ax.set_ylabel(f"{yct} fraction", fontsize=8.4)
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.grid(color=GRID, linewidth=0.65, alpha=0.85)

    handles = []
    for ct in sorted(cdf["canonical_cell_type"].astype(str).unique()):
        handles.append(Line2D([0], [0], marker="o", color="none", markerfacecolor=BASE_COLORS.get(ct, "#aaa"),
                              markeredgecolor="white", markersize=7, label=ct))
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False, fontsize=6.6)


def draw_marker_landscape(ax, root_pos: int, marker_df: pd.DataFrame):
    style_axis(ax)
    ax.set_title("A  Marker/program landscape for this trajectory", loc="left", fontsize=10.8, weight="bold")
    if marker_df.empty:
        ax.text(0.5, 0.5, "No enough nodes to compute marker landscape", ha="center", va="center", transform=ax.transAxes)
        return
    c = marker_df["mean_expr"].to_numpy(float)
    sc = ax.scatter(marker_df["pt_corr"], marker_df["root_specificity"], c=c, cmap="RdYlBu_r", s=20, alpha=0.85, linewidths=0)
    ax.axhline(0, color=BORDER, lw=0.8)
    ax.axvline(0, color=BORDER, lw=0.8)
    label_df = choose_marker_labels(marker_df, top_n_each=5)
    for _, r in label_df.iterrows():
        col = root_color(root_pos) if r["pt_corr"] >= 0 else "#2E6EB5"
        ax.text(r["pt_corr"], r["root_specificity"], r["gene"], fontsize=6.5, color=col)
    ax.set_xlabel("Correlation with root pseudotime  ← early   late →", fontsize=8.2)
    ax.set_ylabel("Root specificity  ← other roots   this root →", fontsize=8.2)
    ax.text(0.02, 0.98, "Late/root-specific", transform=ax.transAxes, ha="left", va="top", fontsize=7.2, color=MUTED)
    ax.text(0.02, 0.04, "Early / other-root side", transform=ax.transAxes, ha="left", va="bottom", fontsize=7.2, color=MUTED)
    cbar = plt.colorbar(sc, ax=ax, fraction=0.028, pad=0.012)
    cbar.set_label("Mean expression", fontsize=7)
    cbar.ax.tick_params(labelsize=6)
    ax.grid(color=GRID, linewidth=0.55, alpha=0.8)


def draw_cluster_trajectory_map(ax, dataset: str, root_pos: int, bg: pd.DataFrame, node_table: pd.DataFrame, edges: pd.DataFrame):
    style_axis(ax)
    ax.set_title("B  Cluster-labeled trajectory map with current root branch", loc="left", fontsize=10.8, weight="bold")
    if bg.empty:
        ax.text(0.5, 0.5, "No dense background coordinates available", ha="center", va="center", transform=ax.transAxes)
        return
    palette = cluster_palette(sorted(bg["cluster_label"].dropna().astype(str).unique().tolist()))
    for cl, sub in bg.groupby("cluster_label"):
        ax.scatter(sub["umap_1"], sub["umap_2"], s=0.65, color=palette.get(cl, "#cccccc"), alpha=0.35, linewidths=0, rasterized=True, zorder=0)

    coords = bg[["umap_1", "umap_2"]].to_numpy(float)
    xlim, ylim = axis_limits(coords)
    ax.set_xlim(*xlim); ax.set_ylim(*ylim); ax.set_aspect("equal", adjustable="box")

    # Label clusters at centroids, but avoid clutter by using larger groups or groups touched by this root.
    root_nodes = trajectory_nodes(root_pos, edges, node_table)
    root_set = set(root_nodes["node_name"].tolist())
    root_node_cluster = node_table[node_table["node_name"].isin(root_set)][["node_name", "cluster_label", "biological_label", "canonical_cell_type"]].copy()
    root_node_cluster["cluster_label"] = root_node_cluster["cluster_label"].fillna(root_node_cluster["canonical_cell_type"]).astype(str)
    touched_clusters = set(root_node_cluster["cluster_label"].tolist())
    cluster_stats = bg.groupby("cluster_label").agg(umap_1=("umap_1", "mean"), umap_2=("umap_2", "mean"), n=("umap_1", "size")).reset_index()
    cluster_stats["state_label"] = cluster_stats["cluster_label"].map(bg.groupby("cluster_label")["cluster_state_label"].agg(lambda s: s.dropna().astype(str).mode().iloc[0] if len(s.dropna()) else ""))
    cluster_stats = cluster_stats.sort_values("n", ascending=False)
    for _, r in cluster_stats.iterrows():
        cl = str(r["cluster_label"])
        if cl not in touched_clusters and r["n"] < max(35, np.percentile(cluster_stats["n"], 55)):
            continue
        state = str(r["state_label"]).strip()
        label = f"{cl}\n{state}" if state else cl
        # Published-style label: no box, black text directly on/near the cluster with a white halo.
        ax.text(r["umap_1"], r["umap_2"], label, fontsize=6.4, ha="center", va="center", color="black",
                path_effects=[pe.withStroke(linewidth=2.6, foreground="white")], zorder=4)

    # Draw only current root strongly; other roots omitted for cleaner panel.
    xy = node_table.set_index("node_name")[["umap_1", "umap_2"]].to_dict("index")
    sub = edges[edges["root_pos"] == int(root_pos)].copy()
    for _, row in sub.iterrows():
        ds = row.get("draw_source", row["source_name"])
        dt = row.get("draw_target", row["target_name"])
        if ds not in xy or dt not in xy:
            continue
        q0 = np.array([xy[ds]["umap_1"], xy[ds]["umap_2"]], float)
        q1 = np.array([xy[dt]["umap_1"], xy[dt]["umap_2"]], float)
        if not np.isfinite(q0).all() or not np.isfinite(q1).all():
            continue
        col = root_color(root_pos)
        ax.plot([q0[0], q1[0]], [q0[1], q1[1]], color=col, lw=2.05, alpha=0.95, zorder=5)
        v = q1 - q0
        if np.linalg.norm(v) > 1e-9:
            a, b = 0.42, 0.67
            ax.annotate("", xy=q0 + b * v, xytext=q0 + a * v,
                        arrowprops=dict(arrowstyle="-|>", color=col, lw=1.3, mutation_scale=10), zorder=6)

    # Root nodes as very small markers only for anchor, not a sea of circles.
    for _, r in root_nodes.iterrows():
        x, y = r["umap_1"], r["umap_2"]
        if not np.isfinite(x) or not np.isfinite(y):
            continue
        ax.scatter(x, y, s=10, color="white", edgecolors=root_color(root_pos), linewidths=0.6, zorder=7)
    # Put root label at minimum pseudotime node.
    if not root_nodes.empty:
        rr = root_nodes.sort_values("pseudotime_display").iloc[0]
        ax.scatter(rr["umap_1"], rr["umap_2"], marker="*", s=110, color="white", edgecolors=root_color(root_pos), linewidths=1.2, zorder=8)
        ax.text(rr["umap_1"], rr["umap_2"], f"R{root_pos}", fontsize=8.2, weight="bold", ha="center", va="center", color=INK, zorder=9)
    ax.set_xlabel("UMAP 1", fontsize=8.2)
    ax.set_ylabel("UMAP 2", fontsize=8.2)


def stage_summary(traj: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for st in ["early", "intermediate", "late"]:
        sub = traj[traj["trajectory_stage"] == st]
        if sub.empty:
            continue
        top_state = sub["biological_label"].value_counts().head(2)
        top_class = sub["canonical_cell_type"].value_counts().head(2)
        top_markers = []
        for s in sub["top_marker_genes"].astype(str).tolist():
            for g in [x.strip() for x in s.split(",")[:2] if x.strip()]:
                top_markers.append(g)
        rows.append({
            "stage": st,
            "state": "; ".join([f"{k} ({v})" for k, v in top_state.items()]),
            "class": "; ".join([f"{k} ({v})" for k, v in top_class.items()]),
            "markers": ", ".join(top_markers[:6]),
        })
    return pd.DataFrame(rows)


def dominant_trajectory_celltypes(comp: pd.DataFrame, traj_nodes: list[str], top_n: int = 3) -> list[str]:
    if comp.empty:
        return []
    sub = comp[comp["node_name"].isin(traj_nodes)].copy()
    if sub.empty:
        return []
    totals = sub.groupby("cell_type")["fraction"].mean().sort_values(ascending=False)
    return totals.head(top_n).index.tolist()


def summarize_root(root_pos: int, traj: pd.DataFrame, comp: pd.DataFrame, marker_df: pd.DataFrame) -> str:
    if traj.empty:
        return f"R{root_pos}: no trajectory nodes available for biological interpretation."
    st = stage_summary(traj)
    ct = dominant_trajectory_celltypes(comp, traj["node_name"].tolist(), top_n=3)
    early = st[st["stage"] == "early"].iloc[0] if (st["stage"] == "early").any() else None
    mid = st[st["stage"] == "intermediate"].iloc[0] if (st["stage"] == "intermediate").any() else None
    late = st[st["stage"] == "late"].iloc[0] if (st["stage"] == "late").any() else None
    main_ct = ", ".join(ct) if ct else "no dominant cell type identified"

    pos_mark = []
    neg_mark = []
    if not marker_df.empty:
        pos_mark = marker_df.sort_values(["pt_corr", "root_specificity"], ascending=[False, False])["gene"].head(5).tolist()
        neg_mark = marker_df.sort_values(["pt_corr", "root_specificity"], ascending=[True, False])["gene"].head(5).tolist()
    def block(x):
        if x is None:
            return "not clearly resolved"
        return f"{x['state']} | main class: {x['class']} | markers: {x['markers']}"

    state_seq = []
    for lab in traj["biological_label"].astype(str).tolist():
        if not state_seq or state_seq[-1] != lab:
            state_seq.append(lab)
    if len(state_seq) > 5:
        state_seq_txt = " → ".join(state_seq[:5]) + " → ..."
    else:
        state_seq_txt = " → ".join(state_seq)

    txt = (
        f"R{root_pos} trajectory is mainly associated with {main_ct}. "
        f"Early stage: {block(early)}. Intermediate stage: {block(mid)}. Late stage: {block(late)}. "
        f"The simplified state transition is {state_seq_txt}. "
    )
    if pos_mark:
        txt += f"Markers/programs increasing along pseudotime include {', '.join(pos_mark)}. "
    if neg_mark:
        txt += f"Markers/programs enriched toward the opposite / earlier side include {', '.join(neg_mark)}. "
    if not pos_mark and not neg_mark:
        txt += "The interpretation is based primarily on the ordered cell-state sequence, cluster composition and node-level annotations. "
    txt += (
        "Taken together, this root should be interpreted as a biologically meaningful progression path rather than a purely topological branch."
    )
    return txt


def draw_text_panel(ax, text: str, title: str = "C  Biological interpretation"):
    style_axis(ax)
    ax.set_title(title, loc="left", fontsize=10.8, weight="bold")
    ax.axis("off")
    ax.text(0.02, 0.96, textwrap.fill(text, width=165), ha="left", va="top", fontsize=8.5, color=INK,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor=BORDER, linewidth=0.9),
            transform=ax.transAxes)


def plot_root_story(dataset: str, root_pos: int, bg: pd.DataFrame, node_table: pd.DataFrame, comp: pd.DataFrame,
                    edges: pd.DataFrame, X: np.ndarray, genes: list[str], out_dir: Path, dpi: int) -> dict[str, Any] | None:
    traj = trajectory_nodes(root_pos, edges, node_table)
    if traj.empty:
        return None
    marker_df = marker_landscape_for_root(root_pos, traj, node_table, X, genes)
    summary_text = summarize_root(root_pos, traj, comp, marker_df)

    fig = plt.figure(figsize=(16.5, 11.0), facecolor="white")
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1.0, 0.42], hspace=0.22, wspace=0.20)
    axA = fig.add_subplot(gs[0, 0])
    axB = fig.add_subplot(gs[0, 1])
    axC = fig.add_subplot(gs[1, :])

    draw_root_state_distribution_landscape(axA, root_pos, traj, node_table, comp)
    draw_cluster_trajectory_map(axB, dataset, root_pos, bg, node_table, edges)
    draw_text_panel(axC, summary_text)

    fig.suptitle(f"{dataset}: root R{root_pos} biological trajectory interpretation", fontsize=16.0, weight="bold", y=0.99)
    fig.text(0.012, 0.010,
             "Left panel: ordered biological state distribution along the current root pseudotime. Right panel: cluster-colored UMAP trajectory map with direct black cluster labels. Bottom: root-level biological interpretation.",
             fontsize=7.5, color=MUTED)
    out_base = out_dir / f"{dataset}_root_R{root_pos}_biological_story_v7_2"
    fig.savefig(out_base.with_suffix(".png"), dpi=dpi, bbox_inches="tight", facecolor="white")
    fig.savefig(out_base.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)

    return {
        "dataset": dataset,
        "root_pos": int(root_pos),
        "n_nodes": int(len(traj)),
        "dominant_classes": ", ".join(dominant_trajectory_celltypes(comp, traj["node_name"].tolist(), top_n=4)),
        "summary_text": summary_text,
        "state_sequence": " -> ".join(traj["biological_label"].astype(str).tolist()),
    }


def run_one(project_root: Path, final_root: Path, dense_root: Path, dataset: str, args: argparse.Namespace) -> dict[str, Any]:
    ad = require_anndata()
    h5ad_path = resolve_metacell_h5ad(final_root, dataset)
    adata = ad.read_h5ad(h5ad_path)
    obs_names = list(map(str, adata.obs_names))
    tree_dir = resolve_tree_dir(final_root, dataset)

    node_table, comp, prog, X, Z, genes = build_node_table(adata, dense_root=dense_root, dataset=dataset)
    edges, edge_file = load_final_edges(tree_dir, obs_names, args.edge_source)
    if edges.empty:
        raise RuntimeError(
            f"No final trajectory edges loaded from {tree_dir}. "
            "Expected progression_backbone_tree_edges.csv / progression_tree_edges.csv etc."
        )
    print(f"[INFO:{dataset}] edge_file={edge_file}; n_edges={len(edges)}; raw_roots={sorted(pd.unique(edges['root_pos']).tolist())}", flush=True)

    pt = load_pseudotime(tree_dir, obs_names)
    edges = add_pseudotime_to_edges(edges, pt)
    node_table = attach_root_stage(node_table, edges, pt)

    # Prefer the exact cluster UMAP used in earlier accepted cluster/candidate-graph figures.
    bg, coords, cluster_labels_meta = try_load_cluster_projection(
        project_root, final_root, dense_root, dataset, node_table,
        args.random_state, args.cluster_min_clusters, args.cluster_max_clusters
    )
    if cluster_labels_meta is not None and len(cluster_labels_meta) == len(node_table):
        node_table["cluster_label"] = [f"Cluster {int(x)}" for x in cluster_labels_meta]
    if bg.empty or coords.empty:
        bg, coords = load_dense_background(dense_root, dataset, node_table, args.max_background_points, args.random_state)
    if coords.empty:
        coords = fallback_node_coords(adata, node_table)
    node_table = attach_coords(node_table, coords)
    bg = detect_cluster_background(bg, node_table)

    out_root = args.out_root if args.out_root.is_absolute() else project_root / args.out_root
    out_dir = out_root / dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    traj_dir = out_dir / "trajectory_per_root"
    traj_dir.mkdir(parents=True, exist_ok=True)

    node_table.to_csv(out_dir / f"{dataset}_node_biological_labels_v7_2_2.csv", index=False, encoding="utf-8-sig")
    comp.to_csv(out_dir / f"{dataset}_node_cell_type_composition_long_v7_2_2.csv", index=False, encoding="utf-8-sig")
    edges.to_csv(out_dir / f"{dataset}_final_edges_for_biological_map_v7_2_2.csv", index=False, encoding="utf-8-sig")

    roots = sorted([int(x) for x in pd.unique(edges["root_pos"]) if int(x) >= 0]) if not edges.empty else []
    print(f"[INFO:{dataset}] roots_to_plot={roots}; trajectory_dir={traj_dir}", flush=True)
    if not roots:
        raise RuntimeError(f"No root_pos found in final edges for {dataset}; no per-root visualization can be generated.")

    summary_rows = []
    for rp in roots:
        row = plot_root_story(dataset, rp, bg, node_table, comp, edges, X, genes, traj_dir, args.dpi)
        if row:
            summary_rows.append(row)
            print(f"[SAVED:{dataset}] root R{rp} -> {traj_dir / (dataset + '_root_R' + str(rp) + '_biological_story_v7_2.png')}", flush=True)
        else:
            print(f"[WARN:{dataset}] root R{rp} returned empty trajectory; skipped.", flush=True)
    if summary_rows:
        pd.DataFrame(summary_rows).to_csv(out_dir / f"{dataset}_trajectory_biological_summary_v7_2_2.csv", index=False, encoding="utf-8-sig")

    manifest = {
        "dataset": dataset,
        "metacell_h5ad": str(h5ad_path),
        "tree_dir": str(tree_dir),
        "edge_file": edge_file,
        "n_nodes": int(len(node_table)),
        "n_edges": int(len(edges)),
        "n_roots": int(len(roots)),
        "out_dir": str(out_dir),
    }
    pd.DataFrame([manifest]).to_csv(out_dir / f"{dataset}_biological_interpretation_manifest_v7_2_2.csv", index=False, encoding="utf-8-sig")
    print(f"[DONE] {dataset}: {out_dir}", flush=True)
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Publication-style root-wise biological interpretation for trajectory nodes.")
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--final-root", type=Path, required=True)
    parser.add_argument("--dense-root", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+", required=True)
    parser.add_argument("--out-root", type=Path, default=Path("outputs/CB_figure/biological_interpretation_v7_2_2"))
    parser.add_argument("--edge-source", default="auto", help="auto/backbone/tree/full or explicit edge CSV file name")
    parser.add_argument("--max-background-points", type=int, default=90000)
    parser.add_argument("--random-state", type=int, default=20260707)
    parser.add_argument("--cluster-min-clusters", type=int, default=14)
    parser.add_argument("--cluster-max-clusters", type=int, default=35)
    parser.add_argument("--dpi", type=int, default=320)
    return parser


def main():
    args = build_parser().parse_args()
    project_root = args.project_root.resolve()
    final_root = args.final_root.resolve()
    dense_root = args.dense_root.resolve()
    datasets = parse_datasets(args.datasets)

    print("[RUN] biological node and trajectory interpretation v7.2.2.1", flush=True)
    print(f"[RUN] project_root={project_root}", flush=True)
    print(f"[RUN] final_root={final_root}", flush=True)
    print(f"[RUN] dense_root={dense_root}", flush=True)
    print(f"[RUN] datasets={', '.join(datasets)}", flush=True)

    rows = []
    failures = []
    for dataset in datasets:
        try:
            rows.append(run_one(project_root, final_root, dense_root, dataset, args))
        except Exception as exc:
            failures.append((dataset, type(exc).__name__, str(exc)))
            print(f"[FAIL] {dataset}: {type(exc).__name__}: {exc}", flush=True)

    out_root = args.out_root if args.out_root.is_absolute() else project_root / args.out_root
    out_root.mkdir(parents=True, exist_ok=True)
    if rows:
        pd.DataFrame(rows).to_csv(out_root / "all_datasets_biological_interpretation_manifest_v7_2_2.csv", index=False, encoding="utf-8-sig")
    if failures:
        print("\n[FAILURES]", flush=True)
        for f in failures:
            print(f, flush=True)
        raise SystemExit(1)
    print("\n[DONE] all requested datasets completed", flush=True)


if __name__ == "__main__":
    main()
