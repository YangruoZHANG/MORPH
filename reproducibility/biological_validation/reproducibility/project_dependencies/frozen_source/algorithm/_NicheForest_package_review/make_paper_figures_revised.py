#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Revised paper-oriented visualization for NicheForest.

Main outputs:
  outputs/paper_figures/final_main_revised/
    Fig2_cross_dataset_overview.pdf/png
    Fig3_GSE_detailed.pdf/png
    Fig4_Xenium_detailed.pdf/png
    Fig5_biological_interpretation_revised.pdf/png, if usable roots exist
    revised_input_inventory.csv
    revised_figure_manifest.csv
    revised_run_report.txt

Core idea:
  - Main figures should not look like debug figures.
  - If cell-level spatial h5ad is available, use dense cell-level background.
  - Overlay metacell-level NicheForest tree on top.
  - Do not use Background/Unknown as biological evidence.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import textwrap
import types
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

try:
    import anndata as ad
except Exception:
    ad = None

try:
    from scipy.spatial import cKDTree
except Exception:
    cKDTree = None

try:
    from sklearn.decomposition import PCA
    from sklearn.metrics import pairwise_distances
except Exception:
    PCA = None
    pairwise_distances = None


# ============================================================
# Style
# ============================================================

M = {
    "ink": "#4E4A45",
    "light_ink": "#6A655F",
    "grid": "#DDD6CC",
    "background": "#D9D6D1",
    "soft_bg": "#F7F4EF",
    "T0": "#7C94A8",
    "T1": "#D8A47F",
    "T2": "#93A48A",
    "T3": "#C68A8A",
    "T4": "#A69BBE",
    "T5": "#88A7A0",
    "edge": "#5E5A56",
    "teal": "#88A7A0",
    "ochre": "#C8A46A",
}

ROOT_COLORS = [M[f"T{i}"] for i in range(6)] + ["#B7A08A", "#8E7D90"]
ANNOT_COLORS = [
    M["T0"], M["T1"], M["T2"], M["T3"], M["T4"],
    M["T5"], M["ochre"], "#B0AAA0", "#CAB8A2"
]

BAD_LABELS = {
    "background", "unknown", "na", "n/a", "none",
    "unassigned", "other", "ambiguous"
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "axes.titlesize": 10,
    "axes.labelsize": 8,
    "axes.linewidth": 0.6,
    "axes.edgecolor": M["light_ink"],
    "xtick.color": M["ink"],
    "ytick.color": M["ink"],
    "text.color": M["ink"],
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
})


def morandi_cmap():
    return LinearSegmentedColormap.from_list(
        "morandi_pseudotime",
        ["#E9E4DC", M["T2"], M["T0"], M["T4"]],
        N=256,
    )


def ambiguity_cmap():
    return LinearSegmentedColormap.from_list(
        "morandi_ambiguity",
        ["#E8E1D8", "#B99586", "#7E5F5A"],
        N=256,
    )


def root_color(root_pos: int) -> str:
    return ROOT_COLORS[int(root_pos) % len(ROOT_COLORS)]


def ensure(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def savefig(fig, outdir: Path, name: str):
    ensure(outdir)
    fig.savefig(outdir / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(outdir / f"{name}.png", dpi=600, bbox_inches="tight")
    plt.close(fig)


def simplify_axes(ax, equal=False):
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("")
    ax.set_ylabel("")
    for sp in ["top", "right", "left", "bottom"]:
        ax.spines[sp].set_visible(False)
    if equal:
        ax.set_aspect("equal", adjustable="datalim")


def panel_label(ax, label: str):
    ax.text(
        -0.06, 1.05, label,
        transform=ax.transAxes,
        fontsize=13,
        fontweight="bold",
        va="bottom",
        ha="left",
        color=M["ink"],
    )


# ============================================================
# File scanning and matching
# ============================================================

RUN_MARKERS = [
    "final_selected_backbone_tree_edges.csv",
    "final_selected_tree_edges.csv",
    "final_selected_full_tree_edges.csv",
    "final_selected_pseudotime.csv",
    "final_node_assignments.csv",
    "final_branch_segments.csv",
    "multi_root_membership_diagnostics.csv",
    "multi_root_membership_summary.csv",
    "cmi_e_edge_support.csv",
    "cmi_e_edge_evidence.csv",
    "tree_pair_relation_matrix_detailed.csv",
    "tree_selection_decisions.csv",
    "run_summary.json",
    # Legacy/base-pipeline outputs used by the final seven real datasets.
    "root_specific_tree_edges.csv",
    "refined_root_specific_tree_edges.csv",
    "soft_membership.csv",
    "tree_summaries.csv",
]


@dataclass
class DatasetMatch:
    name: str
    run_dir: Optional[Path]
    metacell_h5ad: Optional[Path]
    cell_h5ad: Optional[Path]
    annotated_h5ad: Optional[Path]
    cell_to_metacell_csv: Optional[Path] = None


@dataclass
class Bundle:
    name: str
    run_dir: Path
    meta: object
    cell: object
    ann: object
    edges: pd.DataFrame
    pseudo: pd.DataFrame
    assign: pd.DataFrame
    soft: pd.DataFrame
    cell_to_metacell_csv: Optional[Path] = None


def clean_name(x: str) -> str:
    x = str(x)
    x = re.sub(
        r"(_metacell|metacells|final|refined|progression|outputs|benchmark)",
        "",
        x,
        flags=re.I,
    )
    x = re.sub(r"[^A-Za-z0-9]+", "_", x).strip("_")
    return x


def guess_dataset_from_path(p: Path) -> str:
    s = str(p).replace("\\", "/").lower()
    keys = [
        "GSE193460",
        "GSE245582",
        "GSE",
        "xenium_breast",
        "xenium_lung",
        "xenium_melanoma",
    ]
    for k in keys:
        if k.lower() in s:
            return k
    parts = [clean_name(x) for x in p.parts if clean_name(x)]
    for x in reversed(parts):
        if any(tok in x.lower() for tok in ["gse", "xenium", "lung", "breast", "melanoma"]):
            return x
    return clean_name(p.stem)


def read_h5ad(path: Optional[Path]):
    if path is None or ad is None:
        return None
    try:
        return ad.read_h5ad(str(path))
    except Exception as e:
        print(f"[WARN] failed to read h5ad: {path} | {e}")
        return None


def has_spatial(a) -> bool:
    if a is None:
        return False
    if "spatial" in a.obsm and np.asarray(a.obsm["spatial"]).shape[1] >= 2:
        return True
    pairs = [("x", "y"), ("spatial_x", "spatial_y"), ("array_row", "array_col")]
    return any(x in a.obs.columns and y in a.obs.columns for x, y in pairs)


def has_annotation(a) -> bool:
    if a is None:
        return False
    keys = [
        "cell_type", "celltype", "annotation", "final_cell_type",
        "predicted_cell_type", "best_label", "compartment", "domain",
        "spatial_domain", "region", "eco_niche"
    ]
    return any(k in a.obs.columns for k in keys)


def scan_project(root: Path) -> Tuple[List[Path], List[Path]]:
    search_roots = [
        root / d for d in ["data", "outputs", "algorithms", "results", "figures"]
        if (root / d).exists()
    ]
    if not search_roots:
        search_roots = [root]

    h5ads = []
    run_dirs = []
    seen_dirs = set()

    for base in search_roots:
        for p in base.rglob("*.h5ad"):
            h5ads.append(p)

        for p in base.rglob("*.csv"):
            d = p.parent
            if d in seen_dirs:
                continue
            seen_dirs.add(d)
            score = sum((d / m).exists() for m in RUN_MARKERS)
            if score >= 3:
                run_dirs.append(d)

    return h5ads, run_dirs


def run_score(d: Path) -> int:
    score = sum((d / m).exists() for m in RUN_MARKERS)
    if (d / "final_selected_backbone_tree_edges.csv").exists():
        score += 5
    if (d / "final_node_assignments.csv").exists():
        score += 3
    return score


def preferred_final_matches(root: Path) -> Dict[str, DatasetMatch]:
    """Resolve the known final real-data run without scanning historical runs."""

    final_root = root / "outputs" / "final_all7_metacell_trees_20260628"
    datasets = [
        "GSE",
        "GSE193460",
        "GSE245582",
        "xenium_breast",
        "xenium_lung",
        "xenium_melanoma",
    ]
    matches: Dict[str, DatasetMatch] = {}
    for name in datasets:
        run_dir = final_root / "trees" / f"{name}_metacell"
        meta = final_root / "metacell_inputs" / f"{name}_metacell.h5ad"
        mapping = final_root / "metacells" / name / "cell_to_metacell.csv"
        if not run_dir.exists() or not meta.exists():
            continue

        cell = meta
        annotated = meta
        if name.startswith("xenium_"):
            organ = name.removeprefix("xenium_")
            annotated_candidate = (
                root
                / "algorithms"
                / "spatial_cell_annotator"
                / f"output_{organ}_merge"
                / "annotated_data.h5ad"
            )
            raw_candidate = root / "data" / f"{name}.h5ad"
            if annotated_candidate.exists():
                # The annotated file preserves the raw cell order and spatial
                # coordinates, so it can serve as both cell background and labels.
                cell = annotated_candidate
                annotated = annotated_candidate
            elif raw_candidate.exists():
                cell = raw_candidate
                annotated = raw_candidate

        matches[name] = DatasetMatch(
            name=name,
            run_dir=run_dir,
            metacell_h5ad=meta,
            cell_h5ad=cell,
            annotated_h5ad=annotated,
            cell_to_metacell_csv=mapping if mapping.exists() else None,
        )
    return matches


def match_datasets(root: Path) -> Dict[str, DatasetMatch]:
    preferred = preferred_final_matches(root)
    required = {
        "GSE",
        "GSE193460",
        "GSE245582",
        "xenium_breast",
        "xenium_lung",
        "xenium_melanoma",
    }
    if required.issubset(preferred):
        return preferred

    h5ads, run_dirs = scan_project(root)
    names = set(guess_dataset_from_path(p) for p in h5ads + run_dirs)

    for k in ["GSE", "GSE193460", "GSE245582", "xenium_breast", "xenium_lung", "xenium_melanoma"]:
        names.add(k)

    matches: Dict[str, DatasetMatch] = {}

    for name in sorted(names):
        h_for = [p for p in h5ads if name.lower() in str(p).lower()]
        r_for = [p for p in run_dirs if name.lower() in str(p).lower()]

        if name == "GSE":
            h_for = [p for p in h_for if not re.search(r"GSE\d+", str(p), flags=re.I)]
            r_for = [p for p in r_for if not re.search(r"GSE\d+", str(p), flags=re.I)]

        run_dir = max(r_for, key=run_score) if r_for else None

        expected_n = None
        if run_dir is not None:
            for fn in [
                "final_selected_backbone_tree_edges.csv",
                "final_selected_tree_edges.csv",
                "final_selected_full_tree_edges.csv",
            ]:
                fp = run_dir / fn
                if fp.exists():
                    try:
                        e = pd.read_csv(fp)
                        if {"source", "target"}.issubset(e.columns):
                            expected_n = int(max(e["source"].max(), e["target"].max())) + 1
                    except Exception:
                        pass
                    break

        meta = None
        cell = None
        annotated = None

        if h_for:
            records = []
            for p in h_for:
                a = read_h5ad(p)
                if a is None:
                    continue
                n = int(a.n_obs)
                is_meta = bool(re.search(r"meta|metacell|MC_", str(p), flags=re.I))
                closeness = abs(n - expected_n) if expected_n is not None else (0 if is_meta else n)
                records.append((p, n, is_meta, closeness, has_spatial(a), has_annotation(a)))

            if records:
                if expected_n is not None:
                    meta = min(records, key=lambda x: (x[3], -int(x[2])))[0]
                else:
                    meta = sorted(records, key=lambda x: (not x[2], x[1]))[0][0]

                spatial_records = [x for x in records if x[4]]
                if spatial_records:
                    cell = max(spatial_records, key=lambda x: (x[1], not x[2]))[0]
                else:
                    cell = max(records, key=lambda x: x[1])[0]

                annotated_records = [x for x in records if x[5]]
                annotated = max(annotated_records, key=lambda x: x[1])[0] if annotated_records else cell

        if run_dir or meta:
            matches[name] = DatasetMatch(
                name=name,
                run_dir=run_dir,
                metacell_h5ad=meta,
                cell_h5ad=cell,
                annotated_h5ad=annotated,
            )

    matches.update(preferred)
    return matches


def load_csv(run_dir: Path, candidates: List[str]) -> pd.DataFrame:
    if run_dir is None:
        return pd.DataFrame()

    for c in candidates:
        p = run_dir / c
        if p.exists():
            try:
                return pd.read_csv(p)
            except Exception:
                pass

    for c in candidates:
        stem = c.replace(".csv", "")
        hits = list(run_dir.rglob(f"*{stem}*.csv"))
        if hits:
            try:
                return pd.read_csv(hits[0])
            except Exception:
                pass

    return pd.DataFrame()


def make_pseudotime_from_edges(edges: pd.DataFrame) -> pd.DataFrame:
    """
    Old real-data outputs do not always contain final_selected_pseudotime.csv.
    They store pseudotime on edge endpoints:
      pseudotime_source, pseudotime_target.
    This function reconstructs a node-level pseudotime table.
    """
    if edges is None or edges.empty:
        return pd.DataFrame()

    required = {"source", "target"}
    if not required.issubset(edges.columns):
        return pd.DataFrame()

    rows = []
    root_col = edge_root_col(edges)

    for _, r in edges.iterrows():
        try:
            rp = int(r[root_col]) if root_col in edges.columns and pd.notna(r[root_col]) else 0

            if "pseudotime_source" in edges.columns:
                rows.append({
                    "node_id": int(r["source"]),
                    "root_pos": rp,
                    "selected_pseudotime": float(r["pseudotime_source"]),
                })
            if "pseudotime_target" in edges.columns:
                rows.append({
                    "node_id": int(r["target"]),
                    "root_pos": rp,
                    "selected_pseudotime": float(r["pseudotime_target"]),
                })
        except Exception:
            continue

    if not rows:
        return pd.DataFrame()

    out = pd.DataFrame(rows)
    out = (
        out.groupby(["node_id", "root_pos"], as_index=False)["selected_pseudotime"]
        .mean()
    )
    return out


def make_assignment_from_soft(soft: pd.DataFrame) -> pd.DataFrame:
    """
    Reconstruct node assignment from old soft_membership.csv.
    Expected columns:
      node_id, root_pos, A_ik, primary_root, entropy, shared_status.
    """
    if soft is None or soft.empty:
        return pd.DataFrame()

    if not {"node_id", "root_pos"}.issubset(soft.columns):
        return pd.DataFrame()

    s = soft.copy()
    s["node_id"] = pd.to_numeric(s["node_id"], errors="coerce")
    s["root_pos"] = pd.to_numeric(s["root_pos"], errors="coerce")
    s = s.dropna(subset=["node_id", "root_pos"])

    if s.empty:
        return pd.DataFrame()

    # Prefer explicit is_primary if available.
    if "is_primary" in s.columns:
        tmp = s[s["is_primary"].astype(str).str.lower().isin(["true", "1", "yes"])].copy()
        if not tmp.empty:
            out = tmp[["node_id", "root_pos"]].drop_duplicates().copy()
            out["node_id"] = out["node_id"].astype(int)
            out["root_pos"] = out["root_pos"].astype(int)
            return out

    # Otherwise use maximum A_ik.
    if "A_ik" in s.columns:
        s["A_ik"] = pd.to_numeric(s["A_ik"], errors="coerce").fillna(-np.inf)
        idx = s.groupby("node_id")["A_ik"].idxmax()
        out = s.loc[idx, ["node_id", "root_pos"]].copy()
        out["node_id"] = out["node_id"].astype(int)
        out["root_pos"] = out["root_pos"].astype(int)
        return out

    return pd.DataFrame()


def normalize_assignment_interface(assign: pd.DataFrame) -> pd.DataFrame:
    """Map v6 method-output columns to the compact plotting interface."""

    if assign is None or assign.empty:
        return pd.DataFrame()
    out = assign.copy()
    aliases = {
        "predicted_origin_root_pos": "root_pos",
        "primary_membership_root_pos": "root_pos",
        "predicted_origin_root_index": "root_index",
        "branch_segment_label": "segment_label",
        "final_pseudotime": "selected_pseudotime",
    }
    for source, target in aliases.items():
        if target not in out.columns and source in out.columns:
            out[target] = out[source]
    return out


def make_bundle(m: DatasetMatch) -> Optional[Bundle]:
    if m is None or m.run_dir is None or m.metacell_h5ad is None:
        return None

    meta = read_h5ad(m.metacell_h5ad)
    cell = (
        meta
        if m.cell_h5ad is None or m.cell_h5ad == m.metacell_h5ad
        else read_h5ad(m.cell_h5ad)
    )
    if m.annotated_h5ad is None:
        ann = cell
    elif m.annotated_h5ad == m.metacell_h5ad:
        ann = meta
    elif m.annotated_h5ad == m.cell_h5ad:
        ann = cell
    else:
        ann = read_h5ad(m.annotated_h5ad)

    if meta is None:
        return None

    # New v6 names + old real-data names.
    edges = load_csv(m.run_dir, [
        "final_selected_backbone_tree_edges.csv",
        "final_selected_tree_edges.csv",
        "final_selected_full_tree_edges.csv",
        "refined_root_specific_tree_edges.csv",
        "root_specific_tree_edges.csv",
        "initial_root_specific_tree_edges.csv",
    ])

    pseudo = load_csv(m.run_dir, [
        "final_selected_pseudotime.csv",
        "selected_pseudotime.csv",
        "pseudotime_table.csv",
    ])

    assign = load_csv(m.run_dir, [
        "final_node_assignments.csv",
        "node_assignments.csv",
    ])
    assign = normalize_assignment_interface(assign)

    soft = load_csv(m.run_dir, [
        "multi_root_membership_diagnostics.csv",
        "soft_membership.csv",
        "membership_node_diagnostics_v3.csv",
    ])

    # Old real-data outputs: reconstruct missing tables.
    if pseudo.empty:
        pseudo = make_pseudotime_from_edges(edges)

    if assign.empty:
        assign = make_assignment_from_soft(soft)

    return Bundle(
        name=m.name,
        run_dir=m.run_dir,
        meta=meta,
        cell=cell,
        ann=ann,
        edges=edges,
        pseudo=pseudo,
        assign=assign,
        soft=soft,
        cell_to_metacell_csv=m.cell_to_metacell_csv,
    )

# ============================================================
# Data helpers
# ============================================================

def get_coords(a):
    if a is None:
        return None

    if "spatial" in a.obsm:
        arr = np.asarray(a.obsm["spatial"])
        if arr.ndim == 2 and arr.shape[1] >= 2:
            return arr[:, :2].astype(float)

    for x, y in [("x", "y"), ("spatial_x", "spatial_y"), ("array_row", "array_col"), ("X", "Y")]:
        if x in a.obs.columns and y in a.obs.columns:
            return a.obs[[x, y]].to_numpy(float)

    return None


def get_matrix(a):
    X = a.X
    try:
        if hasattr(X, "toarray"):
            X = X.toarray()
    except Exception:
        pass
    X = np.asarray(X)
    if X.ndim != 2 or X.shape[0] < 2:
        return None
    return X


def senior_umap_layout(a):
    """Reproduce the senior workflow's UMAP settings on metacell X_pca.

    For these 80-node metacell datasets we use an exact precomputed Euclidean
    distance matrix.  This is mathematically equivalent to the default metric
    path while avoiding an unnecessary approximate-neighbour dependency.
    """

    if a is None or "X_pca" not in a.obsm or pairwise_distances is None:
        return None
    cache_key = "X_senior_umap"
    if cache_key in a.obsm:
        cached = np.asarray(a.obsm[cache_key], dtype=float)
        if cached.ndim == 2 and cached.shape[1] >= 2:
            return cached[:, :2]

    # umap-learn imports pynndescent even when metric="precomputed".  The exact
    # small-n path does not call NNDescent, so lightweight placeholders prevent
    # a very long irrelevant import-time compilation on Windows.
    if "pynndescent" not in sys.modules:
        fake = types.ModuleType("pynndescent")

        class NNDescent:  # pragma: no cover - exact precomputed path never calls it
            pass

        fake.NNDescent = NNDescent
        fake_dist = types.ModuleType("pynndescent.distances")
        fake_dist.named_distances = {}
        fake_sparse = types.ModuleType("pynndescent.sparse")
        fake_sparse.sparse_named_distances = {}
        sys.modules["pynndescent"] = fake
        sys.modules["pynndescent.distances"] = fake_dist
        sys.modules["pynndescent.sparse"] = fake_sparse
    sys.modules.setdefault("tensorflow", None)

    try:
        import numba

        original_njit = numba.njit
        original_jit = numba.jit

        def no_jit(*args, **kwargs):
            if len(args) == 1 and callable(args[0]):
                return args[0]
            return lambda function: function

        # n=80 does not benefit from a many-minute first-call compilation.
        # The underlying UMAP Python implementation and optimization are kept.
        if "umap" not in sys.modules:
            numba.njit = no_jit
            numba.jit = no_jit
        try:
            import umap
        finally:
            numba.njit = original_njit
            numba.jit = original_jit

        x_pca = np.asarray(a.obsm["X_pca"], dtype=float)
        distances = pairwise_distances(x_pca, metric="euclidean")
        reducer = umap.UMAP(
            n_neighbors=min(15, max(2, a.n_obs - 1)),
            min_dist=0.3,
            random_state=7,
            n_epochs=50,
            metric="precomputed",
            force_approximation_algorithm=False,
        )
        coords = np.asarray(reducer.fit_transform(distances), dtype=float)
        a.obsm[cache_key] = coords
        return coords
    except Exception as exc:
        print(f"[WARN] senior UMAP failed; using stored embedding fallback: {exc}")
        return None


def get_embedding(a):
    if a is None:
        return None, "none"

    senior = senior_umap_layout(a)
    if senior is not None:
        return senior, "senior_umap_X_pca_n15_d03_seed7"

    for key in ["X_umap", "X_UMAP", "umap"]:
        if key in a.obsm:
            arr = np.asarray(a.obsm[key])
            if arr.ndim == 2 and arr.shape[1] >= 2:
                return arr[:, :2].astype(float), key

    for key in ["X_pca", "X_scVI", "X_tsne", "X_tSNE"]:
        if key in a.obsm:
            arr = np.asarray(a.obsm[key])
            if arr.ndim == 2 and arr.shape[1] >= 2:
                return arr[:, :2].astype(float), key

    X = get_matrix(a)
    if X is not None and PCA is not None:
        try:
            X_use = X[:, :min(X.shape[1], 2000)]
            emb = PCA(n_components=2, random_state=0).fit_transform(X_use)
            return emb.astype(float), "PCA_sklearn"
        except Exception:
            pass

    coords = get_coords(a)
    if coords is not None:
        return coords, "spatial_fallback"

    return np.zeros((a.n_obs, 2)), "zero_fallback"


def get_annotation(a) -> np.ndarray:
    if a is None:
        return np.array([])

    for c in [
        "cell_type", "celltype", "annotation", "final_cell_type",
        "predicted_cell_type", "best_label", "compartment", "domain",
        "spatial_domain", "region", "eco_niche"
    ]:
        if c in a.obs.columns:
            return a.obs[c].astype(str).fillna("Unknown").to_numpy()

    return np.array(["Unknown"] * a.n_obs)


def categorical_colors(labels: np.ndarray, grey_bad=True) -> Dict[str, str]:
    cats = list(pd.unique(pd.Series(labels.astype(str))))
    cats = sorted(cats, key=lambda x: (x.lower() in BAD_LABELS, x))
    mp = {}
    for i, c in enumerate(cats):
        if grey_bad and c.lower() in BAD_LABELS:
            mp[c] = M["background"]
        else:
            mp[c] = ANNOT_COLORS[i % len(ANNOT_COLORS)]
    return mp


def primary_root(bundle: Bundle) -> pd.DataFrame:
    if not bundle.assign.empty and {"node_id", "root_pos"}.issubset(bundle.assign.columns):
        out = bundle.assign[["node_id", "root_pos"]].drop_duplicates().copy()
        out["node_id"] = pd.to_numeric(out["node_id"], errors="coerce").astype("Int64")
        out = out.dropna(subset=["node_id", "root_pos"])
        out["node_id"] = out["node_id"].astype(int)
        out["root_pos"] = out["root_pos"].astype(int)
        return out

    if not bundle.soft.empty and {"node_id", "root_pos"}.issubset(bundle.soft.columns):
        score_col = None
        for c in ["A_ik", "membership", "prob", "weight"]:
            if c in bundle.soft.columns:
                score_col = c
                break
        if score_col:
            idx = bundle.soft.groupby("node_id")[score_col].idxmax()
            out = bundle.soft.loc[idx, ["node_id", "root_pos"]].copy()
            out["node_id"] = out["node_id"].astype(int)
            out["root_pos"] = out["root_pos"].astype(int)
            return out

    return pd.DataFrame(columns=["node_id", "root_pos"])


def make_meta_vectors(bundle: Bundle):
    n = bundle.meta.n_obs
    root_vec = np.full(n, -1, dtype=int)

    pr = primary_root(bundle)
    if not pr.empty:
        for _, r in pr.iterrows():
            node = int(r["node_id"])
            if 0 <= node < n:
                root_vec[node] = int(r["root_pos"])

    pseudo_vec = np.full(n, np.nan)
    if not bundle.pseudo.empty and "node_id" in bundle.pseudo.columns:
        pt_col = None
        for c in ["selected_pseudotime", "pseudotime", "tau"]:
            if c in bundle.pseudo.columns:
                pt_col = c
                break
        if pt_col:
            tmp = bundle.pseudo.copy()
            tmp["node_id"] = pd.to_numeric(tmp["node_id"], errors="coerce")
            tmp = tmp.dropna(subset=["node_id"])
            for node, sub in tmp.groupby("node_id"):
                node = int(node)
                if 0 <= node < n:
                    selected = sub
                    if "root_pos" in sub.columns and root_vec[node] >= 0:
                        root_values = pd.to_numeric(sub["root_pos"], errors="coerce")
                        root_subset = sub[root_values == root_vec[node]]
                        if not root_subset.empty:
                            selected = root_subset
                    values = pd.to_numeric(selected[pt_col], errors="coerce")
                    if values.notna().any():
                        pseudo_vec[node] = float(values.mean())

    entropy_vec = np.zeros(n)
    if not bundle.soft.empty and "node_id" in bundle.soft.columns:
        s = bundle.soft.copy()
        s["node_id"] = pd.to_numeric(s["node_id"], errors="coerce")
        s = s.dropna(subset=["node_id"])

        if "root_entropy_norm" in s.columns:
            ent_col = "root_entropy_norm"
        elif "entropy" in s.columns:
            ent_col = "entropy"
        else:
            ent_col = None

        if ent_col:
            s[ent_col] = pd.to_numeric(s[ent_col], errors="coerce")
            tmp = s.groupby("node_id", as_index=False)[ent_col].max()
            maxv = float(tmp[ent_col].max()) if np.isfinite(tmp[ent_col].max()) else 1.0
            if maxv <= 0:
                maxv = 1.0

            for _, r in tmp.iterrows():
                node = int(r["node_id"])
                if 0 <= node < n:
                    val = float(r[ent_col])
                    if ent_col == "entropy":
                        val = val / maxv
                    entropy_vec[node] = val

    return root_vec, pseudo_vec, entropy_vec

def root_indices(bundle: Bundle) -> Dict[int, int]:
    roots = {}

    for df in [bundle.edges, bundle.assign, bundle.pseudo, bundle.soft]:
        if df is None or df.empty:
            continue
        if {"root_pos", "root_index"}.issubset(df.columns):
            tmp = df[["root_pos", "root_index"]].dropna().drop_duplicates()
            for _, r in tmp.iterrows():
                try:
                    roots[int(r["root_pos"])] = int(r["root_index"])
                except Exception:
                    pass

    # Fallback: use minimum pseudotime node for each root.
    if not bundle.pseudo.empty and {"root_pos", "node_id"}.issubset(bundle.pseudo.columns):
        pt_col = None
        for c in ["selected_pseudotime", "pseudotime", "tau"]:
            if c in bundle.pseudo.columns:
                pt_col = c
                break
        if pt_col:
            for rp, sub in bundle.pseudo.groupby("root_pos"):
                try:
                    row = sub.sort_values(pt_col).iloc[0]
                    roots.setdefault(int(rp), int(row["node_id"]))
                except Exception:
                    pass

    return roots

def edge_root_col(edges: pd.DataFrame) -> str:
    for c in ["root_pos", "tree", "root", "root_id"]:
        if c in edges.columns:
            return c
    return "root_pos"


def plot_edges(ax, coords, edges: pd.DataFrame, root_filter=None, color=None, alpha=0.65, lw=1.0, zorder=3):
    if coords is None or edges is None or edges.empty:
        return
    if not {"source", "target"}.issubset(edges.columns):
        return

    ed = edges.copy()
    rc = edge_root_col(ed)

    if root_filter is not None and rc in ed.columns:
        ed = ed[ed[rc].astype(int) == int(root_filter)]

    for _, r in ed.iterrows():
        try:
            i, j = int(r["source"]), int(r["target"])
            if i >= len(coords) or j >= len(coords):
                continue
            if color is None and rc in ed.columns and pd.notna(r[rc]):
                col = root_color(int(r[rc]))
            else:
                col = color or M["edge"]
            ax.plot(
                [coords[i, 0], coords[j, 0]],
                [coords[i, 1], coords[j, 1]],
                color=col,
                alpha=alpha,
                lw=lw,
                zorder=zorder,
            )
        except Exception:
            continue


def plot_roots(ax, coords, roots: Dict[int, int], zorder=6):
    if coords is None:
        return
    for rp, idx in roots.items():
        if idx < len(coords):
            ax.scatter(
                coords[idx, 0], coords[idx, 1],
                marker="*",
                s=180,
                color=root_color(rp),
                edgecolor=M["edge"],
                linewidth=0.8,
                zorder=zorder,
            )


def map_meta_to_cells(meta_coords, cell_coords, values, default=np.nan):
    if meta_coords is None or cell_coords is None or cKDTree is None:
        return np.full(len(cell_coords) if cell_coords is not None else 0, default)

    arr = np.asarray(values)
    if len(arr) == 0:
        return np.full(len(cell_coords), default)

    tree = cKDTree(meta_coords)
    _, idx = tree.query(cell_coords, k=1)
    idx = np.clip(idx, 0, len(arr) - 1)
    return arr[idx]


def map_bundle_meta_to_cells(bundle: Bundle, values, default=np.nan):
    """Use the construction-time mapping instead of spatial nearest neighbours."""

    arr = np.asarray(values)
    n_cells = int(bundle.cell.n_obs) if bundle.cell is not None else 0
    if (
        bundle.cell_to_metacell_csv is not None
        and bundle.cell_to_metacell_csv.exists()
        and bundle.cell is not None
        and len(arr) == bundle.meta.n_obs
    ):
        try:
            mapping = pd.read_csv(bundle.cell_to_metacell_csv)
            if {"cell_id", "metacell"}.issubset(mapping.columns):
                cell_to_meta = dict(
                    zip(mapping["cell_id"].astype(str), mapping["metacell"].astype(str))
                )
                meta_lookup = {
                    str(name): index for index, name in enumerate(bundle.meta.obs_names)
                }
                if "metacell" in bundle.meta.obs.columns:
                    meta_lookup.update(
                        {
                            str(name): index
                            for index, name in enumerate(bundle.meta.obs["metacell"].astype(str))
                        }
                    )
                mapped_indices = np.asarray(
                    [
                        meta_lookup.get(cell_to_meta.get(str(cell_id), ""), -1)
                        for cell_id in bundle.cell.obs_names
                    ],
                    dtype=int,
                )
                dtype = object if arr.dtype.kind in {"O", "U", "S"} else float
                output = np.full(n_cells, default, dtype=dtype)
                valid = (mapped_indices >= 0) & (mapped_indices < len(arr))
                output[valid] = arr[mapped_indices[valid]]
                if valid.mean() >= 0.90:
                    return output
        except Exception as exc:
            print(
                f"[WARN] exact cell-to-metacell mapping failed for "
                f"{bundle.name}: {exc}; using spatial nearest-neighbour fallback"
            )

    return map_meta_to_cells(
        get_coords(bundle.meta),
        get_coords(bundle.cell),
        arr,
        default=default,
    )


def segment_labels(bundle: Bundle) -> np.ndarray:
    n = bundle.meta.n_obs
    out = np.array(["minor branches"] * n, dtype=object)

    df = bundle.assign
    seg_col = None
    for c in [
        "branch_segment", "segment_id", "segment_label",
        "final_segment", "assigned_segment", "branch_id",
        "branch", "segment", "tree_segment", "metacell_segment",
    ]:
        if not df.empty and c in df.columns:
            seg_col = c
            break

    if seg_col and "node_id" in df.columns:
        tmp = df[["node_id", "root_pos", seg_col]].dropna().copy()
        tmp["node_id"] = pd.to_numeric(tmp["node_id"], errors="coerce").astype("Int64")
        tmp = tmp.dropna(subset=["node_id"])
        labels = tmp[seg_col].astype(str)
        major = list(labels.value_counts().head(7).index)

        for _, r in tmp.iterrows():
            node = int(r["node_id"])
            if node < n:
                lab = str(r[seg_col])
                if lab in major:
                    root = int(r["root_pos"]) if pd.notna(r["root_pos"]) else 0
                    out[node] = f"T{root} · major branch {major.index(lab) + 1}"
                else:
                    out[node] = "minor branches"

        return out

    root_vec, _, _ = make_meta_vectors(bundle)
    for i, r in enumerate(root_vec):
        if r >= 0:
            out[i] = f"T{r} · major branch 1"
    return out


# ============================================================
# Figure 2
# ============================================================

def draw_forest_embedding(ax, bundle: Bundle, title: str):
    emb_meta, src = get_embedding(bundle.meta)
    root_vec, _, _ = make_meta_vectors(bundle)

    ax.scatter(
        emb_meta[:, 0], emb_meta[:, 1],
        s=9,
        color=M["background"],
        alpha=0.32,
        linewidth=0,
        zorder=0,
    )

    plot_edges(ax, emb_meta, bundle.edges, alpha=0.72, lw=1.15, zorder=2)

    for rp in sorted([x for x in np.unique(root_vec) if x >= 0]):
        idx = np.where(root_vec == rp)[0]
        ax.scatter(
            emb_meta[idx, 0], emb_meta[idx, 1],
            s=24,
            color=root_color(rp),
            alpha=0.88,
            edgecolor="white",
            linewidth=0.25,
            zorder=4,
        )

    plot_roots(ax, emb_meta, root_indices(bundle))
    ax.set_title(title.replace("_", " "), fontweight="bold", pad=3)
    simplify_axes(ax)

    roots_present = sorted([x for x in np.unique(root_vec) if x >= 0])
    handles = [
        Line2D(
            [0], [0],
            marker="*",
            color="none",
            markerfacecolor=root_color(r),
            markeredgecolor=M["edge"],
            markersize=9,
            label=f"T{r}",
        )
        for r in roots_present[:5]
    ]
    if handles:
        ax.legend(handles=handles, loc="upper right", frameon=False, fontsize=7)


def make_fig2(matches: Dict[str, DatasetMatch], root: Path, outdir: Path, report: List[str]):
    wanted = ["GSE193460", "GSE245582", "xenium_breast", "xenium_lung"]
    bundles = []

    for name in wanted:
        if name not in matches:
            report.append(f"Fig2 missing dataset: {name}")
            continue
        b = make_bundle(matches[name])
        if b is not None and not b.edges.empty:
            bundles.append((name, b))
            _, embedding_source = get_embedding(b.meta)
            report.append(f"Fig2 {name} embedding: {embedding_source}")
        else:
            report.append(f"Fig2 failed bundle: {name}")

    if not bundles:
        return

    fig, axes = plt.subplots(2, 2, figsize=(12, 8.8), constrained_layout=True)
    fig.suptitle(
        "Cross-dataset overview of inferred multi-root trajectory forests",
        fontsize=16,
        fontweight="bold",
    )

    for ax, letter, item in zip(axes.ravel(), "ABCD", bundles):
        name, b = item
        panel_label(ax, letter)
        draw_forest_embedding(ax, b, name)

    for ax in axes.ravel()[len(bundles):]:
        ax.axis("off")

    savefig(fig, outdir, "Fig2_cross_dataset_overview")


# ============================================================
# Figure 3: GSE structure case
# ============================================================

def plot_annotation(ax, coords, a, title: str, s=14):
    labels = get_annotation(a)
    cmap = categorical_colors(labels)
    colors = [cmap.get(x, M["background"]) for x in labels]

    ax.scatter(
        coords[:, 0],
        coords[:, 1],
        s=s,
        c=colors,
        alpha=0.82,
        linewidth=0,
        rasterized=len(coords) > 5000,
    )
    ax.set_title(title, fontweight="bold", pad=3)
    simplify_axes(ax)

    cats = [c for c in pd.unique(pd.Series(labels)) if str(c).lower() not in BAD_LABELS]
    cats = cats[:6]
    if cats:
        handles = [
            Line2D(
                [0], [0],
                marker="o",
                color="none",
                markerfacecolor=cmap[c],
                markeredgecolor="none",
                markersize=5,
                label=str(c),
            )
            for c in cats
        ]
        ax.legend(handles=handles, loc="upper left", frameon=False, fontsize=6)


def make_fig3(matches: Dict[str, DatasetMatch], root: Path, outdir: Path, report: List[str]):
    if "GSE" not in matches:
        report.append("Fig3 skipped: GSE not found")
        return

    b = make_bundle(matches["GSE"])
    if b is None:
        report.append("Fig3 skipped: GSE bundle failed")
        return

    emb, src = get_embedding(b.meta)
    report.append(f"Fig3 GSE embedding: {src}")
    root_vec, pseudo_vec, entropy_vec = make_meta_vectors(b)

    fig, axes = plt.subplots(2, 3, figsize=(12, 7.2), constrained_layout=True)
    fig.suptitle(
        "Representative multi-root trajectory structure in GSE",
        fontsize=15,
        fontweight="bold",
    )
    ax = axes.ravel()

    panel_label(ax[0], "A")
    plot_annotation(ax[0], emb, b.meta, "Cell-state annotation", s=16)

    panel_label(ax[1], "B")
    ax[1].scatter(emb[:, 0], emb[:, 1], s=10, color=M["background"], alpha=0.25, linewidth=0)
    for rp in sorted([x for x in np.unique(root_vec) if x >= 0]):
        idx = np.where(root_vec == rp)[0]
        ax[1].scatter(emb[idx, 0], emb[idx, 1], s=20, color=root_color(rp), alpha=0.85, linewidth=0, label=f"T{rp}")
    ax[1].legend(frameon=False, fontsize=7, loc="upper right")
    ax[1].set_title("Primary root basin", fontweight="bold")
    simplify_axes(ax[1])

    panel_label(ax[2], "C")
    ax[2].scatter(emb[:, 0], emb[:, 1], s=9, color=M["background"], alpha=0.30, linewidth=0)
    plot_edges(ax[2], emb, b.edges, alpha=0.58, lw=1.0)
    for rp in sorted([x for x in np.unique(root_vec) if x >= 0]):
        idx = np.where(root_vec == rp)[0]
        ax[2].scatter(emb[idx, 0], emb[idx, 1], s=13, color=root_color(rp), alpha=0.70, linewidth=0)
    plot_roots(ax[2], emb, root_indices(b))
    ax[2].set_title("Multi-root forest", fontweight="bold")
    simplify_axes(ax[2])

    panel_label(ax[3], "D")
    ax[3].scatter(emb[:, 0], emb[:, 1], s=9, color=M["background"], alpha=0.25, linewidth=0)
    finite = np.isfinite(pseudo_vec)
    if finite.any():
        v = pseudo_vec[finite]
        vv = (v - v.min()) / (v.max() - v.min() + 1e-9)
        sc = ax[3].scatter(emb[finite, 0], emb[finite, 1], s=20, c=vv, cmap=morandi_cmap(), alpha=0.90, linewidth=0)
        plt.colorbar(sc, ax=ax[3], fraction=0.035, pad=0.02, label="root-normalized pseudotime")
    plot_edges(ax[3], emb, b.edges, color=M["edge"], alpha=0.20, lw=0.6)
    ax[3].set_title("Per-root pseudotime", fontweight="bold")
    simplify_axes(ax[3])

    panel_label(ax[4], "E")
    segs = segment_labels(b)
    cmap = categorical_colors(segs, grey_bad=False)
    ax[4].scatter(emb[:, 0], emb[:, 1], s=9, color=M["background"], alpha=0.25, linewidth=0)
    for lab in pd.unique(pd.Series(segs)):
        idx = np.where(segs == lab)[0]
        ax[4].scatter(emb[idx, 0], emb[idx, 1], s=16, color=cmap[lab], alpha=0.85, linewidth=0, label=lab)
    plot_edges(ax[4], emb, b.edges, color=M["edge"], alpha=0.18, lw=0.6)
    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=cmap[l], markersize=4, label=l)
        for l in list(pd.unique(pd.Series(segs)))[:8]
    ]
    ax[4].legend(handles=handles, frameon=False, fontsize=5, loc="upper left", ncol=2)
    ax[4].set_title("Derived branch segments", fontweight="bold")
    simplify_axes(ax[4])

    panel_label(ax[5], "F")
    sc = ax[5].scatter(emb[:, 0], emb[:, 1], s=20, c=entropy_vec, cmap=ambiguity_cmap(), alpha=0.90, linewidth=0)
    plt.colorbar(sc, ax=ax[5], fraction=0.035, pad=0.02, label="membership entropy")
    ax[5].text(
        0.03, 0.05,
        f"{len(np.unique(root_vec[root_vec >= 0]))} roots | {b.meta.n_obs} metacells\n{len(b.edges)} root-conditioned edges",
        transform=ax[5].transAxes,
        fontsize=7,
        bbox=dict(boxstyle="round", fc="white", ec=M["grid"], alpha=0.85),
    )
    ax[5].set_title("Root ambiguity", fontweight="bold")
    simplify_axes(ax[5])

    savefig(fig, outdir, "Fig3_GSE_detailed")


# ============================================================
# Figure 4: Xenium spatial case
# ============================================================

def choose_xenium(matches: Dict[str, DatasetMatch]) -> Optional[Bundle]:
    for name in ["xenium_lung", "xenium_breast", "xenium_melanoma"]:
        if name in matches:
            b = make_bundle(matches[name])
            if b is not None and b.cell is not None and has_spatial(b.cell):
                return b
    return None


def map_meta_root_to_cell(bundle: Bundle):
    root_vec, pseudo_vec, _ = make_meta_vectors(bundle)
    if bundle.cell is bundle.meta:
        return root_vec, pseudo_vec

    cell_root = map_bundle_meta_to_cells(bundle, root_vec, default=-1).astype(int)
    cell_pt = map_bundle_meta_to_cells(bundle, pseudo_vec, default=np.nan).astype(float)
    return cell_root, cell_pt


def make_fig4(matches: Dict[str, DatasetMatch], root: Path, outdir: Path, report: List[str]):
    b = choose_xenium(matches)
    if b is None:
        report.append("Fig4 skipped: no usable Xenium cell-level spatial dataset")
        return

    cell_coords = get_coords(b.cell)
    meta_coords = get_coords(b.meta)
    emb_meta, embedding_source = get_embedding(b.meta)
    report.append(f"Fig4 {b.name} embedding: {embedding_source}")

    if cell_coords is None or meta_coords is None:
        report.append("Fig4 skipped: missing spatial coords")
        return

    cell_root, cell_pt = map_meta_root_to_cell(b)
    segs_meta = segment_labels(b)
    cell_seg = map_bundle_meta_to_cells(
        b,
        segs_meta,
        default="minor branches",
    )

    fig, axes = plt.subplots(2, 3, figsize=(12, 7.2), constrained_layout=True)
    fig.suptitle(
        f"Representative spatial multi-root trajectory in {b.name.replace('_', ' ')}",
        fontsize=15,
        fontweight="bold",
    )
    ax = axes.ravel()

    panel_label(ax[0], "A")
    ann_obj = b.ann if b.ann is not None and b.ann.n_obs == b.cell.n_obs else b.cell
    plot_annotation(ax[0], cell_coords, ann_obj, "Spatial annotation", s=5)
    simplify_axes(ax[0], equal=True)

    panel_label(ax[1], "B")
    ax[1].scatter(cell_coords[:, 0], cell_coords[:, 1], s=3, color=M["background"], alpha=0.30, linewidth=0, rasterized=True)
    for rp in sorted([x for x in np.unique(cell_root) if x >= 0]):
        idx = np.where(cell_root == rp)[0]
        ax[1].scatter(cell_coords[idx, 0], cell_coords[idx, 1], s=5, color=root_color(rp), alpha=0.70, linewidth=0, label=f"T{rp}", rasterized=True)
    ax[1].legend(frameon=False, fontsize=7, loc="upper right")
    ax[1].set_title("Spatial primary root", fontweight="bold")
    simplify_axes(ax[1], equal=True)

    panel_label(ax[2], "C")
    ax[2].scatter(cell_coords[:, 0], cell_coords[:, 1], s=2, color=M["background"], alpha=0.24, linewidth=0, rasterized=True)
    plot_edges(ax[2], meta_coords, b.edges, alpha=0.72, lw=1.05)
    ax[2].scatter(meta_coords[:, 0], meta_coords[:, 1], s=12, color="#E6DDD1", alpha=0.70, linewidth=0, zorder=3)
    plot_roots(ax[2], meta_coords, root_indices(b))
    ax[2].set_title("Spatial trajectory forest", fontweight="bold")
    simplify_axes(ax[2], equal=True)

    panel_label(ax[3], "D")
    ax[3].scatter(cell_coords[:, 0], cell_coords[:, 1], s=3, color=M["background"], alpha=0.25, linewidth=0, rasterized=True)
    finite = np.isfinite(cell_pt)
    if finite.any():
        v = cell_pt[finite]
        vv = (v - v.min()) / (v.max() - v.min() + 1e-9)
        sc = ax[3].scatter(cell_coords[finite, 0], cell_coords[finite, 1], s=5, c=vv, cmap=morandi_cmap(), alpha=0.78, linewidth=0, rasterized=True)
        plt.colorbar(sc, ax=ax[3], fraction=0.035, pad=0.02, label="root-normalized pseudotime")
    ax[3].set_title("Spatial pseudotime", fontweight="bold")
    simplify_axes(ax[3], equal=True)

    panel_label(ax[4], "E")
    labs = cell_seg.astype(str)
    cmap = categorical_colors(labs, grey_bad=False)
    ax[4].scatter(cell_coords[:, 0], cell_coords[:, 1], s=3, color=M["background"], alpha=0.25, linewidth=0, rasterized=True)
    top_labs = list(pd.Series(labs).value_counts().head(7).index)
    for lab in top_labs:
        idx = np.where(labs == lab)[0]
        ax[4].scatter(cell_coords[idx, 0], cell_coords[idx, 1], s=5, color=cmap[lab], alpha=0.75, linewidth=0, label=lab, rasterized=True)
    plot_edges(ax[4], meta_coords, b.edges, color=M["edge"], alpha=0.24, lw=0.6)
    ax[4].legend(frameon=False, fontsize=5, loc="upper left", ncol=2)
    ax[4].set_title("Spatial branch segments", fontweight="bold")
    simplify_axes(ax[4], equal=True)

    panel_label(ax[5], "F")
    ax[5].scatter(emb_meta[:, 0], emb_meta[:, 1], s=8, color=M["background"], alpha=0.32, linewidth=0)
    plot_edges(ax[5], emb_meta, b.edges, alpha=0.68, lw=1.0)
    plot_roots(ax[5], emb_meta, root_indices(b))
    ax[5].set_title("Expression-space forest", fontweight="bold")
    simplify_axes(ax[5])

    savefig(fig, outdir, "Fig4_Xenium_detailed")
    report.append(f"Fig4 used cell-level background: {b.name}, cell_n={b.cell.n_obs}, meta_n={b.meta.n_obs}")


# ============================================================
# Figure 4B / Supplement: senior-style slice faceting
# ============================================================

def _save_slice_figure(fig, outdir: Path, name: str):
    ensure(outdir)
    fig.savefig(outdir / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(outdir / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def _natural_sample_key(value: str):
    parts = re.split(r"(\d+)", str(value))
    return tuple(int(part) if part.isdigit() else part.lower() for part in parts)


def _slice_root_data(matches: Dict[str, DatasetMatch], root: Path):
    name = "GSE245582"
    if name not in matches:
        return None
    match = matches[name]
    original = root / "data" / "GSE245582.h5ad"
    mapping_path = match.cell_to_metacell_csv
    if not original.exists() or mapping_path is None or not mapping_path.exists():
        return None

    bundle = make_bundle(match)
    if bundle is None:
        return None
    adata = ad.read_h5ad(str(original), backed="r")
    if "sample" not in adata.obs.columns or "spatial" not in adata.obsm:
        if getattr(adata, "file", None) is not None:
            adata.file.close()
        return None

    mapping = pd.read_csv(mapping_path)
    if not {"cell_id", "metacell"}.issubset(mapping.columns):
        if getattr(adata, "file", None) is not None:
            adata.file.close()
        return None

    root_vec, _, _ = make_meta_vectors(bundle)
    meta_to_root = {
        str(name): int(root_vec[index])
        for index, name in enumerate(bundle.meta.obs_names)
    }
    if "metacell" in bundle.meta.obs.columns:
        meta_to_root.update(
            {
                str(name): int(root_vec[index])
                for index, name in enumerate(bundle.meta.obs["metacell"].astype(str))
            }
        )
    cell_to_meta = dict(
        zip(mapping["cell_id"].astype(str), mapping["metacell"].astype(str))
    )
    names = adata.obs_names.astype(str).to_numpy()
    cell_root = np.asarray(
        [meta_to_root.get(cell_to_meta.get(str(cell), ""), -1) for cell in names],
        dtype=int,
    )
    samples = adata.obs["sample"].astype(str).to_numpy()
    coords = np.asarray(adata.obsm["spatial"], dtype=float)[:, :2]
    roots = sorted(int(value) for value in np.unique(cell_root) if value >= 0)

    rows = []
    sample_values = sorted(pd.unique(samples), key=_natural_sample_key)
    max_n = max((int(np.sum(samples == sample)) for sample in sample_values), default=1)
    for sample in sample_values:
        mask = samples == sample
        mapped = cell_root[mask] >= 0
        counts = np.asarray(
            [np.sum(cell_root[mask] == root_pos) for root_pos in roots],
            dtype=float,
        )
        total = max(float(counts.sum()), 1.0)
        proportions = counts / total
        positive = proportions[proportions > 0]
        balance = (
            float(-(positive * np.log(positive)).sum() / np.log(max(len(roots), 2)))
            if len(positive)
            else 0.0
        )
        n_cells = int(mask.sum())
        mapped_fraction = float(mapped.mean()) if n_cells else 0.0
        size_score = math.log1p(n_cells) / max(math.log1p(max_n), 1e-9)
        score = 0.45 * mapped_fraction + 0.35 * balance + 0.20 * size_score
        rows.append(
            {
                "sample": sample,
                "n_cells": n_cells,
                "mapped_fraction": mapped_fraction,
                "root_balance_entropy": balance,
                "selection_score": score,
                **{
                    f"T{root_pos}_cells": int(counts[index])
                    for index, root_pos in enumerate(roots)
                },
            }
        )
    stats = pd.DataFrame(rows).sort_values(
        ["selection_score", "n_cells"],
        ascending=[False, False],
    )
    return adata, coords, samples, cell_root, roots, stats


def _plot_slice_grid(
    coords: np.ndarray,
    samples: np.ndarray,
    cell_root: np.ndarray,
    roots: List[int],
    selected_samples: List[str],
    title: str,
    ncols: int,
    point_size: float,
):
    ncols = min(ncols, max(1, len(selected_samples)))
    nrows = int(np.ceil(len(selected_samples) / ncols))
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(2.75 * ncols, 2.55 * nrows + 0.65),
        squeeze=False,
        constrained_layout=True,
    )
    for ax, sample in zip(axes.flat, selected_samples):
        mask = samples == sample
        unmapped = mask & (cell_root < 0)
        ax.scatter(
            coords[unmapped, 0],
            coords[unmapped, 1],
            s=point_size,
            color=M["background"],
            alpha=0.38,
            linewidth=0,
            rasterized=True,
        )
        for root_pos in roots:
            selected = mask & (cell_root == root_pos)
            if selected.any():
                ax.scatter(
                    coords[selected, 0],
                    coords[selected, 1],
                    s=point_size,
                    color=root_color(root_pos),
                    alpha=0.80,
                    linewidth=0,
                    rasterized=True,
                )
        ax.set_title(str(sample), fontsize=8, fontweight="semibold")
        simplify_axes(ax, equal=True)
    for ax in axes.flat[len(selected_samples):]:
        ax.axis("off")
    handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="",
            color=root_color(root_pos),
            markersize=6,
            label=f"T{root_pos}",
        )
        for root_pos in roots
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=max(1, len(handles)),
        frameon=False,
        title="root basin",
    )
    fig.suptitle(title, fontsize=14, fontweight="bold")
    return fig


def make_slice_figures(
    matches: Dict[str, DatasetMatch],
    root: Path,
    outdir: Path,
    supplementary_outdir: Path,
    report: List[str],
):
    loaded = _slice_root_data(matches, root)
    if loaded is None:
        report.append("Slice figures skipped: GSE245582 sample/mapping inputs unavailable")
        return
    adata, coords, samples, cell_root, roots, stats = loaded
    selected = stats.head(6)["sample"].astype(str).tolist()
    selected = sorted(selected, key=_natural_sample_key)
    all_samples = sorted(stats["sample"].astype(str).tolist(), key=_natural_sample_key)

    stats["selected_for_main"] = stats["sample"].isin(selected)
    stats.to_csv(outdir / "GSE245582_slice_selection.csv", index=False)

    main_fig = _plot_slice_grid(
        coords,
        samples,
        cell_root,
        roots,
        selected,
        "Representative GSE245582 tissue sections by inferred root basin",
        ncols=3,
        point_size=3.0,
    )
    _save_slice_figure(
        main_fig,
        outdir,
        "Fig4B_GSE245582_slice_mosaic",
    )

    full_fig = _plot_slice_grid(
        coords,
        samples,
        cell_root,
        roots,
        all_samples,
        "GSE245582 root basins across all 24 tissue sections",
        ncols=6,
        point_size=1.7,
    )
    _save_slice_figure(
        full_fig,
        supplementary_outdir,
        "FigS1_GSE245582_all_24_slices",
    )
    stats.to_csv(
        supplementary_outdir / "GSE245582_all_slice_summary.csv",
        index=False,
    )
    report.append(
        "Slice figures used GSE245582 sample faceting: "
        f"main={','.join(selected)}; supplementary={len(all_samples)} samples"
    )
    if getattr(adata, "file", None) is not None:
        adata.file.close()


# ============================================================
# Figure 5: conservative biological interpretation
# ============================================================

def read_biology_csv(root: Path) -> pd.DataFrame:
    candidates = [
        root / "outputs" / "paper_figures" / "final_main" / "selected_root_biology_main.csv",
        root / "outputs" / "paper_figures" / "final_main_revised" / "selected_root_biology_main_REVISED.csv",
        root / "selected_root_biology_main.csv",
    ]

    for p in candidates:
        if p.exists():
            try:
                return pd.read_csv(p)
            except Exception:
                pass

    hits = list((root / "outputs").rglob("*biology*.csv")) if (root / "outputs").exists() else []
    for p in hits:
        try:
            return pd.read_csv(p)
        except Exception:
            pass

    return pd.DataFrame()


def expand_signature_columns(bio: pd.DataFrame) -> pd.DataFrame:
    """Expand the current JSON signature interface into plotting columns."""

    if bio.empty or "signature_scores_json" not in bio.columns:
        return bio
    mapping = {
        "Hypoxia / metabolic stress": "Hypoxia",
        "Glycolysis": "Glycolysis",
        "M2 macrophage / immunosuppression": "M2 macrophage",
        "Effector T / immune activation": "Effector T",
        "Immune checkpoint / exhaustion": "Immune checkpoint",
        "CAF / ECM remodeling": "CAF / ECM",
        "EMT / mesenchymal transition": "EMT",
        "Angiogenesis / vascular remodeling": "Angiogenesis",
        "Interferon / inflammatory response": "Interferon",
        "Antigen presentation": "Antigen presentation",
        "Endothelial": "Endothelial",
        "Tumor proliferation": "Tumor proliferation",
    }
    out = bio.copy()
    for column in mapping.values():
        if column not in out.columns:
            out[column] = 0.0
    for index, raw in out["signature_scores_json"].items():
        try:
            values = json.loads(str(raw))
        except Exception:
            continue
        for source, target in mapping.items():
            if source in values:
                out.at[index, target] = pd.to_numeric(values[source], errors="coerce")
    return out


def make_fig5(matches: Dict[str, DatasetMatch], root: Path, outdir: Path, report: List[str]):
    bio = expand_signature_columns(read_biology_csv(root))
    if bio.empty:
        report.append("Fig5 skipped: no biology csv found")
        return

    dataset_col = "dataset" if "dataset" in bio.columns else None
    root_col = "root_pos" if "root_pos" in bio.columns else None
    label_col = "biological_process_label" if "biological_process_label" in bio.columns else None
    conf_col = "biological_process_confidence" if "biological_process_confidence" in bio.columns else None

    if not all([dataset_col, root_col, label_col, conf_col]):
        report.append("Fig5 skipped: biology csv lacks required columns")
        return

    bio[conf_col] = bio[conf_col].astype(str).str.lower()
    usable = bio[bio[conf_col].isin(["medium", "high"])].copy()

    if usable.empty:
        report.append("Fig5 skipped main: no medium/high confidence roots")
        bio.to_csv(outdir / "selected_root_biology_main_REVISED.csv", index=False)
        return

    usable = usable.head(4)
    usable.to_csv(outdir / "selected_root_biology_main_REVISED.csv", index=False)

    sig_cols = [
        c for c in [
            "Hypoxia", "Glycolysis", "M2 macrophage", "Effector T",
            "Immune checkpoint", "CAF / ECM", "EMT", "Angiogenesis",
            "Interferon", "Antigen presentation", "Endothelial",
            "Tumor proliferation",
        ]
        if c in usable.columns
    ]

    n = len(usable)
    fig, axes = plt.subplots(
        n,
        3,
        figsize=(12, max(2.8 * n, 4.2)),
        constrained_layout=True,
        gridspec_kw={"width_ratios": [1.15, 1.35, 1.0]},
    )
    if n == 1:
        axes = np.array([axes])

    fig.suptitle(
        "Conservative biological interpretation of representative root trajectories",
        fontsize=14,
        fontweight="bold",
    )

    for rowi, (_, row) in enumerate(usable.iterrows()):
        ds = str(row[dataset_col])
        rp = int(row[root_col])

        key = ds if ds in matches else ds.replace(" ", "_")
        b = make_bundle(matches[key]) if key in matches else None

        ax = axes[rowi, 0]
        if rowi == 0:
            panel_label(ax, "A")

        if b is not None:
            meta_coords = get_coords(b.meta)
            cell_coords = get_coords(b.cell)

            if meta_coords is not None and cell_coords is not None and b.cell is not b.meta:
                ax.scatter(
                    cell_coords[:, 0],
                    cell_coords[:, 1],
                    s=2,
                    color=M["background"],
                    alpha=0.22,
                    linewidth=0,
                    rasterized=True,
                )
                plot_edges(ax, meta_coords, b.edges, root_filter=rp, color=root_color(rp), alpha=0.75, lw=1.0)
                plot_roots(ax, meta_coords, {rp: root_indices(b).get(rp, 0)})
                simplify_axes(ax, equal=True)
            else:
                emb, _ = get_embedding(b.meta)
                ax.scatter(emb[:, 0], emb[:, 1], s=4, color=M["background"], alpha=0.25, linewidth=0)
                plot_edges(ax, emb, b.edges, root_filter=rp, color=root_color(rp), alpha=0.75, lw=1.0)
                plot_roots(ax, emb, {rp: root_indices(b).get(rp, 0)})
                simplify_axes(ax)

        ax.set_title(f"{ds} · T{rp}", fontweight="bold")

        ax = axes[rowi, 1]
        if rowi == 0:
            panel_label(ax, "B")
        ax.axis("off")

        label = str(row[label_col]).replace("trajectory trajectory", "trajectory")
        conf = str(row[conf_col])
        genes = ""
        for c in ["top_nmf_genes", "top_marker_genes", "top_genes", "nmf_genes"]:
            if c in usable.columns and pd.notna(row.get(c, np.nan)):
                genes = str(row[c])
                break
        sentence = (
            "Interpretation retained only when non-background annotation, "
            "root-specific gene-program evidence and integrated TME signatures "
            "were concordant."
        )

        txt = f"{textwrap.fill(label, width=40)}\n{conf} confidence\n\n"
        if genes and genes.lower() != "nan":
            txt += textwrap.fill(f"Marker/NMF: {genes[:110]}", width=48) + "\n\n"
        if sentence and sentence.lower() != "nan":
            txt += textwrap.fill(sentence[:220], width=52)

        ax.text(
            0.02, 0.92, txt,
            ha="left",
            va="top",
            fontsize=7.5,
            linespacing=1.25,
            bbox=dict(boxstyle="round,pad=0.35", fc=M["soft_bg"], ec=M["grid"]),
        )

        ax = axes[rowi, 2]
        if rowi == 0:
            panel_label(ax, "C")

        if sig_cols:
            vals = pd.to_numeric(row[sig_cols], errors="coerce").fillna(0).to_numpy(float)
            order = np.argsort(vals)[::-1][:5]
            labs = [sig_cols[i] for i in order][::-1]
            vv = vals[order][::-1]

            ax.barh(
                np.arange(len(labs)),
                vv,
                color=[ANNOT_COLORS[i % len(ANNOT_COLORS)] for i in range(len(labs))],
            )
            ax.set_yticks(np.arange(len(labs)))
            ax.set_yticklabels(labs, fontsize=7)
            ax.set_xlim(0, max(1.0, float(np.nanmax(vals) + 0.1)))
            ax.grid(axis="x", color=M["grid"], alpha=0.6, linewidth=0.5)

        ax.set_title("Signature evidence", fontweight="bold")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    savefig(fig, outdir, "Fig5_biological_interpretation_revised")


# ============================================================
# Main
# ============================================================

def write_manifest(outdir: Path, matches: Dict[str, DatasetMatch]):
    rows = []
    for fig in sorted(outdir.glob("Fig*.pdf")):
        rows.append({
            "figure_name": fig.name,
            "path": str(fig),
            "notes": "revised main paper figure",
        })
    pd.DataFrame(rows).to_csv(outdir / "revised_figure_manifest.csv", index=False)

    inv = []
    for name, m in matches.items():
        inv.append({
            "dataset": name,
            "run_dir": str(m.run_dir) if m.run_dir else "",
            "metacell_h5ad": str(m.metacell_h5ad) if m.metacell_h5ad else "",
            "cell_h5ad": str(m.cell_h5ad) if m.cell_h5ad else "",
            "annotated_h5ad": str(m.annotated_h5ad) if m.annotated_h5ad else "",
            "cell_to_metacell_csv": (
                str(m.cell_to_metacell_csv) if m.cell_to_metacell_csv else ""
            ),
        })
    pd.DataFrame(inv).to_csv(outdir / "revised_input_inventory.csv", index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", default=".")
    parser.add_argument(
        "--only",
        default="all",
        choices=["all", "fig2", "fig3", "fig4", "fig5", "slices"],
    )
    args = parser.parse_args()

    warnings.filterwarnings("ignore")

    root = Path(args.project_root).resolve()
    outdir = ensure(root / "outputs" / "paper_figures" / "final_main_revised")
    supplementary_outdir = ensure(
        root / "outputs" / "paper_figures" / "supplementary_revised"
    )

    report = []
    matches = match_datasets(root)

    report.append("Matched datasets:")
    for name, m in matches.items():
        report.append(
            f"- {name}: run={m.run_dir}, meta={m.metacell_h5ad}, "
            f"cell={m.cell_h5ad}, ann={m.annotated_h5ad}"
        )

    if args.only in ["all", "fig2"]:
        make_fig2(matches, root, outdir, report)

    if args.only in ["all", "fig3"]:
        make_fig3(matches, root, outdir, report)

    if args.only in ["all", "fig4"]:
        make_fig4(matches, root, outdir, report)

    if args.only in ["all", "slices"]:
        make_slice_figures(
            matches,
            root,
            outdir,
            supplementary_outdir,
            report,
        )

    if args.only in ["all", "fig5"]:
        make_fig5(matches, root, outdir, report)

    write_manifest(outdir, matches)
    (outdir / "revised_run_report.txt").write_text("\n".join(report), encoding="utf-8")

    print("\n".join(report[-30:]))
    print(f"[DONE] revised figures written to: {outdir}")


if __name__ == "__main__":
    main()
