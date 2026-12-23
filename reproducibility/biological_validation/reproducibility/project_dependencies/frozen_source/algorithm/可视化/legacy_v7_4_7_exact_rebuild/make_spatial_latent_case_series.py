#!/usr/bin/env python
"""Build interpretable Xenium NicheForest case-series figures.

The script screens several latent representations (existing geometric
embedding dimensions, PCA, NMF, measured TME signatures and pre-specified biological contrasts), selects
the best supported root/axis per dataset, and visualizes three complete cases:

spatial annotation -> root basin -> simplified trajectory backbone ->
root-conditioned pseudotime -> latent biological axis.

All statistical screening results are exported so the selected axes are
auditable rather than chosen only for visual appearance.
"""

from __future__ import annotations

import argparse
import json
import math
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import anndata as ad
import matplotlib as mpl
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch
from scipy import sparse
from scipy.stats import spearmanr
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import NMF, PCA
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors


INK = "#403E3B"
MUTED = "#716D68"
GRID = "#E7E3DF"
BACKGROUND = "#D9D6D1"
EDGE = "#5E5A56"
ROOT_COLORS = ["#7C94A8", "#D08A6C", "#93A48A", "#A69BBE"]
CLUSTER_COLORS = [
    "#6F8FA8",
    "#D08A6C",
    "#8FA17D",
    "#A18DA8",
    "#C0A16B",
    "#6F9D94",
    "#B9857D",
    "#8897A5",
    "#A68E78",
    "#839C73",
]
PT_CMAP = LinearSegmentedColormap.from_list(
    "morandi_pseudotime", ["#5B597E", "#557A95", "#6E9E9A", "#AAB58B", "#D3B56F"]
)
LATENT_CMAP = LinearSegmentedColormap.from_list(
    "morandi_latent", ["#718DA3", "#D8D3CC", "#C97B61"]
)

ANNOTATION_COLORS = {
    "Epithelial / tumor": "#C98A72",
    "T / NK": "#6F8FA8",
    "Myeloid": "#9A88A7",
    "Stromal": "#A99A69",
    "Endothelial": "#78A397",
    "B cell": "#8D9E7C",
    "Other / ambiguous": "#D4D1CD",
}

DETAILED_ANNOTATION_COLORS = {
    "Myeloid": "#718FA8",
    "Tumor_Epithelial": "#D28B73",
    "Epithelial": "#91A27E",
    "T_cell": "#9A8EA7",
    "Stem_Progenitor": "#B6A06E",
    "NK_cell": "#72A09A",
    "Ambiguous": "#B8B4B0",
    "Other": "#D6D3CF",
    "Fibroblast": "#AA947E",
    "B_cell": "#89A07E",
    "Endothelial": "#6E9C91",
    "Adipocyte": "#C4A58B",
    "Pericyte_SMC": "#9A7F75",
    "Neutrophil": "#B7877E",
}

SIGNATURES: Mapping[str, Sequence[str]] = {
    "Stromal / ECM": [
        "CTHRC1", "TNC", "COL6A1", "COL6A2", "COL6A3", "IGFBP7", "COL1A1",
        "COL1A2", "COL3A1", "DCN", "LUM", "ACTA2", "TAGLN", "FAP", "PDGFRA",
    ],
    "Myeloid / phagolysosome": [
        "MMP12", "SPP1", "IL1RN", "LST1", "TYROBP", "FCER1G", "CTSB", "CTSD",
        "LAPTM5", "C1QA", "C1QB", "C1QC", "APOE", "LGALS3", "MRC1", "CD163",
        "MARCO", "AIF1",
    ],
    "Effector T / NK": [
        "CD3D", "CD3E", "CD8A", "NKG7", "GNLY", "GZMB", "PRF1", "CCL5",
        "TRBC1", "TRAC",
    ],
    "Interferon": [
        "ISG15", "IFIT1", "IFIT2", "IFIT3", "MX1", "OAS1", "OAS2", "STAT1",
        "IRF7", "IFI6",
    ],
    "Angiogenesis / endothelial": [
        "PECAM1", "VWF", "EMCN", "KDR", "FLT1", "ANGPT2", "ACKR1", "CA4",
        "ENG", "ESAM",
    ],
    "Epithelial / tumor": [
        "EPCAM", "KRT8", "KRT18", "KRT19", "KRT14", "KRT17", "MUC1", "AGR3",
        "KRT7", "KRT5",
    ],
    "Luminal epithelial tumor": [
        "FOXA1", "ERBB2", "MLPH", "AGR3", "EPCAM", "KRT7", "MUC1", "ANKRD30A",
        "GATA3", "ESR1",
    ],
    "Melanocytic tumor": [
        "PMEL", "MLANA", "SOX10", "TYRP1", "MITF", "PLP1", "EDNRB", "S100B",
    ],
    "Proliferation": ["MKI67", "TOP2A", "PCNA", "UBE2C", "TYMS", "CENPF", "BIRC5"],
    "Hypoxia / glycolysis": [
        "CA9", "VEGFA", "LDHA", "SLC2A1", "ENO1", "GAPDH", "PGK1", "HK2",
    ],
    "Antigen presentation": [
        "HLA-DRA", "HLA-DRB1", "HLA-DPA1", "HLA-DPB1", "CD74", "B2M",
        "TAP1", "TAP2",
    ],
    "B cell": ["MS4A1", "CD79A", "CD79B", "CD37", "CD74", "CD22", "CD19"],
}

CONTRASTS: Sequence[Tuple[str, str, str]] = [
    ("Stromal / ECM", "Myeloid / phagolysosome", "Stromal-to-myeloid remodeling"),
    ("Epithelial / tumor", "Myeloid / phagolysosome", "Tumor-to-myeloid remodeling"),
    ("Epithelial / tumor", "Effector T / NK", "Tumor-immune interface"),
    ("Stromal / ECM", "Angiogenesis / endothelial", "Stromal-to-angiogenic remodeling"),
    ("Epithelial / tumor", "Interferon", "Interferon activation"),
    ("Stromal / ECM", "Proliferation", "Proliferative transition"),
    ("Epithelial / tumor", "Antigen presentation", "Antigen-presentation activation"),
    ("Effector T / NK", "Hypoxia / glycolysis", "Hypoxic immune exclusion"),
]


@dataclass
class CaseData:
    name: str
    meta: object
    edges: pd.DataFrame
    primary_root: np.ndarray
    membership: np.ndarray
    root_indices: Dict[int, int]
    pseudotime: Dict[int, np.ndarray]
    cell_xy: np.ndarray
    cell_annotation: np.ndarray
    cell_annotation_detailed: np.ndarray
    cell_meta_index: np.ndarray
    expression: np.ndarray
    genes: np.ndarray
    signature_scores: pd.DataFrame
    signature_genes: Dict[str, List[str]]
    candidate_vectors: Dict[str, np.ndarray]
    candidate_metadata: Dict[str, Dict[str, object]]


def set_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 8.2,
            "axes.titlesize": 9.2,
            "axes.labelsize": 8.2,
            "xtick.labelsize": 7.1,
            "ytick.labelsize": 7.1,
            "legend.fontsize": 6.8,
            "axes.edgecolor": "#C8C3BE",
            "axes.linewidth": 0.7,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def root_color(root: int) -> str:
    return ROOT_COLORS[int(root) % len(ROOT_COLORS)]


def bh_adjust(pvalues: Iterable[float]) -> np.ndarray:
    p = np.asarray(list(pvalues), dtype=float)
    result = np.full(len(p), np.nan)
    valid = np.isfinite(p)
    if not valid.any():
        return result
    values = p[valid]
    order = np.argsort(values)
    ranked = values[order]
    adjusted = ranked * len(ranked) / np.arange(1, len(ranked) + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    adjusted = np.clip(adjusted, 0, 1)
    restored = np.empty_like(adjusted)
    restored[order] = adjusted
    result[valid] = restored
    return result


def zscore(values: np.ndarray, axis: int = 0) -> np.ndarray:
    x = np.asarray(values, dtype=float)
    mean = np.nanmean(x, axis=axis, keepdims=True)
    sd = np.nanstd(x, axis=axis, keepdims=True)
    sd = np.where(sd > 1e-9, sd, 1.0)
    return (x - mean) / sd


def rank_scaled(values: np.ndarray) -> np.ndarray:
    """Spread finite pseudotime over [0, 1] without changing rank tests."""
    values = np.asarray(values, dtype=float)
    out = np.full(values.shape, np.nan, dtype=float)
    finite = np.isfinite(values)
    if not finite.any():
        return out
    ranks = pd.Series(values[finite]).rank(method="average").to_numpy(dtype=float)
    out[finite] = (ranks - 1.0) / max(len(ranks) - 1.0, 1.0)
    return out


def normalized_pseudotime(edges: pd.DataFrame, n_nodes: int) -> Dict[int, np.ndarray]:
    result: Dict[int, np.ndarray] = {}
    for root in sorted(pd.to_numeric(edges["root_pos"], errors="coerce").dropna().astype(int).unique()):
        sub = edges.loc[pd.to_numeric(edges["root_pos"], errors="coerce") == root]
        buckets: Dict[int, List[float]] = {}
        for row in sub.itertuples(index=False):
            for node_col, pt_col in [
                ("source", "pseudotime_source"),
                ("target", "pseudotime_target"),
            ]:
                node = int(getattr(row, node_col))
                value = float(getattr(row, pt_col))
                if np.isfinite(value):
                    buckets.setdefault(node, []).append(value)
        pt = np.full(n_nodes, np.nan)
        for node, values in buckets.items():
            if 0 <= node < n_nodes:
                pt[node] = float(np.mean(values))
        finite = np.isfinite(pt)
        if finite.any():
            lo, hi = np.nanmin(pt[finite]), np.nanmax(pt[finite])
            pt[finite] = (pt[finite] - lo) / (hi - lo) if hi > lo else 0.0
        result[int(root)] = pt
    return result


def aggregate_metacell_expression(
    cell,
    meta_names: Sequence[str],
    mapping_path: Path,
    chunk_size: int = 12000,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    mapping = pd.read_csv(mapping_path, usecols=["cell_id", "metacell"])
    by_cell = mapping.drop_duplicates("cell_id").copy()
    by_cell.index = by_cell["cell_id"].astype(str)
    mapped_names = by_cell["metacell"].reindex(pd.Index(cell.obs_names.astype(str))).to_numpy()
    lookup = {str(name): index for index, name in enumerate(meta_names)}
    meta_index = np.asarray(
        [lookup.get(str(value), -1) if pd.notna(value) else -1 for value in mapped_names],
        dtype=int,
    )
    coverage = float(np.mean(meta_index >= 0))
    if coverage < 0.95:
        raise RuntimeError(f"Cell-to-metacell mapping coverage too low: {coverage:.2%}")

    sums = np.zeros((len(meta_names), cell.n_vars), dtype=np.float64)
    counts = np.zeros(len(meta_names), dtype=np.int64)
    for start in range(0, cell.n_obs, chunk_size):
        end = min(start + chunk_size, cell.n_obs)
        block = cell.X[start:end]
        indices = meta_index[start:end]
        valid = indices >= 0
        if valid.any():
            assignment = sparse.csr_matrix(
                (
                    np.ones(valid.sum(), dtype=np.float32),
                    (np.flatnonzero(valid), indices[valid]),
                ),
                shape=(end - start, len(meta_names)),
            )
            grouped = assignment.T @ block
            if sparse.issparse(grouped):
                grouped = grouped.toarray()
            sums += np.asarray(grouped, dtype=np.float64)
            counts += np.bincount(indices[valid], minlength=len(meta_names))
    means = sums / np.maximum(counts[:, None], 1)
    return np.log1p(means), meta_index, counts


def coarse_annotation(labels: Sequence[str]) -> np.ndarray:
    output: List[str] = []
    for label in labels:
        value = str(label).lower().replace("_", " ")
        if "tumor" in value or "epithelial" in value or "stem" in value:
            output.append("Epithelial / tumor")
        elif "t cell" in value or value.startswith("t ") or "nk" in value:
            output.append("T / NK")
        elif any(token in value for token in ["myeloid", "macro", "mono", "neutro"]):
            output.append("Myeloid")
        elif any(token in value for token in ["fibro", "stromal", "mesench", "pericyte"]):
            output.append("Stromal")
        elif "endothelial" in value:
            output.append("Endothelial")
        elif "b cell" in value:
            output.append("B cell")
        else:
            output.append("Other / ambiguous")
    return np.asarray(output, dtype=object)


def signature_table(
    expression: np.ndarray,
    genes: np.ndarray,
) -> Tuple[pd.DataFrame, Dict[str, List[str]]]:
    gene_lookup = {str(g).upper(): i for i, g in enumerate(genes)}
    gene_z = zscore(expression, axis=0)
    scores: Dict[str, np.ndarray] = {}
    used: Dict[str, List[str]] = {}
    for name, members in SIGNATURES.items():
        present = [g for g in members if g.upper() in gene_lookup]
        used[name] = present
        if len(present) >= 2:
            indices = [gene_lookup[g.upper()] for g in present]
            scores[name] = np.nanmean(gene_z[:, indices], axis=1)
    return pd.DataFrame(scores), used


def build_candidates(
    expression: np.ndarray,
    genes: np.ndarray,
    signatures: pd.DataFrame,
    signature_genes: Dict[str, List[str]],
    geometric_features: np.ndarray,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Dict[str, object]]]:
    vectors: Dict[str, np.ndarray] = {}
    metadata: Dict[str, Dict[str, object]] = {}

    for name in signatures:
        key = f"sig:{name}"
        vectors[key] = signatures[name].to_numpy(float)
        metadata[key] = {
            "axis_type": "Signature",
            "axis_name": name,
            "display_name": name,
            "early_program": f"Low {name}",
            "late_program": name,
            "top_genes": ";".join(signature_genes.get(name, [])[:8]),
            "n_genes": len(signature_genes.get(name, [])),
        }

    for early, late, label in CONTRASTS:
        if early not in signatures or late not in signatures:
            continue
        key = f"contrast:{early}->{late}"
        vectors[key] = signatures[late].to_numpy(float) - signatures[early].to_numpy(float)
        metadata[key] = {
            "axis_type": "Composite",
            "axis_name": label,
            "display_name": label,
            "early_program": early,
            "late_program": late,
            "top_genes": (
                "early="
                + ",".join(signature_genes.get(early, [])[:4])
                + "; late="
                + ",".join(signature_genes.get(late, [])[:4])
            ),
            "n_genes": len(signature_genes.get(early, []))
            + len(signature_genes.get(late, [])),
        }

    variable = np.nanstd(expression, axis=0) > 1e-7
    xz = zscore(expression[:, variable], axis=0)
    variable_genes = genes[variable]
    n_pc = min(10, xz.shape[0] - 1, xz.shape[1])
    pca = PCA(n_components=n_pc, random_state=7)
    pc_scores = pca.fit_transform(xz)
    for index in range(n_pc):
        component = pc_scores[:, index]
        correlations = {
            signature: abs(spearmanr(component, signatures[signature]).statistic)
            for signature in signatures
        }
        biological = max(correlations, key=correlations.get) if correlations else "mixed program"
        order = np.argsort(np.abs(pca.components_[index]))[::-1][:8]
        key = f"pca:PC{index + 1}"
        vectors[key] = component
        metadata[key] = {
            "axis_type": "PCA",
            "axis_name": f"PC{index + 1}",
            "display_name": f"PC{index + 1} ({biological})",
            "early_program": f"Low PC{index + 1}",
            "late_program": biological,
            "top_genes": ";".join(variable_genes[order].astype(str)),
            "n_genes": len(order),
        }

    scaled = expression[:, variable].copy()
    scaled -= np.nanmin(scaled, axis=0, keepdims=True)
    denom = np.nanmax(scaled, axis=0, keepdims=True)
    scaled /= np.where(denom > 1e-9, denom, 1.0)
    n_nmf = min(6, scaled.shape[0] - 1, scaled.shape[1])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        nmf = NMF(
            n_components=n_nmf,
            init="nndsvda",
            random_state=7,
            max_iter=1500,
            tol=1e-5,
        )
        nmf_scores = nmf.fit_transform(np.maximum(scaled, 0))
    for index in range(n_nmf):
        component = nmf_scores[:, index]
        correlations = {
            signature: abs(spearmanr(component, signatures[signature]).statistic)
            for signature in signatures
        }
        full_order = np.argsort(nmf.components_[index])[::-1][:15]
        top_set = {str(gene).upper() for gene in variable_genes[full_order]}
        overlaps = {
            signature: len(top_set & {gene.upper() for gene in signature_genes.get(signature, [])})
            for signature in signatures
        }
        if overlaps and max(overlaps.values()) >= 2:
            biological = max(
                overlaps,
                key=lambda signature: (overlaps[signature], correlations.get(signature, 0)),
            )
        else:
            biological = max(correlations, key=correlations.get) if correlations else "mixed program"
        order = full_order[:8]
        key = f"nmf:NMF{index + 1}"
        vectors[key] = component
        metadata[key] = {
            "axis_type": "NMF",
            "axis_name": f"NMF{index + 1}",
            "display_name": f"NMF{index + 1}: {biological}",
            "early_program": f"Low {biological}",
            "late_program": f"{biological} program",
            "top_genes": ";".join(variable_genes[order].astype(str)),
            "n_genes": len(order),
        }

    n_components = min(5, geometric_features.shape[1])
    for index in range(n_components):
        key = f"geometry:Embedding{index + 1}"
        vectors[key] = np.asarray(geometric_features[:, index], dtype=float)
        metadata[key] = {
            "axis_type": "Geometry",
            "axis_name": f"Embedding{index + 1}",
            "display_name": f"Embedding{index + 1} (geometric control)",
            "early_program": "Low coordinate",
            "late_program": "High coordinate",
            "top_genes": "",
            "n_genes": 0,
        }

    return vectors, metadata


def load_case(root: Path, name: str) -> CaseData:
    final_root = root / "outputs" / "final_all7_metacell_trees_20260628"
    run_dir = final_root / "trees_v6_cmi_e" / f"{name}_metacell"
    meta_path = final_root / "metacell_inputs" / f"{name}_metacell.h5ad"
    mapping_path = final_root / "metacells" / name / "cell_to_metacell.csv"
    organ = name.removeprefix("xenium_")
    cell_path = (
        root
        / "algorithms"
        / "spatial_cell_annotator"
        / f"output_{organ}_merge"
        / "annotated_data.h5ad"
    )
    for path in [run_dir, meta_path, mapping_path, cell_path]:
        if not path.exists():
            raise FileNotFoundError(path)

    meta = ad.read_h5ad(meta_path)
    edges = pd.read_csv(run_dir / "final_selected_backbone_tree_edges.csv")
    soft = pd.read_csv(run_dir / "soft_membership.csv")
    primary = np.full(meta.n_obs, -1, dtype=int)
    n_roots = int(pd.to_numeric(soft["root_pos"], errors="coerce").max()) + 1
    membership = np.full((meta.n_obs, n_roots), np.nan, dtype=float)
    for node, group in soft.groupby("node_id"):
        if 0 <= int(node) < meta.n_obs:
            primary[int(node)] = int(group["primary_root"].iloc[0])
            for membership_row in group.itertuples(index=False):
                membership[int(node), int(membership_row.root_pos)] = float(membership_row.A_ik)
    root_indices = (
        edges.groupby("root_pos")["root_index"].first().astype(int).to_dict()
    )
    root_indices = {int(k): int(v) for k, v in root_indices.items()}
    constrained_path = run_dir / "final_constrained_pseudotime_by_root.csv"
    if constrained_path.exists():
        constrained = pd.read_csv(constrained_path)
        pseudotime = {
            int(root_pos): np.full(meta.n_obs, np.nan, dtype=float)
            for root_pos in sorted(root_indices)
        }
        for row in constrained.itertuples(index=False):
            root_pos = int(row.root_pos)
            node_id = int(row.node_id)
            if root_pos in pseudotime and 0 <= node_id < meta.n_obs:
                pseudotime[root_pos][node_id] = float(row.constrained_pseudotime)
    else:
        pseudotime = normalized_pseudotime(edges, meta.n_obs)
    pseudotime = {
        root_pos: rank_scaled(values) for root_pos, values in pseudotime.items()
    }

    cell = ad.read_h5ad(cell_path, backed="r")
    try:
        expression, cell_meta_index, _ = aggregate_metacell_expression(
            cell, meta.obs_names.astype(str), mapping_path
        )
        cell_xy = np.asarray(cell.obsm["spatial"])[:, :2].astype(np.float32)
        annotation_col = "cell_type" if "cell_type" in cell.obs else cell.obs.columns[0]
        detailed_annotations = cell.obs[annotation_col].astype(str).to_numpy()
        annotations = coarse_annotation(detailed_annotations)
        genes = np.asarray(cell.var_names.astype(str))
    finally:
        cell.file.close()

    signatures, signature_genes = signature_table(expression, genes)
    geometric = (
        np.asarray(meta.obsm["X_pca"])
        if "X_pca" in meta.obsm
        else np.asarray(meta.X)
    )
    vectors, metadata = build_candidates(
        expression, genes, signatures, signature_genes, geometric
    )
    return CaseData(
        name=name,
        meta=meta,
        edges=edges,
        primary_root=primary,
        membership=membership,
        root_indices=root_indices,
        pseudotime=pseudotime,
        cell_xy=cell_xy,
        cell_annotation=annotations,
        cell_annotation_detailed=detailed_annotations,
        cell_meta_index=cell_meta_index,
        expression=expression,
        genes=genes,
        signature_scores=signatures,
        signature_genes=signature_genes,
        candidate_vectors=vectors,
        candidate_metadata=metadata,
    )


def screen_cases(cases: Mapping[str, CaseData]) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for name, case in cases.items():
        n_roots = len(case.pseudotime)
        for root_pos, pt in case.pseudotime.items():
            basin_fraction = float(np.mean(case.primary_root == root_pos))
            root_edges = case.edges.loc[
                pd.to_numeric(case.edges["root_pos"], errors="coerce") == root_pos
            ]
            for key, vector in case.candidate_vectors.items():
                valid = np.isfinite(pt) & np.isfinite(vector)
                if valid.sum() < 15 or np.nanstd(vector[valid]) < 1e-9:
                    continue
                test = spearmanr(pt[valid], vector[valid])
                meta = case.candidate_metadata[key]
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
                        "axis_type": meta["axis_type"],
                        "axis_name": meta["axis_name"],
                        "display_name": meta["display_name"],
                        "rho": float(test.statistic),
                        "p_value": float(test.pvalue),
                        "top_genes": meta["top_genes"],
                        "n_genes": int(meta["n_genes"]),
                        "early_program": meta["early_program"],
                        "late_program": meta["late_program"],
                    }
                )
    frame = pd.DataFrame(rows)
    frame["q_value"] = bh_adjust(frame["p_value"])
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


def select_cases(screen: pd.DataFrame, n_cases: int = 3) -> pd.DataFrame:
    interpretable = screen.loc[
        screen["axis_type"].isin(["Composite", "NMF", "Signature"])
        & (screen["n_genes"] >= 2)
    ].copy()
    selected_rows = []
    for _, group in interpretable.groupby("dataset"):
        basin_supported = group.loc[group["basin_fraction"] >= 0.15]
        if not basin_supported.empty:
            group = basin_supported
        supported = group.loc[group["q_value"] <= 0.10]
        choice = (supported if not supported.empty else group).sort_values(
            "selection_score", ascending=False
        ).iloc[0]
        selected_rows.append(choice)
    selected = pd.DataFrame(selected_rows)
    selected["dataset_score"] = (
        1.20 * selected["rho"].abs()
        + 0.10 * selected["basin_fraction"]
        - 0.06 * np.maximum(selected["n_roots"] - 2, 0)
        - 0.10 * (selected["q_value"] > 0.05).astype(float)
    )
    return selected.sort_values("dataset_score", ascending=False).head(n_cases).reset_index(drop=True)


def orient_selection(
    row: pd.Series,
    case: CaseData,
) -> Tuple[np.ndarray, float, str, str, str]:
    vector = case.candidate_vectors[str(row["axis_key"])].copy()
    rho = float(row["rho"])
    early = str(row["early_program"])
    late = str(row["late_program"])
    display = str(row["display_name"])
    if rho < 0:
        vector *= -1
        rho *= -1
        early, late = late, early
        if row["axis_type"] == "Composite":
            display = f"{early}-to-{late}"
        elif row["axis_type"] in {"Signature", "NMF"}:
            display = f"{early} to {late}"
    return zscore(vector), rho, early, late, display


def simplified_backbone(
    case: CaseData,
    root_pos: int,
    max_paths: int = 3,
    max_edges: int = 22,
) -> pd.DataFrame:
    sub = case.edges.loc[
        pd.to_numeric(case.edges["root_pos"], errors="coerce") == root_pos
    ].copy()
    pt = case.pseudotime[root_pos]
    graph = nx.DiGraph()
    row_lookup: Dict[Tuple[int, int], int] = {}
    for idx, row in sub.iterrows():
        u, v = int(row["source"]), int(row["target"])
        if np.isfinite(pt[u]) and np.isfinite(pt[v]) and pt[u] > pt[v]:
            u, v = v, u
        graph.add_edge(u, v)
        row_lookup[(u, v)] = idx
    root_node = int(case.root_indices[root_pos])
    if root_node not in graph:
        return sub.head(min(max_edges, len(sub))).assign(path_rank=0)

    reachable = nx.descendants(graph, root_node) | {root_node}
    leaves = [node for node in reachable if graph.out_degree(node) == 0]
    paths: List[List[int]] = []
    for leaf in leaves:
        try:
            path = nx.shortest_path(graph, root_node, leaf)
        except nx.NetworkXNoPath:
            continue
        if len(path) >= 2:
            paths.append(path)
    paths.sort(
        key=lambda path: (
            len(path),
            pt[path[-1]] if np.isfinite(pt[path[-1]]) else -1,
        ),
        reverse=True,
    )
    selected_edges: Dict[Tuple[int, int], int] = {}
    for rank, path in enumerate(paths):
        edges = list(zip(path[:-1], path[1:]))
        new_edges = [edge for edge in edges if edge not in selected_edges]
        if rank > 0 and len(new_edges) < 2:
            continue
        if len(selected_edges) + len(new_edges) > max_edges:
            new_edges = new_edges[: max_edges - len(selected_edges)]
        for edge in new_edges:
            selected_edges[edge] = rank
        if len(set(selected_edges.values())) >= max_paths or len(selected_edges) >= max_edges:
            break
    if not selected_edges:
        return sub.head(min(max_edges, len(sub))).assign(path_rank=0)
    rows = []
    for edge, rank in selected_edges.items():
        idx = row_lookup.get(edge)
        if idx is None:
            continue
        row = sub.loc[idx].copy()
        row["source"], row["target"], row["path_rank"] = edge[0], edge[1], rank
        rows.append(row)
    return pd.DataFrame(rows)


def graph_constrained_supernodes(
    case: CaseData,
    root_pos: int,
    n_supernodes: int = 20,
) -> np.ndarray:
    """Create expression-similar, tree-neighbouring display supernodes."""

    n_nodes = case.meta.n_obs
    target = min(max(8, n_supernodes), n_nodes - 1)
    variable = np.nanstd(case.expression, axis=0) > 1e-7
    expression = zscore(case.expression[:, variable], axis=0)
    features = PCA(
        n_components=min(10, expression.shape[0] - 1, expression.shape[1]),
        random_state=7,
    ).fit_transform(expression)

    connectivity = sparse.lil_matrix((n_nodes, n_nodes), dtype=np.int8)
    root_edges = case.edges.loc[
        pd.to_numeric(case.edges["root_pos"], errors="coerce") == root_pos
    ]
    for row in root_edges.itertuples(index=False):
        u, v = int(row.source), int(row.target)
        connectivity[u, v] = 1
        connectivity[v, u] = 1
    neighbours = NearestNeighbors(
        n_neighbors=min(3, n_nodes)
    ).fit(features).kneighbors(return_distance=False)
    for node, local_neighbours in enumerate(neighbours):
        for neighbour in local_neighbours[1:]:
            connectivity[node, int(neighbour)] = 1
            connectivity[int(neighbour), node] = 1
    connectivity.setdiag(1)
    return AgglomerativeClustering(
        n_clusters=target,
        linkage="ward",
        connectivity=connectivity.tocsr(),
    ).fit_predict(features).astype(int)


def aggregate_supernode_values(
    values: np.ndarray,
    labels: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    output = np.full(len(np.unique(labels)), np.nan)
    for group in np.unique(labels):
        mask = (labels == group) & np.isfinite(values)
        if mask.any():
            output[int(group)] = np.average(
                values[mask], weights=np.maximum(weights[mask], 1)
            )
    return output


def aggregate_supernode_coordinates(
    coordinates: np.ndarray,
    labels: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    output = np.full((len(np.unique(labels)), coordinates.shape[1]), np.nan)
    for group in np.unique(labels):
        mask = labels == group
        output[int(group)] = np.average(
            coordinates[mask], axis=0, weights=np.maximum(weights[mask], 1)
        )
    return output


def aggregate_backbone_edges(
    backbone: pd.DataFrame,
    labels: np.ndarray,
) -> pd.DataFrame:
    edge_ranks: Dict[Tuple[int, int], int] = {}
    for row in backbone.itertuples(index=False):
        source, target = int(labels[int(row.source)]), int(labels[int(row.target)])
        if source == target:
            continue
        key = tuple(sorted((source, target)))
        edge_ranks[key] = min(edge_ranks.get(key, 999), int(row.path_rank))
    return pd.DataFrame(
        [
            {"source": source, "target": target, "path_rank": rank}
            for (source, target), rank in edge_ranks.items()
        ]
    )


def plot_panel_label(ax, letter: str) -> None:
    ax.text(
        0.02,
        0.98,
        letter,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=13,
        fontweight="bold",
        color=INK,
        zorder=50,
    )


def sample_cells(case: CaseData, max_cells: int = 52000) -> np.ndarray:
    if len(case.cell_xy) <= max_cells:
        return np.arange(len(case.cell_xy))
    seed = 700 + sum(ord(char) for char in case.name)
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(len(case.cell_xy), max_cells, replace=False))


def setup_spatial(ax, xy: np.ndarray) -> None:
    ax.set_aspect("equal")
    ax.set_xlim(np.nanmin(xy[:, 0]), np.nanmax(xy[:, 0]))
    ax.set_ylim(np.nanmin(xy[:, 1]), np.nanmax(xy[:, 1]))
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color("#D8D3CE")
        spine.set_linewidth(0.65)


def add_scale_bar(ax, xy: np.ndarray) -> None:
    x0, x1 = np.nanmin(xy[:, 0]), np.nanmax(xy[:, 0])
    y0, y1 = np.nanmin(xy[:, 1]), np.nanmax(xy[:, 1])
    width, height = x1 - x0, y1 - y0
    length = 500.0 if width >= 1800 else round(width * 0.12, -1)
    sx, sy = x0 + 0.055 * width, y0 + 0.065 * height
    ax.plot([sx, sx + length], [sy, sy], color=INK, lw=1.8, solid_capstyle="butt", zorder=30)
    ax.text(sx + length / 2, sy + 0.025 * height, f"{int(length)} µm", ha="center", fontsize=6.2)


def scatter_root_star(ax, xy: np.ndarray, node: int, root_pos: int, size: float = 135) -> None:
    ax.scatter(
        xy[node, 0],
        xy[node, 1],
        marker="*",
        s=size,
        facecolor=root_color(root_pos),
        edgecolor="white",
        linewidth=1.0,
        zorder=25,
    )
    ax.scatter(
        xy[node, 0],
        xy[node, 1],
        marker="*",
        s=size,
        facecolor="none",
        edgecolor=EDGE,
        linewidth=0.55,
        zorder=26,
    )


def plot_annotation(ax, case: CaseData, indices: np.ndarray) -> None:
    labels = case.cell_annotation
    ordered = list(ANNOTATION_COLORS)
    for label in ordered:
        mask = labels[indices] == label
        if mask.any():
            points = indices[mask]
            ax.scatter(
                case.cell_xy[points, 0],
                case.cell_xy[points, 1],
                s=0.42 if label == "Other / ambiguous" else 0.58,
                color=ANNOTATION_COLORS[label],
                alpha=0.34 if label == "Other / ambiguous" else 0.72,
                linewidth=0,
                rasterized=True,
            )
    add_scale_bar(ax, case.cell_xy)
    setup_spatial(ax, case.cell_xy)


def plot_annotation_detailed(ax, case: CaseData, indices: np.ndarray) -> None:
    """Old-style low-saturation cell-type palette used for the tissue panel."""
    labels = case.cell_annotation_detailed
    present = pd.Series(labels[indices]).value_counts()
    for label in list(DETAILED_ANNOTATION_COLORS):
        if label not in present:
            continue
        points = indices[labels[indices] == label]
        is_background = label in {"Other", "Ambiguous"}
        ax.scatter(
            case.cell_xy[points, 0],
            case.cell_xy[points, 1],
            s=0.38 if is_background else 0.56,
            color=DETAILED_ANNOTATION_COLORS[label],
            alpha=0.30 if is_background else 0.70,
            linewidth=0,
            rasterized=True,
        )
    add_scale_bar(ax, case.cell_xy)
    setup_spatial(ax, case.cell_xy)


def plot_basins(ax, case: CaseData, root_pos: int, indices: np.ndarray) -> None:
    mapped = case.cell_meta_index[indices]
    valid = mapped >= 0
    ax.scatter(
        case.cell_xy[indices, 0],
        case.cell_xy[indices, 1],
        s=0.42,
        color=BACKGROUND,
        alpha=0.34,
        linewidth=0,
        rasterized=True,
    )
    points = indices[valid]
    values = case.membership[mapped[valid], root_pos]
    membership_cmap = LinearSegmentedColormap.from_list(
        f"root_membership_{root_pos}", ["#E3E0DC", root_color(root_pos)]
    )
    ax.scatter(
        case.cell_xy[points, 0],
        case.cell_xy[points, 1],
        s=0.57,
        c=values,
        cmap=membership_cmap,
        vmin=0,
        vmax=1,
        alpha=0.80,
        linewidth=0,
        rasterized=True,
    )
    for star_root in sorted(case.root_indices):
        scatter_root_star(
            ax,
            np.asarray(case.meta.obsm["spatial"])[:, :2],
            case.root_indices[star_root],
            star_root,
        )
    ax.text(
        0.98,
        0.04,
        f"T{root_pos} membership",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=6.3,
        color=root_color(root_pos),
        fontweight="bold",
        bbox=dict(
            boxstyle="round,pad=0.18",
            facecolor="white",
            edgecolor="none",
            alpha=0.82,
        ),
    )
    add_scale_bar(ax, case.cell_xy)
    setup_spatial(ax, case.cell_xy)


def plot_backbone(
    ax,
    case: CaseData,
    root_pos: int,
    backbone: pd.DataFrame,
    indices: np.ndarray,
    coarse_labels: np.ndarray | None = None,
    show_cell_pseudotime: bool = False,
) -> None:
    if show_cell_pseudotime:
        mapped = case.cell_meta_index[indices]
        valid_mapping = mapped >= 0
        cell_pt = np.full(len(indices), np.nan)
        cell_pt[valid_mapping] = case.pseudotime[root_pos][mapped[valid_mapping]]
        ax.scatter(
            case.cell_xy[indices, 0],
            case.cell_xy[indices, 1],
            s=0.34,
            color=BACKGROUND,
            alpha=0.24,
            linewidth=0,
            rasterized=True,
        )
        finite = np.isfinite(cell_pt)
        ax.scatter(
            case.cell_xy[indices[finite], 0],
            case.cell_xy[indices[finite], 1],
            s=0.48,
            c=cell_pt[finite],
            cmap=PT_CMAP,
            vmin=0,
            vmax=1,
            alpha=0.46,
            linewidth=0,
            rasterized=True,
        )
    else:
        ax.scatter(
            case.cell_xy[indices, 0],
            case.cell_xy[indices, 1],
            s=0.38,
            color=BACKGROUND,
            alpha=0.32,
            linewidth=0,
            rasterized=True,
        )
    meta_xy = np.asarray(case.meta.obsm["spatial"])[:, :2]
    pt = case.pseudotime[root_pos]
    weights = (
        np.asarray(case.meta.obs["n_cells"], dtype=float)
        if "n_cells" in case.meta.obs
        else np.ones(case.meta.n_obs)
    )
    display_backbone = backbone
    display_root = case.root_indices[root_pos]
    node_sizes = None
    if coarse_labels is not None:
        meta_xy = aggregate_supernode_coordinates(meta_xy, coarse_labels, weights)
        pt = aggregate_supernode_values(pt, coarse_labels, weights)
        display_backbone = aggregate_backbone_edges(backbone, coarse_labels)
        display_root = int(coarse_labels[display_root])
        node_sizes = aggregate_supernode_values(weights, coarse_labels, np.ones_like(weights))
    ranks = (
        sorted(display_backbone["path_rank"].astype(int).unique(), reverse=True)
        if not display_backbone.empty
        else []
    )
    for rank in ranks:
        sub = display_backbone.loc[
            display_backbone["path_rank"].astype(int) == rank
        ]
        for row in sub.itertuples(index=False):
            u, v = int(row.source), int(row.target)
            ax.plot(
                [meta_xy[u, 0], meta_xy[v, 0]],
                [meta_xy[u, 1], meta_xy[v, 1]],
                color=root_color(root_pos),
                lw=2.0 if rank == 0 else 1.25,
                alpha=0.96 if rank == 0 else 0.58,
                zorder=10,
                solid_capstyle="round",
            )
    nodes = sorted(
        set(display_backbone["source"].astype(int))
        | set(display_backbone["target"].astype(int))
    )
    sizes = (
        24
        if node_sizes is None
        else 28 + 52 * np.sqrt(node_sizes[nodes] / max(np.nanmax(node_sizes), 1))
    )
    ax.scatter(
        meta_xy[nodes, 0],
        meta_xy[nodes, 1],
        s=sizes,
        c=pt[nodes],
        cmap=PT_CMAP,
        vmin=0,
        vmax=1,
        edgecolor="white",
        linewidth=0.4,
        zorder=12,
    )
    main = display_backbone.loc[
        display_backbone["path_rank"].astype(int) == 0
    ]
    if not main.empty:
        middle = main.iloc[len(main) // 2]
        u, v = int(middle["source"]), int(middle["target"])
        arrow = FancyArrowPatch(
            (meta_xy[u, 0], meta_xy[u, 1]),
            (meta_xy[v, 0], meta_xy[v, 1]),
            arrowstyle="-|>",
            mutation_scale=11,
            color=EDGE,
            lw=0.8,
            zorder=15,
        )
        ax.add_patch(arrow)
    scatter_root_star(ax, meta_xy, display_root, root_pos, size=165)
    if coarse_labels is not None:
        ax.text(
            0.98,
            0.04,
            f"{len(np.unique(coarse_labels))} super-metacells",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=6.1,
            color=MUTED,
            bbox=dict(
                boxstyle="round,pad=0.18",
                facecolor="white",
                edgecolor="none",
                alpha=0.82,
            ),
        )
    add_scale_bar(ax, case.cell_xy)
    setup_spatial(ax, case.cell_xy)


def plot_pseudotime(
    ax,
    case: CaseData,
    root_pos: int,
    indices: np.ndarray,
) -> None:
    meta = case.cell_meta_index[indices]
    valid_mapping = meta >= 0
    pt = np.full(len(indices), np.nan)
    pt[valid_mapping] = case.pseudotime[root_pos][meta[valid_mapping]]
    ax.scatter(
        case.cell_xy[indices, 0],
        case.cell_xy[indices, 1],
        s=0.36,
        color=BACKGROUND,
        alpha=0.30,
        linewidth=0,
        rasterized=True,
    )
    valid = np.isfinite(pt)
    ax.scatter(
        case.cell_xy[indices[valid], 0],
        case.cell_xy[indices[valid], 1],
        s=0.58,
        c=pt[valid],
        cmap=PT_CMAP,
        vmin=0,
        vmax=1,
        alpha=0.78,
        linewidth=0,
        rasterized=True,
    )
    add_scale_bar(ax, case.cell_xy)
    setup_spatial(ax, case.cell_xy)


def compact_program(text: str, limit: int = 27) -> str:
    replacements = {
        "Myeloid / phagolysosome": "Myeloid/phagolysosome",
        "Angiogenesis / endothelial": "Angiogenic/endothelial",
        "Epithelial / tumor": "Epithelial/tumor",
        "Stromal / ECM": "Stromal/ECM",
        "Effector T / NK": "Effector T/NK",
    }
    value = replacements.get(text, text)
    return value if len(value) <= limit else value[: limit - 1] + "…"


def plot_latent_axis(
    ax,
    case: CaseData,
    row: pd.Series,
    oriented: np.ndarray,
    rho: float,
    early: str,
    late: str,
    display: str,
    coarse_labels: np.ndarray | None = None,
) -> None:
    pt = case.pseudotime[int(row["root_pos"])]
    weights = (
        np.asarray(case.meta.obs["n_cells"], dtype=float)
        if "n_cells" in case.meta.obs
        else np.ones(case.meta.n_obs)
    )
    if coarse_labels is not None:
        pt = aggregate_supernode_values(pt, coarse_labels, weights)
        oriented = aggregate_supernode_values(oriented, coarse_labels, weights)
        weights = aggregate_supernode_values(weights, coarse_labels, np.ones_like(weights))
    valid = np.isfinite(pt) & np.isfinite(oriented)
    sizes = 25 + 68 * np.sqrt(weights / max(np.nanmax(weights), 1))
    ax.scatter(
        pt[valid],
        oriented[valid],
        s=sizes[valid],
        c=pt[valid],
        cmap=PT_CMAP,
        vmin=0,
        vmax=1,
        alpha=0.80,
        edgecolor="white",
        linewidth=0.45,
        zorder=3,
    )
    bins = pd.qcut(pt[valid], q=min(8, max(4, valid.sum() // 6)), duplicates="drop")
    trend = pd.DataFrame({"pt": pt[valid], "axis": oriented[valid], "bin": bins}).groupby(
        "bin", observed=True
    )[["pt", "axis"]].median()
    ax.plot(
        trend["pt"],
        trend["axis"],
        color=INK,
        lw=2.0,
        marker="o",
        ms=3.5,
        markerfacecolor="#F7F5F2",
        zorder=5,
    )
    ax.axhline(0, color="#CFCAC5", lw=0.7, ls="--", zorder=0)
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_xlim(-0.04, 1.04)
    ax.set_xlabel("Pseudotime", fontsize=6.0, labelpad=2)
    ax.set_ylabel("Program score (z)", fontsize=6.0, labelpad=2)
    ax.text(
        0.14,
        0.97,
        f"Early: {compact_program(early, limit=23)}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        color="#587A94",
        fontsize=5.5,
        fontweight="bold",
    )
    ax.text(
        0.14,
        0.89,
        f"Late: {compact_program(late, limit=23)}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        color="#BE7358",
        fontsize=5.5,
        fontweight="bold",
    )
    ax.text(
        0.97,
        0.06,
        rf"Spearman $\rho$ = {rho:.2f}" + f"\nBH q = {float(row['q_value']):.2g}",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=5.8,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#F7F4F0", edgecolor="#D4CEC8"),
    )
    if coarse_labels is not None:
        ax.text(
            0.03,
            0.06,
            f"Display n={len(np.unique(coarse_labels))}; statistics n={case.meta.n_obs}",
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=4.8,
            color=MUTED,
        )


def cluster_program_short_label(program: str) -> str:
    replacements = {
        "Epithelial / tumor": "Epithelial",
        "Myeloid / phagolysosome": "Myeloid",
        "Stromal / ECM": "Stromal/ECM",
        "Effector T / NK": "T/NK",
        "Angiogenesis / endothelial": "Endothelial",
        "Antigen presentation": "Antigen-present.",
        "Hypoxia / glycolysis": "Hypoxia",
        "Proliferation": "Proliferation",
        "Interferon": "Interferon",
        "B cell": "B cell",
    }
    return replacements.get(program, program.replace(" / ", "/"))


def trajectory_state_clusters(
    case: CaseData,
    root_pos: int,
    n_clusters: int = 8,
) -> np.ndarray:
    """Unsupervised expression-state clusters subsequently mapped to the tree."""
    variable = np.nanstd(case.expression, axis=0) > 1e-7
    expression = zscore(case.expression[:, variable], axis=0)
    features = PCA(
        n_components=min(10, expression.shape[0] - 1, expression.shape[1]),
        random_state=7,
    ).fit_transform(expression)
    candidates = []
    for cluster_count in range(5, min(max(5, n_clusters), 8) + 1):
        proposed = AgglomerativeClustering(
            n_clusters=cluster_count,
            linkage="ward",
        ).fit_predict(features)
        sizes = np.bincount(proposed)
        score = float(silhouette_score(features, proposed))
        adjusted = score - 0.08 * np.sum(sizes < 3)
        candidates.append((adjusted, score, int(sizes.min()), proposed))
    supported = [item for item in candidates if item[2] >= 3]
    _, _, _, raw = max(
        supported if supported else candidates,
        key=lambda item: item[0],
    )
    raw = np.asarray(raw, dtype=int).copy()
    sizes = pd.Series(raw).value_counts()
    large_clusters = list(sizes.loc[sizes >= 3].index.astype(int))
    if not large_clusters:
        large_clusters = [int(sizes.index[0])]
    for small_cluster in sizes.loc[sizes < 3].index.astype(int):
        mask = raw == small_cluster
        small_centroid = np.nanmean(features[mask], axis=0)
        target = min(
            large_clusters,
            key=lambda cluster: float(
                np.linalg.norm(
                    small_centroid
                    - np.nanmean(features[raw == cluster], axis=0)
                )
            ),
        )
        raw[mask] = int(target)
    pt = case.pseudotime[root_pos]
    order = sorted(
        np.unique(raw),
        key=lambda cluster: (
            np.nanmedian(pt[(raw == cluster) & np.isfinite(pt)])
            if np.any((raw == cluster) & np.isfinite(pt))
            else np.inf
        ),
    )
    remap = {int(cluster): index for index, cluster in enumerate(order)}
    return np.asarray([remap[int(cluster)] for cluster in raw], dtype=int)


def cluster_embedding(
    case: CaseData,
    labels: np.ndarray,
) -> Tuple[np.ndarray, str, float]:
    """Choose a readable 2D expression/program projection for cluster display."""
    import make_paper_figures_revised as revised

    candidates: Dict[str, np.ndarray] = {}
    senior, senior_method = revised.get_embedding(case.meta)
    if senior is not None:
        candidates["Senior UMAP"] = np.asarray(senior, dtype=float)
    if "X_pca" in case.meta.obsm:
        candidates["PCA1/2"] = np.asarray(case.meta.obsm["X_pca"])[:, :2]

    nmf = [
        (key, np.asarray(vector, dtype=float))
        for key, vector in case.candidate_vectors.items()
        if key.startswith("nmf:")
    ]
    if len(nmf) >= 2:
        nmf.sort(key=lambda item: np.nanvar(item[1]), reverse=True)
        candidates["NMF program space"] = np.column_stack(
            [nmf[0][1], nmf[1][1]]
        )

    signatures = [
        (column, case.signature_scores[column].to_numpy(float))
        for column in case.signature_scores
    ]
    if len(signatures) >= 2:
        signatures.sort(key=lambda item: np.nanvar(item[1]), reverse=True)
        candidates["Signature space"] = np.column_stack(
            [signatures[0][1], signatures[1][1]]
        )

    scored = []
    for name, coordinates in candidates.items():
        valid = np.all(np.isfinite(coordinates), axis=1)
        if valid.sum() <= len(np.unique(labels[valid])):
            continue
        try:
            score = float(silhouette_score(coordinates[valid], labels[valid]))
        except ValueError:
            score = -1.0
        preference = 0.025 if name == "Senior UMAP" else 0.0
        scored.append((score + preference, score, name, coordinates))
    if not scored:
        coordinates = np.asarray(case.meta.obsm["X_pca"])[:, :2]
        return coordinates, "PCA1/2", np.nan
    _, raw_score, name, coordinates = max(scored, key=lambda item: item[0])
    if name == "Senior UMAP":
        name = f"Senior UMAP ({senior_method})"
    return coordinates, name, raw_score


def cluster_biological_summary(
    case: CaseData,
    root_pos: int,
    labels: np.ndarray,
    backbone: pd.DataFrame,
) -> pd.DataFrame:
    allowed_programs = [
        name
        for name in [
            "Epithelial / tumor",
            "Myeloid / phagolysosome",
            "Stromal / ECM",
            "Effector T / NK",
            "Interferon",
            "Angiogenesis / endothelial",
            "Proliferation",
            "Hypoxia / glycolysis",
            "Antigen presentation",
            "B cell",
        ]
        if name in case.signature_scores
    ]
    program_values = zscore(
        case.signature_scores[allowed_programs].to_numpy(float), axis=0
    )
    pt = case.pseudotime[root_pos]
    root_cluster = int(labels[int(case.root_indices[root_pos])])
    backbone_nodes = set(backbone["source"].astype(int)) | set(
        backbone["target"].astype(int)
    )
    backbone_clusters = {int(labels[node]) for node in backbone_nodes}
    cluster_edges = set()
    for row in backbone.itertuples(index=False):
        source = int(labels[int(row.source)])
        target = int(labels[int(row.target)])
        if source != target:
            cluster_edges.add(tuple(sorted((source, target))))
    neighbours: Dict[int, set] = {
        int(cluster): set() for cluster in np.unique(labels)
    }
    for source, target in cluster_edges:
        neighbours[source].add(target)
        neighbours[target].add(source)

    weights = (
        pd.to_numeric(case.meta.obs["n_cells"], errors="coerce")
        .fillna(1)
        .to_numpy(float)
        if "n_cells" in case.meta.obs
        else np.ones(case.meta.n_obs)
    )
    rows = []
    for cluster in sorted(np.unique(labels)):
        mask = labels == cluster
        others = ~mask
        means = np.nanmean(program_values[mask], axis=0)
        program_order = np.argsort(means)[::-1]
        top_program = allowed_programs[int(program_order[0])]
        second_program = (
            allowed_programs[int(program_order[1])]
            if len(program_order) > 1
            else ""
        )
        expression_effect = (
            np.nanmean(case.expression[mask], axis=0)
            - np.nanmean(case.expression[others], axis=0)
        )
        marker_order = np.argsort(expression_effect)[::-1]
        top_markers = [
            str(case.genes[index])
            for index in marker_order
            if np.isfinite(expression_effect[index])
        ][:5]
        finite_pt = mask & np.isfinite(pt)
        rows.append(
            {
                "dataset": case.name,
                "root_pos": root_pos,
                "cluster_id": f"C{int(cluster)}",
                "n_metacells": int(mask.sum()),
                "n_cells": int(np.sum(weights[mask])),
                "median_pseudotime": (
                    float(np.nanmedian(pt[finite_pt]))
                    if finite_pt.any()
                    else np.nan
                ),
                "is_root_cluster": bool(int(cluster) == root_cluster),
                "is_on_display_backbone": bool(int(cluster) in backbone_clusters),
                "connected_clusters": ";".join(
                    f"C{value}" for value in sorted(neighbours[int(cluster)])
                ),
                "top_program": top_program,
                "second_program": second_program,
                "top_program_enrichment_z": float(means[program_order[0]]),
                "top_marker_genes": ";".join(top_markers),
            }
        )
    return pd.DataFrame(rows)


def plot_cluster_interpretation(
    ax,
    case: CaseData,
    root_pos: int,
    backbone: pd.DataFrame,
) -> pd.DataFrame:
    labels = trajectory_state_clusters(case, root_pos, n_clusters=8)
    coordinates, method, silhouette = cluster_embedding(case, labels)
    summary = cluster_biological_summary(
        case, root_pos, labels, backbone
    )
    centroids = {
        int(cluster): np.nanmean(coordinates[labels == cluster], axis=0)
        for cluster in np.unique(labels)
    }
    pt_by_cluster = {
        int(cluster): float(
            np.nanmedian(
                case.pseudotime[root_pos][
                    (labels == cluster)
                    & np.isfinite(case.pseudotime[root_pos])
                ]
            )
        )
        for cluster in np.unique(labels)
    }
    cluster_edges = set()
    for row in backbone.itertuples(index=False):
        source = int(labels[int(row.source)])
        target = int(labels[int(row.target)])
        if source != target:
            cluster_edges.add(tuple(sorted((source, target))))
    for source, target in sorted(cluster_edges):
        if pt_by_cluster[source] > pt_by_cluster[target]:
            source, target = target, source
        arrow = FancyArrowPatch(
            centroids[source],
            centroids[target],
            arrowstyle="-|>",
            mutation_scale=7.5,
            color=EDGE,
            lw=1.05,
            alpha=0.70,
            zorder=2,
            shrinkA=7,
            shrinkB=7,
        )
        ax.add_patch(arrow)

    weights = (
        pd.to_numeric(case.meta.obs["n_cells"], errors="coerce")
        .fillna(1)
        .to_numpy(float)
        if "n_cells" in case.meta.obs
        else np.ones(case.meta.n_obs)
    )
    for cluster in sorted(np.unique(labels)):
        mask = labels == cluster
        color = CLUSTER_COLORS[int(cluster) % len(CLUSTER_COLORS)]
        on_backbone = bool(
            summary.loc[
                summary["cluster_id"] == f"C{int(cluster)}",
                "is_on_display_backbone",
            ].iloc[0]
        )
        ax.scatter(
            coordinates[mask, 0],
            coordinates[mask, 1],
            s=(17 if on_backbone else 11)
            + 20 * np.sqrt(weights[mask] / max(np.nanmax(weights), 1)),
            color=color,
            alpha=0.82 if on_backbone else 0.25,
            edgecolor="white",
            linewidth=0.35,
            zorder=3 if on_backbone else 1,
        )
        item = summary.loc[
            summary["cluster_id"] == f"C{int(cluster)}"
        ].iloc[0]
        if on_backbone:
            ax.annotate(
                f"C{int(cluster)}",
                xy=centroids[int(cluster)],
                ha="center",
                va="center",
                fontsize=6.0,
                fontweight="bold",
                color=INK,
                bbox=dict(
                    boxstyle="circle,pad=0.15",
                    facecolor="white",
                    edgecolor=color,
                    linewidth=0.75,
                    alpha=0.92,
                ),
                zorder=5,
            )

    root_node = int(case.root_indices[root_pos])
    ax.scatter(
        coordinates[root_node, 0],
        coordinates[root_node, 1],
        s=125,
        marker="*",
        color=root_color(root_pos),
        edgecolor=EDGE,
        linewidth=0.8,
        zorder=7,
    )
    on_path = summary.loc[
        summary["is_on_display_backbone"]
    ].sort_values("median_pseudotime")
    state_labels = [
        f"{item.cluster_id} {cluster_program_short_label(item.top_program)}"
        for item in on_path.itertuples(index=False)
    ]
    midpoint = min(3, len(state_labels))
    state_text = "  →  ".join(state_labels[:midpoint])
    if len(state_labels) > midpoint:
        state_text += "\n" + "  →  ".join(state_labels[midpoint:])
    ax.text(
        0.02,
        0.03,
        state_text,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=4.8,
        color=INK,
        bbox=dict(
            boxstyle="round,pad=0.22",
            facecolor="white",
            edgecolor="#D2CDC7",
            linewidth=0.5,
            alpha=0.92,
        ),
        zorder=8,
    )
    ax.text(
        0.98,
        0.97,
        f"Root: C{int(labels[root_node])}\n{method.split(' (')[0]}; silhouette={silhouette:.2f}",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=5.2,
        color=MUTED,
        bbox=dict(
            boxstyle="round,pad=0.18",
            facecolor="white",
            edgecolor="none",
            alpha=0.82,
        ),
    )
    ax.set_xlabel("Cluster embedding 1", fontsize=6.2)
    ax.set_ylabel("Cluster embedding 2", fontsize=6.2)
    ax.tick_params(labelsize=5.5)
    ax.grid(color=GRID, lw=0.45, alpha=0.72)
    ax.set_axisbelow(True)
    summary["embedding_method"] = method
    summary["embedding_silhouette"] = silhouette
    return summary


def plot_spatial_cluster_interpretation(
    ax,
    case: CaseData,
    root_pos: int,
    backbone: pd.DataFrame,
    indices: np.ndarray,
) -> pd.DataFrame:
    """Project expression-state clusters back to the complete spatial slice."""
    labels = trajectory_state_clusters(case, root_pos, n_clusters=8)
    summary = cluster_biological_summary(
        case, root_pos, labels, backbone
    )
    meta_xy = np.asarray(case.meta.obsm["spatial"])[:, :2]
    weights = (
        pd.to_numeric(case.meta.obs["n_cells"], errors="coerce")
        .fillna(1)
        .to_numpy(float)
        if "n_cells" in case.meta.obs
        else np.ones(case.meta.n_obs)
    )
    centroids = {
        int(cluster): np.average(
            meta_xy[labels == cluster],
            axis=0,
            weights=np.maximum(weights[labels == cluster], 1),
        )
        for cluster in np.unique(labels)
    }
    pt_by_cluster = {
        int(cluster): float(
            np.nanmedian(
                case.pseudotime[root_pos][
                    (labels == cluster)
                    & np.isfinite(case.pseudotime[root_pos])
                ]
            )
        )
        for cluster in np.unique(labels)
    }

    mapped = case.cell_meta_index[indices]
    valid = mapped >= 0
    ax.scatter(
        case.cell_xy[indices, 0],
        case.cell_xy[indices, 1],
        s=0.36,
        color=BACKGROUND,
        alpha=0.30,
        linewidth=0,
        rasterized=True,
        zorder=0,
    )
    legend_handles = []
    for cluster in sorted(np.unique(labels)):
        cells = indices[valid & (labels[mapped] == cluster)]
        color = CLUSTER_COLORS[int(cluster) % len(CLUSTER_COLORS)]
        ax.scatter(
            case.cell_xy[cells, 0],
            case.cell_xy[cells, 1],
            s=0.52,
            color=color,
            alpha=0.72,
            linewidth=0,
            rasterized=True,
            zorder=1,
        )
        item = summary.loc[
            summary["cluster_id"] == f"C{int(cluster)}"
        ].iloc[0]
        ax.annotate(
            f"C{int(cluster)}",
            xy=centroids[int(cluster)],
            ha="center",
            va="center",
            fontsize=5.8,
            fontweight="bold",
            color=INK,
            bbox=dict(
                boxstyle="circle,pad=0.14",
                facecolor="white",
                edgecolor=color,
                linewidth=0.75,
                alpha=0.92,
            ),
            zorder=5,
        )
        legend_handles.append(
            Line2D(
                [0],
                [0],
                marker="o",
                linestyle="none",
                markerfacecolor=color,
                markeredgecolor="none",
                markersize=3.5,
                label=(
                    f"C{int(cluster)} "
                    f"{cluster_program_short_label(item['top_program'])}"
                ),
            )
        )

    cluster_edges = set()
    for row in backbone.itertuples(index=False):
        source = int(labels[int(row.source)])
        target = int(labels[int(row.target)])
        if source != target:
            cluster_edges.add(tuple(sorted((source, target))))
    for source, target in sorted(cluster_edges):
        if pt_by_cluster[source] > pt_by_cluster[target]:
            source, target = target, source
        arrow = FancyArrowPatch(
            centroids[source],
            centroids[target],
            arrowstyle="-|>",
            mutation_scale=7.0,
            color=EDGE,
            lw=1.0,
            alpha=0.72,
            zorder=4,
            shrinkA=7,
            shrinkB=7,
        )
        ax.add_patch(arrow)

    root_node = int(case.root_indices[root_pos])
    ax.scatter(
        meta_xy[root_node, 0],
        meta_xy[root_node, 1],
        s=125,
        marker="*",
        color=root_color(root_pos),
        edgecolor=EDGE,
        linewidth=0.8,
        zorder=7,
    )
    add_scale_bar(ax, case.cell_xy)
    setup_spatial(ax, case.cell_xy)
    ax.legend(
        handles=legend_handles,
        loc="upper right",
        ncol=2,
        frameon=True,
        fontsize=4.6,
        title="Expression clusters (top program)",
        title_fontsize=5.0,
        borderpad=0.28,
        columnspacing=0.5,
        handletextpad=0.25,
    )
    ax.text(
        0.98,
        0.04,
        f"T{root_pos} root in C{int(labels[root_node])}",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=5.5,
        color=MUTED,
        bbox=dict(
            boxstyle="round,pad=0.18",
            facecolor="white",
            edgecolor="none",
            alpha=0.82,
        ),
    )
    summary["display_space"] = "cell-level spatial coordinates"
    summary["cluster_method"] = (
        "Ward clustering of metacell expression; k=5-8 selected by "
        "silhouette; clusters with <3 metacells merged to the nearest "
        "expression-state centroid"
    )
    return summary


def spatial_program_label(
    row: pd.Series,
    rho: float,
    early: str,
    late: str,
    display: str,
) -> str:
    axis_type = str(row["axis_type"])
    if axis_type == "Composite":
        return (
            f"{compact_program(early)} to {compact_program(late)}"
        )
    if axis_type == "Signature":
        program = compact_program(str(row["axis_name"]))
        return f"{program} program {'activation' if float(row['rho']) >= 0 else 'attenuation'}"
    if axis_type == "NMF":
        return compact_program(display)
    return compact_program(display)


def plot_spatial_program_projection(
    ax,
    case: CaseData,
    root_pos: int,
    backbone: pd.DataFrame,
    indices: np.ndarray,
    oriented: np.ndarray,
    label: str,
) -> None:
    """Map one selected biological latent dimension to the complete slice."""
    mapped = case.cell_meta_index[indices]
    valid = mapped >= 0
    values = np.full(len(indices), np.nan)
    values[valid] = oriented[mapped[valid]]
    ax.scatter(
        case.cell_xy[indices, 0],
        case.cell_xy[indices, 1],
        s=0.36,
        color=BACKGROUND,
        alpha=0.28,
        linewidth=0,
        rasterized=True,
        zorder=0,
    )
    finite = np.isfinite(values)
    ax.scatter(
        case.cell_xy[indices[finite], 0],
        case.cell_xy[indices[finite], 1],
        s=0.54,
        c=np.clip(values[finite], -2.0, 2.0),
        cmap=LATENT_CMAP,
        vmin=-2,
        vmax=2,
        alpha=0.76,
        linewidth=0,
        rasterized=True,
        zorder=1,
    )

    meta_xy = np.asarray(case.meta.obsm["spatial"])[:, :2]
    root_node = int(case.root_indices[root_pos])
    scatter_root_star(
        ax, meta_xy, root_node, root_pos, size=145
    )
    add_scale_bar(ax, case.cell_xy)
    setup_spatial(ax, case.cell_xy)
    ax.text(
        0.98,
        0.96,
        label,
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=6.0,
        fontweight="bold",
        color=INK,
        bbox=dict(
            boxstyle="round,pad=0.22",
            facecolor="white",
            edgecolor="none",
            alpha=0.84,
        ),
    )


def save_figure(fig, out_dir: Path, stem: str) -> None:
    fig.savefig(out_dir / f"{stem}.png", dpi=350, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def save_csv_resilient(frame: pd.DataFrame, path: Path) -> Path:
    try:
        frame.to_csv(path, index=False, encoding="utf-8-sig")
        return path
    except PermissionError:
        fallback = path.with_name(f"{path.stem}_latest{path.suffix}")
        frame.to_csv(fallback, index=False, encoding="utf-8-sig")
        print(f"[WARN] locked CSV; wrote {fallback.name}", flush=True)
        return fallback


def make_case_series(
    cases: Mapping[str, CaseData],
    selected: pd.DataFrame,
    out_dir: Path,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    set_style()
    selected = selected.reset_index(drop=True).copy()
    n_rows = len(selected)
    fig, axes = plt.subplots(
        n_rows,
        5,
        figsize=(17.0, 1.82 * n_rows + 1.25),
        gridspec_kw={"width_ratios": [1.0, 1.0, 1.0, 1.0, 1.20]},
    )
    if n_rows == 1:
        axes = axes[None, :]
    fig.suptitle(
        "Spatial NicheForest links root-conditioned trajectories to biological state clusters",
        fontsize=15.5,
        fontweight="bold",
        y=0.985,
    )
    column_titles = [
        "Spatial annotation",
        "Selected root basin (soft)",
        "Interpretable trajectory backbone",
        "Rank-scaled pseudotime",
        "Spatial expression-state clusters",
    ]
    letters = iter("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    score_rows = []
    summary_rows = []
    cluster_rows = []
    max_root = 0
    for row_index, row in selected.iterrows():
        case = cases[str(row["dataset"])]
        root_pos = int(row["root_pos"])
        max_root = max(max_root, max(case.root_indices))
        indices = sample_cells(case)
        backbone = simplified_backbone(case, root_pos)
        basin_nodes = int(
            np.sum(
                np.isfinite(case.pseudotime[root_pos])
                & (case.membership[:, root_pos] > 0.30)
            )
        )
        display_nodes = int(np.clip(round(1.5 * np.sqrt(max(basin_nodes, 1))), 10, 14))
        coarse_labels = graph_constrained_supernodes(
            case, root_pos, n_supernodes=display_nodes
        )
        oriented, rho, early, late, display = orient_selection(row, case)
        pretty = case.name.replace("xenium_", "Xenium ")
        fig.text(
            0.014,
            0.845 - row_index * (0.805 / max(n_rows - 0.05, 1)),
            pretty,
            rotation=90,
            va="center",
            ha="center",
            fontsize=10.8,
            fontweight="bold",
            color=INK,
        )

        plot_annotation(axes[row_index, 0], case, indices)
        plot_basins(axes[row_index, 1], case, root_pos, indices)
        plot_backbone(
            axes[row_index, 2],
            case,
            root_pos,
            backbone,
            indices,
            coarse_labels=coarse_labels,
        )
        plot_pseudotime(axes[row_index, 3], case, root_pos, indices)
        cluster_summary = plot_spatial_cluster_interpretation(
            axes[row_index, 4],
            case,
            root_pos,
            backbone,
            indices,
        )
        cluster_rows.extend(cluster_summary.to_dict(orient="records"))

        for col in range(5):
            plot_panel_label(axes[row_index, col], next(letters))
            if row_index == 0:
                axes[row_index, col].set_title(
                    column_titles[col], fontsize=9.5, fontweight="bold", pad=7
                )

        finite = np.isfinite(case.pseudotime[root_pos]) & np.isfinite(oriented)
        for node in np.where(finite)[0]:
            score_rows.append(
                {
                    "dataset": case.name,
                    "root_pos": root_pos,
                    "metacell": str(case.meta.obs_names[node]),
                    "pseudotime": float(case.pseudotime[root_pos][node]),
                    "latent_axis_score_z": float(oriented[node]),
                    "axis_name": display,
                }
            )
        summary_rows.append(
            {
                **row.to_dict(),
                "oriented_rho": rho,
                "oriented_early_program": early,
                "oriented_late_program": late,
                "oriented_axis_label": display,
                "backbone_edges_shown": int(len(backbone)),
                "full_root_edges": int(
                    (
                        pd.to_numeric(case.edges["root_pos"], errors="coerce")
                        == root_pos
                    ).sum()
                ),
                "mapped_cell_fraction": float(np.mean(case.cell_meta_index >= 0)),
            }
        )

    annotation_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=color,
            markeredgecolor="none",
            markersize=5,
            label=label,
        )
        for label, color in ANNOTATION_COLORS.items()
    ]
    root_handles = [
        Line2D(
            [0],
            [0],
            marker="*",
            color="none",
            markerfacecolor=root_color(root),
            markeredgecolor=EDGE,
            markersize=8,
            label=f"T{root}",
        )
        for root in range(max_root + 1)
    ]
    fig.legend(
        handles=annotation_handles,
        loc="lower left",
        bbox_to_anchor=(0.052, 0.006),
        ncol=4,
        frameon=False,
        fontsize=6.4,
        title="Cell state",
        title_fontsize=6.8,
    )
    fig.legend(
        handles=root_handles,
        loc="lower center",
        bbox_to_anchor=(0.60, 0.010),
        ncol=max_root + 1,
        frameon=False,
        fontsize=6.6,
        title="Root basin",
        title_fontsize=6.8,
    )
    cax = fig.add_axes([0.79, 0.018, 0.16, 0.014])
    mpl.colorbar.ColorbarBase(cax, cmap=PT_CMAP, norm=Normalize(0, 1), orientation="horizontal")
    cax.set_title("Rank-scaled pseudotime (early to late)", fontsize=6.4, pad=2)
    cax.tick_params(labelsize=5.8)
    fig.text(
        0.052,
        0.074,
        "Spatial maps retain cell-level resolution. Tree panels use graph-constrained display states; the final column "
        "clusters all metacells by expression, projects the labels back to mapped cells, and overlays root-conditioned "
        "cluster connections. The legend gives each cluster's strongest measured gene program; labels describe state "
        "enrichment, not lineage conversion.",
        fontsize=6.3,
        color=MUTED,
    )
    fig.subplots_adjust(
        left=0.047,
        right=0.99,
        top=0.925,
        bottom=0.13,
        wspace=0.12,
        hspace=0.17,
    )
    fig.savefig(
        out_dir / "Fig5_spatial_cluster_case_series.png",
        dpi=350,
        bbox_inches="tight",
        facecolor="white",
    )
    fig.savefig(
        out_dir / "FigS_spatial_cluster_case_series.png",
        dpi=350,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig)
    return (
        pd.DataFrame(summary_rows),
        pd.DataFrame(score_rows),
        pd.DataFrame(cluster_rows),
    )


def make_program_projection_case_series(
    cases: Mapping[str, CaseData],
    selected: pd.DataFrame,
    out_dir: Path,
) -> None:
    """Alternative main figure: one biological latent dimension per spatial slice."""
    set_style()
    selected = selected.reset_index(drop=True).copy()
    n_rows = len(selected)
    fig, axes = plt.subplots(
        n_rows,
        5,
        figsize=(17.0, 1.82 * n_rows + 1.25),
        gridspec_kw={"width_ratios": [1.0, 1.0, 1.0, 1.0, 1.20]},
    )
    if n_rows == 1:
        axes = axes[None, :]
    fig.suptitle(
        "Spatial NicheForest trajectories align with interpretable biological-program gradients",
        fontsize=15.5,
        fontweight="bold",
        y=0.985,
    )
    column_titles = [
        "Spatial annotation",
        "Selected root basin (soft)",
        "Interpretable trajectory backbone",
        "Rank-scaled pseudotime",
        "Spatial biological-program projection",
    ]
    letters = iter("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    max_root = 0
    for row_index, row in selected.iterrows():
        case = cases[str(row["dataset"])]
        root_pos = int(row["root_pos"])
        max_root = max(max_root, max(case.root_indices))
        indices = sample_cells(case)
        backbone = simplified_backbone(case, root_pos)
        basin_nodes = int(
            np.sum(
                np.isfinite(case.pseudotime[root_pos])
                & (case.membership[:, root_pos] > 0.30)
            )
        )
        display_nodes = int(
            np.clip(round(1.5 * np.sqrt(max(basin_nodes, 1))), 10, 14)
        )
        coarse_labels = graph_constrained_supernodes(
            case, root_pos, n_supernodes=display_nodes
        )
        oriented, rho, early, late, display = orient_selection(
            row, case
        )
        label = spatial_program_label(
            row, rho, early, late, display
        )
        pretty = case.name.replace("xenium_", "Xenium ")
        fig.text(
            0.014,
            0.845 - row_index * (0.805 / max(n_rows - 0.05, 1)),
            pretty,
            rotation=90,
            va="center",
            ha="center",
            fontsize=10.8,
            fontweight="bold",
            color=INK,
        )
        plot_annotation(axes[row_index, 0], case, indices)
        plot_basins(axes[row_index, 1], case, root_pos, indices)
        plot_backbone(
            axes[row_index, 2],
            case,
            root_pos,
            backbone,
            indices,
            coarse_labels=coarse_labels,
        )
        plot_pseudotime(
            axes[row_index, 3], case, root_pos, indices
        )
        plot_spatial_program_projection(
            axes[row_index, 4],
            case,
            root_pos,
            backbone,
            indices,
            oriented,
            label,
        )
        for column in range(5):
            plot_panel_label(
                axes[row_index, column], next(letters)
            )
            if row_index == 0:
                axes[row_index, column].set_title(
                    column_titles[column],
                    fontsize=9.5,
                    fontweight="bold",
                    pad=7,
                )

    annotation_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=color,
            markeredgecolor="none",
            markersize=5,
            label=label,
        )
        for label, color in ANNOTATION_COLORS.items()
    ]
    root_handles = [
        Line2D(
            [0],
            [0],
            marker="*",
            color="none",
            markerfacecolor=root_color(root),
            markeredgecolor=EDGE,
            markersize=8,
            label=f"T{root}",
        )
        for root in range(max_root + 1)
    ]
    fig.legend(
        handles=annotation_handles,
        loc="lower left",
        bbox_to_anchor=(0.052, 0.006),
        ncol=4,
        frameon=False,
        fontsize=6.4,
        title="Cell state",
        title_fontsize=6.8,
    )
    fig.legend(
        handles=root_handles,
        loc="lower center",
        bbox_to_anchor=(0.58, 0.010),
        ncol=max_root + 1,
        frameon=False,
        fontsize=6.6,
        title="Root basin",
        title_fontsize=6.8,
    )
    pseudotime_axis = fig.add_axes([0.70, 0.018, 0.11, 0.014])
    mpl.colorbar.ColorbarBase(
        pseudotime_axis,
        cmap=PT_CMAP,
        norm=Normalize(0, 1),
        orientation="horizontal",
    )
    pseudotime_axis.set_title(
        "Pseudotime (early to late)", fontsize=6.2, pad=2
    )
    pseudotime_axis.tick_params(labelsize=5.6)
    program_axis = fig.add_axes([0.84, 0.018, 0.11, 0.014])
    mpl.colorbar.ColorbarBase(
        program_axis,
        cmap=LATENT_CMAP,
        norm=Normalize(-2, 2),
        orientation="horizontal",
    )
    program_axis.set_title(
        "Biological program score (low to high)",
        fontsize=6.2,
        pad=2,
    )
    program_axis.tick_params(labelsize=5.6)
    fig.text(
        0.052,
        0.074,
        "The last column projects one gene-resolved NMF, signature or composite program onto every mapped cell. "
        "It is a spatial view of the selected biological latent dimension, shown without correlation lines or "
        "significance labels; complete screening statistics remain in the supplementary tables.",
        fontsize=6.3,
        color=MUTED,
    )
    fig.subplots_adjust(
        left=0.047,
        right=0.99,
        top=0.925,
        bottom=0.13,
        wspace=0.12,
        hspace=0.17,
    )
    fig.savefig(
        out_dir / "Fig5_spatial_program_projection_case_series.png",
        dpi=350,
        bbox_inches="tight",
        facecolor="white",
    )
    fig.savefig(
        out_dir / "Fig5_spatial_latent_case_series.png",
        dpi=350,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig)


def make_screening_figure(
    screen: pd.DataFrame,
    selected_all: pd.DataFrame,
    out_dir: Path,
) -> pd.DataFrame:
    set_style()
    type_order = ["Geometry", "PCA", "NMF", "Signature", "Composite"]
    datasets = sorted(screen["dataset"].unique())
    best_rows = []
    for dataset in datasets:
        for axis_type in type_order:
            group = screen.loc[
                (screen["dataset"] == dataset) & (screen["axis_type"] == axis_type)
            ]
            if group.empty:
                continue
            best_rows.append(group.loc[group["rho"].abs().idxmax()])
    best = pd.DataFrame(best_rows)
    matrix = best.pivot(index="dataset", columns="axis_type", values="rho").reindex(
        index=datasets, columns=type_order
    )

    fig, axes = plt.subplots(
        1, 2, figsize=(10.8, 3.8), gridspec_kw={"width_ratios": [1.15, 1.0]}
    )
    fig.suptitle(
        "Multi-space screening of trajectory-associated latent dimensions",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    ax = axes[0]
    image = ax.imshow(matrix.to_numpy(float), cmap=LATENT_CMAP, vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(type_order)))
    ax.set_xticklabels(type_order)
    ax.set_yticks(range(len(datasets)))
    ax.set_yticklabels([x.replace("xenium_", "Xenium ") for x in datasets])
    for row in range(len(datasets)):
        for col in range(len(type_order)):
            value = matrix.iloc[row, col]
            if np.isfinite(value):
                ax.text(col, row, f"{value:.2f}", ha="center", va="center", fontsize=7.2)
    cbar = fig.colorbar(image, ax=ax, fraction=0.035, pad=0.025)
    cbar.set_label("Best signed Spearman ρ")
    ax.set_title("A  Best dimension within each latent space", fontweight="bold", loc="left")

    ax = axes[1]
    ordered = selected_all.sort_values("rho", key=lambda s: s.abs(), ascending=True)
    y = np.arange(len(ordered))
    colors = [
        root_color(int(root)) for root in ordered["root_pos"].astype(int).to_numpy()
    ]
    ax.hlines(y, 0, ordered["rho"].abs(), color=colors, lw=2.1)
    ax.scatter(ordered["rho"].abs(), y, s=55, color=colors, edgecolor="white", linewidth=0.7)
    ax.set_yticks(y)
    ax.set_yticklabels(
        [
            f"{dataset.replace('xenium_', 'Xenium ')} T{root}"
            for dataset, root in zip(ordered["dataset"], ordered["root_pos"])
        ]
    )
    ax.set_xlim(0, 1.02)
    ax.set_xlabel("|Spearman ρ|")
    ax.grid(axis="x", color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    for ypos, (_, row) in enumerate(ordered.iterrows()):
        ax.text(
            min(abs(float(row["rho"])) + 0.025, 0.82),
            ypos,
            f"{row['axis_name']}  q={float(row['q_value']):.2g}",
            va="center",
            fontsize=6.6,
        )
    ax.set_title("B  Selected interpretable axis per dataset", fontweight="bold", loc="left")
    fig.text(
        0.055,
        0.018,
        "Existing embedding dimensions are screened as geometric controls; biological interpretation is assigned only "
        "to gene-resolved PCA/NMF/signature spaces. FDR is controlled across the full screen.",
        fontsize=6.8,
        color=MUTED,
    )
    fig.subplots_adjust(left=0.12, right=0.985, top=0.84, bottom=0.17, wspace=0.42)
    save_figure(fig, out_dir, "FigS_latent_space_screening")
    return best


def update_manifest(out_dir: Path, selected: pd.DataFrame) -> None:
    path = out_dir / "figure_manifest_compact.csv"
    if path.exists():
        manifest = pd.read_csv(path)
    else:
        manifest = pd.DataFrame(
            columns=["figure_name", "dataset", "panels", "change", "main_or_supplement"]
        )
    manifest = manifest.loc[
        ~manifest["figure_name"].isin(
            ["Fig5_spatial_latent_case_series", "FigS_latent_space_screening"]
        )
    ]
    datasets = "; ".join(selected["dataset"].astype(str))
    additions = pd.DataFrame(
        [
            {
                "figure_name": "Fig5_spatial_latent_case_series",
                "dataset": datasets,
                "panels": "Three complete spatial cases: cell states, soft root basin, trajectory, pseudotime and root-connected biological state clusters",
                "change": "Replaces correlation-line latent panels with unsupervised expression-state clusters, root-to-cluster edges, measured signature labels and exported cluster markers.",
                "main_or_supplement": "main",
            },
            {
                "figure_name": "FigS_latent_space_screening",
                "dataset": "xenium_breast; xenium_lung; xenium_melanoma; xenium_pancreatic",
                "panels": "Best pseudotime association in geometric, PCA, NMF, signature and composite spaces; selected axes",
                "change": "Documents multi-dimensional screening and BH-FDR-controlled selection.",
                "main_or_supplement": "supplementary",
            },
        ]
    )
    pd.concat([manifest, additions], ignore_index=True).to_csv(
        path, index=False, encoding="utf-8-sig"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", default=".")
    parser.add_argument(
        "--out-dir",
        default="outputs/paper_figures/publication_submission_compact",
    )
    parser.add_argument("--n-cases", type=int, default=3)
    args = parser.parse_args()
    root = Path(args.project_root).resolve()
    out_dir = (root / args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    datasets = [
        "xenium_breast",
        "xenium_lung",
        "xenium_melanoma",
        "xenium_pancreatic",
    ]
    cases: Dict[str, CaseData] = {}
    for name in datasets:
        print(f"[LOAD] {name}", flush=True)
        cases[name] = load_case(root, name)
        print(
            f"[OK] {name}: cells={len(cases[name].cell_xy):,}, genes={len(cases[name].genes)}, "
            f"signatures={len(cases[name].signature_scores.columns)}, roots={len(cases[name].pseudotime)}",
            flush=True,
        )

    screen = screen_cases(cases)
    screen.to_csv(out_dir / "latent_axis_screening.csv", index=False, encoding="utf-8-sig")
    selected_all = select_cases(screen, n_cases=len(datasets))
    preferred = ["xenium_breast", "xenium_lung", "xenium_pancreatic"]
    selected_parts = [
        selected_all.loc[selected_all["dataset"] == name].head(1)
        for name in preferred[: max(2, min(args.n_cases, 3))]
    ]
    selected = pd.concat(selected_parts, ignore_index=True)
    selected_summary, metacell_scores, cluster_summary = make_case_series(
        cases, selected, out_dir
    )
    make_program_projection_case_series(cases, selected, out_dir)
    best_by_space = make_screening_figure(screen, selected_all, out_dir)

    save_csv_resilient(
        selected_summary, out_dir / "latent_axis_selected_cases.csv"
    )
    save_csv_resilient(
        metacell_scores, out_dir / "latent_axis_metacell_scores.csv"
    )
    save_csv_resilient(
        cluster_summary, out_dir / "trajectory_cluster_enrichment.csv"
    )
    save_csv_resilient(
        best_by_space, out_dir / "latent_axis_best_by_space.csv"
    )
    update_manifest(out_dir, selected)
    report = {
        "datasets_screened": datasets,
        "latent_spaces": ["existing embedding dimensions 1-5", "PC1-10", "NMF1-6", "TME signatures", "pre-specified signature contrasts"],
        "multiple_testing": "Benjamini-Hochberg FDR across the complete dataset-root-axis screen",
        "selection_rule": "Highest supported interpretable score with type, basin-size and root-count terms; geometric coordinates cannot be selected as biological evidence",
        "selected_cases": selected_summary[
            [
                "dataset",
                "root_pos",
                "oriented_axis_label",
                "oriented_rho",
                "q_value",
                "backbone_edges_shown",
                "full_root_edges",
            ]
        ].to_dict(orient="records"),
        "tree_display": "Longest root-to-terminal path plus at most two non-redundant branches, adaptively aggregated to 10-14 display nodes; full tree remains in source outputs",
        "cluster_interpretation": "Five-to-eight unsupervised expression-state metacell clusters selected by silhouette, with clusters smaller than three metacells merged into the nearest expression centroid; the backbone is mapped after clustering and cluster labels use measured signature enrichment plus exported marker genes.",
    }
    (out_dir / "spatial_latent_case_series_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[DONE] {out_dir}", flush=True)


if __name__ == "__main__":
    main()
