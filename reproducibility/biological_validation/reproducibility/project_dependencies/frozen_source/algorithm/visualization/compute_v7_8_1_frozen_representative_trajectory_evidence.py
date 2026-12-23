#!/usr/bin/env python3
"""Compute node-resolved biology for the 20 frozen v7.8.1 A0 representatives.

The frozen topology, exact anchors, component membership, and direction output
are treated as read-only.  Expression is re-aggregated from the portable raw
h5ad files using the same source/normalisation rule as the frozen component
interpretation pipeline:

* use ``log_normalized`` when that layer exists;
* otherwise library-size normalise to 10,000 and apply log1p;
* aggregate transformed cell expression by the exact cell-to-metacell map.

The resulting phases are descriptive orientation strata:

* anchor_proximal: exact anchors plus the lowest positive pseudotime tertile;
* intermediate: the middle positive pseudotime tertile;
* distal: the highest positive pseudotime tertile.

They are not experimental time and do not modify the frozen method.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Iterable

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse, stats


DATASETS = [
    "GSE",
    "GSE193460",
    "GSE245582",
    "xenium_breast",
    "xenium_lung",
    "xenium_melanoma",
    "xenium_pancreatic",
]


PROGRAMS: dict[str, tuple[str, list[str]]] = {
    "cell_cycle": ("细胞周期/增殖", ["MKI67", "TOP2A", "PCNA", "UBE2C", "CCNB1", "CCNB2", "CDK1", "CENPF", "TYMS", "STMN1", "MCM2", "MCM5"]),
    "hypoxia_glycolysis": ("缺氧/糖酵解", ["HIF1A", "CA9", "VEGFA", "LDHA", "SLC2A1", "ENO1", "PGK1", "ALDOA", "BNIP3", "NDRG1"]),
    "interferon": ("干扰素应答", ["STAT1", "IRF1", "ISG15", "IFI6", "IFIT1", "IFIT2", "IFIT3", "MX1", "OAS1", "OAS2", "CXCL10", "IFITM3"]),
    "antigen_presentation": ("抗原加工与呈递", ["HLA-DRA", "HLA-DRB1", "HLA-DPA1", "HLA-DPB1", "B2M", "TAP1", "TAP2", "CD74", "CIITA", "H2-AA"]),
    "stress_damage": ("应激/损伤反应", ["HSPA1A", "HSPA1B", "HSP90AA1", "DNAJB1", "FOS", "JUN", "ATF3", "DDIT3", "HMOX1", "SQSTM1", "GADD45A", "CDKN1A"]),
    "apoptosis": ("凋亡程序", ["BAX", "BAK1", "CASP3", "CASP8", "FAS", "PMAIP1", "BBC3", "TP53", "GADD45A", "CDKN1A"]),
    "epithelial": ("上皮身份", ["EPCAM", "KRT8", "KRT18", "KRT19", "KRT7", "MUC1", "CDH1", "TACSTD2", "CLDN3", "CLDN4"]),
    "emt_mesenchymal": ("EMT/间质样程序", ["VIM", "SNAI1", "SNAI2", "ZEB1", "ZEB2", "TWIST1", "FN1", "COL1A1", "ITGA5", "CDH2"]),
    "luminal_epithelial": ("腔面样上皮", ["FOXA1", "GATA3", "MLPH", "AGR2", "AGR3", "KRT8", "KRT18", "KRT19", "MUC1", "EPCAM"]),
    "basal_epithelial": ("基底样上皮", ["KRT5", "KRT14", "KRT17", "TP63", "KRT15", "KRT6A", "KRT6B", "ITGA6"]),
    "lung_at1": ("肺泡I型样程序", ["AGER", "PDPN", "CAV1", "CAV2", "EMP2", "HOPX", "AQP5"]),
    "lung_at2": ("肺泡II型样程序", ["SFTPC", "SFTPB", "SFTPA1", "SFTPA2", "ABCA3", "NAPSA", "LAMP3"]),
    "lung_club_secretory": ("Club/分泌样程序", ["SCGB1A1", "SCGB3A1", "SCGB3A2", "CYP2F1", "KRT19", "MUC1"]),
    "lung_ciliated": ("纤毛样程序", ["FOXJ1", "PIFO", "CAPS", "TPPP3", "RSPH1", "DNAH5", "TUBB4B", "CCDC153"]),
    "pancreatic_ductal": ("胰腺导管样上皮", ["KRT7", "KRT8", "KRT18", "KRT19", "EPCAM", "MUC1", "CFTR", "DSP", "KRT17", "SPP1"]),
    "complement_chemokine": ("补体/趋化炎症", ["CFB", "C3", "C1R", "C1S", "CXCL6", "CXCL8", "CXCL10", "IL6", "ICAM1", "NFKBIA", "FSTL3"]),
    "melanocytic_identity": ("黑色素谱系身份", ["MITF", "DCT", "TYR", "TYRP1", "PMEL", "MLANA", "SOX10", "S100B"]),
    "t_cell_core": ("T细胞身份", ["CD3D", "CD3E", "CD2", "TRAC", "TRBC1", "TRBC2", "PTPRC"]),
    "t_memory": ("记忆/初始T细胞", ["IL7R", "CCR7", "TCF7", "LTB", "SELL", "LEF1", "MALAT1"]),
    "t_cytotoxic": ("细胞毒效应", ["CD8A", "NKG7", "GNLY", "GZMB", "GZMA", "GZMK", "PRF1", "CCL5", "IFNG", "CTSW"]),
    "t_exhaustion": ("检查点/功能障碍相关", ["PDCD1", "CTLA4", "LAG3", "HAVCR2", "TIGIT", "TOX", "ENTPD1", "CXCL13", "LAYN", "BATF"]),
    "myeloid_inflammation": ("髓系炎症", ["LYZ", "S100A8", "S100A9", "IL1B", "FCN1", "CTSS", "TYMP", "CXCL8", "NLRP3", "TLR2"]),
    "macrophage_lipid_phagocytosis": ("巨噬细胞吞噬/脂质处理", ["C1QA", "C1QB", "C1QC", "APOE", "LPL", "CTSD", "CD68", "FCGR3A", "MSR1", "MARCO", "FCER1G", "CSF1R", "AIF1"]),
    "fibroblast_ecm": ("成纤维细胞/ECM", ["COL1A1", "COL1A2", "COL3A1", "DCN", "LUM", "COL6A1", "COL6A2", "COL6A3", "FAP", "PDGFRA", "MMP2", "POSTN", "FN1"]),
    "contractile_perivascular": ("周血管/收缩程序", ["ACTA2", "TAGLN", "MYL9", "TPM2", "CALD1", "MYH11", "PDGFRB", "MCAM", "RGS5", "CSPG4"]),
    "endothelial": ("血管内皮身份", ["PECAM1", "VWF", "KDR", "EMCN", "ESAM", "ENG", "PLVAP", "RGCC", "ACKR1", "FLT1", "CLDN5"]),
    "capillary_endothelial": ("毛细血管内皮特化", ["EPAS1", "RAMP2", "CD36", "CA4", "CAR4", "RGCC", "EMCN", "PLVAP", "KDR", "PECAM1", "VWF"]),
}

BLACKLIST_PREFIXES = ("MT-", "RPL", "RPS", "MTRNR")
BLACKLIST_EXACT = {"MALAT1", "XIST", "NEAT1"}
METADATA_COLUMNS = [
    "cell_type",
    "perturbation",
    "sample",
    "model",
    "timepoint",
    "slice",
    "batch",
    "phenotypes",
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def transformed_chunk(adata, start: int, stop: int, source: str, counts_transform: bool):
    matrix = adata[start:stop, :].layers[source] if source != "X" else adata[start:stop, :].X
    if sparse.issparse(matrix):
        matrix = matrix.tocsr().astype(np.float64)
        if counts_transform:
            totals = np.asarray(matrix.sum(axis=1)).ravel()
            matrix = matrix.multiply((10000.0 / np.maximum(totals, 1.0))[:, None]).tocsr()
            matrix.data = np.log1p(matrix.data)
        return matrix
    matrix = np.asarray(matrix, dtype=np.float64)
    if counts_transform:
        totals = matrix.sum(axis=1)
        matrix = np.log1p(matrix * (10000.0 / np.maximum(totals, 1.0))[:, None])
    return matrix


def aggregate_by_node(adata, node_codes: np.ndarray, source: str, counts_transform: bool, chunk_size: int):
    n_nodes, n_genes = int(node_codes.max()) + 1, adata.n_vars
    sums = np.zeros((n_nodes, n_genes), dtype=np.float64)
    detected = np.zeros_like(sums)
    counts = np.bincount(node_codes, minlength=n_nodes).astype(np.int64)
    for start in range(0, adata.n_obs, chunk_size):
        stop = min(start + chunk_size, adata.n_obs)
        matrix = transformed_chunk(adata, start, stop, source, counts_transform)
        codes = node_codes[start:stop]
        if sparse.issparse(matrix):
            group = sparse.csr_matrix(
                (np.ones(stop - start), (codes, np.arange(stop - start))),
                shape=(n_nodes, stop - start),
            )
            sums += (group @ matrix).toarray()
            binary = matrix.copy()
            binary.data = np.ones_like(binary.data)
            detected += (group @ binary).toarray()
        else:
            np.add.at(sums, codes, matrix)
            np.add.at(detected, codes, matrix > 0)
    means = sums / np.maximum(counts[:, None], 1)
    detection = detected / np.maximum(counts[:, None], 1)
    return counts, means, detection


def weighted_mean(values: np.ndarray, weights: np.ndarray) -> float:
    mask = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if not mask.any():
        return np.nan
    return float(np.average(values[mask], weights=weights[mask]))


def weighted_corr(x: np.ndarray, y: np.ndarray, weights: np.ndarray) -> float:
    mask = np.isfinite(x) & np.isfinite(y) & np.isfinite(weights) & (weights > 0)
    if mask.sum() < 4:
        return np.nan
    x, y, weights = x[mask], y[mask], weights[mask]
    mx, my = np.average(x, weights=weights), np.average(y, weights=weights)
    vx = np.average((x - mx) ** 2, weights=weights)
    vy = np.average((y - my) ** 2, weights=weights)
    if vx <= 1e-12 or vy <= 1e-12:
        return np.nan
    cov = np.average((x - mx) * (y - my), weights=weights)
    return float(cov / np.sqrt(vx * vy))


def zscore_columns(matrix: np.ndarray) -> np.ndarray:
    mean = np.nanmean(matrix, axis=0)
    sd = np.nanstd(matrix, axis=0)
    sd[sd <= 1e-8] = 1.0
    out = (matrix - mean) / sd
    out[~np.isfinite(out)] = 0.0
    return out


def assign_phases(pt: np.ndarray, is_anchor: np.ndarray) -> tuple[np.ndarray, dict[str, float | None]]:
    pt = np.asarray(pt, float)
    is_anchor = np.asarray(is_anchor, bool)
    phases = np.full(len(pt), "unoriented", dtype=object)
    positive = pt[np.isfinite(pt) & (pt > 1e-12)]
    if len(np.unique(np.round(positive, 10))) < 2:
        phases[is_anchor | (np.isfinite(pt) & (pt <= 1e-12))] = "anchor_proximal"
        phases[np.isfinite(pt) & (pt > 1e-12)] = "distal"
        return phases, {"positive_q1": None, "positive_q2": None}
    q1, q2 = np.quantile(positive, [1 / 3, 2 / 3])
    phases[is_anchor | (np.isfinite(pt) & (pt <= q1))] = "anchor_proximal"
    phases[np.isfinite(pt) & (pt > q1) & (pt <= q2)] = "intermediate"
    phases[np.isfinite(pt) & (pt > q2)] = "distal"
    return phases, {"positive_q1": float(q1), "positive_q2": float(q2)}


def good_gene(gene: str) -> bool:
    g = str(gene).upper().strip()
    return bool(g) and len(g) > 1 and not g.startswith(BLACKLIST_PREFIXES) and g not in BLACKLIST_EXACT


def top_join(items: Iterable[str], n: int = 8) -> str:
    return "|".join(list(items)[:n])


def phase_composition(values: pd.Series, weights: np.ndarray) -> str:
    frame = pd.DataFrame({"value": values.fillna("missing").astype(str), "weight": weights})
    totals = frame.groupby("value", sort=False)["weight"].sum().sort_values(ascending=False)
    if totals.sum() <= 0:
        return ""
    return "|".join(f"{k}:{v / totals.sum():.3f}" for k, v in totals.head(5).items())


def component_edges(direction_root: Path, dataset: str, root: str, component_id: str) -> pd.DataFrame:
    path = direction_root / dataset / "DIRECTED_COMPONENT_MST_EDGES.csv"
    edges = pd.read_csv(path)
    return edges[
        (edges["root_cluster"].astype(str) == str(root))
        & (edges["component_id"].astype(str) == str(component_id))
    ].copy()


def analyse_component(
    rep: pd.Series,
    nodes: pd.DataFrame,
    direction_summary: pd.DataFrame,
    edges: pd.DataFrame,
    domains: pd.DataFrame,
    expression: np.ndarray,
    detection: np.ndarray,
    counts: np.ndarray,
    genes: list[str],
) -> tuple[dict, list[dict], list[dict], list[dict]]:
    dataset = str(rep["dataset"])
    root = str(rep["root_cluster"])
    component_id = str(rep["component_id"])
    node_ids = nodes["node_id"].astype(int).to_numpy()
    node_names = nodes["node_name"].astype(str).to_numpy()
    pt = pd.to_numeric(nodes["constrained_pseudotime"], errors="coerce").to_numpy(float)
    is_anchor = nodes["is_exact_anchor"].astype(str).str.lower().eq("true").to_numpy()
    phases, cutoffs = assign_phases(pt, is_anchor)
    node_weights = counts[node_ids].astype(float)
    expr = expression[node_ids, :]
    det = detection[node_ids, :]
    dataset_z = zscore_columns(expression)
    expr_z = dataset_z[node_ids, :]

    gene_upper = {}
    for i, gene in enumerate(genes):
        gene_upper.setdefault(str(gene).upper(), i)

    program_rows: list[dict] = []
    program_node_scores: dict[str, np.ndarray] = {}
    for code, (label, marker_genes) in PROGRAMS.items():
        idx = [gene_upper[g.upper()] for g in marker_genes if g.upper() in gene_upper]
        if idx:
            scores = np.nanmean(expr_z[:, idx], axis=1)
            coverage = "|".join(str(genes[i]) for i in idx)
        else:
            scores = np.full(len(node_ids), np.nan)
            coverage = ""
        program_node_scores[code] = scores
        phase_means = {
            phase: weighted_mean(scores[phases == phase], node_weights[phases == phase])
            for phase in ["anchor_proximal", "intermediate", "distal"]
        }
        corr = weighted_corr(pt, scores, node_weights)
        delta = (
            phase_means["distal"] - phase_means["anchor_proximal"]
            if np.isfinite(phase_means["distal"]) and np.isfinite(phase_means["anchor_proximal"])
            else np.nan
        )
        program_rows.append(
            {
                "dataset": dataset,
                "root_cluster": root,
                "component_id": component_id,
                "component_hash": rep["component_hash"],
                "program_code": code,
                "program_label": label,
                "available_genes": len(idx),
                "available_gene_symbols": coverage,
                "anchor_proximal_score": phase_means["anchor_proximal"],
                "intermediate_score": phase_means["intermediate"],
                "distal_score": phase_means["distal"],
                "distal_minus_anchor": delta,
                "weighted_pseudotime_correlation": corr,
            }
        )

    phase_rows: list[dict] = []
    domains_indexed = domains.set_index("node_id").reindex(node_ids)
    for phase in ["anchor_proximal", "intermediate", "distal"]:
        mask = phases == phase
        if not mask.any():
            continue
        p_rows = [r for r in program_rows if np.isfinite(r[f"{phase}_score"])]
        p_rows.sort(key=lambda r: r[f"{phase}_score"], reverse=True)
        gene_phase = np.array(
            [weighted_mean(expr_z[mask, j], node_weights[mask]) for j in range(expr_z.shape[1])]
        )
        det_phase = np.array(
            [weighted_mean(det[mask, j], node_weights[mask]) for j in range(det.shape[1])]
        )
        gene_order = [
            j for j in np.argsort(-gene_phase)
            if good_gene(genes[j]) and det_phase[j] >= 0.05
        ]
        phase_rows.append(
            {
                "dataset": dataset,
                "root_cluster": root,
                "component_id": component_id,
                "component_hash": rep["component_hash"],
                "phase": phase,
                "n_nodes": int(mask.sum()),
                "n_cells": int(node_weights[mask].sum()),
                "pseudotime_min": float(np.nanmin(pt[mask])),
                "pseudotime_max": float(np.nanmax(pt[mask])),
                "top_programs": "|".join(
                    f"{r['program_label']}:{r[f'{phase}_score']:.2f}"
                    for r in p_rows[:5]
                ),
                "top_genes": top_join([str(genes[j]) for j in gene_order], 10),
                "annotation_composition": phase_composition(
                    domains_indexed.loc[node_ids[mask], "annotation_label"], node_weights[mask]
                ),
                "compartment_composition": phase_composition(
                    domains_indexed.loc[node_ids[mask], "major_compartment"], node_weights[mask]
                ),
            }
        )

    early_mask = phases == "anchor_proximal"
    late_mask = phases == "distal"
    gene_rows: list[dict] = []
    if early_mask.any() and late_mask.any():
        early_mean = np.array(
            [weighted_mean(expr_z[early_mask, j], node_weights[early_mask]) for j in range(expr_z.shape[1])]
        )
        late_mean = np.array(
            [weighted_mean(expr_z[late_mask, j], node_weights[late_mask]) for j in range(expr_z.shape[1])]
        )
        delta = late_mean - early_mean
        corrs = np.array([weighted_corr(pt, expr_z[:, j], node_weights) for j in range(expr_z.shape[1])])
        det_all = np.array(
            [weighted_mean(det[:, j], node_weights) for j in range(det.shape[1])]
        )
        candidates = [
            j for j in range(len(genes))
            if good_gene(genes[j]) and det_all[j] >= 0.05 and np.isfinite(delta[j])
        ]
        up = sorted(candidates, key=lambda j: (delta[j], abs(corrs[j]) if np.isfinite(corrs[j]) else 0), reverse=True)[:20]
        down = sorted(candidates, key=lambda j: (delta[j], -(abs(corrs[j]) if np.isfinite(corrs[j]) else 0)))[:20]
        selected = [("increasing", j) for j in up] + [("decreasing", j) for j in down]
        for trend, j in selected:
            gene_rows.append(
                {
                    "dataset": dataset,
                    "root_cluster": root,
                    "component_id": component_id,
                    "component_hash": rep["component_hash"],
                    "trend": trend,
                    "gene": genes[j],
                    "anchor_proximal_z": early_mean[j],
                    "distal_z": late_mean[j],
                    "distal_minus_anchor_z": delta[j],
                    "weighted_pseudotime_correlation": corrs[j],
                    "component_detection_fraction": det_all[j],
                }
            )

    degrees: dict[int, int] = {int(n): 0 for n in node_ids}
    for row in edges.itertuples(index=False):
        u, v = int(float(row.node_u)), int(float(row.node_v))
        degrees[u] = degrees.get(u, 0) + 1
        degrees[v] = degrees.get(v, 0) + 1
    leaves = [n for n in node_ids if degrees.get(int(n), 0) <= 1]
    distal_nodes = set(node_ids[late_mask].tolist())
    distal_leaves = [n for n in leaves if n in distal_nodes]

    dir_row = direction_summary[
        (direction_summary["dataset"].astype(str) == dataset)
        & (direction_summary["root_cluster"].astype(str) == root)
        & (direction_summary["component_id"].astype(str) == component_id)
    ].iloc[0]
    n_edges = int(dir_row["n_edges"])
    n_inferred = int(dir_row["n_direction_inferred"])
    direction_coverage = n_inferred / n_edges if n_edges else 0.0
    program_sorted_up = sorted(
        [r for r in program_rows if np.isfinite(r["distal_minus_anchor"])],
        key=lambda r: r["distal_minus_anchor"],
        reverse=True,
    )
    program_sorted_down = sorted(
        [r for r in program_rows if np.isfinite(r["distal_minus_anchor"])],
        key=lambda r: r["distal_minus_anchor"],
    )
    summary = {
        "dataset": dataset,
        "root_cluster": root,
        "component_id": component_id,
        "component_hash": rep["component_hash"],
        "n_nodes": int(len(node_ids)),
        "n_cells": int(node_weights.sum()),
        "n_exact_anchor_nodes": int(is_anchor.sum()),
        "n_edges": n_edges,
        "n_direction_inferred": n_inferred,
        "n_direction_not_inferred": int(dir_row["n_direction_not_inferred"]),
        "direction_coverage": direction_coverage,
        "n_topological_leaves": len(leaves),
        "n_distal_leaves": len(distal_leaves),
        "pseudotime_unique_values": int(len(np.unique(np.round(pt[np.isfinite(pt)], 10)))),
        "phase_positive_q1": cutoffs["positive_q1"],
        "phase_positive_q2": cutoffs["positive_q2"],
        "orientation_interpretability": (
            "no_order_resolved"
            if len(np.unique(np.round(pt[np.isfinite(pt)], 10))) <= 1 or n_inferred == 0
            else "partial_exact_anchor_orientation"
        ),
        "top_programs_increasing": "|".join(
            f"{r['program_label']}:{r['distal_minus_anchor']:.2f}" for r in program_sorted_up[:6]
        ),
        "top_programs_decreasing": "|".join(
            f"{r['program_label']}:{r['distal_minus_anchor']:.2f}" for r in program_sorted_down[:6]
        ),
        "top_genes_increasing": top_join(
            [r["gene"] for r in gene_rows if r["trend"] == "increasing"], 10
        ),
        "top_genes_decreasing": top_join(
            [r["gene"] for r in gene_rows if r["trend"] == "decreasing"], 10
        ),
        "frozen_component_candidate_process": rep["candidate_process_chinese"],
        "frozen_interpretation_status": rep["interpretation_status"],
        "component_hash16": str(rep["component_hash"])[:16],
    }
    return summary, program_rows, phase_rows, gene_rows


def metadata_phase_rows(
    dataset: str,
    adata,
    mapping: pd.DataFrame,
    selected_nodes: pd.DataFrame,
) -> list[dict]:
    if not any(c in adata.obs.columns for c in METADATA_COLUMNS):
        return []
    phase_map = selected_nodes.set_index("node_name")["phase"].to_dict()
    phases = mapping["metacell_id"].astype(str).map(phase_map)
    selected = phases.notna().to_numpy()
    rows = []
    for column in METADATA_COLUMNS:
        if column not in adata.obs.columns:
            continue
        values = adata.obs[column].reset_index(drop=True).astype(object)
        for phase in ["anchor_proximal", "intermediate", "distal"]:
            mask = selected & phases.eq(phase).to_numpy()
            if not mask.any():
                continue
            counts = values[mask].where(pd.notna(values[mask]), "missing").astype(str).value_counts()
            rows.append(
                {
                    "dataset": dataset,
                    "phase": phase,
                    "metadata_column": column,
                    "n_cells": int(mask.sum()),
                    "composition": "|".join(
                        f"{k}:{v / counts.sum():.3f}" for k, v in counts.head(8).items()
                    ),
                }
            )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument(
        "--bundle",
        type=Path,
        default=Path("NicheForest_v7_4_6_all7_reproduction_bundle"),
    )
    parser.add_argument(
        "--direction-root",
        type=Path,
        default=Path("outputs/v7_4_7_0_all7_relation_aware_FINAL/direction"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "outputs/reports_v7_8_1_FROZEN/"
            "trajectory_evidence_v781_frozen_A0"
        ),
    )
    parser.add_argument(
        "--representatives",
        type=Path,
        default=Path(
            "outputs/v7_8_1_frozen_formal_tree_inputs/"
            "ALL7_FROZEN_A0_REPRESENTATIVE_COMPONENTS.csv"
        ),
    )
    parser.add_argument("--chunk-size", type=int, default=4096)
    args = parser.parse_args()

    project = args.project_root.resolve()
    bundle = (project / args.bundle).resolve() if not args.bundle.is_absolute() else args.bundle.resolve()
    direction_root = (
        (project / args.direction_root).resolve()
        if not args.direction_root.is_absolute()
        else args.direction_root.resolve()
    )
    output = (project / args.output).resolve() if not args.output.is_absolute() else args.output.resolve()
    cache = output / "node_expression_cache"
    output.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)

    representative_path = (
        (project / args.representatives).resolve()
        if not args.representatives.is_absolute()
        else args.representatives.resolve()
    )
    representatives = pd.read_csv(representative_path)
    direction_summary = pd.read_csv(direction_root / "ALL7_COMPONENT_DIRECTION_SUMMARY.csv")

    summaries: list[dict] = []
    all_programs: list[dict] = []
    all_phases: list[dict] = []
    all_genes: list[dict] = []
    all_metadata: list[dict] = []
    audits: list[dict] = []

    for dataset in DATASETS:
        print(f"[DATASET] {dataset}", flush=True)
        h5ad_path = bundle / "data" / "raw_h5ad" / f"{dataset}.h5ad"
        mapping_path = bundle / "data" / dataset / "cell_to_metacell.csv"
        domains_path = bundle / "data" / dataset / "biological_node_domains.csv"
        node_path = direction_root / dataset / "NODE_PSEUDOTIME_BY_ROOT_COMPONENT.csv"
        mapping = pd.read_csv(mapping_path)
        domains = pd.read_csv(domains_path)
        direction_nodes = pd.read_csv(node_path)
        adata = ad.read_h5ad(h5ad_path, backed="r")
        if adata.n_obs != len(mapping):
            raise RuntimeError(f"{dataset}: mapping rows do not match h5ad cells")
        if not np.array_equal(mapping["cell_index"].to_numpy(int), np.arange(adata.n_obs)):
            mapping = mapping.sort_values("cell_index").reset_index(drop=True)
        node_codes = mapping["metacell_index"].to_numpy(np.int64)
        source = "log_normalized" if "log_normalized" in adata.layers else "X"
        counts_transform = source == "X"
        cache_path = cache / f"{dataset}_node_expression.npz"
        if cache_path.is_file():
            saved = np.load(cache_path, allow_pickle=True)
            counts = saved["counts"]
            expression = saved["expression"]
            detection = saved["detection"]
            genes = saved["genes"].astype(str).tolist()
        else:
            counts, expression, detection = aggregate_by_node(
                adata, node_codes, source, counts_transform, args.chunk_size
            )
            genes = adata.var_names.astype(str).tolist()
            np.savez_compressed(
                cache_path,
                counts=counts,
                expression=expression.astype(np.float32),
                detection=detection.astype(np.float32),
                genes=np.asarray(genes, dtype=object),
            )

        dataset_reps = representatives[representatives["dataset"] == dataset]
        selected_phase_nodes = []
        for _, rep in dataset_reps.iterrows():
            root, component_id = str(rep["root_cluster"]), str(rep["component_id"])
            comp_nodes = direction_nodes[
                (direction_nodes["root_cluster"].astype(str) == root)
                & (direction_nodes["component_id"].astype(str) == component_id)
            ].copy()
            if comp_nodes.empty:
                raise RuntimeError(f"{dataset}/{root}/{component_id}: direction nodes missing")
            edges = component_edges(direction_root, dataset, root, component_id)
            summary, programs, phases, gene_rows = analyse_component(
                rep,
                comp_nodes,
                direction_summary,
                edges,
                domains,
                expression,
                detection,
                counts,
                genes,
            )
            summaries.append(summary)
            all_programs.extend(programs)
            all_phases.extend(phases)
            all_genes.extend(gene_rows)
            phase_labels, _ = assign_phases(
                pd.to_numeric(comp_nodes["constrained_pseudotime"], errors="coerce").to_numpy(float),
                comp_nodes["is_exact_anchor"].astype(str).str.lower().eq("true").to_numpy(),
            )
            tmp = comp_nodes[["node_name"]].copy()
            tmp["phase"] = phase_labels
            tmp["root_cluster"] = root
            tmp["component_id"] = component_id
            selected_phase_nodes.append(tmp)

        if selected_phase_nodes:
            for frame in selected_phase_nodes:
                meta_rows = metadata_phase_rows(dataset, adata, mapping, frame)
                for row in meta_rows:
                    row["root_cluster"] = str(frame["root_cluster"].iloc[0])
                    row["component_id"] = str(frame["component_id"].iloc[0])
                all_metadata.extend(meta_rows)

        audits.append(
            {
                "dataset": dataset,
                "h5ad": str(h5ad_path),
                "h5ad_sha256": sha256(h5ad_path),
                "n_cells": int(adata.n_obs),
                "n_genes": int(adata.n_vars),
                "n_metacells": int(len(counts)),
                "mapping_exact": bool(
                    len(mapping) == adata.n_obs
                    and np.array_equal(mapping["cell_index"].to_numpy(int), np.arange(adata.n_obs))
                ),
                "expression_source": source,
                "counts_transform_applied": counts_transform,
                "n_representative_components": int(len(dataset_reps)),
            }
        )
        adata.file.close()

    pd.DataFrame(summaries).to_csv(
        output / "TRAJECTORY_EVIDENCE_SUMMARY.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(all_programs).to_csv(
        output / "TRAJECTORY_PROGRAM_TRENDS.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(all_phases).to_csv(
        output / "TRAJECTORY_PHASE_SUMMARY.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(all_genes).to_csv(
        output / "TRAJECTORY_GENE_TRENDS.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(all_metadata).to_csv(
        output / "TRAJECTORY_PHASE_METADATA.csv", index=False, encoding="utf-8-sig"
    )
    audit = {
        "method": "v7.8.1_frozen_A0_node_resolved_trajectory_biology_v1",
        "phase_semantics": {
            "anchor_proximal": "exact anchors plus lowest positive constrained-pseudotime tertile",
            "intermediate": "middle positive constrained-pseudotime tertile",
            "distal": "highest positive constrained-pseudotime tertile",
            "warning": "orientation strata are not experimental time or lineage proof",
        },
        "tree_mutated": False,
        "direction_mutated": False,
        "representative_component_manifest": str(representative_path),
        "representative_component_manifest_sha256": sha256(representative_path),
        "direction_config_hashes": sorted(
            direction_summary["direction_config_hash"].dropna().astype(str).unique().tolist()
        ),
        "datasets": audits,
    }
    (output / "RUN_AUDIT.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("[FINAL] TRAJECTORY_EVIDENCE_PASS", flush=True)


if __name__ == "__main__":
    main()
