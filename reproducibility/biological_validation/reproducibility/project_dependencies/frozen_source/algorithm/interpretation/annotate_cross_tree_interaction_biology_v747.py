"""Annotate clusters and formal cross-tree relation events without changing trees.

The script:
1. aggregates expression by the current graph-constrained cell clusters;
2. assigns conservative marker-supported cluster labels;
3. maps every displayed cross-tree relation event to its local cluster context;
4. combines the local context with the two frozen root-trajectory labels.

Collision/promotion/inhibition remain structural relation modifiers.  Their
biological descriptions are contextual interpretations, not molecular or causal
claims.
"""

from __future__ import annotations

import argparse
import gzip
from itertools import combinations
import re
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse


DATASETS = [
    "GSE",
    "GSE193460",
    "GSE245582",
    "xenium_breast",
    "xenium_lung",
    "xenium_melanoma",
    "xenium_pancreatic",
]

IDENTITY_PANELS: dict[str, tuple[str, list[str]]] = {
    "epithelial_general": ("上皮细胞", ["EPCAM", "KRT8", "KRT18", "KRT19", "KRT7", "MUC1", "CDH1", "TACSTD2"]),
    "breast_luminal": ("乳腺腔面样上皮", ["FOXA1", "GATA3", "MLPH", "AGR2", "AGR3", "KRT8", "KRT18", "MUC1"]),
    "breast_basal": ("乳腺基底样上皮", ["KRT5", "KRT14", "KRT17", "TP63", "KRT15", "ITGA6"]),
    "lung_at1": ("肺泡I型样上皮", ["AGER", "PDPN", "CAV1", "CAV2", "EMP2", "HOPX", "AQP5"]),
    "lung_at2": ("肺泡II型样上皮", ["SFTPC", "SFTPB", "SFTPA1", "SFTPA2", "ABCA3", "NAPSA", "LAMP3"]),
    "lung_club": ("Club/分泌样上皮", ["SCGB1A1", "SCGB3A1", "SCGB3A2", "CYP2F1", "KRT19", "MUC1"]),
    "lung_ciliated": ("纤毛样上皮", ["FOXJ1", "PIFO", "CAPS", "TPPP3", "RSPH1", "DNAH5", "TUBB4B"]),
    "pancreatic_ductal": ("胰腺导管样上皮", ["KRT7", "KRT8", "KRT18", "KRT19", "EPCAM", "MUC1", "CFTR", "KRT17", "SPP1"]),
    "pancreatic_acinar": ("胰腺腺泡细胞", ["PRSS1", "PRSS2", "REG1A", "REG1B", "CTRB1", "CTRB2", "CPA1", "AMY2A"]),
    "pancreatic_alpha": ("胰岛α细胞", ["GCG", "TTR", "LOXL4", "IRX2", "MAFB"]),
    "pancreatic_beta": ("胰岛β细胞", ["INS", "IAPP", "PCSK1", "CPE", "DLK1"]),
    "pancreatic_delta": ("胰岛δ细胞", ["SST", "HHEX", "RBP4", "GHSR"]),
    "melanocytic": ("黑色素细胞/黑色素瘤样细胞", ["MITF", "DCT", "TYR", "TYRP1", "PMEL", "MLANA", "SOX10", "S100B"]),
    "t_cell": ("T细胞", ["CD3D", "CD3E", "CD2", "TRAC", "TRBC1", "TRBC2", "PTPRC"]),
    "cytotoxic_t_nk": ("细胞毒T/NK细胞", ["CD8A", "NKG7", "GNLY", "GZMB", "GZMA", "PRF1", "CCL5", "CTSW"]),
    "b_cell": ("B细胞", ["CD79A", "MS4A1", "CD37", "CD74", "HLA-DRA", "CD22", "BANK1"]),
    "plasma_cell": ("浆细胞", ["MZB1", "JCHAIN", "SDC1", "XBP1", "IGHG1", "IGKC"]),
    "macrophage": ("巨噬/吞噬型髓系细胞", ["C1QA", "C1QB", "C1QC", "APOE", "LPL", "CD68", "FCER1G", "CSF1R", "AIF1"]),
    "inflammatory_myeloid": ("炎症型髓系细胞", ["LYZ", "S100A8", "S100A9", "IL1B", "FCN1", "CTSS", "TYMP", "CXCL8"]),
    "dendritic": ("树突状抗原呈递细胞", ["FCER1A", "CD1C", "CLEC10A", "CST3", "HLA-DRA", "CD74"]),
    "neutrophil": ("中性粒细胞", ["CSF3R", "FCGR3B", "S100A8", "S100A9", "CXCR2", "FPR1"]),
    "fibroblast": ("基质成纤维细胞", ["COL1A1", "COL1A2", "COL3A1", "DCN", "LUM", "COL6A1", "COL6A2", "COL6A3"]),
    "activated_fibroblast": ("活化重塑型成纤维细胞", ["FAP", "POSTN", "PDGFRA", "MMP2", "FN1", "THBS2", "INHBA"]),
    "endothelial": ("血管内皮细胞", ["PECAM1", "VWF", "KDR", "EMCN", "ESAM", "ENG", "PLVAP", "RGCC", "FLT1", "CLDN5"]),
    "capillary_endothelial": ("毛细血管内皮细胞", ["EPAS1", "RAMP2", "CD36", "CA4", "CAR4", "RGCC", "EMCN", "PLVAP"]),
    "pericyte_smooth_muscle": ("周血管/平滑肌细胞", ["ACTA2", "TAGLN", "MYL9", "TPM2", "CALD1", "MYH11", "PDGFRB", "RGS5", "CSPG4"]),
    "mast_cell": ("肥大细胞", ["TPSAB1", "TPSB2", "KIT", "CPA3", "MS4A2", "HDC"]),
}

STATE_PANELS: dict[str, tuple[str, list[str]]] = {
    "proliferation": ("增殖/细胞周期", ["MKI67", "TOP2A", "PCNA", "UBE2C", "CCNB1", "CDK1", "CENPF", "TYMS", "STMN1"]),
    "hypoxia_glycolysis": ("缺氧-糖酵解", ["CA9", "VEGFA", "LDHA", "SLC2A1", "ENO1", "PGK1", "BNIP3", "NDRG1"]),
    "interferon": ("干扰素应答", ["STAT1", "IRF1", "ISG15", "IFI6", "IFIT1", "IFIT2", "IFIT3", "MX1", "OAS1", "CXCL10"]),
    "stress_damage": ("应激/损伤应答", ["HSPA1A", "HSPA1B", "FOS", "JUN", "ATF3", "DDIT3", "HMOX1", "GADD45A", "CDKN1A"]),
    "ecm_remodeling": ("ECM/组织重塑", ["COL1A1", "COL1A2", "COL3A1", "FN1", "POSTN", "FAP", "MMP2", "TNC", "THBS2"]),
    "cytotoxicity": ("细胞毒效应", ["NKG7", "GNLY", "GZMB", "GZMA", "PRF1", "CCL5", "IFNG", "CTSW"]),
    "antigen_presentation": ("抗原呈递", ["HLA-DRA", "HLA-DRB1", "HLA-DPA1", "HLA-DPB1", "B2M", "TAP1", "CD74"]),
    "complement_inflammation": ("补体/趋化炎症", ["CFB", "C3", "C1R", "C1S", "CXCL6", "CXCL8", "IL6", "ICAM1", "FSTL3"]),
}

ROOT_TRAJECTORIES: dict[str, dict[str, str]] = {
    "GSE": {
        "C08": "周血管收缩状态向缺氧-炎症性重塑",
        "C48": "T细胞细胞毒效应与检查点协同增强",
        "C47": "细胞毒T状态向辅助/共刺激-记忆样平衡转移",
        "C29": "分化内皮向缺氧-应激性血管重塑",
    },
    "GSE193460": {
        "C17": "方向未解析的肺泡-毛细血管内皮状态对",
        "C18": "Tgfbr2/Ifngr2扰动相关的肿瘤上皮缺氧-糖酵解适应",
    },
    "GSE245582": {
        "C41": "WM4007偏向的干扰素应答型肿瘤上皮状态重组",
        "C00": "WM4237主导的髓系-ECM-干扰素协同微环境激活",
        "C08": "WM4237主导的髓系-ECM-干扰素协同微环境激活",
    },
    "xenium_breast": {
        "C13": "增殖活跃腔面样上皮向分化上皮状态重塑",
        "C00": "记忆/归巢样T细胞向CD8/NK样细胞毒效应状态 I",
        "C21": "记忆/归巢样T细胞向CD8/NK样细胞毒效应状态 II",
    },
    "xenium_lung": {
        "C02": "增殖/未分化气道样上皮向修复-部分肺泡样状态",
        "C08": "增殖型上皮退出细胞周期并获得修复/肺泡样特征",
        "C03": "气道样上皮向CFTR/ELF5介导的炎症-修复状态重塑",
    },
    "xenium_melanoma": {
        "C15": "胶原基质型向POSTN/FAP活化重塑成纤维状态",
        "C03": "炎症/吞噬型巨噬细胞向黑色素瘤互作型髓系状态",
    },
    "xenium_pancreatic": {
        "C22": "导管上皮边界向细胞毒T细胞富集生态位",
        "C40": "炎症性导管状态向分泌/内分泌相关混合状态",
        "C04": "炎症性导管状态向上皮修复/应激重塑",
    },
}

ROOT_CLUSTER_OVERRIDES: dict[tuple[str, str], tuple[str, str]] = {
    ("GSE", "C08"): ("周血管/平滑肌相关收缩状态", "缺氧-炎症性重塑起始生态位"),
    ("GSE", "C48"): ("细胞毒T/NK细胞", "细胞毒效应与检查点程序"),
    ("GSE", "C47"): ("T细胞", "辅助/共刺激-记忆样平衡"),
    ("GSE", "C29"): ("血管内皮细胞", "缺氧-应激性血管重塑"),
    ("GSE193460", "C17"): ("肺泡-毛细血管内皮生态位", "方向未解析"),
    ("GSE193460", "C18"): ("肿瘤上皮相关状态", "扰动相关缺氧-糖酵解适应"),
    ("GSE245582", "C41"): ("黑色素谱系肿瘤上皮相关状态", "WM4007偏向干扰素应答"),
    ("GSE245582", "C00"): ("髓系-上皮/ECM混合微环境", "WM4237主导髓系-ECM-干扰素激活"),
    ("GSE245582", "C08"): ("上皮-髓系/ECM混合微环境", "WM4237主导髓系-ECM-干扰素激活"),
    ("xenium_breast", "C13"): ("乳腺腔面样上皮", "增殖活跃向分化上皮重塑"),
    ("xenium_breast", "C00"): ("记忆/归巢样T细胞", "向CD8/NK样细胞毒效应偏移 I"),
    ("xenium_breast", "C21"): ("记忆/归巢样T细胞", "向CD8/NK样细胞毒效应偏移 II"),
    ("xenium_lung", "C02"): ("增殖/未分化气道样上皮", "向修复-部分肺泡样状态重塑"),
    ("xenium_lung", "C08"): ("增殖型肺上皮", "退出细胞周期并获得修复/肺泡样特征"),
    ("xenium_lung", "C03"): ("气道样上皮", "CFTR/ELF5相关炎症-修复重塑"),
    ("xenium_melanoma", "C15"): ("胶原基质型成纤维细胞", "向POSTN/FAP活化重塑状态偏移"),
    ("xenium_melanoma", "C03"): ("炎症/吞噬型巨噬细胞", "黑色素瘤互作型髓系状态"),
    ("xenium_pancreatic", "C22"): ("导管上皮-细胞毒T细胞界面", "多compartment免疫生态位"),
    ("xenium_pancreatic", "C40"): ("炎症性导管样上皮", "向分泌/内分泌相关混合状态偏移"),
    ("xenium_pancreatic", "C04"): ("炎症性导管样上皮", "向上皮修复/应激重塑"),
}

BLACKLIST_PREFIXES = ("MT-", "RPL", "RPS", "MTRNR")
BLACKLIST_EXACT = {"MALAT1", "XIST", "NEAT1"}


def normalise_chunk(matrix: Any, already_log: bool) -> np.ndarray:
    if sparse.issparse(matrix):
        matrix = matrix.toarray()
    values = np.asarray(matrix, dtype=np.float32)
    if already_log:
        return values
    totals = values.sum(axis=1, keepdims=True)
    totals[totals <= 0] = 1.0
    return np.log1p(values * (10000.0 / totals))


def robust_gene_z(mean_expr: np.ndarray) -> np.ndarray:
    median = np.nanmedian(mean_expr, axis=0, keepdims=True)
    mad = np.nanmedian(np.abs(mean_expr - median), axis=0, keepdims=True)
    scale = 1.4826 * mad
    std = np.nanstd(mean_expr, axis=0, keepdims=True)
    scale = np.where(scale > 1e-6, scale, np.where(std > 1e-6, std, 1.0))
    return np.clip((mean_expr - median) / scale, -4.0, 4.0)


def panel_scores(
    gene_z: np.ndarray,
    genes_upper: dict[str, int],
    panels: dict[str, tuple[str, list[str]]],
) -> tuple[dict[str, np.ndarray], dict[str, list[str]]]:
    scores: dict[str, np.ndarray] = {}
    available: dict[str, list[str]] = {}
    for code, (_, markers) in panels.items():
        present = [gene for gene in markers if gene.upper() in genes_upper]
        available[code] = present
        if present:
            idx = [genes_upper[gene.upper()] for gene in present]
            scores[code] = np.nanmean(gene_z[:, idx], axis=1)
        else:
            scores[code] = np.full(gene_z.shape[0], np.nan)
    return scores, available


def allowed_identity_codes(dataset: str, compartment: str) -> list[str]:
    text = compartment.lower()
    if "lymph" in text:
        return ["t_cell", "cytotoxic_t_nk", "b_cell", "plasma_cell"]
    if "myeloid" in text:
        return ["macrophage", "inflammatory_myeloid", "dendritic", "neutrophil", "mast_cell"]
    if "endothelial" in text or "vascular" in text:
        return ["endothelial", "capillary_endothelial"]
    if "fibroblast" in text or "stromal" in text:
        return ["fibroblast", "activated_fibroblast"]
    if "perivascular" in text or "smooth" in text:
        return ["pericyte_smooth_muscle"]
    if "epithelial" in text or "tumor" in text:
        codes = ["epithelial_general"]
        if dataset == "xenium_breast":
            codes += ["breast_luminal", "breast_basal"]
        elif dataset == "xenium_lung":
            codes += ["lung_at1", "lung_at2", "lung_club", "lung_ciliated"]
        elif dataset == "xenium_pancreatic":
            codes += ["pancreatic_ductal", "pancreatic_acinar", "pancreatic_alpha", "pancreatic_beta", "pancreatic_delta"]
        elif dataset in {"GSE245582", "xenium_melanoma"}:
            codes += ["melanocytic"]
        return codes
    return list(IDENTITY_PANELS)


def annotate_clusters(project: Path, dataset: str) -> tuple[pd.DataFrame, dict[int, dict[str, Any]]]:
    bundle = project / "NicheForest_v7_4_6_all7_reproduction_bundle"
    data_dir = bundle / "data" / dataset
    h5ad_path = bundle / "data" / "raw_h5ad" / f"{dataset}.h5ad"
    summary_path = (
        project
        / "outputs"
        / "CB_figure_v7_4_7_FINAL_legacy_code_rebuild"
        / "01_all_datasets_graph_constrained_clusters_auto_k_detailed"
        / dataset
        / "stages"
        / "02A_graph_constrained_cluster_summary.csv"
    )
    mapping = pd.read_csv(data_dir / "cell_cluster_mapping.csv", dtype=str)
    mapping = mapping.rename(columns={mapping.columns[0]: "cell", mapping.columns[1]: "cluster"})
    summary = pd.read_csv(summary_path, dtype={"cluster": str})

    adata = ad.read_h5ad(h5ad_path, backed="r")
    cluster_for_cell = mapping.set_index("cell")["cluster"].reindex(adata.obs_names.astype(str))
    if cluster_for_cell.isna().any():
        raise ValueError(f"{dataset}: cell-ID universe does not align exactly")
    categories = sorted(cluster_for_cell.unique())
    codes = pd.Categorical(cluster_for_cell, categories=categories).codes
    n_clusters = len(categories)
    n_genes = adata.n_vars
    sums = np.zeros((n_clusters, n_genes), dtype=np.float64)
    detected = np.zeros((n_clusters, n_genes), dtype=np.int64)
    counts = np.bincount(codes, minlength=n_clusters).astype(int)
    use_log_layer = "log_normalized" in adata.layers
    chunk_size = 2048
    for start in range(0, adata.n_obs, chunk_size):
        stop = min(start + chunk_size, adata.n_obs)
        matrix = adata.layers["log_normalized"][start:stop] if use_log_layer else adata.X[start:stop]
        values = normalise_chunk(matrix, already_log=use_log_layer)
        chunk_codes = codes[start:stop]
        for code in np.unique(chunk_codes):
            mask = chunk_codes == code
            sums[code] += values[mask].sum(axis=0)
            detected[code] += (values[mask] > 0).sum(axis=0)
    adata.file.close()

    mean_expr = sums / np.maximum(counts[:, None], 1)
    detect_frac = detected / np.maximum(counts[:, None], 1)
    gene_z = robust_gene_z(mean_expr)
    genes = np.asarray(adata.var_names.astype(str))
    genes_upper = {gene.upper(): idx for idx, gene in enumerate(genes)}
    identity_scores, identity_available = panel_scores(gene_z, genes_upper, IDENTITY_PANELS)
    state_scores, state_available = panel_scores(gene_z, genes_upper, STATE_PANELS)
    summary_index = summary.set_index("cluster")

    rows: list[dict[str, Any]] = []
    for ci, cluster in enumerate(categories):
        if cluster not in summary_index.index:
            raise ValueError(f"{dataset}: missing cluster summary for {cluster}")
        compartment = str(summary_index.loc[cluster, "dominant_formal_compartment"])
        allowed = allowed_identity_codes(dataset, compartment)
        ranked_identity = sorted(
            [
                (code, float(identity_scores[code][ci]))
                for code in allowed
                if len(identity_available[code]) >= 2 and np.isfinite(identity_scores[code][ci])
            ],
            key=lambda item: item[1],
            reverse=True,
        )
        if ranked_identity:
            top_code, top_score = ranked_identity[0]
            second_score = ranked_identity[1][1] if len(ranked_identity) > 1 else np.nan
            margin = top_score - second_score if np.isfinite(second_score) else np.nan
            marker_supported = top_score >= 0.20 and (not np.isfinite(margin) or margin >= 0.08)
        else:
            top_code, top_score, second_score, margin, marker_supported = "", np.nan, np.nan, np.nan, False

        ranked_state = sorted(
            [
                (code, float(state_scores[code][ci]))
                for code in STATE_PANELS
                if len(state_available[code]) >= 2 and np.isfinite(state_scores[code][ci])
            ],
            key=lambda item: item[1],
            reverse=True,
        )
        state_code, state_score = ranked_state[0] if ranked_state else ("", np.nan)
        state_supported = bool(np.isfinite(state_score) and state_score >= 0.35)

        specificity = gene_z[ci].copy()
        valid_gene = np.array(
            [
                gene.upper() not in BLACKLIST_EXACT
                and not any(gene.upper().startswith(prefix) for prefix in BLACKLIST_PREFIXES)
                and detect_frac[ci, gi] >= 0.05
                for gi, gene in enumerate(genes)
            ]
        )
        top_idx = np.argsort(np.where(valid_gene, specificity, -np.inf))[::-1][:8]
        top_genes = [genes[idx] for idx in top_idx if np.isfinite(specificity[idx])]

        identity_label = IDENTITY_PANELS[top_code][0] if marker_supported else f"{compartment}（亚型未解析）"
        state_label = STATE_PANELS[state_code][0] if state_supported else "无明确附加状态程序"
        evidence_markers: list[str] = []
        if top_code:
            marker_indices = [
                genes_upper[g.upper()]
                for g in identity_available[top_code]
                if g.upper() in genes_upper
            ]
            marker_indices = sorted(marker_indices, key=lambda idx: gene_z[ci, idx], reverse=True)
            evidence_markers = [genes[idx] for idx in marker_indices[:6] if gene_z[ci, idx] > 0]

        override = ROOT_CLUSTER_OVERRIDES.get((dataset, cluster))
        if override is not None:
            identity_label, state_label = override
            label_status = "formal_trajectory_supported_override"
            label_boundary = (
                "root-cluster label inherited from the validated whole-trajectory evidence; "
                "mixed labels describe an ecological interface, not single-cell transdifferentiation"
            )
        else:
            label_status = "marker_supported" if marker_supported else "compartment_only"
            label_boundary = "marker-supported cluster state; not lineage, malignancy or causal identity"

        rows.append(
            {
                "dataset": dataset,
                "cluster": cluster,
                "n_cells": int(counts[ci]),
                "n_metacells": int(summary_index.loc[cluster, "n_metacells"]),
                "dominant_formal_compartment": compartment,
                "compartment_purity": float(summary_index.loc[cluster, "purity"]),
                "cluster_biological_label": identity_label,
                "identity_program_code": top_code,
                "identity_score": top_score,
                "identity_margin": margin,
                "identity_available_genes": len(identity_available.get(top_code, [])),
                "identity_evidence_markers": "|".join(evidence_markers),
                "state_label": state_label,
                "state_program_code": state_code if state_supported else "",
                "state_score": state_score,
                "top_cluster_specific_genes": "|".join(top_genes),
                "label_status": label_status,
                "label_boundary": label_boundary,
            }
        )

    cluster_table = pd.DataFrame(rows)

    cell_to_meta = pd.read_csv(data_dir / "cell_to_metacell.csv")
    cell_to_meta["cell_name"] = cell_to_meta["cell_name"].astype(str)
    merged = cell_to_meta[["cell_name", "metacell_index"]].merge(
        mapping[["cell", "cluster"]], left_on="cell_name", right_on="cell", how="left", validate="one_to_one"
    )
    if merged["cluster"].isna().any():
        raise ValueError(f"{dataset}: metacell-to-cluster mapping has missing cells")
    meta_counts = (
        merged.groupby(["metacell_index", "cluster"], sort=False)
        .size()
        .rename("n")
        .reset_index()
    )
    totals = meta_counts.groupby("metacell_index")["n"].sum()
    dominant = meta_counts.sort_values(["metacell_index", "n", "cluster"], ascending=[True, False, True]).drop_duplicates("metacell_index")
    label_index = cluster_table.set_index("cluster")
    meta_context: dict[int, dict[str, Any]] = {}
    for row in dominant.itertuples(index=False):
        cluster = str(row.cluster)
        meta_context[int(row.metacell_index)] = {
            "cluster": cluster,
            "cluster_purity": float(row.n / totals.loc[row.metacell_index]),
            "cluster_label": str(label_index.loc[cluster, "cluster_biological_label"]),
            "state_label": str(label_index.loc[cluster, "state_label"]),
        }
    return cluster_table, meta_context


def relation_interpretation(kind: str, local_context: str, trajectory_a: str, trajectory_b: str) -> str:
    if kind == "collision":
        return (
            f"两条 root 轨迹在“{local_context}”位置出现共享 membership/结构重叠，"
            f"说明“{trajectory_a}”与“{trajectory_b}”在该生态位发生状态汇聚或空间接触。"
        )
    if kind == "promotion":
        return (
            f"两条 root 轨迹在“{local_context}”位置同时具有共享支持且相对结构深度一致，"
            f"提示“{trajectory_a}”与“{trajectory_b}”在该局部过程协同或平行展开。"
        )
    return (
        f"两条 root 轨迹在“{local_context}”共享邻域中呈 membership/结构深度不对称，"
        f"提示“{trajectory_a}”与“{trajectory_b}”在此发生状态分区或竞争性排他。"
    )


def node_context(meta_context: dict[int, dict[str, Any]], value: Any) -> dict[str, Any] | None:
    if pd.isna(value):
        return None
    try:
        return meta_context.get(int(float(value)))
    except (TypeError, ValueError):
        return None


def annotate_events(
    project: Path,
    dataset: str,
    cluster_table: pd.DataFrame,
    meta_context: dict[int, dict[str, Any]],
) -> pd.DataFrame:
    relation_dir = (
        project
        / "outputs"
        / "CB_figure_v7_4_7_FINAL_legacy_code_rebuild"
        / "04_tree_tree_interaction_v12"
        / dataset
    )
    events = pd.read_csv(relation_dir / "all_displayed_interaction_events_v12.csv")
    roots = pd.read_csv(
        project
        / "NicheForest_v7_4_6_all7_reproduction_bundle"
        / "data"
        / dataset
        / "selected_root_clusters.csv"
    )["root_id"].astype(str).tolist()
    trajectory_map = ROOT_TRAJECTORIES[dataset]
    rows: list[dict[str, Any]] = []
    for event in events.to_dict(orient="records"):
        pair_a = int(float(event["pair_a"]))
        pair_b = int(float(event["pair_b"]))
        if pair_a == pair_b:
            raise ValueError(f"{dataset}: same-tree event survived filtering")
        root_a = roots[pair_a]
        root_b = roots[pair_b]
        trajectory_a = trajectory_map[root_a]
        trajectory_b = trajectory_map[root_b]
        contexts = []
        for field in ["source", "target", "node_id"]:
            context = node_context(meta_context, event.get(field))
            if context is not None:
                contexts.append(context)
        unique_contexts = []
        seen = set()
        for context in contexts:
            key = (context["cluster"], context["cluster_label"], context["state_label"])
            if key not in seen:
                seen.add(key)
                unique_contexts.append(context)
        if unique_contexts:
            local_clusters = "|".join(context["cluster"] for context in unique_contexts)
            local_labels = "|".join(context["cluster_label"] for context in unique_contexts)
            local_states = "|".join(context["state_label"] for context in unique_contexts)
            local_context = "；".join(
                f"{context['cluster']} {context['cluster_label']} / {context['state_label']}"
                for context in unique_contexts
            )
            min_cluster_purity = min(context["cluster_purity"] for context in unique_contexts)
        else:
            local_clusters = local_labels = local_states = ""
            local_context = "局部 cluster 未解析"
            min_cluster_purity = np.nan
        kind = str(event["kind"])
        event.update(
            {
                "dataset": dataset,
                "root_a": root_a,
                "root_b": root_b,
                "trajectory_a": trajectory_a,
                "trajectory_b": trajectory_b,
                "local_clusters": local_clusters,
                "local_cluster_labels": local_labels,
                "local_state_labels": local_states,
                "local_context": local_context,
                "min_metacell_cluster_purity": min_cluster_purity,
                "biological_interpretation": relation_interpretation(
                    kind, local_context, trajectory_a, trajectory_b
                ),
                "interpretation_boundary": (
                    "structural context only; promotion/inhibition are not molecular activation/suppression, "
                    "and collision is not physical cell collision"
                ),
            }
        )
        rows.append(event)
    annotation_columns = [
        "dataset",
        "root_a",
        "root_b",
        "trajectory_a",
        "trajectory_b",
        "local_clusters",
        "local_cluster_labels",
        "local_state_labels",
        "local_context",
        "min_metacell_cluster_purity",
        "biological_interpretation",
        "interpretation_boundary",
    ]
    annotated = pd.DataFrame(
        rows,
        columns=list(events.columns)
        + [column for column in annotation_columns if column not in events.columns],
    )
    annotated.to_csv(
        relation_dir / "cross_tree_interaction_events_biology.csv.gz",
        index=False,
        encoding="utf-8-sig",
        compression="gzip",
    )
    return annotated


def build_hotspots(events: pd.DataFrame) -> pd.DataFrame:
    # A tree pair represents the same biological interface regardless of the
    # order in which the legacy event table emitted its two roots.  Canonicalise
    # the pair only for hotspot aggregation; the complete event-level table
    # retains the original orientation for auditability.
    grouped_events = events.copy()
    swap_mask = grouped_events["root_a"].astype(str) > grouped_events["root_b"].astype(str)
    if swap_mask.any():
        root_a = grouped_events.loc[swap_mask, "root_a"].copy()
        trajectory_a = grouped_events.loc[swap_mask, "trajectory_a"].copy()
        grouped_events.loc[swap_mask, "root_a"] = grouped_events.loc[swap_mask, "root_b"].to_numpy()
        grouped_events.loc[swap_mask, "root_b"] = root_a.to_numpy()
        grouped_events.loc[swap_mask, "trajectory_a"] = grouped_events.loc[swap_mask, "trajectory_b"].to_numpy()
        grouped_events.loc[swap_mask, "trajectory_b"] = trajectory_a.to_numpy()
    group_cols = [
        "dataset",
        "kind",
        "root_a",
        "root_b",
        "trajectory_a",
        "trajectory_b",
        "local_clusters",
        "local_cluster_labels",
        "local_state_labels",
    ]
    hotspots = (
        grouped_events.groupby(group_cols, dropna=False, sort=False)
        .agg(
            n_events=("score", "size"),
            mean_score=("score", "mean"),
            max_score=("score", "max"),
            event_levels=("event_level", lambda values: "|".join(sorted(set(map(str, values))))),
            median_metacell_cluster_purity=("min_metacell_cluster_purity", "median"),
        )
        .reset_index()
    )
    hotspots["biological_summary"] = hotspots.apply(
        lambda row: relation_interpretation(
            str(row["kind"]),
            f"{row['local_clusters']} {row['local_cluster_labels']} / {row['local_state_labels']}",
            str(row["trajectory_a"]),
            str(row["trajectory_b"]),
        ),
        axis=1,
    )
    return hotspots.sort_values(
        ["dataset", "kind", "n_events", "max_score"],
        ascending=[True, True, False, False],
    )


def write_report(
    outdir: Path,
    cluster_table: pd.DataFrame,
    events: pd.DataFrame,
    hotspots: pd.DataFrame,
    component_overlap: pd.DataFrame,
) -> None:
    lines = [
        "# all7 代表轨迹 component 间 collision / promotion / inhibition 生物学解释",
        "",
        "## 判定边界",
        "",
        "- 分析范围与正式方向 overview 完全一致：每个 root 仅使用该图实际展示的代表性 component。",
        "- edge 事件要求同一条最终 MST 边被两个展示 component 共同保留；node 事件要求同一最终节点同时属于二者。",
        "- 第二棵树由最终 shared-edge/shared-node 支持确定，不再由端点 maximal soft membership 推断。",
        "- 单 root、pair 缺失、同 root、未展示 component 及缺少双树结构支持的事件全部排除。",
        "- collision 表示两个 root 在同一节点/边具有共享 membership 或结构重叠，不等于细胞发生物理碰撞。",
        "- promotion 是 collision/共享支持内部的结构深度一致子型，不等于分子激活或因果促进。",
        "- inhibition 表示共享邻域中的 membership 或结构深度不对称，不等于配体-受体抑制。",
        "- cluster 标签由当前 cell-cluster mapping、原始 h5ad、marker panel 和正式 compartment 共同生成；marker 不足时仅报告大类。",
        "",
        "## 总体统计",
        "",
        f"- cluster 数：{len(cluster_table)}；marker-supported：{int((cluster_table.label_status == 'marker_supported').sum())}；正式轨迹证据校正的 root cluster：{int((cluster_table.label_status == 'formal_trajectory_supported_override').sum())}；仅大类：{int((cluster_table.label_status == 'compartment_only').sum())}。",
        f"- 严格代表-component 间事件：{len(events)}；collision={int((events.kind == 'collision').sum())}，promotion={int((events.kind == 'promotion').sum())}，inhibition={int((events.kind == 'inhibition').sum())}。",
        "",
    ]
    for dataset in DATASETS:
        ds_events = events[events.dataset == dataset]
        ds_hotspots = hotspots[hotspots.dataset == dataset]
        lines += [
            f"## {dataset}",
            "",
            (
                f"跨树事件 {len(ds_events)} 条：collision={int((ds_events.kind == 'collision').sum())}，"
                f"promotion={int((ds_events.kind == 'promotion').sum())}，"
                f"inhibition={int((ds_events.kind == 'inhibition').sum())}。"
            ),
            "",
            "### 展示轨迹 component 的精确结构重叠",
            "",
        ]
        for row in component_overlap[component_overlap.dataset == dataset].itertuples(
            index=False
        ):
            lines.append(
                f"- {row.root_a}(component {row.component_a}) ↔ "
                f"{row.root_b}(component {row.component_b})："
                f"shared nodes={row.n_shared_nodes}，shared edges={row.n_shared_edges}，"
                f"正式关系事件={row.n_relation_events}。"
            )
        lines.append("")
        for kind, title in [
            ("collision", "Collision：共享生态位/状态汇聚"),
            ("promotion", "Promotion：共享空间中的协同/平行过程"),
            ("inhibition", "Inhibition：共享邻域中的状态分区/竞争性排他"),
        ]:
            lines += [f"### {title}", ""]
            subset = ds_hotspots[ds_hotspots.kind == kind].head(8)
            if subset.empty:
                lines += ["无达到正式显示阈值的跨树事件。", ""]
                continue
            for row in subset.itertuples(index=False):
                lines.append(
                    f"- {row.root_a} ↔ {row.root_b}；{row.local_clusters}："
                    f"{row.local_cluster_labels} / {row.local_state_labels}；"
                    f"事件数={row.n_events}，max score={row.max_score:.3f}。"
                )
                lines.append(f"  - {row.biological_summary}")
            lines.append("")
    (outdir / "ALL7_CROSS_TREE_RELATION_BIOLOGICAL_REPORT.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+", default=DATASETS)
    args = parser.parse_args()
    project = args.project_root.resolve()
    outdir = (
        project
        / "outputs"
        / "CB_figure_v7_4_7_FINAL_legacy_code_rebuild"
        / "04_tree_tree_interaction_v12"
        / "biological_interpretation"
    )
    outdir.mkdir(parents=True, exist_ok=True)

    requested = DATASETS if args.datasets == ["all"] else args.datasets
    unknown = sorted(set(requested) - set(DATASETS))
    if unknown:
        raise ValueError(f"Unknown datasets: {unknown}")
    for dataset in requested:
        print(f"[RUN] cluster labels and relation biology: {dataset}", flush=True)
        cluster_table, meta_context = annotate_clusters(project, dataset)
        cluster_table.to_csv(
            outdir / f"{dataset}_cluster_biological_labels.csv",
            index=False,
            encoding="utf-8-sig",
        )
        annotate_events(project, dataset, cluster_table, meta_context)

    cluster_paths = {
        dataset: outdir / f"{dataset}_cluster_biological_labels.csv"
        for dataset in DATASETS
    }
    event_paths = {
        dataset: (
            project
            / "outputs"
            / "CB_figure_v7_4_7_FINAL_legacy_code_rebuild"
            / "04_tree_tree_interaction_v12"
            / dataset
            / "cross_tree_interaction_events_biology.csv.gz"
        )
        for dataset in DATASETS
    }
    missing = [
        dataset
        for dataset in DATASETS
        if not cluster_paths[dataset].exists() or not event_paths[dataset].exists()
    ]
    if missing:
        print(f"[PARTIAL] waiting for datasets: {', '.join(missing)}", flush=True)
        return
    all_clusters = pd.concat(
        [pd.read_csv(cluster_paths[dataset]) for dataset in DATASETS],
        ignore_index=True,
    )
    all_events = pd.concat(
        [pd.read_csv(event_paths[dataset]) for dataset in DATASETS],
        ignore_index=True,
    )
    filter_audit_rows = []
    for dataset in DATASETS:
        ds_events = all_events[all_events.dataset == dataset]
        source_text = (
            project
            / "outputs"
            / "CB_figure_v7_4_7_FINAL_legacy_code_rebuild"
            / "04_tree_tree_interaction_v12"
            / dataset
            / "source_tables.txt"
        ).read_text(encoding="utf-8")
        def source_metric(name: str) -> int | Any:
            match = re.search(
                rf"^{re.escape(name)}:\s*(\d+)\s*$",
                source_text,
                re.MULTILINE,
            )
            return int(match.group(1)) if match else pd.NA

        filter_audit_rows.append(
            {
                "dataset": dataset,
                "n_strict_displayed_component_events": len(ds_events),
                "n_pair_missing": int(ds_events[["pair_a", "pair_b"]].isna().any(axis=1).sum()),
                "n_same_root_pair": int((ds_events["pair_a"] == ds_events["pair_b"]).sum()),
                "n_distinct_root_pair": int(
                    (
                        ds_events[["pair_a", "pair_b"]].notna().all(axis=1)
                        & (ds_events["pair_a"] != ds_events["pair_b"])
                    ).sum()
                ),
                "n_raw_relation_channel_events": source_metric(
                    "n_raw_relation_channel_events"
                ),
                "n_edge_events_outside_selected_root_component": source_metric(
                    "n_edge_events_outside_selected_root_component"
                ),
                "n_edge_events_without_exact_shared_edge": source_metric(
                    "n_edge_events_without_exact_shared_edge"
                ),
                "n_node_events_without_exact_shared_node": source_metric(
                    "n_node_events_without_exact_shared_node"
                ),
                "status": (
                    "PASS"
                    if (
                        ds_events[["pair_a", "pair_b"]].isna().any(axis=1).sum() == 0
                        and (ds_events["pair_a"] == ds_events["pair_b"]).sum() == 0
                    )
                    else "FAIL"
                ),
            }
        )
    pd.DataFrame(filter_audit_rows).to_csv(
        outdir / "ALL7_CROSS_TREE_FILTER_AUDIT.csv",
        index=False,
        encoding="utf-8-sig",
    )
    overlap_rows = []
    for dataset in DATASETS:
        display_audit = pd.read_csv(
            project
            / "outputs"
            / "CB_figure_v7_4_7_FINAL_legacy_code_rebuild"
            / "06_final_exact_anchor_direction_v3"
            / dataset
            / "DISPLAY_SEGMENT_DIRECTION_AUDIT.csv"
        )
        selected = (
            display_audit.loc[
                display_audit["figure"].astype(str).eq("overview"),
                ["root_cluster", "component_id"],
            ]
            .drop_duplicates()
            .copy()
        )
        selected["root_cluster"] = selected["root_cluster"].astype(str)
        selected["component_id"] = pd.to_numeric(
            selected["component_id"], errors="raise"
        ).astype(int)
        mst = pd.read_csv(
            project
            / "outputs"
            / "v7_4_7_0_all7_relation_aware_FINAL"
            / "trees"
            / dataset
            / "COMPONENT_MST_EDGES.csv"
        )
        node_sets = {}
        edge_sets = {}
        component_ids = {}
        for item in selected.itertuples(index=False):
            root = str(item.root_cluster)
            component_id = int(item.component_id)
            edges = mst.loc[
                mst["root_cluster"].astype(str).eq(root)
                & pd.to_numeric(mst["component_id"], errors="coerce").eq(component_id),
                ["source", "target"],
            ].astype(int)
            node_sets[root] = set(edges.to_numpy().ravel())
            edge_sets[root] = {
                tuple(sorted((int(source), int(target))))
                for source, target in edges.itertuples(index=False, name=None)
            }
            component_ids[root] = component_id
        ds_events = all_events[all_events.dataset == dataset]
        for root_a, root_b in combinations(selected["root_cluster"].tolist(), 2):
            pair_events = ds_events[
                ds_events.apply(
                    lambda row: {str(row["root_a"]), str(row["root_b"])}
                    == {root_a, root_b},
                    axis=1,
                )
            ]
            overlap_rows.append(
                {
                    "dataset": dataset,
                    "root_a": root_a,
                    "component_a": component_ids[root_a],
                    "root_b": root_b,
                    "component_b": component_ids[root_b],
                    "n_shared_nodes": len(node_sets[root_a] & node_sets[root_b]),
                    "n_shared_edges": len(edge_sets[root_a] & edge_sets[root_b]),
                    "n_relation_events": len(pair_events),
                    "status": (
                        "NO_STRUCTURAL_OVERLAP"
                        if not (node_sets[root_a] & node_sets[root_b])
                        else "STRUCTURAL_OVERLAP"
                    ),
                }
            )
    component_overlap = pd.DataFrame(overlap_rows)
    component_overlap.to_csv(
        outdir / "ALL7_DISPLAYED_COMPONENT_OVERLAP_AUDIT.csv",
        index=False,
        encoding="utf-8-sig",
    )
    hotspots = build_hotspots(all_events)
    all_clusters.to_csv(
        outdir / "ALL7_CLUSTER_BIOLOGICAL_LABELS.csv", index=False, encoding="utf-8-sig"
    )
    all_events.to_csv(
        outdir / "ALL7_CROSS_TREE_INTERACTION_EVENTS_BIOLOGY.csv.gz",
        index=False,
        encoding="utf-8-sig",
        compression="gzip",
    )
    hotspots.to_csv(
        outdir / "ALL7_CROSS_TREE_RELATION_HOTSPOTS.csv",
        index=False,
        encoding="utf-8-sig",
    )
    write_report(outdir, all_clusters, all_events, hotspots, component_overlap)
    print(
        f"[DONE] clusters={len(all_clusters)} events={len(all_events)} hotspots={len(hotspots)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
