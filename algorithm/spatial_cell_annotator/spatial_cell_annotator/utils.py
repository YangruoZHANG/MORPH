"""
工具函数 — 跨阶段共享
"""
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from typing import Dict, List, Set, Tuple, Optional


# ============================================================
# 常用蛋白名 → 基因标准 Symbol 映射表
# 空间转录组面板常用蛋白标记名 / 别名 / 历史名 → HGNC 标准 Symbol
# ============================================================
PROTEIN_ALIAS_TO_SYMBOL: Dict[str, str] = {
    # CD 系列
    "CD1a": "CD1A", "CD1b": "CD1B", "CD1c": "CD1C", "CD1d": "CD1D",
    "CD2": "CD2", "CD3": "CD3E", "CD3e": "CD3E", "CD3d": "CD3D",
    "CD4": "CD4", "CD5": "CD5", "CD6": "CD6", "CD7": "CD7",
    "CD8": "CD8A", "CD8a": "CD8A", "CD8b": "CD8B",
    "CD9": "CD9", "CD10": "MME", "CD11a": "ITGAL", "CD11b": "ITGAM",
    "CD11c": "ITGAX", "CD14": "CD14", "CD15": "FUT4",
    "CD16": "FCGR3A", "CD16a": "FCGR3A", "CD16b": "FCGR3B",
    "CD18": "ITGB2", "CD19": "CD19", "CD20": "MS4A1",
    "CD21": "CR2", "CD22": "CD22", "CD23": "FCER2",
    "CD24": "CD24", "CD25": "IL2RA", "CD26": "DPP4",
    "CD27": "CD27", "CD28": "CD28", "CD29": "ITGB1",
    "CD31": "PECAM1", "CD32": "FCGR2A", "CD33": "CD33",
    "CD34": "CD34", "CD35": "CR1", "CD36": "CD36",
    "CD38": "CD38", "CD40": "CD40", "CD41": "ITGA2B",
    "CD44": "CD44", "CD45": "PTPRC", "CD45RA": "PTPRC",
    "CD45RO": "PTPRC", "CD46": "CD46", "CD47": "CD47",
    "CD49b": "ITGA2", "CD49d": "ITGA4", "CD49f": "ITGA6",
    "CD52": "CD52", "CD54": "ICAM1", "CD55": "CD55",
    "CD56": "NCAM1", "CD57": "B3GAT1", "CD58": "CD58",
    "CD62L": "SELL", "CD62P": "SELP", "CD63": "CD63",
    "CD64": "FCGR1A", "CD66b": "CEACAM8", "CD66e": "CEACAM5",
    "CD68": "CD68", "CD69": "CD69", "CD71": "TFRC",
    "CD73": "NT5E", "CD74": "CD74", "CD79a": "CD79A",
    "CD79b": "CD79B", "CD80": "CD80", "CD86": "CD86",
    "CD90": "THY1", "CD91": "LRP1", "CD94": "KLRD1",
    "CD99": "CD99", "CD103": "ITGAE", "CD117": "KIT",
    "CD123": "IL3RA", "CD133": "PROM1", "CD135": "FLT3",
    "CD141": "THBD", "CD146": "MCAM", "CD151": "CD151",
    "CD163": "CD163", "CD164": "CD164", "CD166": "ALCAM",
    "CD200": "CD200", "CD204": "MSR1", "CD206": "MRC1",
    "CD209": "CD209", "CD244": "CD244", "CD274": "CD274",
    "CD279": "PDCD1", "CD314": "NKG2D",
    # 免疫检查点 / 功能标记
    "PD-1": "PDCD1", "PD1": "PDCD1", "PD-L1": "CD274",
    "PDL1": "CD274", "CTLA4": "CTLA4", "TIM3": "HAVCR2",
    "LAG3": "LAG3", "TIGIT": "TIGIT", "TIGIT": "TIGIT",
    "FOXP3": "FOXP3", "GZMB": "GZMB", "GZMA": "GZMA",
    "PRF1": "PRF1", "IFNG": "IFNG", "IL2RA": "IL2RA",
    # 巨噬细胞
    "CRIg": "VSIG4", "MR": "MRC1", "MannoseR": "MRC1",
    "CD163L1": "CD163L1", "MARCO": "MARCO",
    # 内皮 / 间质
    "vWF": "VWF", "VEGFR2": "KDR", "VEGFR1": "FLT1",
    "VEGFR3": "FLT4", "PDGFRa": "PDGFRA", "PDGFRb": "PDGFRB",
    "FAP": "FAP", "aSMA": "ACTA2", "SMA": "ACTA2",
    "Vimentin": "VIM", "Desmin": "DES",
    # 上皮 / 肿瘤
    "EPCAM": "EPCAM", "EpCAM": "EPCAM", "KRT5": "KRT5",
    "KRT8": "KRT8", "KRT18": "KRT18", "KRT19": "KRT19",
    "KRT20": "KRT20", "MUC1": "MUC1", "MUC2": "MUC2",
    "CEACAM5": "CEACAM5", "CEA": "CEACAM5",
    # 干细胞
    "ALDH1A1": "ALDH1A1", "ALDH1A3": "ALDH1A3",
    "OCT4": "POU5F1", "Nanog": "NANOG", "SOX2": "SOX2",
    "LGR5": "LGR5", "PROM1": "PROM1",
    # 肺特异
    "TTF1": "NKX2-1", "NapsinA": "NAPSA", "SFTP": "SFTPA1",
    "SCGB1A1": "SCGB1A1", "MUC5AC": "MUC5AC",
    # 其他常见别名
    "HLA-DR": "HLA-DRA", "HLADR": "HLA-DRA",
    "TCRVa7.2": "TRAV7", "TCRgd": "TRDC",
    "TCRv9": "TRGV9", "TCRVd2": "TRDV2",
    "GranzymeB": "GZMB", "Perforin": "PRF1",
    "Ki67": "MKI67", "MIB1": "MKI67",
    "Caspase3": "CASP3", "CleavedCasp3": "CASP3",
}


def resolve_alias(gene_name: str) -> str:
    """
    尝试将蛋白名/别名解析为标准 Gene Symbol。
    优先查 PROTEIN_ALIAS_TO_SYMBOL，否则原样返回（统一大写）。
    """
    upper = gene_name.strip().upper()
    # 先在别名表里查
    for alias, symbol in PROTEIN_ALIAS_TO_SYMBOL.items():
        if alias.upper() == upper:
            return symbol.upper()
    return upper


def build_spatial_knn(adata, k: int = 8, spatial_key: str = "spatial") -> Tuple[np.ndarray, np.ndarray]:
    """
    构建空间 KNN 图，返回 (distances, indices)。
    每行 i 的 indices[i] 是细胞 i 的 k 个最近邻索引（不含自身）。
    """
    coords = adata.obsm[spatial_key].astype(np.float64)
    tree = cKDTree(coords)
    # k+1 因为第一个是自身
    distances, indices = tree.query(coords, k=k + 1)
    # 去掉自身 (第0列)
    return distances[:, 1:], indices[:, 1:]


def compute_consistency(labels: np.ndarray, knn_indices: np.ndarray) -> np.ndarray:
    """
    计算每个细胞的空间邻域一致性。
    consistency_i = |{j ∈ KNN(i) : label_j == label_i}| / K
    """
    n = len(labels)
    k = knn_indices.shape[1]
    consistency = np.zeros(n, dtype=np.float64)
    for i in range(n):
        neighbor_labels = labels[knn_indices[i]]
        consistency[i] = np.sum(neighbor_labels == labels[i]) / k
    return consistency


def weighted_score(
    expr_vector: np.ndarray,
    marker_indices: np.ndarray,
    marker_weights: np.ndarray,
    expr_threshold: float = 0.0,
) -> float:
    """
    计算一个细胞对某细胞类型的加权得分。
    expr_vector: 细胞的表达向量 (n_genes,)
    marker_indices: 命中 marker 在 expr_vector 中的索引
    marker_weights: 每个 marker 的权重 (来源优先级)
    expr_threshold: 表达量低于此值视为未表达
    """
    if len(marker_indices) == 0:
        return 0.0
    expr_vals = expr_vector[marker_indices]
    hits = expr_vals > expr_threshold
    if not np.any(hits):
        return 0.0
    return float(np.sum(marker_weights[hits] * expr_vals[hits]) / np.sum(marker_weights))
