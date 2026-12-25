"""
粗粒度细胞类型合并模块
━━━━━━━━━━━━━━━━━━━━━━
将 Stage 3 的细碎 cell_name (可能 400+ 种) 合并为 ~15 种大类,
在粗粒度上做空间纠偏, 稳定性远高于细粒度.

合并策略: 关键词匹配 + 优先级规则
  - 同一个 cell_name 可能匹配多个大类的关键词 → 取优先级最高的
  - 未匹配的归入 "Other"
"""
import re
import numpy as np
import pandas as pd
import anndata as ad
from typing import Dict, List, Optional, Tuple


# ============================================================
# 粗粒度大类定义
# key: 大类名称 (用于最终注释)
# keywords: 匹配 cell_name 的关键词列表 (不区分大小写)
# priority: 当一个 cell_name 匹配多个大类时, 取 priority 最高的
# ============================================================
COARSE_CATEGORIES: List[Dict] = [
    # ---- 肿瘤/上皮 (最高优先级, 因为 "Cancer" 关键词容易和别的交叉) ----
    {
        "name": "Tumor_Epithelial",
        "display": "Tumor/Epithelial",
        "keywords": ["cancer cell", "cancer stem", "adenocarcinoma", "carcinoma",
                      "squamous cell", "tumor cell", "neoplastic",
                      "epithelial", "epitheli"],
        "priority": 10,
    },
    # ---- T 细胞 ----
    {
        "name": "T_cell",
        "display": "T cell",
        "keywords": ["t cell", "t-cell", "tcell", "treg", "regulatory t",
                      "cd4", "cd8", "th1", "th2", "th17", "t helper",
                      "cytotoxic t", "gamma delta t", "gd t", "αβ t",
                      "naive t", "memory t", "effector t",
                      "follicular helper t", "tfh",
                      "dysfunctional t", "exhausted t",
                      "nkt", "natural killer t"],
        "priority": 9,
    },
    # ---- B 细胞 ----
    {
        "name": "B_cell",
        "display": "B cell",
        "keywords": ["b cell", "b-cell", "bcell", "plasma cell", "plasmablast",
                      "follicular b", "naive b", "memory b", "germinal center b",
                      "marginal zone b", "b1 cell", "regulatory b",
                      "plasmocyte", "plasma"],
        "priority": 8,
    },
    # ---- 髓系 (巨噬/单核/DC) ----
    {
        "name": "Myeloid",
        "display": "Myeloid",
        "keywords": ["macrophage", "monocyte", "dendritic cell", "dendritic",
                      "m1 macrophage", "m2 macrophage", "m1", "m2",
                      "kupffer", "microglia", "microglial",
                      "osteoclast", "histiocyte",
                      "myeloid", "granulocyte", "myelomonocytic",
                      "mdsc", "myeloid-derived suppressor"],
        "priority": 7,
    },
    # ---- NK 细胞 ----
    {
        "name": "NK_cell",
        "display": "NK cell",
        "keywords": ["natural killer cell", "nk cell", "nk-cell",
                      "nk-like", "nk like", "innate lymphoid"],
        "priority": 9,  # 高优先级, 避免 NKT 被分到 Myeloid
    },
    # ---- 中性粒细胞 ----
    {
        "name": "Neutrophil",
        "display": "Neutrophil",
        "keywords": ["neutrophil", "granulocyte"],
        "priority": 7,
    },
    # ---- 肥大细胞 ----
    {
        "name": "Mast_cell",
        "display": "Mast cell",
        "keywords": ["mast cell", "mast-cell"],
        "priority": 7,
    },
    # ---- 嗜酸/嗜碱 ----
    {
        "name": "Eosinophil_Basophil",
        "display": "Eosinophil/Basophil",
        "keywords": ["eosinophil", "basophil"],
        "priority": 7,
    },
    # ---- 成纤维/CAF ----
    {
        "name": "Fibroblast",
        "display": "Fibroblast/CAF",
        "keywords": ["fibroblast", "caf", "cancer-associated fibroblast",
                      "myofibroblast", "myofibro", "activated fibroblast",
                      "stromal fibroblast", "interstitial fibroblast"],
        "priority": 6,
    },
    # ---- 内皮 ----
    {
        "name": "Endothelial",
        "display": "Endothelial",
        "keywords": ["endothelial", "vascular", "lymphatic endothelial",
                      "arterial", "venous", "capillary", "tip cell",
                      "pan-endothelial"],
        "priority": 6,
    },
    # ---- 周细胞 / 平滑肌 ----
    {
        "name": "Pericyte_SMC",
        "display": "Pericyte/SMC",
        "keywords": ["pericyte", "smooth muscle", "myocyte", "vascular smooth",
                      "mesangial"],
        "priority": 5,
    },
    # ---- 干/祖细胞 ----
    {
        "name": "Stem_Progenitor",
        "display": "Stem/Progenitor",
        "keywords": ["stem cell", "progenitor", "precursor", "stem-like",
                      "cancer stem", "mesenchymal stem"],
        "priority": 4,  # 低优先级, 因为 cancer stem 应归 Tumor
    },
    # ---- 间充质 ----
    {
        "name": "Mesenchymal",
        "display": "Mesenchymal",
        "keywords": ["mesenchymal", "stromal cell", "stroma"],
        "priority": 3,
    },
    # ---- 脂肪 ----
    {
        "name": "Adipocyte",
        "display": "Adipocyte",
        "keywords": ["adipocyte", "adipose", "fat cell", "lipoblast",
                      "preadipocyte"],
        "priority": 5,
    },
    # ---- 正常上皮（通用，非肿瘤） ----
    {
        "name": "Epithelial",
        "display": "Epithelial",
        "keywords": ["ciliated", "club cell", "clara cell", "alveolar",
                      "pneumocyte", "basal cell", "goblet", "ionocyte",
                      "tuft cell", "brush cell", "secretory cell",
                      "neuroendocrine", "type i", "type ii",
                      "at1", "at2", "at i", "at ii",
                      "luminal", "basal-like", "myoepithelial", "ductal",
                      "lobular", "acinar",
                      "hepat", "cholangiocyte", "renal tubular",
                      "prostate", "colon epith", "gastric epith",
                      "urothelial", "transitional epith"],
        "priority": 5,
    },
    # ---- 免疫杂项 ----
    {
        "name": "Immune_Other",
        "display": "Immune (other)",
        "keywords": ["immune cell", "lymphocyte", "leukocyte",
                      "antigen-presenting", "apc"],
        "priority": 2,
    },
]


def merge_to_coarse(
    adata: ad.AnnData,
    fine_col: str = "cell_type_preliminary",
    add_columns: bool = True,
) -> Tuple[ad.AnnData, Dict[str, str]]:
    """
    将细粒度 cell_name 合并为粗粒度大类.

    Args:
        adata: 含 fine_col 列的 AnnData
        fine_col: 细粒度注释列名
        add_columns: 是否在 adata.obs 中添加新列

    Returns:
        adata: 添加了粗粒度列的 AnnData
        mapping: {fine_name: coarse_name} 映射字典
    """
    print("[Coarse Merge] 粗粒度细胞类型合并")

    fine_labels = adata.obs[fine_col].astype(str).values
    unique_fine = set(fine_labels)

    # ---- 1. 构建 映射 ----
    mapping: Dict[str, str] = {}

    for fine_name in unique_fine:
        lower = fine_name.lower()
        best_cat = "Other"
        best_priority = -1

        for cat in COARSE_CATEGORIES:
            for kw in cat["keywords"]:
                if kw in lower:
                    if cat["priority"] > best_priority:
                        best_priority = cat["priority"]
                        best_cat = cat["name"]
                    break  # 一个大类只需匹配一个关键词

        mapping[fine_name] = best_cat

    # ---- 2. 应用映射 ----
    coarse_labels = [mapping.get(l, "Other") for l in fine_labels]

    if add_columns:
        adata.obs["cell_type_coarse"] = pd.Categorical(coarse_labels)

        # 同时记录映射关系
        mapping_df = pd.DataFrame(
            [{"fine": k, "coarse": v} for k, v in sorted(mapping.items())]
        )
        adata.uns["coarse_mapping"] = mapping_df

    # ---- 3. 统计 ----
    coarse_series = pd.Series(coarse_labels)
    print(f"  细粒度类型数: {len(unique_fine)}")
    print(f"  粗粒度类型数: {coarse_series.nunique()}")
    print(f"\n  粗粒度分布:")
    for ct, cnt in coarse_series.value_counts().items():
        pct = cnt / len(coarse_labels) * 100
        print(f"    {ct}: {cnt} ({pct:.1f}%)")

    # ---- 4. 打印映射表 ----
    print(f"\n  映射表 (fine → coarse):")
    # 按粗粒度分组打印
    coarse_to_fine: Dict[str, List[str]] = {}
    for fine, coarse in sorted(mapping.items()):
        coarse_to_fine.setdefault(coarse, []).append(fine)
    for coarse in sorted(coarse_to_fine.keys()):
        fines = coarse_to_fine[coarse]
        if coarse == "Other":
            print(f"    [{coarse}] ({len(fines)} 种): {', '.join(fines[:10])}{'...' if len(fines)>10 else ''}")
        else:
            print(f"    [{coarse}] ({len(fines)} 种): {', '.join(fines[:5])}{'...' if len(fines)>5 else ''}")

    return adata, mapping
