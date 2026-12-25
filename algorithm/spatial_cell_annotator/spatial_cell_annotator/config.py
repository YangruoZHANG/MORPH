"""
配置参数 — 所有可调参数集中管理
"""
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class PipelineConfig:
    """Pipeline 全局配置"""

    # ===== Stage 1: CSV 清洗 =====
    # marker_source 优先级权重 (越高越可信)
    source_priority: dict = field(default_factory=lambda: {
        "Experiment": 4,
        "Single-cell sequencing": 3,
        "Review": 2,
        "Company": 1,
    })
    # 过滤: 只保留这些组织 (None=不过滤)
    tissue_filter: Optional[List[str]] = None
    # 过滤: 只保留这些癌症类型 (None=不过滤, "Normal" 表示正常组织)
    cancer_type_filter: Optional[List[str]] = None
    # marker 最少出现次数 (在数据库中被不同 cell_name 引用的次数 < 此值则丢弃)
    marker_min_cell_types: int = 1

    # ===== Stage 2: 基因名匹配 =====
    # 是否启用别名消歧
    enable_alias_resolution: bool = True
    # 是否启用模糊匹配 (编辑距离)
    enable_fuzzy_match: bool = True
    # 模糊匹配最大编辑距离
    fuzzy_max_distance: int = 1
    # 匹配结果最少需要几个 marker 才考虑该细胞类型 (建议 ≥2, 1个marker无法判定)
    min_markers_for_celltype: int = 2

    # ===== Stage 3: 加权打分 =====
    # 置信度分级阈值
    confidence_high_min_markers: int = 3    # ≥3 个 marker 且有高优先级来源 → High
    confidence_medium_min_markers: int = 1  # 1-2 个 marker → Medium
    # High 置信度还要求至少一个来源优先级 ≥ 此值
    confidence_high_min_source_priority: int = 3
    # 打分时是否考虑 marker 在该细胞类型的特异性
    use_specificity_weight: bool = True
    # 表达量分位数阈值: marker 表达低于此分位数的细胞不计入该 marker 命中
    expression_quantile_threshold: float = 0.25

    # ===== Stage 4: 空间纠偏 =====
    # 空间最近邻数
    spatial_k_neighbors: int = 8
    # 一致性阈值: consistency < 此值触发纠偏审查
    consistency_threshold: float = 0.25
    # 仅对 Low/Medium 置信度触发纠偏 (High 置信度不纠偏)
    correct_only_below_high: bool = True
    # 生物学边界保护: 允许的合理跨界组合 (key=细胞类型, value=可以相邻的异质类型列表)
    biological_border_pairs: dict = field(default_factory=lambda: {
        "Macrophage": ["Cancer cell", "Epithelial cell", "Cancer stem cell"],
        "T cell": ["Cancer cell", "Epithelial cell", "Cancer stem cell", "B cell"],
        "B cell": ["T cell", "Cancer cell", "Plasma cell"],
        "Mast cell": ["Cancer cell", "Fibroblast", "Endothelial cell"],
        "Dendritic cell": ["T cell", "Macrophage", "Cancer cell"],
        "Endothelial cell": ["Fibroblast", "Cancer cell", "Macrophage"],
        "Fibroblast": ["Endothelial cell", "Cancer cell", "Cancer stem cell"],
        "Neutrophil": ["Macrophage", "Cancer cell"],
        "NK cell": ["T cell", "Cancer cell"],
        "Plasma cell": ["B cell", "Cancer cell"],
    })
    # 邻居主流比例阈值: 超过此比例的邻居属于同一类型才执行改标
    neighbor_majority_threshold: float = 0.5

    # ===== Stage 5: 可视化 =====
    # UMAP 分辨率
    umap_dpi: int = 150
    # 空间图缩放
    spatial_figscale: float = 1.0

    # ===== Stage 6: 导出 =====
    # 是否生成 PDF 报告
    generate_pdf_report: bool = False
    # 报告输出目录
    output_dir: str = "./spatial_annotator_output"
