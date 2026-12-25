"""
Spatial Cell Annotator — 空间转录组细胞注释 Pipeline
六阶段: CSV清洗 → 基因匹配 → 加权打分 → 空间纠偏(粗粒度) → 可视化 → 导出
"""

from .stage1_clean import run_stage1
from .stage2_match import run_stage2
from .stage3_score import run_stage3
from .stage4_correct import run_stage4
from .stage5_visualize import run_stage5
from .stage6_export import run_stage6
from .coarse_merge import merge_to_coarse

__all__ = [
    "run_stage1", "run_stage2", "run_stage3",
    "run_stage4", "run_stage5", "run_stage6",
    "merge_to_coarse",
]
