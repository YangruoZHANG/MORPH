#!/usr/bin/env python3
"""
Spatial Cell Annotator — 主入口
=================================
六阶段空间转录组细胞注释 Pipeline

用法:
    python run_pipeline.py \
        --xlsx Cell_marker_Human.xlsx \
        --h5ad data.h5ad \
        --output ./output \
        [--tissue Lung] \
        [--cancer-type "Lung cancer"] \
        [--k-neighbors 8] \
        [--confidence-high-markers 3]

阶段:
    1. CSV 清洗与优先级分层
    2. h5ad 数据预处理与基因名匹配
    3. 加权打分与初步细胞注释（初判）
    4. 空间邻域纠偏（解决"空间/表达碰撞"）
    5. 多维度可视化验证
    6. 结果导出（新 h5ad + 结构化报告）
"""
import argparse
import sys
import os
import time

# 确保 package 可导入
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from spatial_cell_annotator.config import PipelineConfig
from spatial_cell_annotator import (
    run_stage1, run_stage2, run_stage3,
    run_stage4, run_stage5, run_stage6,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Spatial Cell Annotator — 空间转录组细胞注释 Pipeline"
    )
    parser.add_argument("--xlsx", required=True, help="CellMarker xlsx 文件路径")
    parser.add_argument("--h5ad", required=True, help="输入 h5ad 文件路径")
    parser.add_argument("--output", default="./spatial_annotator_output", help="输出目录")
    parser.add_argument("--sheet", default="human", help="xlsx sheet 名称")

    # 过滤参数
    parser.add_argument("--tissue", nargs="*", default=None, help="组织过滤 (如 Lung)")
    parser.add_argument("--cancer-type", nargs="*", default=None, help="癌症类型过滤 (如 'Lung cancer')")

    # 匹配参数
    parser.add_argument("--no-alias", action="store_true", help="禁用别名消歧")
    parser.add_argument("--no-fuzzy", action="store_true", help="禁用模糊匹配")

    # 打分参数
    parser.add_argument("--confidence-high-markers", type=int, default=3, help="High 置信度最少 marker 数")
    parser.add_argument("--confidence-medium-markers", type=int, default=1, help="Medium 置信度最少 marker 数")
    parser.add_argument("--expr-quantile", type=float, default=0.25, help="表达量分位阈值")

    # 空间纠偏参数
    parser.add_argument("--k-neighbors", type=int, default=8, help="空间 KNN 邻居数")
    parser.add_argument("--consistency-threshold", type=float, default=0.25, help="空间一致性阈值")
    parser.add_argument("--neighbor-majority", type=float, default=0.5, help="邻居主流比例阈值")

    # 可视化
    parser.add_argument("--dpi", type=int, default=150, help="图片 DPI")

    # 运行控制
    parser.add_argument("--stage", type=int, default=None, help="只运行指定阶段 (1-6)")
    parser.add_argument("--skip-viz", action="store_true", help="跳过可视化 (Stage 5)")

    return parser.parse_args()


def main():
    args = parse_args()

    # ---- 构建配置 ----
    config = PipelineConfig(
        tissue_filter=args.tissue,
        cancer_type_filter=args.cancer_type,
        enable_alias_resolution=not args.no_alias,
        enable_fuzzy_match=not args.no_fuzzy,
        confidence_high_min_markers=args.confidence_high_markers,
        confidence_medium_min_markers=args.confidence_medium_markers,
        expression_quantile_threshold=args.expr_quantile,
        spatial_k_neighbors=args.k_neighbors,
        consistency_threshold=args.consistency_threshold,
        neighbor_majority_threshold=args.neighbor_majority,
        umap_dpi=args.dpi,
        output_dir=args.output,
    )

    print("=" * 60)
    print("  Spatial Cell Annotator")
    print("  空间转录组细胞注释 Pipeline")
    print("=" * 60)
    print(f"  输入 xlsx: {args.xlsx}")
    print(f"  输入 h5ad: {args.h5ad}")
    print(f"  输出目录:  {args.output}")
    if args.tissue:
        print(f"  组织过滤:  {args.tissue}")
    if args.cancer_type:
        print(f"  癌症过滤:  {args.cancer_type}")
    print("=" * 60)

    t_start = time.time()

    # ---- Stage 1 ----
    if args.stage is None or args.stage == 1:
        marker_dict = run_stage1(args.xlsx, config, sheet_name=args.sheet)
    else:
        print("[Stage 1] 跳过 (需从 Stage 1 开始运行)")
        return

    # ---- Stage 2 ----
    if args.stage is None or args.stage == 2:
        adata, matched_dict, match_report = run_stage2(args.h5ad, marker_dict, config)
    else:
        print("[Stage 2] 需要前置数据，请从 Stage 1 开始运行")
        return

    # ---- Stage 3 ----
    if args.stage is None or args.stage == 3:
        adata = run_stage3(adata, matched_dict, config)

    # ---- Stage 4 ----
    if args.stage is None or args.stage == 4:
        adata = run_stage4(adata, config)

    # ---- Stage 5 ----
    if args.stage is None or args.stage == 5:
        if not args.skip_viz:
            adata = run_stage5(adata, config)
        else:
            print("[Stage 5] 跳过可视化 (--skip-viz)")

    # ---- Stage 6 ----
    if args.stage is None or args.stage == 6:
        output_dir = run_stage6(adata, config, match_report=match_report)

    t_elapsed = time.time() - t_start
    print(f"\n{'=' * 60}")
    print(f"  Pipeline 完成! 耗时 {t_elapsed:.1f}s")
    print(f"  输出目录: {args.output}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
