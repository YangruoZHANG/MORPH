"""
Stage 1: CSV 清洗与优先级分层
━━━━━━━━━━━━━━━━━━━━━━━━━━━━
输入: CellMarker xlsx 文件路径
输出: 清洗后的 marker 字典 {cell_name: {Symbol: max_priority_weight}}

处理逻辑:
1. 读取 xlsx
2. 按 tissue / cancer_type 过滤（可选）
3. 按 marker_source 分配优先级权重
4. 按 cell_name 聚合，每个 cell_name 收集所有 unique Symbol 及其最高优先级
5. 计算 marker 特异性: 一个 Symbol 只标记少数 cell_type → 高特异性
"""
import pandas as pd
import numpy as np
import os
from typing import Dict, Optional
from .config import PipelineConfig


def run_stage1(
    xlsx_path: str,
    config: PipelineConfig,
    sheet_name: str = "human",
) -> Dict[str, Dict[str, float]]:
    """
    Stage 1 主函数

    Returns:
        marker_dict: {cell_name: {Symbol: priority_weight}}
        其中 priority_weight = source_priority * specificity_factor
    """
    print("[Stage 1] CSV 清洗与优先级分层")
    print(f"  读取: {xlsx_path}")

    # ---- 0. 文件格式校验 ----
    ext = os.path.splitext(xlsx_path)[1].lower()
    if ext in (".h5ad", ".hdf5"):
        raise ValueError(
            f"❌ 传入的是 h5ad 文件 ({xlsx_path})，但 Stage 1 需要 xlsx/xls/csv 格式的 marker 数据库。\n"
            f"   请检查 --xlsx 和 --h5ad 参数是否传反了。\n"
            f"   正确用法: --xlsx marker数据库.xlsx --h5ad 表达数据.h5ad"
        )
    if ext not in (".xlsx", ".xls", ".csv"):
        print(f"  ⚠ 文件扩展名为 {ext}，尝试按 Excel 读取...")

    # ---- 1. 读取 ----
    if ext == ".csv":
        df = pd.read_csv(xlsx_path)
    else:
        df = pd.read_excel(xlsx_path, sheet_name=sheet_name, engine="openpyxl")
    print(f"  原始记录数: {len(df)}")

    # ---- 2. 过滤 (tissue OR cancer_type, 取并集) ----
    tissue_mask = pd.Series(True, index=df.index)
    cancer_mask = pd.Series(True, index=df.index)

    if config.tissue_filter is not None:
        tissue_mask = df["tissue_type"].isin(config.tissue_filter)
    if config.cancer_type_filter is not None:
        cancer_mask = df["cancer_type"].isin(config.cancer_type_filter)

    if config.tissue_filter is not None or config.cancer_type_filter is not None:
        df = df[tissue_mask | cancer_mask]
        print(f"  过滤后 (tissue OR cancer_type): {len(df)}")

    # 去除 Symbol 为 NaN 的行
    df = df.dropna(subset=["Symbol"])
    df["Symbol"] = df["Symbol"].astype(str).str.strip().str.upper()
    df["cell_name"] = df["cell_name"].astype(str).str.strip()

    # 去除空或无效的 Symbol
    df = df[df["Symbol"] != ""]
    print(f"  有效记录数 (去空Symbol): {len(df)}")

    # ---- 3. 优先级权重 ----
    df["priority_weight"] = df["marker_source"].map(config.source_priority).fillna(1)

    # ---- 4. 按 cell_name 聚合 ----
    # 对每个 (cell_name, Symbol) 取最高优先级
    agg = (
        df.groupby(["cell_name", "Symbol"])["priority_weight"]
        .max()
        .reset_index()
    )
    print(f"  聚合后 (cell_name, Symbol) 对数: {len(agg)}")
    print(f"  cell_name 种类: {agg['cell_name'].nunique()}")
    print(f"  Symbol 种类: {agg['Symbol'].nunique()}")

    # ---- 5. Marker 特异性 ----
    if config.use_specificity_weight:
        # 一个 Symbol 被多少种 cell_name 使用 → 越少越特异
        symbol_n_celltypes = agg.groupby("Symbol")["cell_name"].nunique().to_dict()
        max_n = max(symbol_n_celltypes.values()) if symbol_n_celltypes else 1

        # specificity_factor: 1.0 (最特异, 只标记1种) → 接近 0 (最不特异, 标记很多种)
        # 使用 log 衰减，避免过于激进
        agg["specificity_factor"] = agg["Symbol"].map(
            lambda s: 1.0 / (1.0 + np.log1p(symbol_n_celltypes.get(s, 1) - 1))
        )

        # 最终权重 = source_priority × specificity
        agg["final_weight"] = agg["priority_weight"] * agg["specificity_factor"]
    else:
        agg["final_weight"] = agg["priority_weight"]

    # ---- 6. 构建 marker_dict ----
    marker_dict: Dict[str, Dict[str, float]] = {}
    for _, row in agg.iterrows():
        cn = row["cell_name"]
        sym = row["Symbol"]
        w = row["final_weight"]
        if cn not in marker_dict:
            marker_dict[cn] = {}
        # 取同一 Symbol 不同来源的最高权重 (已在 agg 中取 max)
        if sym not in marker_dict[cn] or w > marker_dict[cn][sym]:
            marker_dict[cn][sym] = w

    # ---- 7. 过滤 marker 数过少的细胞类型 ----
    if config.min_markers_for_celltype > 1:
        before = len(marker_dict)
        marker_dict = {
            cn: markers
            for cn, markers in marker_dict.items()
            if len(markers) >= config.min_markers_for_celltype
        }
        print(f"  过滤 marker < {config.min_markers_for_celltype} 的细胞类型: {before} → {len(marker_dict)}")

    # ---- 8. 统计报告 ----
    total_markers = sum(len(v) for v in marker_dict.values())
    print(f"  最终: {len(marker_dict)} 种细胞类型, {total_markers} 个 (cell_name, Symbol) 对")
    _print_top_celltypes(marker_dict, n=10)

    return marker_dict


def _print_top_celltypes(marker_dict: Dict[str, Dict[str, float]], n: int = 10):
    """打印 marker 最丰富的 top-N 细胞类型"""
    sorted_ct = sorted(marker_dict.items(), key=lambda x: len(x[1]), reverse=True)
    print(f"  Top-{n} cell_name by marker count:")
    for cn, markers in sorted_ct[:n]:
        print(f"    {cn}: {len(markers)} markers")
