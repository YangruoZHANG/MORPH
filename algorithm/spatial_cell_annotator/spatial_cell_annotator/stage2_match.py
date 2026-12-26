"""
Stage 2: h5ad 数据预处理与基因名匹配
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
输入: h5ad 文件路径 + Stage1 的 marker_dict
输出: matched_dict {cell_name: {matched_gene: weight}} + 匹配报告

三步匹配:
1. 精确匹配: h5ad.var_names vs marker_dict Symbol
2. 别名消歧: 通过 PROTEIN_ALIAS_TO_SYMBOL 解析蛋白名/历史别名
3. 模糊匹配: 编辑距离 ≤ 1 的近似匹配 (可选)
"""
import numpy as np
import pandas as pd
import anndata as ad
from typing import Dict, Tuple, Set, Optional
from .config import PipelineConfig
from .utils import resolve_alias


def run_stage2(
    h5ad_path: str,
    marker_dict: Dict[str, Dict[str, float]],
    config: PipelineConfig,
) -> Tuple[ad.AnnData, Dict[str, Dict[str, float]], Dict]:
    """
    Stage 2 主函数

    Returns:
        adata: 加载的 AnnData (已做基础预处理)
        matched_dict: {cell_name: {matched_gene_in_h5ad: weight}}
        match_report: 匹配统计报告 dict
    """
    print("[Stage 2] h5ad 数据预处理与基因名匹配")

    # ---- 0. 文件格式校验 ----
    import os
    ext = os.path.splitext(h5ad_path)[1].lower()
    if ext in (".xlsx", ".xls", ".csv"):
        raise ValueError(
            f"❌ 传入的是表格文件 ({h5ad_path})，但 Stage 2 需要 h5ad 格式的表达数据。\n"
            f"   请检查 --xlsx 和 --h5ad 参数是否传反了。\n"
            f"   正确用法: --xlsx marker数据库.xlsx --h5ad 表达数据.h5ad"
        )

    # ---- 1. 加载 h5ad ----
    adata = ad.read_h5ad(h5ad_path)
    print(f"  加载: {h5ad_path}")
    print(f"  细胞数: {adata.n_obs}, 基因数: {adata.n_vars}")

    # ---- 2. 基础预处理 ----
    # 确保 var_names 统一大写
    adata.var_names = adata.var_names.str.strip().str.upper()
    # 去重
    if adata.var_names.duplicated().any():
        print(f"  警告: var_names 有重复，保留首次出现")
        adata = adata[:, ~adata.var_names.duplicated()].copy()

    # 如果没有 raw，确保 X 可用
    if adata.X is None:
        raise ValueError("adata.X 为空，无法进行打分")

    h5ad_genes = set(adata.var_names)
    print(f"  h5ad 基因数 (去重后): {len(h5ad_genes)}")

    # ---- 3. 收集 marker_dict 中所有唯一 Symbol ----
    all_marker_symbols: Set[str] = set()
    for markers in marker_dict.values():
        all_marker_symbols.update(markers.keys())
    print(f"  marker_dict 中唯一 Symbol 数: {len(all_marker_symbols)}")

    # ---- 4. 三步匹配 ----
    # 4a. 精确匹配
    exact_matches = h5ad_genes & all_marker_symbols
    print(f"  精确匹配: {len(exact_matches)} 基因")

    # 4b. 别名消歧
    alias_matches: Dict[str, str] = {}  # {h5ad_gene: original_marker_symbol}
    if config.enable_alias_resolution:
        for marker_sym in all_marker_symbols - exact_matches:
            resolved = resolve_alias(marker_sym)
            if resolved in h5ad_genes and resolved != marker_sym:
                alias_matches[resolved] = marker_sym
        # 注意: resolved symbol 可能已经在 exact_matches 中
        # 只保留 resolved 后在 h5ad 中但原始 symbol 不在的
        print(f"  别名消歧匹配: {len(alias_matches)} 基因")

    # 4c. 模糊匹配
    fuzzy_matches: Dict[str, str] = {}  # {h5ad_gene: marker_symbol}
    if config.enable_fuzzy_match:
        from difflib import get_close_matches
        unmatched_markers = all_marker_symbols - exact_matches - set(alias_matches.values())
        for marker_sym in unmatched_markers:
            matches = get_close_matches(
                marker_sym, h5ad_genes - exact_matches - set(alias_matches.keys()),
                n=1, cutoff=0.85
            )
            if matches:
                fuzzy_matches[matches[0]] = marker_sym
        print(f"  模糊匹配: {len(fuzzy_matches)} 基因")

    # ---- 5. 构建匹配映射: h5ad_gene → marker_symbol → weight ----
    # 汇总所有匹配
    gene_to_marker: Dict[str, Tuple[str, str]] = {}  # h5ad_gene → (marker_symbol, match_type)
    for g in exact_matches:
        gene_to_marker[g] = (g, "exact")
    for g, orig in alias_matches.items():
        if g not in gene_to_marker:
            gene_to_marker[g] = (orig, "alias")
    for g, orig in fuzzy_matches.items():
        if g not in gene_to_marker:
            gene_to_marker[g] = (orig, "fuzzy")

    # ---- 6. 构建 matched_dict ----
    matched_dict: Dict[str, Dict[str, float]] = {}
    match_details: Dict[str, Dict[str, str]] = {}  # cell_name → {gene: match_type}

    for cell_name, markers in marker_dict.items():
        cell_matched = {}
        cell_details = {}
        for marker_sym, weight in markers.items():
            # 查找该 marker_sym 是否通过任何方式匹配到 h5ad 中的基因
            for h5ad_gene, (orig_sym, match_type) in gene_to_marker.items():
                if orig_sym == marker_sym:
                    # 模糊匹配降低权重
                    adjusted_weight = weight
                    if match_type == "alias":
                        adjusted_weight = weight * 0.9
                    elif match_type == "fuzzy":
                        adjusted_weight = weight * 0.7
                    cell_matched[h5ad_gene] = adjusted_weight
                    cell_details[h5ad_gene] = match_type
        if cell_matched:
            matched_dict[cell_name] = cell_matched
            match_details[cell_name] = cell_details

    # ---- 7. 过滤 marker 数不足的细胞类型 ----
    # 打印匹配 marker 数分布
    marker_counts = [len(m) for m in matched_dict.values()]
    if marker_counts:
        mc = pd.Series(marker_counts)
        print(f"  匹配 marker 数分布: median={mc.median():.0f}, mean={mc.mean():.1f}")
        for threshold in [1, 2, 3, 5, 10]:
            n_pass = sum(1 for c in marker_counts if c >= threshold)
            print(f"    ≥{threshold} markers: {n_pass} 种细胞类型")

    if config.min_markers_for_celltype > 1:
        before = len(matched_dict)
        matched_dict = {
            cn: m for cn, m in matched_dict.items()
            if len(m) >= config.min_markers_for_celltype
        }
        print(f"  过滤匹配 marker < {config.min_markers_for_celltype} 的细胞类型: {before} → {len(matched_dict)}")

    # ---- 8. 匹配报告 ----
    total_matched_genes = len(gene_to_marker)
    coverage = total_matched_genes / len(all_marker_symbols) * 100 if all_marker_symbols else 0

    match_report = {
        "h5ad_n_genes": len(h5ad_genes),
        "marker_db_n_symbols": len(all_marker_symbols),
        "exact_matches": len(exact_matches),
        "alias_matches": len(alias_matches),
        "fuzzy_matches": len(fuzzy_matches),
        "total_matched_genes": total_matched_genes,
        "coverage_pct": round(coverage, 1),
        "n_celltypes_with_match": len(matched_dict),
        "match_type_distribution": {
            "exact": sum(1 for _, (_, mt) in gene_to_marker.items() if mt == "exact"),
            "alias": sum(1 for _, (_, mt) in gene_to_marker.items() if mt == "alias"),
            "fuzzy": sum(1 for _, (_, mt) in gene_to_marker.items() if mt == "fuzzy"),
        },
    }

    print(f"\n  === 匹配报告 ===")
    print(f"  h5ad 基因数: {match_report['h5ad_n_genes']}")
    print(f"  数据库 Symbol 数: {match_report['marker_db_n_symbols']}")
    print(f"  精确匹配: {match_report['exact_matches']}")
    print(f"  别名匹配: {match_report['alias_matches']}")
    print(f"  模糊匹配: {match_report['fuzzy_matches']}")
    print(f"  总匹配基因: {match_report['total_matched_genes']} / {match_report['marker_db_n_symbols']} ({match_report['coverage_pct']}%)")
    print(f"  可注释细胞类型数: {match_report['n_celltypes_with_match']}")

    # 将匹配信息存入 adata.uns
    adata.uns["match_report"] = match_report
    adata.uns["match_details"] = match_details

    return adata, matched_dict, match_report
