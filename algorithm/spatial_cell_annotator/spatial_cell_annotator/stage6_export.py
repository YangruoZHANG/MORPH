"""
Stage 6: 结果导出 v2
━━━━━━━━━━━━━━━━━━
输入: adata (含所有注释列) + 匹配报告
输出:
  - annotated h5ad 文件
  - 结构化 Markdown 报告 (含注释质量指标)
  - 注释摘要 CSV

v2 改进:
- 新增注释质量核心指标 (不再仅报告基因覆盖率)
- 新增 score_margin_ambiguous 纠偏类型说明
"""
import numpy as np
import pandas as pd
import anndata as ad
import os
from datetime import datetime
from typing import Dict, Optional
from .config import PipelineConfig


def run_stage6(
    adata: ad.AnnData,
    config: PipelineConfig,
    match_report: Optional[Dict] = None,
) -> str:
    """
    Stage 6 主函数

    Returns:
        output_dir: 输出目录路径
    """
    print("[Stage 6] 结果导出")

    output_dir = config.output_dir
    os.makedirs(output_dir, exist_ok=True)
    print(f"  输出目录: {output_dir}")

    # ---- 1. 保存 annotated h5ad ----
    h5ad_path = os.path.join(output_dir, "annotated_data.h5ad")
    adata.write_h5ad(h5ad_path)
    print(f"  ✓ annotated h5ad → {h5ad_path}")

    # ---- 2. 导出注释摘要 CSV ----
    obs_cols = [c for c in adata.obs.columns if c in [
        "cell_type", "cell_type_coarse", "cell_type_fine", "cell_type_preliminary",
        "cell_type_confidence", "matched_markers", "n_matched_markers", "best_score",
        "second_score", "score_margin", "spatial_consistency", "spatial_contested",
        "correction_type", "neighbor_majority_label",
    ]]
    csv_path = os.path.join(output_dir, "annotation_summary.csv")
    adata.obs[obs_cols].to_csv(csv_path)
    print(f"  ✓ annotation_summary.csv → {csv_path}")

    # ---- 3. 生成 Markdown 报告 ----
    report_path = os.path.join(output_dir, "annotation_report.md")
    report = _generate_report(adata, match_report)
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"  ✓ annotation_report.md → {report_path}")

    return output_dir


def _generate_report(adata: ad.AnnData, match_report: Optional[Dict] = None) -> str:
    """生成结构化 Markdown 报告"""
    lines = []
    lines.append("# Spatial Cell Annotator — 注释报告")
    lines.append(f"\n生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

    # ---- 1. 数据概况 ----
    lines.append("## 1. 数据概况\n")
    lines.append("| 指标 | 值 |")
    lines.append("|------|------|")
    lines.append(f"| 细胞数 | {adata.n_obs} |")
    lines.append(f"| 基因数 | {adata.n_vars} |")
    if match_report:
        lines.append(f"| 数据库 Symbol 数 | {match_report.get('marker_db_n_symbols', 'N/A')} |")
        lines.append(f"| 精确匹配 | {match_report.get('exact_matches', 'N/A')} |")
        lines.append(f"| 别名匹配 | {match_report.get('alias_matches', 'N/A')} |")
        lines.append(f"| 模糊匹配 | {match_report.get('fuzzy_matches', 'N/A')} |")
        lines.append(f"| 总匹配基因 | {match_report.get('total_matched_genes', 'N/A')} |")
        lines.append(f"| h5ad 基因覆盖率 | {match_report.get('h5ad_gene_coverage_pct', 'N/A')}% |")
        lines.append(f"| 数据库 Symbol 覆盖率 | {match_report.get('db_symbol_coverage_pct', 'N/A')}% |")
        lines.append(f"| 可注释细胞类型数 | {match_report.get('n_celltypes_with_match', 'N/A')} |")

    # ---- 1.5 注释质量核心指标 (#5 修复) ----
    lines.append("\n### 1.1 注释质量指标\n")
    lines.append("| 指标 | 值 | 说明 |")
    lines.append("|------|------|------|")

    n_cells = adata.n_obs
    # 指标1: 非 Other/Ambiguous 的注释率
    if "cell_type" in adata.obs.columns:
        n_annotated = n_cells - (adata.obs["cell_type"] == "Other").sum() - (adata.obs["cell_type"] == "Ambiguous").sum()
        lines.append(f"| **有效注释率** | {n_annotated}/{n_cells} ({n_annotated/n_cells*100:.1f}%) | 非 Other/Ambiguous 的细胞占比 |")

        # 指标2: 非 Ambiguous 的注释率 (Other 也算有信息)
        n_non_ambig = n_cells - (adata.obs["cell_type"] == "Ambiguous").sum()
        lines.append(f"| 非 Ambiguous 率 | {n_non_ambig}/{n_cells} ({n_non_ambig/n_cells*100:.1f}%) | 排除空间冲突降级 |")

        # 指标3: High+Medium 置信度中的非 Ambiguous/Other 率
        if "cell_type_confidence" in adata.obs.columns:
            high_med = adata.obs["cell_type_confidence"].isin(["High", "Medium"])
            n_hm = high_med.sum()
            n_hm_annotated = high_med & (~adata.obs["cell_type"].isin(["Other", "Ambiguous"]))
            n_hm_a = n_hm_annotated.sum()
            lines.append(f"| High+Medium 有效注释率 | {n_hm_a}/{n_hm} ({n_hm_a/n_hm*100:.1f}%) | 中高置信度中的有效注释 |")

        # 指标4: 空间一致性中位数 (注释细胞)
        if "spatial_consistency" in adata.obs.columns:
            annotated_mask = ~adata.obs["cell_type"].isin(["Other", "Ambiguous"])
            if annotated_mask.sum() > 0:
                med_cons = adata.obs.loc[annotated_mask, "spatial_consistency"].median()
                lines.append(f"| 注释细胞空间中位一致性 | {med_cons:.3f} | 0~1, 越高越可靠 |")

        # 指标5: Score Margin 中位数
        if "score_margin" in adata.obs.columns:
            if annotated_mask.sum() > 0:
                med_margin = adata.obs.loc[annotated_mask, "score_margin"].median()
                lines.append(f"| 注释细胞 Score Margin 中位数 | {med_margin:.3f} | 越高区分度越好 |")

        # 指标6: 纠偏后各类细胞类型数 (不含 Other/Ambiguous)
        n_distinct = adata.obs.loc[~adata.obs["cell_type"].isin(["Other", "Ambiguous"]), "cell_type"].nunique()
        lines.append(f"| 最终识别的细胞类型数 | {n_distinct} | 粗粒度, 排除 Other/Ambiguous |")

    # ---- 2. 注释结果 ----
    lines.append("\n## 2. 注释结果统计\n")

    if "cell_type" in adata.obs.columns:
        ct_counts = adata.obs["cell_type"].value_counts()
        lines.append("### 2.1 细胞类型分布\n")
        lines.append("| 细胞类型 | 细胞数 | 占比 |")
        lines.append("|----------|--------|------|")
        for ct, cnt in ct_counts.items():
            lines.append(f"| {ct} | {cnt} | {cnt/n_cells*100:.1f}% |")

    if "cell_type_confidence" in adata.obs.columns:
        conf_counts = adata.obs["cell_type_confidence"].value_counts()
        lines.append("\n### 2.2 置信度分布\n")
        lines.append("| 置信度 | 细胞数 | 占比 |")
        lines.append("|--------|--------|------|")
        for level in ["High", "Medium", "Low"]:
            cnt = conf_counts.get(level, 0)
            lines.append(f"| {level} | {cnt} | {cnt/n_cells*100:.1f}% |")

    # ---- 3. 纠偏统计 ----
    if "spatial_contested" in adata.obs.columns:
        lines.append("\n## 3. 空间纠偏统计\n")
        n_contested = adata.obs["spatial_contested"].sum()
        lines.append(f"- 审查细胞数: {n_contested} / {n_cells} ({n_contested/n_cells*100:.1f}%)")

        if "correction_type" in adata.obs.columns:
            ct_counts = adata.obs["correction_type"].value_counts()
            lines.append("")
            lines.append("| 纠偏类型 | 细胞数 | 说明 |")
            lines.append("|----------|--------|------|")
            lines.append(f"| spatial_override | {ct_counts.get('spatial_override', 0)} | 邻居一致指向另一类型 → 改标 |")
            lines.append(f"| spatial_conflict | {ct_counts.get('spatial_conflict', 0)} | 邻居分散 → 降级为 Ambiguous |")
            lines.append(f"| biological_border | {ct_counts.get('biological_border', 0)} | 合理跨界 → 保留原标 |")
            lines.append(f"| score_margin_ambiguous | {ct_counts.get('score_margin_ambiguous', 0)} | Score Margin < 阈值 → Margin 预过滤 |")
            lines.append(f"| none | {ct_counts.get('none', 0)} | 未触发纠偏 |")

    # ---- 4. 置信度 × 细胞类型 交叉表 ----
    if "cell_type" in adata.obs.columns and "cell_type_confidence" in adata.obs.columns:
        lines.append("\n## 4. 置信度 × 细胞类型交叉表\n")
        crosstab = pd.crosstab(adata.obs["cell_type"], adata.obs["cell_type_confidence"])
        for col in ["High", "Medium", "Low"]:
            if col not in crosstab.columns:
                crosstab[col] = 0
        crosstab = crosstab[["High", "Medium", "Low"]]
        cols = list(crosstab.columns)
        header = "| cell_type | " + " | ".join(str(c) for c in cols) + " |"
        sep = "|---" + "|---" * len(cols) + "|"
        lines.append(header)
        lines.append(sep)
        for ct, row in crosstab.iterrows():
            vals = " | ".join(str(int(row[c])) for c in cols)
            lines.append(f"| {ct} | {vals} |")

    # ---- 5. 输出文件说明 ----
    lines.append("\n## 5. 输出文件\n")
    lines.append("| 文件 | 说明 |")
    lines.append("|------|------|")
    lines.append("| `annotated_data.h5ad` | 注释后的 AnnData，包含所有 obs 列 |")
    lines.append("| `annotation_summary.csv` | 注释摘要表 |")
    lines.append("| `annotation_report.md` | 本报告 |")
    lines.append("| `figures/` | 可视化图片目录 |")

    # ---- 6. obs 列说明 ----
    lines.append("\n## 6. obs 列说明\n")
    obs_docs = {
        "cell_type": "最终粗粒度细胞类型注释（纠偏后，推荐下游使用）",
        "cell_type_coarse": "粗粒度注释（纠偏前）",
        "cell_type_fine": "细粒度注释（纠偏后，仅参考）",
        "cell_type_preliminary": "Stage3 初判细胞类型（纠偏前）",
        "cell_type_confidence": "置信度: High / Medium / Low",
        "matched_markers": "命中的 marker 基因列表（逗号分隔）",
        "n_matched_markers": "命中 marker 数量",
        "best_score": "最高细胞类型得分",
        "second_score": "次高细胞类型得分",
        "score_margin": "得分差 (best - second)，区分度指标",
        "spatial_consistency": "空间邻域一致性 (0~1)",
        "spatial_contested": "是否被空间纠偏审查",
        "correction_type": "纠偏类型: none / spatial_override / spatial_conflict / biological_border / score_margin_ambiguous",
        "neighbor_majority_label": "空间邻居的主流细胞类型（粗粒度）",
    }
    lines.append("| 列名 | 说明 |")
    lines.append("|------|------|")
    for col, desc in obs_docs.items():
        lines.append(f"| `{col}` | {desc} |")

    return "\n".join(lines)
