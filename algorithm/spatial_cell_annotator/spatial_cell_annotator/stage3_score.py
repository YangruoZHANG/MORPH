"""
Stage 3: 加权打分与初步细胞注释（初判）— 内存安全版
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
输入: adata + matched_dict
输出: adata.obs 增加初判列

内存优化策略:
- 不构建全量 n_cells × n_celltypes 的 score_matrix
- 逐细胞类型迭代，只保留每个细胞的 top-2 得分和对应类型
- X 保持稀疏格式，按需提取列
"""
import numpy as np
import pandas as pd
import anndata as ad
from typing import Dict, Tuple, Optional
from scipy.sparse import issparse, csr_matrix
from .config import PipelineConfig


def run_stage3(
    adata: ad.AnnData,
    matched_dict: Dict[str, Dict[str, float]],
    config: PipelineConfig,
) -> ad.AnnData:
    """
    Stage 3 主函数（内存安全版）

    在 adata.obs 中添加:
      - cell_type_preliminary: 初判细胞类型
      - cell_type_confidence: High / Medium / Low
      - matched_markers: 命中的 marker 列表 (逗号分隔)
      - n_matched_markers: 命中数量
      - best_score: 最高得分
      - second_score: 次高得分
      - score_margin: best - second (区分度)
    """
    print("[Stage 3] 加权打分与初步细胞注释")
    print(f"  可注释细胞类型数: {len(matched_dict)}")

    if len(matched_dict) == 0:
        raise ValueError("matched_dict 为空，无法进行打分。请检查 Stage 2 匹配结果。")

    # ---- 1. 准备表达矩阵 (保持稀疏) ----
    X = adata.X
    if issparse(X):
        X = X.tocsr()
    else:
        X = csr_matrix(X)

    n_cells = adata.n_obs
    gene_list = list(adata.var_names)
    gene_to_idx = {g: i for i, g in enumerate(gene_list)}

    # 表达阈值: 每个基因的第 expression_quantile_threshold 分位数
    # 用稀疏方式计算非零分位数
    print("  计算表达阈值...")
    X_dense_col_max = np.array(X.max(axis=0).todense()).flatten()
    # 对非零值计算分位数 (对全零列设阈值为 0)
    expr_threshold = np.zeros(adata.n_vars, dtype=np.float64)
    for j in range(adata.n_vars):
        col_data = X[:, j].data
        if len(col_data) > 0:
            expr_threshold[j] = np.quantile(col_data, config.expression_quantile_threshold)
        else:
            expr_threshold[j] = 0.0

    # ---- 2. 构建 celltype → gene_idx 映射 ----
    celltype_info = {}
    for cell_name, markers in matched_dict.items():
        indices = []
        weights = []
        for gene, weight in markers.items():
            if gene in gene_to_idx:
                idx = gene_to_idx[gene]
                indices.append(idx)
                weights.append(weight)
        if indices:
            celltype_info[cell_name] = {
                "indices": np.array(indices, dtype=np.int32),
                "weights": np.array(weights, dtype=np.float64),
            }

    ct_names = list(celltype_info.keys())
    n_celltypes = len(ct_names)
    print(f"  有效细胞类型 (有命中基因): {n_celltypes}")

    # ---- 3. 逐细胞类型迭代，只保留 top-2 ----
    # 初始化: 每个细胞的 top-1 和 top-2
    best_scores = np.full(n_cells, -np.inf, dtype=np.float64)
    best_idx = np.full(n_cells, -1, dtype=np.int32)
    second_scores = np.full(n_cells, -np.inf, dtype=np.float64)
    # 命中 marker 数
    best_hit_counts = np.zeros(n_cells, dtype=np.int32)

    # 每个细胞的 best hit mask (用于后续提取 marker 名)
    # 为省内存，只存 best 类型对应的 marker hit 标记
    best_hit_masks = {}  # cell_idx → boolean array of hit markers

    print(f"  开始逐类型打分 ({n_celltypes} 种)...")
    for j, cn in enumerate(ct_names):
        if (j + 1) % 100 == 0:
            print(f"    进度: {j+1}/{n_celltypes}")

        info = celltype_info[cn]
        idx = info["indices"]
        w = info["weights"]

        # 提取子矩阵 (n_cells, n_markers)
        sub_X = X[:, idx].toarray()  # (n_cells, n_markers_for_this_type)
        sub_threshold = expr_threshold[idx]

        # 命中 mask
        hit_mask = sub_X > sub_threshold  # bool (n_cells, n_markers)
        hit_count = hit_mask.sum(axis=1)  # (n_cells,)

        # 加权得分: Σ(weight * expression) / Σ(weights) 仅命中的
        weighted_expr = hit_mask * (w[np.newaxis, :] * sub_X)
        total_w = np.sum(w[np.newaxis, :] * hit_mask, axis=1)
        total_w[total_w == 0] = 1.0
        scores = np.sum(weighted_expr, axis=1) / total_w
        # 没有命中的细胞得分为 0
        scores[hit_count == 0] = 0.0

        # 更新 top-2
        # Case: 当前得分 > best → best 降为 second, 当前成为 best
        surpass_best = scores > best_scores
        # Case: 当前得分 ≤ best 但 > second → 更新 second
        surpass_second = (~surpass_best) & (scores > second_scores)

        # 先更新 second (从旧 best 降级)
        second_scores[surpass_best] = best_scores[surpass_best]
        # 再更新 best
        best_scores[surpass_best] = scores[surpass_best]
        best_idx[surpass_best] = j
        best_hit_counts[surpass_best] = hit_count[surpass_best]

        # 更新 second
        second_scores[surpass_second] = scores[surpass_second]

        # 记录 best 的 hit mask (仅对 surpass_best 的细胞)
        # 为了省内存，我们不存所有类型的所有 hit mask
        # 后面需要时重新计算 best type 的 hit mask

    # 没有任何命中的细胞 (best_score 仍为 -inf)
    no_hit = best_idx == -1
    best_scores[no_hit] = 0.0
    second_scores[no_hit] = 0.0
    if no_hit.sum() > 0:
        print(f"  ⚠ {no_hit.sum()} 个细胞无任何 marker 命中")

    # 修正 second_scores: 如果只有一个 celltype 有得分，second = 0
    second_scores[second_scores == -np.inf] = 0.0

    # ---- 4. 确定细胞类型名 ----
    best_names = ["Unannotated" if i == -1 else ct_names[i] for i in best_idx]

    # ---- 5. 置信度分配 + 命中 marker 列表 ----
    print("  计算置信度与命中 marker...")
    confidence_levels = []
    matched_markers_list = []

    # 批量处理: 对 best 类型重新提取 hit mask
    for i in range(n_cells):
        if best_idx[i] == -1:
            confidence_levels.append("Low")
            matched_markers_list.append("")
            continue

        cn = ct_names[best_idx[i]]
        info = celltype_info[cn]
        idx = info["indices"]
        w = info["weights"]

        # 提取该细胞的 marker 表达
        row = X[i, idx].toarray().flatten()
        sub_threshold_i = expr_threshold[idx]
        hit_mask_i = row > sub_threshold_i
        n_hits = int(hit_mask_i.sum())

        # 命中 marker 名称
        hit_genes = [gene_list[idx[k]] for k in range(len(idx)) if hit_mask_i[k]]
        matched_markers_list.append(",".join(hit_genes))

        # 最高来源优先级
        max_source_priority = float(np.max(w[hit_mask_i])) if np.any(hit_mask_i) else 0

        if (n_hits >= config.confidence_high_min_markers
                and max_source_priority >= config.confidence_high_min_source_priority):
            confidence_levels.append("High")
        elif n_hits >= config.confidence_medium_min_markers:
            confidence_levels.append("Medium")
        else:
            confidence_levels.append("Low")

    # ---- 6. 写入 adata.obs ----
    adata.obs["cell_type_preliminary"] = pd.Categorical(best_names)
    adata.obs["cell_type_confidence"] = pd.Categorical(
        confidence_levels, categories=["High", "Medium", "Low"]
    )
    adata.obs["matched_markers"] = matched_markers_list
    adata.obs["n_matched_markers"] = best_hit_counts
    adata.obs["best_score"] = best_scores
    adata.obs["second_score"] = second_scores
    adata.obs["score_margin"] = best_scores - second_scores

    # ---- 7. 统计 ----
    print(f"\n  === 初判统计 ===")
    print(f"  置信度分布:")
    conf_counts = pd.Series(confidence_levels).value_counts()
    for level in ["High", "Medium", "Low"]:
        cnt = conf_counts.get(level, 0)
        pct = cnt / n_cells * 100
        print(f"    {level}: {cnt} ({pct:.1f}%)")

    print(f"\n  Top-15 初判细胞类型:")
    type_counts = pd.Series(best_names).value_counts().head(15)
    for cn, cnt in type_counts.items():
        print(f"    {cn}: {cnt}")

    return adata
