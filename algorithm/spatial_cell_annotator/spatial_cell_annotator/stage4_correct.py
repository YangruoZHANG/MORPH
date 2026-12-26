"""
Stage 4: 空间邻域纠偏 — 粗粒度版
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
改进: 先合并为粗粒度大类, 再做空间纠偏.
细粒度纠偏容易"多数暴政", 粗粒度纠偏稳定性高得多.

v2 修复:
- #4: High置信度不再完全免疫, consistency极低时降级审查
- #6: biological_border_pairs 用关键词匹配转换, 不依赖数据派生的 coarse_mapping
- #7: Score Margin 极低的细胞提前预置 Ambiguous/降级
"""
import numpy as np
import pandas as pd
import anndata as ad
from typing import Dict, Optional
from collections import Counter
from .config import PipelineConfig
from .utils import build_spatial_knn, compute_consistency
from .coarse_merge import merge_to_coarse, COARSE_CATEGORIES


def _fine_name_to_coarse(name: str) -> str:
    """
    用关键词匹配将任意细粒度名称映射到粗粒度大类.
    与 coarse_merge.py 使用完全相同的匹配逻辑, 不依赖数据派生的 mapping.
    """
    lower = name.lower()
    best_cat = "Other"
    best_priority = -1
    for cat in COARSE_CATEGORIES:
        for kw in cat["keywords"]:
            if kw in lower:
                if cat["priority"] > best_priority:
                    best_priority = cat["priority"]
                    best_cat = cat["name"]
                break
    return best_cat


def _build_coarse_border_pairs(
    fine_pairs: Dict[str, list],
) -> Dict[str, set]:
    """
    将细粒度的 biological_border_pairs 转换为粗粒度版本.
    
    v2: 使用关键词匹配转换, 不依赖数据派生的 coarse_mapping.
    这样 config 中的 "Macrophage" 等名称即使不出现在数据中也能正确转换.
    """
    coarse_pairs: Dict[str, set] = {}
    for fine_type, fine_neighbors in fine_pairs.items():
        coarse_type = _fine_name_to_coarse(fine_type)
        coarse_neighbors = set()
        for fn in fine_neighbors:
            cn = _fine_name_to_coarse(fn)
            if cn != "Other":  # 忽略无法映射的
                coarse_neighbors.add(cn)
        if coarse_type != "Other":
            if coarse_type not in coarse_pairs:
                coarse_pairs[coarse_type] = set()
            coarse_pairs[coarse_type].update(coarse_neighbors)

    # 确保双向
    for ct, neighbors in list(coarse_pairs.items()):
        for nb in neighbors:
            if nb not in coarse_pairs:
                coarse_pairs[nb] = set()
            coarse_pairs[nb].add(ct)

    # 转换日志
    print(f"  biological_border_pairs (粗粒度版):")
    for ct, nbs in sorted(coarse_pairs.items()):
        print(f"    {ct} ↔ {', '.join(sorted(nbs))}")

    return coarse_pairs


def run_stage4(
    adata: ad.AnnData,
    config: PipelineConfig,
    spatial_key: str = "spatial",
    score_margin_threshold: float = 0.1,
) -> ad.AnnData:
    """
    Stage 4 主函数 (粗粒度纠偏版 v2)

    在 adata.obs 中添加:
      - cell_type: 最终注释 (粗粒度, 纠偏后)
      - cell_type_coarse: 粗粒度注释 (纠偏前)
      - cell_type_fine: 细粒度注释 (保留原始初判)
      - spatial_contested: bool
      - correction_type: spatial_override / spatial_conflict / biological_border / score_margin_ambiguous / none
      - spatial_consistency: float
      - neighbor_majority_label: 邻居主流标签 (粗粒度)
    """
    print("[Stage 4] 空间邻域纠偏 (粗粒度 v2)")

    if "cell_type_preliminary" not in adata.obs.columns:
        raise ValueError("缺少 cell_type_preliminary 列，请先运行 Stage 3")

    # ---- 0. Score Margin 预过滤 (#7) ----
    # Score Margin 极低 = top-1 和 top-2 得分几乎一样, 说明该细胞在两个类型之间无区分度
    # 提前降级为 Ambiguous, 减轻后续空间纠偏的计算压力
    margin = adata.obs["score_margin"].values.astype(float)
    n_margin_ambiguous = 0
    if "score_margin" in adata.obs.columns:
        margin_mask = (margin < score_margin_threshold) & (margin > 0)
        # 只对 Medium/Low 置信度的细胞做 margin 预过滤
        margin_mask = margin_mask & (adata.obs["cell_type_confidence"] != "High")
        n_margin_ambiguous = margin_mask.sum()
        if n_margin_ambiguous > 0:
            print(f"  [Margin 预过滤] {n_margin_ambiguous} 个细胞 Score Margin < {score_margin_threshold} → 预置 Ambiguous")

    # ---- 1. 粗粒度合并 ----
    adata, coarse_mapping = merge_to_coarse(adata, fine_col="cell_type_preliminary")
    coarse_labels = adata.obs["cell_type_coarse"].values  # numpy array, 支持数组索引
    fine_labels = adata.obs["cell_type_preliminary"].values
    confidences = adata.obs["cell_type_confidence"].values

    # 保留细粒度原始注释
    adata.obs["cell_type_fine"] = adata.obs["cell_type_preliminary"].copy()

    # ---- 2. 构建空间 KNN ----
    if spatial_key not in adata.obsm:
        raise ValueError(f"adata.obsm 中没有 '{spatial_key}'，无法进行空间纠偏")

    print(f"  构建空间 KNN (k={config.spatial_k_neighbors})...")
    distances, knn_indices = build_spatial_knn(adata, k=config.spatial_k_neighbors, spatial_key=spatial_key)

    # ---- 3. 在粗粒度标签上计算一致性 ----
    consistency = compute_consistency(np.array(coarse_labels), knn_indices)
    adata.obs["spatial_consistency"] = consistency
    print(f"  一致性统计: mean={consistency.mean():.3f}, median={np.median(consistency):.3f}")

    # ---- 4. 确定邻居主流标签 (粗粒度) ----
    neighbor_majority = []
    for i in range(adata.n_obs):
        neighbor_labels = coarse_labels[knn_indices[i]]
        counter = Counter(neighbor_labels)
        majority_label, majority_count = counter.most_common(1)[0]
        majority_ratio = majority_count / len(neighbor_labels)
        neighbor_majority.append(majority_label if majority_ratio >= config.neighbor_majority_threshold else "Mixed")
    adata.obs["neighbor_majority_label"] = neighbor_majority

    # ---- 5. 粗粒度纠偏 ----
    corrected_coarse = list(coarse_labels)
    contested = [False] * adata.n_obs
    correction_types = ["none"] * adata.n_obs

    # #6: 用关键词匹配转换 border_pairs, 不依赖数据派生的 coarse_mapping
    biological_border_pairs = _build_coarse_border_pairs(config.biological_border_pairs)

    # #4: High置信度安全阀 — consistency 极低时降级审查
    high_consistency_safety = config.consistency_threshold * 0.4  # 如 0.25*0.4=0.1
    n_high_downgraded = 0

    for i in range(adata.n_obs):
        my_label = coarse_labels[i]
        my_confidence = confidences[i]
        my_consistency = consistency[i]

        # #7: Margin 预过滤
        if n_margin_ambiguous > 0 and margin[i] < score_margin_threshold and margin[i] > 0 and my_confidence != "High":
            corrected_coarse[i] = "Ambiguous"
            correction_types[i] = "score_margin_ambiguous"
            contested[i] = True
            continue

        # High 置信度: 正常情况下不纠偏
        if my_confidence == "High":
            if my_consistency >= config.consistency_threshold:
                continue
            # #4 安全阀: High 但 consistency 极低 → 降级为 Medium 并继续审查
            if my_consistency < high_consistency_safety:
                n_high_downgraded += 1
                # 不改 confidence, 但允许进入审查
            else:
                continue

        # 触发条件: 置信度非 High (或 High 被降级) 且一致性低
        is_low_confidence = my_confidence != "High" or my_consistency < high_consistency_safety
        is_isolated = my_consistency < config.consistency_threshold

        if not (is_low_confidence and is_isolated):
            continue

        contested[i] = True

        neighbor_labels_i = coarse_labels[knn_indices[i]]
        counter = Counter(neighbor_labels_i)
        majority_label, majority_count = counter.most_common(1)[0]
        majority_ratio = majority_count / len(neighbor_labels_i)

        # Case 1: 生物学边界保护 (粗粒度版)
        if my_label in biological_border_pairs:
            allowed_neighbors = biological_border_pairs[my_label]
            allowed_count = sum(1 for nl in neighbor_labels_i if nl in allowed_neighbors)
            allowed_ratio = allowed_count / len(neighbor_labels_i)
            if allowed_ratio >= 0.3:
                correction_types[i] = "biological_border"
                continue

        # Case 2: 邻居一致指向另一粗粒度类型 → 改标
        if majority_ratio >= config.neighbor_majority_threshold and majority_label != my_label:
            corrected_coarse[i] = majority_label
            correction_types[i] = "spatial_override"
            continue

        # Case 3: 邻居分散 → 降级
        corrected_coarse[i] = "Ambiguous"
        correction_types[i] = "spatial_conflict"

    if n_high_downgraded > 0:
        print(f"  ⚠ {n_high_downgraded} 个 High 置信度细胞因 consistency < {high_consistency_safety:.2f} 被降级审查")

    # ---- 6. 细粒度标签跟随粗粒度纠偏 ----
    corrected_fine = list(fine_labels)
    for i in range(adata.n_obs):
        if correction_types[i] in ("spatial_override", "score_margin_ambiguous"):
            corrected_fine[i] = corrected_coarse[i]
        elif correction_types[i] == "spatial_conflict":
            corrected_fine[i] = "Ambiguous"

    # ---- 7. 写入 adata.obs ----
    adata.obs["cell_type"] = pd.Categorical(corrected_coarse)
    adata.obs["cell_type_fine"] = pd.Categorical(corrected_fine)
    adata.obs["spatial_contested"] = contested
    adata.obs["correction_type"] = pd.Categorical(
        correction_types,
        categories=["none", "spatial_override", "spatial_conflict", "biological_border", "score_margin_ambiguous"]
    )

    # ---- 8. 统计 ----
    n_contested = sum(contested)
    n_override = sum(1 for ct in correction_types if ct == "spatial_override")
    n_conflict = sum(1 for ct in correction_types if ct == "spatial_conflict")
    n_border = sum(1 for ct in correction_types if ct == "biological_border")
    n_margin_amb = sum(1 for ct in correction_types if ct == "score_margin_ambiguous")
    n_ambiguous = sum(1 for cl in corrected_coarse if cl == "Ambiguous")

    print(f"\n  === 纠偏统计 ===")
    print(f"  审查细胞数: {n_contested} / {adata.n_obs} ({n_contested/adata.n_obs*100:.1f}%)")
    print(f"    spatial_override (改标): {n_override}")
    print(f"    spatial_conflict (降级Ambiguous): {n_conflict}")
    print(f"    biological_border (保留): {n_border}")
    print(f"    score_margin_ambiguous (Margin预过滤): {n_margin_amb}")
    if n_high_downgraded > 0:
        print(f"    High置信度降级审查: {n_high_downgraded}")
    print(f"  Ambiguous 细胞数: {n_ambiguous}")
    print(f"\n  纠偏后粗粒度分布:")
    type_counts = pd.Series(corrected_coarse).value_counts()
    for cn, cnt in type_counts.items():
        print(f"    {cn}: {cnt}")

    return adata
