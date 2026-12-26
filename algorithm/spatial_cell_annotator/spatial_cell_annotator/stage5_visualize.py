"""
Stage 5: 多维度可视化验证
━━━━━━━━━━━━━━━━━━━━━━━━
输入: adata (含所有注释列)
输出: 保存可视化图片到 output_dir

可视化内容:
1. 空间图: 粗粒度细胞类型 (最终注释)
2. 空间图: 细粒度细胞类型
3. 空间图: 碰撞/被纠偏细胞高亮
4. 空间图: 置信度分布
5. 粗粒度 × 置信度 柱状图
6. Score margin 分布
"""
import numpy as np
import pandas as pd
import anndata as ad
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import seaborn as sns
import os
from typing import Optional
from .config import PipelineConfig


def run_stage5(
    adata: ad.AnnData,
    config: PipelineConfig,
) -> ad.AnnData:
    """Stage 5 主函数"""
    print("[Stage 5] 多维度可视化验证")

    output_dir = config.output_dir
    fig_dir = os.path.join(output_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    print(f"  图片输出目录: {fig_dir}")

    # 检查必要的列
    assert "cell_type" in adata.obs.columns, "缺少 cell_type 列"

    # ---- 1. 空间图: 粗粒度细胞类型 (最终注释, 主图) ----
    if "spatial" in adata.obsm:
        fig, ax = plt.subplots(1, 1, figsize=(12, 10))
        ct_col = adata.obs["cell_type"]
        n_types = ct_col.nunique()
        palette = sns.color_palette("husl", n_types)
        type_list = sorted(ct_col.unique())
        type_to_color = {t: palette[i] for i, t in enumerate(type_list)}

        for ct in type_list:
            mask = ct_col == ct
            coords = adata.obsm["spatial"][mask]
            ax.scatter(coords[:, 0], coords[:, 1], c=[type_to_color[ct]], s=0.5, label=ct, alpha=0.5)

        ax.legend(markerscale=10, fontsize=8, bbox_to_anchor=(1.02, 1), loc="upper left")
        ax.set_title("Spatial: Cell Type (Coarse, Final)")
        ax.set_aspect("equal")
        ax.invert_yaxis()
        plt.tight_layout()
        fig.savefig(os.path.join(fig_dir, "spatial_celltype_coarse.png"), dpi=config.umap_dpi, bbox_inches="tight")
        plt.close(fig)
        print("  ✓ spatial_celltype_coarse.png")

    # ---- 2. 空间图: 细粒度细胞类型 ----
    if "spatial" in adata.obsm and "cell_type_fine" in adata.obs.columns:
        fig, ax = plt.subplots(1, 1, figsize=(14, 10))
        fine_col = adata.obs["cell_type_fine"]
        n_types = fine_col.nunique()
        # 细粒度类型太多, 只画 top-20, 其余灰色
        top_types = fine_col.value_counts().head(20).index.tolist()
        palette = sns.color_palette("husl", len(top_types))
        type_to_color = {t: palette[i] for i, t in enumerate(top_types)}

        # 先画灰色背景 (非 top-20)
        other_mask = ~fine_col.isin(top_types)
        if other_mask.sum() > 0:
            coords = adata.obsm["spatial"][other_mask]
            ax.scatter(coords[:, 0], coords[:, 1], c="#d0d0d0", s=0.3, alpha=0.3, label="Other")

        for ct in top_types:
            mask = fine_col == ct
            coords = adata.obsm["spatial"][mask]
            ax.scatter(coords[:, 0], coords[:, 1], c=[type_to_color[ct]], s=0.5, label=ct, alpha=0.5)

        ax.legend(markerscale=10, fontsize=6, bbox_to_anchor=(1.02, 1), loc="upper left")
        ax.set_title("Spatial: Cell Type (Fine, Top-20)")
        ax.set_aspect("equal")
        ax.invert_yaxis()
        plt.tight_layout()
        fig.savefig(os.path.join(fig_dir, "spatial_celltype_fine.png"), dpi=config.umap_dpi, bbox_inches="tight")
        plt.close(fig)
        print("  ✓ spatial_celltype_fine.png")

    # ---- 3. 空间图: 碰撞细胞高亮 ----
    if "spatial" in adata.obsm and "spatial_contested" in adata.obs.columns:
        fig, ax = plt.subplots(1, 1, figsize=(12, 10))
        coords = adata.obsm["spatial"]
        # 背景: 非碰撞细胞 (浅灰)
        non_contested = ~adata.obs["spatial_contested"].astype(bool)
        ax.scatter(coords[non_contested, 0], coords[non_contested, 1], c="#d0d0d0", s=0.3, alpha=0.3, label="Not contested")

        correction_colors = {
            "spatial_override": "#e74c3c",
            "spatial_conflict": "#9b59b6",
            "biological_border": "#3498db",
        }
        for ctype, color in correction_colors.items():
            sub_mask = adata.obs["correction_type"] == ctype
            if sub_mask.sum() > 0:
                sub_coords = adata.obsm["spatial"][sub_mask]
                ax.scatter(sub_coords[:, 0], sub_coords[:, 1], c=color, s=2, label=ctype, alpha=0.7)

        ax.legend(markerscale=5, fontsize=8)
        ax.set_title("Spatial: Contested Cells")
        ax.set_aspect("equal")
        ax.invert_yaxis()
        plt.tight_layout()
        fig.savefig(os.path.join(fig_dir, "spatial_contested.png"), dpi=config.umap_dpi, bbox_inches="tight")
        plt.close(fig)
        print("  ✓ spatial_contested.png")

    # ---- 4. 空间图: 置信度分布 ----
    if "spatial" in adata.obsm and "cell_type_confidence" in adata.obs.columns:
        fig, ax = plt.subplots(1, 1, figsize=(12, 10))
        conf_colors = {"High": "#2ecc71", "Medium": "#f39c12", "Low": "#e74c3c"}
        coords = adata.obsm["spatial"]
        # 按 Low → Medium → High 顺序画, High 在最上面
        for level in ["Low", "Medium", "High"]:
            mask = adata.obs["cell_type_confidence"] == level
            if mask.sum() > 0:
                ax.scatter(coords[mask, 0], coords[mask, 1], c=conf_colors[level], s=0.5, label=level, alpha=0.5)
        ax.legend(markerscale=10, fontsize=10)
        ax.set_title("Spatial: Annotation Confidence")
        ax.set_aspect("equal")
        ax.invert_yaxis()
        plt.tight_layout()
        fig.savefig(os.path.join(fig_dir, "spatial_confidence.png"), dpi=config.umap_dpi, bbox_inches="tight")
        plt.close(fig)
        print("  ✓ spatial_confidence.png")

    # ---- 5. 粗粒度 × 置信度 柱状图 ----
    fig, ax = plt.subplots(1, 1, figsize=(12, 6))
    ct_conf = pd.crosstab(adata.obs["cell_type"], adata.obs["cell_type_confidence"])
    for col in ["High", "Medium", "Low"]:
        if col not in ct_conf.columns:
            ct_conf[col] = 0
    ct_conf = ct_conf[["High", "Medium", "Low"]]
    ct_conf.plot(kind="barh", stacked=True, ax=ax, color=["#2ecc71", "#f39c12", "#e74c3c"])
    ax.set_xlabel("Cell Count")
    ax.set_title("Confidence Distribution by Cell Type (Coarse)")
    ax.legend(title="Confidence")
    plt.tight_layout()
    fig.savefig(os.path.join(fig_dir, "confidence_by_celltype.png"), dpi=config.umap_dpi, bbox_inches="tight")
    plt.close(fig)
    print("  ✓ confidence_by_celltype.png")

    # ---- 6. Score margin 分布 ----
    if "score_margin" in adata.obs.columns:
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        for i, conf_level in enumerate(["High", "Medium", "Low"]):
            mask = adata.obs["cell_type_confidence"] == conf_level
            if mask.sum() > 0:
                axes[i].hist(adata.obs.loc[mask, "score_margin"], bins=50, alpha=0.7, color=["#2ecc71", "#f39c12", "#e74c3c"][i])
            axes[i].set_title(f"{conf_level} Confidence")
            axes[i].set_xlabel("Score Margin (best - 2nd)")
        plt.suptitle("Score Margin Distribution by Confidence Level")
        plt.tight_layout()
        fig.savefig(os.path.join(fig_dir, "score_margin_dist.png"), dpi=config.umap_dpi, bbox_inches="tight")
        plt.close(fig)
        print("  ✓ score_margin_dist.png")

    print(f"  所有图片已保存到 {fig_dir}")
    return adata
