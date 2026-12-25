#!/usr/bin/env python3
"""
根据 root_set JSON 中的坐标，在 annotated h5ad 中定位对应细胞，
输出每个 root 位置细胞的注释信息。

用法:
    python inspect_root.py \
        --h5ad /workspace/spatial_cell_annotator/output_lung_merge/annotated_data.h5ad \
        --json lung_root_set.json \
        --output lung_root_cells_description.txt
"""
import argparse
import json
import numpy as np
import pandas as pd
import anndata as ad
from pathlib import Path


def find_nearest_cell(spatial_coords, target_x, target_y):
    """在 obsm['spatial'] 中找距离 (target_x, target_y) 最近的细胞索引"""
    dists = (spatial_coords[:, 0] - target_x) ** 2 + (spatial_coords[:, 1] - target_y) ** 2
    idx = np.argmin(dists)
    return idx, np.sqrt(dists[idx])


def main():
    parser = argparse.ArgumentParser(description="查看 JSON root 位置的细胞注释")
    parser.add_argument("--h5ad", required=True, help="注释后的 h5ad 文件路径")
    parser.add_argument("--json", required=True, help="root_set JSON 文件路径")
    parser.add_argument("--output", default="root_cells_description.txt", help="输出 txt 路径")
    args = parser.parse_args()

    # ---- 1. 读取 JSON ----
    with open(args.json, "r") as f:
        root_data = json.load(f)

    print(f"数据集: {root_data.get('dataset', 'N/A')}")
    print(f"方法: {root_data.get('method_label', 'N/A')}")
    print(f"selection_score: {root_data.get('selection_score', 'N/A')}")
    print(f"root 数量: {len(root_data.get('roots', []))}")

    # ---- 2. 读取 h5ad ----
    print("读取 h5ad ...")
    adata = ad.read_h5ad(args.h5ad)
    print(f"  细胞数: {adata.n_obs}, 基因数: {adata.n_vars}")

    spatial_coords = adata.obsm["spatial"]
    print(f"  spatial 范围: x=[{spatial_coords[:,0].min():.1f}, {spatial_coords[:,0].max():.1f}]"
          f"  y=[{spatial_coords[:,1].min():.1f}, {spatial_coords[:,1].max():.1f}]")

    # ---- 3. 定位每个 root 的细胞 ----
    obs_cols = adata.obs.columns.tolist()
    # 我们关心的列
    key_cols = [
        "cell_type", "cell_type_coarse", "cell_type_fine", "cell_type_preliminary",
        "cell_type_confidence", "n_matched_markers", "best_score", "score_margin",
        "spatial_consistency", "correction_type", "neighbor_majority_label",
        "matched_markers"
    ]
    available_cols = [c for c in key_cols if c in obs_cols]

    lines = []
    lines.append("=" * 70)
    lines.append("Root 位置细胞注释说明")
    lines.append("=" * 70)
    lines.append(f"数据集: {root_data.get('dataset', 'N/A')}")
    lines.append(f"方法: {root_data.get('method_label', 'N/A')}")
    lines.append(f"selection_score: {root_data.get('selection_score', 'N/A')}")
    lines.append(f"h5ad 细胞数: {adata.n_obs}")
    lines.append(f"h5ad 基因数: {adata.n_vars}")
    lines.append(f"坐标空间: {root_data.get('coordinate_space', 'N/A')}")
    lines.append("")

    for root_info in root_data.get("roots", []):
        rid = root_info["root_id"]
        rx, ry = root_info["x"], root_info["y"]
        n_members = root_info.get("n_members", "N/A")
        pseudotime = root_info.get("mean_predicted_pseudotime", "N/A")

        # 找最近细胞
        cell_idx, dist = find_nearest_cell(spatial_coords, rx, ry)

        lines.append("-" * 70)
        lines.append(f"Root ID: {rid}")
        lines.append(f"  JSON 标注坐标: x={rx:.2f}, y={ry:.2f}")
        lines.append(f"  n_members: {n_members}")
        lines.append(f"  mean_predicted_pseudotime: {pseudotime}")
        lines.append(f"  → 最近细胞索引: {cell_idx} (距离: {dist:.4f})")
        lines.append(f"  → 细胞 spatial 坐标: x={spatial_coords[cell_idx, 0]:.2f}, y={spatial_coords[cell_idx, 1]:.2f}")
        lines.append("")

        # 输出该细胞的注释信息
        lines.append("  细胞注释信息:")
        for col in available_cols:
            val = adata.obs.iloc[cell_idx][col]
            lines.append(f"    {col}: {val}")
        lines.append("")

        # 如果有 leiden 等聚类列也输出
        cluster_cols = [c for c in obs_cols if "leiden" in c.lower() or "cluster" in c.lower()]
        for col in cluster_cols:
            val = adata.obs.iloc[cell_idx][col]
            lines.append(f"    {col}: {val}")

        lines.append("")

    # ---- 4. 汇总表 ----
    lines.append("=" * 70)
    lines.append("汇总表")
    lines.append("=" * 70)
    summary_header = "| root_id | cell_idx | distance | cell_type | cell_type_fine | confidence | "
    lines.append(summary_header)
    lines.append("|" + "---|" * 6)

    for root_info in root_data.get("roots", []):
        rid = root_info["root_id"]
        rx, ry = root_info["x"], root_info["y"]
        cell_idx, dist = find_nearest_cell(spatial_coords, rx, ry)
        row = adata.obs.iloc[cell_idx]
        ct = row.get("cell_type", "N/A")
        ctf = row.get("cell_type_fine", "N/A")
        conf = row.get("cell_type_confidence", "N/A")
        lines.append(f"| {rid} | {cell_idx} | {dist:.4f} | {ct} | {ctf} | {conf} |")

    lines.append("")

    # ---- 5. 写入文件 ----
    output_text = "\n".join(lines)
    with open(args.output, "w", encoding="utf-8") as f:
        f.write(output_text)

    print(f"\n结果已写入: {args.output}")
    print(output_text)


if __name__ == "__main__":
    main()
