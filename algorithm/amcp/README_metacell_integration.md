# MetaCell Clustering Integration for AMCP Root Finder

## 概述

本次更新将 AMCP Root Finder 的聚类模块从 MiniBatchKMeans 扩展为支持三种聚类方法：

| 方法 | 标识符 | 说明 |
|------|--------|------|
| MiniBatchKMeans（默认） | `kmeans` | 原有方法，无额外依赖 |
| Graph-constrained（MetaCell 风格） | `graph_constrained` | 基于 K-nn 图 + Leiden 社区检测，在线运行 |
| MetaCell 文件导入 | `metacell_file` | 从预计算的 MetaCell 输出中读取聚类结果 |

## 新增文件

- `metacell_clustering.py` — 核心模块，包含：
  - `graph_constrained_clusters()` — 在线运行 graph-constrained 聚类
  - `load_metacell_labels()` — 从文件加载 MetaCell 聚类（按位置匹配）
  - `load_metacell_labels_by_obs()` — 从文件加载 MetaCell 聚类（按 cell ID 匹配）

## 修改文件

- `root_discovery_benchmark.py` — `load_cluster_data()` 支持 `clustering_method` 参数
- `amcp_api.py` — `find_roots()` 和 `find_roots_batch()` 新增聚类方法参数
- `run_root_finder.py` — 新增 CLI 参数
- `sequential_causal_potential_msf.py` — 元数据中记录 `clustering_method`

## 使用方式

### 1. 命令行（默认 KMeans，无需改动）

```bash
python run_root_finder.py \
    --h5ad data/breast.h5ad \
    --output-dir results/ \
    --dataset-name breast \
    --n-clusters 64
```

### 2. 命令行 — Graph-constrained 聚类

```bash
python run_root_finder.py \
    --h5ad data/breast.h5ad \
    --output-dir results/ \
    --dataset-name breast \
    --clustering-method graph_constrained \
    --gc-k 20 \
    --gc-n-subsamples 10 \
    --gc-resolution 1.0 \
    --gc-spatial-weight 0.3
```

可选参数：
- `--gc-k` — K-nn 邻居数（默认 20）
- `--gc-n-subsamples` — 子采样迭代次数（默认 10）
- `--gc-min-metacell-size` — 最小社区大小（默认 20）
- `--gc-resolution` — Leiden 分辨率参数，越大聚类越多（默认 1.0）
- `--gc-spatial-weight` — 空间距离权重 [0,1]（默认 0.3）

### 3. 命令行 — 使用 MetaCell 预计算结果

```bash
python run_root_finder.py \
    --h5ad data/breast.h5ad \
    --output-dir results/ \
    --dataset-name breast \
    --clustering-method metacell_file \
    --metacell-dir /path/to/metacell/
```

MetaCell 目录结构要求：
```
metacell_dir/
└── cluster_mappings/
    └── {dataset_name}_cell_cluster_mapping.csv
```

CSV 文件需包含 `cell_id` 和 `cluster_id` 两列（如 C01, C02...）。

### 4. 批量运行（manifest CSV）

manifest CSV 可额外包含 `clustering_method` 列：

```csv
dataset,h5ad,n_clusters,clustering_method
breast,data/breast.h5ad,64,graph_constrained
lung,data/lung.h5ad,48,metacell_file
```

对 `metacell_file` 方法，需在 `--metacell-dir` 中指定路径。

### 5. Python API

```python
from amcp_api import find_roots

# Graph-constrained
paths = find_roots(
    "data/breast.h5ad",
    "results/",
    dataset_name="breast",
    n_clusters=64,
    clustering_method="graph_constrained",
    gc_k=25,
    gc_resolution=0.8,
)

# MetaCell file
paths = find_roots(
    "data/breast.h5ad",
    "results/",
    dataset_name="breast",
    clustering_method="metacell_file",
    metacell_dir="/path/to/metacell/",
)
```

### 6. 独立使用 graph_constrained_clusters

```python
from metacell_clustering import graph_constrained_clusters
import numpy as np

# features: (n_cells, n_features) — 与 MiniBatchKMeans 输入相同
# spatial:  (n_cells, 2)
labels = graph_constrained_clusters(features, spatial, k=20, n_subsamples=10)
# labels: (n_cells,) int array, 0-indexed contiguous
```

## 兼容性

- **默认行为不变**：不指定 `--clustering-method` 时仍使用 MiniBatchKMeans
- **ClusterData 结构不变**：node_names 仍为 C00, C01, C02...
- **下游流程无影响**：所有评分、树构建、可视化代码无需修改
- **未映射细胞处理**：metacell_file 中未映射的细胞会被自动分配到最近邻聚类

## 依赖

- `igraph` ≥ 1.0
- `leidenalg` ≥ 0.10
- `scikit-learn`（已有）
- `numpy`（已有）

## 算法简述

### Graph-constrained 聚类流程

1. **构建 K-nn 图**：结合特征空间（expression/program）和空间坐标的距离，用高斯核转换为相似度，取 K 近邻
2. **子采样 + Leiden 划分**：对图进行 `n_subsamples` 次随机子采样（每次取 `subsample_frac` 比例的细胞），分别运行 Leiden 社区检测
3. **共现矩阵**：统计每对细胞在子采样中被分到同一社区的频率
4. **最终划分**：对共现矩阵阈值化后运行 Leiden，得到最终聚类
5. **小社区合并**：将小于 `min_metacell_size` 的社区合并到最相似的大社区
