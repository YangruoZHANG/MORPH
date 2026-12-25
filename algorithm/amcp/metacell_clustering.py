"""
metacell_clustering.py — Graph-constrained clustering module for AMCP Root Finder.

Sparse-matrix implementation supporting large datasets (100K+ cells).

Pipeline:
1. Build a K-nn similarity graph (sparse) from cell features + spatial coords
2. Subsample → Leiden partition (×N rounds) → accumulate edge co-occurrence (sparse)
3. Threshold co-occurrence → final Leiden partition
4. Merge small communities

Public API
----------
- graph_constrained_clusters(features, spatial, ...)  → np.ndarray of cluster labels
- load_metacell_labels(metacell_dir, dataset, cell_count) → np.ndarray
- load_metacell_labels_by_obs(metacell_dir, dataset, cell_ids) → np.ndarray
"""

from __future__ import annotations

import csv
import logging
from collections import defaultdict
from pathlib import Path
from typing import Optional

import numpy as np
from scipy import sparse
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
#  1. Sparse graph construction
# ──────────────────────────────────────────────────────────────────────────────

def build_knn_graph(
    features: np.ndarray,
    spatial: np.ndarray,
    k: int = 20,
    spatial_weight: float = 0.3,
) -> tuple[sparse.csr_matrix, np.ndarray]:
    """Build a sparse K-nn similarity graph combining feature and spatial info.

    Returns
    -------
    adjacency : scipy.sparse.csr_matrix (n, n)
        Symmetric sparse affinity matrix.
    edges : (E, 2) int array
        Edge list (i, j) with i < j for the upper-triangle.
    """
    n = features.shape[0]
    k = min(k, n - 1)
    logger.info("build_knn_graph: n=%d, k=%d, spatial_weight=%.2f", n, k, spatial_weight)

    # Feature-space KNN
    feat_nn = NearestNeighbors(n_neighbors=k + 1, metric="euclidean", algorithm="auto")
    feat_nn.fit(features)
    feat_dist, feat_idx = feat_nn.kneighbors(features)  # (n, k+1), includes self

    # Spatial-space KNN
    sp_nn = NearestNeighbors(n_neighbors=k + 1, metric="euclidean", algorithm="auto")
    sp_nn.fit(spatial)
    sp_dist, sp_idx = sp_nn.kneighbors(spatial)

    # Pre-compute median scales
    sigma_feat = float(np.median(feat_dist[:, 1:])) + 1e-8
    sigma_sp = float(np.median(sp_dist[:, 1:])) + 1e-8
    # Pre-compute median spatial distance for fallback
    median_sp_dist = float(np.median(sp_dist[:, 1:]))

    # Build sparse adjacency using COO format
    rows_list = []
    cols_list = []
    vals_list = []

    # Build spatial lookup: for each cell, map neighbor index → spatial distance
    # sp_idx[i] = array of spatial neighbor indices, sp_dist[i] = their distances
    for i in range(n):
        sp_neighbor_map = dict(zip(sp_idx[i], sp_dist[i]))
        for rank in range(1, k + 1):
            j = int(feat_idx[i, rank])
            d_feat = feat_dist[i, rank]
            d_sp = sp_neighbor_map.get(j, median_sp_dist)

            w_feat = np.exp(-0.5 * (d_feat / sigma_feat) ** 2)
            w_sp = np.exp(-0.5 * (d_sp / sigma_sp) ** 2)
            w = (1 - spatial_weight) * w_feat + spatial_weight * w_sp
            rows_list.append(i)
            cols_list.append(j)
            vals_list.append(w)

    # Symmetrise via max
    row_arr = np.array(rows_list, dtype=np.int64)
    col_arr = np.array(cols_list, dtype=np.int64)
    val_arr = np.array(vals_list, dtype=np.float64)

    # Also add transposed edges
    row_all = np.concatenate([row_arr, col_arr])
    col_all = np.concatenate([col_arr, row_arr])
    val_all = np.concatenate([val_arr, val_arr])

    # Build COO → CSR, duplicates are summed; we want max instead.
    # Use coo_matrix then convert to lil for max, but for efficiency:
    # Since values are already positive and we want max, we can use coo → csr
    # and then clip. Actually, csr sums duplicates. Instead, let's keep the
    # approach simple: build csr with max by using a different strategy.
    adj = sparse.coo_matrix((val_all, (row_all, col_all)), shape=(n, n))
    # coo_matrix sums duplicates when converted. To get max instead:
    # We can use np.maximum on the data after conversion, but the simplest
    # correct approach: convert to lil and overwrite.
    adj = adj.tolil()
    # For each (i,j) pair that appeared both directions, LIL already summed them.
    # Since our values are symmetric by construction (we added both directions),
    # the sum is 2*w. We need to halve it... but actually some edges may only
    # appear once. Let's just rebuild cleanly.

    # Clean approach: build upper triangle only, then symmetrise
    adj_coo = sparse.coo_matrix((val_arr, (row_arr, col_arr)), shape=(n, n))
    adj_coo = adj_coo.maximum(adj_coo.T)  # element-wise max with transpose
    adj_coo.setdiag(0)
    adj_coo.eliminate_zeros()
    adjacency = adj_coo.tocsr()

    # Extract upper-triangle edge list
    adj_upper = sparse.triu(adjacency, k=1, format="coo")
    edges = np.column_stack([adj_upper.row, adj_upper.col])

    logger.info("K-nn graph built: nnz=%d, edges=%d", adjacency.nnz, len(edges))
    return adjacency, edges


# ──────────────────────────────────────────────────────────────────────────────
#  2. Subsampling + partitioning (sparse co-occurrence)
# ──────────────────────────────────────────────────────────────────────────────

def _leiden_partition(
    edges: np.ndarray,
    weights: np.ndarray,
    n_nodes: int,
    resolution: float = 1.0,
    seed: int = 42,
) -> np.ndarray:
    """Run Leiden community detection on an edge list.

    Returns
    -------
    labels : (n_nodes,) int array
    """
    import igraph as ig
    import leidenalg as la
    g = ig.Graph(n=n_nodes, edges=edges.tolist(), directed=False)
    g.es["weight"] = weights.tolist()
    partition = la.find_partition(
        g, la.RBConfigurationVertexPartition,
        weights="weight", resolution_parameter=resolution,
        n_iterations=10,
    )
    return np.array(partition.membership, dtype=int)


def subsample_and_partition(
    adjacency: sparse.spmatrix,
    n_subsamples: int = 10,
    subsample_frac: float = 0.8,
    resolution: float = 1.0,
    seed: int = 42,
) -> sparse.csr_matrix:
    """Sparse co-occurrence accumulation via subsampled Leiden partitions.

    Instead of building a dense N×N co-occurrence matrix, we track edge-level
    co-occurrence: for each edge (i,j) in the K-nn graph, count how many
    subsamples placed i and j in the same community.

    Returns
    -------
    cooccurrence : scipy.sparse.csr_matrix (n, n)
        Sparse co-occurrence frequencies (symmetric, values in [0, 1]).
    """
    n = adjacency.shape[0]
    rng = np.random.RandomState(seed)
    sub_size = max(int(n * subsample_frac), 20)

    # Extract edge list and weights from sparse adjacency
    adj_coo = adjacency.tocoo()
    all_edges = np.column_stack([adj_coo.row, adj_coo.col])
    all_weights = adj_coo.data
    # Keep only upper triangle to avoid double counting
    mask_upper = adj_coo.row < adj_coo.col
    edges_upper = all_edges[mask_upper]
    weights_upper = all_weights[mask_upper]

    # Edge co-occurrence counter: edge_idx → count of same-community
    edge_cooccurrence = defaultdict(int)

    for _iter in range(n_subsamples):
        idx = rng.choice(n, size=sub_size, replace=False)
        idx_sorted = np.sort(idx)
        # Map global node index → local subgraph index
        global_to_local = {int(g): l for l, g in enumerate(idx_sorted)}

        # Extract induced subgraph edges
        sub_mask = np.array([
            (int(e[0]) in global_to_local and int(e[1]) in global_to_local)
            for e in edges_upper
        ])
        sub_edges_global = edges_upper[sub_mask]
        sub_weights = weights_upper[sub_mask]

        if len(sub_edges_global) == 0:
            continue

        # Remap to local indices
        sub_edges_local = np.array([
            [global_to_local[int(e[0])], global_to_local[int(e[1])]]
            for e in sub_edges_global
        ])
        sub_labels = _leiden_partition(
            sub_edges_local, sub_weights, len(idx_sorted),
            resolution=resolution, seed=seed + _iter,
        )

        # Count co-occurrence for edges in same community
        for e_idx in range(len(sub_edges_global)):
            gi, gj = int(sub_edges_global[e_idx, 0]), int(sub_edges_global[e_idx, 1])
            li, lj = global_to_local[gi], global_to_local[gj]
            if sub_labels[li] == sub_labels[lj]:
                # Use a canonical key (smaller index first)
                key = (min(gi, gj), max(gi, gj))
                edge_cooccurrence[key] += 1

    # Build sparse co-occurrence matrix from edge counts
    if not edge_cooccurrence:
        logger.warning("No co-occurrence edges found across subsamples.")
        return sparse.csr_matrix((n, n), dtype=np.float64)

    keys = list(edge_cooccurrence.keys())
    coo_rows = np.array([k[0] for k in keys], dtype=np.int64)
    coo_cols = np.array([k[1] for k in keys], dtype=np.int64)
    coo_vals = np.array([edge_cooccurrence[k] for k in keys], dtype=np.float64)
    coo_vals /= max(n_subsamples, 1)

    # Symmetrise
    coo_all_rows = np.concatenate([coo_rows, coo_cols])
    coo_all_cols = np.concatenate([coo_cols, coo_rows])
    coo_all_vals = np.concatenate([coo_vals, coo_vals])

    cooccurrence = sparse.coo_matrix(
        (coo_all_vals, (coo_all_rows, coo_all_cols)), shape=(n, n)
    ).tocsr()

    logger.info(
        "Co-occurrence computed: %d subsamples, %d non-zero entries",
        n_subsamples, cooccurrence.nnz,
    )
    return cooccurrence


# ──────────────────────────────────────────────────────────────────────────────
#  3. Final partition on sparse resampled graph
# ──────────────────────────────────────────────────────────────────────────────

def final_partition(
    cooccurrence: sparse.spmatrix,
    min_metacell_size: int = 20,
    resolution: float = 1.0,
    seed: int = 42,
) -> np.ndarray:
    """Threshold sparse co-occurrence and run final Leiden partition.

    Parameters
    ----------
    cooccurrence : scipy.sparse (n, n)
        Pairwise co-occurrence frequencies (upper triangle).
    min_metacell_size : int
        Minimum community size; smaller communities get merged.
    resolution : float
        Leiden resolution parameter (higher → more clusters).
    seed : int

    Returns
    -------
    labels : (n,) int array with labels 0, 1, 2, ...
    """
    n = cooccurrence.shape[0]

    # Get non-zero values for threshold calculation
    coo = cooccurrence.tocoo()
    upper_mask = coo.row < coo.col
    nonzero_vals = coo.data[upper_mask]

    if len(nonzero_vals) == 0:
        logger.warning("No co-occurrence edges; returning single cluster.")
        return np.zeros(n, dtype=int)

    threshold = float(np.median(nonzero_vals)) * 0.5
    logger.info("Co-occurrence threshold: %.4f (median=%.4f)", threshold, float(np.median(nonzero_vals)))

    # Apply threshold
    above = np.abs(coo.data) >= threshold
    keep = above & (coo.row < coo.col)  # upper triangle only
    if keep.sum() == 0:
        logger.warning("Threshold eliminated all edges; returning single cluster.")
        return np.zeros(n, dtype=int)

    edges = np.column_stack([coo.row[keep], coo.col[keep]])
    weights = coo.data[keep]

    labels = _leiden_partition(edges, weights, n, resolution=resolution, seed=seed)

    # Merge small communities
    labels = _merge_small_communities(labels, cooccurrence, min_metacell_size)
    labels = _reindex_labels(labels)
    return labels


def _merge_small_communities(
    labels: np.ndarray,
    cooccurrence: sparse.spmatrix,
    min_size: int,
) -> np.ndarray:
    """Merge small communities into the most-connected large community (sparse)."""
    unique, counts = np.unique(labels, return_counts=True)
    large = set(unique[counts >= min_size].tolist())
    if not large:
        return labels
    small = unique[counts < min_size]

    for lab in small:
        members = np.where(labels == lab)[0]
        best_large = None
        best_score = -1.0
        for ll in large:
            ll_members = np.where(labels == ll)[0]
            # Sparse sum of co-occurrence between members and ll_members
            score = float(cooccurrence[np.ix_(members, ll_members)].sum())
            if score > best_score:
                best_score = score
                best_large = ll
        if best_large is not None:
            labels[members] = best_large
            large.add(best_large)
    return labels


def _reindex_labels(labels: np.ndarray) -> np.ndarray:
    """Re-index labels to contiguous 0..K-1."""
    unique = np.unique(labels)
    mapping = {old: new for new, old in enumerate(unique)}
    return np.array([mapping[l] for l in labels], dtype=int)


# ──────────────────────────────────────────────────────────────────────────────
#  4. Main entry point
# ──────────────────────────────────────────────────────────────────────────────

def graph_constrained_clusters(
    features: np.ndarray,
    spatial: np.ndarray,
    k: int = 20,
    n_subsamples: int = 10,
    subsample_frac: float = 0.8,
    min_metacell_size: int = 20,
    resolution: float = 1.0,
    spatial_weight: float = 0.3,
    seed: int = 42,
) -> np.ndarray:
    """MetaCell-style graph-constrained clustering (sparse implementation).

    Pipeline:
        1. Build sparse K-nn graph from features + spatial
        2. Subsample → Leiden partition (×n_subsamples) → sparse co-occurrence
        3. Threshold co-occurrence → final Leiden partition
        4. Merge small communities

    Parameters
    ----------
    features : (n_cells, n_features)
        Cell-level feature matrix.
    spatial : (n_cells, 2+)
        Spatial coordinates.
    k : int
        Number of nearest neighbours.
    n_subsamples : int
        Number of subsampling iterations.
    subsample_frac : float
        Fraction of cells per subsample.
    min_metacell_size : int
        Minimum community size.
    resolution : float
        Leiden resolution (higher → more clusters).
    spatial_weight : float in [0, 1]
        Weight of spatial distance vs feature distance.
    seed : int
        Random seed.

    Returns
    -------
    cluster_labels : (n_cells,) int array, contiguous from 0.
    """
    logger.info(
        "graph_constrained_clusters: n_cells=%d, n_features=%d, k=%d, "
        "n_subsamples=%d, resolution=%.2f",
        features.shape[0], features.shape[1], k, n_subsamples, resolution,
    )

    # 1. Build sparse K-nn graph
    adjacency, edges = build_knn_graph(features, spatial, k=k,
                                       spatial_weight=spatial_weight)
    logger.info("K-nn graph: %d nodes, %d edges", features.shape[0], len(edges))

    # 2. Subsample + partition → sparse co-occurrence
    cooccurrence = subsample_and_partition(
        adjacency,
        n_subsamples=n_subsamples,
        subsample_frac=subsample_frac,
        resolution=resolution,
        seed=seed,
    )

    # 3. Final partition
    labels = final_partition(
        cooccurrence,
        min_metacell_size=min_metacell_size,
        resolution=resolution,
        seed=seed,
    )
    n_clusters = labels.max() + 1
    logger.info("Final partition: %d clusters", n_clusters)

    return labels


# ──────────────────────────────────────────────────────────────────────────────
#  5. Loading pre-computed MetaCell results
# ──────────────────────────────────────────────────────────────────────────────

def _detect_csv_columns(mapping_file: Path) -> tuple[str, str]:
    """Auto-detect cell ID and cluster column names from a MetaCell mapping CSV.

    Supports formats:
    - cell, cluster
    - cell_id, cluster_id
    - cell_barcode, cluster
    - barcode, cluster_id
    """
    with mapping_file.open("r", encoding="utf-8-sig") as f:
        header = f.readline().strip().split(",")

    # Normalize header names
    header_lower = [h.strip().lower() for h in header]

    # Detect cell ID column
    cell_col = None
    for candidate in ["cell", "cell_id", "cellid", "barcode", "cell_barcode", "obs_name"]:
        if candidate in header_lower:
            cell_col = header[header_lower.index(candidate)].strip()
            break
    if cell_col is None and len(header) >= 1:
        cell_col = header[0].strip()  # fallback to first column

    # Detect cluster column
    cluster_col = None
    for candidate in ["cluster", "cluster_id", "clusterid", "label", "group", "community"]:
        if candidate in header_lower:
            cluster_col = header[header_lower.index(candidate)].strip()
            break
    if cluster_col is None and len(header) >= 2:
        cluster_col = header[1].strip()  # fallback to second column

    return cell_col, cluster_col


def load_metacell_labels(
    metacell_dir: str | Path,
    dataset: str,
    cell_count: int,
    cell_id_column: str | None = None,
    cluster_column: str | None = None,
) -> np.ndarray:
    """Load cluster labels from pre-computed MetaCell output.

    Expected file:
        {metacell_dir}/cluster_mappings/{dataset}_cell_cluster_mapping.csv

    Auto-detects column names if not specified.

    Parameters
    ----------
    metacell_dir : path
        Root directory of MetaCell outputs.
    dataset : str
        Dataset name.
    cell_count : int
        Expected number of cells.
    cell_id_column, cluster_column : str or None
        Column names. If None, auto-detected from the CSV header.

    Returns
    -------
    labels : (cell_count,) int array, contiguous from 0.
    """
    metacell_dir = Path(metacell_dir)
    mapping_file = metacell_dir / "cluster_mappings" / f"{dataset}_cell_cluster_mapping.csv"
    if not mapping_file.is_file():
        raise FileNotFoundError(
            f"MetaCell mapping file not found: {mapping_file}\n"
            f"Expected path: {metacell_dir}/cluster_mappings/{dataset}_cell_cluster_mapping.csv"
        )

    # Auto-detect columns if not specified
    if cell_id_column is None or cluster_column is None:
        detected_cell, detected_cluster = _detect_csv_columns(mapping_file)
        cell_id_column = cell_id_column or detected_cell
        cluster_column = cluster_column or detected_cluster
        logger.info("Auto-detected columns: cell='%s', cluster='%s'", cell_id_column, cluster_column)

    # Read the mapping
    cell_to_cluster: dict[str, str] = {}
    ordered_cell_ids: list[str] = []
    with mapping_file.open("r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            cid = row.get(cell_id_column, "").strip()
            clust = row.get(cluster_column, "").strip()
            if cid and clust:
                cell_to_cluster[cid] = clust
                ordered_cell_ids.append(cid)

    if not cell_to_cluster:
        raise ValueError(f"No valid mappings found in {mapping_file}")

    # Map cluster IDs to contiguous integers (sorted for reproducibility)
    unique_clusters = sorted(set(cell_to_cluster.values()))
    cluster_to_int = {c: i for i, c in enumerate(unique_clusters)}

    labels = np.full(cell_count, -1, dtype=int)

    if len(ordered_cell_ids) == cell_count:
        # Positional match
        for i, cid in enumerate(ordered_cell_ids):
            labels[i] = cluster_to_int[cell_to_cluster[cid]]
        logger.info(
            "Loaded MetaCell labels: %d cells → %d clusters (positional match)",
            cell_count, len(unique_clusters),
        )
    else:
        fill_count = min(len(ordered_cell_ids), cell_count)
        for i in range(fill_count):
            labels[i] = cluster_to_int[cell_to_cluster[ordered_cell_ids[i]]]
        n_unmapped = (labels == -1).sum()
        logger.warning(
            "MetaCell mapping has %d rows but H5AD has %d cells. %d unmapped.",
            len(ordered_cell_ids), cell_count, n_unmapped,
        )

    return labels


def load_metacell_labels_by_obs(
    metacell_dir: str | Path,
    dataset: str,
    cell_ids_in_h5ad: list[str],
    cell_id_column: str | None = None,
    cluster_column: str | None = None,
) -> np.ndarray:
    """Load MetaCell cluster labels matched by cell ID against H5AD obs index.

    Parameters
    ----------
    metacell_dir : path
        Root directory of MetaCell outputs.
    dataset : str
        Dataset name.
    cell_ids_in_h5ad : list[str]
        Cell barcodes from the H5AD obs index.
    cell_id_column, cluster_column : str or None
        Column names. Auto-detected if None.

    Returns
    -------
    labels : (len(cell_ids_in_h5ad),) int array
    """
    metacell_dir = Path(metacell_dir)
    mapping_file = metacell_dir / "cluster_mappings" / f"{dataset}_cell_cluster_mapping.csv"
    if not mapping_file.is_file():
        raise FileNotFoundError(f"MetaCell mapping file not found: {mapping_file}")

    if cell_id_column is None or cluster_column is None:
        detected_cell, detected_cluster = _detect_csv_columns(mapping_file)
        cell_id_column = cell_id_column or detected_cell
        cluster_column = cluster_column or detected_cluster

    cell_to_cluster: dict[str, str] = {}
    with mapping_file.open("r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            cid = row.get(cell_id_column, "").strip()
            clust = row.get(cluster_column, "").strip()
            if cid and clust:
                cell_to_cluster[cid] = clust

    if not cell_to_cluster:
        raise ValueError(f"No valid mappings found in {mapping_file}")

    unique_clusters = sorted(set(cell_to_cluster.values()))
    cluster_to_int = {c: i for i, c in enumerate(unique_clusters)}

    n = len(cell_ids_in_h5ad)
    labels = np.full(n, -1, dtype=int)
    n_mapped = 0
    for i, cid in enumerate(cell_ids_in_h5ad):
        clust = cell_to_cluster.get(cid)
        if clust is not None:
            labels[i] = cluster_to_int[clust]
            n_mapped += 1

    n_unmapped = (labels == -1).sum()
    if n_unmapped > 0:
        logger.warning("MetaCell: %d/%d mapped, %d unmapped.", n_mapped, n, n_unmapped)
    else:
        logger.info("MetaCell labels: %d cells → %d clusters (ID-matched).",
                     n, len(unique_clusters))

    return labels
