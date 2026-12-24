from __future__ import annotations

import argparse
import csv
import math
import re
from dataclasses import dataclass
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import lsmr
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import pairwise_distances
from sklearn.preprocessing import StandardScaler

from metacell_clustering import (
    graph_constrained_clusters,
    load_metacell_labels,
    load_metacell_labels_by_obs,
)


SIGNATURES = {
    "Metabolism": ["HIF1A", "SLC2A1", "LDHA", "PGK1", "ALDOA", "ENO1"],
    "Immune": ["CD8A", "CD8B", "GZMB", "PRF1", "IFNG", "CD274", "PDCD1", "CTLA4", "CD68", "CD163"],
    "Stroma": ["ACTA2", "FAP", "PDPN", "VIM", "FN1", "CDH2", "SNAI1", "TWIST1"],
    "Angiogenesis": ["VEGFA", "VEGFB", "KDR", "FLT1", "PECAM1", "VWF"],
}

ROOT_MARKERS = ["SOX2", "NANOG", "POU5F1", "KLF4", "MYC", "PROM1", "ALDH1A1", "EPCAM", "MKI67", "TOP2A"]
DEFAULT_TIME_COLUMNS = ("timepoint", "T0", "time")

# Preset dataset lists removed in v2.1 — use --h5ad to specify input files explicitly.
# All paths must be provided via command-line arguments; no hardcoded data paths.
DATASETS: list[dict[str, object]] = []
XENIUM_CANCER_DATASETS: list[dict[str, object]] = []


@dataclass
class ClusterData:
    name: str
    node_names: list[str]
    spatial: np.ndarray
    cell_labels: list[str]
    cluster_labels: np.ndarray
    centroids: np.ndarray
    node_features: np.ndarray
    node_programs: np.ndarray
    root_marker: np.ndarray
    local_progression: np.ndarray
    progression_components: dict[str, np.ndarray]
    progression_uncertainty: np.ndarray
    eco_niche: np.ndarray
    strength: np.ndarray
    graph: nx.Graph
    flow: np.ndarray
    direction_confidence: np.ndarray
    outflow: np.ndarray
    inflow: np.ndarray
    divergence: np.ndarray
    low_indegree: np.ndarray
    density: np.ndarray
    boundary: np.ndarray
    time_prior: np.ndarray | None
    dominant_labels: list[str]
    coarse_composition: np.ndarray | None  # (n_clusters, n_coarse_types) fraction matrix, None if no annotation
    coarse_names: list[str]  # coarse type category names (empty if no annotation)
    coarse_labels: list[str] | None  # cell-level coarse type labels (empty if no annotation)


@dataclass
class RootResult:
    dataset: str
    method: str
    root_score: np.ndarray
    candidate: np.ndarray
    region: np.ndarray
    confidence: np.ndarray
    roots: list[str]
    diagnostics: dict[str, float]


def decode(value: object) -> str:
    return value.decode("utf-8", errors="replace") if isinstance(value, bytes) else str(value)


def read_obs_column(obs: h5py.Group, col: str) -> list[str]:
    obj = obs[col]
    if isinstance(obj, h5py.Group) and "codes" in obj and "categories" in obj:
        cats = [decode(x) for x in obj["categories"][()]]
        return [cats[int(code)] if int(code) >= 0 else "<NA>" for code in obj["codes"][()]]
    data = obj[()]
    if getattr(data, "dtype", None) is not None and (data.dtype.kind == "S" or data.dtype == object):
        return [decode(x) for x in data]
    return [str(x) for x in data.tolist()]


def read_obs_index(obs: h5py.Group) -> list[str]:
    """Read the obs index (cell barcodes) from an H5AD file's obs group."""
    if "_index" in obs:
        return [decode(x) for x in obs["_index"][()]]
    # Fallback: use the first column-like dataset
    for key in obs:
        obj = obs[key]
        if isinstance(obj, h5py.Dataset):
            return [decode(x) for x in obj[()]]
    return []


def read_csr(group: h5py.Group) -> sparse.csr_matrix:
    shape = tuple(int(x) for x in group.attrs["shape"])
    return sparse.csr_matrix((group["data"][()], group["indices"][()], group["indptr"][()]), shape=shape)


def read_matrix(h5: h5py.File) -> sparse.csr_matrix | np.ndarray:
    for key in ("layers/log_normalized", "X"):
        if key in h5:
            obj = h5[key]
            if isinstance(obj, h5py.Group):
                return read_csr(obj)
            return obj[()]
    raise KeyError("No expression matrix found")


def read_genes(h5: h5py.File) -> list[str]:
    var = h5["var"]
    key = "gene_name" if "gene_name" in var else "_index"
    return [decode(x).upper() for x in var[key][()]]


def read_obsm(h5: h5py.File, key: str) -> np.ndarray | None:
    path = f"obsm/{key}"
    if path not in h5:
        return None
    obj = h5[path]
    return obj[()] if isinstance(obj, h5py.Dataset) else None


def normalize01(values: np.ndarray) -> np.ndarray:
    x = np.asarray(values, dtype=float)
    lo = np.nanmin(x)
    hi = np.nanmax(x)
    if not np.isfinite(lo) or not np.isfinite(hi) or hi - lo < 1e-12:
        return np.zeros_like(x, dtype=float)
    return (x - lo) / (hi - lo)


def zscore(values: np.ndarray) -> np.ndarray:
    x = np.asarray(values, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    if x.shape[0] <= 1:
        return np.zeros_like(x, dtype=float)
    return StandardScaler().fit_transform(x)


def signature_scores(matrix: sparse.csr_matrix | np.ndarray, genes: list[str], signatures: dict[str, list[str]]) -> tuple[np.ndarray, dict[str, list[str]]]:
    gene_to_idx = {gene: i for i, gene in enumerate(genes)}
    scores = []
    used: dict[str, list[str]] = {}
    for name, gene_list in signatures.items():
        idx = [gene_to_idx[g] for g in gene_list if g in gene_to_idx]
        used[name] = [genes[i] for i in idx]
        if idx:
            vals = np.asarray(matrix[:, idx].mean(axis=1)).ravel()
        else:
            vals = np.zeros(matrix.shape[0], dtype=float)
        scores.append(vals)
    return np.vstack(scores).T, used


def parse_time_values(values: list[str]) -> np.ndarray | None:
    if not values:
        return None
    nums = []
    for value in values:
        match = re.search(r"-?\d+(?:\.\d+)?", str(value))
        nums.append(float(match.group(0)) if match else np.nan)
    arr = np.asarray(nums, dtype=float)
    if np.isfinite(arr).sum() >= max(3, len(arr) // 10):
        fill = np.nanmedian(arr[np.isfinite(arr)])
        return np.where(np.isfinite(arr), arr, fill)
    unique = {v: i for i, v in enumerate(sorted(set(values)))}
    if len(unique) > 1:
        return np.asarray([unique[v] for v in values], dtype=float)
    return None


def cluster_means(values: np.ndarray, labels: np.ndarray, n_clusters: int) -> np.ndarray:
    out = np.zeros((n_clusters, values.shape[1]), dtype=float)
    for i in range(n_clusters):
        mask = labels == i
        if np.any(mask):
            out[i] = values[mask].mean(axis=0)
    return out


def cluster_scalar_means(values: np.ndarray, labels: np.ndarray, n_clusters: int) -> np.ndarray:
    out = np.zeros(n_clusters, dtype=float)
    for i in range(n_clusters):
        mask = labels == i
        out[i] = float(np.mean(values[mask])) if np.any(mask) else 0.0
    return out


def dominant_labels(labels: list[str], cluster_labels: np.ndarray, n_clusters: int) -> list[str]:
    arr = np.asarray(labels, dtype=object)
    out = []
    for i in range(n_clusters):
        vals, counts = np.unique(arr[cluster_labels == i], return_counts=True)
        out.append(str(vals[int(np.argmax(counts))]) if len(vals) else "cell")
    return out


def compute_coarse_composition(
    coarse_labels: list[str],
    cluster_labels: np.ndarray,
    n_clusters: int,
) -> tuple[np.ndarray, list[str]]:
    """Compute per-cluster coarse type fraction matrix.

    Reads cell_type_coarse (from spatial_cell_annotator pipeline) and computes
    the fraction of each coarse type within every cluster. This provides a
    data-driven, high-dimensional representation that replaces the hardcoded
    4-program bottleneck.

    Returns:
        composition: (n_clusters, n_coarse_types) float array, rows sum to 1
        names: ordered list of coarse type names
    """
    arr = np.asarray(coarse_labels, dtype=object)
    categories = sorted(set(arr.tolist()) - {"Other", "<NA>", "nan", ""})
    if not categories:
        return np.empty((n_clusters, 0), dtype=float), []
    cat_to_idx = {c: i for i, c in enumerate(categories)}
    composition = np.zeros((n_clusters, len(categories)), dtype=float)
    for i in range(n_clusters):
        mask = cluster_labels == i
        if not np.any(mask):
            continue
        cluster_arr = arr[mask]
        for c in cluster_arr:
            if c in cat_to_idx:
                composition[i, cat_to_idx[c]] += 1.0
        row_sum = composition[i].sum()
        if row_sum > 0:
            composition[i] /= row_sum
    return composition, categories


def build_features(
    spatial: np.ndarray,
    pca: np.ndarray | None,
    program_scores: np.ndarray,
    root_marker: np.ndarray,
    coarse_composition: np.ndarray | None = None,
) -> np.ndarray:
    """Build cell-level feature matrix for clustering.

    When coarse_composition (from spatial_cell_annotator) is available, it
    replaces part of the program score weight with data-driven cell-type
    composition, breaking the 4-hardcoded-program constraint.
    """
    parts = [zscore(spatial) * 1.20]
    if pca is not None:
        parts.append(zscore(pca[:, : min(10, pca.shape[1])]) * 0.60)
    if coarse_composition is not None and coarse_composition.shape[1] > 0:
        # Data-driven coarse composition augments/replaces part of program weight
        parts.append(zscore(program_scores) * 0.70)  # reduced from 1.10
        parts.append(zscore(coarse_composition) * 0.80)  # new: data-driven
    else:
        parts.append(zscore(program_scores) * 1.10)  # original weight
    if np.std(root_marker) > 1e-12:
        parts.append(zscore(root_marker) * 0.35)
    return np.hstack(parts)


def build_graph(centroids: np.ndarray, features: np.ndarray, k_spatial: int = 7, k_feature: int = 6) -> tuple[np.ndarray, nx.Graph, np.ndarray]:
    n = centroids.shape[0]
    spatial_dist = pairwise_distances(centroids)
    feature_dist = pairwise_distances(features)
    spatial_scale = np.median(spatial_dist[spatial_dist > 0]) + 1e-8
    feature_scale = np.median(feature_dist[feature_dist > 0]) + 1e-8
    spatial_aff = np.exp(-spatial_dist / spatial_scale)
    feature_aff = np.exp(-feature_dist / feature_scale)
    strength = np.sqrt(np.clip(spatial_aff, 0, 1) * np.clip(feature_aff, 0, 1))
    np.fill_diagonal(strength, 0.0)

    graph = nx.Graph()
    names = [f"C{i:02d}" for i in range(n)]
    graph.add_nodes_from(names)
    for i in range(n):
        candidates = set(np.argsort(spatial_dist[i])[1 : k_spatial + 1])
        candidates.update(np.argsort(feature_dist[i])[1 : k_feature + 1])
        for j in candidates:
            j = int(j)
            if i == j:
                continue
            s = float(strength[i, j])
            graph.add_edge(names[i], names[j], weight=1.0 / (s + 1e-3), strength=s)
    if not nx.is_connected(graph):
        comps = list(nx.connected_components(graph))
        for a, b in zip(comps[:-1], comps[1:]):
            best = None
            for node_a in a:
                ia = int(node_a[1:])
                for node_b in b:
                    ib = int(node_b[1:])
                    candidate = (spatial_dist[ia, ib], ia, ib)
                    if best is None or candidate < best:
                        best = candidate
            if best is not None:
                _, ia, ib = best
                s = float(strength[ia, ib])
                graph.add_edge(names[ia], names[ib], weight=1.0 / (s + 1e-3), strength=s)
    return strength, graph, spatial_dist


def orient_component(values: np.ndarray, reference: np.ndarray) -> np.ndarray:
    component = normalize01(values)
    if np.std(component) <= 1e-12 or np.std(reference) <= 1e-12:
        return component
    corr = float(np.corrcoef(component, reference)[0, 1])
    return 1.0 - component if np.isfinite(corr) and corr < 0 else component


def diffusion_component(graph: nx.Graph, n_nodes: int) -> np.ndarray:
    adjacency = nx.to_numpy_array(
        graph,
        nodelist=[f"C{i:02d}" for i in range(n_nodes)],
        weight="strength",
        dtype=float,
    )
    degree = adjacency.sum(axis=1)
    inv_sqrt = np.divide(1.0, np.sqrt(degree), out=np.zeros_like(degree), where=degree > 1e-12)
    laplacian = np.eye(n_nodes) - inv_sqrt[:, None] * adjacency * inv_sqrt[None, :]
    _, vectors = np.linalg.eigh(laplacian)
    return normalize01(vectors[:, 1] if n_nodes > 1 else np.zeros(n_nodes, dtype=float))


def infer_consensus_progression(
    node_features: np.ndarray,
    node_programs: np.ndarray,
    time_prior: np.ndarray | None,
    graph: nx.Graph,
) -> tuple[np.ndarray, dict[str, np.ndarray], np.ndarray]:
    x = zscore(node_features)
    _, _, vt = np.linalg.svd(x, full_matrices=False)
    pc1_raw = x @ vt[0]
    program = normalize01(np.mean(zscore(node_programs), axis=1))
    reference = normalize01(time_prior) if time_prior is not None and np.std(time_prior) > 1e-12 else program
    components = {
        "diffusion": orient_component(diffusion_component(graph, len(node_features)), reference),
        "program": orient_component(program, reference),
        "pc1": orient_component(pc1_raw, reference),
    }
    if time_prior is not None and np.std(time_prior) > 1e-12:
        components["time"] = normalize01(time_prior)
        weights = {"diffusion": 0.25, "program": 0.20, "pc1": 0.15, "time": 0.40}
    else:
        weights = {"diffusion": 0.40, "program": 0.35, "pc1": 0.25}
    p = sum(weights[name] * components[name] for name in weights)
    uncertainty = np.std(np.vstack([components[name] for name in weights]), axis=0)
    smoothed = p.copy()
    for name in graph.nodes:
        i = int(name[1:])
        neigh = [int(n[1:]) for n in graph.neighbors(name)]
        if neigh:
            smoothed[i] = 0.70 * p[i] + 0.30 * float(np.mean(p[neigh]))
    return normalize01(smoothed), components, normalize01(uncertainty)


def build_flow(
    graph: nx.Graph,
    strength: np.ndarray,
    progression: np.ndarray,
    progression_components: dict[str, np.ndarray] | None = None,
    kappa: float = 2.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = strength.shape[0]
    flow = np.zeros((n, n), dtype=float)
    direction_confidence = np.zeros((n, n), dtype=float)
    edge_diffs = np.asarray(
        [progression[int(b[1:])] - progression[int(a[1:])] for a, b in graph.edges],
        dtype=float,
    )
    med = float(np.median(edge_diffs)) if edge_diffs.size else 0.0
    mad = float(np.median(np.abs(edge_diffs - med))) if edge_diffs.size else 1.0
    if mad <= 1e-8:
        mad = float(np.std(edge_diffs)) + 1e-8
    for a, b in graph.edges:
        i = int(a[1:])
        j = int(b[1:])
        s = float(strength[i, j])
        delta = float(progression[j] - progression[i])
        gate = stable_sigmoid(kappa * delta / (mad + 1e-8))
        if progression_components:
            votes = np.asarray(
                [values[j] > values[i] for values in progression_components.values()],
                dtype=float,
            )
            certainty = abs(2.0 * float(np.mean(votes)) - 1.0)
        else:
            certainty = 1.0
        confidence = 0.50 + 0.50 * certainty
        direction_confidence[i, j] = direction_confidence[j, i] = confidence
        flow[i, j] = s * gate * confidence
        flow[j, i] = s * (1.0 - gate) * confidence
    outflow = flow.sum(axis=1)
    inflow = flow.sum(axis=0)
    divergence = outflow - inflow
    low_indegree = 1.0 - normalize01(inflow)
    return flow, outflow, inflow, divergence, low_indegree, direction_confidence


def load_cluster_data(config: dict[str, object]) -> tuple[ClusterData, dict[str, list[str]]]:
    name = str(config["name"])
    h5ad = Path(config["h5ad"])
    n_clusters = int(config["n_clusters"])
    # ── Clustering method selection ──
    # "kmeans" (default), "graph_constrained", or "metacell_file"
    clustering_method = str(config.get("clustering_method", "kmeans")).lower()
    metacell_dir = config.get("metacell_dir")  # required when method == "metacell_file"
    # Graph-constrained clustering hyper-parameters (optional overrides)
    gc_k = int(config.get("gc_k", 20))
    gc_n_subsamples = int(config.get("gc_n_subsamples", 10))
    gc_min_metacell_size = int(config.get("gc_min_metacell_size", 20))
    gc_resolution = float(config.get("gc_resolution", 1.0))
    gc_spatial_weight = float(config.get("gc_spatial_weight", 0.3))

    with h5py.File(h5ad, "r") as h5:
        spatial = np.asarray(h5["obsm/spatial"][()], dtype=float)
        matrix = read_matrix(h5)
        genes = read_genes(h5)
        programs, used_program_genes = signature_scores(matrix, genes, SIGNATURES)
        root_marker_cells, used_root_markers = signature_scores(matrix, genes, {"root_marker": ROOT_MARKERS})
        root_marker_cells = root_marker_cells[:, 0]
        pca = read_obsm(h5, "X_pca")
        if "cell_type" in h5["obs"]:
            cell_labels = read_obs_column(h5["obs"], "cell_type")
        elif "phenotypes" in h5["obs"]:
            cell_labels = read_obs_column(h5["obs"], "phenotypes")
        else:
            cell_labels = ["cell"] * spatial.shape[0]
        # Read coarse cell type annotation (from spatial_cell_annotator pipeline)
        coarse_labels = None
        if "cell_type_coarse" in h5["obs"]:
            coarse_labels = read_obs_column(h5["obs"], "cell_type_coarse")
        # Read obs index (cell barcodes) for metacell_file matching
        obs_index = read_obs_index(h5["obs"])
        time_values = None
        time_columns = tuple(config.get("time_columns", DEFAULT_TIME_COLUMNS))
        used_time_column = None
        for col in time_columns:
            if col in h5["obs"]:
                time_values = parse_time_values(read_obs_column(h5["obs"], col))
                if time_values is not None:
                    used_time_column = col
                    break

    # Compute cell-level coarse composition if annotation available
    cell_coarse_comp = None
    coarse_names = []
    if coarse_labels is not None:
        unique_coarse = sorted(set(coarse_labels) - {"Other", "<NA>", "nan", ""})
        if unique_coarse:
            cat_to_idx = {c: i for i, c in enumerate(unique_coarse)}
            cell_coarse_comp = np.zeros((spatial.shape[0], len(unique_coarse)), dtype=float)
            for ci, label in enumerate(coarse_labels):
                if label in cat_to_idx:
                    cell_coarse_comp[ci, cat_to_idx[label]] = 1.0
            coarse_names = unique_coarse
    features = build_features(spatial, pca, programs, root_marker_cells, cell_coarse_comp)

    # ── Clustering step: choose method based on config ──
    if clustering_method == "graph_constrained":
        cluster_labels = graph_constrained_clusters(
            features, spatial,
            k=gc_k,
            n_subsamples=gc_n_subsamples,
            min_metacell_size=gc_min_metacell_size,
            resolution=gc_resolution,
            spatial_weight=gc_spatial_weight,
        )
        # Filter out any cells labelled -1 (unassigned) — assign to nearest cluster
        if (cluster_labels == -1).any():
            from sklearn.neighbors import NearestNeighbors as _NN
            assigned = cluster_labels >= 0
            nn = _NN(n_neighbors=1).fit(features[assigned])
            _, idx = nn.kneighbors(features[~assigned])
            cluster_labels[~assigned] = cluster_labels[np.where(assigned)[0][idx.ravel()]]
        # Re-index to contiguous 0..K-1
        unique = np.unique(cluster_labels)
        mapping = {old: new for new, old in enumerate(unique)}
        cluster_labels = np.array([mapping[l] for l in cluster_labels], dtype=int)
    elif clustering_method == "metacell_file":
        if metacell_dir is None:
            raise ValueError(
                "clustering_method='metacell_file' requires 'metacell_dir' in config."
            )
        if obs_index:
            cluster_labels = load_metacell_labels_by_obs(
                metacell_dir, name, obs_index,
            )
        else:
            cluster_labels = load_metacell_labels(
                metacell_dir, name, spatial.shape[0],
            )
        # Handle unmapped cells (-1) by assigning to nearest cluster
        if (cluster_labels == -1).any():
            assigned = cluster_labels >= 0
            if assigned.sum() == 0:
                raise ValueError("All cells are unmapped in MetaCell results.")
            from sklearn.neighbors import NearestNeighbors as _NN
            nn = _NN(n_neighbors=1).fit(features[assigned])
            _, idx = nn.kneighbors(features[~assigned])
            cluster_labels[~assigned] = cluster_labels[np.where(assigned)[0][idx.ravel()]]
        unique = np.unique(cluster_labels)
        mapping = {old: new for new, old in enumerate(unique)}
        cluster_labels = np.array([mapping[l] for l in cluster_labels], dtype=int)
    else:
        # Default: MiniBatchKMeans
        n_clusters = min(n_clusters, max(8, features.shape[0] // 35))
        model = MiniBatchKMeans(n_clusters=n_clusters, random_state=17, n_init=20, batch_size=8192)
        cluster_labels = model.fit_predict(features)
    n = int(cluster_labels.max()) + 1
    node_names = [f"C{i:02d}" for i in range(n)]
    centroids = cluster_means(spatial, cluster_labels, n)
    node_features = cluster_means(features, cluster_labels, n)
    node_programs = cluster_means(programs, cluster_labels, n)
    root_marker = cluster_scalar_means(root_marker_cells, cluster_labels, n)
    # Compute cluster-level coarse composition from cell-level annotation
    coarse_composition = None
    if coarse_labels is not None and cell_coarse_comp is not None:
        coarse_composition, coarse_names = compute_coarse_composition(
            coarse_labels, cluster_labels, n
        )
    time_prior = cluster_scalar_means(time_values, cluster_labels, n) if time_values is not None else None
    strength, graph, spatial_dist = build_graph(centroids, node_features)
    local_progression, progression_components, progression_uncertainty = infer_consensus_progression(
        node_features, node_programs, time_prior, graph
    )
    flow, outflow, inflow, divergence, low_indegree, direction_confidence = build_flow(
        graph, strength, local_progression, progression_components
    )
    eco_k = min(4, max(2, n // 12))
    eco_niche = MiniBatchKMeans(n_clusters=eco_k, random_state=23, n_init=20, batch_size=128).fit_predict(zscore(node_features))
    mean_neighbor_dist = np.mean(np.sort(spatial_dist + np.eye(n) * 1e12, axis=1)[:, :5], axis=1)
    density = 1.0 / (mean_neighbor_dist + 1e-8)
    center = np.median(centroids, axis=0)
    boundary = normalize01(np.linalg.norm(centroids - center, axis=1))
    labels = dominant_labels(cell_labels, cluster_labels, n)
    coarse_composition_final = coarse_composition  # may be None
    coarse_names_final = coarse_names if coarse_composition is not None else []
    used = dict(used_program_genes)
    used["root_marker"] = used_root_markers["root_marker"]
    used["progression_evidence"] = sorted(progression_components)
    used["coarse_types"] = coarse_names_final
    used["time_column"] = [used_time_column] if used_time_column else []
    return (
        ClusterData(
            name=name,
            node_names=node_names,
            spatial=spatial,
            cell_labels=cell_labels,
            cluster_labels=cluster_labels,
            centroids=centroids,
            node_features=node_features,
            node_programs=node_programs,
            root_marker=root_marker,
            local_progression=local_progression,
            progression_components=progression_components,
            progression_uncertainty=progression_uncertainty,
            eco_niche=eco_niche,
            strength=strength,
            graph=graph,
            flow=flow,
            direction_confidence=direction_confidence,
            outflow=outflow,
            inflow=inflow,
            divergence=divergence,
            low_indegree=low_indegree,
            density=normalize01(density),
            boundary=boundary,
            time_prior=time_prior,
            dominant_labels=labels,
            coarse_composition=coarse_composition_final,
            coarse_names=coarse_names_final,
            coarse_labels=coarse_labels,
        ),
        used,
    )


def adaptive_root_count_score(data: ClusterData, root_idx: list[int], score: np.ndarray, lambda_k: float = 0.04) -> float:
    if not root_idx:
        return -np.inf
    roots = [data.node_names[i] for i in root_idx]
    root_arr = np.asarray(root_idx, dtype=int)
    non = np.asarray([i for i in range(len(data.node_names)) if i not in root_idx], dtype=int)
    root_dist = mixed_root_distance(data)
    if len(root_idx) > 1:
        d = root_dist[np.ix_(root_arr, root_arr)]
        positive = d[d > 0]
        sep = min(1.0, float(np.mean(positive)) / (np.median(root_dist[root_dist > 0]) + 1e-8)) if positive.size and np.any(root_dist > 0) else 0.0
    else:
        sep = 0.0
    out_enrich = float(np.mean(data.outflow[root_arr]) / (np.mean(data.outflow[non]) + 1e-8)) if len(non) else 1.0
    out_score = min(1.0, out_enrich / 2.0)
    div_score = float(np.mean(normalize01(data.divergence)[root_arr]))
    low_in_score = float(np.mean(data.low_indegree[root_arr]))
    source = 0.45 * out_score + 0.35 * div_score + 0.20 * low_in_score
    early = float(np.mean(1.0 - data.local_progression[root_arr]))
    confidence = float(np.mean(score[root_arr]))
    tree = score_tree(data, roots)["tree_quality_score"]
    raw = 0.25 * confidence + 0.20 * sep + 0.25 * source + 0.15 * early + 0.15 * tree
    penalty = lambda_k * len(root_idx) / math.sqrt(max(1, len(data.node_names)))
    return raw - penalty


def select_adaptive_root_prefix(data: ClusterData, selected: list[int], score: np.ndarray, min_roots: int = 2, tolerance: float = 0.02) -> list[int]:
    if len(selected) <= min_roots:
        return selected
    scored = []
    for k in range(min_roots + 1, len(selected) + 1):
        trial = selected[:k]
        scored.append((k, adaptive_root_count_score(data, trial, score)))
    scored.append((min_roots, adaptive_root_count_score(data, selected[:min_roots], score)))
    best_score = max(value for _, value in scored)
    chosen_k = max(k for k, value in scored if value >= best_score - tolerance)
    return selected[:chosen_k]


def connected_candidate_regions(data: ClusterData, candidate: np.ndarray, score: np.ndarray, min_roots: int = 2) -> tuple[np.ndarray, list[str]]:
    n = len(data.node_names)
    cand = np.asarray(candidate, dtype=bool).copy()
    if cand.sum() < min_roots:
        cand[np.argsort(-score)[:min_roots]] = True

    distances = pairwise_distances(data.centroids)
    positive_distances = distances[distances > 0]
    min_separation = 0.35 * float(np.median(positive_distances)) if positive_distances.size else 0.0
    selected: list[int] = []
    for i in np.where(cand)[0][np.argsort(-score[cand])]:
        if all(distances[int(i), j] >= min_separation for j in selected):
            selected.append(int(i))
    if len(selected) < min_roots:
        for i in np.argsort(-score):
            if int(i) not in selected and all(distances[int(i), j] >= min_separation for j in selected):
                selected.append(int(i))
            if len(selected) >= min_roots:
                break
    if len(selected) < min_roots:
        for i in np.argsort(-score):
            if int(i) not in selected:
                selected.append(int(i))
            if len(selected) >= min_roots:
                break

    selected = select_adaptive_root_prefix(data, selected, score, min_roots=min_roots)
    roots = [data.node_names[i] for i in selected]
    region = np.full(n, -1, dtype=int)
    root_idx = np.asarray([int(root[1:]) for root in roots], dtype=int)
    for i in np.where(cand)[0]:
        nearest = int(np.argmin(distances[int(i), root_idx]))
        region[int(i)] = nearest
    for rid, i in enumerate(root_idx):
        region[int(i)] = rid
    return region, roots


def finalize_result(data: ClusterData, method: str, score: np.ndarray, candidate: np.ndarray, confidence: np.ndarray, diagnostics: dict[str, float] | None = None) -> RootResult:
    score = normalize01(score)
    confidence = normalize01(confidence)
    region, roots = connected_candidate_regions(data, candidate, score)
    return RootResult(data.name, method, score, candidate.astype(bool), region, confidence, roots, diagnostics or {})


def local_minima(data: ClusterData, values: np.ndarray, smaller_is_better: bool = True) -> np.ndarray:
    out = np.zeros(len(data.node_names), dtype=bool)
    for name in data.node_names:
        i = int(name[1:])
        neigh = [int(n[1:]) for n in data.graph.neighbors(name)]
        if not neigh:
            out[i] = True
        elif smaller_is_better:
            out[i] = values[i] <= np.mean(values[neigh])
        else:
            out[i] = values[i] >= np.mean(values[neigh])
    return out


def detect_prior(data: ClusterData, quantile: float) -> RootResult:
    components = {
        "low_indegree": data.low_indegree,
        "early": 1.0 - data.local_progression,
        "boundary": data.boundary,
        "root_marker": normalize01(data.root_marker),
    }
    weights = {"low_indegree": 0.25, "early": 0.25, "boundary": 0.15, "root_marker": 0.15}
    if data.time_prior is not None:
        components["T0"] = 1.0 - normalize01(data.time_prior)
        weights["T0"] = 0.20
    valid = {k: normalize01(v) for k, v in components.items() if np.std(v) > 1e-12}
    total = sum(weights[k] for k in valid)
    score = sum((weights[k] / total) * valid[k] for k in valid) if valid else np.zeros(len(data.node_names))
    candidate = score >= np.quantile(score, quantile)
    confidence = score * (0.5 + 0.5 * data.density)
    return finalize_result(data, "prior", score, candidate, confidence, {"n_components": float(len(valid))})


def detect_local(data: ClusterData, quantile: float) -> RootResult:
    early = 1.0 - data.local_progression
    candidate = np.zeros(len(data.node_names), dtype=bool)
    for niche in sorted(set(data.eco_niche)):
        idx = np.where(data.eco_niche == niche)[0]
        if len(idx):
            candidate[idx] = early[idx] >= np.quantile(early[idx], min(0.80, quantile))
    candidate &= local_minima(data, data.local_progression, smaller_is_better=True)
    confidence = early * (0.5 + 0.5 * data.density)
    return finalize_result(data, "local", early, candidate, confidence)


def detect_outflow(data: ClusterData, quantile: float) -> RootResult:
    score = (
        0.45 * normalize01(data.outflow)
        + 0.25 * normalize01(data.divergence)
        + 0.20 * (1.0 - data.local_progression)
        + 0.10 * data.low_indegree
    )
    candidate = score >= np.quantile(score, quantile)
    confidence = score * (0.5 + 0.5 * data.density)
    return finalize_result(data, "outflow", score, candidate, confidence)


def solve_poisson_potential(data: ClusterData) -> np.ndarray:
    n = len(data.node_names)
    w = 0.5 * (data.flow + data.flow.T)
    degree = w.sum(axis=1)
    lap = sparse.diags(degree) - sparse.csr_matrix(w)
    constraint = sparse.csr_matrix(np.ones((1, n), dtype=float))
    lhs = sparse.vstack([lap, constraint])
    rhs = np.concatenate([data.inflow - data.outflow, [0.0]])
    phi = lsmr(lhs, rhs, atol=1e-10, btol=1e-10, maxiter=2000)[0]
    return phi - phi.mean()


def detect_potential(data: ClusterData, quantile: float) -> RootResult:
    phi = solve_poisson_potential(data)
    phi_norm = normalize01(phi)
    score = (
        0.35 * (1.0 - phi_norm)
        + 0.25 * normalize01(data.outflow)
        + 0.15 * normalize01(data.divergence)
        + 0.15 * (1.0 - data.local_progression)
        + 0.10 * data.low_indegree
    )
    candidate = (score >= np.quantile(score, quantile)) & local_minima(data, phi_norm, smaller_is_better=True)
    confidence = score * (0.5 + 0.5 * data.density)
    return finalize_result(data, "potential", score, candidate, confidence, {"potential_min": float(phi.min()), "potential_max": float(phi.max())})


def solve_hodge_potential(data: ClusterData) -> tuple[np.ndarray, float, float]:
    n = len(data.node_names)
    rows = []
    cols = []
    vals = []
    rhs = []
    row = 0
    for a, b in data.graph.edges:
        i = int(a[1:])
        j = int(b[1:])
        rows.extend([row, row])
        cols.extend([i, j])
        vals.extend([-1.0, 1.0])
        rhs.append(float(data.flow[i, j] - data.flow[j, i]))
        row += 1
    rows.extend([row] * n)
    cols.extend(range(n))
    vals.extend([1.0] * n)
    rhs.append(0.0)
    mat = sparse.csr_matrix((vals, (rows, cols)), shape=(row + 1, n))
    rhs_arr = np.asarray(rhs, dtype=float)
    phi = lsmr(mat, rhs_arr, atol=1e-10, btol=1e-10, maxiter=2000)[0]
    pred = mat[:-1] @ phi
    obs = rhs_arr[:-1]
    residual = float(np.linalg.norm(obs - pred))
    total = float(np.linalg.norm(obs) + 1e-12)
    gradient_fraction = max(0.0, 1.0 - residual / total)
    return phi - phi.mean(), gradient_fraction, residual / total


def detect_hodge(data: ClusterData, quantile: float) -> RootResult:
    phi, grad_frac, residual_frac = solve_hodge_potential(data)
    phi_norm = normalize01(phi)
    score = (
        0.45 * (1.0 - phi_norm)
        + 0.25 * normalize01(data.outflow)
        + 0.15 * (1.0 - data.local_progression)
        + 0.15 * data.low_indegree
    )
    candidate = (score >= np.quantile(score, quantile)) & local_minima(data, phi_norm, smaller_is_better=True)
    confidence = score * (0.5 + 0.5 * data.density)
    return finalize_result(data, "hodge", score, candidate, confidence, {"gradient_flow_fraction": grad_frac, "residual_flow_fraction": residual_frac})


def detect_ensemble(data: ClusterData, results: dict[str, RootResult], quantile: float) -> RootResult:
    weights = {"prior": 0.15, "local": 0.15, "outflow": 0.25, "potential": 0.30, "hodge": 0.15}
    available = {k: v for k, v in results.items() if k in weights}
    total = sum(weights[k] for k in available)
    score = sum((weights[k] / total) * available[k].root_score for k in available)
    candidate = score >= np.quantile(score, quantile)
    confidence = score * (0.5 + 0.5 * data.density)
    return finalize_result(data, "ensemble", score, candidate, confidence)


def build_msf_tree(data: ClusterData, roots: list[str]) -> tuple[list[tuple[str, str]], dict[str, float]]:
    mst = nx.minimum_spanning_tree(data.graph, weight="weight")
    best_dist: dict[str, float] = {}
    best_path: dict[str, list[str]] = {}
    for root in roots:
        lengths, paths = nx.single_source_dijkstra(mst, root, weight="weight")
        for node, dist in lengths.items():
            if node not in best_dist or dist < best_dist[node]:
                best_dist[node] = float(dist)
                best_path[node] = paths[node]
    edges = []
    seen = set()
    for path in best_path.values():
        for a, b in zip(path[:-1], path[1:]):
            if (a, b) not in seen:
                edges.append((a, b))
                seen.add((a, b))
    return edges, best_dist


def stable_sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def normalized_pairwise(values: np.ndarray) -> np.ndarray:
    d = pairwise_distances(np.asarray(values, dtype=float))
    positive = d[d > 0]
    scale = float(np.median(positive)) if positive.size else 1.0
    return d / (scale + 1e-8)


def mixed_root_distance(data: ClusterData) -> np.ndarray:
    """Pairwise distance between nodes using mixed spatial/expression/program signals.

    When coarse_composition is available, it provides a data-driven cell-type
    composition signal that augments the 4-dim program distance.
    """
    spatial = normalized_pairwise(data.centroids)
    expr = normalized_pairwise(data.node_features)
    program = normalized_pairwise(data.node_programs)
    if data.coarse_composition is not None and data.coarse_composition.shape[1] > 0:
        coarse = normalized_pairwise(data.coarse_composition)
        # Coarse composition replaces part of program distance
        return 0.40 * spatial + 0.25 * expr + 0.15 * program + 0.20 * coarse
    return 0.45 * spatial + 0.30 * expr + 0.25 * program


ROOT_COMPONENT_WEIGHTS = {
    "confidence": 0.25,
    "compactness": 0.05,
    "separation": 0.20,
    "source": 0.30,
    "early": 0.20,
}


def score_tree(data: ClusterData, roots: list[str]) -> dict[str, float]:
    edges, distances = build_msf_tree(data, roots)
    if not edges:
        return {"tree_quality_score": 0.0, "edge_support": 0.0, "direction_consistency": 0.0, "coverage": 0.0}
    edge_support = float(np.mean([data.strength[int(a[1:]), int(b[1:])] for a, b in edges]))
    diffs = np.asarray([data.local_progression[int(b[1:])] - data.local_progression[int(a[1:])] for a, b in edges], dtype=float)
    med = float(np.median(diffs))
    mad = float(np.median(np.abs(diffs - med)))
    if mad < 1e-8:
        mad = float(np.std(diffs)) + 1e-8
    direction = float(np.mean([stable_sigmoid(float(d) / (mad + 1e-8)) for d in diffs]))
    direction_binary = float(np.mean(diffs >= 0.0))
    coverage = len(distances) / len(data.node_names)
    tree_quality = 0.45 * edge_support + 0.35 * direction + 0.20 * coverage
    return {
        "tree_quality_score": tree_quality,
        "edge_support": edge_support,
        "direction_consistency": direction,
        "direction_binary_consistency": direction_binary,
        "coverage": coverage,
    }


def root_metrics(data: ClusterData, result: RootResult) -> dict[str, float]:
    root_idx = [int(r[1:]) for r in result.roots]
    non = np.asarray([i for i in range(len(data.node_names)) if i not in root_idx], dtype=int)
    if len(root_idx) == 0:
        return {"root_discovery_score": 0.0}
    root_idx_arr = np.asarray(root_idx, dtype=int)
    mean_conf = float(np.mean(result.confidence[root_idx_arr]))
    root_dist = mixed_root_distance(data)
    if len(root_idx) > 1:
        d = root_dist[np.ix_(root_idx_arr, root_idx_arr)]
        sep = float(np.mean(d[d > 0]))
    else:
        sep = 0.0
    all_dist = root_dist
    sep_score = min(1.0, sep / (np.median(all_dist[all_dist > 0]) + 1e-8)) if np.any(all_dist > 0) else 0.0
    out_enrich = float(np.mean(data.outflow[root_idx_arr]) / (np.mean(data.outflow[non]) + 1e-8)) if len(non) else 1.0
    out_score = min(1.0, out_enrich / 2.0)
    div_score = float(np.mean(normalize01(data.divergence)[root_idx_arr]))
    low_in_score = float(np.mean(data.low_indegree[root_idx_arr]))
    source_score = 0.45 * out_score + 0.35 * div_score + 0.20 * low_in_score
    early = float(np.mean(1.0 - data.local_progression[root_idx_arr]))
    compact_values = []
    for rid in set(result.region[result.region >= 0]):
        idx = np.where(result.region == rid)[0]
        if len(idx) > 1:
            region_dist = root_dist[np.ix_(idx, idx)]
            positive = region_dist[region_dist > 0]
            compact_values.append(1.0 / (1.0 + float(np.mean(positive)))) if positive.size else compact_values.append(1.0)
    compact_mean = float(np.mean(compact_values)) if compact_values else 1.0
    compact_min = float(np.min(compact_values)) if compact_values else 1.0
    compact = 0.70 * compact_mean + 0.30 * compact_min
    components = {
        "confidence": mean_conf,
        "compactness": compact,
        "separation": sep_score,
        "source": source_score,
        "early": early,
    }
    # Compactness is only a weak plausibility prior: spatially extended but
    # biologically coherent TME source regions should not be strongly penalized.
    weights = ROOT_COMPONENT_WEIGHTS
    root_score = sum(weights[name] * components[name] for name in weights)
    ablations = {}
    for omitted in weights:
        remaining_weight = 1.0 - weights[omitted]
        ablations[f"root_score_without_{omitted}"] = sum(
            weights[name] * components[name] for name in weights if name != omitted
        ) / remaining_weight
    return {
        "n_roots": float(len(root_idx)),
        "mean_root_confidence": mean_conf,
        "root_spatial_compactness": compact,
        "root_compactness_mean": compact_mean,
        "root_compactness_min": compact_min,
        "root_separation_score": sep_score,
        "root_outflow_enrichment": out_enrich,
        "root_outflow_score": out_score,
        "root_divergence_score": div_score,
        "root_low_inflow_score": low_in_score,
        "root_source_score": source_score,
        "root_early_progression_score": early,
        "root_discovery_score": root_score,
        **ablations,
    }


def write_root_scores(out_dir: Path, data: ClusterData, result: RootResult) -> None:
    method_dir = out_dir / result.method
    method_dir.mkdir(parents=True, exist_ok=True)
    program_names = list(SIGNATURES)
    with (method_dir / "root_scores.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "node",
            "x",
            "y",
            "dominant_label",
            "eco_niche",
            "local_progression",
            "outflow",
            "inflow",
            "divergence",
            "root_score",
            "candidate",
            "region",
            "confidence",
            *program_names,
        ])
        for i, name in enumerate(data.node_names):
            writer.writerow([
                name,
                data.centroids[i, 0],
                data.centroids[i, 1],
                data.dominant_labels[i],
                int(data.eco_niche[i]),
                data.local_progression[i],
                data.outflow[i],
                data.inflow[i],
                data.divergence[i],
                result.root_score[i],
                int(result.candidate[i]),
                int(result.region[i]),
                result.confidence[i],
                *data.node_programs[i].tolist(),
            ])


def plot_roots(out_dir: Path, data: ClusterData, result: RootResult, random_state: int = 17) -> None:
    method_dir = out_dir / result.method
    method_dir.mkdir(parents=True, exist_ok=True)

    # 1. Background: all cells in light gray
    rng = np.random.default_rng(random_state)
    max_bg_points = 50000
    if data.spatial.shape[0] > max_bg_points:
        idx_bg = rng.choice(data.spatial.shape[0], size=max_bg_points, replace=False)
    else:
        idx_bg = np.arange(data.spatial.shape[0])

    # 2. Cluster colors
    n_clusters = len(data.centroids)
    cluster_colors = plt.cm.tab20(np.linspace(0, 1, max(20, n_clusters)))[:n_clusters]

    fig, ax = plt.subplots(figsize=(8, 7))

    # Layer 1: All cells as light gray background
    ax.scatter(data.spatial[idx_bg, 0], data.spatial[idx_bg, 1],
               s=1, c="#CCCCCC", alpha=0.15, linewidths=0, zorder=1)

    # Layer 2: Cluster centroids colored by cluster identity
    ax.scatter(data.centroids[:, 0], data.centroids[:, 1],
               s=60, c=cluster_colors, edgecolors="white", linewidths=0.5, zorder=2)

    # Layer 3: Root positions marked with red stars
    for root in result.roots:
        i = int(root[1:])
        ax.scatter(data.centroids[i, 0], data.centroids[i, 1],
                   marker="*", s=350, c="#D55E00", edgecolors="black", linewidths=1.0, zorder=3)
        ax.text(data.centroids[i, 0], data.centroids[i, 1], f" {root}",
                fontsize=9, weight="bold", zorder=4)

    ax.set_title(f"{data.name} - {result.method} (K={len(result.roots)})", fontsize=12, pad=10)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(method_dir / "root_map.png", dpi=220, bbox_inches="tight")
    fig.savefig(method_dir / "root_map.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_roots_by_celltype(out_dir: Path, data: ClusterData, result: RootResult, random_state: int = 17) -> None:
    """Plot root positions with cell type coarse annotation as background."""
    method_dir = out_dir / result.method
    method_dir.mkdir(parents=True, exist_ok=True)

    # Check if coarse labels are available
    if data.coarse_names is None or len(data.coarse_names) == 0:
        print("Warning: No coarse cell type labels available, skipping celltype plot")
        return

    # 1. Background: all cells colored by coarse cell type
    rng = np.random.default_rng(random_state)
    max_bg_points = 80000
    if data.spatial.shape[0] > max_bg_points:
        idx_bg = rng.choice(data.spatial.shape[0], size=max_bg_points, replace=False)
    else:
        idx_bg = np.arange(data.spatial.shape[0])

    # 2. Cell type colors
    n_types = len(data.coarse_names)
    type_colors = plt.cm.Set3(np.linspace(0, 1, max(12, n_types)))[:n_types]

    # Map each cell to its coarse type color
    cell_colors = np.zeros((len(idx_bg), 4))
    for i, cell_idx in enumerate(idx_bg):
        cell_type = data.coarse_labels[cell_idx]
        if cell_type in data.coarse_names:
            type_idx = data.coarse_names.index(cell_type)
            cell_colors[i] = type_colors[type_idx]
        else:
            cell_colors[i] = np.array([0.8, 0.8, 0.8, 1.0])  # Gray for unknown

    fig, ax = plt.subplots(figsize=(8, 7))

    # Layer 1: All cells colored by coarse cell type (lower transparency)
    ax.scatter(data.spatial[idx_bg, 0], data.spatial[idx_bg, 1],
               c=cell_colors, s=1, alpha=0.3, linewidths=0, zorder=1)

    # Layer 2: Root positions marked with red stars
    for root in result.roots:
        i = int(root[1:])
        ax.scatter(data.centroids[i, 0], data.centroids[i, 1],
                   marker="*", s=350, c="#D55E00", edgecolors="black", linewidths=1.0, zorder=2)
        ax.text(data.centroids[i, 0], data.centroids[i, 1], f" {root}",
                fontsize=9, weight="bold", zorder=3)

    ax.set_title(f"{data.name} - Cell Types & Roots (K={len(result.roots)})", fontsize=12, pad=10)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(method_dir / "root_map_celltype.png", dpi=220, bbox_inches="tight")
    fig.savefig(method_dir / "root_map_celltype.pdf", bbox_inches="tight")
    plt.close(fig)


def run_dataset(config: dict[str, object], output_dir: Path, quantile: float, plot: bool) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    data, used_genes = load_cluster_data(config)
    dataset_dir = output_dir / data.name
    dataset_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, RootResult] = {}
    results["prior"] = detect_prior(data, quantile)
    results["local"] = detect_local(data, quantile)
    results["outflow"] = detect_outflow(data, quantile)
    results["potential"] = detect_potential(data, quantile)
    results["hodge"] = detect_hodge(data, quantile)
    results["ensemble"] = detect_ensemble(data, results, quantile)

    metric_rows = []
    summary_rows = []
    root_rows = []
    for method, result in results.items():
        write_root_scores(dataset_dir, data, result)
        if plot:
            plot_roots(dataset_dir, data, result)
            plot_roots_by_celltype(dataset_dir, data, result)
        rm = root_metrics(data, result)
        tm = score_tree(data, result.roots)
        final_score = 0.40 * rm["root_discovery_score"] + 0.60 * tm["tree_quality_score"]
        metric_rows.append({"dataset": data.name, "method": method, **rm, **tm, "final_benchmark_score": final_score})
        summary_rows.append({
            "dataset": data.name,
            "method": method,
            "roots": "|".join(result.roots),
            "final_benchmark_score": final_score,
            "root_discovery_score": rm["root_discovery_score"],
            "tree_quality_score": tm["tree_quality_score"],
        })
        for root in result.roots:
            i = int(root[1:])
            coarse_dict = {}
            if data.coarse_composition is not None and data.coarse_composition.shape[1] > 0:
                for ci, cname in enumerate(data.coarse_names):
                    coarse_dict[f"coarse_{cname}"] = data.coarse_composition[i, ci]
            root_rows.append({
                "dataset": data.name,
                "method": method,
                "root": root,
                "x": data.centroids[i, 0],
                "y": data.centroids[i, 1],
                "dominant_label": data.dominant_labels[i],
                "eco_niche": int(data.eco_niche[i]),
                "local_progression": data.local_progression[i],
                "outflow": data.outflow[i],
                "inflow": data.inflow[i],
                "divergence": data.divergence[i],
                "root_score": result.root_score[i],
                "confidence": result.confidence[i],
                "metabolism": data.node_programs[i, 0],
                "immune": data.node_programs[i, 1],
                "stroma": data.node_programs[i, 2],
                "angiogenesis": data.node_programs[i, 3],
                **coarse_dict,
            })

    with (dataset_dir / "used_signature_genes.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["signature", "genes"])
        for key, genes in used_genes.items():
            writer.writerow([key, "|".join(genes)])
    return summary_rows, metric_rows, root_rows


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def write_report(output_dir: Path, summary_rows: list[dict[str, object]], root_rows: list[dict[str, object]]) -> None:
    best_by_dataset = {}
    for row in summary_rows:
        ds = row["dataset"]
        if ds not in best_by_dataset or float(row["final_benchmark_score"]) > float(best_by_dataset[ds]["final_benchmark_score"]):
            best_by_dataset[ds] = row
    lines = [
        "# Root Discovery from Original GSE Data",
        "",
        "This run excludes the previous assumed multi-root dataset and uses only the original GSE h5ad files.",
        "Collision-belt pseudo-transfer entropy is intentionally not used for initial root discovery.",
        "",
        "## Best method by dataset",
        "",
        "| dataset | best method | roots | final score |",
        "|---|---|---|---:|",
    ]
    for ds, row in best_by_dataset.items():
        lines.append(f"| {ds} | {row['method']} | {row['roots']} | {float(row['final_benchmark_score']):.4f} |")
    lines.extend(["", "## Selected root details", ""])
    for ds, row in best_by_dataset.items():
        method = row["method"]
        lines.append(f"### {ds} / {method}")
        for root in [r for r in root_rows if r["dataset"] == ds and r["method"] == method]:
            lines.append(
                f"- {root['root']}: dominant_label={root['dominant_label']}, "
                f"progression={float(root['local_progression']):.3f}, "
                f"outflow={float(root['outflow']):.3f}, confidence={float(root['confidence']):.3f}, "
                f"xy=({float(root['x']):.2f}, {float(root['y']):.2f})"
            )
        lines.append("")
    lines.extend([
        "## Interpretation guardrails",
        "",
        "- Potential and Hodge roots are source-like regions in the inferred causal vector field.",
        "- Local roots are early local-progression minima.",
        "- These are candidate roots for downstream multi-root tree construction, not final causal proof.",
    ])
    (output_dir / "root_discovery_benchmark_report.md").write_text("\n".join(lines), encoding="utf-8")


def write_consensus_roots(output_dir: Path, root_rows: list[dict[str, object]]) -> list[dict[str, object]]:
    method_weights = {
        "prior": 0.70,
        "local": 1.00,
        "outflow": 1.15,
        "potential": 1.25,
        "hodge": 1.25,
        "ensemble": 1.35,
    }
    grouped: dict[tuple[str, str], dict[str, object]] = {}
    for row in root_rows:
        key = (str(row["dataset"]), str(row["root"]))
        weight = method_weights.get(str(row["method"]), 1.0)
        if key not in grouped:
            grouped[key] = {
                "dataset": row["dataset"],
                "root": row["root"],
                "weighted_vote": 0.0,
                "methods": [],
                "x": row["x"],
                "y": row["y"],
                "dominant_label": row["dominant_label"],
                "local_progression": row["local_progression"],
                "outflow": row["outflow"],
                "confidence_mean": [],
                "metabolism": row["metabolism"],
                "immune": row["immune"],
                "stroma": row["stroma"],
                "angiogenesis": row["angiogenesis"],
            }
        grouped[key]["weighted_vote"] = float(grouped[key]["weighted_vote"]) + weight
        grouped[key]["methods"].append(str(row["method"]))
        grouped[key]["confidence_mean"].append(float(row["confidence"]))

    consensus_rows = []
    for value in grouped.values():
        value["method_count"] = len(value["methods"])
        value["methods"] = "|".join(sorted(value["methods"]))
        value["confidence_mean"] = float(np.mean(value["confidence_mean"]))
        consensus_rows.append(value)
    consensus_rows.sort(key=lambda r: (str(r["dataset"]), -float(r["weighted_vote"]), -float(r["confidence_mean"])))

    selected = []
    for dataset in sorted({str(r["dataset"]) for r in consensus_rows}):
        rows = [r for r in consensus_rows if str(r["dataset"]) == dataset]
        selected.extend(rows[:4])
    write_csv(output_dir / "field_consensus_roots.csv", selected)
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(
        description="AMCP-Root Finder v2.1 — all input paths must be specified explicitly."
    )
    parser.add_argument("--h5ad", type=Path, nargs="+", required=True,
                        help="One or more H5AD files to process.")
    parser.add_argument("--output_dir", type=Path, required=True,
                        help="Output directory for results.")
    parser.add_argument("--n_clusters", type=int, default=64,
                        help="Cluster count for KMeans (default: 64).")
    parser.add_argument("--quantile", type=float, default=0.90)
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()

    datasets = [{"name": path.stem, "h5ad": path, "n_clusters": args.n_clusters} for path in args.h5ad]

    all_summary: list[dict[str, object]] = []
    all_metrics: list[dict[str, object]] = []
    all_roots: list[dict[str, object]] = []
    for config in datasets:
        summary, metrics, roots = run_dataset(config, args.output_dir, args.quantile, args.plot)
        all_summary.extend(summary)
        all_metrics.extend(metrics)
        all_roots.extend(roots)
    all_summary.sort(key=lambda r: (str(r["dataset"]), -float(r["final_benchmark_score"])))
    all_metrics.sort(key=lambda r: (str(r["dataset"]), -float(r["final_benchmark_score"])))
    write_csv(args.output_dir / "method_summary.csv", all_summary)
    write_csv(args.output_dir / "root_discovery_metrics.csv", all_metrics)
    write_csv(args.output_dir / "selected_root_nodes.csv", all_roots)
    consensus = write_consensus_roots(args.output_dir, all_roots)
    write_report(args.output_dir, all_summary, all_roots)
    with (args.output_dir / "field_consensus_report.md").open("w", encoding="utf-8") as f:
        f.write("# Field-consensus candidate roots\n\n")
        f.write("Prior-only roots are down-weighted here. Causal outflow, potential, Hodge, local progression, and ensemble roots drive this summary.\n\n")
        for dataset in sorted({str(r["dataset"]) for r in consensus}):
            f.write(f"## {dataset}\n\n")
            for row in [r for r in consensus if str(r["dataset"]) == dataset]:
                f.write(
                    f"- {row['root']}: vote={float(row['weighted_vote']):.2f}, methods={row['methods']}, "
                    f"label={row['dominant_label']}, progression={float(row['local_progression']):.3f}, "
                    f"outflow={float(row['outflow']):.3f}, xy=({float(row['x']):.2f}, {float(row['y']):.2f})\n"
                )
            f.write("\n")
    print(f"Wrote root discovery benchmark to {args.output_dir}")


if __name__ == "__main__":
    main()
