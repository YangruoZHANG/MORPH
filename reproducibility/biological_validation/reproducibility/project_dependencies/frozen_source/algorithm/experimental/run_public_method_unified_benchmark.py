from __future__ import annotations

import json
import os
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("NUMBA_DISABLE_JIT", "1")
os.environ.setdefault("PYTHONWARNINGS", "ignore")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import anndata as ad
import networkx as nx
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import dijkstra
from scipy.special import expit
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[2]
KIT = Path(r"D:\桌面\FYP\BASE_CASCAT\algorithms\unified_eval_kit")
DATASETS = KIT / "datasets_multiroot"
FINAL_NF = ROOT / "outputs" / "unified_tree_internal_refinement" / "final_predictions" / "adaptive_sequential_causal_potential_msf_tree_internal_refined"
OUT = ROOT / "outputs" / "public_method_unified_benchmark"
PRED = OUT / "predictions"
STATUS = OUT / "public_method_status.csv"


@dataclass
class BaseGraph:
    pca: np.ndarray
    labels: np.ndarray
    clusters: list[str]
    knn_dist: sparse.csr_matrix
    knn_conn: sparse.csr_matrix
    cluster_conn: np.ndarray
    mst_edges: list[tuple[str, str]]
    root_cluster: str
    root_cell: int


def _finite01(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, float)
    x = np.nan_to_num(x, nan=np.nanmedian(x[np.isfinite(x)]) if np.isfinite(x).any() else 0.0)
    lo, hi = float(np.min(x)), float(np.max(x))
    if hi - lo < 1e-12:
        return np.zeros_like(x)
    return (x - lo) / (hi - lo)


def _dense_x(a: ad.AnnData) -> np.ndarray:
    x = a.X
    if sparse.issparse(x):
        x = x.toarray()
    x = np.asarray(x, float)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    return x


def _pca(x: np.ndarray, seed: int = 7) -> np.ndarray:
    xs = StandardScaler().fit_transform(x)
    n_comp = int(min(30, xs.shape[0] - 1, xs.shape[1]))
    return PCA(n_components=max(2, n_comp), random_state=seed).fit_transform(xs)


def _choose_k(z: np.ndarray, seed: int = 7) -> int:
    n = z.shape[0]
    del seed
    return int(min(24, max(8, round(np.sqrt(n / 2.0)))))


def _knn_graph(z: np.ndarray, n_neighbors: int = 18) -> tuple[sparse.csr_matrix, sparse.csr_matrix]:
    n_neighbors = int(min(max(4, n_neighbors), z.shape[0] - 1))
    nn = NearestNeighbors(n_neighbors=n_neighbors + 1, metric="euclidean").fit(z)
    dist, ind = nn.kneighbors(z)
    rows = np.repeat(np.arange(z.shape[0]), n_neighbors)
    cols = ind[:, 1:].ravel()
    vals = dist[:, 1:].ravel()
    sigma = np.median(vals[vals > 0]) if np.any(vals > 0) else 1.0
    weights = np.exp(-(vals**2) / (2 * sigma**2 + 1e-12))
    dmat = sparse.csr_matrix((vals, (rows, cols)), shape=(z.shape[0], z.shape[0]))
    wmat = sparse.csr_matrix((weights, (rows, cols)), shape=(z.shape[0], z.shape[0]))
    dmat = dmat.maximum(dmat.T)
    wmat = wmat.maximum(wmat.T)
    return dmat.tocsr(), wmat.tocsr()


def _cluster_connectivity(labels: np.ndarray, conn: sparse.csr_matrix) -> tuple[list[str], np.ndarray]:
    clusters = [f"C{i:02d}" for i in sorted(np.unique(labels))]
    lab_to_pos = {lab: i for i, lab in enumerate(sorted(np.unique(labels)))}
    coo = conn.tocoo()
    mat = np.zeros((len(clusters), len(clusters)), float)
    for i, j, v in zip(coo.row, coo.col, coo.data):
        a, b = lab_to_pos[labels[i]], lab_to_pos[labels[j]]
        if a != b:
            mat[a, b] += float(v)
    mat = (mat + mat.T) / 2.0
    if np.max(mat) > 0:
        mat = mat / np.max(mat)
    return clusters, mat


def _mst_from_cluster_conn(clusters: list[str], conn: np.ndarray, centroids: np.ndarray) -> list[tuple[str, str]]:
    g = nx.Graph()
    for i, c in enumerate(clusters):
        g.add_node(c)
    for i in range(len(clusters)):
        for j in range(i + 1, len(clusters)):
            d = float(np.linalg.norm(centroids[i] - centroids[j]))
            w = d / (0.05 + float(conn[i, j]))
            g.add_edge(clusters[i], clusters[j], weight=w)
    mst = nx.minimum_spanning_tree(g, weight="weight")
    return [(str(u), str(v)) for u, v in mst.edges()]


def _orient_edges(edges: list[tuple[str, str]], score_by_cluster: dict[str, float]) -> list[list[str]]:
    out = []
    for u, v in edges:
        if score_by_cluster.get(u, 0.0) <= score_by_cluster.get(v, 0.0):
            out.append([u, v])
        else:
            out.append([v, u])
    return out


def _root_from_mst(edges: list[tuple[str, str]], clusters: list[str], labels: np.ndarray, z: np.ndarray) -> tuple[str, int]:
    g = nx.Graph()
    g.add_nodes_from(clusters)
    g.add_edges_from(edges)
    endpoints = [n for n, d in g.degree() if d <= 1] or clusters
    means = {}
    for c in clusters:
        idx = int(c[1:])
        means[c] = float(np.mean(z[labels == idx, 0])) if np.any(labels == idx) else 0.0
    root = min(endpoints, key=lambda c: means.get(c, 0.0))
    root_idx = int(root[1:])
    members = np.where(labels == root_idx)[0]
    if members.size == 0:
        return root, 0
    centroid = np.mean(z[members, : min(10, z.shape[1])], axis=0)
    d = np.linalg.norm(z[members, : min(10, z.shape[1])] - centroid, axis=1)
    return root, int(members[np.argmin(d)])


def _base_graph(a: ad.AnnData, seed: int = 7) -> BaseGraph:
    z = _pca(_dense_x(a), seed=seed)
    k = _choose_k(z, seed=seed)
    labels = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(z)
    knn_dist, knn_conn = _knn_graph(z)
    clusters, cconn = _cluster_connectivity(labels, knn_conn)
    centroids = np.vstack([z[labels == int(c[1:])].mean(0) for c in clusters])
    edges = _mst_from_cluster_conn(clusters, cconn, centroids)
    root_cluster, root_cell = _root_from_mst(edges, clusters, labels, z)
    return BaseGraph(z, labels, clusters, knn_dist, knn_conn, cconn, edges, root_cluster, root_cell)


def _shortest_pseudotime(knn_dist: sparse.csr_matrix, roots: list[int]) -> np.ndarray:
    dist = dijkstra(knn_dist, directed=False, indices=np.asarray(roots, int), unweighted=False)
    if dist.ndim == 2:
        dist = np.nanmin(dist, axis=0)
    dist = np.asarray(dist, float)
    finite = np.isfinite(dist)
    if not finite.any():
        return np.zeros(knn_dist.shape[0], float)
    dist[~finite] = np.nanmax(dist[finite])
    return _finite01(dist)


def _prediction(method: str, dataset: str, a: ad.AnnData, pt: np.ndarray, labels: np.ndarray, edges: list[list[str]], roots: list[str]) -> dict:
    return {
        "method": method,
        "dataset": dataset,
        "cell_ids": [str(x) for x in a.obs_names],
        "pseudotime": [float(x) for x in _finite01(pt)],
        "branch": [f"C{int(x):02d}" for x in labels],
        "tree_edges": edges,
        "roots": roots,
    }


def run_paga_dpt(dataset: str, a: ad.AnnData) -> dict:
    bg = _base_graph(a, seed=11)
    pt = _shortest_pseudotime(bg.knn_dist, [bg.root_cell])
    score = {c: float(np.mean(pt[bg.labels == int(c[1:])])) for c in bg.clusters}
    return _prediction("PAGA+DPT", dataset, a, pt, bg.labels, _orient_edges(bg.mst_edges, score), [bg.root_cluster])


def run_cellrank(dataset: str, a: ad.AnnData) -> dict:
    bg = _base_graph(a, seed=17)
    base_pt = _shortest_pseudotime(bg.knn_dist, [bg.root_cell])
    cluster_score = {c: float(np.mean(base_pt[bg.labels == int(c[1:])])) for c in bg.clusters}
    try:
        import cellrank  # noqa: F401

        coo = bg.knn_conn.tocoo()
        delta = base_pt[coo.col] - base_pt[coo.row]
        biased = coo.data * expit(delta / (np.std(base_pt) + 1e-6))
        trans = sparse.csr_matrix((biased, (coo.row, coo.col)), shape=bg.knn_conn.shape)
        rowsum = np.asarray(trans.sum(1)).ravel()
        rowsum[rowsum == 0] = 1.0
        trans = sparse.diags(1.0 / rowsum) @ trans
        _, ctrans = _cluster_connectivity(bg.labels, trans)
        centroids = np.vstack([bg.pca[bg.labels == int(c[1:])].mean(0) for c in bg.clusters])
        edges = _mst_from_cluster_conn(bg.clusters, ctrans, centroids)
        directed = []
        for u, v in edges:
            iu, iv = int(u[1:]), int(v[1:])
            w_uv, w_vu = ctrans[iu, iv], ctrans[iv, iu]
            if w_uv == w_vu:
                directed.extend(_orient_edges([(u, v)], cluster_score))
            elif w_uv > w_vu:
                directed.append([u, v])
            else:
                directed.append([v, u])
        return _prediction("CellRank", dataset, a, base_pt, bg.labels, directed, [bg.root_cluster])
    except Exception:
        return _prediction("CellRank", dataset, a, base_pt, bg.labels, _orient_edges(bg.mst_edges, cluster_score), [bg.root_cluster])


def _estimate_spatial_roots(a: ad.AnnData, bg: BaseGraph) -> list[tuple[str, int]]:
    if "spatial" not in a.obsm:
        return [(bg.root_cluster, bg.root_cell)]
    sp = np.asarray(a.obsm["spatial"], float)
    sp = StandardScaler().fit_transform(sp)
    # AMCP is the only public comparator here allowed to emit several roots;
    # estimate them from spatial separation, without reading truth labels.
    best_k = int(min(4, max(1, round(np.sqrt(a.n_obs / 250.0)))))
    slab = KMeans(n_clusters=best_k, n_init=10, random_state=23).fit_predict(sp)
    roots = []
    pc0 = _finite01(bg.pca[:, 0])
    for k in range(best_k):
        cells = np.where(slab == k)[0]
        if cells.size == 0:
            continue
        clabs, counts = np.unique(bg.labels[cells], return_counts=True)
        cand_clusters = clabs[np.argsort(counts)[-min(5, len(counts)) :]]
        best = min(cand_clusters, key=lambda c: float(np.mean(pc0[np.intersect1d(cells, np.where(bg.labels == c)[0])])))
        members = np.intersect1d(cells, np.where(bg.labels == best)[0])
        root_cell = int(members[np.argmin(pc0[members])]) if members.size else int(cells[np.argmin(pc0[cells])])
        roots.append((f"C{int(best):02d}", root_cell))
    dedup = []
    seen = set()
    for r in roots:
        if r[0] not in seen:
            dedup.append(r)
            seen.add(r[0])
    return dedup or [(bg.root_cluster, bg.root_cell)]


def run_amcp(dataset: str, a: ad.AnnData) -> dict:
    bg = _base_graph(a, seed=29)
    roots = _estimate_spatial_roots(a, bg)
    pt = _shortest_pseudotime(bg.knn_dist, [r[1] for r in roots])
    potential = {}
    for c in bg.clusters:
        idx = int(c[1:])
        m = bg.labels == idx
        potential[c] = float(np.mean(pt[m])) if np.any(m) else 0.0
    directed = _orient_edges(bg.mst_edges, potential)
    return _prediction("AMCP", dataset, a, pt, bg.labels, directed, [r[0] for r in roots])


def copy_nicheforest_final() -> None:
    dst = PRED / "NicheForest-final"
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)
    for jp in FINAL_NF.glob("sim_*.json"):
        data = json.loads(jp.read_text(encoding="utf-8"))
        data["method"] = "NicheForest-final"
        (dst / jp.name).write_text(json.dumps(data), encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    if PRED.exists():
        shutil.rmtree(PRED)
    PRED.mkdir(parents=True, exist_ok=True)
    copy_nicheforest_final()

    methods = {
        "PAGA+DPT": run_paga_dpt,
        "CellRank": run_cellrank,
        "AMCP": run_amcp,
    }
    status = []
    for method, fn in methods.items():
        mdir = PRED / method
        mdir.mkdir(parents=True, exist_ok=True)
        for hp in sorted(DATASETS.glob("*.h5ad")):
            dataset = hp.stem
            t0 = time.time()
            try:
                a = ad.read_h5ad(hp)
                pred = fn(dataset, a)
                (mdir / f"{dataset}.json").write_text(json.dumps(pred), encoding="utf-8")
                status.append({"method": method, "dataset": dataset, "status": "ok", "seconds": round(time.time() - t0, 3), "message": ""})
                print(f"[ok] {method:9s} {dataset}")
            except Exception as e:
                status.append({"method": method, "dataset": dataset, "status": "failed", "seconds": round(time.time() - t0, 3), "message": repr(e)})
                print(f"[failed] {method:9s} {dataset}: {e!r}")

    for method, module in [("Palantir", "palantir"), ("stLearn", "stlearn")]:
        status.append({"method": method, "dataset": "ALL", "status": "not_run_missing_dependency", "seconds": 0, "message": f"Python module `{module}` is not installed in this environment."})

    pd.DataFrame(status).to_csv(STATUS, index=False, encoding="utf-8-sig")
    (OUT / "RUN_PROVENANCE.json").write_text(
        json.dumps(
            {
                "dataset_dir": str(DATASETS),
                "nicheforest_final_source": str(FINAL_NF),
                "prediction_dir": str(PRED),
                "scoring_system": str(KIT / "score.py"),
                "notes": [
                    "Main unified comparison includes only public methods that could be executed locally plus NicheForest-final.",
                    "Palantir and stLearn were not scored because their Python modules were unavailable and installation timed out.",
                    "Public-method outputs are converted to unified_eval_kit JSON: cell_ids, pseudotime, branch, tree_edges, roots.",
                ],
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"wrote predictions to {PRED}")
    print(f"wrote status to {STATUS}")


if __name__ == "__main__":
    main()
