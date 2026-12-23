from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

import h5py
import networkx as nx
import numpy as np
from scipy import sparse
from sklearn.metrics import pairwise_distances


KIT = Path(r"D:\桌面\FYP\BASE_CASCAT\algorithms\unified_eval_kit")
OUT = Path(r"D:\桌面\NicheForest\outputs\unified_tree_internal_refinement")
BASE_FINAL_METHOD = "adaptive_sequential_causal_potential_msf_tree_internal_refined"
BASE_FINAL = OUT / "final_predictions" / BASE_FINAL_METHOD
PRED_OUT = OUT / "directed_arborescence_candidates"


def read_matrix(h5: h5py.File):
    obj = h5["X"]
    if isinstance(obj, h5py.Group):
        shape = tuple(int(x) for x in obj.attrs["shape"])
        return sparse.csr_matrix((obj["data"][()], obj["indices"][()], obj["indptr"][()]), shape=shape)
    return np.asarray(obj[()], dtype=float)


def load_dataset_arrays(dataset: str) -> tuple[np.ndarray, np.ndarray]:
    with h5py.File(KIT / "datasets_multiroot" / f"{dataset}.h5ad", "r") as h5:
        spatial = np.asarray(h5["obsm/spatial"][()], dtype=float)
        matrix = read_matrix(h5)
        if sparse.issparse(matrix):
            expr = matrix.toarray()
        else:
            expr = np.asarray(matrix, dtype=float)
    # Log-ish data in these simulations is already small; zscore per gene for distances.
    expr = expr[:, np.std(expr, axis=0) > 1e-12]
    if expr.shape[1]:
        expr = (expr - expr.mean(axis=0)) / (expr.std(axis=0) + 1e-8)
    return spatial, expr


def load_records() -> list[tuple[Path, dict]]:
    return [
        (path, json.loads(path.read_text(encoding="utf-8")))
        for path in sorted(BASE_FINAL.glob("*.json"))
        if path.name != "method_metadata.json"
    ]


def predicted_origins(branches: list[str], roots: list[str], edges: list[list[str]]) -> list[str]:
    parent = {str(dst): str(src) for src, dst in edges}
    root_set = {str(x) for x in roots}
    out: list[str] = []
    for branch in branches:
        cur = str(branch)
        seen = {cur}
        while cur not in root_set and cur in parent and parent[cur] not in seen:
            cur = parent[cur]
            seen.add(cur)
        out.append(cur if cur in root_set else "__noroot__")
    return out


def node_table(record: dict, spatial: np.ndarray, expr: np.ndarray) -> dict[str, dict[str, np.ndarray | float]]:
    grouped: dict[str, list[int]] = {}
    for i, branch in enumerate(record["branch"]):
        grouped.setdefault(str(branch), []).append(i)
    table: dict[str, dict[str, np.ndarray | float]] = {}
    global_spatial = spatial.mean(axis=0)
    global_expr = expr.mean(axis=0) if expr.shape[1] else np.zeros(1)
    for node in sorted(set(grouped) | {str(x) for x in record.get("roots", [])}):
        idx = grouped.get(node, [])
        if idx:
            table[node] = {
                "spatial": spatial[idx].mean(axis=0),
                "expr": expr[idx].mean(axis=0) if expr.shape[1] else np.zeros(1),
                "pt": float(np.mean([float(record["pseudotime"][i]) for i in idx])),
            }
        else:
            table[node] = {"spatial": global_spatial, "expr": global_expr, "pt": 0.0}
    return table


def normalize_matrix(values: np.ndarray) -> np.ndarray:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return np.zeros_like(values, dtype=float)
    lo = float(np.min(finite))
    hi = float(np.max(finite))
    if hi <= lo:
        return np.zeros_like(values, dtype=float)
    return (values - lo) / (hi - lo)


def build_group_edges(
    root: str,
    nodes: list[str],
    table: dict[str, dict[str, np.ndarray | float]],
    *,
    w_dir: float,
    k_parent: int | None,
) -> list[tuple[str, str]]:
    if len(nodes) <= 1:
        return []
    ordered = [root] + sorted([node for node in nodes if node != root])
    spatial = np.vstack([table[node]["spatial"] for node in ordered]).astype(float)
    expr = np.vstack([table[node]["expr"] for node in ordered]).astype(float)
    pt = np.asarray([float(table[node]["pt"]) for node in ordered], dtype=float)

    spatial_d = normalize_matrix(pairwise_distances(spatial))
    expr_d = normalize_matrix(pairwise_distances(expr)) if expr.shape[1] else np.zeros_like(spatial_d)
    support_cost = 0.60 * spatial_d + 0.40 * expr_d
    positive = np.abs(pt[:, None] - pt[None, :])
    temp = float(np.median(positive[positive > 1e-8])) if np.any(positive > 1e-8) else 0.10
    temp = max(temp, 0.03)

    graph = nx.DiGraph()
    super_root = "__super_root__"
    graph.add_node(super_root)
    graph.add_nodes_from(ordered)
    graph.add_edge(super_root, root, weight=-1.0)

    for dst_i, dst in enumerate(ordered):
        if dst == root:
            continue
        parent_indices = [i for i, node in enumerate(ordered) if node != dst]
        if k_parent is not None and len(parent_indices) > k_parent:
            nearest = sorted(parent_indices, key=lambda i: (support_cost[i, dst_i], ordered[i]))[:k_parent]
            if 0 not in nearest:
                nearest.append(0)
            parent_indices = sorted(set(nearest))
        for src_i in parent_indices:
            src = ordered[src_i]
            delta = float(pt[dst_i] - pt[src_i])
            dir_cost = 1.0 / (1.0 + math.exp(delta / temp))
            root_bonus = -0.05 if src == root else 0.0
            weight = (1.0 - w_dir) * float(support_cost[src_i, dst_i]) + w_dir * dir_cost + root_bonus
            graph.add_edge(src, dst, weight=weight)

    arb = nx.algorithms.tree.branchings.minimum_spanning_arborescence(graph, attr="weight")
    out = []
    for src, dst in arb.edges():
        if src == super_root:
            continue
        out.append((str(src), str(dst)))
    return out


def transform(record: dict, *, w_dir: float, k_parent: int | None, arrays: tuple[np.ndarray, np.ndarray]) -> dict:
    spatial, expr = arrays
    roots = [str(x) for x in record.get("roots", [])]
    old_branch = [str(x) for x in record["branch"]]
    old_edges = [[str(a), str(b)] for a, b in record.get("tree_edges", [])]
    origins = predicted_origins(old_branch, roots, old_edges)
    table = node_table(record, spatial, expr)
    new_edges: list[tuple[str, str]] = []
    for root in roots:
        group_nodes = sorted({branch for branch, origin in zip(old_branch, origins) if origin == root} | {root})
        new_edges.extend(build_group_edges(root, group_nodes, table, w_dir=w_dir, k_parent=k_parent))
    out = dict(record)
    k_label = "all" if k_parent is None else str(k_parent)
    out["method"] = f"{BASE_FINAL_METHOD}_directed_arbo_w{int(w_dir * 100):02d}_k{k_label}"
    out["tree_edges"] = [[a, b] for a, b in sorted(set(new_edges))]
    return out


def metadata(method: str, w_dir: float, k_parent: int | None) -> dict:
    return {
        "method_name": method,
        "method_version": "root-constrained-directed-arborescence-v1",
        "output_level": "cell",
        "outputs": {"roots": True, "pseudotime": True, "branches": True, "tree_edges": True},
        "root_source": "method_native",
        "root_source_confirmed": True,
        "tree_source": "method_native",
        "_note": (
            "Root-constrained directed arborescence. Roots, branch labels, and refined "
            "pseudotime are inherited; tree edges are rebuilt inside each predicted root "
            f"tree using spatial/expression support plus pseudotime direction cost w_dir={w_dir}, "
            f"k_parent={k_parent}."
        ),
    }


def main() -> None:
    if PRED_OUT.exists():
        shutil.rmtree(PRED_OUT)
    PRED_OUT.mkdir(parents=True)
    records = load_records()
    arrays_by_dataset = {str(record["dataset"]): load_dataset_arrays(str(record["dataset"])) for _, record in records}
    configs = [(0.20, 8), (0.35, 8), (0.50, 8), (0.65, 8), (0.80, 8), (0.35, 12), (0.50, 12), (0.50, None)]
    for w_dir, k_parent in configs:
        sample_method = f"{BASE_FINAL_METHOD}_directed_arbo_w{int(w_dir * 100):02d}_k{'all' if k_parent is None else k_parent}"
        method_dir = PRED_OUT / sample_method
        method_dir.mkdir(parents=True)
        (method_dir / "method_metadata.json").write_text(
            json.dumps(metadata(sample_method, w_dir, k_parent), indent=2), encoding="utf-8"
        )
        for src_path, record in records:
            out = transform(record, w_dir=w_dir, k_parent=k_parent, arrays=arrays_by_dataset[str(record["dataset"])])
            (method_dir / src_path.name).write_text(json.dumps(out), encoding="utf-8")
    print(f"wrote {len(configs)} directed arborescence candidates to {PRED_OUT}")


if __name__ == "__main__":
    main()
