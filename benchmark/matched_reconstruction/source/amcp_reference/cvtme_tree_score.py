"""
cvTME tree scoring utilities.

This module implements a practical version of the formulas in:
"Cross-validated Multi-root TME Communication Tree Evaluation Score.md".

The implementation is intentionally lightweight: numpy is the only required
third-party dependency. Inputs are plain matrices, node ids are integer indices,
and tree edges are directed pairs (i, j).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import heapq
import math
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np


Edge = Tuple[int, int]
INDEPENDENT_VALIDATION_COMPONENTS = frozenset({"relationship", "biology", "stability"})


DEFAULT_COMPONENT_WEIGHTS: Dict[str, float] = {
    "edge": 0.25,
    "direction": 0.25,
    "absorption": 0.15,
    "convergence": 0.10,
    # Held-out/external validation components are returned but never mixed
    # into the internal structural model-selection score.
    "relationship": 0.0,
    "biology": 0.0,
    "stability": 0.0,
    "topology": 0.25,
}


@dataclass
class TreeResult:
    """Output required from any multi-root tree construction method."""

    n_nodes: int
    edges: List[Edge]
    roots: List[int]
    root_assignment: Dict[int, int]
    pseudotime: np.ndarray


@dataclass
class ScoreResult:
    """Final score plus component scores and useful intermediate outputs."""

    total: float
    components: Dict[str, float]
    weights: Dict[str, float]
    absorption: Optional[np.ndarray] = None
    ambiguity: Optional[np.ndarray] = None
    p_value: Optional[float] = None


@dataclass
class CvTMEParams:
    eps: float = 1e-8
    beta_edge: float = 2.0
    beta_absorb: float = 2.0
    gamma: float = 1.0
    nu: float = 1.0
    lambda_spatial: float = 0.0
    eta_time: float = 1.0
    lambda_time: float = 0.5
    theta_ambiguity: float = 0.6
    kappa_relationship: float = 2.0
    omega_edge_stab: float = 0.4
    omega_root_stab: float = 0.3
    omega_time_stab: float = 0.3
    d_max_hub: int = 3
    theta_shortcut: Optional[float] = None
    theta_shortcut_quantile: float = 0.95
    lambda_cycle: float = 1.0
    lambda_hub: float = 1.0
    lambda_shortcut: float = 1.0


def normalize_matrix(x: np.ndarray, mask_diagonal: bool = True) -> np.ndarray:
    """Min-max normalize a matrix to [0, 1]."""

    arr = np.asarray(x, dtype=float).copy()
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ValueError("matrix must be square")
    if mask_diagonal:
        np.fill_diagonal(arr, np.nan)
    finite = np.isfinite(arr)
    if not np.any(finite):
        out = np.zeros_like(arr, dtype=float)
    else:
        lo = np.nanmin(arr)
        hi = np.nanmax(arr)
        if hi <= lo:
            out = np.zeros_like(arr, dtype=float)
        else:
            out = (arr - lo) / (hi - lo)
        out[~np.isfinite(out)] = 0.0
    if mask_diagonal:
        np.fill_diagonal(out, 0.0)
    return np.clip(out, 0.0, 1.0)


def combine_evidence(
    evidence: Mapping[str, np.ndarray],
    weights: Optional[Mapping[str, float]] = None,
    exclude: Optional[Iterable[str]] = None,
    normalize: bool = True,
) -> np.ndarray:
    """
    Combine evidence matrices into S_ij.

    If exclude is provided, those evidence names are omitted. This is the
    build/evaluation split: use exclude=build_used_modalities for S_eval.
    """

    excluded = set(exclude or [])
    names = [name for name in evidence if name not in excluded]
    if not names:
        raise ValueError("no evidence matrices remain after exclusion")

    matrices = []
    for name in names:
        mat = np.asarray(evidence[name], dtype=float)
        matrices.append(normalize_matrix(mat) if normalize else mat.copy())

    n = matrices[0].shape[0]
    if any(mat.shape != (n, n) for mat in matrices):
        raise ValueError("all evidence matrices must have the same square shape")

    if weights is None:
        raw_weights = {name: 1.0 for name in names}
    else:
        raw_weights = {name: float(weights.get(name, 0.0)) for name in names}
    total = sum(max(0.0, w) for w in raw_weights.values())
    if total <= 0:
        raw_weights = {name: 1.0 for name in names}
        total = float(len(names))

    score = np.zeros((n, n), dtype=float)
    for name, mat in zip(names, matrices):
        score += max(0.0, raw_weights[name]) / total * mat
    np.fill_diagonal(score, 0.0)
    return np.clip(score, 0.0, 1.0)


def communication_distance(
    s_build: np.ndarray,
    velocity_prior: Optional[np.ndarray] = None,
    spatial_distance: Optional[np.ndarray] = None,
    params: CvTMEParams = CvTMEParams(),
) -> np.ndarray:
    """Convert communication strength to distance."""

    s = np.asarray(s_build, dtype=float)
    v = np.ones_like(s) if velocity_prior is None else np.asarray(velocity_prior, dtype=float)
    d_spatial = np.zeros_like(s) if spatial_distance is None else np.asarray(spatial_distance, dtype=float)
    dist = np.exp(params.lambda_spatial * d_spatial)
    dist = dist / np.power(s + params.eps, params.gamma)
    dist = dist / np.power(v + params.eps, params.nu)
    np.fill_diagonal(dist, np.inf)
    return dist


def build_multiroot_msf(distance: np.ndarray, roots: Sequence[int]) -> TreeResult:
    """
    Build an undirected multi-root minimum spanning forest and orient each path
    away from the closest root.
    """

    n = int(distance.shape[0])
    root_set = set(int(r) for r in roots)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> bool:
        ra, rb = find(a), find(b)
        if ra == rb:
            return False
        parent[ra] = rb
        return True

    weighted_edges = []
    for i in range(n):
        for j in range(i + 1, n):
            d = min(distance[i, j], distance[j, i])
            if np.isfinite(d):
                weighted_edges.append((float(d), i, j))
    weighted_edges.sort()

    undirected: List[Tuple[int, int]] = []
    for _, i, j in weighted_edges:
        if union(i, j):
            undirected.append((i, j))
        if len(undirected) >= n - 1:
            break

    adjacency: Dict[int, List[int]] = {i: [] for i in range(n)}
    for i, j in undirected:
        adjacency[i].append(j)
        adjacency[j].append(i)

    pseudotime, root_assignment, paths = multisource_dijkstra_from_adjacency(adjacency, distance, roots)
    directed_edges: Set[Edge] = set()
    for node, path in paths.items():
        for a, b in zip(path[:-1], path[1:]):
            directed_edges.add((a, b))
    for r in root_set:
        root_assignment[r] = r
        pseudotime[r] = 0.0
    return TreeResult(n, sorted(directed_edges), list(roots), root_assignment, pseudotime)


def multisource_dijkstra_from_adjacency(
    adjacency: Mapping[int, Sequence[int]],
    distance: np.ndarray,
    roots: Sequence[int],
) -> Tuple[np.ndarray, Dict[int, int], Dict[int, List[int]]]:
    """Multi-source Dijkstra used for pseudotime and root assignment."""

    n = int(distance.shape[0])
    dist = np.full(n, np.inf, dtype=float)
    root_assignment: Dict[int, int] = {}
    paths: Dict[int, List[int]] = {}
    heap: List[Tuple[float, int, int, List[int]]] = []
    for r in roots:
        r = int(r)
        dist[r] = 0.0
        root_assignment[r] = r
        paths[r] = [r]
        heapq.heappush(heap, (0.0, r, r, [r]))

    while heap:
        cur_dist, node, root, path = heapq.heappop(heap)
        if cur_dist > dist[node]:
            continue
        for nxt in adjacency.get(node, []):
            w = float(distance[node, nxt])
            if not np.isfinite(w):
                w = float(distance[nxt, node])
            if not np.isfinite(w):
                continue
            nd = cur_dist + w
            if nd < dist[nxt]:
                dist[nxt] = nd
                root_assignment[nxt] = root
                paths[nxt] = path + [nxt]
                heapq.heappush(heap, (nd, nxt, root, path + [nxt]))
    return dist, root_assignment, paths


def backward_absorption(
    s_eval: np.ndarray,
    roots: Sequence[int],
    candidate_edges: Optional[Iterable[Edge]] = None,
    params: CvTMEParams = CvTMEParams(),
) -> np.ndarray:
    """Compute B=(I-Q)^-1 U from the backward absorbing chain."""

    s = np.asarray(s_eval, dtype=float)
    n = s.shape[0]
    root_list = [int(r) for r in roots]
    root_set = set(root_list)
    incoming: Dict[int, List[int]] = {i: [] for i in range(n)}
    if candidate_edges is None:
        for u in range(n):
            for i in range(n):
                if u != i and s[u, i] > 0:
                    incoming[i].append(u)
    else:
        for u, i in candidate_edges:
            if u != i:
                incoming[int(i)].append(int(u))

    p = np.zeros((n, n), dtype=float)
    for i in range(n):
        if i in root_set:
            p[i, i] = 1.0
            continue
        preds = incoming[i]
        if not preds:
            p[i, i] = 1.0
            continue
        vals = np.array([params.beta_absorb * s[u, i] for u in preds], dtype=float)
        vals -= np.max(vals)
        probs = np.exp(vals)
        probs /= probs.sum()
        for u, prob in zip(preds, probs):
            p[i, u] += prob

    transient = [i for i in range(n) if i not in root_set]
    if not transient:
        return np.eye(len(root_list), dtype=float)
    q = p[np.ix_(transient, transient)]
    u = p[np.ix_(transient, root_list)]
    eye = np.eye(len(transient))
    try:
        b_trans = np.linalg.solve(eye - q, u)
    except np.linalg.LinAlgError:
        b_trans = np.linalg.pinv(eye - q).dot(u)

    b = np.zeros((n, len(root_list)), dtype=float)
    for idx, node in enumerate(transient):
        b[node, :] = b_trans[idx, :]
    for k, r in enumerate(root_list):
        b[r, k] = 1.0
    row_sums = b.sum(axis=1, keepdims=True)
    b = np.divide(b, row_sums, out=np.full_like(b, 1.0 / len(root_list)), where=row_sums > 0)
    return np.clip(b, 0.0, 1.0)


def edge_support_score(
    tree_edges: Sequence[Edge],
    s_eval: np.ndarray,
    null_trees: Optional[Sequence[Sequence[Edge]]] = None,
    candidate_edges: Optional[Sequence[Edge]] = None,
    params: CvTMEParams = CvTMEParams(),
) -> float:
    """Null-normalized held-out edge support score."""

    p_edge = edge_transition_probabilities(s_eval, candidate_edges, params)
    s_tree = mean_log_edge_probability(tree_edges, p_edge, params.eps)
    if not null_trees:
        return float(sigmoid(s_tree))
    null_scores = np.array([mean_log_edge_probability(t, p_edge, params.eps) for t in null_trees], dtype=float)
    mu = float(np.mean(null_scores))
    sd = float(np.std(null_scores))
    z = (s_tree - mu) / (sd + params.eps)
    return float(normal_cdf(z))


def edge_transition_probabilities(
    s_eval: np.ndarray,
    candidate_edges: Optional[Sequence[Edge]],
    params: CvTMEParams,
) -> np.ndarray:
    s = np.asarray(s_eval, dtype=float)
    n = s.shape[0]
    p = np.zeros_like(s, dtype=float)
    outgoing: Dict[int, List[int]] = {i: [] for i in range(n)}
    if candidate_edges is None:
        for i in range(n):
            outgoing[i] = [j for j in range(n) if i != j and s[i, j] > 0]
    else:
        for i, j in candidate_edges:
            if i != j:
                outgoing[int(i)].append(int(j))
    for i, js in outgoing.items():
        if not js:
            continue
        vals = np.array([params.beta_edge * s[i, j] for j in js], dtype=float)
        vals -= np.max(vals)
        probs = np.exp(vals)
        probs /= probs.sum()
        for j, prob in zip(js, probs):
            p[i, j] = prob
    return p


def mean_log_edge_probability(edges: Sequence[Edge], p_edge: np.ndarray, eps: float) -> float:
    if not edges:
        return 0.0
    return float(np.mean([math.log(float(p_edge[i, j]) + eps) for i, j in edges]))


def direction_score(
    tree_edges: Sequence[Edge],
    pseudotime: np.ndarray,
    positions: Optional[np.ndarray] = None,
    velocity: Optional[np.ndarray] = None,
    params: CvTMEParams = CvTMEParams(),
) -> float:
    """Pseudotime/velocity direction consistency score."""

    if not tree_edges:
        return 0.0
    diffs = np.array([pseudotime[j] - pseudotime[i] for i, j in tree_edges], dtype=float)
    mad = median_absolute_deviation(diffs)
    q_time = float(np.mean([sigmoid(params.eta_time * d / (mad + params.eps)) for d in diffs]))

    if positions is None or velocity is None:
        return q_time
    x = np.asarray(positions, dtype=float)
    v = np.asarray(velocity, dtype=float)
    vel_scores = []
    for i, j in tree_edges:
        step = x[j] - x[i]
        denom = float(np.linalg.norm(v[i]) * np.linalg.norm(step) + params.eps)
        vel_scores.append(max(0.0, float(np.dot(v[i], step)) / denom))
    q_vel = float(np.mean(vel_scores))
    return float(params.lambda_time * q_time + (1.0 - params.lambda_time) * q_vel)


def null_percentile_score(real_score: float, null_scores: Sequence[float]) -> float:
    """Map a statistic to a fixed [0, 1] mid-rank percentile under its null."""

    values = np.asarray(null_scores, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return float(np.clip(real_score, 0.0, 1.0))
    less = float(np.sum(values < float(real_score)))
    equal = float(np.sum(values == float(real_score)))
    return float((less + 0.5 * equal + 0.5) / (values.size + 1.0))


def absorption_assignment_score(
    absorption: np.ndarray,
    root_assignment: Mapping[int, int],
    roots: Sequence[int],
    params: CvTMEParams = CvTMEParams(),
) -> float:
    """Root assignment consistency score."""

    root_to_col = {int(r): k for k, r in enumerate(roots)}
    non_roots = [i for i in range(absorption.shape[0]) if i not in root_to_col]
    vals = []
    for i in non_roots:
        z = root_assignment.get(i)
        if z in root_to_col:
            vals.append(float(absorption[i, root_to_col[z]]))
    if not vals:
        return 0.0
    p_geo = math.exp(float(np.mean(np.log(np.array(vals) + params.eps))))
    k = len(roots)
    if k <= 1:
        return 1.0
    score = (p_geo - 1.0 / k) / (1.0 - 1.0 / k)
    return float(np.clip(score, 0.0, 1.0))


def ambiguity_from_absorption(absorption: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Normalized root entropy A_i."""

    k = absorption.shape[1]
    if k <= 1:
        return np.zeros(absorption.shape[0], dtype=float)
    h = -np.sum(absorption * np.log(absorption + eps), axis=1)
    return np.clip(h / math.log(k), 0.0, 1.0)


def convergence_score(
    tree_edges: Sequence[Edge],
    root_assignment: Mapping[int, int],
    ambiguity: np.ndarray,
    candidate_edges: Optional[Sequence[Edge]] = None,
    params: CvTMEParams = CvTMEParams(),
) -> float:
    """F1-style convergence score based on neighborhood root mixing.

    When candidate graph edges are available, convergence is defined as a
    collision-belt signal: a node is tree-supported if its local graph
    neighborhood contains assignments from at least two roots. The score then
    checks whether those mixed-root neighborhoods coincide with high absorption
    ambiguity. The older incoming-tree-edge definition is kept as a fallback.
    """

    if candidate_edges is not None:
        neighbor_roots: Dict[int, Set[int]] = {}
        tree_nodes = {int(i) for edge in tree_edges for i in edge}
        for i, j in candidate_edges:
            if i in root_assignment and j in root_assignment:
                neighbor_roots.setdefault(int(i), set()).add(int(root_assignment[j]))
                neighbor_roots.setdefault(int(j), set()).add(int(root_assignment[i]))
        if tree_nodes:
            c_tree = {i for i, roots in neighbor_roots.items() if i in tree_nodes and len(roots) >= 2}
        else:
            c_tree = {i for i, roots in neighbor_roots.items() if len(roots) >= 2}
    else:
        incoming_roots: Dict[int, Set[int]] = {}
        for u, i in tree_edges:
            if u in root_assignment:
                incoming_roots.setdefault(i, set()).add(int(root_assignment[u]))
        c_tree = {i for i, roots in incoming_roots.items() if len(roots) >= 2}
    a_theta = {int(i) for i, val in enumerate(ambiguity) if val > params.theta_ambiguity}
    if not c_tree and not a_theta:
        return 1.0
    if not c_tree or not a_theta:
        return 0.0
    precision = sum(float(ambiguity[i]) for i in c_tree) / (len(c_tree) + params.eps)
    recall = len(c_tree.intersection(a_theta)) / (len(a_theta) + params.eps)
    return float(2.0 * precision * recall / (precision + recall + params.eps))


def relationship_score(
    absorption: np.ndarray,
    relationship_labels: Mapping[Tuple[int, int], float],
    roots: Sequence[int],
    params: CvTMEParams = CvTMEParams(),
) -> Optional[float]:
    """Inter-root relationship consistency score with CLR transform."""

    if not relationship_labels:
        return None
    root_to_col = {int(r): k for k, r in enumerate(roots)}
    clr = np.log(absorption + params.eps)
    clr -= np.mean(clr, axis=1, keepdims=True)
    vals = []
    for (ra, rb), y in relationship_labels.items():
        if abs(float(y)) <= 0 or ra not in root_to_col or rb not in root_to_col:
            continue
        a = clr[:, root_to_col[ra]]
        b = clr[:, root_to_col[rb]]
        rho = pearson_corr(a, b)
        vals.append(sigmoid(params.kappa_relationship * float(y) * rho))
    if not vals:
        return None
    return float(np.mean(vals))


def biological_score(
    tree_edges: Sequence[Edge],
    lr: Optional[np.ndarray] = None,
    target: Optional[np.ndarray] = None,
    pathway: Optional[np.ndarray] = None,
    weights: Optional[Mapping[str, float]] = None,
    params: CvTMEParams = CvTMEParams(),
) -> Optional[float]:
    """Weighted geometric mean of LR, target, and pathway evidence."""

    mats = {"lr": lr, "target": target, "pathway": pathway}
    present = {k: normalize_matrix(v) for k, v in mats.items() if v is not None}
    if not present or not tree_edges:
        return None
    raw_weights = dict(weights or {"lr": 1.0, "target": 1.0, "pathway": 1.0})
    total = sum(max(0.0, raw_weights.get(k, 0.0)) for k in present)
    if total <= 0:
        total = float(len(present))
        raw_weights = {k: 1.0 for k in present}
    edge_scores = []
    for i, j in tree_edges:
        log_score = 0.0
        for name, mat in present.items():
            w = max(0.0, raw_weights.get(name, 0.0)) / total
            log_score += w * math.log(float(mat[i, j]) + params.eps)
        edge_scores.append(math.exp(log_score))
    return float(np.mean(edge_scores))


def stability_score(
    bootstrap_trees: Sequence[TreeResult],
    params: CvTMEParams = CvTMEParams(),
) -> Optional[float]:
    """Bootstrap stability over edges, root labels, and pseudotime."""

    b = len(bootstrap_trees)
    if b < 2:
        return None
    edge_vals = []
    root_vals = []
    time_vals = []
    for a in range(b):
        for c in range(a + 1, b):
            ta, tb = bootstrap_trees[a], bootstrap_trees[c]
            ea, eb = set(ta.edges), set(tb.edges)
            edge_vals.append(len(ea & eb) / (len(ea | eb) + params.eps))
            common_nodes = sorted(set(ta.root_assignment).intersection(tb.root_assignment))
            if common_nodes:
                za = [ta.root_assignment[i] for i in common_nodes]
                zb = [tb.root_assignment[i] for i in common_nodes]
                root_vals.append(max(0.0, adjusted_rand_index(za, zb)))
            m = min(len(ta.pseudotime), len(tb.pseudotime))
            if m > 1:
                time_vals.append((1.0 + spearman_corr(ta.pseudotime[:m], tb.pseudotime[:m])) / 2.0)
    if not edge_vals:
        return None
    q_edge = float(np.mean(edge_vals))
    q_root = float(np.mean(root_vals)) if root_vals else 0.0
    q_time = float(np.mean(time_vals)) if time_vals else 0.0
    return float(
        params.omega_edge_stab * q_edge
        + params.omega_root_stab * q_root
        + params.omega_time_stab * q_time
    )


def topology_score(
    tree_edges: Sequence[Edge],
    pseudotime: np.ndarray,
    ambiguity: np.ndarray,
    bio_edge_scores: Optional[Mapping[Edge, float]] = None,
    bio_hub: Optional[Mapping[int, float]] = None,
    unsupported_cycles: int = 0,
    candidate_edges: Optional[Sequence[Edge]] = None,
    params: CvTMEParams = CvTMEParams(),
) -> float:
    """Topological parsimony score."""

    degree = np.zeros(len(pseudotime), dtype=float)
    for i, j in tree_edges:
        degree[i] += 1
        degree[j] += 1
    bio_hub = bio_hub or {}
    hub_penalties = []
    for i, deg in enumerate(degree):
        hub_penalties.append(
            max(0.0, deg - params.d_max_hub)
            * (1.0 - float(ambiguity[i]))
            * (1.0 - float(bio_hub.get(i, 0.0)))
        )
    c_hub = float(np.mean(hub_penalties)) if hub_penalties else 0.0

    bio_edge_scores = bio_edge_scores or {}
    reference_edges = list(candidate_edges or tree_edges)
    reference_deltas = np.asarray(
        [abs(float(pseudotime[j] - pseudotime[i])) for i, j in reference_edges],
        dtype=float,
    )
    if params.theta_shortcut is None:
        positive = reference_deltas[reference_deltas > params.eps]
        theta_shortcut = (
            float(np.quantile(positive, params.theta_shortcut_quantile))
            if positive.size
            else 1.0
        )
    else:
        theta_shortcut = float(params.theta_shortcut)
    shortcut_penalties = []
    for i, j in tree_edges:
        excess = max(
            0.0,
            (abs(float(pseudotime[j] - pseudotime[i])) - theta_shortcut)
            / (theta_shortcut + params.eps),
        )
        shortcut_penalties.append(
            excess * (1.0 - float(bio_edge_scores.get((i, j), 0.0)))
        )
    c_shortcut = float(np.mean(shortcut_penalties)) if shortcut_penalties else 0.0

    c_topo = (
        params.lambda_cycle * float(unsupported_cycles)
        + params.lambda_hub * c_hub
        + params.lambda_shortcut * c_shortcut
    )
    return float(math.exp(-c_topo))


def tree_contract_score(
    tree: TreeResult,
    candidate_edges: Optional[Sequence[Edge]] = None,
    eps: float = 1e-8,
) -> Tuple[float, Dict[str, float]]:
    """Score method-agnostic directed-tree validity and coverage.

    Convergent DAGs are allowed: non-root nodes are not required to have exactly
    one parent. Extra edges receive a soft complexity penalty instead.
    """

    n = int(tree.n_nodes)
    roots = {int(root) for root in tree.roots if 0 <= int(root) < n}
    raw_edges = [(int(i), int(j)) for i, j in tree.edges]
    valid_edges = [(i, j) for i, j in raw_edges if 0 <= i < n and 0 <= j < n and i != j]
    unique_edges = list(dict.fromkeys(valid_edges))
    node_validity = len(valid_edges) / (len(raw_edges) + eps) if raw_edges else 0.0
    uniqueness = len(unique_edges) / (len(valid_edges) + eps) if valid_edges else 0.0

    if candidate_edges is None:
        candidate_support = 1.0
    else:
        allowed = {(int(i), int(j)) for i, j in candidate_edges}
        candidate_support = (
            sum(1 for edge in unique_edges if edge in allowed) / (len(unique_edges) + eps)
            if unique_edges else 0.0
        )

    outgoing: Dict[int, List[int]] = {i: [] for i in range(n)}
    indegree = np.zeros(n, dtype=int)
    for i, j in unique_edges:
        outgoing[i].append(j)
        indegree[j] += 1
    reached = set(roots)
    stack = list(roots)
    while stack:
        node = stack.pop()
        for nxt in outgoing[node]:
            if nxt not in reached:
                reached.add(nxt)
                stack.append(nxt)
    coverage = len(reached) / max(1, n)
    root_source = (
        float(np.mean([indegree[root] == 0 for root in roots])) if roots else 0.0
    )

    work_indegree = indegree.copy()
    queue = [i for i in range(n) if work_indegree[i] == 0]
    visited = 0
    while queue:
        node = queue.pop()
        visited += 1
        for nxt in outgoing[node]:
            work_indegree[nxt] -= 1
            if work_indegree[nxt] == 0:
                queue.append(nxt)
    acyclic = 1.0 if visited == n else 0.0

    forest_edges = max(0, n - len(roots))
    excess = max(0, len(unique_edges) - forest_edges)
    complexity = math.exp(-excess / max(1, forest_edges))
    metrics = {
        "node_validity": float(np.clip(node_validity, 0.0, 1.0)),
        "edge_uniqueness": float(np.clip(uniqueness, 0.0, 1.0)),
        "candidate_support": float(np.clip(candidate_support, 0.0, 1.0)),
        "root_reachability": float(np.clip(coverage, 0.0, 1.0)),
        "root_source_fraction": float(np.clip(root_source, 0.0, 1.0)),
        "acyclic": acyclic,
        "complexity": float(np.clip(complexity, 0.0, 1.0)),
    }
    score = float(np.mean(list(metrics.values())))
    return score, metrics


def final_weighted_score(
    components: Mapping[str, Optional[float]],
    component_weights: Mapping[str, float] = DEFAULT_COMPONENT_WEIGHTS,
) -> Tuple[float, Dict[str, float], Dict[str, float]]:
    """Aggregate observable internal components with positive weights."""

    observed = {k: float(v) for k, v in components.items() if v is not None and np.isfinite(v)}
    if not observed:
        return 0.0, {}, {}
    scored = {
        k: v
        for k, v in observed.items()
        if k not in INDEPENDENT_VALIDATION_COMPONENTS
        and float(component_weights.get(k, 0.0)) > 0.0
    }
    total_weight = sum(float(component_weights[k]) for k in scored)
    if total_weight <= 0:
        return 0.0, observed, {k: 0.0 for k in observed}
    weights = {
        k: (float(component_weights[k]) / total_weight if k in scored else 0.0)
        for k in observed
    }
    total = sum(weights[k] * observed[k] for k in scored)
    return float(np.clip(total, 0.0, 1.0)), observed, weights


def evaluate_tree(
    tree: TreeResult,
    s_eval: np.ndarray,
    candidate_edges: Optional[Sequence[Edge]] = None,
    null_trees: Optional[Sequence[Sequence[Edge]]] = None,
    relationship_labels: Optional[Mapping[Tuple[int, int], float]] = None,
    lr: Optional[np.ndarray] = None,
    target: Optional[np.ndarray] = None,
    pathway: Optional[np.ndarray] = None,
    positions: Optional[np.ndarray] = None,
    velocity: Optional[np.ndarray] = None,
    direction_pseudotime: Optional[np.ndarray] = None,
    direction_null_trees: Optional[Sequence[Sequence[Edge]]] = None,
    bootstrap_trees: Optional[Sequence[TreeResult]] = None,
    component_weights: Mapping[str, float] = DEFAULT_COMPONENT_WEIGHTS,
    params: CvTMEParams = CvTMEParams(),
) -> ScoreResult:
    """Compute all available cvTME component scores and the final score."""

    absorption = backward_absorption(s_eval, tree.roots, candidate_edges, params)
    ambiguity = ambiguity_from_absorption(absorption, params.eps)
    q_bio = biological_score(tree.edges, lr=lr, target=target, pathway=pathway, params=params)

    evaluation_pseudotime = tree.pseudotime if direction_pseudotime is None else direction_pseudotime
    q_direction_raw = direction_score(tree.edges, evaluation_pseudotime, positions, velocity, params)
    q_direction = (
        null_percentile_score(
            q_direction_raw,
            [direction_score(edges, evaluation_pseudotime, positions, velocity, params) for edges in direction_null_trees],
        )
        if direction_null_trees
        else q_direction_raw
    )
    contract, _ = tree_contract_score(tree, candidate_edges, params.eps)
    q_topology = topology_score(
        tree.edges,
        evaluation_pseudotime,
        ambiguity,
        candidate_edges=candidate_edges,
        params=params,
    )

    multi_root = len(set(tree.roots)) > 1
    components: Dict[str, Optional[float]] = {
        "edge": edge_support_score(tree.edges, s_eval, null_trees, candidate_edges, params),
        "direction": q_direction,
        "absorption": absorption_assignment_score(absorption, tree.root_assignment, tree.roots, params) if multi_root else None,
        "convergence": convergence_score(tree.edges, tree.root_assignment, ambiguity, candidate_edges, params) if multi_root else None,
        "relationship": relationship_score(absorption, relationship_labels or {}, tree.roots, params),
        "biology": q_bio,
        "stability": stability_score(bootstrap_trees or [], params),
        "topology": math.sqrt(max(0.0, q_topology) * max(0.0, contract)),
    }
    total, observed, weights = final_weighted_score(components, component_weights)
    return ScoreResult(total=total, components=observed, weights=weights, absorption=absorption, ambiguity=ambiguity)


def empirical_p_value(real_score: float, null_scores: Sequence[float]) -> float:
    """Empirical p-value using the standard +1 correction."""

    n = len(null_scores)
    if n == 0:
        raise ValueError("null_scores cannot be empty")
    exceed = sum(1 for x in null_scores if float(x) >= float(real_score))
    return float((1 + exceed) / (n + 1))


def method_level_score(scores: Sequence[float], lambda_uncertainty: float = 0.5) -> float:
    """Score(M)-lambda*Uncertainty(M)."""

    arr = np.asarray(scores, dtype=float)
    if arr.size == 0:
        raise ValueError("scores cannot be empty")
    return float(np.mean(arr) - lambda_uncertainty * np.std(arr))


def random_null_trees(
    candidate_edges: Sequence[Edge],
    n_edges: int,
    n_null: int,
    seed: Optional[int] = None,
) -> List[List[Edge]]:
    """Simple communication-edge permutation null model."""

    rng = np.random.default_rng(seed)
    edges = list(candidate_edges)
    if n_edges > len(edges):
        raise ValueError("n_edges cannot exceed number of candidate_edges")
    nulls = []
    for _ in range(n_null):
        idx = rng.choice(len(edges), size=n_edges, replace=False)
        nulls.append([edges[int(i)] for i in idx])
    return nulls


def rooted_forest_null_trees(
    candidate_edges: Sequence[Edge],
    n_nodes: int,
    roots: Sequence[int],
    n_null: int,
    seed: Optional[int] = None,
) -> List[List[Edge]]:
    """Generate topology-matched random rooted spanning forests.

    Each null uses the same candidate graph and roots as the observed tree,
    contains one root per component, and is oriented away from that root.
    """

    n = int(n_nodes)
    root_list = list(dict.fromkeys(int(root) for root in roots))
    if not root_list:
        raise ValueError("roots cannot be empty")
    undirected = sorted({(min(int(i), int(j)), max(int(i), int(j))) for i, j in candidate_edges if i != j})
    rng = np.random.default_rng(seed)
    nulls: List[List[Edge]] = []
    for _ in range(int(n_null)):
        parent = list(range(n))
        root_owner: List[Optional[int]] = [None] * n
        for root in root_list:
            root_owner[root] = root

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        chosen: List[Tuple[int, int]] = []
        for index in rng.permutation(len(undirected)):
            i, j = undirected[int(index)]
            ri, rj = find(i), find(j)
            if ri == rj:
                continue
            if root_owner[ri] is not None and root_owner[rj] is not None:
                continue
            if rng.random() < 0.5:
                ri, rj = rj, ri
            parent[rj] = ri
            root_owner[ri] = root_owner[ri] if root_owner[ri] is not None else root_owner[rj]
            chosen.append((i, j))
            if len(chosen) == n - len(root_list):
                break
        if len(chosen) != n - len(root_list):
            raise ValueError("candidate graph cannot form a root-separated spanning forest")

        adjacency: Dict[int, List[int]] = {i: [] for i in range(n)}
        for i, j in chosen:
            adjacency[i].append(j)
            adjacency[j].append(i)
        directed: List[Edge] = []
        seen = set(root_list)
        queue = list(root_list)
        while queue:
            node = queue.pop(0)
            for nxt in adjacency[node]:
                if nxt not in seen:
                    seen.add(nxt)
                    queue.append(nxt)
                    directed.append((node, nxt))
        if len(seen) != n:
            raise ValueError("null forest did not cover every node")
        nulls.append(directed)
    return nulls


def adjusted_rand_index(labels_a: Sequence[int], labels_b: Sequence[int]) -> float:
    """Adjusted Rand index without sklearn."""

    if len(labels_a) != len(labels_b):
        raise ValueError("label arrays must have equal length")
    n = len(labels_a)
    if n < 2:
        return 1.0
    a_vals = {v: i for i, v in enumerate(sorted(set(labels_a)))}
    b_vals = {v: i for i, v in enumerate(sorted(set(labels_b)))}
    table = np.zeros((len(a_vals), len(b_vals)), dtype=int)
    for a, b in zip(labels_a, labels_b):
        table[a_vals[a], b_vals[b]] += 1

    def comb2(x: np.ndarray) -> float:
        return float(np.sum(x * (x - 1) / 2.0))

    sum_comb = comb2(table)
    sum_a = comb2(table.sum(axis=1))
    sum_b = comb2(table.sum(axis=0))
    total = n * (n - 1) / 2.0
    expected = sum_a * sum_b / total if total else 0.0
    max_index = 0.5 * (sum_a + sum_b)
    denom = max_index - expected
    if abs(denom) < 1e-12:
        return 0.0
    return float((sum_comb - expected) / denom)


def spearman_corr(a: Sequence[float], b: Sequence[float]) -> float:
    return pearson_corr(rankdata(a), rankdata(b))


def pearson_corr(a: Sequence[float], b: Sequence[float]) -> float:
    x = np.asarray(a, dtype=float)
    y = np.asarray(b, dtype=float)
    if x.size != y.size or x.size < 2:
        return 0.0
    x = x - np.mean(x)
    y = y - np.mean(y)
    denom = float(np.linalg.norm(x) * np.linalg.norm(y))
    if denom <= 0:
        return 0.0
    return float(np.dot(x, y) / denom)


def rankdata(x: Sequence[float]) -> np.ndarray:
    """Average ranks for ties, 0-based."""

    arr = np.asarray(x, dtype=float)
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty(len(arr), dtype=float)
    i = 0
    while i < len(arr):
        j = i + 1
        while j < len(arr) and arr[order[j]] == arr[order[i]]:
            j += 1
        ranks[order[i:j]] = (i + j - 1) / 2.0
        i = j
    return ranks


def median_absolute_deviation(x: Sequence[float]) -> float:
    arr = np.asarray(x, dtype=float)
    med = float(np.median(arr))
    return float(np.median(np.abs(arr - med)))


def sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(float(x) / math.sqrt(2.0)))


if __name__ == "__main__":
    # Tiny runnable smoke example.
    cmi = np.array(
        [
            [0.0, 0.8, 0.3, 0.2],
            [0.2, 0.0, 0.6, 0.4],
            [0.1, 0.3, 0.0, 0.9],
            [0.7, 0.2, 0.5, 0.0],
        ]
    )
    lr = np.array(
        [
            [0.0, 0.7, 0.2, 0.1],
            [0.3, 0.0, 0.5, 0.2],
            [0.2, 0.1, 0.0, 0.8],
            [0.6, 0.3, 0.4, 0.0],
        ]
    )
    evidence = {"cmi": cmi, "lr": lr}
    s_build = combine_evidence(evidence, weights={"cmi": 1.0}, exclude=[])
    s_eval = combine_evidence(evidence, weights={"lr": 1.0}, exclude=["cmi"])
    dist = communication_distance(s_build)
    tree = build_multiroot_msf(dist, roots=[0, 3])
    candidates = [(i, j) for i in range(cmi.shape[0]) for j in range(cmi.shape[0]) if i != j]
    nulls = random_null_trees(candidates, n_edges=len(tree.edges), n_null=100, seed=7)
    result = evaluate_tree(tree, s_eval, candidate_edges=candidates, null_trees=nulls, lr=lr)
    print("Q_cvTME:", round(result.total, 4))
    print("components:", {k: round(v, 4) for k, v in result.components.items()})
