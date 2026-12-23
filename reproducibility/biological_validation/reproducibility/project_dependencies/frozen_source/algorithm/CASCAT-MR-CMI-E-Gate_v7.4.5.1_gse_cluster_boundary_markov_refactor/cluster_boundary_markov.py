"""Fixed-boundary cluster Markov primitives for v7.4.5.1.

The solver exposes three deliberately separate objects:
H: graph-harmonic boundary response, U: compatibility-weighted unnormalised
cluster response, and A: one-time cross-cluster normalised competition.
"""
from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Iterable

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import splu
from scipy.sparse.csgraph import connected_components


TOL = 1e-12


@dataclass
class FixedBoundaryResult:
    harmonic: np.ndarray
    component_audit: pd.DataFrame
    solver_audit: pd.DataFrame


def transition_from_edges(n_nodes: int, edges: pd.DataFrame, beta: float = 4.0) -> sparse.csr_matrix:
    """Legacy pre-mask transition: P_ij ∝ exp(beta * S_global), undirected."""
    rows, cols, vals = [], [], []
    for r in edges.itertuples(index=False):
        i, j = int(r.source), int(r.target)
        s = float(getattr(r, "S_global"))
        if 0 <= i < n_nodes and 0 <= j < n_nodes and np.isfinite(s) and s > 0:
            v = float(np.exp(np.clip(beta * s, -50.0, 50.0)))
            rows.extend((i, j)); cols.extend((j, i)); vals.extend((v, v))
    W = sparse.csr_matrix((vals, (rows, cols)), shape=(n_nodes, n_nodes), dtype=np.float64)
    W.sum_duplicates()
    den = np.asarray(W.sum(axis=1)).ravel()
    inv = np.zeros(n_nodes, dtype=np.float64)
    inv[den > 0] = 1.0 / den[den > 0]
    return (sparse.diags(inv) @ W).tocsr()


def solve_fixed_boundary_response(P: sparse.csr_matrix, boundary: np.ndarray, roots: list[str], tol: float = TOL,
                                  boundary_nodes: np.ndarray | None = None) -> FixedBoundaryResult:
    """Solve H[A]=G and (I-P_TT)H[T]=P_TA G[A] component-wise, float64 only.

    Components with no *any-root* boundary are set exactly to zero.  No bridge,
    teleportation or regularisation is introduced.
    """
    P = P.tocsr().astype(np.float64)
    n, k = boundary.shape
    if P.shape != (n, n):
        raise ValueError("transition/boundary shape mismatch")
    graph = ((P + P.T) > 0).astype(np.int8)
    n_comp, labels = connected_components(graph, directed=False, return_labels=True)
    H = np.zeros((n, k), dtype=np.float64)
    c_rows, s_rows = [], []
    for ci in range(n_comp):
        nodes = np.flatnonzero(labels == ci)
        B = boundary[nodes]
        is_boundary = (np.sum(B, axis=1) > tol) if boundary_nodes is None else np.asarray(boundary_nodes[nodes], dtype=bool)
        all_boundary = bool(is_boundary.all())
        interior = np.flatnonzero(~is_boundary)
        has_any = bool(is_boundary.any())
        if not has_any:
            reason, solved = "no_boundary_component_U_zero", False
            H[nodes] = 0.0
            residual = 0.0
            matrix_nnz = 0
            elapsed = 0.0
        elif all_boundary:
            reason, solved = "all_nodes_boundary_direct_values", True
            H[nodes] = B
            residual = 0.0
            matrix_nnz = 0
            elapsed = 0.0
        else:
            reason, solved = "fixed_boundary_solved", True
            sub = P[nodes][:, nodes].tocsr()
            Apos = np.flatnonzero(is_boundary)
            Ptt = sub[interior][:, interior].tocsr()
            Pta = sub[interior][:, Apos].tocsr()
            M = (sparse.identity(len(interior), format="csr", dtype=np.float64) - Ptt).tocsc()
            rhs = np.asarray(Pta @ B[Apos], dtype=np.float64)
            start = perf_counter()
            lu = splu(M, permc_spec="COLAMD")
            x = np.asarray(lu.solve(rhs), dtype=np.float64)
            elapsed = perf_counter() - start
            rel = M @ x - rhs
            residual = float(np.linalg.norm(rel) / max(np.linalg.norm(rhs), tol))
            matrix_nnz = int(M.nnz)
            if not np.isfinite(x).all() or residual > 1e-10:
                raise RuntimeError(f"fixed-boundary solve failed in component {ci}: residual={residual}")
            H[nodes[interior]] = x
            H[nodes[Apos]] = B[Apos]
        if np.any(H[nodes] < -tol):
            raise RuntimeError(f"significant negative harmonic response in component {ci}")
        H[nodes][np.abs(H[nodes]) < tol] = 0.0
        for rk, root in enumerate(roots):
            own = B[:, rk] > tol
            c_rows.append({"root_cluster": root, "component_id": int(ci), "n_nodes": int(len(nodes)),
                           "n_anchor_nodes": int(own.sum()), "total_anchor_weight": float(B[:, rk].sum()),
                           "has_boundary": bool(own.any()), "all_nodes_are_boundary": all_boundary,
                           "interior_node_count": int(len(interior)), "path_to_boundary": bool(has_any),
                           "response_solvable": bool(has_any),
                           "failure_reason": "" if has_any else "no_root_boundary_U_zero"})
            s_rows.append({"root_cluster": root, "component_id": int(ci), "matrix_shape": str((len(interior), len(interior))),
                           "nnz": matrix_nnz, "solver": "scipy.sparse.linalg.splu" if has_any and not all_boundary else "direct_boundary_or_zero",
                           "factorization_method": "COLAMD" if has_any and not all_boundary else "none",
                           "condition_estimate": np.nan, "absolute_residual": residual, "relative_residual": residual,
                           "minimum_H": float(H[nodes, rk].min()), "maximum_H": float(H[nodes, rk].max()),
                           "significant_negative_count": int((H[nodes, rk] < -tol).sum()), "solve_time_seconds": elapsed,
                           "peak_memory_bytes_estimate": int(matrix_nnz * (8 + 4 + 4)) if matrix_nnz else 0,
                           "status": reason})
    return FixedBoundaryResult(H, pd.DataFrame(c_rows), pd.DataFrame(s_rows))


def compute_cluster_compatibility(node_compositions: np.ndarray, boundary: np.ndarray, tol: float = TOL) -> tuple[np.ndarray, np.ndarray]:
    """Cluster-weighted composition cosine, applied once after H; anchors remain exact boundary values."""
    V = np.nan_to_num(np.asarray(node_compositions, dtype=np.float64), nan=0.0)
    n, k = boundary.shape
    profile = boundary.T @ V
    out = np.zeros((n, k), dtype=np.float64)
    norm_v = np.linalg.norm(V, axis=1)
    for c in range(k):
        norm_p = float(np.linalg.norm(profile[c]))
        if norm_p > tol:
            out[:, c] = np.clip((V @ profile[c]) / np.maximum(norm_v * norm_p, tol), 0.0, 1.0)
        # Fixed boundary convention overrides compatibility exactly at anchors.
        out[boundary[:, c] > tol, c] = 1.0
    return out, profile


def unnormalized_response(harmonic: np.ndarray, compatibility: np.ndarray, boundary: np.ndarray, tol: float = TOL) -> np.ndarray:
    U = np.asarray(harmonic, dtype=np.float64) * np.asarray(compatibility, dtype=np.float64)
    U[np.abs(U) < tol] = 0.0
    if np.any(U < -tol):
        raise RuntimeError("significant negative U")
    U[U < 0] = 0.0
    # Enforce the declared Dirichlet boundary, including shared anchors.
    boundary_nodes = np.sum(boundary, axis=1) > tol
    U[boundary_nodes] = boundary[boundary_nodes]
    return U


def normalize_root_competition_once(U: np.ndarray, tol: float = TOL) -> tuple[np.ndarray, np.ndarray]:
    sums = U.sum(axis=1)
    A = np.zeros_like(U, dtype=np.float64)
    valid = sums > tol
    A[valid] = U[valid] / sums[valid, None]
    if not np.allclose(A[valid].sum(axis=1), 1.0, atol=1e-12, rtol=0):
        raise AssertionError("competition normalization invariant failed")
    return A, ~valid


def sharpen_once(A: np.ndarray, q: float = 1.5, tol: float = TOL) -> np.ndarray:
    q = max(1.0, float(q))
    powered = np.power(np.clip(A, 0.0, 1.0), q)
    den = powered.sum(axis=1)
    out = np.zeros_like(powered)
    valid = den > tol
    out[valid] = powered[valid] / den[valid, None]
    return out


def legacy_onehot_multiroot(P: sparse.csr_matrix, roots: Iterable[int], compatibility: np.ndarray, tol: float = TOL) -> np.ndarray:
    """Independent reference of old K>=2 pre-sharpen formula on one component.

    This deliberately does not call the new boundary solver: its direct RHS is
    P_TR and its roots are one-hot absorbing states, matching the legacy helper.
    """
    roots = np.asarray(list(roots), dtype=int)
    n, k = P.shape[0], len(roots)
    H = np.zeros((n, k), dtype=np.float64)
    _, labels = connected_components(((P + P.T) > 0).astype(np.int8), directed=False, return_labels=True)
    for comp in sorted(set(labels)):
        nodes = np.flatnonzero(labels == comp)
        root_cols = [j for j, r in enumerate(roots) if int(r) in set(nodes)]
        if not root_cols:
            continue
        local = {int(node): pos for pos, node in enumerate(nodes)}
        local_roots = np.asarray([local[int(roots[j])] for j in root_cols], dtype=int)
        transient = np.asarray([z for z in range(len(nodes)) if z not in set(local_roots)], dtype=int)
        sub = P[nodes][:, nodes].tocsr()
        H[nodes[local_roots], root_cols] = 1.0
        if len(transient):
            M = (sparse.identity(len(transient), format="csr") - sub[transient][:, transient]).tocsc()
            rhs = sub[transient][:, local_roots].toarray()
            H[np.ix_(nodes[transient], root_cols)] = splu(M, permc_spec="COLAMD").solve(rhs)
    U = H * compatibility
    U[roots, :] = 0.0
    U[roots, np.arange(k)] = 1.0
    return normalize_root_competition_once(U, tol)[0]
