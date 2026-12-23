#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Progression-aware, interaction-aware multi-root TME tree construction.

This module deliberately keeps ``run_tme_soft_multiroot_tree_pipeline.py`` as
the base implementation.  It adds progression proxies, a conservative
interaction-v2 correction layer, and per-root acceptance-controlled selection.
Synthetic truth is only read when it is explicitly supplied together with
``--benchmark-mode``.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import traceback
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Optional

import networkx as nx
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path
from scipy.stats import spearmanr

import run_tme_soft_multiroot_tree_pipeline as legacy


@dataclass
class ProgressionConfig(legacy.Config):
    # Selected by the 7-dataset OFAT sensitivity analysis. A sparse
    # metacell-level candidate graph (k=6) improved overall and topology while
    # preserving root recovery; theta_A=0.30 keeps shared-state prevalence
    # interpretable without changing benchmark accuracy.
    k_neighbors: int = 6
    theta_A: float = 0.30
    enable_progression_aware_tree: bool = True
    progression_source: str = "auto"
    lambda_prog: float = 0.20
    theta_progression_jump: Optional[float] = None
    theta_membership_jump: float = 0.25
    w_jump: float = 1.0
    w_smooth: float = 0.5
    w_membership: float = 0.5
    enable_interaction_v2: bool = True
    interaction_refinement_mode: str = "conservative"
    lambda_dir_guard: float = 0.15
    lambda_stability: float = 0.10
    theta_promotion_high: float = 0.15
    theta_inhibition_high: float = 0.20
    theta_conflict_high: float = 0.20
    theta_merge_high: float = 0.15
    enable_acceptance_rule: bool = True
    selected_pseudotime_method: str = "hybrid"
    hybrid_alpha: float = 0.50
    tolerance_direction: float = 0.01
    tolerance_pseudotime: float = 0.02
    tolerance_topology: float = 0.01
    allow_oracle_construction: bool = False
    enable_backbone_pruning: bool = False
    min_branch_nodes: int = 1
    min_branch_pseudotime_span: float = 0.0
    collapse_degree2: bool = True
    score_backbone_not_full: bool = True
    enable_segment_split: bool = True
    segment_split_min_nodes: int = 4
    segment_split_pseudotime_span: float = 0.25
    enable_constrained_pseudotime: bool = True
    constrained_mu: float = 0.60
    constrained_eta: float = 0.30
    constrained_laplacian: float = 0.35
    constrained_root_anchor: float = 25.0
    constrained_monotone_eps: float = 1e-4
    enable_cmi_e: bool = True
    # v6 CMI-E is a confounding gate, not a naive edge-attraction term.
    # lambda_cmi_e is retained for backward compatibility but is not used by v6 cost.
    lambda_cmi_e: float = 0.12
    lambda_cmi_e_drop: float = 0.08
    lambda_cmi_e_trust: float = 0.02
    cmi_e_n_bins: int = 3
    cmi_e_env_method: str = "pca"
    # Zero means all available expression features and all valid edges.
    cmi_e_top_genes: int = 0
    cmi_e_min_valid_edges: int = 0
    cmi_e_use_signature_env: bool = True


def _normalise(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    finite = np.isfinite(values)
    if not finite.any():
        return np.zeros_like(values)
    lo, hi = float(np.nanmin(values[finite])), float(np.nanmax(values[finite]))
    out = np.zeros_like(values)
    if hi > lo:
        out[finite] = (values[finite] - lo) / (hi - lo)
    out[~finite] = 1.0
    return out




# -----------------------------------------------------------------------------
# Environment-adjusted CMI support (CMI-E) for multi-root metacell backbones
# -----------------------------------------------------------------------------

_TME_GENE_SIGNATURES: dict[str, list[str]] = {
    "Hypoxia": ["HIF1A", "VEGFA", "LDHA", "PGK1", "BNIP3", "CA9", "SLC2A1", "ENO1", "ALDOA", "PDK1"],
    "Glycolysis": ["ALDOA", "ENO1", "GAPDH", "GPI", "HK1", "HK2", "LDHA", "PFKL", "PFKP", "PGK1", "PKM", "TPI1"],
    "Oxidative_Stress": ["SOD1", "SOD2", "CAT", "GPX1", "GPX4", "PRDX1", "TXN", "NQO1", "HMOX1", "GSR"],
    "Effector_T": ["IFNG", "GZMA", "GZMB", "PRF1", "CD8A", "CD8B", "CXCL9", "CXCL10", "TBX21", "STAT1"],
    "Immune_Checkpoint": ["PDCD1", "CD274", "CTLA4", "LAG3", "HAVCR2", "TIGIT", "TOX", "ENTPD1"],
    "M2_Macrophage": ["CD163", "MRC1", "MSR1", "CD68", "TGFB1", "IL10", "ARG1", "VEGFA", "CCL2", "CSF1R"],
    "CAF": ["ACTA2", "FAP", "PDGFRA", "PDGFRB", "COL1A1", "COL1A2", "FN1", "THY1", "VIM", "POSTN"],
    "EMT": ["VIM", "CDH2", "SNAI1", "SNAI2", "TWIST1", "ZEB1", "ZEB2", "FN1", "MMP2", "MMP9"],
    "ECM_Remodeling": ["COL1A1", "COL1A2", "COL3A1", "FN1", "MMP2", "MMP9", "MMP14", "LOX", "LOXL2", "TNC"],
    "VEGF_Signaling": ["VEGFA", "VEGFB", "VEGFC", "FLT1", "KDR", "FLT4", "NRP1", "NRP2", "PGF", "ANGPT2"],
}

_TME_SIGNATURE_DIMENSIONS: dict[str, list[str]] = {
    "Metabolic_Stress": ["Hypoxia", "Glycolysis", "Oxidative_Stress"],
    "Immune": ["Effector_T", "Immune_Checkpoint", "M2_Macrophage"],
    "Mesenchymal": ["CAF", "EMT", "ECM_Remodeling"],
    "Angiogenesis": ["VEGF_Signaling"],
}


def _as_dense_float(X) -> np.ndarray:
    if hasattr(X, "toarray"):
        X = X.toarray()
    return np.asarray(X, dtype=float)


def _standardize_columns(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    mu = np.nanmean(X, axis=0, keepdims=True)
    sd = np.nanstd(X, axis=0, keepdims=True)
    sd[sd < 1e-12] = 1.0
    return np.nan_to_num((X - mu) / sd, nan=0.0, posinf=0.0, neginf=0.0)


def _first_pc_score(X: np.ndarray) -> np.ndarray:
    Xs = _standardize_columns(X)
    if Xs.ndim != 2 or min(Xs.shape) == 0:
        return np.zeros(Xs.shape[0] if Xs.ndim == 2 else 0, dtype=float)
    try:
        u, svals, _ = np.linalg.svd(Xs, full_matrices=False)
        if len(svals) == 0:
            return np.zeros(Xs.shape[0], dtype=float)
        return _normalise(u[:, 0] * svals[0])
    except np.linalg.LinAlgError:
        return _normalise(np.nanmean(Xs, axis=1))


def _feature_matrix_for_cmi_e(adata, emb: Optional[np.ndarray], cfg: ProgressionConfig) -> tuple[np.ndarray, str]:
    """Return node-by-feature matrix for CMI-E support estimation.

    We prefer expression features because CASCAT CMI is expression-profile based.
    To keep the estimator stable on small metacell graphs, only the top-variable
    genes are retained. If expression is unavailable, fall back to the embedding.
    """
    X = None
    source = "expression"
    try:
        X = _as_dense_float(adata.X)
    except Exception:
        X = None
    if X is None or X.ndim != 2 or X.shape[0] != adata.n_obs or X.shape[1] < 2:
        X = np.asarray(emb, dtype=float) if emb is not None else np.zeros((adata.n_obs, 1), dtype=float)
        source = "embedding_fallback"
    requested_top = int(getattr(cfg, "cmi_e_top_genes", 0) or 0)
    top = X.shape[1] if requested_top <= 0 else max(2, requested_top)
    if requested_top > 0 and X.shape[1] > top:
        var = np.nanvar(X, axis=0)
        keep = np.argsort(-var)[:top]
        X = X[:, keep]
        source += f"_top{top}"
    return _standardize_columns(X), source


def _environment_from_tme_signatures(adata, X: np.ndarray) -> tuple[Optional[np.ndarray], Optional[np.ndarray], str, dict[str, int]]:
    """Construct TME environment score from built-in signatures when genes exist."""
    if not hasattr(adata, "var_names"):
        return None, None, "no_var_names", {}
    var_lookup = {str(g).upper(): i for i, g in enumerate(adata.var_names)}
    sig_scores: dict[str, np.ndarray] = {}
    hit_counts: dict[str, int] = {}
    for name, genes in _TME_GENE_SIGNATURES.items():
        idx = [var_lookup[g.upper()] for g in genes if g.upper() in var_lookup and var_lookup[g.upper()] < X.shape[1]]
        hit_counts[name] = len(idx)
        if len(idx) >= 2:
            sig_scores[name] = np.nanmean(X[:, idx], axis=1)
    dim_scores = []
    for _, sigs in _TME_SIGNATURE_DIMENSIONS.items():
        available = [sig_scores[s] for s in sigs if s in sig_scores]
        if available:
            dim_scores.append(np.nanmean(np.vstack(available), axis=0))
    if len(dim_scores) == 0:
        return None, None, "signature_genes_insufficient", hit_counts
    D = np.vstack(dim_scores).T
    score = _first_pc_score(D)
    return score, None, "tme_signature_pca", hit_counts


def _environment_covariates_for_cmi_e(adata, X: np.ndarray, emb: Optional[np.ndarray], cfg: ProgressionConfig) -> tuple[np.ndarray, np.ndarray, str, dict[str, object]]:
    """Build the environmental variable E used by CMI-E.

    Priority:
    1) pre-existing adata.obs['env_score']/['env_bin'];
    2) TME gene-signature score when marker genes are present;
    3) first PC of expression/embedding as a benchmark-safe fallback.
    """
    info: dict[str, object] = {}
    if "env_score" in adata.obs:
        score = pd.to_numeric(adata.obs["env_score"], errors="coerce").to_numpy(dtype=float)
        source = "obs_env_score"
    elif bool(getattr(cfg, "cmi_e_use_signature_env", True)):
        try:
            X_sig = _as_dense_float(adata.X)
        except Exception:
            X_sig = X
        score, _, source, hits = _environment_from_tme_signatures(adata, X_sig)
        info["signature_hits"] = hits
        if score is None:
            base = X if X.shape[1] >= 2 else np.asarray(emb if emb is not None else X, dtype=float)
            score = _first_pc_score(base)
            source = "fallback_feature_pc1"
    else:
        base = X if X.shape[1] >= 2 else np.asarray(emb if emb is not None else X, dtype=float)
        score = _first_pc_score(base)
        source = "feature_pc1"
    score = _normalise(np.asarray(score, dtype=float))
    if "env_bin" in adata.obs:
        bins = pd.to_numeric(adata.obs["env_bin"], errors="coerce").fillna(0).astype(int).to_numpy()
    else:
        q = max(2, int(getattr(cfg, "cmi_e_n_bins", 3)))
        try:
            score_series = pd.Series(score, dtype=float)
            bins = (
                pd.qcut(score_series, q=q, labels=False, duplicates="drop")
                .fillna(0)
                .astype(int)
                .to_numpy()
            )
        except Exception:
            bins = np.zeros(len(score), dtype=int)
    bins = np.asarray(bins, dtype=int)
    info["env_source"] = source
    info["n_env_bins_actual"] = int(len(set(bins.tolist()))) if len(bins) else 0
    return score, bins, source, info


def _one_hot_bins(bins: np.ndarray) -> np.ndarray:
    vals = sorted(set(np.asarray(bins, dtype=int).tolist()))
    if len(vals) <= 1:
        return np.zeros((len(bins), 0), dtype=float)
    # Drop the first level to avoid exact collinearity with the intercept.
    cols = [(bins == v).astype(float) for v in vals[1:]]
    return np.vstack(cols).T if cols else np.zeros((len(bins), 0), dtype=float)


def _residualize_features(X: np.ndarray, design: np.ndarray) -> np.ndarray:
    design = np.asarray(design, dtype=float)
    X = np.asarray(X, dtype=float)
    try:
        beta = np.linalg.lstsq(design, X, rcond=None)[0]
        R = X - design @ beta
    except np.linalg.LinAlgError:
        R = X - np.nanmean(X, axis=0, keepdims=True)
    return _standardize_columns(R)


def _row_correlation_to_mi(row_i: np.ndarray, row_j: np.ndarray) -> tuple[float, float]:
    xi = np.asarray(row_i, dtype=float)
    xj = np.asarray(row_j, dtype=float)
    xi = xi - np.nanmean(xi)
    xj = xj - np.nanmean(xj)
    denom = float(np.linalg.norm(xi) * np.linalg.norm(xj))
    if denom <= 1e-12:
        return 0.0, 0.0
    r = float(np.clip(np.dot(xi, xj) / denom, -0.999999, 0.999999))
    mi = float(max(0.0, -0.5 * math.log(max(1.0 - r * r, 1e-12))))
    return mi, r


def compute_cmi_e_edge_support(
    adata,
    edges_df: pd.DataFrame,
    A: np.ndarray,
    roots: list[int],
    emb: Optional[np.ndarray],
    cfg: ProgressionConfig,
) -> pd.DataFrame:
    """CMI-E evidence for multi-root metacell edge reliability.

    v6 treats CMI-E as a confounding-aware gate rather than a naive attraction
    score.  For each root k and candidate edge (i, j), it estimates two
    Gaussian-CMI-like dependencies from expression/embedding profiles:

      raw CMI: residualise profiles against root membership R_k only.
      env CMI: residualise profiles against R_k and environmental state E.

    A large raw-to-env drop indicates that the edge dependency is likely driven
    by the shared microenvironment rather than a stable root-specific trajectory
    relation.  A trustworthy edge should have high env-CMI and small drop.

    The returned table contains raw/env supports, env_drop, env_trust, and edge
    annotations.  It does not use benchmark truth.
    """
    if not bool(getattr(cfg, "enable_cmi_e", True)):
        return pd.DataFrame()
    if edges_df is None or edges_df.empty:
        return pd.DataFrame()

    X, feature_source = _feature_matrix_for_cmi_e(adata, emb, cfg)
    env_score, env_bin, env_source, env_info = _environment_covariates_for_cmi_e(adata, X, emb, cfg)
    bin_oh = _one_hot_bins(env_bin)
    primary = np.argmax(A, axis=1) if A.size else np.zeros(adata.n_obs, dtype=int)

    rows = []
    for k, root in enumerate(roots):
        root_membership = A[:, k] if k < A.shape[1] else np.zeros(adata.n_obs, dtype=float)

        raw_design = np.vstack([np.ones(adata.n_obs), _normalise(root_membership)]).T
        env_cols = [np.ones(adata.n_obs), _normalise(root_membership), _normalise(env_score)]
        if bin_oh.shape[1] > 0:
            env_cols.extend([bin_oh[:, j] for j in range(bin_oh.shape[1])])
        env_design = np.vstack(env_cols).T

        R_raw = _residualize_features(X, raw_design)
        R_env = _residualize_features(X, env_design)
        sub_rows = []

        for row in edges_df.itertuples(index=False):
            i, j = int(row.source), int(row.target)
            if i >= R_env.shape[0] or j >= R_env.shape[0]:
                continue
            cmi_raw, corr_raw = _row_correlation_to_mi(R_raw[i], R_raw[j])
            cmi_env, corr_env = _row_correlation_to_mi(R_env[i], R_env[j])
            if cmi_raw > cfg.eps:
                env_drop = float(np.clip((cmi_raw - cmi_env) / (cmi_raw + cfg.eps), 0.0, 1.0))
            else:
                env_drop = 0.0
            cross_root = bool(primary[i] != primary[j])
            prog_gap = 0.0
            try:
                prog_gap = abs(float(root_membership[i]) - float(root_membership[j]))
            except Exception:
                prog_gap = 0.0
            sub_rows.append(
                {
                    "root_pos": int(k),
                    "root_index": int(root),
                    "source": int(i),
                    "target": int(j),
                    "source_name": str(adata.obs_names[i]),
                    "target_name": str(adata.obs_names[j]),
                    "cmi_raw": float(cmi_raw),
                    "cmi_env": float(cmi_env),
                    "cmi_raw_corr": float(corr_raw),
                    "cmi_env_corr": float(corr_env),
                    # Backward-compatible aliases used by earlier v5 diagnostics.
                    "cmi_e_raw": float(cmi_env),
                    "cmi_e_corr": float(corr_env),
                    "cmi_env_drop": float(env_drop),
                    "cross_root_edge": cross_root,
                    "root_membership_gap": float(prog_gap),
                    "env_source": env_source,
                    "feature_source": feature_source,
                    "n_env_bins_actual": int(env_info.get("n_env_bins_actual", 0)),
                }
            )

        if not sub_rows:
            continue

        raw_vals = np.asarray([r["cmi_raw"] for r in sub_rows], dtype=float)
        env_vals = np.asarray([r["cmi_env"] for r in sub_rows], dtype=float)
        raw_support = _normalise(raw_vals)
        env_support = _normalise(env_vals)

        for r, sr, se in zip(sub_rows, raw_support, env_support):
            drop = float(r["cmi_env_drop"])
            trust = float(se) * (1.0 - drop)
            conflict = float(se) * drop
            if bool(r["cross_root_edge"]) and conflict > 0.25:
                label = "cross_root_environment_conflict"
            elif trust > 0.50 and drop < 0.35:
                label = "environment_stable_support"
            elif drop >= 0.50:
                label = "environment_confounded"
            else:
                label = "weak_or_ambiguous"
            r["cmi_raw_support"] = float(sr)
            r["cmi_env_support"] = float(se)
            r["cmi_e_support"] = float(se)
            r["cmi_env_trust"] = trust
            r["cmi_env_conflict"] = conflict
            r["cmi_e_edge_label"] = label
            rows.append(r)

    out = pd.DataFrame(rows)
    if out.empty:
        return out
    return out

def _natural_time(values: Iterable[object]) -> np.ndarray:
    series = pd.Series(values)
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.notna().all():
        return _normalise(numeric.to_numpy(dtype=float))
    order = sorted(series.astype(str).unique(), key=lambda x: (len(x), x))
    lookup = {value: pos for pos, value in enumerate(order)}
    return _normalise(series.astype(str).map(lookup).to_numpy(dtype=float))


def _truth_vector(path: Optional[Path], adata) -> Optional[np.ndarray]:
    if path is None:
        return None
    table = pd.read_csv(path)
    id_col = next((c for c in ("node_name", "cell_id", "obs_name", "id") if c in table), None)
    value_col = next(
        (c for c in ("pseudotime", "true_pseudotime", "latent_time", "time") if c in table),
        None,
    )
    if value_col is None:
        raise ValueError(f"{path}: no pseudotime column found")
    if id_col is None:
        if len(table) != adata.n_obs:
            raise ValueError(f"{path}: row count does not match adata")
        return _normalise(pd.to_numeric(table[value_col], errors="coerce").to_numpy())
    mapped = table.set_index(table[id_col].astype(str))[value_col]
    return _normalise(pd.to_numeric(mapped.reindex(adata.obs_names.astype(str)), errors="coerce").to_numpy())


def _graph_distance_matrix(edges_df: pd.DataFrame, roots: list[int], n_nodes: int, eps: float) -> np.ndarray:
    rows, cols, vals = [], [], []
    for row in edges_df.itertuples(index=False):
        i, j = int(row.source), int(row.target)
        d = max(float(getattr(row, "d_global", 1.0)), eps)
        rows.extend((i, j))
        cols.extend((j, i))
        vals.extend((d, d))
    graph = csr_matrix((vals, (rows, cols)), shape=(n_nodes, n_nodes))
    distances = np.asarray(shortest_path(graph, directed=False, indices=roots)).T
    return np.column_stack([_normalise(distances[:, k]) for k in range(len(roots))])


def _proxy_smoothness(values: np.ndarray, edges_df: pd.DataFrame, membership: np.ndarray) -> float:
    deltas = []
    for row in edges_df.itertuples(index=False):
        i, j = int(row.source), int(row.target)
        if max(membership[i], membership[j]) < 0.05:
            continue
        deltas.append(abs(float(values[i]) - float(values[j])))
    return 1.0 - float(np.mean(deltas)) if deltas else -math.inf


def compute_progression_scores(
    adata,
    A: np.ndarray,
    roots: list[int],
    emb: np.ndarray,
    edges_df: pd.DataFrame,
    cfg: ProgressionConfig,
    truth_pseudotime: Optional[np.ndarray] = None,
    time_key: Optional[str] = None,
    mode: str = "auto",
    allow_oracle_construction: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[int, np.ndarray], dict[int, str]]:
    """Generate progression proxies and select one per root.

    Truth pseudotime is never allowed to influence construction unless
    allow_oracle_construction=True and mode requests truth explicitly.  When truth
    is supplied but not allowed, it is used only for diagnostic columns in the
    source summary.
    """
    n, k_count = A.shape
    graph_distance = _graph_distance_matrix(edges_df, roots, n, cfg.eps)
    time_values = _natural_time(adata.obs[time_key]) if time_key and time_key in adata.obs else None
    primary = np.argmax(A, axis=1)
    candidate_rows: list[dict[str, object]] = []
    selected: dict[int, np.ndarray] = {}
    selected_sources: dict[int, str] = {}
    summaries: list[dict[str, object]] = []

    for k, root in enumerate(roots):
        signature = legacy.root_signature_compatibility(emb, A[:, k], cfg)
        candidates: dict[str, np.ndarray] = {
            "membership_distance": _normalise(1.0 - A[:, k]),
            "root_signature_proxy_forward": _normalise(1.0 - signature),
            "root_signature_proxy_reverse": _normalise(signature),
            "graph_distance": graph_distance[:, k],
        }
        if time_values is not None:
            candidates["timepoint_proxy"] = time_values
        if truth_pseudotime is not None and allow_oracle_construction:
            candidates["truth_pseudotime_oracle"] = _normalise(truth_pseudotime)

        requested = mode
        aliases = {
            "truth": "truth_pseudotime_oracle",
            "timepoint": "timepoint_proxy",
            "membership": "membership_distance",
            "root_signature": "root_signature_proxy_forward",
        }
        requested = aliases.get(requested, requested)
        if requested == "auto":
            if truth_pseudotime is not None and allow_oracle_construction:
                choice = "truth_pseudotime_oracle"
            elif time_values is not None:
                choice = "timepoint_proxy"
            else:
                internal = {
                    name: _proxy_smoothness(values, edges_df, A[:, k])
                    + 0.15 * float(np.corrcoef(values, graph_distance[:, k])[0, 1])
                    for name, values in candidates.items()
                }
                choice = max(internal, key=lambda name: np.nan_to_num(internal[name], nan=-math.inf))
        elif requested in candidates:
            choice = requested
        elif requested == "truth_pseudotime_oracle" and truth_pseudotime is not None and not allow_oracle_construction:
            warnings.warn("truth pseudotime was supplied but oracle construction is disabled; using graph_distance")
            choice = "graph_distance"
        else:
            warnings.warn(f"progression source {mode!r} unavailable; using graph_distance")
            choice = "graph_distance"

        selected[k] = candidates[choice]
        selected_sources[k] = choice
        for source, values in candidates.items():
            smoothness = _proxy_smoothness(values, edges_df, A[:, k])
            summaries.append(
                {
                    "root_pos": k,
                    "root_id": str(adata.obs_names[root]),
                    "progression_source": source,
                    "selected": source == choice,
                    "internal_smoothness": smoothness,
                    "truth_spearman_diagnostic": (
                        float(spearmanr(values, truth_pseudotime, nan_policy="omit").statistic)
                        if truth_pseudotime is not None
                        else np.nan
                    ),
                }
            )
        ranks = pd.Series(selected[k]).rank(method="average", pct=True).to_numpy()
        for i in range(n):
            candidate_rows.append(
                {
                    "node_id": i,
                    "node_name": str(adata.obs_names[i]),
                    "root_pos": k,
                    "root_id": str(adata.obs_names[root]),
                    "g_ik": float(selected[k][i]),
                    "progression_source": choice,
                    "progression_rank": float(ranks[i]),
                    "A_ik": float(A[i, k]),
                    "primary_root": int(primary[i]),
                    "timepoint": str(adata.obs.iloc[i][time_key]) if time_values is not None else "",
                }
            )
    return pd.DataFrame(candidate_rows), pd.DataFrame(summaries), selected, selected_sources


def _basin_nodes(A: np.ndarray, root_pos: int, root_idx: int, cfg: ProgressionConfig) -> np.ndarray:
    primary = np.argmax(A, axis=1)
    basin = set(map(int, np.flatnonzero((A[:, root_pos] > cfg.theta_A) | (primary == root_pos))))
    basin.add(int(root_idx))
    return np.asarray(sorted(basin), dtype=int)


def _progression_threshold(
    edges_df: pd.DataFrame, basin: set[int], progression: np.ndarray, configured: Optional[float]
) -> float:
    if configured is not None:
        return float(configured)
    delta = [
        abs(float(progression[int(r.source)]) - float(progression[int(r.target)]))
        for r in edges_df.itertuples(index=False)
        if int(r.source) in basin and int(r.target) in basin
    ]
    return float(np.quantile(delta, 0.75)) if delta else 1.0


def compute_direction_penalty_for_edge(
    i: int,
    j: int,
    root_pos: int,
    progression_scores: dict[int, np.ndarray],
    A: np.ndarray,
    cfg: ProgressionConfig,
    theta_progression_jump: float,
) -> dict[str, float]:
    if root_pos not in progression_scores:
        return {"jump": 0.0, "smooth": 0.0, "membership": 0.0, "total": 0.0}
    delta_g = abs(float(progression_scores[root_pos][i]) - float(progression_scores[root_pos][j]))
    delta_a = abs(float(A[i, root_pos]) - float(A[j, root_pos]))
    jump = max(0.0, delta_g - theta_progression_jump)
    membership = max(0.0, delta_a - cfg.theta_membership_jump)
    total = cfg.w_jump * jump + cfg.w_smooth * delta_g + cfg.w_membership * membership
    return {"jump": jump, "smooth": delta_g, "membership": membership, "total": total}


def _edge_key(i: int, j: int) -> tuple[int, int]:
    return tuple(sorted((int(i), int(j))))


def compute_multiple_pseudotimes(
    tree: nx.Graph,
    root_idx: int,
    root_pos: int,
    A: np.ndarray,
    progression_scores: dict[int, np.ndarray],
    cfg: ProgressionConfig,
    tree_label: str,
    truth_pseudotime: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    distance = nx.single_source_dijkstra_path_length(tree, root_idx, weight="weight") if root_idx in tree else {}
    nodes = sorted(tree.nodes())
    raw = np.asarray([distance.get(i, np.nan) for i in nodes], dtype=float)
    norm_tree = _normalise(raw)
    membership = _normalise(1.0 - A[nodes, root_pos])
    progression = _normalise(progression_scores.get(root_pos, membership)[nodes])
    hybrid = cfg.hybrid_alpha * norm_tree + (1.0 - cfg.hybrid_alpha) * progression
    methods = {
        "tree_distance": norm_tree,
        "membership": membership,
        "progression": progression,
        "hybrid": hybrid,
    }
    method = cfg.selected_pseudotime_method
    if method == "auto":
        if truth_pseudotime is not None:
            method = max(
                methods,
                key=lambda name: np.nan_to_num(
                    spearmanr(methods[name], truth_pseudotime[nodes], nan_policy="omit").statistic,
                    nan=-math.inf,
                ),
            )
        else:
            method = "hybrid"
    selected = methods.get(method, hybrid)
    return pd.DataFrame(
        {
            "root_pos": root_pos,
            "node_id": nodes,
            "tree_label": tree_label,
            "tree_distance_pseudotime": raw,
            "normalized_tree_distance": norm_tree,
            "membership_pseudotime": membership,
            "progression_score_pseudotime": progression,
            "hybrid_pseudotime": hybrid,
            "selected_pseudotime": selected,
            "selected_pseudotime_method": method,
        }
    )


def build_one_tree(
    adata,
    edges_df: pd.DataFrame,
    A: np.ndarray,
    root_idx: int,
    root_pos: int,
    emb: np.ndarray,
    domains,
    cfg: ProgressionConfig,
    nmf_edge_lookup: Optional[dict[tuple[int, int, int], float]] = None,
    progression_scores: Optional[dict[int, np.ndarray]] = None,
    progression_sources: Optional[dict[int, str]] = None,
    interaction_modifiers: Optional[pd.DataFrame] = None,
    cost_mode: str = "base",
    tree_label: str = "base",
    reference_edges: Optional[set[tuple[int, int]]] = None,
    interaction_scale: float = 1.0,
    truth_pseudotime: Optional[np.ndarray] = None,
    cmi_e_support: Optional[pd.DataFrame] = None,
) -> tuple[pd.DataFrame, dict[str, object], nx.Graph, pd.DataFrame]:
    progression_scores = progression_scores or {}
    progression_sources = progression_sources or {}
    basin_arr = _basin_nodes(A, root_pos, root_idx, cfg)
    basin = set(map(int, basin_arr))
    membership = A[:, root_pos]
    signature = legacy.root_signature_compatibility(emb, membership, cfg)
    theta = _progression_threshold(
        edges_df, basin, progression_scores.get(root_pos, np.zeros(A.shape[0])), cfg.theta_progression_jump
    )
    modifier_lookup: dict[tuple[int, int], object] = {}
    if interaction_modifiers is not None and not interaction_modifiers.empty:
        for row in interaction_modifiers.loc[interaction_modifiers["root_pos"] == root_pos].itertuples(index=False):
            modifier_lookup[_edge_key(row.source, row.target)] = row

    cmi_lookup: dict[tuple[int, int], object] = {}
    if cmi_e_support is not None and not cmi_e_support.empty and bool(getattr(cfg, "enable_cmi_e", True)):
        for row in cmi_e_support.loc[cmi_e_support["root_pos"].astype(int) == int(root_pos)].itertuples(index=False):
            cmi_lookup[_edge_key(row.source, row.target)] = row

    graph = nx.Graph()
    graph.add_nodes_from(basin_arr.tolist())
    for row in edges_df.itertuples(index=False):
        i, j = int(row.source), int(row.target)
        if i not in basin or j not in basin:
            continue
        if nmf_edge_lookup and (root_pos, i, j) in nmf_edge_lookup:
            rootprog = float(nmf_edge_lookup[(root_pos, i, j)])
            rootprog_source = "root_specific_NMF"
        else:
            rootprog = math.sqrt(max(signature[i], cfg.eps) * max(signature[j], cfg.eps))
            rootprog_source = "embedding_signature_fallback"
        domain_penalty = float(domains is not None and domains[i] != domains[j])
        cost_base = (
            float(row.d_global)
            - cfg.lambda_A * math.log(float(membership[i] * membership[j]) + cfg.eps)
            - cfg.lambda_P * math.log(rootprog + cfg.eps)
            + cfg.lambda_D * domain_penalty
        )
        penalty = compute_direction_penalty_for_edge(
            i, j, root_pos, progression_scores, A, cfg, theta
        )
        progression_penalty = (
            cfg.lambda_prog * penalty["total"]
            if cost_mode in {"progression", "interaction_v2", "oracle_direction"}
            and cfg.enable_progression_aware_tree
            else 0.0
        )

        p = h = f = m = b = 0.0
        direction_guard = stability = 0.0
        modifier_reason = "none"
        modifier = modifier_lookup.get(_edge_key(i, j))
        if cost_mode == "interaction_v2" and modifier is not None:
            p = float(getattr(modifier, "P_ij_v2", 0.0))
            h = float(getattr(modifier, "H_ij_v2", 0.0))
            f = float(getattr(modifier, "conflict_edge_score", 0.0))
            m = float(getattr(modifier, "merge_edge_score", 0.0))
            b = float(getattr(modifier, "collision_edge_score", 0.0))
            high_conf = (
                p >= cfg.theta_promotion_high
                or h >= cfg.theta_inhibition_high
                or f >= cfg.theta_conflict_high
                or m >= cfg.theta_merge_high
            )
            if cfg.interaction_refinement_mode == "aggressive":
                high_conf = True
            if not high_conf:
                p = h = f = m = b = 0.0
                modifier_reason = "low_confidence_no_change"
            else:
                modifier_reason = str(getattr(modifier, "modifier_reason", "high_confidence"))
                direction_guard = cfg.lambda_dir_guard * max(0.0, penalty["smooth"] - theta)
                if reference_edges is not None:
                    stability = -0.25 * cfg.lambda_stability if _edge_key(i, j) in reference_edges else cfg.lambda_stability

        modifier_total = interaction_scale * (
            cfg.lambda_inh * h
            - cfg.lambda_prom * p
            + cfg.lambda_conflict * f
            - cfg.lambda_merge * m
            + cfg.lambda_boundary * b
        )
        cmi_row = cmi_lookup.get(_edge_key(i, j))
        cmi_e_support_val = float(getattr(cmi_row, "cmi_e_support", 0.0)) if cmi_row is not None else 0.0
        cmi_e_raw_val = float(getattr(cmi_row, "cmi_e_raw", 0.0)) if cmi_row is not None else 0.0
        cmi_e_corr_val = float(getattr(cmi_row, "cmi_e_corr", 0.0)) if cmi_row is not None else 0.0
        cmi_raw_val = float(getattr(cmi_row, "cmi_raw", cmi_e_raw_val)) if cmi_row is not None else 0.0
        cmi_env_val = float(getattr(cmi_row, "cmi_env", cmi_e_raw_val)) if cmi_row is not None else 0.0
        cmi_env_drop_val = float(getattr(cmi_row, "cmi_env_drop", 0.0)) if cmi_row is not None else 0.0
        cmi_env_trust_val = float(getattr(cmi_row, "cmi_env_trust", cmi_e_support_val)) if cmi_row is not None else 0.0
        cmi_env_conflict_val = float(getattr(cmi_row, "cmi_env_conflict", 0.0)) if cmi_row is not None else 0.0
        cmi_edge_label = str(getattr(cmi_row, "cmi_e_edge_label", "none")) if cmi_row is not None else "none"
        cmi_e_penalty = 0.0
        if bool(getattr(cfg, "enable_cmi_e", True)) and cost_mode in {"progression", "interaction_v2", "oracle_direction"}:
            # v6: CMI-E is a confounding gate. Penalise environment-driven drops
            # more than we reward high env-stable support. This avoids the v5
            # failure mode where high CMI-E blindly attracted cross-root edges.
            cmi_e_penalty = (
                float(getattr(cfg, "lambda_cmi_e_drop", 0.08)) * cmi_env_drop_val
                - float(getattr(cfg, "lambda_cmi_e_trust", 0.02)) * cmi_env_trust_val
            )
        cost_final = max(
            cfg.min_edge_cost,
            cost_base + progression_penalty + cmi_e_penalty + modifier_total + direction_guard + stability,
        )
        graph.add_edge(
            i,
            j,
            weight=cost_final,
            cost_base=cost_base,
            progression_penalty=progression_penalty,
            cmi_e_penalty=cmi_e_penalty,
            cmi_e_support=cmi_e_support_val,
            cmi_e_raw=cmi_e_raw_val,
            cmi_e_corr=cmi_e_corr_val,
            cmi_raw=cmi_raw_val,
            cmi_env=cmi_env_val,
            cmi_env_drop=cmi_env_drop_val,
            cmi_env_trust=cmi_env_trust_val,
            cmi_env_conflict=cmi_env_conflict_val,
            cmi_e_edge_label=cmi_edge_label,
            interaction_inhibition=h,
            interaction_promotion=p,
            interaction_conflict=f,
            interaction_merge=m,
            interaction_boundary=b,
            direction_guard_penalty=direction_guard,
            stability_penalty=stability,
            S_global=float(row.S_global),
            S_rootprog=rootprog,
            rootprog_source=rootprog_source,
            modifier_reason=modifier_reason,
        )

    tree = nx.Graph()
    for component in nx.connected_components(graph):
        subgraph = graph.subgraph(component).copy()
        tree = nx.compose(
            tree,
            nx.minimum_spanning_tree(subgraph, weight="weight")
            if subgraph.number_of_edges()
            else subgraph,
        )
    pseudotime = compute_multiple_pseudotimes(
        tree, root_idx, root_pos, A, progression_scores, cfg, tree_label, truth_pseudotime
    )
    pt = pseudotime.set_index("node_id")["selected_pseudotime"].to_dict()
    rows = []
    for u, v, data in tree.edges(data=True):
        if pt.get(u, math.inf) <= pt.get(v, math.inf):
            source, target = u, v
        else:
            source, target = v, u
        rows.append(
            {
                "root_id": str(adata.obs_names[root_idx]),
                "root_pos": root_pos,
                "root_index": int(root_idx),
                "source": int(source),
                "target": int(target),
                "source_name": str(adata.obs_names[source]),
                "target_name": str(adata.obs_names[target]),
                "cost_base": float(data["cost_base"]),
                "base_cost": float(data["cost_base"]),
                "progression_penalty": float(data["progression_penalty"]),
                "cmi_e_penalty": float(data.get("cmi_e_penalty", 0.0)),
                "cmi_e_support": float(data.get("cmi_e_support", 0.0)),
                "cmi_e_raw": float(data.get("cmi_e_raw", 0.0)),
                "cmi_e_corr": float(data.get("cmi_e_corr", 0.0)),
                "cmi_raw": float(data.get("cmi_raw", data.get("cmi_e_raw", 0.0))),
                "cmi_env": float(data.get("cmi_env", data.get("cmi_e_raw", 0.0))),
                "cmi_env_drop": float(data.get("cmi_env_drop", 0.0)),
                "cmi_env_trust": float(data.get("cmi_env_trust", data.get("cmi_e_support", 0.0))),
                "cmi_env_conflict": float(data.get("cmi_env_conflict", 0.0)),
                "cmi_e_edge_label": str(data.get("cmi_e_edge_label", "none")),
                "interaction_inhibition": float(data["interaction_inhibition"]),
                "interaction_promotion": float(data["interaction_promotion"]),
                "interaction_conflict": float(data["interaction_conflict"]),
                "interaction_merge": float(data["interaction_merge"]),
                "interaction_boundary": float(data["interaction_boundary"]),
                "direction_guard_penalty": float(data["direction_guard_penalty"]),
                "stability_penalty": float(data["stability_penalty"]),
                "cost_final": float(data["weight"]),
                "edge_cost": float(data["weight"]),
                "modifier_total": float(data["weight"] - data["cost_base"] - data["progression_penalty"] - data.get("cmi_e_penalty", 0.0)),
                "S_global": float(data["S_global"]),
                "S_rootprog": float(data["S_rootprog"]),
                "rootprog_source": str(data["rootprog_source"]),
                "A_source_root": float(membership[source]),
                "A_target_root": float(membership[target]),
                "pseudotime_source": float(pt.get(source, np.nan)),
                "pseudotime_target": float(pt.get(target, np.nan)),
                "direction": "selected_progression_outward",
                "cost_mode": cost_mode,
                "tree_label": tree_label,
                "progression_source": progression_sources.get(root_pos, "missing"),
                "modifier_reason": str(data["modifier_reason"]),
            }
        )
    summary = {
        "root_id": str(adata.obs_names[root_idx]),
        "root_pos": root_pos,
        "root_index": int(root_idx),
        "basin_size": len(basin),
        "tree_nodes": tree.number_of_nodes(),
        "tree_edges": tree.number_of_edges(),
        "n_components": nx.number_connected_components(tree) if tree.number_of_nodes() else 0,
        "tree_label": tree_label,
        "cost_mode": cost_mode,
        "progression_source": progression_sources.get(root_pos, "missing"),
        "theta_progression_jump_used": theta,
        "direction_method": "selected_progression_outward",
    }
    return pd.DataFrame(rows), summary, tree, pseudotime


def _metadata_column(adata, names: tuple[str, ...]) -> Optional[str]:
    lower = {str(col).lower(): str(col) for col in adata.obs.columns}
    return next((lower[name] for name in names if name in lower), None)


def compute_interaction_scores_v2(
    adata,
    A: np.ndarray,
    roots: list[int],
    progression_scores: dict[int, np.ndarray],
    progression_trees: dict[int, nx.Graph],
    cfg: ProgressionConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, np.ndarray]]:
    """Compute auditable node-level v2 interaction scores and collision decisions."""
    n, k_count = A.shape
    cell_key = _metadata_column(adata, ("cell_type", "celltype", "annotation"))
    domain_key = _metadata_column(adata, ("domain", "region", "spatial_domain"))
    sample_key = _metadata_column(adata, ("sample", "slice", "sample_id"))
    P = np.zeros((n, k_count))
    H = np.zeros((n, k_count))
    F = np.zeros((n, k_count))
    M = np.zeros((n, k_count))
    B = np.zeros((n, k_count))
    rows, decisions = [], []

    for i in range(n):
        for k in range(k_count):
            for ell in range(k + 1, k_count):
                ak, al = float(A[i, k]), float(A[i, ell])
                coll_v1 = min(ak, al) * (1.0 - abs(ak - al))
                prog_consistency = 1.0 - abs(
                    float(progression_scores[k][i]) - float(progression_scores[ell][i])
                )
                prog_consistency = float(np.clip(prog_consistency, 0.0, 1.0))
                state_compat = 1.0 - abs(ak - al)
                spatial_compat = 1.0
                cell_compat = 1.0 if cell_key is None else 0.85
                domain_compat = 1.0 if domain_key is None else 0.85
                promotion_v1 = ak * al * state_compat
                promotion_v2 = promotion_v1 * prog_consistency * spatial_compat * cell_compat
                exclusivity = abs(ak - al)
                inhibition_v1 = max(al * (1.0 - ak), ak * (1.0 - al)) * exclusivity
                inhibition_v2 = inhibition_v1 * (1.0 - prog_consistency) * (1.0 - cell_compat + 0.25)
                collision_v2 = coll_v1 * max(spatial_compat, state_compat)
                merge = collision_v2 * prog_consistency * cell_compat * domain_compat
                conflict = collision_v2 * max(1.0 - prog_consistency, exclusivity)
                if collision_v2 < cfg.theta_collision:
                    decision = "weak_shared"
                elif merge >= max(conflict, cfg.theta_merge_high):
                    decision = "convergence_merge"
                elif conflict >= max(merge, cfg.theta_conflict_high):
                    decision = "conflict_boundary"
                else:
                    decision = "shared_boundary"
                confidence = float(max(merge, conflict, collision_v2))
                reason = f"collision={collision_v2:.3f}; merge={merge:.3f}; conflict={conflict:.3f}"
                for root_pos in (k, ell):
                    P[i, root_pos] = max(P[i, root_pos], promotion_v2)
                    H[i, root_pos] = max(H[i, root_pos], inhibition_v2)
                    if decision == "convergence_merge":
                        M[i, root_pos] = max(M[i, root_pos], merge)
                    elif decision == "conflict_boundary":
                        F[i, root_pos] = max(F[i, root_pos], conflict)
                    else:
                        B[i, root_pos] = max(B[i, root_pos], collision_v2)
                common = {
                    "node_id": i,
                    "node_name": str(adata.obs_names[i]),
                    "tree_k": k,
                    "tree_l": ell,
                    "collision_score_v1": coll_v1,
                    "collision_score_v2": collision_v2,
                    "promotion_score_v1": promotion_v1,
                    "promotion_score_v2": promotion_v2,
                    "inhibition_score_v1": inhibition_v1,
                    "inhibition_score_v2": inhibition_v2,
                    "merge_score": merge,
                    "conflict_score": conflict,
                    "progression_consistency": prog_consistency,
                    "spatial_compatibility": spatial_compat,
                    "celltype_compatibility": cell_compat,
                    "domain_compatibility": domain_compat,
                    "sample": str(adata.obs.iloc[i][sample_key]) if sample_key else "",
                    "cell_type": str(adata.obs.iloc[i][cell_key]) if cell_key else "",
                }
                rows.append(common)
                decisions.append(
                    {
                        **common,
                        "collision_decision": decision,
                        "collision_decision_confidence": confidence,
                        "reason": reason,
                    }
                )
    return pd.DataFrame(rows), pd.DataFrame(decisions), {"P": P, "H": H, "F": F, "M": M, "B": B}


def build_interaction_edge_modifiers_v2(
    adata,
    edges_df: pd.DataFrame,
    A: np.ndarray,
    progression_scores: dict[int, np.ndarray],
    node_modifiers: dict[str, np.ndarray],
    domains,
    cfg: ProgressionConfig,
    sample_key: Optional[str] = None,
) -> pd.DataFrame:
    coords = legacy.get_spatial_coords(adata)
    samples = legacy.get_sample_labels(adata, sample_key)
    spatial_lengths = np.asarray(
        [np.linalg.norm(coords[int(r.source)] - coords[int(r.target)]) for r in edges_df.itertuples(index=False)]
    )
    length_scale = max(float(np.median(spatial_lengths[spatial_lengths > 0])) if np.any(spatial_lengths > 0) else 1.0, cfg.eps)
    rows = []
    for edge_pos, row in enumerate(edges_df.itertuples(index=False)):
        i, j = int(row.source), int(row.target)
        for k in range(A.shape[1]):
            dg = abs(float(progression_scores[k][i]) - float(progression_scores[k][j]))
            da = abs(float(A[i, k]) - float(A[j, k]))
            e_prog = math.exp(-dg / 0.20)
            e_membership = math.exp(-da)
            p_v1 = 0.5 * (node_modifiers["P"][i, k] + node_modifiers["P"][j, k])
            h_v1 = 0.5 * (node_modifiers["H"][i, k] + node_modifiers["H"][j, k])
            collision = 0.5 * (node_modifiers["B"][i, k] + node_modifiers["B"][j, k])
            merge = 0.5 * (node_modifiers["M"][i, k] + node_modifiers["M"][j, k])
            conflict = 0.5 * (node_modifiers["F"][i, k] + node_modifiers["F"][j, k])
            cross_slice = bool(samples is not None and samples[i] != samples[j])
            cross_domain = bool(domains is not None and domains[i] != domains[j])
            p_v2 = p_v1 * e_prog * e_membership
            h_v2 = h_v1 + max(0.0, dg - 0.25) + max(0.0, da - cfg.theta_membership_jump)
            h_v2 += 0.10 * float(cross_slice or cross_domain)
            evidence = {
                "promotion": p_v2,
                "inhibition": h_v2,
                "conflict": conflict,
                "merge": merge,
            }
            dominant = max(evidence, key=evidence.get)
            rows.append(
                {
                    "root_pos": k,
                    "source": i,
                    "target": j,
                    "source_name": str(adata.obs_names[i]),
                    "target_name": str(adata.obs_names[j]),
                    "P_ij_v1": p_v1,
                    "P_ij_v2": p_v2,
                    "H_ij_v1": h_v1,
                    "H_ij_v2": h_v2,
                    "collision_edge_score": collision,
                    "merge_edge_score": merge,
                    "conflict_edge_score": conflict,
                    "edge_progression_smoothness": e_prog,
                    "edge_membership_continuity": e_membership,
                    "edge_spatial_length": float(spatial_lengths[edge_pos] / length_scale),
                    "cross_slice": cross_slice,
                    "cross_domain": cross_domain,
                    "modifier_reason": dominant if evidence[dominant] > cfg.eps else "none",
                }
            )
    return pd.DataFrame(rows)


def _branch_table(
    adata,
    trees: dict[int, nx.Graph],
    pseudotimes: pd.DataFrame,
    edge_modifiers: pd.DataFrame,
) -> pd.DataFrame:
    rows = []
    for root_pos, tree in trees.items():
        root_pt = pseudotimes.loc[pseudotimes["root_pos"] == root_pos].set_index("node_id")
        leaves = [node for node, degree in tree.degree() if degree == 1]
        root_candidates = root_pt.sort_values("selected_pseudotime").index.tolist()
        if not root_candidates:
            continue
        root = int(root_candidates[0])
        for branch_id, leaf in enumerate(leaves):
            try:
                nodes = nx.shortest_path(tree, root, leaf)
            except nx.NetworkXNoPath:
                continue
            keys = {_edge_key(a, b) for a, b in zip(nodes[:-1], nodes[1:])}
            edge_rows = edge_modifiers.loc[
                (edge_modifiers["root_pos"] == root_pos)
                & edge_modifiers.apply(lambda r: _edge_key(r.source, r.target) in keys, axis=1)
            ]
            mean_p = float(edge_rows["P_ij_v2"].mean()) if not edge_rows.empty else 0.0
            mean_h = float(edge_rows["H_ij_v2"].mean()) if not edge_rows.empty else 0.0
            mean_c = float(edge_rows["collision_edge_score"].mean()) if not edge_rows.empty else 0.0
            mean_s = float(edge_rows["edge_progression_smoothness"].mean()) if not edge_rows.empty else 1.0
            mean_a = float(edge_rows["edge_membership_continuity"].mean()) if not edge_rows.empty else 1.0
            if mean_p > mean_h and mean_s > 0.75:
                action = "preserve_or_strengthen"
            elif mean_h > mean_p and mean_a < 0.75:
                action = "penalize_or_reroute"
            elif mean_c > 0.20:
                action = "inspect_shared_branch"
            else:
                action = "no_change"
            pt_values = root_pt.reindex(nodes)["selected_pseudotime"]
            rows.append(
                {
                    "root_pos": root_pos,
                    "branch_id": branch_id,
                    "n_nodes": len(nodes),
                    "n_edges": max(0, len(nodes) - 1),
                    "pseudotime_min": float(pt_values.min()),
                    "pseudotime_max": float(pt_values.max()),
                    "mean_promotion": mean_p,
                    "mean_inhibition": mean_h,
                    "mean_collision": mean_c,
                    "mean_progression_smoothness": mean_s,
                    "mean_membership_continuity": mean_a,
                    "dominant_cell_type": "",
                    "dominant_slice": "",
                    "suggested_action": action,
                }
            )
    return pd.DataFrame(rows)


def _tree_edge_set(table: pd.DataFrame, root_pos: int) -> set[tuple[int, int]]:
    subset = table.loc[table["root_pos"] == root_pos]
    return {_edge_key(r.source, r.target) for r in subset.itertuples(index=False)}


def _edge_change_fraction(before: set[tuple[int, int]], after: set[tuple[int, int]]) -> float:
    return (len(before - after) + len(after - before)) / max(2 * len(before), 1)


def apply_conservative_interaction_refinement(
    adata,
    edges_df: pd.DataFrame,
    A: np.ndarray,
    roots: list[int],
    emb: np.ndarray,
    domains,
    cfg: ProgressionConfig,
    progression_scores: dict[int, np.ndarray],
    progression_sources: dict[int, str],
    progression_edges: pd.DataFrame,
    edge_modifiers: pd.DataFrame,
    truth_pseudotime: Optional[np.ndarray],
    cmi_e_support: Optional[pd.DataFrame] = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[int, nx.Graph], pd.DataFrame, pd.DataFrame]:
    edge_tables, summaries, trees, pseudotimes, audits = [], [], {}, [], []
    for k, root in enumerate(roots):
        reference = _tree_edge_set(progression_edges, k)
        accepted = False
        best = None
        # Apply the complete evidence-supported interaction modifier.  Earlier
        # versions progressively shrank it until an edge-change quota was met.
        # That structural quota is intentionally removed.
        scales = [1.0]
        for attempt, scale in enumerate(scales):
            result = build_one_tree(
                adata,
                edges_df,
                A,
                root,
                k,
                emb,
                domains,
                cfg,
                progression_scores=progression_scores,
                progression_sources=progression_sources,
                interaction_modifiers=edge_modifiers,
                cost_mode="interaction_v2",
                tree_label="interaction_refined",
                reference_edges=reference,
                interaction_scale=scale,
                truth_pseudotime=truth_pseudotime,
                cmi_e_support=cmi_e_support,
            )
            current_edges = _tree_edge_set(result[0], k)
            fraction = _edge_change_fraction(reference, current_edges)
            best = (*result, fraction, scale, attempt)
            accepted = True
            break
        assert best is not None
        edge_table, summary, tree, pseudo, fraction, scale, attempt = best
        if not accepted:
            edge_table = progression_edges.loc[progression_edges["root_pos"] == k].copy()
            edge_table["tree_label"] = "interaction_refined"
            edge_table["cost_mode"] = "interaction_v2_fallback_progression"
            summary = {
                "root_id": str(adata.obs_names[root]),
                "root_pos": k,
                "root_index": int(root),
                "tree_nodes": int(len(set(edge_table["source"]) | set(edge_table["target"]))),
                "tree_edges": len(edge_table),
                "n_components": 1,
                "tree_label": "interaction_refined",
                "cost_mode": "interaction_v2_fallback_progression",
                "progression_source": progression_sources[k],
            }
            tree = nx.Graph()
            for row in edge_table.itertuples(index=False):
                tree.add_edge(int(row.source), int(row.target), weight=float(row.cost_final))
            pseudo = compute_multiple_pseudotimes(
                tree, root, k, A, progression_scores, cfg, "interaction_refined", truth_pseudotime
            )
            fraction = 0.0
        current = _tree_edge_set(edge_table, k)
        union = sorted(reference | current)
        modifier_lookup = {
            _edge_key(r.source, r.target): r
            for r in edge_modifiers.loc[edge_modifiers["root_pos"] == k].itertuples(index=False)
        }
        prog_lookup = {
            _edge_key(r.source, r.target): r
            for r in progression_edges.loc[progression_edges["root_pos"] == k].itertuples(index=False)
        }
        refined_lookup = {_edge_key(r.source, r.target): r for r in edge_table.itertuples(index=False)}
        for edge in union:
            if edge in reference and edge in current:
                action = "kept"
            elif edge in current:
                action = "added"
            else:
                action = "removed"
            mod = modifier_lookup.get(edge)
            evidence = {}
            if mod is not None:
                evidence = {
                    "promotion": float(mod.P_ij_v2),
                    "inhibition": float(mod.H_ij_v2),
                    "conflict": float(mod.conflict_edge_score),
                    "merge": float(mod.merge_edge_score),
                }
            modifier_type = max(evidence, key=evidence.get) if evidence else "none"
            modifier_score = evidence.get(modifier_type, 0.0)
            prog_row, ref_row = prog_lookup.get(edge), refined_lookup.get(edge)
            cost_prog = float(getattr(prog_row, "cost_final", np.nan))
            cost_ref = float(getattr(ref_row, "cost_final", np.nan))
            audits.append(
                {
                    "root_pos": k,
                    "edge_source": edge[0],
                    "edge_target": edge[1],
                    "action": action,
                    "modifier_type": modifier_type,
                    "modifier_score": modifier_score,
                    "cost_prog": cost_prog,
                    "cost_interaction_v2": cost_ref,
                    "delta_cost": cost_ref - cost_prog if np.isfinite(cost_prog) and np.isfinite(cost_ref) else np.nan,
                    "evidence_confidence": modifier_score,
                    "reason": f"scale={scale}; attempt={attempt}",
                    "accepted": accepted,
                }
            )
        summary["edge_change_fraction"] = fraction
        summary["interaction_scale"] = scale
        summary["conservative_refinement_accepted"] = accepted
        edge_tables.append(edge_table)
        summaries.append(summary)
        trees[k] = tree
        pseudotimes.append(pseudo)
    return (
        pd.concat(edge_tables, ignore_index=True),
        pd.DataFrame(summaries),
        trees,
        pd.concat(pseudotimes, ignore_index=True),
        pd.DataFrame(audits),
    )


def compute_tree_internal_qc(
    tree_edges: pd.DataFrame,
    A: np.ndarray,
    progression_scores: dict[int, np.ndarray],
    edges_df: pd.DataFrame,
    root_pos: int,
    root_idx: int,
    tree_label: str,
    reference_edges: Optional[set[tuple[int, int]]] = None,
) -> dict[str, object]:
    table = tree_edges.loc[tree_edges["root_pos"] == root_pos].copy()
    graph = nx.Graph()
    graph.add_nodes_from([root_idx])
    for row in table.itertuples(index=False):
        graph.add_edge(int(row.source), int(row.target))
    component = nx.node_connected_component(graph, root_idx) if root_idx in graph else set()
    dg = [
        abs(float(progression_scores[root_pos][int(r.source)]) - float(progression_scores[root_pos][int(r.target)]))
        for r in table.itertuples(index=False)
    ]
    da = [abs(float(A[int(r.source), root_pos]) - float(A[int(r.target), root_pos])) for r in table.itertuples(index=False)]
    current = _tree_edge_set(table, root_pos)
    reference_edges = reference_edges or current
    return {
        "root_pos": root_pos,
        "root_index": root_idx,
        "tree_label": tree_label,
        "n_nodes": graph.number_of_nodes(),
        "n_edges": graph.number_of_edges(),
        "n_components": nx.number_connected_components(graph) if graph.number_of_nodes() else 0,
        "root_component_size": len(component),
        "fraction_reachable_from_root": len(component) / max(graph.number_of_nodes(), 1),
        "mean_edge_cost": float(table["cost_final"].mean()) if not table.empty else np.nan,
        "mean_base_cost": float(table["cost_base"].mean()) if not table.empty else np.nan,
        "mean_membership_product": float(
            np.mean([A[int(r.source), root_pos] * A[int(r.target), root_pos] for r in table.itertuples(index=False)])
        ) if not table.empty else np.nan,
        "mean_abs_membership_delta": float(np.mean(da)) if da else np.nan,
        "mean_progression_delta": float(np.mean(dg)) if dg else np.nan,
        "mean_progression_smoothness": float(np.mean(np.exp(-np.asarray(dg) / 0.20))) if dg else np.nan,
        "mean_spatial_edge_length": np.nan,
        "mean_rootprog_score": float(table["S_rootprog"].mean()) if not table.empty else np.nan,
        "cross_slice_edges": 0,
        "cross_sample_edges": 0,
        "n_added_edges": len(current - reference_edges),
        "n_removed_edges": len(reference_edges - current),
        "n_kept_edges": len(current & reference_edges),
        "edge_change_fraction": _edge_change_fraction(reference_edges, current),
    }



# -----------------------------------------------------------------------------
# Backbone pruning / topology simplification
# -----------------------------------------------------------------------------


def _tree_from_edge_table(table: pd.DataFrame) -> nx.Graph:
    graph = nx.Graph()
    for row in table.itertuples(index=False):
        graph.add_edge(int(row.source), int(row.target), weight=float(getattr(row, "cost_final", getattr(row, "edge_cost", 1.0))))
    return graph


def _edge_lookup(table: pd.DataFrame) -> dict[tuple[int, int], object]:
    return {_edge_key(r.source, r.target): r for r in table.itertuples(index=False)}


def _leaf_anchor_path(graph: nx.Graph, root_idx: int, leaf: int) -> list[int]:
    """Return terminal path from a leaf to its nearest branchpoint or root."""
    if leaf not in graph or graph.degree(leaf) != 1:
        return []
    path = [int(leaf)]
    prev = None
    cur = int(leaf)
    while True:
        neigh = [int(n) for n in graph.neighbors(cur) if n != prev]
        if not neigh:
            break
        nxt = neigh[0]
        path.append(nxt)
        prev, cur = cur, nxt
        if cur == root_idx or graph.degree(cur) != 2:
            break
    return path


def _terminal_branch_score(
    path: list[int],
    edge_table: pd.DataFrame,
    A: np.ndarray,
    progression_scores: dict[int, np.ndarray],
    root_pos: int,
    pt: dict[int, float],
) -> float:
    if len(path) < 2:
        return -math.inf
    keys = {_edge_key(a, b) for a, b in zip(path[:-1], path[1:])}
    lookup = _edge_lookup(edge_table)
    rows = [lookup[k] for k in keys if k in lookup]
    span = abs(float(pt.get(path[0], 0.0)) - float(pt.get(path[-1], 0.0)))
    mean_a = float(np.mean([A[n, root_pos] for n in path if n < A.shape[0]])) if path else 0.0
    if root_pos in progression_scores:
        vals = progression_scores[root_pos]
        dg = [abs(float(vals[a]) - float(vals[b])) for a, b in zip(path[:-1], path[1:])]
        smooth = float(np.mean(np.exp(-np.asarray(dg) / 0.20))) if dg else 0.0
    else:
        smooth = 0.0
    rootprog = float(np.mean([getattr(r, "S_rootprog", 0.0) for r in rows])) if rows else 0.0
    return span + mean_a + smooth + rootprog


def extract_backbone_tree(
    tree: nx.Graph,
    root_idx: int,
    edge_table: pd.DataFrame,
    pseudotime_table: pd.DataFrame,
    A: np.ndarray,
    progression_scores: dict[int, np.ndarray],
    root_pos: int,
    cfg: ProgressionConfig,
    n_roots: int,
) -> tuple[pd.DataFrame, nx.Graph, dict[str, object]]:
    """Prune over-branched full MST into a trajectory backbone.

    The full tree is retained elsewhere as a support graph.  The returned edge
    table keeps original node IDs and edge-level cost fields, but only includes
    edges remaining in the root-connected backbone.
    """
    if not getattr(cfg, "enable_backbone_pruning", True) or tree.number_of_edges() == 0:
        table = edge_table.copy()
        table["tree_form"] = "full_no_pruning"
        return table, tree.copy(), {
            "pruned_twig_count": 0,
            "collapsed_degree2_count": 0,
            "target_max_leaves": 0,
        }
    g = tree.copy()
    if root_idx in g and not nx.is_connected(g):
        comp = nx.node_connected_component(g, root_idx)
        g = g.subgraph(comp).copy()
    pt = pseudotime_table.set_index("node_id")["selected_pseudotime"].to_dict() if not pseudotime_table.empty else {}
    pruned = 0
    changed = True
    while changed and g.number_of_nodes() > 1:
        changed = False
        for leaf in [n for n, d in list(g.degree()) if d == 1 and n != root_idx]:
            path = _leaf_anchor_path(g, root_idx, int(leaf))
            if len(path) < 2:
                continue
            span = abs(float(pt.get(path[0], 0.0)) - float(pt.get(path[-1], 0.0)))
            removable = path[:-1]
            if len(path) - 1 < cfg.min_branch_nodes or span < cfg.min_branch_pseudotime_span:
                g.remove_nodes_from(removable)
                pruned += 1
                changed = True
                break
    target = 0
    keys = {_edge_key(a, b) for a, b in g.edges()}
    table = edge_table.loc[edge_table.apply(lambda r: _edge_key(r.source, r.target) in keys, axis=1)].copy()
    table["tree_form"] = "backbone"
    deg2 = sum(1 for n, d in g.degree() if d == 2 and n != root_idx)
    n_leaves = sum(1 for n, d in g.degree() if d == 1 and n != root_idx)
    n_branch = sum(1 for n, d in g.degree() if d >= 3)
    stats = {
        "pruned_twig_count": pruned,
        "collapsed_degree2_count": deg2 if getattr(cfg, "collapse_degree2", True) else 0,
        "target_max_leaves": target,
        "n_leaves": n_leaves,
        "n_branchpoints": n_branch,
        "overbranching_ratio": np.nan,
    }
    return table, g, stats


def compute_topology_qc(
    table: pd.DataFrame,
    root_pos: int,
    root_idx: int,
    tree_label: str,
    full_or_backbone: str,
    backbone_stats: Optional[dict[str, object]] = None,
) -> dict[str, object]:
    graph = _tree_from_edge_table(table.loc[table["root_pos"] == root_pos] if "root_pos" in table else table)
    graph.add_node(root_idx)
    n_leaves = sum(1 for n, d in graph.degree() if d == 1 and n != root_idx)
    n_branch = sum(1 for _, d in graph.degree() if d >= 3)
    stats = backbone_stats or {}
    target = 0
    return {
        "tree_label": tree_label,
        "root_pos": root_pos,
        "full_or_backbone": full_or_backbone,
        "n_nodes": graph.number_of_nodes(),
        "n_edges": graph.number_of_edges(),
        "n_leaves": n_leaves,
        "n_branchpoints": n_branch,
        "leaf_to_root_distance_mean": np.nan,
        "terminal_twig_count": n_leaves,
        "pruned_twig_count": int(stats.get("pruned_twig_count", 0)),
        "collapsed_degree2_count": int(stats.get("collapsed_degree2_count", 0)),
        "target_max_leaves": target,
        "overbranching_ratio": np.nan,
    }


def _summary_from_edges(table: pd.DataFrame, roots: list[int], label: str, form: str) -> pd.DataFrame:
    rows = []
    for k, root in enumerate(roots):
        sub = table.loc[table["root_pos"] == k]
        nodes = set(sub["source"].astype(int)) | set(sub["target"].astype(int)) if not sub.empty else {root}
        g = _tree_from_edge_table(sub)
        g.add_node(root)
        rows.append({
            "root_pos": k,
            "root_index": root,
            "tree_nodes": len(nodes),
            "tree_edges": len(sub),
            "n_components": nx.number_connected_components(g) if g.number_of_nodes() else 0,
            "tree_label": label,
            "tree_form": form,
        })
    return pd.DataFrame(rows)


def build_backbone_tables_for_label(
    labels: dict[str, pd.DataFrame],
    tree_sets: dict[str, dict[int, nx.Graph]],
    pseudotime_table: pd.DataFrame,
    roots: list[int],
    A: np.ndarray,
    progression_scores: dict[int, np.ndarray],
    cfg: ProgressionConfig,
    label: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    parts, qc_rows = [], []
    for k, root in enumerate(roots):
        full_sub = labels[label].loc[labels[label]["root_pos"] == k].copy()
        pseudo_sub = pseudotime_table.loc[(pseudotime_table.root_pos == k) & (pseudotime_table.tree_label == label)]
        bb, bb_graph, stats = extract_backbone_tree(
            tree_sets[label][k], root, full_sub, pseudo_sub, A, progression_scores, k, cfg, len(roots)
        )
        bb["tree_label"] = label
        bb["tree_form"] = "backbone"
        parts.append(bb)
        qc_rows.append(compute_topology_qc(full_sub, k, root, label, "full"))
        qc_rows.append(compute_topology_qc(bb, k, root, label, "backbone", stats))
    backbone = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    summaries = _summary_from_edges(backbone, roots, label, "backbone")
    return backbone, summaries, pd.DataFrame(qc_rows)


def select_final_tree(
    dataset: str,
    roots: list[int],
    labels: dict[str, pd.DataFrame],
    qc_table: pd.DataFrame,
    cfg: ProgressionConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    final_tables, decisions, summaries = [], [], []
    for k, root in enumerate(roots):
        qc = {
            label: qc_table.loc[(qc_table.root_pos == k) & (qc_table.tree_label == label)].iloc[0]
            for label in ("base", "progression", "interaction_refined")
        }
        progression_ok = (
            qc["progression"].fraction_reachable_from_root >= qc["base"].fraction_reachable_from_root
            and qc["progression"].mean_progression_smoothness + 1e-9
            >= qc["base"].mean_progression_smoothness - 0.02
        )
        refined_ok = (
            qc["interaction_refined"].n_components <= qc["progression"].n_components
            and qc["interaction_refined"].fraction_reachable_from_root + 1e-9
            >= qc["progression"].fraction_reachable_from_root
            and qc["interaction_refined"].mean_progression_smoothness + 1e-9
            >= qc["progression"].mean_progression_smoothness - 0.01
            and qc["interaction_refined"].mean_abs_membership_delta
            <= qc["progression"].mean_abs_membership_delta + 0.01
            and qc["interaction_refined"].mean_rootprog_score + 1e-9
            >= qc["progression"].mean_rootprog_score - 0.02
        )
        if not cfg.enable_acceptance_rule:
            selected = "interaction_refined" if cfg.enable_interaction_v2 else "progression"
            reason = "acceptance_rule_disabled"
        elif progression_ok and refined_ok and cfg.enable_interaction_v2:
            selected, reason = "interaction_refined", "internal_qc_passed"
        elif progression_ok:
            selected, reason = "progression", "refined_rejected_by_internal_qc"
        else:
            selected, reason = "base", "progression_rejected_by_internal_qc"
        table = labels[selected].loc[labels[selected]["root_pos"] == k].copy()
        table["selected_from_tree_label"] = selected
        table["tree_label"] = "final_selected"
        final_tables.append(table)
        decisions.append(
            {
                "dataset": dataset,
                "root_pos": k,
                "selected_tree_label": selected,
                "accepted_progression": progression_ok,
                "accepted_refined": refined_ok,
                "fallback_to": selected if selected != "interaction_refined" else "",
                "reason": reason,
                "edge_change_fraction": qc["interaction_refined"].edge_change_fraction,
                "base_direction": np.nan,
                "progression_direction": np.nan,
                "refined_direction": np.nan,
                "base_pseudotime_sr": np.nan,
                "progression_pseudotime_sr": np.nan,
                "refined_pseudotime_sr": np.nan,
                "base_internal_qc": float(qc["base"].mean_progression_smoothness),
                "progression_internal_qc": float(qc["progression"].mean_progression_smoothness),
                "refined_internal_qc": float(qc["interaction_refined"].mean_progression_smoothness),
            }
        )
        summaries.append(
            {
                "root_pos": k,
                "root_index": root,
                "selected_tree_label": selected,
                "tree_nodes": int(qc[selected].n_nodes),
                "tree_edges": int(qc[selected].n_edges),
                "n_components": int(qc[selected].n_components),
                "selection_reason": reason,
            }
        )
    return pd.concat(final_tables, ignore_index=True), pd.DataFrame(summaries), pd.DataFrame(decisions)


# -----------------------------------------------------------------------------
# Formal method-level prediction export
# -----------------------------------------------------------------------------


def _root_oriented_children(graph: nx.Graph, root_idx: int) -> tuple[dict[int, list[int]], dict[int, Optional[int]], dict[int, int]]:
    """Orient an undirected root-specific backbone outward from the root."""
    children: dict[int, list[int]] = {}
    parent: dict[int, Optional[int]] = {}
    depth: dict[int, int] = {}
    if graph.number_of_nodes() == 0:
        return children, parent, depth
    if root_idx not in graph:
        # Fallback: choose the node with minimum graph eccentricity proxy.
        root_idx = sorted(graph.nodes())[0]
    component = nx.node_connected_component(graph, root_idx)
    sub = graph.subgraph(component).copy()
    parent[int(root_idx)] = None
    depth[int(root_idx)] = 0
    queue = [int(root_idx)]
    seen = {int(root_idx)}
    while queue:
        u = queue.pop(0)
        nbrs = sorted(int(v) for v in sub.neighbors(u) if int(v) not in seen)
        children[u] = nbrs
        for v in nbrs:
            seen.add(v)
            parent[v] = u
            depth[v] = depth[u] + 1
            queue.append(v)
    return children, parent, depth


def _collapse_backbone_to_segments_for_root(
    table: pd.DataFrame,
    root_idx: int,
    root_pos: int,
    adata,
    final_pseudo: pd.DataFrame,
    cfg: ProgressionConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[int, str]]:
    """Collapse a root-specific metacell backbone into branch/state segments.

    This is now part of the method output rather than an external adapter hack.
    The segment labels are stable, root-specific, and can be used directly as
    ``branch`` labels in a scorer JSON.
    """
    sub = table.loc[table["root_pos"] == root_pos].copy() if "root_pos" in table else table.copy()
    graph = _tree_from_edge_table(sub)
    graph.add_node(int(root_idx))
    if graph.number_of_edges() == 0:
        seg = f"root{root_pos}_seg0000"
        node_to_segment = {int(root_idx): seg}
        return (
            pd.DataFrame(
                [{
                    "root_pos": root_pos,
                    "segment_label": seg,
                    "parent_segment_label": "",
                    "start_node": int(root_idx),
                    "end_node": int(root_idx),
                    "n_nodes": 1,
                    "n_edges": 0,
                    "is_root_segment": True,
                    "is_leaf_segment": True,
                    "pseudotime_min": 0.0,
                    "pseudotime_max": 0.0,
                    "node_names": str(adata.obs_names[int(root_idx)]),
                }]
            ),
            pd.DataFrame(columns=["root_pos", "source_segment", "target_segment"]),
            node_to_segment,
        )
    children, parent, depth = _root_oriented_children(graph, int(root_idx))
    pt_lookup = {}
    if final_pseudo is not None and not final_pseudo.empty:
        pt_sub = final_pseudo.loc[final_pseudo["root_pos"] == root_pos]
        if "selected_pseudotime" in pt_sub:
            pt_lookup = pt_sub.set_index("node_id")["selected_pseudotime"].to_dict()
    branchpoints = {n for n, ch in children.items() if len(ch) >= 2}
    segment_rows = []
    segment_edges: set[tuple[str, str]] = set()
    node_to_segment: dict[int, str] = {}
    seg_count = 0

    def new_label() -> str:
        nonlocal seg_count
        label = f"root{root_pos}_seg{seg_count:04d}"
        seg_count += 1
        return label

    def split_segment_nodes(nodes: list[int]) -> list[list[int]]:
        """Split an overly long path segment by tree order when its pseudotime span is too large."""
        nodes = [int(n) for n in nodes]
        if not getattr(cfg, "enable_segment_split", True):
            return [nodes]
        min_nodes = max(2, int(getattr(cfg, "segment_split_min_nodes", 4)))
        span_cut = float(getattr(cfg, "segment_split_pseudotime_span", 0.25))
        vals = [float(pt_lookup.get(n, np.nan)) for n in nodes]
        finite = [v for v in vals if np.isfinite(v)]
        if len(nodes) < min_nodes or len(finite) < 2:
            return [nodes]
        span = float(np.nanmax(finite) - np.nanmin(finite))
        if not np.isfinite(span) or span <= span_cut:
            return [nodes]
        n_parts = int(math.ceil(span / max(span_cut, 1e-12)))
        n_parts = max(2, min(n_parts, len(nodes)))
        raw_chunks = [list(map(int, chunk)) for chunk in np.array_split(np.asarray(nodes, dtype=int), n_parts)]
        return [chunk for chunk in raw_chunks if chunk]

    def append_segment_row(label: str, parent_segment: str, nodes: list[int], is_root_segment: bool, is_leaf_segment: bool) -> None:
        vals = [float(pt_lookup.get(n, np.nan)) for n in nodes]
        finite_vals = [v for v in vals if np.isfinite(v)]
        start_node = int(nodes[0])
        end_node = int(nodes[-1])
        segment_rows.append(
            {
                "root_pos": root_pos,
                "root_index": int(root_idx),
                "root_id": str(adata.obs_names[int(root_idx)]),
                "segment_label": label,
                "parent_segment_label": parent_segment,
                "start_node": start_node,
                "start_node_name": str(adata.obs_names[start_node]),
                "end_node": end_node,
                "end_node_name": str(adata.obs_names[end_node]),
                "n_nodes": len(nodes),
                "n_edges": max(0, len(nodes) - 1),
                "is_root_segment": bool(is_root_segment),
                "is_leaf_segment": bool(is_leaf_segment),
                "pseudotime_min": float(np.nanmin(finite_vals)) if finite_vals else np.nan,
                "pseudotime_max": float(np.nanmax(finite_vals)) if finite_vals else np.nan,
                "node_ids": ";".join(map(str, nodes)),
                "node_names": ";".join(str(adata.obs_names[n]) for n in nodes),
                "segment_split_enabled": bool(getattr(cfg, "enable_segment_split", True)),
            }
        )

    def emit_segment_chain(nodes: list[int], parent_segment: str) -> str:
        """Create one or more ordered segment labels for a traced tree path."""
        chunks = split_segment_nodes(nodes)
        prev_parent = parent_segment
        last_label = ""
        for idx, chunk in enumerate(chunks):
            label = new_label()
            if prev_parent:
                segment_edges.add((prev_parent, label))
            for n in chunk:
                node_to_segment[int(n)] = label
            is_root_segment = int(chunk[0]) == int(root_idx)
            is_leaf_segment = (idx == len(chunks) - 1 and len(children.get(int(chunk[-1]), [])) == 0)
            append_segment_row(label, prev_parent, chunk, is_root_segment, is_leaf_segment)
            prev_parent = label
            last_label = label
        return last_label

    def trace_segment(start: int, parent_segment: str) -> None:
        nodes = [int(start)]
        cur = int(start)
        while True:
            ch = children.get(cur, [])
            if len(ch) == 0:
                break
            if cur != start and len(ch) >= 2:
                break
            if len(ch) >= 2:
                break
            nxt = int(ch[0])
            # Stop before entering a merge/reused node; root-oriented trees should not merge,
            # but this guard keeps the export stable for imperfect forests.
            if nxt in node_to_segment:
                break
            nodes.append(nxt)
            cur = nxt
        end = int(nodes[-1])
        last_label = emit_segment_chain(nodes, parent_segment)
        # Spawn child segments after a branchpoint or after the traced chain end.
        for c in children.get(end, []):
            if c not in node_to_segment:
                trace_segment(int(c), last_label)

    trace_segment(int(root_idx), "")
    # Any node still unassigned becomes a singleton attached by its parent segment if possible.
    for n in sorted(graph.nodes()):
        n = int(n)
        if n in node_to_segment:
            continue
        parent_node = parent.get(n)
        parent_segment = node_to_segment.get(parent_node, "") if parent_node is not None else ""
        label = new_label()
        node_to_segment[n] = label
        if parent_segment:
            segment_edges.add((parent_segment, label))
        val = float(pt_lookup.get(n, np.nan))
        segment_rows.append(
            {
                "root_pos": root_pos,
                "root_index": int(root_idx),
                "root_id": str(adata.obs_names[int(root_idx)]),
                "segment_label": label,
                "parent_segment_label": parent_segment,
                "start_node": n,
                "start_node_name": str(adata.obs_names[n]),
                "end_node": n,
                "end_node_name": str(adata.obs_names[n]),
                "n_nodes": 1,
                "n_edges": 0,
                "is_root_segment": n == int(root_idx),
                "is_leaf_segment": len(children.get(n, [])) == 0,
                "pseudotime_min": val,
                "pseudotime_max": val,
                "node_ids": str(n),
                "node_names": str(adata.obs_names[n]),
            }
        )
    edge_rows = [
        {"root_pos": root_pos, "source_segment": u, "target_segment": v}
        for u, v in sorted(segment_edges)
        if u != v
    ]
    return pd.DataFrame(segment_rows), pd.DataFrame(edge_rows), node_to_segment



def _root_specific_tree_distance(
    graph: nx.Graph,
    root_idx: int,
    nodes: list[int],
    fallback: np.ndarray,
) -> np.ndarray:
    """Root-anchored distance proxy for constrained pseudotime."""
    if root_idx in graph and graph.number_of_nodes() > 0:
        dist = nx.single_source_dijkstra_path_length(graph, int(root_idx), weight="weight")
    else:
        dist = {}
    vals = np.asarray([float(dist.get(int(n), np.nan)) for n in nodes], dtype=float)
    finite = np.isfinite(vals)
    if finite.any():
        vals[finite] = _normalise(vals[finite])
    fb = _normalise(np.asarray(fallback, dtype=float))
    vals[~finite] = fb[~finite]
    return _normalise(vals)


def _enforce_tree_monotonicity(
    tau: np.ndarray,
    nodes: list[int],
    graph: nx.Graph,
    root_idx: int,
    tree_distance: np.ndarray,
    eps: float,
) -> np.ndarray:
    """Project pseudotime to be nondecreasing along root-outward tree edges."""
    out = np.asarray(tau, dtype=float).copy()
    idx = {int(n): i for i, n in enumerate(nodes)}
    if root_idx not in idx or graph.number_of_edges() == 0:
        return _normalise(out)
    # Process nodes from root outward using the tree-distance proxy.
    order = sorted(nodes, key=lambda n: (tree_distance[idx[int(n)]], str(n)))
    for u in order:
        if int(u) not in idx:
            continue
        iu = idx[int(u)]
        for v in graph.neighbors(int(u)) if int(u) in graph else []:
            if int(v) not in idx:
                continue
            iv = idx[int(v)]
            # Orient locally by root-distance. Only constrain outward edges.
            if tree_distance[iv] + 1e-12 >= tree_distance[iu]:
                out[iv] = max(out[iv], out[iu] + float(eps))
    return _normalise(out)


def compute_constrained_root_pseudotimes(
    final_backbone_edges: pd.DataFrame,
    final_pseudo: pd.DataFrame,
    roots: list[int],
    A: np.ndarray,
    cfg: ProgressionConfig,
) -> dict[tuple[int, int], float]:
    """Estimate final root-specific pseudotime by a root-anchored graph-regularized objective.

    For each root k, this solves the unconstrained quadratic core

        min_tau  L * sum_(i,j in E_k) w_ij (tau_i - tau_j)^2
               + mu * sum_i (tau_i - g_i^k)^2
               + eta * sum_i (tau_i - d_i^k)^2
               + anchor * tau_root^2,

    then applies a deterministic tree-monotone projection along root-outward
    backbone edges. This directly improves the method-level pseudotime output;
    it does not read benchmark truth.
    """
    if final_pseudo is None or final_pseudo.empty or "selected_pseudotime" not in final_pseudo:
        return {}

    out: dict[tuple[int, int], float] = {}
    mu = float(getattr(cfg, "constrained_mu", 0.60))
    eta = float(getattr(cfg, "constrained_eta", 0.30))
    lap_weight = float(getattr(cfg, "constrained_laplacian", 0.35))
    anchor = float(getattr(cfg, "constrained_root_anchor", 25.0))
    eps = float(getattr(cfg, "constrained_monotone_eps", 1e-4))

    for k, root in enumerate(roots):
        sub_p = final_pseudo.loc[final_pseudo["root_pos"].astype(int) == int(k)].copy()
        if sub_p.empty:
            continue
        nodes = [int(x) for x in sub_p["node_id"].tolist()]
        idx = {n: i for i, n in enumerate(nodes)}
        m = len(nodes)
        g = _normalise(pd.to_numeric(sub_p["selected_pseudotime"], errors="coerce").to_numpy(dtype=float))

        sub_e = final_backbone_edges.loc[final_backbone_edges["root_pos"].astype(int) == int(k)].copy()
        graph = nx.Graph()
        graph.add_nodes_from(nodes)
        for row in sub_e.itertuples(index=False):
            u, v = int(row.source), int(row.target)
            if u in idx and v in idx:
                w = float(getattr(row, "cost_final", getattr(row, "edge_cost", 1.0)))
                graph.add_edge(u, v, weight=max(w, 1e-8))

        # d_i^k is a root-anchored tree-distance target. If a node was pruned
        # from the backbone, fall back to g_i^k rather than inserting truth.
        d = _root_specific_tree_distance(graph, int(root), nodes, fallback=g)

        # Weighted graph Laplacian. Low-cost/high-confidence edges receive larger smoothness weight.
        L = np.zeros((m, m), dtype=float)
        for u, v, data in graph.edges(data=True):
            iu, iv = idx[int(u)], idx[int(v)]
            ew = 1.0 / max(float(data.get("weight", 1.0)), 1e-8)
            L[iu, iu] += ew
            L[iv, iv] += ew
            L[iu, iv] -= ew
            L[iv, iu] -= ew

        M = lap_weight * L + (mu + eta + 1e-8) * np.eye(m)
        b = mu * g + eta * d
        if int(root) in idx:
            ir = idx[int(root)]
            M[ir, ir] += anchor
            b[ir] += 0.0

        try:
            tau = np.linalg.solve(M, b)
        except np.linalg.LinAlgError:
            tau = np.linalg.lstsq(M, b, rcond=None)[0]
        tau = _normalise(tau)
        tau = _enforce_tree_monotonicity(tau, nodes, graph, int(root), d, eps)

        for n, val in zip(nodes, tau):
            out[(int(k), int(n))] = float(val)
    return out

def _nearest_segment_label_for_root(segments: pd.DataFrame, root_pos: int, pseudotime: float) -> Optional[str]:
    """Assign pruned/off-backbone nodes to the nearest exported segment of the same root."""
    if segments is None or segments.empty:
        return None
    sub = segments.loc[segments["root_pos"].astype(int) == int(root_pos)].copy()
    if sub.empty:
        return None
    pt = float(pseudotime) if np.isfinite(pseudotime) else np.nan
    candidates = []
    for row in sub.itertuples(index=False):
        label = str(row.segment_label)
        lo = float(getattr(row, "pseudotime_min", np.nan))
        hi = float(getattr(row, "pseudotime_max", np.nan))
        n_nodes = int(getattr(row, "n_nodes", 1))
        is_root = bool(getattr(row, "is_root_segment", False))
        if not np.isfinite(pt) or not np.isfinite(lo) or not np.isfinite(hi):
            dist = 1.0
        elif lo <= pt <= hi:
            dist = 0.0
        else:
            dist = min(abs(pt - lo), abs(pt - hi))
        center = 0.5 * (lo + hi) if np.isfinite(lo) and np.isfinite(hi) else 0.5
        center_dist = abs(pt - center) if np.isfinite(pt) else 1.0
        # Prefer non-root, larger/supporting segments when distances tie.
        candidates.append((dist, center_dist, 1 if is_root else 0, -n_nodes, label))
    return min(candidates, key=lambda x: x[:4])[-1] if candidates else None


def build_final_method_outputs(
    adata,
    final_backbone_edges: pd.DataFrame,
    final_pseudo: pd.DataFrame,
    roots: list[int],
    A: np.ndarray,
    outdir: Path,
    dataset: str,
    cfg: ProgressionConfig,
    method_name: str = "cascat_backbone_final",
) -> dict[str, object]:
    """Write formal method outputs used by downstream evaluation/adapters.

    Files written:
    - final_node_assignments.csv
    - final_branch_segments.csv
    - final_segment_tree_edges.csv
    - final_prediction_metacell.json

    These are method outputs, not scorer modifications.
    """
    n = adata.n_obs
    segment_tables = []
    segment_edge_tables = []
    node_segment_by_root: dict[int, dict[int, str]] = {}
    for k, root in enumerate(roots):
        seg, seg_edges, mapping = _collapse_backbone_to_segments_for_root(
            final_backbone_edges, int(root), k, adata, final_pseudo, cfg
        )
        segment_tables.append(seg)
        segment_edge_tables.append(seg_edges)
        node_segment_by_root[k] = mapping

    segments = pd.concat(segment_tables, ignore_index=True) if segment_tables else pd.DataFrame()
    segment_edges = pd.concat(segment_edge_tables, ignore_index=True) if segment_edge_tables else pd.DataFrame()

    pseudo_lookup: dict[tuple[int, int], float] = {}
    if final_pseudo is not None and not final_pseudo.empty and "selected_pseudotime" in final_pseudo:
        if getattr(cfg, "enable_constrained_pseudotime", True):
            pseudo_lookup = compute_constrained_root_pseudotimes(final_backbone_edges, final_pseudo, roots, A, cfg)
        if not pseudo_lookup:
            for row in final_pseudo.itertuples(index=False):
                pseudo_lookup[(int(row.root_pos), int(row.node_id))] = float(row.selected_pseudotime)

    constrained_rows = []
    for (root_pos, node_id), value in sorted(pseudo_lookup.items()):
        constrained_rows.append(
            {
                "root_pos": int(root_pos),
                "root_index": int(roots[int(root_pos)]),
                "root_id": str(adata.obs_names[int(roots[int(root_pos)])]),
                "node_id": int(node_id),
                "node_name": str(adata.obs_names[int(node_id)]),
                "constrained_pseudotime": float(value),
            }
        )
    constrained_pseudotime = pd.DataFrame(constrained_rows)
    constrained_pseudotime.to_csv(
        outdir / "final_constrained_pseudotime_by_root.csv", index=False
    )

    rows = []
    for node in range(n):
        candidates = []
        for k, root in enumerate(roots):
            membership = float(A[node, k]) if node < A.shape[0] and k < A.shape[1] else 0.0
            in_tree = node in node_segment_by_root.get(k, {})
            pt = pseudo_lookup.get((k, node), np.nan)
            # Prefer primary membership, but penalize roots whose exported backbone does not cover this node.
            score = membership + (0.05 if in_tree else -0.20)
            candidates.append((score, membership, in_tree, k, pt))
        _, membership, in_tree, chosen_root, chosen_pt = max(candidates, key=lambda x: (x[0], x[1]))
        if not np.isfinite(chosen_pt):
            # Fallback to selected root-specific pseudotime if the node was pruned from the backbone.
            root_vals = [pseudo_lookup.get((chosen_root, i), np.nan) for i in range(n)]
            finite = [v for v in root_vals if np.isfinite(v)]
            chosen_pt = float(np.nanmedian(finite)) if finite else 0.0
        seg_label = node_segment_by_root.get(chosen_root, {}).get(node)
        if seg_label is None:
            seg_label = _nearest_segment_label_for_root(segments, chosen_root, float(chosen_pt))
        if seg_label is None:
            seg_label = f"root{chosen_root}_seg_unassigned"
        rows.append(
            {
                "dataset": dataset,
                "node_id": node,
                "node_name": str(adata.obs_names[node]),
                "predicted_origin_root_pos": int(chosen_root),
                "predicted_origin_root_index": int(roots[chosen_root]),
                "predicted_origin_root_id": str(adata.obs_names[int(roots[chosen_root])]),
                "origin_membership": float(membership),
                "node_in_selected_backbone": bool(in_tree),
                "final_pseudotime": float(chosen_pt),
                "branch_segment_label": seg_label,
                "primary_membership_root_pos": int(np.argmax(A[node, :])),
                "assignment_method": "membership_with_backbone_coverage_penalty",
            }
        )
    node_assignments = pd.DataFrame(rows)
    # Normalize pseudotime inside each predicted origin so each root system resets to [0, 1].
    norm_parts = []
    for _, part in node_assignments.groupby("predicted_origin_root_pos", sort=False):
        vals = part["final_pseudotime"].to_numpy(dtype=float)
        norm = _normalise(vals)
        tmp = part.copy()
        tmp["final_pseudotime_origin_normalized"] = norm
        norm_parts.append(tmp)
    node_assignments = pd.concat(norm_parts, ignore_index=True).sort_values("node_id")

    node_assignments.to_csv(outdir / "final_node_assignments.csv", index=False)
    segments.to_csv(outdir / "final_branch_segments.csv", index=False)
    segment_edges.to_csv(outdir / "final_segment_tree_edges.csv", index=False)

    # Dataset-level segment edges should be unique and refer to branch segment labels.
    tree_edges = (
        segment_edges[["source_segment", "target_segment"]]
        .drop_duplicates()
        .rename(columns={"source_segment": "source", "target_segment": "target"})
        if not segment_edges.empty
        else pd.DataFrame(columns=["source", "target"])
    )
    branch = node_assignments.sort_values("node_id")["branch_segment_label"].astype(str).tolist()
    pseudotime = node_assignments.sort_values("node_id")["final_pseudotime_origin_normalized"].astype(float).tolist()
    roots_segments = []
    if not segments.empty:
        roots_segments = (
            segments.loc[segments["is_root_segment"].astype(bool), "segment_label"]
            .drop_duplicates()
            .astype(str)
            .tolist()
        )
    if not roots_segments and branch:
        roots_segments = [branch[int(np.argmin(pseudotime))]]
    prediction = {
        "method": method_name,
        "dataset": dataset.removesuffix("_metacell"),
        "cell_ids": [str(x) for x in adata.obs_names],
        "pseudotime": pseudotime,
        "branch": branch,
        "tree_edges": tree_edges[["source", "target"]].astype(str).values.tolist(),
        "roots": roots_segments,
    }
    (outdir / "final_prediction_metacell.json").write_text(
        json.dumps(prediction, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return {
        "final_node_assignments": "final_node_assignments.csv",
        "final_branch_segments": "final_branch_segments.csv",
        "final_segment_tree_edges": "final_segment_tree_edges.csv",
        "final_constrained_pseudotime_by_root": "final_constrained_pseudotime_by_root.csv",
        "final_prediction_metacell_json": "final_prediction_metacell.json",
        "n_branch_segments": int(len(set(branch))),
        "n_segment_edges": int(len(prediction["tree_edges"])),
        "enable_segment_split": bool(cfg.enable_segment_split),
        "segment_split_min_nodes": int(cfg.segment_split_min_nodes),
        "segment_split_pseudotime_span": float(cfg.segment_split_pseudotime_span),
        "segment_split_max_parts": "unlimited",
        "enable_constrained_pseudotime": bool(getattr(cfg, "enable_constrained_pseudotime", True)),
        "constrained_mu": float(getattr(cfg, "constrained_mu", 0.60)),
        "constrained_eta": float(getattr(cfg, "constrained_eta", 0.30)),
        "constrained_laplacian": float(getattr(cfg, "constrained_laplacian", 0.35)),
        "constrained_root_anchor": float(getattr(cfg, "constrained_root_anchor", 25.0)),
        "enable_cmi_e": bool(getattr(cfg, "enable_cmi_e", True)),
        "lambda_cmi_e": float(getattr(cfg, "lambda_cmi_e", 0.12)),
        "lambda_cmi_e_drop": float(getattr(cfg, "lambda_cmi_e_drop", 0.08)),
        "lambda_cmi_e_trust": float(getattr(cfg, "lambda_cmi_e_trust", 0.02)),
        "cmi_e_n_bins": int(getattr(cfg, "cmi_e_n_bins", 3)),
    }


def _load_membership_and_roots(outdir: Path) -> tuple[np.ndarray, list[int]]:
    membership = pd.read_csv(outdir / "soft_membership.csv")
    n = int(membership["node_id"].max()) + 1
    k_count = int(membership["root_pos"].max()) + 1
    A = np.zeros((n, k_count))
    for row in membership.itertuples(index=False):
        A[int(row.node_id), int(row.root_pos)] = float(row.A_ik)
    roots = (
        membership[["root_pos", "root_index"]]
        .drop_duplicates()
        .sort_values("root_pos")["root_index"]
        .astype(int)
        .tolist()
    )
    return A, roots



def compute_multi_root_membership_diagnostics(
    adata,
    A: np.ndarray,
    roots: list[int],
    cfg: ProgressionConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Export node-level soft-root diagnostics for visualisation and auditing.

    This table makes the absorbing-Markov output explicit for the v6 engineering
    release: primary/secondary root, entropy, shared score, significant roots,
    and a compact label used by result figures. It does not use benchmark truth.
    """
    n, k_count = A.shape
    if n == 0 or k_count == 0:
        empty = pd.DataFrame()
        return empty, empty

    entropy = -np.sum(A * np.log(A + cfg.eps), axis=1)
    entropy_norm = entropy / max(math.log(k_count), cfg.eps) if k_count > 1 else np.zeros(n)
    order = np.argsort(-A, axis=1)
    primary = order[:, 0]
    secondary = order[:, 1] if k_count > 1 else order[:, 0]
    primary_val = A[np.arange(n), primary]
    secondary_val = A[np.arange(n), secondary] if k_count > 1 else np.zeros(n)
    margin = primary_val - secondary_val
    shared_score = secondary_val / (primary_val + cfg.eps)
    significant = A > float(cfg.theta_A)
    n_sig = significant.sum(axis=1)

    rows: list[dict[str, object]] = []
    for i in range(n):
        sig_roots = [int(k) for k in np.flatnonzero(significant[i])]
        if n_sig[i] >= 2 and entropy_norm[i] >= getattr(cfg, "theta_entropy", 0.70):
            label = "high_entropy_multi_root"
        elif n_sig[i] >= 2:
            label = "multi_root_shared"
        elif shared_score[i] >= 0.70:
            label = "soft_boundary"
        elif margin[i] <= getattr(cfg, "theta_margin", 0.20):
            label = "ambiguous_primary"
        else:
            label = "root_specific"
        rows.append(
            {
                "node_id": int(i),
                "node_name": str(adata.obs_names[i]),
                "primary_root": int(primary[i]),
                "primary_root_index": int(roots[int(primary[i])]) if int(primary[i]) < len(roots) else -1,
                "primary_root_name": str(adata.obs_names[int(roots[int(primary[i])])]) if int(primary[i]) < len(roots) else "",
                "primary_membership": float(primary_val[i]),
                "secondary_root": int(secondary[i]),
                "secondary_root_index": int(roots[int(secondary[i])]) if int(secondary[i]) < len(roots) else -1,
                "secondary_root_name": str(adata.obs_names[int(roots[int(secondary[i])])]) if int(secondary[i]) < len(roots) else "",
                "secondary_membership": float(secondary_val[i]),
                "membership_margin": float(margin[i]),
                "root_entropy": float(entropy[i]),
                "root_entropy_norm": float(entropy_norm[i]),
                "shared_score": float(shared_score[i]),
                "n_significant_roots": int(n_sig[i]),
                "significant_roots": "|".join(f"T{k}" for k in sig_roots),
                "soft_memberships": "|".join(f"T{k}:{A[i, k]:.6g}" for k in range(k_count)),
                "is_multi_root": bool(n_sig[i] >= 2),
                "multi_root_label": label,
            }
        )
    diag = pd.DataFrame(rows)
    summary = (
        diag.groupby("multi_root_label", as_index=False)
        .agg(n_nodes=("node_id", "count"), mean_entropy=("root_entropy_norm", "mean"), mean_shared_score=("shared_score", "mean"))
        .sort_values("n_nodes", ascending=False)
    )
    return diag, summary


def write_cmi_e_diagnostics(
    cmi_e_support: Optional[pd.DataFrame],
    outdir: Path,
    cfg: ProgressionConfig,
) -> dict[str, object]:
    """Write compact CMI-E environment and label diagnostics."""
    if cmi_e_support is None or cmi_e_support.empty:
        pd.DataFrame().to_csv(outdir / "cmi_e_environment_diagnostics.csv", index=False)
        pd.DataFrame().to_csv(outdir / "cmi_e_label_summary.csv", index=False)
        return {"cmi_e_available": False, "n_env_bins_min": 0, "n_env_bins_max": 0}

    diag_cols = [c for c in ["root_pos", "env_source", "feature_source", "n_env_bins_actual"] if c in cmi_e_support.columns]
    if diag_cols:
        env_diag = (
            cmi_e_support.groupby(diag_cols, as_index=False)
            .agg(
                n_edges=("source", "count"),
                mean_cmi_raw=("cmi_raw", "mean"),
                mean_cmi_env=("cmi_env", "mean"),
                mean_env_drop=("cmi_env_drop", "mean"),
                mean_env_trust=("cmi_env_trust", "mean"),
                mean_env_conflict=("cmi_env_conflict", "mean"),
            )
        )
    else:
        env_diag = pd.DataFrame()
    env_diag["env_bin_status"] = env_diag.get("n_env_bins_actual", pd.Series(dtype=float)).apply(
        lambda x: "ok" if pd.notna(x) and int(x) >= 2 else "degenerate_single_bin"
    ) if not env_diag.empty else pd.Series(dtype=str)
    env_diag.to_csv(outdir / "cmi_e_environment_diagnostics.csv", index=False)

    if "cmi_e_edge_label" in cmi_e_support.columns:
        label_summary = (
            cmi_e_support.groupby(["root_pos", "cmi_e_edge_label"], as_index=False)
            .agg(
                n_edges=("source", "count"),
                mean_env_drop=("cmi_env_drop", "mean"),
                mean_env_trust=("cmi_env_trust", "mean"),
                mean_env_conflict=("cmi_env_conflict", "mean"),
            )
        )
    else:
        label_summary = pd.DataFrame()
    label_summary.to_csv(outdir / "cmi_e_label_summary.csv", index=False)

    bins = pd.to_numeric(cmi_e_support.get("n_env_bins_actual", pd.Series([0])), errors="coerce").fillna(0).astype(int)
    return {
        "cmi_e_available": True,
        "n_env_bins_min": int(bins.min()) if len(bins) else 0,
        "n_env_bins_max": int(bins.max()) if len(bins) else 0,
        "env_sources": sorted(map(str, cmi_e_support.get("env_source", pd.Series(dtype=str)).dropna().unique().tolist())),
        "feature_sources": sorted(map(str, cmi_e_support.get("feature_source", pd.Series(dtype=str)).dropna().unique().tolist())),
        "n_environment_degenerate_rows": int((bins <= 1).sum()) if len(bins) else 0,
    }


def compute_tree_pair_relation_matrix_detailed(
    adata,
    A: np.ndarray,
    roots: list[int],
    final_edges: pd.DataFrame,
    progression_scores: dict[int, np.ndarray],
    cmi_e_support: Optional[pd.DataFrame],
    cfg: ProgressionConfig,
) -> pd.DataFrame:
    """Dataset-level tree-tree relation matrix for result interpretation.

    The earlier interaction tables are edge/node-level. This table summarises each
    pair of root-conditioned trees as contact / overlap / progression-compatible /
    CMI-E-conflict evidence so the biological narrative can be inspected directly.
    """
    K = A.shape[1]
    if K <= 1:
        return pd.DataFrame()
    coords = legacy.get_spatial_coords(adata)
    try:
        coords_z = (coords - np.nanmean(coords, axis=0, keepdims=True)) / (np.nanstd(coords, axis=0, keepdims=True) + cfg.eps)
    except Exception:
        coords_z = coords
    rows: list[dict[str, object]] = []
    node_sets: dict[int, set[int]] = {}
    for k in range(K):
        subset = final_edges.loc[final_edges["root_pos"].astype(int) == int(k)] if final_edges is not None and not final_edges.empty else pd.DataFrame()
        nodes = set()
        if not subset.empty:
            nodes.update(map(int, subset["source"].dropna().astype(int).tolist()))
            nodes.update(map(int, subset["target"].dropna().astype(int).tolist()))
        if not nodes and k < len(roots):
            nodes.add(int(roots[k]))
        node_sets[k] = nodes

    all_d = []
    for i in range(len(coords_z)):
        for j in range(i + 1, len(coords_z)):
            d = float(np.linalg.norm(coords_z[i] - coords_z[j]))
            if d > 0:
                all_d.append(d)
    scale = max(float(np.median(all_d)) if all_d else 1.0, cfg.eps)

    cmi = cmi_e_support if cmi_e_support is not None else pd.DataFrame()
    primary = np.argmax(A, axis=1)
    for k in range(K):
        for ell in range(k + 1, K):
            nk, nl = sorted(node_sets.get(k, set())), sorted(node_sets.get(ell, set()))
            if nk and nl:
                vals = []
                for i in nk:
                    for j in nl:
                        vals.append(math.exp(-(float(np.linalg.norm(coords_z[i] - coords_z[j])) ** 2) / (2.0 * scale * scale + cfg.eps)))
                contact = float(np.mean(vals)) if vals else 0.0
            else:
                contact = 0.0
            overlap_vec = np.minimum(A[:, k], A[:, ell])
            overlap_mean = float(np.mean(overlap_vec))
            shared_mask = (A[:, k] > cfg.theta_A) & (A[:, ell] > cfg.theta_A)
            boundary_mask = shared_mask | (overlap_vec > getattr(cfg, "theta_secondary", 0.25))
            if np.any(boundary_mask):
                gk = progression_scores.get(k, np.zeros(A.shape[0]))
                gl = progression_scores.get(ell, np.zeros(A.shape[0]))
                prog_compat = 1.0 - float(np.mean(np.abs(gk[boundary_mask] - gl[boundary_mask])))
                prog_compat = float(np.clip(prog_compat, 0.0, 1.0))
            else:
                prog_compat = 0.0
            cmi_conflict = 0.0
            cmi_trust = 0.0
            if not cmi.empty and {"source", "target", "root_pos"}.issubset(cmi.columns):
                tmp = cmi.loc[cmi["root_pos"].astype(int).isin([k, ell])].copy()
                if not tmp.empty:
                    src = tmp["source"].astype(int).to_numpy()
                    tgt = tmp["target"].astype(int).to_numpy()
                    cross = primary[src] != primary[tgt]
                    tmp = tmp.loc[cross]
                    if not tmp.empty:
                        cmi_conflict = float(pd.to_numeric(tmp.get("cmi_env_conflict", 0.0), errors="coerce").fillna(0).mean())
                        cmi_trust = float(pd.to_numeric(tmp.get("cmi_env_trust", 0.0), errors="coerce").fillna(0).mean())
            convergence_score = contact * overlap_mean * prog_compat * (1.0 - cmi_conflict)
            conflict_score = contact * overlap_mean * (1.0 - prog_compat + cmi_conflict) / 2.0
            if convergence_score >= max(conflict_score, 0.03):
                relation = "convergence_compatible"
            elif conflict_score >= 0.03:
                relation = "conflict_or_collision_boundary"
            elif overlap_mean >= 0.05 or contact >= 0.25:
                relation = "shared_boundary_low_confidence"
            else:
                relation = "weak_or_independent"
            rows.append(
                {
                    "tree_k": int(k),
                    "tree_l": int(ell),
                    "root_k_index": int(roots[k]) if k < len(roots) else -1,
                    "root_l_index": int(roots[ell]) if ell < len(roots) else -1,
                    "root_k_name": str(adata.obs_names[int(roots[k])]) if k < len(roots) else "",
                    "root_l_name": str(adata.obs_names[int(roots[ell])]) if ell < len(roots) else "",
                    "n_nodes_tree_k": int(len(nk)),
                    "n_nodes_tree_l": int(len(nl)),
                    "n_shared_nodes_theta_A": int(shared_mask.sum()),
                    "membership_overlap_mean": overlap_mean,
                    "spatial_contact_score": contact,
                    "progression_compatibility": prog_compat,
                    "mean_cross_root_cmi_env_conflict": cmi_conflict,
                    "mean_cross_root_cmi_env_trust": cmi_trust,
                    "convergence_relation_score": float(convergence_score),
                    "conflict_relation_score": float(conflict_score),
                    "dominant_tree_pair_relation": relation,
                    "evidence_source": "soft_membership+final_tree_contact+progression+CMI-E",
                    "evidence_status": "model_inferred_association_only",
                }
            )
    return pd.DataFrame(rows)


def write_engineering_output_manifest(outdir: Path) -> pd.DataFrame:
    """Write a stable manifest of major method outputs."""
    descriptions = {
        "soft_membership.csv": "Absorbing-Markov soft root membership from the legacy base pipeline.",
        "multi_root_membership_diagnostics.csv": "Node-level primary/secondary root, entropy, shared score and multi-root labels.",
        "multi_root_membership_summary.csv": "Counts and mean uncertainty by multi-root label.",
        "candidate_graph_edges.csv": "Metacell-level candidate graph used for Markov assignment and tree construction.",
        "cmi_e_edge_evidence.csv": "Root-specific CMI-E edge evidence, raw/env dependency, env drop, trust and conflict labels.",
        "cmi_e_environment_diagnostics.csv": "Environment-source and bin-count diagnostics for CMI-E; checks single-bin degeneration.",
        "cmi_e_label_summary.csv": "CMI-E edge label counts and average gate statistics by root.",
        "interaction_node_scores_v2.csv": "Node-level promotion, inhibition, collision, merge and conflict evidence.",
        "interaction_edge_scores_v2.csv": "Edge-level interaction modifiers entering the refined MST cost.",
        "tree_pair_relation_matrix_detailed.csv": "Pairwise root-tree contact, overlap, progression compatibility and CMI-E conflict summary.",
        "tree_selection_decisions.csv": "Acceptance-rule decision for base/progression/interaction-refined tree per root.",
        "final_selected_backbone_tree_edges.csv": "Accepted and pruned root-specific backbone edges used for scoring/export.",
        "final_node_assignments.csv": "Method-level node assignment to origin, branch segment and final pseudotime.",
        "final_constrained_pseudotime_by_root.csv": "Root-conditioned constrained pseudotime for every node retained by each selected root system.",
        "final_branch_segments.csv": "Branch segment table after long-segment split.",
        "final_prediction_metacell.json": "Frozen metacell-level prediction JSON consumed by external scoring adapter.",
        "run_summary.json": "Dataset-level configuration and output summary.",
    }
    rows = []
    for filename, desc in descriptions.items():
        path = outdir / filename
        rows.append(
            {
                "filename": filename,
                "exists": bool(path.exists()),
                "size_bytes": int(path.stat().st_size) if path.exists() else 0,
                "description": desc,
            }
        )
    manifest = pd.DataFrame(rows)
    manifest.to_csv(outdir / "method_output_manifest.csv", index=False)
    return manifest


def _write_report(outdir: Path, dataset: str, decisions: pd.DataFrame, cfg: ProgressionConfig) -> None:
    counts = decisions["selected_tree_label"].value_counts().to_dict()
    report = f"""# Progression-refined tree report: {dataset}

## Method update summary

The base root-specific weighted MST is retained. Progression-aware cost is the
main construction layer because root-distance alone does not identify a
biological ordering proxy. Interaction v2 is a local topology correction layer,
not a replacement for progression-aware tree construction. Direction guards,
stability evidence, and an acceptance rule prevent low-confidence interaction
evidence from becoming the default result; no edge-change quota is applied.

## Tree selection summary

- Selected labels: `{json.dumps(counts, ensure_ascii=False)}`
- Progression source: `{cfg.progression_source}`
- Edge-change count cap: `disabled`

Per-root reasons are recorded in `tree_selection_decisions.csv`.  If backbone pruning is enabled, topology-sensitive scoring/export uses `final_selected_backbone_tree_edges.csv`, while the full support tree remains available as `final_selected_full_tree_edges.csv`.

## Limitations

Synthetic truth is not equivalent to real biological validation. Oracle
direction is available only for explicit benchmark diagnosis. Real-data main
results use biological/internal progression proxies, so inferred direction is
not experimentally validated.
"""
    (outdir / "progression_refined_tree_report.md").write_text(report, encoding="utf-8")


def upgrade_dataset(
    adata_path: Path,
    dataset: str,
    base_outdir: Path,
    cfg: ProgressionConfig,
    truth_pseudotime_csv: Optional[Path],
    time_key: Optional[str],
    sample_key: Optional[str],
    benchmark_mode: bool,
) -> dict[str, object]:
    outdir = base_outdir / dataset
    adata_full = legacy.read_h5ad(adata_path)
    subset_map = pd.read_csv(outdir / "cell_subset_mapping.csv")
    keep = subset_map.sort_values("subset_index")["original_index"].astype(int).to_numpy()
    adata = adata_full[keep].copy() if len(keep) != adata_full.n_obs or not np.array_equal(keep, np.arange(len(keep))) else adata_full
    A, roots = _load_membership_and_roots(outdir)
    membership_diag, membership_summary = compute_multi_root_membership_diagnostics(adata, A, roots, cfg)
    membership_diag.to_csv(outdir / "multi_root_membership_diagnostics.csv", index=False)
    membership_summary.to_csv(outdir / "multi_root_membership_summary.csv", index=False)
    edges_df = pd.read_csv(outdir / "candidate_graph_edges.csv")
    emb = legacy.get_expression_embedding(adata, cfg)
    domains = legacy.get_domain_labels(adata)
    truth = None
    if truth_pseudotime_csv is not None:
        if not benchmark_mode:
            warnings.warn("--truth-pseudotime-csv ignored without --benchmark-mode")
        else:
            truth = _truth_vector(truth_pseudotime_csv, adata)
    construction_truth_allowed = bool(
        benchmark_mode
        and truth is not None
        and cfg.progression_source == "truth"
        and cfg.allow_oracle_construction
    )
    construction_truth = truth if construction_truth_allowed else None
    if truth is not None and not construction_truth_allowed:
        warnings.warn("truth pseudotime is available for diagnostics, but is not used for tree construction")

    progression_long, source_summary, progression_scores, progression_sources = compute_progression_scores(
        adata, A, roots, emb, edges_df, cfg, construction_truth, time_key, cfg.progression_source, cfg.allow_oracle_construction
    )
    progression_long.to_csv(outdir / "progression_scores_long.csv", index=False)
    source_summary.to_csv(outdir / "progression_score_sources_summary.csv", index=False)

    cmi_e_support = compute_cmi_e_edge_support(adata, edges_df, A, roots, emb, cfg)
    if cmi_e_support is not None and not cmi_e_support.empty:
        cmi_e_support.to_csv(outdir / "cmi_e_edge_support.csv", index=False)
        cmi_e_support.to_csv(outdir / "cmi_e_edge_evidence.csv", index=False)
    else:
        pd.DataFrame().to_csv(outdir / "cmi_e_edge_support.csv", index=False)
        pd.DataFrame().to_csv(outdir / "cmi_e_edge_evidence.csv", index=False)
    cmi_e_diagnostic_summary = write_cmi_e_diagnostics(cmi_e_support, outdir, cfg)

    labels: dict[str, pd.DataFrame] = {}
    tree_sets: dict[str, dict[int, nx.Graph]] = {}
    pseudo_tables, summary_tables = [], {}
    for label, mode in (("base", "base"), ("progression", "progression")):
        edge_parts, summaries, trees = [], [], {}
        for k, root in enumerate(roots):
            table, summary, tree, pseudo = build_one_tree(
                adata,
                edges_df,
                A,
                root,
                k,
                emb,
                domains,
                cfg,
                progression_scores=progression_scores,
                progression_sources=progression_sources,
                cost_mode=mode,
                tree_label=label,
                truth_pseudotime=construction_truth,
                cmi_e_support=cmi_e_support,
            )
            edge_parts.append(table)
            summaries.append(summary)
            trees[k] = tree
            pseudo_tables.append(pseudo)
        labels[label] = pd.concat(edge_parts, ignore_index=True)
        tree_sets[label] = trees
        summary_tables[label] = pd.DataFrame(summaries)
        labels[label].to_csv(outdir / f"{label}_full_tree_edges.csv", index=False)
        labels[label].to_csv(outdir / f"{label}_tree_edges.csv", index=False)
        summary_tables[label].to_csv(outdir / f"{label}_tree_summaries.csv", index=False)

    topology_qc_parts = []
    backbone_labels: dict[str, pd.DataFrame] = {}
    backbone_summaries: dict[str, pd.DataFrame] = {}
    current_pseudotime_table = pd.concat(pseudo_tables, ignore_index=True) if pseudo_tables else pd.DataFrame()
    for _label in ("base", "progression"):
        bb_edges, bb_sum, bb_qc = build_backbone_tables_for_label(
            labels, tree_sets, current_pseudotime_table, roots, A, progression_scores, cfg, _label
        )
        backbone_labels[_label] = bb_edges
        backbone_summaries[_label] = bb_sum
        bb_edges.to_csv(outdir / f"{_label}_backbone_tree_edges.csv", index=False)
        bb_sum.to_csv(outdir / f"{_label}_backbone_tree_summaries.csv", index=False)
        topology_qc_parts.append(bb_qc)

    node_scores, collision_decisions, node_modifiers = compute_interaction_scores_v2(
        adata, A, roots, progression_scores, tree_sets["progression"], cfg
    )
    edge_modifiers = build_interaction_edge_modifiers_v2(
        adata, edges_df, A, progression_scores, node_modifiers, domains, cfg, sample_key
    )
    (
        interaction_edges,
        interaction_summaries,
        interaction_trees,
        interaction_pseudo,
        refinement_audit,
    ) = apply_conservative_interaction_refinement(
        adata,
        edges_df,
        A,
        roots,
        emb,
        domains,
        cfg,
        progression_scores,
        progression_sources,
        labels["progression"],
        edge_modifiers,
        truth,
        cmi_e_support=cmi_e_support,
    )
    labels["interaction_refined"] = interaction_edges
    tree_sets["interaction_refined"] = interaction_trees
    pseudo_tables.append(interaction_pseudo)
    interaction_edges.to_csv(outdir / "interaction_v2_full_tree_edges.csv", index=False)
    interaction_edges.to_csv(outdir / "interaction_v2_tree_edges.csv", index=False)
    interaction_summaries.to_csv(outdir / "interaction_v2_tree_summaries.csv", index=False)
    # Backbone form for topology-sensitive scoring/export.
    tmp_pseudo_for_interaction = interaction_pseudo.copy()
    backbone_labels["interaction_refined"], backbone_summaries["interaction_refined"], bb_qc_interaction = build_backbone_tables_for_label(
        {"interaction_refined": interaction_edges},
        {"interaction_refined": interaction_trees},
        tmp_pseudo_for_interaction,
        roots,
        A,
        progression_scores,
        cfg,
        "interaction_refined",
    )
    backbone_labels["interaction_refined"].to_csv(outdir / "interaction_v2_backbone_tree_edges.csv", index=False)
    backbone_summaries["interaction_refined"].to_csv(outdir / "interaction_v2_backbone_tree_summaries.csv", index=False)
    topology_qc_parts.append(bb_qc_interaction)
    node_scores.to_csv(outdir / "interaction_node_scores_v2.csv", index=False)
    edge_modifiers.to_csv(outdir / "interaction_edge_scores_v2.csv", index=False)
    collision_decisions.to_csv(outdir / "collision_decision_v2.csv", index=False)
    refinement_audit.to_csv(outdir / "interaction_refinement_audit_v2.csv", index=False)
    pseudotime_table = pd.concat(pseudo_tables, ignore_index=True)
    branches = _branch_table(adata, interaction_trees, interaction_pseudo, edge_modifiers)
    branches.to_csv(outdir / "interaction_branch_scores_v2.csv", index=False)
    pair_summary = (
        node_scores.groupby(["tree_k", "tree_l"], as_index=False)
        .agg(
            mean_promotion_v2=("promotion_score_v2", "mean"),
            mean_inhibition_v2=("inhibition_score_v2", "mean"),
            mean_collision_v2=("collision_score_v2", "mean"),
            mean_merge=("merge_score", "mean"),
            mean_conflict=("conflict_score", "mean"),
        )
    )
    pair_summary.to_csv(outdir / "tree_pair_interaction_summary_v2.csv", index=False)

    qc_rows = []
    for k, root in enumerate(roots):
        base_reference = _tree_edge_set(labels["base"], k)
        for label in ("base", "progression", "interaction_refined"):
            reference = base_reference if label != "interaction_refined" else _tree_edge_set(labels["progression"], k)
            qc_rows.append(
                compute_tree_internal_qc(
                    labels[label], A, progression_scores, edges_df, k, root, label, reference
                )
            )
    qc_table = pd.DataFrame(qc_rows)
    qc_table.to_csv(outdir / "tree_internal_qc.csv", index=False)
    final_edges, final_summaries, decisions = select_final_tree(dataset, roots, labels, qc_table, cfg)
    final_edges.to_csv(outdir / "final_selected_full_tree_edges.csv", index=False)
    final_edges.to_csv(outdir / "final_selected_tree_edges.csv", index=False)
    final_summaries.to_csv(outdir / "final_selected_full_tree_summaries.csv", index=False)
    final_summaries.to_csv(outdir / "final_selected_tree_summaries.csv", index=False)
    decisions.to_csv(outdir / "tree_selection_decisions.csv", index=False)
    decisions.to_csv(outdir / "interaction_acceptance_decisions_v2.csv", index=False)

    final_pseudo_parts = []
    for k, root in enumerate(roots):
        selected = decisions.loc[decisions.root_pos == k, "selected_tree_label"].iloc[0]
        chosen = pseudotime_table.loc[
            (pseudotime_table.root_pos == k) & (pseudotime_table.tree_label == selected)
        ].copy()
        chosen["tree_label"] = "final_selected"
        chosen["selected_from_tree_label"] = selected
        final_pseudo_parts.append(chosen)
    final_pseudo = pd.concat(final_pseudo_parts, ignore_index=True)
    final_pseudo.to_csv(outdir / "final_selected_pseudotime.csv", index=False)
    all_pseudotime = pd.concat([pseudotime_table, final_pseudo], ignore_index=True)
    all_pseudotime.to_csv(outdir / "pseudotime_table.csv", index=False)

    # Build final selected backbone from the accepted full tree.
    final_tree_sets = {"final_selected": {}}
    for k, root in enumerate(roots):
        final_tree_sets["final_selected"][k] = _tree_from_edge_table(final_edges.loc[final_edges["root_pos"] == k])
    final_backbone_edges, final_backbone_summaries, final_backbone_qc = build_backbone_tables_for_label(
        {"final_selected": final_edges},
        final_tree_sets,
        final_pseudo,
        roots,
        A,
        progression_scores,
        cfg,
        "final_selected",
    )
    final_backbone_edges.to_csv(outdir / "final_selected_backbone_tree_edges.csv", index=False)
    final_backbone_summaries.to_csv(outdir / "final_selected_backbone_tree_summaries.csv", index=False)
    topology_qc_parts.append(final_backbone_qc)
    tree_topology_qc = pd.concat(topology_qc_parts, ignore_index=True) if topology_qc_parts else pd.DataFrame()
    tree_topology_qc.to_csv(outdir / "tree_topology_qc.csv", index=False)
    tree_pair_relation_detailed = compute_tree_pair_relation_matrix_detailed(
        adata=adata,
        A=A,
        roots=roots,
        final_edges=final_backbone_edges,
        progression_scores=progression_scores,
        cmi_e_support=cmi_e_support,
        cfg=cfg,
    )
    tree_pair_relation_detailed.to_csv(outdir / "tree_pair_relation_matrix_detailed.csv", index=False)

    export_edges = final_backbone_edges if cfg.score_backbone_not_full else final_edges
    export_summaries = final_backbone_summaries if cfg.score_backbone_not_full else final_summaries

    # Backward-compatible names point to the selected scoring/export form.
    export_edges.to_csv(outdir / "root_specific_tree_edges.csv", index=False)
    export_edges.to_csv(outdir / "refined_root_specific_tree_edges.csv", index=False)
    labels["base"].to_csv(outdir / "initial_root_specific_tree_edges.csv", index=False)
    backbone_labels.get("base", labels["base"]).to_csv(outdir / "initial_backbone_root_specific_tree_edges.csv", index=False)
    export_summaries.to_csv(outdir / "tree_summaries.csv", index=False)
    export_summaries.to_csv(outdir / "refined_tree_summaries.csv", index=False)

    method_output_summary = build_final_method_outputs(
        adata=adata,
        final_backbone_edges=final_backbone_edges,
        final_pseudo=final_pseudo,
        roots=roots,
        A=A,
        outdir=outdir,
        dataset=dataset,
        cfg=cfg,
        method_name="cascat_mr_cmi_e_v6_gate",
    )

    collision_decisions.assign(
        classification=collision_decisions.get("collision_decision", pd.Series(dtype=str))
    ).to_csv(outdir / "convergence_nodes.csv", index=False)
    pair_summary.to_csv(outdir / "tree_interactions.csv", index=False)
    pair_summary.to_csv(outdir / "tree_pair_interaction_summary.csv", index=False)

    # External teammate scoring is performed after predictions are frozen.  These
    # local tables reserve a stable schema without leaking scorer truth.
    benchmark_placeholder = pd.DataFrame(
        {
            "dataset": dataset,
            "tree_label": ["base", "progression", "interaction_refined", "final_selected"],
            "Direction_accuracy": np.nan,
            "Pseudotime_Spearman": np.nan,
            "Pseudotime_Kendall": np.nan,
            "Topology_score": np.nan,
            "scoring_status": "run_external_teammate_score.py_after_prediction_export",
        }
    )
    benchmark_placeholder.to_csv(outdir / "benchmark_scores_by_tree_label.csv", index=False)
    benchmark_placeholder.iloc[0:0].to_csv(outdir / "benchmark_score_delta.csv", index=False)
    output_manifest = write_engineering_output_manifest(outdir)
    _write_report(outdir, dataset, decisions, cfg)
    summary = {
        "dataset": dataset,
        "n_obs": adata.n_obs,
        "n_roots": len(roots),
        "progression_sources": progression_sources,
        "selected_tree_counts": decisions["selected_tree_label"].value_counts().to_dict(),
        "visualizations_generated": False,
        "truth_supplied_for_diagnostics": bool(truth is not None),
        "truth_used_for_construction": bool(construction_truth_allowed),
        "oracle_construction_allowed": bool(cfg.allow_oracle_construction),
        "scoring_export_form": "backbone" if cfg.score_backbone_not_full else "full",
        "method_output_files": method_output_summary,
        "engineering_output_files": output_manifest.loc[output_manifest["exists"], "filename"].astype(str).tolist(),
        "cmi_e_diagnostic_summary": cmi_e_diagnostic_summary,
        "membership_diagnostic_counts": membership_diag["multi_root_label"].value_counts().to_dict() if not membership_diag.empty else {},
        "tree_pair_relation_counts": tree_pair_relation_detailed["dominant_tree_pair_relation"].value_counts().to_dict() if not tree_pair_relation_detailed.empty else {},
        "config": asdict(cfg),
    }
    (outdir / "run_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def _paths_from_args(args) -> list[tuple[Optional[str], Path]]:
    if args.adata:
        return [(args.dataset_name, Path(args.adata))]
    if args.adata_glob:
        return [(None, Path(path)) for path in sorted(glob.glob(args.adata_glob))]
    return legacy.default_dataset_paths()


def _bool_switch(parser: argparse.ArgumentParser, name: str, default: bool, help_text: str) -> None:
    dest = name.replace("-", "_")
    group = parser.add_mutually_exclusive_group()
    group.add_argument(f"--enable-{name}", dest=dest, action="store_true", help=help_text)
    group.add_argument(f"--disable-{name}", dest=dest, action="store_false")
    parser.set_defaults(**{dest: default})


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--adata")
    source.add_argument("--adata-glob")
    source.add_argument("--run-defaults", action="store_true")
    parser.add_argument("--roots-csv", required=True)
    parser.add_argument("--dataset-name")
    parser.add_argument("--dataset-col")
    parser.add_argument("--root-col")
    parser.add_argument("--root-specific-nmf-dir")
    parser.add_argument("--outdir", default="outputs/tme_progression_refined")
    parser.add_argument("--k-neighbors", type=int, default=6)
    parser.add_argument("--n-pca", type=int, default=30)
    parser.add_argument("--theta-a", type=float, default=0.30)
    parser.add_argument("--beta-transition", type=float, default=4.0)
    parser.add_argument("--lambda-a", type=float, default=0.30)
    parser.add_argument("--lambda-p", type=float, default=0.20)
    parser.add_argument("--lambda-d", type=float, default=0.10)
    parser.add_argument("--graph-mode", choices=("product", "step6"), default="product")
    parser.add_argument("--lambda-s", type=float, default=1.0)
    parser.add_argument("--lambda-x", type=float, default=1.0)
    parser.add_argument("--sample-key")
    parser.add_argument("--time-key")
    parser.add_argument("--truth-pseudotime-csv")
    parser.add_argument("--truth-dir")
    parser.add_argument("--benchmark-mode", action="store_true")
    parser.add_argument("--allow-oracle-construction", action="store_true")
    parser.add_argument(
        "--progression-source",
        choices=("auto", "truth", "timepoint", "membership", "root_signature", "graph_distance"),
        default="auto",
    )
    parser.add_argument("--lambda-prog", type=float, default=0.20)
    parser.add_argument("--theta-progression-jump", type=float)
    parser.add_argument("--theta-membership-jump", type=float, default=0.25)
    parser.add_argument("--w-jump", type=float, default=1.0)
    parser.add_argument("--w-smooth", type=float, default=0.5)
    parser.add_argument("--w-membership", type=float, default=0.5)
    parser.add_argument("--interaction-refinement-mode", choices=("conservative", "aggressive"), default="conservative")
    parser.add_argument("--lambda-inh", type=float, default=0.50)
    parser.add_argument("--lambda-prom", type=float, default=0.30)
    parser.add_argument("--lambda-conflict", type=float, default=0.70)
    parser.add_argument("--lambda-merge", type=float, default=0.30)
    parser.add_argument("--lambda-boundary", type=float, default=0.0)
    parser.add_argument("--lambda-dir-guard", type=float, default=0.15)
    parser.add_argument("--lambda-stability", type=float, default=0.10)
    parser.add_argument("--theta-promotion-high", type=float, default=0.15)
    parser.add_argument("--theta-inhibition-high", type=float, default=0.20)
    parser.add_argument("--theta-conflict-high", type=float, default=0.20)
    parser.add_argument("--theta-merge-high", type=float, default=0.15)
    parser.add_argument(
        "--selected-pseudotime-method",
        choices=("auto", "tree_distance", "membership", "progression", "hybrid"),
        default="hybrid",
    )
    parser.add_argument("--hybrid-alpha", type=float, default=0.50)
    parser.add_argument("--min-branch-nodes", type=int, default=1)
    parser.add_argument("--min-branch-pseudotime-span", type=float, default=0.0)
    parser.add_argument("--segment-split-min-nodes", type=int, default=4)
    parser.add_argument("--segment-split-pseudotime-span", type=float, default=0.25)
    parser.add_argument("--constrained-mu", type=float, default=0.60)
    parser.add_argument("--constrained-eta", type=float, default=0.30)
    parser.add_argument("--constrained-laplacian", type=float, default=0.35)
    parser.add_argument("--constrained-root-anchor", type=float, default=25.0)
    parser.add_argument("--constrained-monotone-eps", type=float, default=1e-4)
    parser.add_argument("--lambda-cmi-e", type=float, default=0.12, help="Legacy v5 naive CMI-E attraction weight; retained for compatibility but not used by v6 gated cost")
    parser.add_argument("--lambda-cmi-e-drop", type=float, default=0.08, help="Penalty weight for raw-to-environment CMI drop, interpreted as microenvironment confounding")
    parser.add_argument("--lambda-cmi-e-trust", type=float, default=0.02, help="Reward weight for environment-stable CMI trust")
    parser.add_argument("--cmi-e-n-bins", type=int, default=3)
    parser.add_argument("--cmi-e-env-method", choices=("pca", "mean"), default="pca")
    parser.add_argument("--cmi-e-top-genes", type=int, default=0, help="0 uses all available genes")
    parser.add_argument("--cmi-e-min-valid-edges", type=int, default=0)
    _bool_switch(parser, "cmi-e", True, "Use environment-adjusted CMI edge support in root-specific tree cost")
    _bool_switch(parser, "cmi-e-use-signature-env", True, "Construct E from TME signatures when genes are available; otherwise use feature PC fallback")
    _bool_switch(parser, "segment-split", True, "Split long high-span branch segments in method-level export")
    _bool_switch(parser, "constrained-pseudotime", True, "Use root-anchored graph-regularized pseudotime in final method export")
    _bool_switch(parser, "backbone-pruning", False, "Enable optional evidence-threshold twig pruning")
    _bool_switch(parser, "collapse-degree2", True, "Record degree-2 chain collapse statistics")
    _bool_switch(parser, "score-backbone-not-full", True, "Export backbone tree under legacy scoring filenames")
    _bool_switch(parser, "progression-aware-tree", True, "Enable progression-aware cost")
    _bool_switch(parser, "interaction-v2", True, "Enable interaction-v2 refinement")
    _bool_switch(parser, "acceptance-rule", True, "Enable final-tree acceptance")
    args = parser.parse_args()

    cfg = ProgressionConfig(
        k_neighbors=args.k_neighbors,
        n_pca=args.n_pca,
        theta_A=args.theta_a,
        beta_transition=args.beta_transition,
        lambda_A=args.lambda_a,
        lambda_P=args.lambda_p,
        lambda_D=args.lambda_d,
        disable_interaction_refinement=True,
        enable_progression_aware_tree=args.progression_aware_tree,
        progression_source=args.progression_source,
        lambda_prog=args.lambda_prog,
        theta_progression_jump=args.theta_progression_jump,
        theta_membership_jump=args.theta_membership_jump,
        w_jump=args.w_jump,
        w_smooth=args.w_smooth,
        w_membership=args.w_membership,
        enable_interaction_v2=args.interaction_v2,
        interaction_refinement_mode=args.interaction_refinement_mode,
        lambda_inh=args.lambda_inh,
        lambda_prom=args.lambda_prom,
        lambda_conflict=args.lambda_conflict,
        lambda_merge=args.lambda_merge,
        lambda_boundary=args.lambda_boundary,
        lambda_dir_guard=args.lambda_dir_guard,
        lambda_stability=args.lambda_stability,
        theta_promotion_high=args.theta_promotion_high,
        theta_inhibition_high=args.theta_inhibition_high,
        theta_conflict_high=args.theta_conflict_high,
        theta_merge_high=args.theta_merge_high,
        enable_acceptance_rule=args.acceptance_rule,
        selected_pseudotime_method=args.selected_pseudotime_method,
        hybrid_alpha=args.hybrid_alpha,
        allow_oracle_construction=args.allow_oracle_construction,
        enable_backbone_pruning=args.backbone_pruning,
        min_branch_nodes=args.min_branch_nodes,
        min_branch_pseudotime_span=args.min_branch_pseudotime_span,
        collapse_degree2=args.collapse_degree2,
        score_backbone_not_full=args.score_backbone_not_full,
        enable_segment_split=args.segment_split,
        segment_split_min_nodes=args.segment_split_min_nodes,
        segment_split_pseudotime_span=args.segment_split_pseudotime_span,
        enable_constrained_pseudotime=args.constrained_pseudotime,
        constrained_mu=args.constrained_mu,
        constrained_eta=args.constrained_eta,
        constrained_laplacian=args.constrained_laplacian,
        constrained_root_anchor=args.constrained_root_anchor,
        constrained_monotone_eps=args.constrained_monotone_eps,
        enable_cmi_e=args.cmi_e,
        lambda_cmi_e=args.lambda_cmi_e,
        lambda_cmi_e_drop=args.lambda_cmi_e_drop,
        lambda_cmi_e_trust=args.lambda_cmi_e_trust,
        cmi_e_n_bins=args.cmi_e_n_bins,
        cmi_e_env_method=args.cmi_e_env_method,
        cmi_e_top_genes=args.cmi_e_top_genes,
        cmi_e_min_valid_edges=args.cmi_e_min_valid_edges,
        cmi_e_use_signature_env=args.cmi_e_use_signature_env,
    )
    roots_df = pd.read_csv(args.roots_csv)
    outdir = legacy.ensure_dir(Path(args.outdir))
    summaries, failures = [], []
    for requested_name, adata_path in _paths_from_args(args):
        dataset = args.dataset_name or requested_name or legacy.dataset_name_from_path(adata_path)
        try:
            legacy.run_one_dataset(
                adata_path=adata_path,
                roots_df=roots_df,
                base_outdir=outdir,
                cfg=cfg,
                dataset_name=dataset,
                dataset_col=args.dataset_col,
                root_col=args.root_col,
                root_specific_nmf_dir=Path(args.root_specific_nmf_dir) if args.root_specific_nmf_dir else None,
                sample_key=args.sample_key,
                graph_mode=args.graph_mode,
                lambda_s=args.lambda_s,
                lambda_x=args.lambda_x,
                skip_spatial_figures=True,
            )
            truth_path = Path(args.truth_pseudotime_csv) if args.truth_pseudotime_csv else None
            if truth_path is None and args.truth_dir:
                truth_dir = Path(args.truth_dir)
                candidates = [
                    truth_dir / f"{dataset}_truth_pseudotime.csv",
                    truth_dir / f"{dataset.removesuffix('_metacell')}_truth_pseudotime.csv",
                ]
                truth_path = next((path for path in candidates if path.exists()), None)
            summary = upgrade_dataset(
                adata_path,
                dataset,
                outdir,
                cfg,
                truth_path,
                args.time_key,
                args.sample_key,
                args.benchmark_mode,
            )
            summaries.append(summary)
            print(f"[DONE] {dataset}: selected={summary['selected_tree_counts']}")
        except Exception as exc:
            failures.append(
                {
                    "dataset": dataset,
                    "adata_path": str(adata_path),
                    "error_message": str(exc),
                    "traceback_short": traceback.format_exc(limit=8),
                }
            )
            print(f"[FAIL] {dataset}: {exc}")
    if summaries:
        pd.DataFrame(
            [
                {
                    "dataset": item["dataset"],
                    "n_obs": item["n_obs"],
                    "n_roots": item["n_roots"],
                    "selected_tree_counts": json.dumps(item["selected_tree_counts"], ensure_ascii=False),
                }
                for item in summaries
            ]
        ).to_csv(outdir / "run_summary_table.csv", index=False)
    if failures:
        pd.DataFrame(failures).to_csv(outdir / "run_failures.csv", index=False)
    elif (outdir / "run_failures.csv").exists():
        (outdir / "run_failures.csv").unlink()
    return 0 if summaries and not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
