#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compute root-specific NMF program similarity for a fixed-root dataset.

This script does not select roots. It assumes soft_membership.csv already
exists. If the pipeline was run on a sampled subset, pass cell_subset_mapping.csv
so subset node_id values can be mapped back to the original h5ad rows.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import NMF

try:
    import anndata as ad
except Exception:  # pragma: no cover
    ad = None


def read_h5ad(path: Path):
    if ad is None:
        raise ImportError("anndata is required. Install with: pip install anndata")
    return ad.read_h5ad(str(path))


def get_nonnegative_X(adata):
    X = adata.X
    if sparse.issparse(X):
        out = X.tocsr().copy()
        out.data[out.data < 0] = 0
        return out
    out = np.asarray(X, dtype=float)
    out[out < 0] = 0
    return out


def choose_variable_genes(X, gene_names: list[str], max_genes: int) -> tuple[np.ndarray, list[str]]:
    if sparse.issparse(X):
        mean = np.asarray(X.mean(axis=0)).ravel()
        mean_sq = np.asarray(X.power(2).mean(axis=0)).ravel()
        var = mean_sq - mean**2
    else:
        var = np.var(X, axis=0)
    n = min(max_genes, X.shape[1])
    idx = np.argsort(var)[::-1][:n]
    return idx, [gene_names[i] for i in idx]


def parse_membership(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "A_ik" not in df.columns:
        for col in ["membership", "A", "prob"]:
            if col in df.columns:
                df = df.rename(columns={col: "A_ik"})
                break
    if "root_pos" not in df.columns:
        if "root_id" in df.columns:
            df["root_pos"] = pd.factorize(df["root_id"])[0]
        else:
            raise ValueError("membership file must contain root_pos or root_id")
    if "node_id" not in df.columns or "A_ik" not in df.columns:
        raise ValueError("membership file must contain node_id and A_ik")
    if "node_name" not in df.columns:
        df["node_name"] = df["node_id"].astype(str)
    return df


def load_subset_mapping(path: Path | None) -> dict[int, int]:
    """
    Return mapping from subset node id/index to original h5ad row index.

    Compatible column name pairs:
    - subset_index / original_index
    - subset_node_id / original_node_id
    - subset_node_id / original_index
    - subset_index / original_node_id
    - node_id / original_node_id
    - node_id / original_index
    - subset_id / original_id
    """
    if path is None:
        print("[NMF] No subset mapping provided. node_id will be treated as original h5ad row index.")
        return {}

    path = Path(path)
    if not path.exists():
        print(f"[NMF][WARN] subset mapping file not found: {path}. node_id will be treated as original h5ad row index.")
        return {}

    df = pd.read_csv(path)

    candidate_pairs = [
        ("subset_index", "original_index"),
        ("subset_node_id", "original_node_id"),
        ("subset_node_id", "original_index"),
        ("subset_index", "original_node_id"),
        ("node_id", "original_node_id"),
        ("node_id", "original_index"),
        ("subset_id", "original_id"),
    ]

    for subset_col, original_col in candidate_pairs:
        if subset_col in df.columns and original_col in df.columns:
            tmp = df[[subset_col, original_col]].dropna().copy()
            tmp[subset_col] = tmp[subset_col].astype(int)
            tmp[original_col] = tmp[original_col].astype(int)
            print(f"[NMF] Loaded subset mapping using columns: {subset_col} -> {original_col}")
            return dict(zip(tmp[subset_col], tmp[original_col]))

    print(f"[NMF][WARN] No compatible subset mapping columns found in {path}.")
    print(f"[NMF][WARN] Available columns: {list(df.columns)}")
    print("[NMF][WARN] node_id will be treated as original h5ad row index.")
    return {}


def fit_nmf(X_root: np.ndarray, n_programs: int, random_state: int):
    n_cells, n_genes = X_root.shape
    q = min(n_programs, max(2, n_cells - 1), max(2, n_genes - 1))
    model = NMF(n_components=q, init="nndsvda", random_state=random_state, max_iter=800)
    W = model.fit_transform(X_root)
    H = model.components_
    W = W / (W.sum(axis=1, keepdims=True) + 1e-12)
    return W, H, float(model.reconstruction_err_)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--adata", required=True)
    parser.add_argument("--membership", required=True)
    parser.add_argument("--candidate-edges", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--subset-mapping")
    parser.add_argument("--theta-a", type=float, default=0.25)
    parser.add_argument("--n-programs", type=int, default=8)
    parser.add_argument("--top-genes", type=int, default=30)
    parser.add_argument("--max-genes", type=int, default=2000)
    parser.add_argument("--random-state", type=int, default=0)
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    adata = read_h5ad(Path(args.adata))
    X = get_nonnegative_X(adata)
    gene_names = list(map(str, adata.var_names))
    gene_idx, selected_genes = choose_variable_genes(X, gene_names, args.max_genes)
    X_use = X[:, gene_idx] if sparse.issparse(X) else X[:, gene_idx]
    membership = parse_membership(Path(args.membership))
    edges = pd.read_csv(args.candidate_edges)
    subset_to_original = load_subset_mapping(Path(args.subset_mapping) if args.subset_mapping else None)

    program_rows = []
    loading_rows = []
    edge_rows = []
    summary_rows = []

    for root_pos in sorted(membership["root_pos"].unique()):
        sub = membership[membership["root_pos"] == root_pos].copy()
        basin = sub[sub["A_ik"] > args.theta_a].copy()
        if "is_primary" in sub.columns:
            primary = sub[sub["is_primary"].astype(str).isin(["True", "true", "1"])]
            basin = pd.concat([basin, primary], ignore_index=True).drop_duplicates("node_id")
        subset_ids = basin["node_id"].astype(int).to_numpy()
        original_ids = np.asarray([subset_to_original.get(int(i), int(i)) for i in subset_ids], dtype=int)
        valid = (original_ids >= 0) & (original_ids < adata.n_obs)
        subset_ids = subset_ids[valid]
        original_ids = original_ids[valid]

        if len(original_ids) < 10:
            summary_rows.append(
                {
                    "root_pos": root_pos,
                    "n_cells": int(len(original_ids)),
                    "status": "skipped_too_few_cells",
                    "n_programs": 0,
                    "reconstruction_error": np.nan,
                }
            )
            continue

        X_root = X_use[original_ids]
        X_dense = X_root.toarray() if sparse.issparse(X_root) else np.asarray(X_root, dtype=float)
        X_dense[X_dense < 0] = 0
        try:
            W, H, recon = fit_nmf(X_dense, args.n_programs, args.random_state)
        except Exception as exc:
            summary_rows.append(
                {
                    "root_pos": root_pos,
                    "n_cells": int(len(original_ids)),
                    "status": f"failed: {exc}",
                    "n_programs": 0,
                    "reconstruction_error": np.nan,
                }
            )
            continue

        q = H.shape[0]
        for program_id in range(q):
            top_idx = np.argsort(H[program_id])[::-1][: args.top_genes]
            program_rows.append(
                {
                    "root_pos": root_pos,
                    "program_id": program_id,
                    "n_cells": int(len(original_ids)),
                    "top_genes": ";".join(selected_genes[i] for i in top_idx),
                    "reconstruction_error": recon,
                    "program_source": "root_specific_NMF",
                }
            )

        load = pd.DataFrame({"node_id": subset_ids})
        for program_id in range(q):
            load[f"program_{program_id}"] = W[:, program_id]
        load["node_name"] = [str(adata.obs_names[i]) for i in original_ids]
        load["dominant_program"] = np.argmax(W, axis=1)
        for row in load.itertuples(index=False):
            rec = {"root_pos": root_pos, "node_id": int(row.node_id), "node_name": row.node_name}
            for program_id in range(q):
                rec[f"program_{program_id}"] = float(getattr(row, f"program_{program_id}"))
            rec["dominant_program"] = int(row.dominant_program)
            loading_rows.append(rec)

        load_indexed = load.set_index("node_id")[[f"program_{i}" for i in range(q)]]
        for er in edges.itertuples(index=False):
            i = int(er.source)
            j = int(er.target)
            if i not in load_indexed.index or j not in load_indexed.index:
                continue
            vi = load_indexed.loc[i].to_numpy(dtype=float)
            vj = load_indexed.loc[j].to_numpy(dtype=float)
            dist = float(np.linalg.norm(vi - vj))
            edge_rows.append(
                {
                    "root_pos": root_pos,
                    "source": i,
                    "target": j,
                    "source_name": getattr(er, "source_name", str(i)),
                    "target_name": getattr(er, "target_name", str(j)),
                    "S_rootprog_nmf": float(np.exp(-(dist**2))),
                    "S_global": float(getattr(er, "S_global", np.nan)),
                    "d_global": float(getattr(er, "d_global", np.nan)),
                    "rootprog_source": "root_specific_NMF",
                }
            )

        summary_rows.append(
            {
                "root_pos": root_pos,
                "n_cells": int(len(original_ids)),
                "status": "ok",
                "n_programs": int(q),
                "reconstruction_error": recon,
            }
        )

    pd.DataFrame(program_rows).to_csv(outdir / "root_specific_programs.csv", index=False)
    pd.DataFrame(loading_rows).to_csv(outdir / "root_specific_cell_program_loadings.csv", index=False)
    pd.DataFrame(edge_rows).to_csv(outdir / "root_specific_graph_edges.csv", index=False)
    pd.DataFrame(summary_rows).to_csv(outdir / "root_specific_nmf_summary.csv", index=False)
    print(f"[done] wrote root-specific NMF outputs to {outdir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
