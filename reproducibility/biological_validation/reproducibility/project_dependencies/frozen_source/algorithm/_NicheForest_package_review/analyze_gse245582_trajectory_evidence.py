#!/usr/bin/env python
"""Quantitative molecular validation for the GSE245582 trajectory forest.

The analysis uses the final 80-metacell tree, the exact construction-time
cell-to-metacell map, and the 33,172-cell / 2,000-gene source object.

Outputs:
  * spline (GAM-like) pseudotime association with BH FDR;
  * root-specific NMF programs and pseudotime associations;
  * rank-based competitive gene-set enrichment;
  * independent-slice direction reproducibility.

No cell-level p-values are used for the primary pseudotime test. The unit of
analysis is the metacell, which avoids treating cells sharing one inferred
pseudotime as independent observations.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import anndata as ad
import numpy as np
import pandas as pd
from patsy import dmatrix
from scipy import sparse, stats
from scipy.stats import rankdata
from sklearn.decomposition import NMF


GENE_SETS: Dict[str, List[str]] = {
    "Myeloid / phagolysosome": [
        "Lyz2", "Tyrobp", "Ctss", "Ctsb", "Ctsd", "Cd68", "Laptm5", "Fcerg1",
        "Aif1", "Lgals3", "C1qa", "C1qb", "C1qc", "Apoe", "Trem2", "Gpnmb",
    ],
    "M2-like macrophage": [
        "Mrc1", "Cd163", "Msr1", "C1qa", "C1qb", "C1qc", "Apoe", "Trem2",
        "Gpnmb", "Lgmn", "Spp1", "Arg1",
    ],
    "Interferon response": [
        "Isg15", "Ifit1", "Ifit2", "Ifit3", "Mx1", "Stat1", "Irf7", "Rsad2",
        "Oas1a", "Oas2", "Ifitm1", "Ifitm3",
    ],
    "Antigen presentation": [
        "H2-Aa", "H2-Ab1", "H2-Eb1", "Cd74", "B2m", "H2-K1", "H2-D1",
        "Tap1", "Tap2", "Psmb8", "Psmb9",
    ],
    "Effector T / NK": [
        "Cd3d", "Cd3e", "Cd8a", "Nkg7", "Gzmb", "Prf1", "Ifng", "Ccl5",
        "Klrd1", "Klrk1",
    ],
    "Immune checkpoint": [
        "Pdcd1", "Cd274", "Ctla4", "Lag3", "Tigit", "Havcr2", "Tox",
    ],
    "CAF / ECM remodeling": [
        "Col1a1", "Col1a2", "Col3a1", "Dcn", "Lum", "Sparc", "Fn1", "Pdgfra",
        "Acta2", "Cthrc1", "Postn", "Tnc", "Bgn",
    ],
    "Angiogenesis / endothelial": [
        "Pecam1", "Vwf", "Kdr", "Eng", "Esam", "Emcn", "Cdh5", "Klf2",
        "Klf4", "Rbp7", "Ackr1", "Plvap",
    ],
    "EMT / mesenchymal": [
        "Vim", "Snai1", "Snai2", "Zeb1", "Zeb2", "Cdh2", "Fn1", "Epcam",
        "Krt8", "Krt18",
    ],
    "Hypoxia / glycolysis": [
        "Hif1a", "Slc2a1", "Ldha", "Eno1", "Pdk1", "Bnip3", "Pfkfb3",
        "Gapdh", "Aldoa",
    ],
    "Cell-cycle progression": [
        "Mki67", "Top2a", "Pcna", "Ube2c", "Ccnb1", "Ccnb2", "Cenpf",
        "Cdk1", "Birc5",
    ],
}


def bh_fdr(p_values: Sequence[float]) -> np.ndarray:
    p = np.asarray(p_values, dtype=float)
    q = np.full(len(p), np.nan)
    valid = np.isfinite(p)
    if not valid.any():
        return q
    values = p[valid]
    order = np.argsort(values)
    ranked = values[order]
    adjusted = ranked * len(ranked) / np.arange(1, len(ranked) + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    restored = np.empty_like(adjusted)
    restored[order] = np.clip(adjusted, 0, 1)
    q[valid] = restored
    return q


def normalize_gene_name(value: str) -> str:
    return str(value).strip().upper()


def is_housekeeping(gene: str) -> bool:
    upper = normalize_gene_name(gene)
    return (
        upper.startswith("RPL")
        or upper.startswith("RPS")
        or upper.startswith("MT-")
        or upper in {"MALAT1", "ACTB", "GAPDH", "EEF1A1", "FAU", "TMSB4X"}
    )


def exact_mapping(
    cells,
    meta,
    mapping_path: Path,
) -> Tuple[np.ndarray, float]:
    mapping = pd.read_csv(mapping_path, usecols=["cell_id", "metacell"])
    mapping["cell_id"] = mapping["cell_id"].astype(str)
    mapping["metacell"] = mapping["metacell"].astype(str)
    by_cell = mapping.drop_duplicates("cell_id").set_index("cell_id")["metacell"]
    lookup = {str(name): index for index, name in enumerate(meta.obs_names)}
    if "metacell" in meta.obs:
        lookup.update(
            {str(name): index for index, name in enumerate(meta.obs["metacell"].astype(str))}
        )
    names = by_cell.reindex(pd.Index(cells.obs_names.astype(str))).to_numpy()
    indices = np.asarray([lookup.get(str(name), -1) if pd.notna(name) else -1 for name in names])
    return indices.astype(int), float(np.mean(indices >= 0))


def aggregate_metacells(
    cell_x,
    meta_indices: np.ndarray,
    n_meta: int,
) -> Tuple[np.ndarray, np.ndarray]:
    valid = meta_indices >= 0
    rows = meta_indices[valid]
    cols = np.flatnonzero(valid)
    assignment = sparse.csr_matrix(
        (np.ones(len(rows), dtype=np.float32), (rows, cols)),
        shape=(n_meta, len(meta_indices)),
    )
    counts = np.asarray(assignment.sum(axis=1)).ravel()
    summed = assignment @ cell_x
    if sparse.issparse(summed):
        means = summed.multiply(1.0 / np.maximum(counts, 1)[:, None]).toarray()
    else:
        means = np.asarray(summed) / np.maximum(counts, 1)[:, None]
    return np.asarray(means, dtype=np.float64), counts


def root_pseudotime(edges: pd.DataFrame, n_meta: int) -> Dict[int, np.ndarray]:
    result: Dict[int, np.ndarray] = {}
    for root, sub in edges.groupby("root_pos"):
        rows: List[Tuple[int, float]] = []
        for _, record in sub.iterrows():
            if pd.notna(record.get("pseudotime_source")):
                rows.append((int(record["source"]), float(record["pseudotime_source"])))
            if pd.notna(record.get("pseudotime_target")):
                rows.append((int(record["target"]), float(record["pseudotime_target"])))
        frame = pd.DataFrame(rows, columns=["node", "pt"]).groupby("node")["pt"].mean()
        vector = np.full(n_meta, np.nan)
        vector[frame.index.to_numpy(int)] = frame.to_numpy(float)
        mask = np.isfinite(vector)
        lo, hi = np.nanmin(vector[mask]), np.nanmax(vector[mask])
        vector[mask] = (vector[mask] - lo) / (hi - lo) if hi > lo else 0.0
        result[int(root)] = vector
    return result


def vectorized_spearman(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    xr = rankdata(x).astype(float)
    yr = rankdata(y, axis=0).astype(float)
    xr -= xr.mean()
    yr -= yr.mean(axis=0)
    numerator = xr @ yr
    denominator = np.sqrt((xr**2).sum() * (yr**2).sum(axis=0))
    return np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0)


def spline_test(
    expression: np.ndarray,
    pseudotime: np.ndarray,
    genes: Sequence[str],
    root: int,
) -> pd.DataFrame:
    mask = np.isfinite(pseudotime)
    x = pseudotime[mask].astype(float)
    y = expression[mask].astype(float)
    design = np.asarray(
        dmatrix("bs(x, df=4, degree=3, include_intercept=False)", {"x": x})
    )
    null = np.ones((len(x), 1), dtype=float)

    beta_full = np.linalg.lstsq(design, y, rcond=None)[0]
    beta_null = np.linalg.lstsq(null, y, rcond=None)[0]
    rss_full = np.square(y - design @ beta_full).sum(axis=0)
    rss_null = np.square(y - null @ beta_null).sum(axis=0)
    df_num = design.shape[1] - null.shape[1]
    df_den = len(x) - design.shape[1]
    numerator = np.maximum(rss_null - rss_full, 0) / max(df_num, 1)
    denominator = rss_full / max(df_den, 1)
    f_stat = np.divide(
        numerator,
        denominator,
        out=np.zeros_like(numerator),
        where=denominator > 1e-12,
    )
    p_value = stats.f.sf(f_stat, max(df_num, 1), max(df_den, 1))
    rho = vectorized_spearman(x, y)
    early = y[x <= np.quantile(x, 1 / 3)].mean(axis=0)
    late = y[x >= np.quantile(x, 2 / 3)].mean(axis=0)
    table = pd.DataFrame(
        {
            "root_pos": root,
            "gene": list(genes),
            "n_metacells": len(x),
            "spline_F": f_stat,
            "p_value": p_value,
            "spearman_rho": rho,
            "late_minus_early": late - early,
        }
    )
    table["fdr"] = bh_fdr(table["p_value"])
    table["significant"] = (table["fdr"] < 0.05) & (table["spearman_rho"].abs() >= 0.30)
    return table.sort_values(["fdr", "spearman_rho"], ascending=[True, False])


def fit_root_nmf(
    expression: np.ndarray,
    pseudotime: np.ndarray,
    genes: Sequence[str],
    root: int,
    n_components: int = 6,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    mask = np.isfinite(pseudotime)
    nodes = np.flatnonzero(mask)
    x = expression[mask].copy()
    variance = np.var(x, axis=0)
    gene_indices = np.argsort(variance)[::-1][: min(1200, x.shape[1])]
    x = x[:, gene_indices]
    selected_genes = np.asarray(genes, dtype=object)[gene_indices]

    mean = np.mean(x, axis=0)
    x = np.divide(x, mean + 1e-4)
    x = np.clip(x, 0, 12)
    components = min(n_components, max(2, len(nodes) - 2))
    model = NMF(
        n_components=components,
        init="nndsvda",
        random_state=7 + root,
        max_iter=1500,
        tol=1e-5,
    )
    w = model.fit_transform(x)
    h = model.components_
    w_norm = w / (w.sum(axis=1, keepdims=True) + 1e-12)

    program_rows = []
    loading_rows = []
    p_values = []
    correlations = []
    for program in range(components):
        rho, p_value = stats.spearmanr(pseudotime[mask], w_norm[:, program])
        correlations.append(float(rho))
        p_values.append(float(p_value))
    fdr = bh_fdr(p_values)

    for program in range(components):
        order = np.argsort(h[program])[::-1]
        informative = [index for index in order if not is_housekeeping(selected_genes[index])]
        top = informative[:20] if len(informative) >= 10 else list(order[:20])
        program_rows.append(
            {
                "root_pos": root,
                "program_id": program,
                "n_metacells": len(nodes),
                "spearman_rho": correlations[program],
                "p_value": p_values[program],
                "fdr": fdr[program],
                "top_genes": ";".join(map(str, selected_genes[top])),
                "reconstruction_error": float(model.reconstruction_err_),
            }
        )
        for node, score, pt in zip(nodes, w_norm[:, program], pseudotime[mask]):
            loading_rows.append(
                {
                    "root_pos": root,
                    "program_id": program,
                    "node_id": int(node),
                    "pseudotime": float(pt),
                    "program_score": float(score),
                }
            )
    return pd.DataFrame(program_rows), pd.DataFrame(loading_rows)


def rank_enrichment(gam: pd.DataFrame, all_genes: Sequence[str]) -> pd.DataFrame:
    gene_lookup = {normalize_gene_name(g): index for index, g in enumerate(all_genes)}
    rows = []
    for root, sub in gam.groupby("root_pos"):
        rho_by_gene = (
            sub.assign(gene_key=sub["gene"].map(normalize_gene_name))
            .groupby("gene_key")["spearman_rho"]
            .mean()
            .to_dict()
        )
        scores = np.asarray(
            [rho_by_gene.get(normalize_gene_name(gene), np.nan) for gene in all_genes],
            dtype=float,
        )
        for name, genes in GENE_SETS.items():
            indices = sorted(
                {gene_lookup[normalize_gene_name(g)] for g in genes if normalize_gene_name(g) in gene_lookup}
            )
            if len(indices) < 3:
                continue
            mask = np.zeros(len(all_genes), dtype=bool)
            mask[indices] = True
            u_stat, p_value = stats.mannwhitneyu(
                scores[mask], scores[~mask], alternative="two-sided"
            )
            effect = 2 * float(u_stat) / (mask.sum() * (~mask).sum()) - 1
            rows.append(
                {
                    "root_pos": int(root),
                    "gene_set": name,
                    "n_genes_measured": int(mask.sum()),
                    "rank_biserial_effect": effect,
                    "mean_gene_rho": float(np.mean(scores[mask])),
                    "p_value": float(p_value),
                }
            )
    table = pd.DataFrame(rows)
    table["fdr"] = np.nan
    for root, indices in table.groupby("root_pos").groups.items():
        table.loc[indices, "fdr"] = bh_fdr(table.loc[indices, "p_value"])
    return table.sort_values(["root_pos", "fdr"])


def selected_programs(programs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for root, sub in programs.groupby("root_pos"):
        row = sub.iloc[np.argmax(sub["spearman_rho"].abs().to_numpy())].copy()
        rows.append(row)
    return pd.DataFrame(rows).reset_index(drop=True)


def slice_reproducibility(
    cells,
    cell_x,
    meta_indices: np.ndarray,
    root_pt: Dict[int, np.ndarray],
    genes: Sequence[str],
    selected: pd.DataFrame,
) -> pd.DataFrame:
    gene_lookup = {normalize_gene_name(g): i for i, g in enumerate(genes)}
    rows = []
    samples = cells.obs["sample"].astype(str).to_numpy()
    for _, program in selected.iterrows():
        root = int(program["root_pos"])
        top = [
            gene_lookup[normalize_gene_name(g)]
            for g in str(program["top_genes"]).split(";")[:15]
            if normalize_gene_name(g) in gene_lookup
        ]
        if not top:
            continue
        score_matrix = cell_x[:, top]
        score = (
            np.asarray(score_matrix.mean(axis=1)).ravel()
            if sparse.issparse(score_matrix)
            else np.mean(score_matrix, axis=1)
        )
        expected_sign = int(np.sign(float(program["spearman_rho"]))) or 1
        pt_vector = root_pt[root]
        valid = (meta_indices >= 0) & np.isfinite(pt_vector[np.clip(meta_indices, 0, len(pt_vector) - 1)])
        for sample in sorted(pd.unique(samples)):
            mask = valid & (samples == sample)
            frame = pd.DataFrame(
                {
                    "node": meta_indices[mask],
                    "score": score[mask],
                }
            )
            grouped = frame.groupby("node", as_index=False)["score"].mean()
            grouped["pt"] = pt_vector[grouped["node"].to_numpy(int)]
            # The final 80 metacells are distributed over 24 sections, so a
            # section contains only 2-6 metacells.  We use section-level
            # correlation only as a direction-replication check and require at
            # least three independent metacells/positions; the primary FDR
            # inference remains the metacell-level spline test above.
            if len(grouped) < 3 or grouped["pt"].nunique() < 3:
                continue
            rho, p_value = stats.spearmanr(grouped["pt"], grouped["score"])
            rows.append(
                {
                    "root_pos": root,
                    "program_id": int(program["program_id"]),
                    "sample": sample,
                    "n_metacells": len(grouped),
                    "spearman_rho": float(rho),
                    "p_value": float(p_value),
                    "expected_sign": expected_sign,
                    "direction_consistent": bool(np.sign(rho) == expected_sign),
                }
            )
    table = pd.DataFrame(rows)
    if table.empty:
        return pd.DataFrame(
            columns=[
                "root_pos", "program_id", "sample", "n_metacells",
                "spearman_rho", "p_value", "expected_sign",
                "direction_consistent", "fdr_within_root",
            ]
        )
    if not table.empty:
        table["fdr_within_root"] = np.nan
        for root, indices in table.groupby("root_pos").groups.items():
            table.loc[indices, "fdr_within_root"] = bh_fdr(table.loc[indices, "p_value"])
    return table


def evidence_summary(
    gam: pd.DataFrame,
    programs: pd.DataFrame,
    enrichment: pd.DataFrame,
    slices: pd.DataFrame,
) -> pd.DataFrame:
    selected = selected_programs(programs)
    rows = []
    for _, program in selected.iterrows():
        root = int(program["root_pos"])
        gam_sub = gam[gam["root_pos"] == root]
        enrich_sub = enrichment[(enrichment["root_pos"] == root) & (enrichment["fdr"] < 0.10)]
        slice_sub = slices[slices["root_pos"] == root]
        consistent = int(slice_sub["direction_consistent"].sum()) if not slice_sub.empty else 0
        total = len(slice_sub)
        binomial_p = (
            float(stats.binomtest(consistent, total, 0.5, alternative="greater").pvalue)
            if total
            else np.nan
        )
        rows.append(
            {
                "root_pos": root,
                "n_tree_metacells": int(gam_sub["n_metacells"].iloc[0]),
                "n_gam_genes_fdr05_effect03": int(gam_sub["significant"].sum()),
                "selected_nmf_program": int(program["program_id"]),
                "nmf_program_rho": float(program["spearman_rho"]),
                "nmf_program_fdr": float(program["fdr"]),
                "n_enriched_gene_sets_fdr10": len(enrich_sub),
                "top_enriched_gene_sets": "; ".join(enrich_sub["gene_set"].head(3)),
                "n_slices_tested": total,
                "n_slices_direction_consistent": consistent,
                "slice_direction_fraction": consistent / total if total else np.nan,
                "slice_consistency_binomial_p": binomial_p,
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", default=".")
    parser.add_argument(
        "--out-dir",
        default="outputs/paper_figures/publication_submission_final/fig5_validation_data",
    )
    args = parser.parse_args()
    root = Path(args.project_root).resolve()
    out_dir = (root / args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    cell_path = root / "data/GSE245582.h5ad"
    meta_path = (
        root
        / "outputs/final_all7_metacell_trees_20260628/metacell_inputs/GSE245582_metacell.h5ad"
    )
    mapping_path = (
        root
        / "outputs/final_all7_metacell_trees_20260628/metacells/GSE245582/cell_to_metacell.csv"
    )
    tree_dir = (
        root / "outputs/final_all7_metacell_trees_20260628/trees/GSE245582_metacell"
    )

    cells = ad.read_h5ad(cell_path)
    meta = ad.read_h5ad(meta_path)
    edges = pd.read_csv(tree_dir / "refined_root_specific_tree_edges.csv")
    meta_indices, mapping_coverage = exact_mapping(cells, meta, mapping_path)
    cell_x = cells.X.tocsr() if sparse.issparse(cells.X) else np.asarray(cells.X)
    meta_expression, cell_counts = aggregate_metacells(cell_x, meta_indices, meta.n_obs)
    genes = list(map(str, cells.var_names))
    root_pt = root_pseudotime(edges, meta.n_obs)

    gam_tables = []
    program_tables = []
    loading_tables = []
    for root_pos, pseudotime in sorted(root_pt.items()):
        gam_tables.append(spline_test(meta_expression, pseudotime, genes, root_pos))
        programs, loadings = fit_root_nmf(
            meta_expression, pseudotime, genes, root_pos, n_components=6
        )
        program_tables.append(programs)
        loading_tables.append(loadings)

    gam = pd.concat(gam_tables, ignore_index=True)
    programs = pd.concat(program_tables, ignore_index=True)
    loadings = pd.concat(loading_tables, ignore_index=True)
    enrichment = rank_enrichment(gam, genes)
    selected = selected_programs(programs)
    slices = slice_reproducibility(
        cells, cell_x, meta_indices, root_pt, genes, selected
    )
    summary = evidence_summary(gam, programs, enrichment, slices)

    gam.to_csv(out_dir / "pseudotime_spline_gene_tests.csv", index=False, encoding="utf-8-sig")
    programs.to_csv(out_dir / "root_specific_nmf_programs.csv", index=False, encoding="utf-8-sig")
    loadings.to_csv(out_dir / "root_specific_nmf_loadings.csv", index=False, encoding="utf-8-sig")
    enrichment.to_csv(out_dir / "rank_based_gene_set_enrichment.csv", index=False, encoding="utf-8-sig")
    slices.to_csv(out_dir / "slice_reproducibility.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(out_dir / "evidence_summary.csv", index=False, encoding="utf-8-sig")
    np.savez_compressed(
        out_dir / "metacell_expression_and_pseudotime.npz",
        expression=meta_expression,
        genes=np.asarray(genes, dtype=object),
        cell_counts=cell_counts,
        **{f"root_{root}_pseudotime": pt for root, pt in root_pt.items()},
    )
    report = {
        "dataset": "GSE245582",
        "n_cells": int(cells.n_obs),
        "n_genes": int(cells.n_vars),
        "n_metacells": int(meta.n_obs),
        "n_samples": int(cells.obs["sample"].nunique()),
        "exact_mapping_coverage": mapping_coverage,
        "primary_test_unit": "metacell",
        "pseudotime_test": "cubic B-spline full-vs-intercept F test with BH FDR",
        "nmf": "root-specific NMF on variable metacell expression; 6 programs/root",
        "enrichment": "competitive rank-based Mann-Whitney test with BH FDR",
        "replication": "within-slice metacell-aggregated program/pseudotime Spearman correlation",
        "limitations": [
            "Slices are independent tissue sections but not necessarily independent subjects.",
            "The 2,000-gene object is broader than Xenium lung but is not an unfiltered whole transcriptome.",
        ],
    }
    (out_dir / "analysis_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(summary.to_string(index=False))
    print(f"[DONE] quantitative trajectory evidence: {out_dir}")


if __name__ == "__main__":
    main()
