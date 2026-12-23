#!/usr/bin/env python
"""Run the preregistered v7.4.10.0 independent relation modules.

This is a post-hoc relation analysis. It never changes formal tree nodes, edges,
roots, memberships, pseudotime, or direction.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import time
from itertools import combinations
from pathlib import Path

import anndata as ad
import networkx as nx
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.spatial import cKDTree
from scipy.stats import binomtest
from scipy.stats import t as student_t


def load_parent(project: Path):
    path = project / "algorithm" / "analysis" / "infer_true_biological_cross_tree_relations_v749.py"
    spec = importlib.util.spec_from_file_location("v749_parent", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def canonical_hash(value: object) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def deep_merge(base: dict, override: dict) -> dict:
    result = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def load_config(project: Path, path: Path) -> dict:
    raw = json.loads((project / path).read_text(encoding="utf-8"))
    if "base_config" not in raw:
        return raw
    base = load_config(project, Path(raw["base_config"]))
    return deep_merge(base, raw.get("overrides", {}))


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def bool_value(value: object) -> bool:
    return str(value).lower() in {"true", "1", "t"}


def bh(values: pd.Series) -> pd.Series:
    p = pd.to_numeric(values, errors="coerce").to_numpy(float)
    q = np.full(len(p), np.nan)
    valid = np.flatnonzero(np.isfinite(p))
    if len(valid):
        order = valid[np.argsort(p[valid], kind="stable")]
        adjusted = p[order] * len(valid) / np.arange(1, len(valid) + 1)
        adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
        q[order] = np.minimum(adjusted, 1.0)
    return pd.Series(q, index=values.index)


def synthetic_gate(cfg: dict) -> pd.DataFrame:
    rng = np.random.default_rng(cfg["random_seeds"]["synthetic"])
    rows = []
    # Architecture tests: same-process pairs and signaling pairs are eligible
    # without using process or collision outcomes as gates.
    rows.append({
        "scenario": "same_process_spatial_convergence_detected_without_distinct_process_gate",
        "pass": cfg["module_architecture"]["collision_convergence"] == "independent_all_unordered_root_pairs",
        "metric": "all unordered root pairs enter collision module",
    })
    n = 800
    exposure = rng.normal(size=n)
    covariate = rng.normal(size=n)
    target = 0.8 * exposure + 0.4 * covariate + rng.normal(scale=0.8, size=n)
    design = np.column_stack([np.ones(n), covariate])
    qmat, _ = np.linalg.qr(design, mode="reduced")
    x = exposure - qmat @ (qmat.T @ exposure)
    y = target - qmat @ (qmat.T @ target)
    beta = float(x @ y / (x @ x))
    rows.append({
        "scenario": "directed_signaling_detected_without_collision",
        "pass": beta > 0.5 and cfg["module_architecture"]["collision_is_not_a_prerequisite_for_signaling"],
        "metric": f"adjusted synthetic beta={beta:.4f}",
    })
    null_target = rng.normal(size=n)
    null_y = null_target - qmat @ (qmat.T @ null_target)
    null_beta = float(x @ null_y / (x @ x))
    rows.append({
        "scenario": "null_signaling_pair_rejected",
        "pass": abs(null_beta) < 0.15,
        "metric": f"adjusted null beta={null_beta:.4f}",
    })
    # A segregated pair should not be called enriched merely because it has a
    # boundary. Random-label expectation produces many more cross edges.
    labels = np.r_[np.zeros(200, dtype=int), np.ones(200, dtype=int)]
    edges = np.column_stack([np.arange(399), np.arange(1, 400)])
    observed = int(np.sum(labels[edges[:, 0]] != labels[edges[:, 1]]))
    null = []
    for _ in range(500):
        perm = rng.permutation(labels)
        null.append(int(np.sum(perm[edges[:, 0]] != perm[edges[:, 1]])))
    p_enrich = (sum(x >= observed for x in null) + 1) / 501
    rows.append({
        "scenario": "null_spatial_pair_rejected",
        "pass": p_enrich > 0.05,
        "metric": f"observed_cross={observed}; enrichment_p={p_enrich:.4f}",
    })
    return pd.DataFrame(rows)


def formal_sets(project: Path, dataset: str) -> dict[str, dict[str, set]]:
    base = project / "NicheForest_v7_4_6_all7_reproduction_bundle" / "reproduced_results_test" / dataset
    detail = pd.read_csv(base / "COMPONENT_DETAIL.csv")
    mst = pd.read_csv(base / "COMPONENT_MST_EDGES.csv")
    result = {}
    for root in sorted(detail.root_cluster.astype(str).unique()):
        node_set: set[int] = set()
        for text in detail.loc[detail.root_cluster.astype(str).eq(root), "node_ids"].astype(str):
            node_set.update(int(x) for x in text.split("|") if x)
        sub = mst.loc[mst.root_cluster.astype(str).eq(root)]
        edge_set = {
            tuple(sorted((int(a), int(b))))
            for a, b in sub[["source", "target"]].itertuples(index=False, name=None)
        }
        result[root] = {"nodes": node_set, "edges": edge_set}
    return result


def jaccard(left: set, right: set) -> float:
    union = left | right
    return len(left & right) / len(union) if union else math.nan


def radius_edges(cells: pd.DataFrame, multiplier: float) -> tuple[np.ndarray, list[dict]]:
    all_edges, audit = [], []
    for section, idx in cells.groupby("_section", sort=False).groups.items():
        ids = np.asarray(list(idx), dtype=int)
        xy = cells.loc[ids, ["spatial_1", "spatial_2"]].to_numpy(float)
        if len(ids) < 4:
            continue
        tree = cKDTree(xy)
        nearest = tree.query(xy, k=2)[0][:, 1]
        radius = float(np.median(nearest) * multiplier)
        pairs = np.asarray(list(tree.query_pairs(radius)), dtype=int)
        if len(pairs):
            all_edges.append(np.column_stack([ids[pairs[:, 0]], ids[pairs[:, 1]]]))
        audit.append({"section": section, "graph": f"radius_{multiplier:g}x_median1nn", "parameter": radius, "n_edges": len(pairs)})
    return (np.vstack(all_edges) if all_edges else np.empty((0, 2), dtype=int)), audit


def knn_edges(cells: pd.DataFrame, k: int) -> tuple[np.ndarray, list[dict]]:
    all_edges, audit = [], []
    for section, idx in cells.groupby("_section", sort=False).groups.items():
        ids = np.asarray(list(idx), dtype=int)
        xy = cells.loc[ids, ["spatial_1", "spatial_2"]].to_numpy(float)
        if len(ids) < 4:
            continue
        kk = min(k + 1, len(ids))
        nn = cKDTree(xy).query(xy, k=kk)[1]
        pairs = np.vstack([
            np.column_stack([np.arange(len(ids)), nn[:, col]])
            for col in range(1, kk)
        ])
        pairs.sort(axis=1)
        pairs = np.unique(pairs[pairs[:, 0] != pairs[:, 1]], axis=0)
        all_edges.append(np.column_stack([ids[pairs[:, 0]], ids[pairs[:, 1]]]))
        audit.append({"section": section, "graph": f"adaptive_knn_k{k}", "parameter": k, "n_edges": len(pairs)})
    return (np.vstack(all_edges) if all_edges else np.empty((0, 2), dtype=int)), audit


def process_class(row: pd.Series, sensitivity: pd.DataFrame) -> str:
    if row.dataset == "xenium_lung" and row.root_a == "C02" and row.root_b == "C08":
        no_prolif = sensitivity.loc[
            sensitivity.analysis.eq("leave_one_program_out")
            & sensitivity.excluded_program.eq("Proliferation")
        ]
        no_anchor = sensitivity.loc[sensitivity.analysis.eq("exclude_exact_anchor_metacells")]
        robust = (
            len(no_prolif) and bool_value(no_prolif.iloc[0].passes_primary_distinct_gate)
            and len(no_anchor) and bool_value(no_anchor.iloc[0].passes_primary_distinct_gate)
        )
        return "cross_process_collision" if robust else "state_distinct_collision"
    if bool_value(row.get("distinct_process_supported", False)):
        return "cross_process_collision"
    return "process_unresolved_trajectory_convergence"


def add_spatial_blocks(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    for axis, source in [("_xb", "spatial_1"), ("_yb", "spatial_2")]:
        result[axis] = result.groupby("_section", sort=False)[source].transform(
            lambda x: pd.qcut(x.rank(method="first"), min(4, x.nunique()), labels=False, duplicates="drop")
            if x.nunique() > 1 else 0
        )
    result["_spatial_block"] = result["_xb"].fillna(0).astype(str) + "|" + result["_yb"].fillna(0).astype(str)
    return result


def pseudotime_map(project: Path, dataset: str) -> dict[int, float]:
    path = (
        project / "outputs" / "CB_figure_v7_4_7_FINAL_legacy_code_rebuild"
        / "06_final_exact_anchor_direction_v3" / dataset / "pseudotime_background_metacell_v3.csv"
    )
    if not path.exists():
        return {}
    table = pd.read_csv(path)
    return dict(zip(table.node_id.astype(int), pd.to_numeric(table.display_pseudotime, errors="coerce")))


class ExpressionCache:
    def __init__(self, a: ad.AnnData, order: np.ndarray):
        self.a = a
        self.order = order
        self.index = {str(g).upper(): i for i, g in enumerate(a.var_names)}
        self.cache: dict[str, np.ndarray] = {}
        if "total_counts" in a.obs:
            self.totals = pd.to_numeric(a.obs["total_counts"], errors="coerce").fillna(0).to_numpy(float)[order]
        elif "transcript_counts" in a.obs:
            self.totals = pd.to_numeric(a.obs["transcript_counts"], errors="coerce").fillna(0).to_numpy(float)[order]
        else:
            matrix = a.X[:]
            self.totals = (
                np.asarray(matrix.sum(axis=1)).ravel()
                if sparse.issparse(matrix)
                else np.asarray(matrix).sum(axis=1)
            )[order]

    def gene(self, name: str) -> np.ndarray:
        key = name.upper()
        if key not in self.cache:
            column = self.index[key]
            layer = self.a.layers["log_normalized"] if "log_normalized" in self.a.layers else self.a.X
            values = layer[:, column]
            values = values.toarray().ravel() if sparse.issparse(values) else np.asarray(values).ravel()
            if "log_normalized" not in self.a.layers:
                values = values[self.order]
                values = np.log1p(values / np.maximum(self.totals, 1.0) * 1e4)
            else:
                values = values[self.order]
            self.cache[key] = values.astype(np.float32)
        return self.cache[key]

    def complex(self, value: str) -> np.ndarray:
        names = [x.upper() for x in str(value).split("_")]
        return np.min(np.column_stack([self.gene(x) for x in names]), axis=1)

    def measured(self, value: str) -> bool:
        return all(x.upper() in self.index for x in str(value).split("_"))


def design_matrix(
    cells: pd.DataFrame,
    ids: np.ndarray,
    include_spatial_block_fixed_effect: bool = True,
) -> np.ndarray:
    numeric = pd.DataFrame(index=cells.index)
    numeric["pseudotime"] = pd.to_numeric(cells.get("_formal_pseudotime", 0), errors="coerce").fillna(0)
    for out, source in [("depth", "total_counts"), ("cell_area", "cell_area"), ("nucleus_area", "nucleus_area")]:
        numeric[out] = np.log1p(pd.to_numeric(cells[source], errors="coerce").fillna(0)) if source in cells else 0.0
    categorical_columns = ["_compartment", "_section"]
    if include_spatial_block_fixed_effect:
        categorical_columns.append("_spatial_block")
    categorical = pd.get_dummies(
        cells[categorical_columns].astype(str),
        drop_first=True,
        dtype=float,
    )
    matrix = np.column_stack([
        np.ones(len(cells)),
        numeric.to_numpy(float),
        categorical.to_numpy(float),
    ])
    matrix = matrix[ids]
    keep = np.nanstd(matrix, axis=0) > 1e-12
    keep[0] = True
    return matrix[:, keep]


def molecular_dataset(
    parent,
    project: Path,
    dataset: str,
    roots: list[str],
    cells: pd.DataFrame,
    edges: np.ndarray,
    cfg: dict,
    lr: pd.DataFrame,
    signed: pd.DataFrame,
    program_audit: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    path = project / "data" / "raw_cell_dense_embedding_bundle" / dataset / "raw_cells.h5ad"
    a = ad.read_h5ad(path, backed="r")
    lookup = {str(v): i for i, v in enumerate(a.obs_names)}
    order = cells.cell_id.astype(str).map(lookup)
    if order.isna().any():
        a.file.close()
        return pd.DataFrame(), pd.DataFrame([{"dataset": dataset, "status": "CELL_ID_UNIVERSE_MISMATCH"}])
    cache = ExpressionCache(a, order.astype(int).to_numpy())
    resource = lr.loc[lr.resource.eq(parent.species_resource(dataset))].copy()
    resource["ligand"] = resource.source_genesymbol.astype(str).str.upper()
    resource["receptor"] = resource.target_genesymbol.astype(str).str.upper()
    resource = resource.loc[
        resource.ligand.map(cache.measured) & resource.receptor.map(cache.measured)
    ].drop_duplicates(["ligand", "receptor"])
    signed2 = signed.dropna(subset=["source_genesymbol", "target_genesymbol"]).copy()
    signed2["ligand"] = signed2.source_genesymbol.astype(str).str.upper()
    signed2["receptor"] = signed2.target_genesymbol.astype(str).str.upper()
    signed2 = signed2.loc[signed2.consensus_direction.astype(str).str.lower().isin(["true", "1", "t"])]
    resource = resource.merge(
        signed2[["ligand", "receptor", "consensus_stimulation", "consensus_inhibition", "references"]]
        .drop_duplicates(["ligand", "receptor"]),
        on=["ligand", "receptor"],
        how="left",
    )
    adjacency = sparse.csr_matrix(
        (np.ones(2 * len(edges)), (np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]])),
        shape=(len(cells), len(cells)),
    )
    labels = cells.root_index.to_numpy()
    testable = program_audit.loc[
        (program_audit.dataset == dataset) & program_audit.program_testable.astype(str).str.lower().eq("true"),
        "program",
    ].tolist()
    rows, diagnostics = [], []
    main_fraction = float(cfg["directed_signaling"]["main_expression_fraction"])
    min_positive = int(cfg["directed_signaling"]["minimum_positive_cells_per_gene"])
    block_mode = "spatial_block" in str(
        cfg["directed_signaling"].get("inference_unit", "")
    ).lower().replace("-", "_")
    bootstrap_runs = int(cfg["directed_signaling"]["bootstrap_runs"])
    minimum_block_cells = int(cfg["directed_signaling"].get("minimum_cells_per_spatial_block", 5))
    minimum_blocks = int(cfg["directed_signaling"].get("minimum_independent_spatial_blocks", 8))
    rng = np.random.default_rng(
        cfg["random_seeds"]["molecular_bootstrap"] + parent.DATASETS.index(dataset) * 1000
    )
    for source_index, source_root in enumerate(roots):
        source_mask = labels == source_index
        for target_index, target_root in enumerate(roots):
            if source_index == target_index:
                continue
            receiver_ids = np.flatnonzero(labels == target_index)
            if len(receiver_ids) < cfg["directed_signaling"]["minimum_receiver_cells"]:
                continue
            design = design_matrix(
                cells,
                receiver_ids,
                include_spatial_block_fixed_effect=not block_mode,
            )
            qmat, _ = np.linalg.qr(design, mode="reduced")
            program_residuals = {}
            program_genes = {}
            for program in testable:
                genes = [g for g in parent.PROGRAMS[program] if g.upper() in cache.index]
                if len(genes) < cfg["directed_signaling"]["minimum_target_program_genes"]:
                    continue
                y = np.mean(np.column_stack([cache.gene(g)[receiver_ids] for g in genes]), axis=1)
                program_residuals[program] = y - qmat @ (qmat.T @ y)
                program_genes[program] = {g.upper() for g in genes}
            block_text = (
                cells.loc[receiver_ids, "_section"].astype(str)
                + "|" + cells.loc[receiver_ids, "_spatial_block"].astype(str)
            )
            block_codes, block_names = pd.factorize(block_text, sort=True)
            block_counts = np.bincount(block_codes)
            valid_blocks = np.flatnonzero(block_counts >= minimum_block_cells)
            receiver_sections = cells.loc[receiver_ids, "_section"].astype(str).to_numpy()
            block_sections = np.asarray(
                [
                    receiver_sections[np.flatnonzero(block_codes == i)[0]]
                    for i in valid_blocks
                ]
            )

            def block_means(values: np.ndarray) -> np.ndarray:
                sums = np.bincount(block_codes, weights=values, minlength=len(block_counts))
                return sums[valid_blocks] / block_counts[valid_blocks]
            for item in resource.itertuples(index=False):
                ligand = cache.complex(item.ligand)
                receptor = cache.complex(item.receptor)
                ligand_frac = float(np.mean(ligand[source_mask] > 0))
                receptor_frac = float(np.mean(receptor[receiver_ids] > 0))
                ligand_positive = int(np.sum(ligand[source_mask] > 0))
                receptor_positive = int(np.sum(receptor[receiver_ids] > 0))
                diagnostics.append({
                    "dataset": dataset,
                    "direction": f"{source_root}->{target_root}",
                    "ligand": item.ligand,
                    "receptor": item.receptor,
                    "ligand_fraction": ligand_frac,
                    "receptor_fraction": receptor_frac,
                    "pass_5pct": ligand_frac >= 0.05 and receptor_frac >= 0.05,
                    "pass_10pct": ligand_frac >= 0.10 and receptor_frac >= 0.10,
                    "pass_15pct": ligand_frac >= 0.15 and receptor_frac >= 0.15,
                    "ligand_positive_cells": ligand_positive,
                    "receptor_positive_cells": receptor_positive,
                })
                if (
                    ligand_frac < main_fraction or receptor_frac < main_fraction
                    or ligand_positive < min_positive or receptor_positive < min_positive
                ):
                    continue
                neighbor_ligand = adjacency @ (ligand * source_mask)
                source_degree = np.asarray(adjacency @ source_mask.astype(float)).ravel()
                exposure = (neighbor_ligand / np.maximum(source_degree, 1.0) * receptor)[receiver_ids]
                x = exposure - qmat @ (qmat.T @ exposure)
                xx = float(x @ x)
                if xx <= 1e-12:
                    continue
                for program, y in program_residuals.items():
                    lr_genes = {
                        *[g.upper() for g in str(item.ligand).split("_")],
                        *[g.upper() for g in str(item.receptor).split("_")],
                    }
                    if (
                        cfg["directed_signaling"].get("exclude_lr_target_program_gene_overlap", False)
                        and (lr_genes & program_genes[program])
                    ):
                        continue
                    if block_mode:
                        if len(valid_blocks) < minimum_blocks:
                            continue
                        fit_x, fit_y = block_means(x), block_means(y)
                        section_meta = (
                            cfg["directed_signaling"].get("replicate_inference")
                            == "section_effect_meta_analysis"
                        )
                        if section_meta:
                            section_betas = []
                            minimum_section_blocks = int(
                                cfg["directed_signaling"].get(
                                    "minimum_spatial_blocks_per_section", 4
                                )
                            )
                            for section in sorted(set(block_sections)):
                                use = np.flatnonzero(block_sections == section)
                                if len(use) < minimum_section_blocks:
                                    continue
                                sx = fit_x[use] - fit_x[use].mean()
                                sy = fit_y[use] - fit_y[use].mean()
                                sxx = float(sx @ sx)
                                if sxx > 1e-12:
                                    section_betas.append(float(sx @ sy / sxx))
                            section_betas = np.asarray(section_betas, dtype=float)
                            if len(section_betas) < int(
                                cfg["directed_signaling"].get(
                                    "minimum_independent_sections", 2
                                )
                            ):
                                continue
                            beta = float(section_betas.mean())
                            df = len(section_betas) - 1
                            se = float(section_betas.std(ddof=1) / math.sqrt(len(section_betas)))
                            stat = beta / se if se > 0 else math.nan
                            pvalue = (
                                float(2 * student_t.sf(abs(stat), df))
                                if np.isfinite(stat) else math.nan
                            )
                            sample = rng.integers(
                                0,
                                len(section_betas),
                                size=(bootstrap_runs, len(section_betas)),
                            )
                            boot_beta = section_betas[sample].mean(axis=1)
                            sign_recurrence = float(
                                np.mean(np.sign(boot_beta) == np.sign(beta))
                            )
                            n_units = len(fit_y)
                            n_sections = len(section_betas)
                        else:
                            fit_x = fit_x - fit_x.mean()
                            fit_y = fit_y - fit_y.mean()
                            fit_xx = float(fit_x @ fit_x)
                            if fit_xx <= 1e-12:
                                continue
                            beta = float(fit_x @ fit_y / fit_xx)
                            residual = fit_y - beta * fit_x
                            df = max(len(fit_y) - 2, 1)
                            se = math.sqrt(
                                max(float(residual @ residual) / df / fit_xx, 0.0)
                            )
                            stat = beta / se if se > 0 else math.nan
                            pvalue = (
                                float(2 * student_t.sf(abs(stat), df))
                                if np.isfinite(stat) else math.nan
                            )
                            sample = rng.integers(
                                0, len(fit_x), size=(bootstrap_runs, len(fit_x))
                            )
                            boot_x, boot_y = fit_x[sample], fit_y[sample]
                            denominator = np.sum(boot_x * boot_x, axis=1)
                            boot_beta = np.divide(
                                np.sum(boot_x * boot_y, axis=1),
                                denominator,
                                out=np.zeros(bootstrap_runs),
                                where=denominator > 1e-12,
                            )
                            sign_recurrence = float(
                                np.mean(np.sign(boot_beta) == np.sign(beta))
                            )
                            n_units = len(fit_y)
                            n_sections = 1
                    else:
                        fit_x, fit_y, fit_xx = x, y, xx
                        beta = float(fit_x @ fit_y / fit_xx)
                        residual = fit_y - beta * fit_x
                        df = max(len(fit_y) - design.shape[1] - 1, 1)
                        sign_recurrence = math.nan
                        n_units = len(fit_y)
                        n_sections = (
                            cells.loc[receiver_ids, "_section"].astype(str).nunique()
                        )
                        se = math.sqrt(
                            max(float(residual @ residual) / df / fit_xx, 0.0)
                        )
                        stat = beta / se if se > 0 else math.nan
                        pvalue = (
                            float(2 * student_t.sf(abs(stat), df))
                            if np.isfinite(stat) else math.nan
                        )
                    rows.append({
                        "dataset": dataset,
                        "tree_A": source_root,
                        "tree_B": target_root,
                        "relation_direction": f"{source_root}->{target_root}",
                        "source_ligand": item.ligand,
                        "target_receptor": item.receptor,
                        "target_program": program,
                        "target_effect_beta": beta,
                        "target_effect_pvalue": pvalue,
                        "n_receiver_cells": len(receiver_ids),
                        "n_independent_spatial_blocks": n_units if block_mode else math.nan,
                        "n_independent_sections": n_sections,
                        "bootstrap_sign_recurrence": sign_recurrence,
                        "ligand_fraction": ligand_frac,
                        "receptor_fraction": receptor_frac,
                        "omnipath_stimulation_compatible": bool_value(getattr(item, "consensus_stimulation", False)),
                        "omnipath_inhibition_compatible": bool_value(getattr(item, "consensus_inhibition", False)),
                        "references": getattr(item, "references", ""),
                    })
    a.file.close()
    return pd.DataFrame(rows), pd.DataFrame(diagnostics)


def proliferation_audit(parent, project: Path, cells: pd.DataFrame, roots: list[str], weights: np.ndarray, interface_ids: set[int]) -> pd.DataFrame:
    dataset = "xenium_lung"
    if "C02" not in roots or "C08" not in roots:
        return pd.DataFrame()
    a = ad.read_h5ad(project / "data" / "raw_cell_dense_embedding_bundle" / dataset / "raw_cells.h5ad", backed="r")
    obs_lookup = {str(v): i for i, v in enumerate(a.obs_names)}
    order = cells.cell_id.astype(str).map(obs_lookup).astype(int).to_numpy()
    cache = ExpressionCache(a, order)
    genes = [g for g in parent.PROGRAMS["Proliferation"] if g.upper() in cache.index]
    anchors = pd.read_csv(
        project / "NicheForest_v7_4_6_all7_reproduction_bundle" / "reproduced_results_test"
        / dataset / "ROOT_ANCHOR_SETS.csv"
    )
    anchor_names = {
        parent.norm_mc(x)
        for x in anchors.loc[
            anchors.root_cluster.isin(["C02", "C08"]), "anchor_metacell"
        ].astype(str)
    }
    cell_metacells = cells.metacell.map(parent.norm_mc)
    scenarios = {
        "all_root_dominant_cells": np.ones(len(cells), dtype=bool),
        "exclude_interface_cells": ~cells.index.isin(interface_ids),
        "exclude_exact_anchor_cells": ~cell_metacells.isin(anchor_names).to_numpy(),
        "exclude_interface_and_anchor_cells": (
            ~cells.index.isin(interface_ids) & ~cell_metacells.isin(anchor_names).to_numpy()
        ),
    }
    labels = cells.root_index.to_numpy()
    ia, ib = roots.index("C02"), roots.index("C08")
    rows = []
    for scenario, allowed in scenarios.items():
        diffs = []
        for gene in genes:
            values = cache.gene(gene)
            left = values[(labels == ia) & allowed]
            right = values[(labels == ib) & allowed]
            diff = float(np.mean(left) - np.mean(right))
            diffs.append(diff)
            rows.append({
                "scenario": scenario,
                "gene": gene,
                "n_C02": len(left),
                "n_C08": len(right),
                "mean_C02": float(np.mean(left)),
                "mean_C08": float(np.mean(right)),
                "C02_minus_C08": diff,
                "n_measured_proliferation_genes": len(genes),
            })
        direction = np.sign(np.nanmean(diffs)) if diffs else 0
        consistent = sum(np.sign(x) == direction and x != 0 for x in diffs)
        rows.append({
            "scenario": scenario,
            "gene": "__SUMMARY__",
            "n_C02": int(np.sum((labels == ia) & allowed)),
            "n_C08": int(np.sum((labels == ib) & allowed)),
            "mean_C02": math.nan,
            "mean_C08": math.nan,
            "C02_minus_C08": float(np.nanmean(diffs)) if diffs else math.nan,
            "n_measured_proliferation_genes": len(genes),
            "n_direction_consistent_genes": consistent,
            "multi_gene_support": len(genes) >= 3 and consistent >= 2,
        })
    a.file.close()
    return pd.DataFrame(rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, default=Path.cwd())
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("algorithm/analysis/v7_4_10_0_independent_relation_modules_candidate_config.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/v7_4_10_0_independent_relation_modules_candidate"),
    )
    args = parser.parse_args()
    project = args.project.resolve()
    output = (project / args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    cfg = load_config(project, args.config)
    cfg_hash = canonical_hash(cfg)
    lock = {
        "config_sha256": cfg_hash,
        "locked_before_new_relation_outcomes": True,
        "config": cfg,
    }
    (output / "LOCKED_METHOD.json").write_text(json.dumps(lock, ensure_ascii=False, indent=2), encoding="utf-8")
    start = time.time()
    parent = load_parent(project)
    synthetic = synthetic_gate(cfg)
    synthetic.to_csv(output / "SYNTHETIC_GATE.csv", index=False)
    if not synthetic["pass"].all():
        (output / "RUN_STATUS.json").write_text(json.dumps({
            "status": "BLOCKED_SYNTHETIC_GATE",
            "config_sha256": cfg_hash,
        }, indent=2), encoding="utf-8")
        print("[FINAL] BLOCKED_INPUT_OR_NUMERICAL_FAILURE")
        return 2

    prior = project / "data" / "external_prior_knowledge"
    lr_path = prior / "liana_omni_resource_frozen_20260729.csv"
    signed_path = prior / "omnipath_signed_interactions_20260729.tsv"
    lr = pd.read_csv(lr_path)
    signed = pd.read_csv(signed_path, sep="\t", on_bad_lines="skip")
    input_audit, programs = parent.input_audit(project, lr)
    input_audit.to_csv(output / "ALL7_INPUT_AND_LR_COVERAGE_AUDIT.csv", index=False)
    programs.to_csv(output / "ALL7_TARGET_PROGRAM_COVERAGE.csv", index=False)
    process = pd.read_csv(
        project / "outputs" / "v7_4_8_0_truth_first_cross_tree_relation_audit"
        / "ALL7_PROCESS_DISTINCTNESS_CURRENT_ROOTS.csv"
    )
    sensitivity = pd.read_csv(
        project / "outputs" / "v7_4_9_1_pre_freeze_robustness_audit"
        / "C02_C08_PROCESS_LEAVE_ONE_CHANNEL_OUT.csv"
    )

    pair_rows, graph_rows, contexts = [], [], {}
    for dataset in parent.DATASETS:
        _, roots, weights, lookup = parent.root_inputs(project, dataset)
        cells, cell_weights = parent.load_cells(project, dataset, roots, weights, lookup)
        cells = add_spatial_blocks(cells)
        cells["_formal_pseudotime"] = cells.node_id.map(pseudotime_map(project, dataset)).fillna(0.0)
        edges, density, graph_audit = parent.delaunay_edges(
            cells, cfg["collision_convergence"].get("minimum_cells_per_section", 4)
        )
        graph_audit.insert(0, "dataset", dataset)
        graph_audit.insert(1, "graph", "primary_delaunay")
        graph_rows.append(graph_audit)
        strata = parent.permutation_strata(cells, density, {
            "contact_null": {
                "minimum_stratum_size": cfg["collision_convergence"]["minimum_stratum_size"]
            }
        })
        obs, mean, sd, p = parent.contact_test(
            cells.root_index.to_numpy(),
            edges,
            strata,
            len(roots),
            cfg["collision_convergence"]["pair_null_permutations"],
            cfg["random_seeds"]["pair_null"] + parent.DATASETS.index(dataset) * 100,
        )
        sets = formal_sets(project, dataset)
        for ia, ib in combinations(range(len(roots)), 2):
            ra, rb = roots[ia], roots[ib]
            pair_rows.append({
                "dataset": dataset,
                "root_a": ra,
                "root_b": rb,
                "observed_cross_edges": obs[ia, ib],
                "null_mean": mean[ia, ib],
                "null_sd": sd[ia, ib],
                "contact_z": (obs[ia, ib] - mean[ia, ib]) / sd[ia, ib] if sd[ia, ib] > 0 else math.nan,
                "contact_pvalue": p[ia, ib],
                "formal_node_jaccard": jaccard(sets[ra]["nodes"], sets[rb]["nodes"]),
                "formal_mst_edge_jaccard": jaccard(sets[ra]["edges"], sets[rb]["edges"]),
                "exact_duplicate_formal_nodes": sets[ra]["nodes"] == sets[rb]["nodes"],
                "exact_duplicate_formal_mst_edges": sets[ra]["edges"] == sets[rb]["edges"],
            })
        contexts[dataset] = {
            "roots": roots,
            "weights": weights,
            "lookup": lookup,
            "cells": cells,
            "cell_weights": cell_weights,
            "edges": edges,
            "strata": strata,
            "sets": sets,
        }
    pairs = pd.DataFrame(pair_rows)
    pairs["contact_qvalue_all20"] = bh(pairs.contact_pvalue)
    pairs.to_csv(output / "ALL7_COLLISION_PAIR_TESTS.csv", index=False)
    pd.concat(graph_rows, ignore_index=True).to_csv(output / "ALL7_PRIMARY_GRAPH_AUDIT.csv", index=False)

    interface_frames = []
    for pair in pairs.loc[pairs.contact_qvalue_all20 <= cfg["collision_convergence"]["pair_q_max"]].itertuples(index=False):
        ctx = contexts[pair.dataset]
        roots, cells = ctx["roots"], ctx["cells"]
        ia, ib = roots.index(pair.root_a), roots.index(pair.root_b)
        interfaces = parent.interface_table(
            pair.dataset, pair.root_a, pair.root_b, ia, ib,
            cells.root_index.to_numpy(), ctx["edges"], cells,
            cfg["collision_convergence"]["bootstrap_runs"],
            cfg["collision_convergence"]["bootstrap_cell_fraction"],
            cfg["random_seeds"]["bootstrap"] + len(interface_frames),
        )
        interfaces = parent.local_interface_test(
            interfaces, cells.root_index.to_numpy(), ctx["edges"], ctx["strata"], ia, ib,
            cfg["collision_convergence"]["pair_null_permutations"],
            cfg["random_seeds"]["interface_null"] + len(interface_frames) * 10,
        )
        if len(interfaces):
            interfaces["contact_qvalue_all20"] = pair.contact_qvalue_all20
            interfaces["exact_duplicate_formal_nodes"] = pair.exact_duplicate_formal_nodes
            interfaces["exact_duplicate_formal_mst_edges"] = pair.exact_duplicate_formal_mst_edges
            for idx, row in interfaces.iterrows():
                ids = set(int(x) for x in str(row.cell_indices).split("|") if x)
                labels = cells.root_index.to_numpy()
                interfaces.loc[idx, "noninterface_cells_root_a"] = int(np.sum((labels == ia) & ~cells.index.isin(ids)))
                interfaces.loc[idx, "noninterface_cells_root_b"] = int(np.sum((labels == ib) & ~cells.index.isin(ids)))
            interfaces["convergence_supported"] = (
                (interfaces.cluster_mass_fwer_pvalue <= cfg["collision_convergence"]["interface_fwer_p_max"])
                & (interfaces.bootstrap_recurrence >= cfg["collision_convergence"]["minimum_recurrence"])
                & ~interfaces.exact_duplicate_formal_nodes.astype(bool)
                & ~interfaces.exact_duplicate_formal_mst_edges.astype(bool)
                & (interfaces.noninterface_cells_root_a >= cfg["collision_convergence"]["minimum_noninterface_cells_per_root"])
                & (interfaces.noninterface_cells_root_b >= cfg["collision_convergence"]["minimum_noninterface_cells_per_root"])
            )
            process_row = process.loc[
                (process.dataset == pair.dataset)
                & (process.root_a == pair.root_a)
                & (process.root_b == pair.root_b)
            ]
            if process_row.empty:
                process_row = process.loc[
                    (process.dataset == pair.dataset)
                    & (process.root_a == pair.root_b)
                    & (process.root_b == pair.root_a)
                ]
            cls = process_class(process_row.iloc[0], sensitivity) if len(process_row) else "process_unresolved_trajectory_convergence"
            interfaces["process_subclass"] = np.where(interfaces.convergence_supported, cls, "not_supported")
            interfaces["formal_relation_label"] = np.where(
                interfaces.convergence_supported,
                "statistically_supported_root_conditioned_spatial_convergence_interface",
                "not_supported",
            )
        interface_frames.append(interfaces)
    interfaces = pd.concat(interface_frames, ignore_index=True) if interface_frames else pd.DataFrame()
    interfaces.to_csv(output / "ALL7_COLLISION_CONVERGENCE_INTERFACES.csv", index=False)

    supported_pairs = (
        interfaces.loc[interfaces.convergence_supported.astype(bool), ["dataset", "tree_A", "tree_B"]]
        .drop_duplicates() if len(interfaces) else pd.DataFrame(columns=["dataset", "tree_A", "tree_B"])
    )
    multiscale_rows, multiscale_audit = [], []
    for rec in supported_pairs.itertuples(index=False):
        ctx = contexts[rec.dataset]
        graphs = []
        edges, audit = knn_edges(ctx["cells"], cfg["multiscale_spatial_sensitivity"]["adaptive_knn_k"])
        graphs.append(("adaptive_knn_k6", edges))
        multiscale_audit.extend({"dataset": rec.dataset, **x} for x in audit)
        for multiplier in cfg["multiscale_spatial_sensitivity"]["radius_multipliers_of_within_section_median_1nn"]:
            edges, audit = radius_edges(ctx["cells"], float(multiplier))
            graphs.append((f"radius_{multiplier:g}x_median1nn", edges))
            multiscale_audit.extend({"dataset": rec.dataset, **x} for x in audit)
        ia, ib = ctx["roots"].index(rec.tree_A), ctx["roots"].index(rec.tree_B)
        for graph_name, edges in graphs:
            obs, mean, sd, p = parent.contact_test(
                ctx["cells"].root_index.to_numpy(), edges, ctx["strata"], len(ctx["roots"]),
                cfg["multiscale_spatial_sensitivity"]["permutations"],
                cfg["random_seeds"]["multiscale"] + len(multiscale_rows),
            )
            multiscale_rows.append({
                "dataset": rec.dataset, "root_a": rec.tree_A, "root_b": rec.tree_B,
                "graph": graph_name, "n_edges": len(edges),
                "observed_cross_edges": obs[ia, ib], "null_mean": mean[ia, ib],
                "null_sd": sd[ia, ib],
                "z": (obs[ia, ib] - mean[ia, ib]) / sd[ia, ib] if sd[ia, ib] > 0 else math.nan,
                "pvalue": p[ia, ib],
            })
    multiscale = pd.DataFrame(multiscale_rows)
    if len(multiscale):
        multiscale["qvalue_within_graph"] = multiscale.groupby("graph", group_keys=False).pvalue.apply(bh)
    multiscale.to_csv(output / "SUPPORTED_CONVERGENCE_MULTISCALE_GRAPH_SENSITIVITY.csv", index=False)
    pd.DataFrame(multiscale_audit).to_csv(output / "MULTISCALE_GRAPH_CONSTRUCTION_AUDIT.csv", index=False)

    c02_rows = []
    c02_interface_ids: set[int] = set()
    if len(interfaces):
        c02 = interfaces.loc[
            interfaces.dataset.eq("xenium_lung")
            & interfaces.tree_A.eq("C02")
            & interfaces.tree_B.eq("C08")
            & interfaces.convergence_supported.astype(bool)
        ]
        if len(c02):
            c02_interface_ids = set(int(x) for x in str(c02.iloc[0].cell_indices).split("|") if x)
    ctx = contexts["xenium_lung"]
    ia, ib = ctx["roots"].index("C02"), ctx["roots"].index("C08")
    if c02_interface_ids:
        ids = np.asarray(sorted(c02_interface_ids), dtype=int)
        wa, wb = ctx["cell_weights"][ids, ia], ctx["cell_weights"][ids, ib]
        c02_rows.append({
            "dataset": "xenium_lung", "root_a": "C02", "root_b": "C08",
            "n_interface_cells": len(ids),
            "mean_soft_min_over_max": float(np.mean(np.minimum(wa, wb) / np.maximum(np.maximum(wa, wb), 1e-12))),
            "fraction_both_membership_positive": float(np.mean((wa > 0) & (wb > 0))),
            "formal_node_jaccard": jaccard(ctx["sets"]["C02"]["nodes"], ctx["sets"]["C08"]["nodes"]),
            "formal_mst_edge_jaccard": jaccard(ctx["sets"]["C02"]["edges"], ctx["sets"]["C08"]["edges"]),
            "exact_duplicate_nodes": ctx["sets"]["C02"]["nodes"] == ctx["sets"]["C08"]["nodes"],
            "exact_duplicate_edges": ctx["sets"]["C02"]["edges"] == ctx["sets"]["C08"]["edges"],
        })
    pd.DataFrame(c02_rows).to_csv(output / "C02_C08_STRUCTURAL_NONREDUNDANCY_AUDIT.csv", index=False)
    proliferation_audit(
        parent, project, ctx["cells"], ctx["roots"], ctx["cell_weights"], c02_interface_ids
    ).to_csv(output / "C02_C08_PROLIFERATION_MULTI_GENE_AUDIT.csv", index=False)

    molecular_frames, diagnostic_frames = [], []
    for dataset in parent.DATASETS:
        ctx = contexts[dataset]
        tests, diag = molecular_dataset(
            parent, project, dataset, ctx["roots"], ctx["cells"], ctx["edges"],
            cfg, lr, signed, programs,
        )
        molecular_frames.append(tests)
        diagnostic_frames.append(diag)
    molecular = pd.concat(molecular_frames, ignore_index=True) if molecular_frames else pd.DataFrame()
    diagnostics = pd.concat(diagnostic_frames, ignore_index=True) if diagnostic_frames else pd.DataFrame()
    diagnostics.to_csv(output / "ALL7_LR_EXPRESSION_SENSITIVITY.csv", index=False)
    if len(molecular):
        molecular["target_effect_qvalue_all7"] = bh(molecular.target_effect_pvalue)
        molecular["lr_evidence_class"] = "insufficient_evidence"
        passed = molecular.target_effect_qvalue_all7 <= cfg["directed_signaling"]["effect_q_max"]
        if "spatial_block" in str(
            cfg["directed_signaling"].get("inference_unit", "")
        ).lower().replace("-", "_"):
            passed &= (
                molecular.bootstrap_sign_recurrence
                >= cfg["directed_signaling"]["minimum_sign_recurrence"]
            )
        molecular.loc[passed, "lr_evidence_class"] = "supporting_lr_candidate"
        molecular["evidence_scope"] = np.where(
            molecular.lr_evidence_class.eq("insufficient_evidence"),
            "tested_not_supported",
            "static_spatial_association_not_causal",
        )
    molecular.to_csv(output / "ALL7_INDEPENDENT_DIRECTED_SIGNALING_TESTS.csv", index=False)

    relation_rows = []
    if len(molecular):
        for keys, group in molecular.groupby(
            ["dataset", "relation_direction", "tree_A", "tree_B", "target_program"],
            sort=False,
        ):
            best = group.loc[group.target_effect_pvalue.idxmin()]
            n_lr = len(group)
            n_positive = int((group.target_effect_beta > 0).sum())
            n_negative = int((group.target_effect_beta < 0).sum())
            dominant_positive = n_positive >= n_negative
            majority = max(n_positive, n_negative)
            sign_p = float(binomtest(majority, n_positive + n_negative, 0.5, alternative="greater").pvalue)
            compatible = (
                group.omnipath_stimulation_compatible.astype(bool)
                if dominant_positive
                else group.omnipath_inhibition_compatible.astype(bool)
            )
            relation_rows.append({
                "dataset": keys[0],
                "relation_direction": keys[1],
                "tree_A": keys[2],
                "tree_B": keys[3],
                "target_program": keys[4],
                "n_tested_lr": n_lr,
                "n_positive_lr_effects": n_positive,
                "n_negative_lr_effects": n_negative,
                "dominant_effect_sign": "positive" if dominant_positive else "negative",
                "dominant_sign_fraction": majority / max(n_positive + n_negative, 1),
                "sign_concordance_pvalue": sign_p,
                "best_lr_within_relation_bonferroni_p": min(float(best.target_effect_pvalue) * n_lr, 1.0),
                "best_source_ligand": best.source_ligand,
                "best_target_receptor": best.target_receptor,
                "best_lr_beta": best.target_effect_beta,
                "best_lr_bootstrap_sign_recurrence": best.bootstrap_sign_recurrence,
                "median_lr_beta": float(group.target_effect_beta.median()),
                "fraction_omnipath_sign_compatible": float(compatible.mean()),
                "n_independent_spatial_blocks": int(group.n_independent_spatial_blocks.max()),
                "n_independent_sections": int(group.n_independent_sections.max()),
            })
    relation_summary = pd.DataFrame(relation_rows)
    if len(relation_summary):
        relation_summary["relation_qvalue_all7"] = bh(
            relation_summary.best_lr_within_relation_bonferroni_p
        )
        relation_summary["sign_concordance_qvalue_all7"] = bh(
            relation_summary.sign_concordance_pvalue
        )
        relation_summary["relation_class"] = "insufficient_evidence"
        relation_pass = (
            (relation_summary.relation_qvalue_all7 <= cfg["directed_signaling"]["effect_q_max"])
            & (
                relation_summary.sign_concordance_qvalue_all7
                <= cfg["directed_signaling"].get("sign_concordance_q_max", 0.05)
            )
            & (
                relation_summary.n_tested_lr
                >= cfg["directed_signaling"].get("minimum_lr_candidates_per_relation", 3)
            )
            & (
                relation_summary.best_lr_bootstrap_sign_recurrence
                >= cfg["directed_signaling"]["minimum_sign_recurrence"]
            )
        )
        relation_summary.loc[
            relation_pass & relation_summary.dominant_effect_sign.eq("positive"),
            "relation_class",
        ] = "promotion_like_supported"
        relation_summary.loc[
            relation_pass & relation_summary.dominant_effect_sign.eq("negative"),
            "relation_class",
        ] = "inhibition_like_supported"
        relation_summary["causal_claim_allowed"] = False
    relation_summary.to_csv(output / "ALL7_TREE_PROGRAM_SIGNAL_RELATIONS.csv", index=False)

    collision_final = interfaces.loc[
        interfaces.convergence_supported.astype(bool)
    ].copy() if len(interfaces) else pd.DataFrame()
    signaling_final = relation_summary.loc[
        relation_summary.relation_class.ne("insufficient_evidence")
    ].copy() if len(relation_summary) else pd.DataFrame()
    status = {
        "version": cfg["version"],
        "status": "PASS_CANDIDATE_NOT_FROZEN",
        "config_sha256": cfg_hash,
        "synthetic_gate_pass": bool(synthetic["pass"].all()),
        "n_unordered_root_pairs_tested_collision": len(pairs),
        "n_supported_convergence_interfaces": len(collision_final),
        "n_cross_process_collision": int((collision_final.process_subclass == "cross_process_collision").sum()) if len(collision_final) else 0,
        "n_state_distinct_collision": int((collision_final.process_subclass == "state_distinct_collision").sum()) if len(collision_final) else 0,
        "n_process_unresolved_convergence": int((collision_final.process_subclass == "process_unresolved_trajectory_convergence").sum()) if len(collision_final) else 0,
        "n_directed_lr_target_tests": len(molecular),
        "n_tree_program_relation_families": len(relation_summary),
        "n_promotion_like_supported": int((signaling_final.relation_class == "promotion_like_supported").sum()) if len(signaling_final) else 0,
        "n_inhibition_like_supported": int((signaling_final.relation_class == "inhibition_like_supported").sum()) if len(signaling_final) else 0,
        "causal_relations": 0,
        "formal_tree_outputs_modified": False,
        "runtime_seconds": time.time() - start,
        "prior_hashes": {lr_path.name: file_hash(lr_path), signed_path.name: file_hash(signed_path)},
    }
    (output / "RUN_STATUS.json").write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(status, ensure_ascii=False, indent=2))
    print("[FINAL] V7_4_10_0_CANDIDATE_COMPLETE_NOT_FROZEN")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
