#!/usr/bin/env python
"""Infer post-hoc, evidence-graded biological relations between frozen trees.

The runner never modifies tree construction outputs.  It locks the method
configuration before reading relation outcomes, audits all seven datasets, and
only tests spatial/mechanistic relations for root pairs that pass the existing
frozen Truth-First distinct-process gate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import time
from itertools import combinations
from pathlib import Path

import anndata as ad
import networkx as nx
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.spatial import Delaunay, cKDTree
from scipy.stats import t as student_t


DATASETS = [
    "GSE", "GSE193460", "GSE245582", "xenium_breast",
    "xenium_lung", "xenium_melanoma", "xenium_pancreatic",
]

PROGRAMS = {
    "Hypoxia": ("HIF1A", "VEGFA", "CA9", "BNIP3", "LDHA", "SLC2A1", "PDK1", "ENO1"),
    "Glycolysis": ("HK1", "HK2", "PFKP", "GPI", "ALDOA", "GAPDH", "PGK1", "PKM", "LDHA"),
    "Oxidative_Stress": ("SOD1", "SOD2", "CAT", "GPX1", "GPX4", "PRDX1", "HMOX1", "NQO1"),
    "Proliferation": ("MKI67", "TOP2A", "PCNA", "MCM2", "MCM3", "MCM4", "MCM5", "MCM6", "TYMS"),
    "Interferon_Response": ("STAT1", "IRF1", "ISG15", "IFIT1", "IFIT2", "IFIT3", "MX1", "OAS1", "CXCL10"),
    "Antigen_Presentation": ("B2M", "HLA-A", "HLA-B", "HLA-C", "HLA-DRA", "HLA-DRB1", "TAP1", "TAP2"),
    "Effector_T": ("CD3D", "CD3E", "CD8A", "CD8B", "IFNG", "GZMA", "GZMB", "PRF1", "NKG7"),
    "Immune_Checkpoint": ("PDCD1", "CD274", "CTLA4", "LAG3", "HAVCR2", "TIGIT", "TOX", "ENTPD1"),
    "Myeloid_Inflammatory": ("IL1B", "TNF", "CXCL8", "S100A8", "S100A9", "NLRP3", "FCN1", "LYZ"),
    "M2_Macrophage": ("CD163", "MRC1", "MSR1", "C1QA", "C1QB", "C1QC", "IL10", "TGFB1", "CSF1R"),
    "EMT": ("VIM", "CDH2", "SNAI1", "SNAI2", "TWIST1", "ZEB1", "ZEB2", "FN1", "MMP2", "MMP9"),
    "CAF": ("FAP", "ACTA2", "PDGFRA", "PDGFRB", "COL1A1", "COL1A2", "POSTN", "THY1", "FN1"),
    "ECM_Remodeling": ("COL1A1", "COL1A2", "COL3A1", "FN1", "MMP2", "MMP9", "MMP14", "LOX", "LOXL2", "TNC"),
    "Angiogenesis": ("VEGFA", "VEGFB", "VEGFC", "FLT1", "KDR", "FLT4", "NRP1", "NRP2", "ANGPT2", "PGF"),
    "Apoptosis_Stress": ("BAX", "BAK1", "BBC3", "PMAIP1", "DDIT3", "ATF4", "JUN", "FOS", "HSPA1A", "HSP90AA1"),
}


def canonical_hash(value: object) -> str:
    text = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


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


def norm_mc(value: object) -> str:
    text = str(value)
    match = re.search(r"(\d+)$", text)
    return f"MC{int(match.group(1)):04d}" if match else text.replace("_", "")


def root_inputs(project: Path, dataset: str):
    base = project / "NicheForest_v7_4_6_all7_reproduction_bundle" / "reproduced_results_test" / dataset
    a = pd.read_csv(base / "A_RAW_BY_NODE.csv").sort_values("node_id", kind="stable")
    roots = [x.removeprefix("A_raw_") for x in a if x.startswith("A_raw_")]
    weights = a[[f"A_raw_{r}" for r in roots]].to_numpy(float)
    lookup = {norm_mc(n): int(i) for i, n in zip(a.node_id, a.node_name)}
    return base, roots, weights, lookup


def species_resource(dataset: str) -> str:
    return "mouseconsensus" if dataset in {"GSE193460", "GSE245582"} else "consensus"


def split_complex(value: object) -> tuple[str, ...]:
    return tuple(str(value).split("_"))


def measured_complex(value: object, genes: set[str]) -> bool:
    return all(g in genes for g in split_complex(value))


def input_audit(project: Path, lr: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, program_rows = [], []
    for dataset in DATASETS:
        path = project / "data" / "raw_cell_dense_embedding_bundle" / dataset / "raw_cells.h5ad"
        a = ad.read_h5ad(path, backed="r")
        genes_original = set(map(str, a.var_names))
        genes_upper = {g.upper() for g in genes_original}
        resource = species_resource(dataset)
        table = lr.loc[lr.resource.eq(resource)].copy()
        if resource == "mouseconsensus":
            gene_set = genes_original
        else:
            gene_set = genes_upper
            table["source_genesymbol"] = table.source_genesymbol.astype(str).str.upper()
            table["target_genesymbol"] = table.target_genesymbol.astype(str).str.upper()
        covered = table.source_genesymbol.map(lambda x: measured_complex(x, gene_set)) & table.target_genesymbol.map(lambda x: measured_complex(x, gene_set))
        obs_cols = set(map(str, a.obs.columns))
        rows.append({
            "dataset": dataset, "n_cells": a.n_obs, "n_genes": a.n_vars,
            "species_resource": resource, "n_complete_lr_pairs": int(covered.sum()),
            "has_spatial_coordinates": "spatial" in a.obsm,
            "has_sample": "sample" in obs_cols, "has_slice": "slice" in obs_cols,
            "has_timepoint": "timepoint" in obs_cols, "has_perturbation": "perturbation" in obs_cols,
            "segmentation_polygon_available": False,
            "spatial_graph_method": "cell-center Delaunay with Tukey long-edge filter",
        })
        for name, signature in PROGRAMS.items():
            matched = [g for g in signature if g.upper() in genes_upper]
            program_rows.append({
                "dataset": dataset, "program": name, "n_signature_genes": len(signature),
                "n_measured_genes": len(matched), "measured_genes": "|".join(matched),
                "program_testable": len(matched) >= 3,
            })
        a.file.close()
    return pd.DataFrame(rows), pd.DataFrame(program_rows)


def load_cells(project: Path, dataset: str, roots: list[str], weights: np.ndarray, lookup: dict[str, int]):
    path = project / "data" / "raw_cell_dense_embedding_bundle" / dataset / "raw_cell_dense_coordinates.csv.gz"
    cells = pd.read_csv(path)
    cells["node_id"] = cells["metacell"].map(lambda x: lookup.get(norm_mc(x), np.nan))
    cells = cells.dropna(subset=["node_id", "spatial_1", "spatial_2"]).reset_index(drop=True)
    cells["node_id"] = cells.node_id.astype(int)
    cell_weights = weights[cells.node_id.to_numpy()]
    cells["root_index"] = np.argmax(cell_weights, axis=1)
    cells["root_cluster"] = [roots[i] for i in cells.root_index]
    section_candidates = [c for c in ["sample", "slice"] if c in cells and cells[c].nunique(dropna=True) > 1]
    cells["_section"] = cells[section_candidates].fillna("unknown").astype(str).agg("|".join, axis=1) if section_candidates else "all"
    compartment = next((c for c in ["cell_type_coarse", "cell_type"] if c in cells), None)
    cells["_compartment"] = cells[compartment].fillna("unknown").astype(str) if compartment else "all"
    return cells, cell_weights


def delaunay_edges(cells: pd.DataFrame, minimum_cells: int):
    edges, section_stats = [], []
    local_density = np.full(len(cells), np.nan)
    for section, idx in cells.groupby("_section", sort=False).groups.items():
        ids = np.asarray(list(idx), dtype=int)
        xy = cells.loc[ids, ["spatial_1", "spatial_2"]].to_numpy(float)
        if len(ids) < minimum_cells:
            continue
        nearest = cKDTree(xy).query(xy, k=2)[0][:, 1]
        local_density[ids] = nearest
        try:
            tri = Delaunay(xy, qhull_options="QJ Qbb Qc")
            pairs = np.vstack([tri.simplices[:, [0, 1]], tri.simplices[:, [0, 2]], tri.simplices[:, [1, 2]]])
            pairs.sort(axis=1)
            pairs = np.unique(pairs, axis=0)
        except Exception:
            nn = cKDTree(xy).query(xy, k=min(7, len(ids)))[1]
            pairs = np.vstack([np.column_stack([np.arange(len(ids)), nn[:, j]]) for j in range(1, nn.shape[1])])
            pairs.sort(axis=1)
            pairs = np.unique(pairs[pairs[:, 0] != pairs[:, 1]], axis=0)
        lengths = np.linalg.norm(xy[pairs[:, 0]] - xy[pairs[:, 1]], axis=1)
        q1, q3 = np.quantile(lengths, [0.25, 0.75])
        fence = q3 + 1.5 * (q3 - q1)
        keep = lengths <= fence
        retained = np.column_stack([ids[pairs[keep, 0]], ids[pairs[keep, 1]]])
        edges.append(retained)
        section_stats.append({"section": section, "n_cells": len(ids), "n_delaunay_edges": len(pairs), "n_retained_edges": int(keep.sum()), "long_edge_fence": float(fence)})
    return (np.vstack(edges) if edges else np.empty((0, 2), dtype=int)), local_density, pd.DataFrame(section_stats)


def quantile_codes(values: pd.Series, q: int) -> pd.Series:
    if values.nunique(dropna=True) < 2:
        return pd.Series("0", index=values.index)
    bins = min(q, int(values.nunique(dropna=True)))
    return pd.qcut(values.rank(method="first"), bins, labels=False, duplicates="drop").astype(str)


def permutation_strata(cells: pd.DataFrame, local_density: np.ndarray, cfg: dict) -> list[np.ndarray]:
    cells = cells.copy()
    cells["_xb"] = cells.groupby("_section", sort=False).spatial_1.transform(lambda x: quantile_codes(x, 4))
    cells["_yb"] = cells.groupby("_section", sort=False).spatial_2.transform(lambda x: quantile_codes(x, 4))
    density = pd.Series(local_density, index=cells.index)
    cells["_db"] = density.groupby(cells._section, sort=False).transform(lambda x: quantile_codes(x.fillna(x.median()), 3))
    min_n = int(cfg["contact_null"]["minimum_stratum_size"])
    levels = [
        ["_section", "_compartment", "_xb", "_yb", "_db"],
        ["_section", "_compartment", "_xb", "_yb"],
        ["_section", "_compartment"],
        ["_section"],
    ]
    groups, assigned = [], np.zeros(len(cells), dtype=bool)
    for cols in levels:
        for _, idx in cells.loc[~assigned].groupby(cols, sort=False, dropna=False).groups.items():
            ids = np.asarray(list(idx), dtype=int)
            if len(ids) >= min_n or cols == levels[-1]:
                groups.append(ids); assigned[ids] = True
    return groups


def cross_counts(labels: np.ndarray, edges: np.ndarray, n_roots: int) -> np.ndarray:
    code1 = labels[edges[:, 0]] * n_roots + labels[edges[:, 1]]
    code2 = labels[edges[:, 1]] * n_roots + labels[edges[:, 0]]
    # For a cross-root undirected edge, the two orientations populate A,B and
    # B,A once each.  No division is needed for off-diagonal physical counts.
    return np.bincount(
        np.concatenate([code1, code2]), minlength=n_roots * n_roots
    ).reshape(n_roots, n_roots).astype(float)


def contact_test(labels, edges, strata, n_roots, permutations, seed):
    obs = cross_counts(labels, edges, n_roots)
    rng = np.random.default_rng(seed)
    null_sum = np.zeros_like(obs); null_sq = np.zeros_like(obs); exceed = np.zeros_like(obs, dtype=int)
    work = labels.copy()
    for _ in range(permutations):
        for group in strata:
            work[group] = rng.permutation(labels[group])
        value = cross_counts(work, edges, n_roots)
        null_sum += value; null_sq += value * value; exceed += value >= obs
    mean = null_sum / permutations
    sd = np.sqrt(np.maximum(null_sq / permutations - mean * mean, 0))
    p = (exceed + 1) / (permutations + 1)
    return obs, mean, sd, p


def interface_table(dataset, root_a, root_b, ia, ib, labels, edges, cells, runs, fraction, seed):
    mask = ((labels[edges[:, 0]] == ia) & (labels[edges[:, 1]] == ib)) | ((labels[edges[:, 0]] == ib) & (labels[edges[:, 1]] == ia))
    selected = edges[mask]
    interface_cells = np.unique(selected.ravel()) if len(selected) else np.array([], dtype=int)
    local_edges = edges[
        np.isin(edges[:, 0], interface_cells) & np.isin(edges[:, 1], interface_cells)
    ]
    graph = nx.Graph()
    graph.add_nodes_from(interface_cells.tolist())
    graph.add_edges_from(map(tuple, local_edges.tolist()))
    components = sorted(nx.connected_components(graph), key=lambda x: (-len(x), min(x)))
    rng = np.random.default_rng(seed)
    rows = []
    for rank, component in enumerate(components, 1):
        ids = np.asarray(sorted(component), dtype=int)
        sub = selected[np.isin(selected[:, 0], ids) & np.isin(selected[:, 1], ids)]
        if len(sub) < 2 or len(ids) < 3:
            continue
        recurrence = 0
        for _ in range(runs):
            keep = rng.random(len(ids)) < fraction
            retained = set(ids[keep].tolist())
            n_edges = sum(int(a in retained and b in retained) for a, b in sub)
            if n_edges >= 2 and len(retained) >= 3:
                recurrence += 1
        rows.append({
            "dataset": dataset, "tree_A": root_a, "tree_B": root_b,
            "interface_id": f"{dataset}:{root_a}:{root_b}:I{rank:03d}",
            "interface_size": len(ids), "interface_cross_edges": len(sub),
            "centroid_x": float(cells.loc[ids, "spatial_1"].mean()),
            "centroid_y": float(cells.loc[ids, "spatial_2"].mean()),
            "bootstrap_recurrence": recurrence / runs,
            "cell_indices": "|".join(map(str, ids)),
        })
    return pd.DataFrame(rows)


def local_interface_test(interfaces, labels, edges, strata, ia, ib, permutations, seed):
    if interfaces.empty:
        return interfaces
    region_by_cell = np.full(len(labels), -1, dtype=int)
    for region, text in enumerate(interfaces.cell_indices):
        ids = np.fromstring(str(text), sep="|", dtype=int)
        region_by_cell[ids] = region
    edge_region = region_by_cell[edges[:, 0]]
    keep = (edge_region >= 0) & (edge_region == region_by_cell[edges[:, 1]])
    local_edges = edges[keep]
    local_region = edge_region[keep]
    def counts(current):
        cross = (
            ((current[local_edges[:, 0]] == ia) & (current[local_edges[:, 1]] == ib))
            | ((current[local_edges[:, 0]] == ib) & (current[local_edges[:, 1]] == ia))
        )
        return np.bincount(local_region[cross], minlength=len(interfaces)).astype(float)
    observed = counts(labels)
    null_sum = np.zeros(len(interfaces)); null_sq = np.zeros(len(interfaces)); exceed = np.zeros(len(interfaces), dtype=int)
    rng = np.random.default_rng(seed)
    work = labels.copy()
    for _ in range(permutations):
        for group in strata:
            work[group] = rng.permutation(labels[group])
        value = counts(work)
        null_sum += value; null_sq += value * value; exceed += value >= observed
    mean = null_sum / permutations
    sd = np.sqrt(np.maximum(null_sq / permutations - mean * mean, 0))
    result = interfaces.copy()
    result["local_observed_cross_edges"] = observed
    result["local_null_mean"] = mean
    result["local_null_sd"] = sd
    result["local_enrichment_z"] = np.divide(observed - mean, sd, out=np.full_like(mean, np.nan), where=sd > 0)
    result["local_fixed_region_pvalue_descriptive"] = (exceed + 1) / (permutations + 1)
    result["local_fixed_region_qvalue_descriptive"] = bh(result.local_fixed_region_pvalue_descriptive)

    # Cluster-level permutation control.  Each null permutation re-detects
    # contact components; the largest null component is compared with every
    # observed component (max-cluster family-wise error control).
    rng = np.random.default_rng(seed + 1)
    max_null_mass = np.zeros(permutations, dtype=float)
    work = labels.copy()
    n_cells = len(labels)
    for run in range(permutations):
        for group in strata:
            work[group] = rng.permutation(labels[group])
        cross = (
            ((work[edges[:, 0]] == ia) & (work[edges[:, 1]] == ib))
            | ((work[edges[:, 0]] == ib) & (work[edges[:, 1]] == ia))
        )
        cross_edges = edges[cross]
        if not len(cross_edges):
            continue
        participant_ids = np.unique(cross_edges.ravel())
        present = np.zeros(n_cells, dtype=bool)
        present[participant_ids] = True
        local = edges[present[edges[:, 0]] & present[edges[:, 1]]]
        remap = np.full(n_cells, -1, dtype=int)
        remap[participant_ids] = np.arange(len(participant_ids))
        parent = np.arange(len(participant_ids), dtype=int)
        size = np.ones(len(participant_ids), dtype=int)
        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        for left, right in remap[local]:
            ra, rb = find(int(left)), find(int(right))
            if ra != rb:
                if size[ra] < size[rb]:
                    ra, rb = rb, ra
                parent[rb] = ra
                size[ra] += size[rb]
        masses: dict[int, int] = {}
        for left, _ in remap[cross_edges]:
            root = find(int(left))
            masses[root] = masses.get(root, 0) + 1
        max_null_mass[run] = max(masses.values(), default=0)
    result["cluster_mass_fwer_pvalue"] = [
        (int(np.sum(max_null_mass >= mass)) + 1) / (permutations + 1)
        for mass in result.interface_cross_edges.to_numpy(float)
    ]
    result["max_null_cluster_mass_95pct"] = float(np.quantile(max_null_mass, 0.95))
    return result


def expression_vector(a, gene: str, index: dict[str, int]) -> np.ndarray:
    column = index[gene]
    layer = a.layers["log_normalized"] if "log_normalized" in a.layers else a.X
    values = layer[:, column]
    values = values.toarray().ravel() if sparse.issparse(values) else np.asarray(values).ravel()
    if "log_normalized" not in a.layers:
        totals = np.asarray(a.X.sum(axis=1)).ravel() if sparse.issparse(a.X) else np.asarray(a.X).sum(axis=1)
        values = np.log1p(values / np.maximum(totals, 1) * 1e4)
    return values.astype(float)


def mechanism_tests(project, dataset, pair, cells, cell_weights, edges, roots, signed, lr, program_audit, cfg):
    if dataset not in {"xenium_lung", "xenium_breast", "xenium_melanoma", "xenium_pancreatic", "GSE"}:
        return pd.DataFrame()
    a = ad.read_h5ad(project / "data" / "raw_cell_dense_embedding_bundle" / dataset / "raw_cells.h5ad")
    obs_lookup = {str(v): i for i, v in enumerate(a.obs_names)}
    raw_index = cells.cell_id.astype(str).map(obs_lookup)
    if raw_index.isna().any():
        a.file.close(); return pd.DataFrame()
    order = raw_index.astype(int).to_numpy()
    genes = {str(g).upper(): i for i, g in enumerate(a.var_names)}
    resource = lr.loc[lr.resource.eq(species_resource(dataset))].copy()
    resource["ligand"] = resource.source_genesymbol.astype(str).str.upper()
    resource["receptor"] = resource.target_genesymbol.astype(str).str.upper()
    resource = resource.loc[~resource.ligand.str.contains("_") & ~resource.receptor.str.contains("_")]
    signed2 = signed.dropna(subset=["source_genesymbol", "target_genesymbol"]).copy()
    signed2["ligand"] = signed2.source_genesymbol.astype(str).str.upper()
    signed2["receptor"] = signed2.target_genesymbol.astype(str).str.upper()
    signed2 = signed2.loc[signed2.consensus_direction.astype(str).str.lower().isin(["true", "1", "t"])]
    resource = resource.merge(signed2[["ligand", "receptor", "consensus_stimulation", "consensus_inhibition", "references"]], on=["ligand", "receptor"], how="inner").drop_duplicates(["ligand", "receptor"])
    resource = resource.loc[resource.ligand.isin(genes) & resource.receptor.isin(genes)]
    labels = cells.root_index.to_numpy()
    adjacency = sparse.csr_matrix((np.ones(2 * len(edges)), (np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]])), shape=(len(cells), len(cells)))
    testable_programs = program_audit.loc[(program_audit.dataset == dataset) & program_audit.program_testable, "program"].tolist()
    cache = {}
    def gene(g):
        if g not in cache:
            cache[g] = expression_vector(a, g, genes)[order]
        return cache[g]
    rows = []
    for source_root, target_root in [(pair.root_a, pair.root_b), (pair.root_b, pair.root_a)]:
        si, ti = roots.index(source_root), roots.index(target_root)
        src_mask = labels == si; recv_ids = np.flatnonzero(labels == ti)
        if len(recv_ids) < cfg["molecular_gate"]["minimum_receiver_cells"]:
            continue
        depth = (
            pd.to_numeric(cells["total_counts"], errors="coerce").fillna(0).to_numpy()
            if "total_counts" in cells
            else np.zeros(len(cells), dtype=float)
        )
        cov = pd.DataFrame({
            "depth": np.log1p(depth),
            "compartment": cells._compartment.astype(str),
            "section": cells._section.astype(str),
        }).iloc[recv_ids]
        design = pd.get_dummies(cov, drop_first=True, dtype=float).to_numpy()
        design = np.column_stack([np.ones(len(recv_ids)), design])
        qmat, _ = np.linalg.qr(design, mode="reduced")
        target_scores = {}
        for program in testable_programs:
            measured = [g for g in PROGRAMS[program] if g in genes]
            y = np.nanmean(np.column_stack([gene(g)[recv_ids] for g in measured]), axis=1)
            target_scores[program] = y - qmat @ (qmat.T @ y)
        for row in resource.itertuples(index=False):
            lv, rv = gene(row.ligand), gene(row.receptor)
            if (lv[src_mask] > 0).mean() < cfg["molecular_gate"]["minimum_expression_fraction"] or (rv[recv_ids] > 0).mean() < cfg["molecular_gate"]["minimum_expression_fraction"]:
                continue
            neigh_lig = adjacency @ (lv * src_mask)
            degree = np.asarray(adjacency @ src_mask.astype(float)).ravel()
            exposure = (neigh_lig / np.maximum(degree, 1.0) * rv)[recv_ids]
            x = exposure - qmat @ (qmat.T @ exposure)
            xx = float(x @ x)
            if xx <= 1e-12:
                continue
            for program, y in target_scores.items():
                beta = float(x @ y / xx)
                resid = y - beta * x
                df = max(len(y) - design.shape[1] - 1, 1)
                se = math.sqrt(max(float(resid @ resid) / df / xx, 0))
                stat = beta / se if se > 0 else math.nan
                pvalue = float(2 * student_t.sf(abs(stat), df)) if np.isfinite(stat) else math.nan
                rows.append({
                    "dataset": dataset, "tree_A": pair.root_a, "tree_B": pair.root_b,
                    "relation_direction": f"{source_root}->{target_root}",
                    "source_ligand": row.ligand, "target_receptor": row.receptor,
                    "target_program": program, "target_effect_beta": beta,
                    "target_effect_pvalue": pvalue, "n_receiver_cells": len(recv_ids),
                    "consensus_stimulation": str(row.consensus_stimulation).lower() in {"true", "1", "t"},
                    "consensus_inhibition": str(row.consensus_inhibition).lower() in {"true", "1", "t"},
                    "references": row.references,
                })
    a.file.close()
    return pd.DataFrame(rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, default=Path.cwd())
    parser.add_argument("--config", type=Path, default=Path("algorithm/analysis/v7_4_9_0_true_biological_relations_candidate_config.json"))
    parser.add_argument("--output", type=Path, default=Path("outputs/v7_4_9_0_true_biological_relations_candidate"))
    args = parser.parse_args()
    project, output = args.project.resolve(), (args.project / args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((project / args.config).read_text(encoding="utf-8"))
    cfg_hash = canonical_hash(cfg)
    (output / "LOCKED_METHOD.json").write_text(json.dumps({"config_sha256": cfg_hash, "locked_before_relation_outcomes": True, "config": cfg}, ensure_ascii=False, indent=2), encoding="utf-8")
    start = time.time()
    prior = project / "data" / "external_prior_knowledge"
    lr_path = prior / "liana_omni_resource_frozen_20260729.csv"
    signed_path = prior / "omnipath_signed_interactions_20260729.tsv"
    lr = pd.read_csv(lr_path)
    signed = pd.read_csv(signed_path, sep="\t", on_bad_lines="skip")
    inputs, programs = input_audit(project, lr)
    inputs.to_csv(output / "ALL7_INPUT_AND_LR_COVERAGE_AUDIT.csv", index=False)
    programs.to_csv(output / "ALL7_TARGET_PROGRAM_COVERAGE.csv", index=False)
    process = pd.read_csv(project / "outputs" / "v7_4_8_0_truth_first_cross_tree_relation_audit" / "ALL7_PROCESS_DISTINCTNESS_CURRENT_ROOTS.csv")
    process.to_csv(output / "ALL7_DISTINCT_PROCESS_GATE.csv", index=False)
    eligible = process.loc[process.distinct_process_supported.astype(str).str.lower().eq("true")].copy()
    contact_rows, interface_frames, section_frames, contexts = [], [], [], {}
    for pair in eligible.itertuples(index=False):
        base, roots, weights, lookup = root_inputs(project, pair.dataset)
        cells, cell_weights = load_cells(project, pair.dataset, roots, weights, lookup)
        edges, density, section_stats = delaunay_edges(cells, cfg["spatial_contact_graph"]["minimum_cells_per_section"])
        section_stats.insert(0, "dataset", pair.dataset); section_frames.append(section_stats)
        strata = permutation_strata(cells, density, cfg)
        obs, mean, sd, p = contact_test(cells.root_index.to_numpy(), edges, strata, len(roots), cfg["contact_null"]["n_permutations"], cfg["contact_null"]["random_seed"])
        ia, ib = roots.index(pair.root_a), roots.index(pair.root_b)
        weighted = float(np.sum(cell_weights[edges[:, 0], ia] * cell_weights[edges[:, 1], ib] + cell_weights[edges[:, 0], ib] * cell_weights[edges[:, 1], ia]))
        contact_rows.append({
            "dataset": pair.dataset, "root_a": pair.root_a, "root_b": pair.root_b,
            "distinct_process_supported": True, "observed_spatial_contacts": float(obs[ia, ib]),
            "null_mean": float(mean[ia, ib]), "null_sd": float(sd[ia, ib]),
            "contact_enrichment_z": float((obs[ia, ib] - mean[ia, ib]) / sd[ia, ib]) if sd[ia, ib] > 0 else math.nan,
            "contact_pvalue": float(p[ia, ib]), "continuous_A_raw_contact_sensitivity": weighted,
            "n_spatial_edges": len(edges), "n_permutation_strata": len(strata),
        })
        interfaces = interface_table(pair.dataset, pair.root_a, pair.root_b, ia, ib, cells.root_index.to_numpy(), edges, cells, cfg["interface_gate"]["bootstrap_runs"], cfg["interface_gate"]["bootstrap_cell_fraction"], cfg["interface_gate"]["bootstrap_random_seed"])
        interfaces = local_interface_test(
            interfaces, cells.root_index.to_numpy(), edges, strata, ia, ib,
            cfg["contact_null"]["n_permutations"],
            cfg["contact_null"]["random_seed"] + 10000,
        )
        interface_frames.append(interfaces)
        contexts[(pair.dataset, pair.root_a, pair.root_b)] = (cells, cell_weights, edges, roots)
    contacts = pd.DataFrame(contact_rows)
    if len(contacts):
        contacts["contact_qvalue"] = bh(contacts.contact_pvalue)
    interfaces = pd.concat(interface_frames, ignore_index=True) if interface_frames else pd.DataFrame()
    if len(interfaces):
        interfaces = interfaces.merge(contacts[["dataset", "root_a", "root_b", "contact_qvalue"]], left_on=["dataset", "tree_A", "tree_B"], right_on=["dataset", "root_a", "root_b"], how="left")
        interfaces["confirmed_collision"] = (
            (interfaces.contact_qvalue <= cfg["contact_null"]["contact_q_max"])
            & (interfaces.cluster_mass_fwer_pvalue <= cfg["interface_gate"]["local_interface_fwer_p_max"])
            & (interfaces.bootstrap_recurrence >= cfg["interface_gate"]["minimum_recurrence"])
        )
    contacts.to_csv(output / "ALL7_CELL_LEVEL_CONTACT_TESTS.csv", index=False)
    interfaces.to_csv(output / "ALL7_CONNECTED_CONTACT_INTERFACES.csv", index=False)
    (pd.concat(section_frames, ignore_index=True) if section_frames else pd.DataFrame()).to_csv(output / "ALL7_SPATIAL_GRAPH_AUDIT.csv", index=False)
    mechanism_frames = []
    if len(interfaces) and interfaces.confirmed_collision.any():
        passed_pairs = interfaces.loc[interfaces.confirmed_collision, ["dataset", "tree_A", "tree_B"]].drop_duplicates()
        for rec in passed_pairs.itertuples(index=False):
            pair = process.loc[(process.dataset == rec.dataset) & (process.root_a == rec.tree_A) & (process.root_b == rec.tree_B)].iloc[0]
            cells, cell_weights, edges, roots = contexts[(rec.dataset, rec.tree_A, rec.tree_B)]
            mechanism_frames.append(mechanism_tests(project, rec.dataset, pair, cells, cell_weights, edges, roots, signed, lr, programs, cfg))
    mechanisms = pd.concat(mechanism_frames, ignore_index=True) if mechanism_frames and any(len(x) for x in mechanism_frames) else pd.DataFrame()
    if len(mechanisms):
        mechanisms["target_effect_qvalue"] = bh(mechanisms.target_effect_pvalue)
        mechanisms["relation_class"] = "insufficient_evidence"
        prom = mechanisms.consensus_stimulation & (mechanisms.target_effect_beta > 0) & (mechanisms.target_effect_qvalue <= cfg["molecular_gate"]["effect_q_max"])
        inhib = mechanisms.consensus_inhibition & (mechanisms.target_effect_beta < 0) & (mechanisms.target_effect_qvalue <= cfg["molecular_gate"]["effect_q_max"])
        mechanisms.loc[prom, "relation_class"] = "promotion_supported"
        mechanisms.loc[inhib, "relation_class"] = "inhibition_supported"
        mechanisms["evidence_level"] = np.where(mechanisms.relation_class.eq("insufficient_evidence"), "L1", "L2")
    mechanisms.to_csv(output / "ALL7_DIRECTED_LR_TARGET_TESTS.csv", index=False)
    final_rows = []
    if len(interfaces):
        for row in interfaces.itertuples(index=False):
            if not row.confirmed_collision:
                continue
            final_rows.append({
                "dataset": row.dataset, "tree_A": row.tree_A, "tree_B": row.tree_B,
                "relation_direction": "undirected", "interface_id": row.interface_id,
                "distinct_process_supported": True, "observed_spatial_contacts": contacts.loc[(contacts.dataset == row.dataset) & (contacts.root_a == row.tree_A) & (contacts.root_b == row.tree_B), "observed_spatial_contacts"].iloc[0],
                "contact_enrichment_z": contacts.loc[(contacts.dataset == row.dataset) & (contacts.root_a == row.tree_A) & (contacts.root_b == row.tree_B), "contact_enrichment_z"].iloc[0],
                "contact_pvalue": contacts.loc[(contacts.dataset == row.dataset) & (contacts.root_a == row.tree_A) & (contacts.root_b == row.tree_B), "contact_pvalue"].iloc[0],
                "contact_qvalue": row.contact_qvalue, "interface_size": row.interface_size,
                "bootstrap_recurrence": row.bootstrap_recurrence,
                "source_ligand": "", "target_receptor": "", "target_program": "",
                "target_effect_beta": math.nan, "target_effect_qvalue": math.nan,
                "temporal_support": False, "perturbation_support": False,
                "relation_class": "confirmed_collision",
                "evidence_level": "L1",
            })
    final = pd.DataFrame(final_rows)
    if len(mechanisms):
        supported = mechanisms.loc[mechanisms.relation_class.ne("insufficient_evidence")]
        for row in supported.itertuples(index=False):
            final_rows.append({
                "dataset": row.dataset, "tree_A": row.tree_A, "tree_B": row.tree_B,
                "relation_direction": row.relation_direction, "interface_id": "pair-level interface set",
                "distinct_process_supported": True, "observed_spatial_contacts": math.nan,
                "contact_enrichment_z": math.nan, "contact_pvalue": math.nan, "contact_qvalue": math.nan,
                "interface_size": math.nan, "bootstrap_recurrence": math.nan,
                "source_ligand": row.source_ligand, "target_receptor": row.target_receptor,
                "target_program": row.target_program, "target_effect_beta": row.target_effect_beta,
                "target_effect_qvalue": row.target_effect_qvalue,
                "temporal_support": False, "perturbation_support": False,
                "relation_class": row.relation_class, "evidence_level": "L2",
            })
        final = pd.DataFrame(final_rows)
    final.to_csv(output / "cross_tree_validated_relations.csv", index=False)
    status = {
        "version": cfg["version"], "status": "PASS_CANDIDATE_NOT_FROZEN",
        "config_sha256": cfg_hash, "eligible_distinct_process_pairs": len(eligible),
        "confirmed_collision_interfaces": int(interfaces.confirmed_collision.sum()) if len(interfaces) else 0,
        "promotion_supported_L2": int((mechanisms.relation_class == "promotion_supported").sum()) if len(mechanisms) else 0,
        "inhibition_supported_L2": int((mechanisms.relation_class == "inhibition_supported").sum()) if len(mechanisms) else 0,
        "level3_relations": 0, "formal_tree_outputs_modified": False,
        "runtime_seconds": time.time() - start,
        "prior_hashes": {lr_path.name: file_hash(lr_path), signed_path.name: file_hash(signed_path)},
    }
    (output / "RUN_STATUS.json").write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(status, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
