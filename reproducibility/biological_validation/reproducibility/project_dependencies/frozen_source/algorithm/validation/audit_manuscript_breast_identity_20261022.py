"""Audit cell mapping, marker identities, and P6 method/manuscript alignment.

Identity modules are descriptive marker evidence, not new validated cell types.
No root, trajectory edge, or pseudotime is fitted or changed here.
"""

from __future__ import annotations

import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
import networkx as nx


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/Manuscript_method_biology_alignment_20261022"
OUT.mkdir(parents=True, exist_ok=True)
METHOD = ROOT / "outputs/tme_v7_4_3_3_anchor_bridge_all7/xenium_breast"
P6 = ROOT / "outputs/NicheForest_paper_frozen_candidate/P6_frozen_breast"

IDENTITY = {
    "T_cell": ["CD3D", "CD3E", "CD3G", "TRAC", "CD247", "LCK"],
    "B_cell": ["CD19", "CD79A", "CD79B", "MS4A1", "BANK1", "SPIB", "TCL1A"],
    "NK_cytotoxic": ["NKG7", "GNLY", "KLRD1", "KLRF1", "PRF1", "FCGR3A"],
    "Myeloid": ["LYZ", "LST1", "TYROBP", "FCER1G", "CSF1R", "AIF1", "CTSS", "C1QA", "C1QB", "C1QC"],
    "DC": ["FCER1A", "CD1C", "CLEC9A", "XCR1", "CLEC10A", "ITGAX", "AXL", "SIGLEC6", "LILRA4", "TCF4"],
    "Epithelial": ["EPCAM", "KRT8", "KRT18", "KRT19", "KRT7", "CDH1", "MUC1", "CLDN4", "CEACAM6"],
    "Fibroblast": ["COL1A1", "COL1A2", "COL3A1", "DCN", "LUM", "COL6A1"],
    "Endothelial": ["PECAM1", "VWF", "KDR", "CLDN5", "EMCN", "RAMP2"],
    "Perivascular": ["RGS5", "PDGFRB", "CSPG4", "MCAM", "ACTA2", "TAGLN", "MYH11"],
}
STATE = {
    "Naive_memory_T": ["CCR7", "IL7R", "TCF7", "LEF1", "SELL", "LTB"],
    "Cytotoxic": ["CD8A", "CD8B", "PRF1", "GZMB", "GZMK", "GZMA", "NKG7", "GNLY"],
    "Cycling": ["MKI67", "TOP2A", "CENPF", "UBE2C", "BIRC5", "PCNA"],
    "Checkpoint": ["PDCD1", "CTLA4", "LAG3", "HAVCR2", "TIGIT", "TOX"],
    "Interferon": ["ISG15", "IFIT1", "IFIT2", "IFIT3", "MX1", "STAT1", "IRF1", "CXCL9", "CXCL10"],
    "Hypoxia": ["VEGFA", "CA9", "SLC2A1", "LDHA", "PGK1", "HIF1A", "BNIP3", "ENO1"],
    "TGF_response": ["TGFB1", "TGFBR1", "TGFBR2", "SMAD2", "SMAD3", "SERPINE1"],
    "Luminal": ["FOXA1", "GATA3", "AGR3", "KRT8", "KRT18"],
    "Basal": ["KRT5", "KRT14", "KRT15", "KRT17", "TP63"],
}


def dense(value):
    return value.toarray() if sparse.issparse(value) else np.asarray(value)


def main():
    meta = ad.read_h5ad(METHOD / "metacell_adata.h5ad")
    raw = ad.read_h5ad(P6 / "relation_input/event/synthetic.h5ad")
    nodes = pd.read_csv(P6 / "phase_a/T0_STATE_NODE_ASSIGNMENTS.csv")
    mapping = pd.read_csv(METHOD / "cell_to_metacell_mapping.csv", dtype={"cell_name": str})
    raw_keys = pd.Index(raw.obs_names.astype(str).str.replace("CELL_", "", regex=False))
    align = mapping.set_index("cell_name").reindex(raw_keys)
    if align.metacell_index.isna().any() or not raw_keys.is_unique:
        raise AssertionError("Incomplete/nonunique raw cell mapping")
    cell_nodes = align.metacell_index.to_numpy(int)
    x = np.asarray(dense(meta.X), dtype=float)
    r = raw.X.tocsr() if sparse.issparse(raw.X) else sparse.csr_matrix(raw.X)
    # The archived raw input uppercases four ORF symbols; resolve symbols by
    # case only after asserting that no symbol collides under this mapping.
    raw_genes = pd.Index(raw.var_names.astype(str).str.upper())
    meta_genes = pd.Index(meta.var_names.astype(str).str.upper())
    if not raw_genes.is_unique or not meta_genes.is_unique:
        raise AssertionError("Case-insensitive gene symbols are not unique")
    reorder = raw_genes.get_indexer(meta_genes)
    if (reorder < 0).any():
        raise AssertionError("Gene panels differ")
    r = r[:, reorder]
    cell_counts = np.bincount(cell_nodes, minlength=meta.n_obs)
    aggregator = sparse.csr_matrix(
        (np.ones(raw.n_obs), (cell_nodes, np.arange(raw.n_obs))),
        shape=(meta.n_obs, raw.n_obs),
    )
    means = dense(aggregator @ r) / np.maximum(cell_counts[:, None], 1)
    raw_xy = np.asarray(raw.obsm["spatial"], dtype=float)
    mean_xy = dense(aggregator @ raw_xy) / np.maximum(cell_counts[:, None], 1)
    meta_xy = np.asarray(meta.obsm["spatial"], dtype=float)

    norm = np.log1p(np.maximum(x, 0) / np.maximum(x.sum(1, keepdims=True), 1e-12) * 1e4)
    z = (norm - norm.mean(0)) / np.maximum(norm.std(0), 0.1)
    gene_lookup = {str(g).upper(): i for i, g in enumerate(meta.var_names)}
    module_scores = {}
    availability = []
    for category, catalog in [("identity", IDENTITY), ("state", STATE)]:
        for name, genes in catalog.items():
            present = [g for g in genes if g in gene_lookup]
            availability.append({"category": category, "program": name, "n_present": len(present), "genes": ";".join(present)})
            if len(present) >= 3:
                module_scores[f"{category}::{name}"] = z[:, [gene_lookup[g] for g in present]].mean(1)

    features = pd.DataFrame(module_scores, index=meta.obs_names)
    features.index.name = "unit_id"
    features["node_id"] = np.arange(meta.n_obs)
    features["spatial_x"] = meta_xy[:, 0]
    features["spatial_y"] = meta_xy[:, 1]
    features["n_cells"] = cell_counts
    features.to_csv(OUT / "ALL_METACELL_MARKER_PROGRAMS.csv")
    pd.DataFrame(availability).to_csv(OUT / "MARKER_PROGRAM_AVAILABILITY.csv", index=False)
    selected = nodes.merge(features.reset_index(), on=["unit_id", "node_id"], how="left", validate="many_to_one")
    selected.to_csv(OUT / "P6_NODES_WITH_MARKER_PROGRAMS.csv", index=False)

    type_columns = [c for c in raw.obs if "type" in c.lower()]
    percell = raw.obs[type_columns].copy()
    percell["unit_id"] = meta.obs_names[cell_nodes].to_numpy()
    percell["cell_inferred_compartment"] = align.cell_inferred_compartment.to_numpy()
    codetection = {}
    for name, genes in IDENTITY.items():
        present = [gene_lookup[g] for g in genes if g in gene_lookup]
        if len(present) < 3:
            continue
        signal = np.asarray((r[:, present] > 0).sum(axis=1)).ravel() >= 2
        codetection[f"raw_marker2::{name}"] = dense(aggregator @ signal.astype(float)[:, None]).ravel() / np.maximum(cell_counts, 1)
    detect_frame = pd.DataFrame(codetection, index=meta.obs_names)
    detect_frame.index.name = "unit_id"
    detect_frame.to_csv(OUT / "RAW_MARKER_CODETECTION_FRACTIONS.csv")
    root_nodes = nodes.loc[nodes.is_root.astype(str).str.lower().eq("true")]
    root_nodes.merge(detect_frame.reset_index(), on="unit_id", validate="one_to_one").to_csv(OUT / "EXACT_ROOT_RAW_MARKER_CODETECTION.csv", index=False)
    for annotation in ["cell_type_coarse", "cell_inferred_compartment"]:
        comp = pd.crosstab(percell.unit_id, percell[annotation], normalize="index")
        comp.to_csv(OUT / f"METACELL_COMPOSITION_{annotation}.csv")

    root_gene_rows = []
    for row in root_nodes.itertuples(index=False):
        for category, catalog in [("identity", IDENTITY), ("state", STATE)]:
            for module, genes in catalog.items():
                for gene in genes:
                    if gene not in gene_lookup:
                        continue
                    j = gene_lookup[gene]
                    local = r[cell_nodes == row.node_id, j]
                    root_gene_rows.append({
                        "root_id": row.root_id, "unit_id": row.unit_id,
                        "category": category, "program": module, "gene": gene,
                        "metacell_input_value": x[row.node_id, j],
                        "mean_raw_value": means[row.node_id, j],
                        "log_normalized": norm[row.node_id, j],
                        "gene_zscore": z[row.node_id, j],
                        "raw_cell_detection_fraction": float(local.getnnz() / local.shape[0]),
                    })
    pd.DataFrame(root_gene_rows).to_csv(OUT / "ROOT_GENE_MARKER_AUDIT.csv", index=False)
    selected.groupby(["root_id", "branch_id"])[list(module_scores)].mean().to_csv(OUT / "BRANCH_MARKER_PROGRAM_MEANS.csv")
    root_nodes.merge(features.reset_index(), on=["unit_id", "node_id"], validate="one_to_one").to_csv(OUT / "EXACT_ROOT_MARKER_PROGRAMS.csv", index=False)

    edges = pd.read_csv(P6 / "phase_a/T0_FINE_TRAJECTORY_EDGES.csv")
    state_backbone = pd.read_csv(P6 / "phase_a/T0_STATE_BACKBONE_EDGES.csv")
    state_lookup = nodes.set_index(["root_id", "node_id"]).state_id.to_dict()
    def allowed(a, b):
        a, b = a.rsplit("_p", 1)[0], b.rsplit("_p", 1)[0]
        if a == b or {a, b} == {"root", "trunk"}:
            return True
        if "trunk" in {a, b}:
            return (b if a == "trunk" else a).endswith("_s0")
        if "root" in {a, b}:
            return False
        try:
            ab, ai = a.rsplit("_s", 1)
            bb, bi = b.rsplit("_s", 1)
            return ab == bb and abs(int(ai) - int(bi)) <= 1
        except (ValueError, TypeError):
            return False
    edge_audit = edges.copy()
    edge_audit["source_state"] = [state_lookup[(r, int(i))] for r, i in zip(edges.root_id, edges.source)]
    edge_audit["target_state"] = [state_lookup[(r, int(i))] for r, i in zip(edges.root_id, edges.target)]
    edge_audit["state_admissible"] = [allowed(a, b) for a, b in zip(edge_audit.source_state, edge_audit.target_state)]
    edge_audit.to_csv(OUT / "FINE_EDGE_STATE_CONSTRAINT_AUDIT.csv", index=False)
    fine_keys = set((r, min(int(i), int(j)), max(int(i), int(j))) for r, i, j in zip(edges.root_id, edges.source, edges.target))
    state_backbone["support_edge_in_selected_fine_T0"] = [
        (row.root_id, min(int(str(row.support_source).replace("MC", "")), int(str(row.support_target).replace("MC", ""))), max(int(str(row.support_source).replace("MC", "")), int(str(row.support_target).replace("MC", "")))) in fine_keys
        for row in state_backbone.itertuples(index=False)
    ]
    state_backbone.to_csv(OUT / "STATE_BACKBONE_VS_FINE_T0.csv", index=False)
    path_rows = []
    for root_id, local in nodes.groupby("root_id"):
        local_edges = edges.loc[edges.root_id.eq(root_id)]
        graph = nx.Graph()
        graph.add_edges_from(local_edges[["source", "target"]].to_numpy(int))
        anchor = int(local.loc[local.is_root.astype(str).str.lower().eq("true")].iloc[0].node_id)
        node_local = local.set_index("node_id")
        for branch_id, branch in local.groupby("branch_id"):
            tip = int(branch.sort_values(["pseudotime", "node_id"]).iloc[-1].node_id)
            path = nx.shortest_path(graph, anchor, tip)
            for position, node in enumerate(path):
                row = node_local.loc[node]
                path_rows.append({"root_id": root_id, "target_branch": branch_id, "tip": tip, "path_position": position, "node_id": node, "unit_id": row.unit_id, "pseudotime": row.pseudotime, "actual_branch": row.branch_id, "state_id": row.state_id})
    paths = pd.DataFrame(path_rows).merge(features.reset_index(), on=["node_id", "unit_id"], validate="many_to_one")
    paths.to_csv(OUT / "ACTUAL_ROOT_TO_BRANCH_TIP_PATHS.csv", index=False)

    summary = {
        "metacell_shape": list(meta.shape), "raw_shape": list(raw.shape),
        "all_raw_cells_mapped": True,
        "metacell_cell_count_max_abs_error": int(np.max(np.abs(meta.obs.n_cells.to_numpy() - cell_counts))),
        "metacell_expression_vs_raw_mean_max_abs_error": float(np.max(np.abs(x - means))),
        "metacell_expression_vs_raw_mean_mean_abs_error": float(np.mean(np.abs(x - means))),
        "metacell_spatial_vs_raw_mean_max_abs_error": float(np.max(np.abs(meta_xy - mean_xy))),
        "raw_X_min": float(r.data.min()), "raw_X_max": float(r.data.max()),
        "raw_X_fraction_noninteger_nonzero": float(np.mean(np.abs(r.data - np.round(r.data)) > 1e-5)),
        "raw_obs_type_columns": type_columns,
        "gene_alignment": "unique case-insensitive symbols; four ORF gene spellings differ in case",
        "raw_annotation_provenance_keys": list(raw.uns.keys()),
        "marker_programs_are_posthoc": True,
        "fine_edges_outside_preferred_state_scaffold": int((~edge_audit.state_admissible).sum()),
        "n_connector_only_edges": int(edges.connector_only.sum()),
        "state_backbone_support_edges_in_selected_fine_T0": int(state_backbone.support_edge_in_selected_fine_T0.sum()),
        "n_state_backbone_edges": len(state_backbone),
        "malignancy_cannot_be_established_by_epithelial_markers_alone": True,
    }
    (OUT / "INPUT_MAPPING_AND_MARKER_AUDIT.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    print(pd.read_csv(OUT / "EXACT_ROOT_MARKER_PROGRAMS.csv")[["root_id", "unit_id"] + [c for c in module_scores if c.startswith("identity::")]].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
