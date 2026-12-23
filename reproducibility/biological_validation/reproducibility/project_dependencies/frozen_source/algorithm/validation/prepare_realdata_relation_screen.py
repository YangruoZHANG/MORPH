#!/usr/bin/env python3
"""Prepare auditable real-data inputs for the frozen relation detector."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd


REPO = Path(__file__).resolve().parents[2]

PROGRAMS = {
    "Hypoxia": ("HIF1A", "VEGFA", "CA9", "BNIP3", "LDHA", "SLC2A1", "PDK1", "ENO1"),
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
    "Epithelial_Control": ("EPCAM", "KRT8", "KRT18", "KRT19", "ERBB2"),
}

# Hypotheses are fixed from biological context and the pre-existing v7.4.3.3
# program panel. They are not selected from relation outcomes in this screen.
HYPOTHESES = {
    "GSE": ("Effector_T", "Immune_Checkpoint", "Proliferation"),
    "GSE193460": ("Myeloid_Inflammatory", "CAF", "ECM_Remodeling"),
    "GSE245582": ("Interferon_Response", "Immune_Checkpoint", "Myeloid_Inflammatory"),
    "xenium_lung": ("Effector_T", "Immune_Checkpoint", "Proliferation"),
    "xenium_melanoma": ("Effector_T", "Immune_Checkpoint", "Proliferation"),
    "xenium_pancreatic": ("Effector_T", "Immune_Checkpoint", "Proliferation"),
}


def observed_genes(raw: ad.AnnData, genes: tuple[str, ...]) -> list[str]:
    lookup: dict[str, str] = {}
    for gene in raw.var_names.astype(str):
        lookup.setdefault("".join(ch for ch in gene.upper() if ch.isalnum()), gene)
    found = []
    for gene in genes:
        key = "".join(ch for ch in gene.upper() if ch.isalnum())
        if key in lookup:
            found.append(lookup[key])
    return found


def choose_environment(raw: ad.AnnData, excluded: set[str]) -> list[tuple[str, list[str]]]:
    rows = []
    for name in ("CAF", "M2_Macrophage", "Angiogenesis", "Hypoxia"):
        if name in excluded:
            continue
        genes = observed_genes(raw, PROGRAMS[name])
        if len(genes) >= 2:
            rows.append((name, genes))
    return rows[:3]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=sorted(HYPOTHESES), required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    dataset = args.dataset
    method = REPO / "outputs" / "tme_v7_4_3_3_anchor_bridge_all7" / dataset
    raw_path = REPO / "data" / "raw_cell_dense_embedding_bundle" / dataset / "raw_cells.h5ad"
    output = args.output_root.resolve() / dataset / "relation_input"
    event, formal = output / "event", output / "formal_metacell"
    event.mkdir(parents=True, exist_ok=True)
    formal.mkdir(parents=True, exist_ok=True)

    raw = ad.read_h5ad(raw_path)
    source_name, receiver_name, signature_name = HYPOTHESES[dataset]
    selected = {
        name: observed_genes(raw, PROGRAMS[name])
        for name in (source_name, receiver_name, signature_name)
    }
    if any(len(genes) < 2 for genes in selected.values()):
        raise ValueError(f"Insufficient predeclared program coverage: {selected}")
    environment = choose_environment(raw, {source_name, receiver_name, signature_name})
    negative_candidates = [
        "Apoptosis_Stress", "EMT", "Antigen_Presentation", "Epithelial_Control"
    ]
    negative_name = next(
        name for name in negative_candidates
        if name not in {source_name, receiver_name, signature_name}
        and len(observed_genes(raw, PROGRAMS[name])) >= 2
    )
    negative_genes = observed_genes(raw, PROGRAMS[negative_name])

    catalog_rows = [
        {"program_id": f"{source_name}_TO_{receiver_name}", "program_role": "primary_relation",
         "source_genes": ";".join(selected[source_name]), "receiver_genes": ";".join(selected[receiver_name])},
        {"program_id": f"{signature_name}_SIGNATURE", "program_role": "type_signature",
         "source_genes": ";".join(selected[source_name]), "receiver_genes": ";".join(selected[signature_name])},
    ]
    catalog_rows.extend(
        {"program_id": f"{name}_ENV", "program_role": "environment_covariate",
         "source_genes": ";".join(selected[source_name]), "receiver_genes": ";".join(genes)}
        for name, genes in environment
    )
    catalog_rows.append(
        {"program_id": f"{negative_name}_NC", "program_role": "negative_control",
         "source_genes": ";".join(selected[source_name]), "receiver_genes": ";".join(negative_genes)}
    )
    catalog = pd.DataFrame(catalog_rows)
    catalog["preexisting_basis"] = "v7.4.3.3 fixed program panel; selected before relation outcomes"
    catalog_path = output / "REALDATA_RELATION_PROGRAM_CATALOG.csv"
    catalog.to_csv(catalog_path, index=False)

    prepared = raw.copy()
    original_ids = prepared.obs_names.astype(str)
    prepared.obs_names = pd.Index([f"CELL_{value}" for value in original_ids])
    spatial = np.asarray(prepared.obsm["spatial"], dtype=float)
    prepared.obs["spatial_x"] = spatial[:, 0]
    prepared.obs["spatial_y"] = spatial[:, 1]
    type_column = next(
        column for column in ("cell_type", "cell_type_preliminary", "phenotypes")
        if column in prepared.obs
    )
    prepared.obs["cell.type"] = prepared.obs[type_column].astype(str)
    prepared.uns["realdata_relation_screen"] = {
        "dataset": dataset, "is_synthetic": False, "truth_available": False,
    }
    prepared.write_h5ad(event / "synthetic.h5ad", compression="gzip")

    mapping = pd.read_csv(method / "cell_to_metacell_mapping.csv")
    mapping["cell_name"] = "CELL_" + mapping.cell_name.astype(str)
    mapping.to_csv(formal / "cell_to_metacell_mapping.csv", index=False)
    contract = {
        "dataset": dataset,
        "input_is_real": True,
        "truth_available": False,
        "hypothesis_frozen_before_detector": True,
        "source_program": source_name,
        "receiver_program": receiver_name,
        "type_signature": signature_name,
        "environment_programs": [name for name, _ in environment],
        "negative_control_program": negative_name,
        "claim_ceiling": "confounding-aware spatially predictive cross-trajectory association",
    }
    (output / "REALDATA_RELATION_INPUT_CONTRACT.json").write_text(
        json.dumps(contract, indent=2), encoding="utf-8"
    )
    print(json.dumps(contract, indent=2))


if __name__ == "__main__":
    main()
