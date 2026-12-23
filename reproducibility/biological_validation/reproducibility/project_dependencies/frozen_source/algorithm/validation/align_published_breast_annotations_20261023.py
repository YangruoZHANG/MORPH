"""Map original-paper supervised annotations to the existing raw cells.

Uses only stdlib to read the archival annotation workbook; no Excel runtime
or new expression data is needed. Published labels are external annotation
evidence for the same specimen, not independent biological replicates.
"""

from __future__ import annotations

import hashlib
import json
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/Manuscript_method_biology_alignment_20261022"
BOOK = OUT / "published_annotations/Cell_Barcode_Type_Matrices.xlsx"
P6 = ROOT / "outputs/NicheForest_paper_frozen_candidate/P6_frozen_breast"
METHOD = ROOT / "outputs/tme_v7_4_3_3_anchor_bridge_all7/xenium_breast"
NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


def worksheet(z, path, strings):
    data = []
    with z.open(path) as handle:
        for _, element in ET.iterparse(handle, events=("end",)):
            if element.tag != f"{{{NS['m']}}}row":
                continue
            values = []
            for cell in element.findall("m:c", NS):
                value = cell.find("m:v", NS)
                text = value.text if value is not None else ""
                values.append(strings[int(text)] if cell.attrib.get("t") == "s" and text else text)
            if values:
                data.append(values)
            element.clear()
    return pd.DataFrame(data[1:], columns=data[0])


def main():
    md5 = hashlib.md5(BOOK.read_bytes()).hexdigest()
    if md5 != "2291b8fe67c0cef5cd1ee0d70559ad75":
        raise AssertionError("Annotation workbook differs from the archived published file")
    with zipfile.ZipFile(BOOK) as archive:
        xml = ET.fromstring(archive.read("xl/sharedStrings.xml"))
        strings = ["".join(item.itertext()) for item in xml]
        original = worksheet(archive, "xl/worksheets/sheet4.xml", strings)
    original = original.rename(columns={"Barcode": "cell_name", "Cluster": "published_cell_type"})
    if "published_cell_type" not in original:
        raise AssertionError(f"Unexpected headers: {original.columns.tolist()}")
    original.cell_name = original.cell_name.astype(str).str.replace(r"\.0$", "", regex=True)
    if not original.cell_name.is_unique:
        raise AssertionError("Duplicate cell ids in published annotations")
    original.to_csv(OUT / "published_annotations/Xenium_R1_supervised_original.csv", index=False)

    raw = ad.read_h5ad(P6 / "relation_input/event/synthetic.h5ad", backed="r")
    names = pd.Index(raw.obs_names.astype(str).str.replace("CELL_", "", regex=False))
    current = raw.obs[["cell_type_coarse", "cell_type_fine"]].copy().reset_index(drop=True)
    current.insert(0, "cell_name", names)
    spatial = np.asarray(raw.obsm["spatial"])
    current["spatial_x"] = spatial[:, 0]
    current["spatial_y"] = spatial[:, 1]
    raw.file.close()
    current = current.merge(original, on="cell_name", how="left", validate="one_to_one")
    mapping = pd.read_csv(METHOD / "cell_to_metacell_mapping.csv", dtype={"cell_name": str})
    current = current.merge(mapping[["cell_name", "metacell_id", "metacell_index"]], on="cell_name", validate="one_to_one")
    current.to_csv(OUT / "RAW_CELLS_WITH_PUBLISHED_ANNOTATIONS.csv", index=False)

    composition = pd.crosstab(current.metacell_id, current.published_cell_type, normalize="index")
    composition.to_csv(OUT / "METACELL_PUBLISHED_TYPE_FRACTIONS.csv")
    nodes = pd.read_csv(P6 / "phase_a/T0_STATE_NODE_ASSIGNMENTS.csv")
    root_rows = []
    exact_rows = []
    for root_id, group in nodes.groupby("root_id"):
        use = current.loc[current.metacell_id.isin(group.unit_id)]
        counts = use.published_cell_type.value_counts()
        for label, n in counts.items():
            root_rows.append({"root_id": root_id, "published_cell_type": label, "n_cells": int(n), "fraction": n / len(use)})
        anchor = group.loc[group.is_root.astype(str).str.lower().eq("true")].iloc[0]
        exact = current.loc[current.metacell_id.eq(anchor.unit_id)]
        for label, n in exact.published_cell_type.value_counts().items():
            exact_rows.append({"root_id": root_id, "unit_id": anchor.unit_id, "published_cell_type": label, "n_cells": int(n), "fraction": n / len(exact)})
    pd.DataFrame(root_rows).to_csv(OUT / "ROOT_TREE_PUBLISHED_CELL_COMPOSITION.csv", index=False)
    pd.DataFrame(exact_rows).to_csv(OUT / "EXACT_ROOT_PUBLISHED_CELL_COMPOSITION.csv", index=False)

    stage_rows = []
    for (root_id, branch_id), group in nodes.groupby(["root_id", "branch_id"]):
        # Equal metacell rank bins describe observed branch position only.
        ordered = group.sort_values(["pseudotime", "node_id"]).copy()
        ordered["stage"] = np.asarray(["early", "middle", "late"])[np.minimum(np.arange(len(ordered)) * 3 // len(ordered), 2)]
        for stage, part in ordered.groupby("stage", sort=False):
            cells = current.loc[current.metacell_id.isin(part.unit_id)]
            for label, n in cells.published_cell_type.value_counts().items():
                stage_rows.append({"root_id": root_id, "branch_id": branch_id, "stage": stage, "n_metacells": len(part), "n_cells": len(cells), "tau_min": part.pseudotime.min(), "tau_max": part.pseudotime.max(), "published_cell_type": label, "cell_count": int(n), "fraction": n / len(cells)})
    pd.DataFrame(stage_rows).to_csv(OUT / "BRANCH_STAGE_PUBLISHED_CELL_COMPOSITION.csv", index=False)

    summary = {
        "source_paper": "https://doi.org/10.1038/s41467-023-43458-x",
        "source_code_annotation_contract": "https://github.com/10XGenomics/janesick_nature_comms_2023_companion",
        "downloaded_archive": "https://zenodo.org/records/10076046/files/Cell_Barcode_Type_Matrices.xlsx?download=1",
        "workbook_md5": md5,
        "sheet": "Xenium R1 Fig1-5 (supervised)",
        "n_published_barcodes": len(original),
        "n_existing_cells": len(current),
        "n_existing_cells_matched": int(current.published_cell_type.notna().sum()),
        "n_published_cell_types": int(current.published_cell_type.nunique()),
        "topology_or_root_changed": False,
        "scope": "Annotations for the existing specimen; no new expression dataset or biological replicate.",
    }
    (OUT / "PUBLISHED_ANNOTATION_PROVENANCE.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print(pd.DataFrame(exact_rows).to_string(index=False), flush=True)
    print(pd.DataFrame(root_rows).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
