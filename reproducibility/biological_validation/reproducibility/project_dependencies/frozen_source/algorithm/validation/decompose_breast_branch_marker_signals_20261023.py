"""Attribute measured program transcripts to published cell annotations.

Transcript attribution describes the cells contributing marker RNA; it is
not a decomposition of standardized P8 effect sizes or a cell-fate model.
"""

from pathlib import Path
import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/Manuscript_method_biology_alignment_20261022"
P6 = ROOT / "outputs/NicheForest_paper_frozen_candidate/P6_frozen_breast"
P8 = ROOT / "outputs/NicheForest_paper_frozen_candidate/P8_breast_biological_validation"
raw = ad.read_h5ad(P6 / "relation_input/event/synthetic.h5ad")
cells = pd.read_csv(OUT / "RAW_CELLS_WITH_PUBLISHED_ANNOTATIONS.csv", dtype={"cell_name": str})
if not np.array_equal(raw.obs_names.astype(str).str.replace("CELL_", "", regex=False), cells.cell_name):
    raise AssertionError("Cell order differs")
genes = {str(g).upper(): i for i, g in enumerate(raw.var_names)}
catalog = pd.read_csv(P8 / "P8_INDEPENDENT_VS_POSTHOC_EVIDENCE.csv")
catalog = catalog.loc[catalog.family.eq("external_curated") | (catalog.family.eq("Hallmark_2020") & catalog.gene_set.isin(["Complement", "G2-M Checkpoint", "Hypoxia"]))]
x = raw.X.tocsr() if sparse.issparse(raw.X) else sparse.csr_matrix(raw.X)
program_values = {}
for row in catalog.itertuples(index=False):
    keep = [genes[g.upper()] for g in str(row.independent_genes).split(";") if g.upper() in genes]
    if len(keep) < 3:
        continue
    program_values[f"{row.family}::{row.gene_set}"] = np.asarray(x[:, keep].sum(axis=1)).ravel()

nodes = pd.read_csv(P6 / "phase_a/T0_STATE_NODE_ASSIGNMENTS.csv")
rows = []
for (root_id, branch_id), group in nodes.groupby(["root_id", "branch_id"], sort=True):
    selected = cells.metacell_id.isin(group.unit_id).to_numpy()
    for score_id, counts in program_values.items():
        total = float(counts[selected].sum())
        for label, indices in cells.loc[selected].groupby("published_cell_type").groups.items():
            values = counts[np.asarray(indices)]
            rows.append({"root_id": root_id, "branch_id": branch_id, "score_id": score_id, "published_cell_type": label, "n_cells": len(values), "n_cells_with_any_program_transcript": int((values > 0).sum()), "program_transcript_sum": float(values.sum()), "program_transcript_fraction_within_branch": float(values.sum() / total) if total else np.nan, "program_transcripts_per_cell": float(values.mean())})
frame = pd.DataFrame(rows)
frame.to_csv(OUT / "BRANCH_PROGRAM_TRANSCRIPT_ATTRIBUTION.csv", index=False)
print(frame.loc[frame.score_id.eq("external_curated::PROLIFERATION")].sort_values(["branch_id", "program_transcript_fraction_within_branch"], ascending=[True, False]).groupby("branch_id").head(3).to_string(index=False), flush=True)
