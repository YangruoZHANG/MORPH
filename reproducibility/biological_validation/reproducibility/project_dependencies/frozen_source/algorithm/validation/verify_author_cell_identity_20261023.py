"""Verify original-paper cell ids by matching their complete gene counts."""

import hashlib
import json
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
from scipy import sparse


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/Manuscript_method_biology_alignment_20261022"
SOURCE = OUT / "published_annotations/xe1_cell_feature_matrix.h5"

with h5py.File(SOURCE, "r") as handle:
    group = handle["matrix"]
    matrix = sparse.csc_matrix((group["data"][:], group["indices"][:], group["indptr"][:]), shape=tuple(group["shape"][:])).T.tocsr()
    names = pd.Index([v.decode() for v in group["barcodes"][:]])
    genes = pd.Index([v.decode().upper() for v in group["features"]["name"][:]])
raw = ad.read_h5ad(ROOT / "outputs/NicheForest_paper_frozen_candidate/P6_frozen_breast/relation_input/event/synthetic.h5ad")
cell_ids = pd.Index(raw.obs_names.astype(str).str.replace("CELL_", "", regex=False))
row_index = names.get_indexer(cell_ids)
gene_index = genes.get_indexer(pd.Index(raw.var_names.astype(str).str.upper()))
if (row_index < 0).any() or (gene_index < 0).any():
    raise AssertionError("Cell/gene identities are incomplete in original raw matrix")
original = matrix[row_index][:, gene_index]
current = raw.X.tocsr() if sparse.issparse(raw.X) else sparse.csr_matrix(raw.X)
diff = (original.astype(float) - current.astype(float)).tocsr()
diff.eliminate_zeros()
summary = {
    "original_matrix_md5": hashlib.md5(SOURCE.read_bytes()).hexdigest(),
    "expected_original_matrix_md5": "3bfd29015fa8bacb821d9c9ee86bedaa",
    "original_matrix_source": "https://zenodo.org/records/10076046/files/xe1_cell_feature_matrix.h5?download=1",
    "n_existing_cells": raw.n_obs,
    "n_existing_genes": raw.n_vars,
    "counts_compared": raw.n_obs * raw.n_vars,
    "nonidentical_count_entries": int(diff.nnz),
    "max_absolute_count_difference": float(np.max(np.abs(diff.data))) if diff.nnz else 0.0,
    "published_cell_ids_verified_by_all_gene_counts": diff.nnz == 0,
}
(OUT / "PUBLISHED_CELL_IDENTITY_EXPRESSION_VERIFICATION.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2), flush=True)
if diff.nnz:
    raise AssertionError("Published numeric ids cannot be trusted without resolving this count mismatch")
