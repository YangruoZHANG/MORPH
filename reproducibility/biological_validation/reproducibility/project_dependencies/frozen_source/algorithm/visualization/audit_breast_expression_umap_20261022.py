"""Choose a display-only expression UMAP without using root or tree labels."""
from pathlib import Path
import json
import os
import sys

ROOT = Path(__file__).resolve().parents[2]
os.environ['NUMBA_CACHE_DIR'] = str(ROOT / 'tmp/current_frozen_numba_cache')
sys.modules['tensorflow'] = None

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.decomposition import PCA
from sklearn.manifold import trustworthiness
from sklearn.neighbors import NearestNeighbors
import umap

OUT = ROOT / 'outputs/Current_frozen_figures_corrected_20261021/source_data'
OUT.mkdir(parents=True, exist_ok=True)
adata = ad.read_h5ad(ROOT / 'outputs/tme_v7_4_3_3_anchor_bridge_all7/xenium_breast/metacell_adata.h5ad')
x = adata.X.toarray() if sp.issparse(adata.X) else np.asarray(adata.X)
x = x.astype(float)
x = np.log1p(x / np.maximum(x.sum(1, keepdims=True), 1) * 1e4)
x = np.clip((x - x.mean(0)) / np.maximum(x.std(0), .1), -10, 10)
pcs = PCA(n_components=30, random_state=42).fit_transform(x)
knn_hd = NearestNeighbors(n_neighbors=16).fit(pcs).kneighbors(return_distance=False)[:, :15]
sample = np.random.default_rng(42).choice(len(pcs), 1200, replace=False)

rows = []
coordinates = {}
for label, neighbors, mindist in [('current_25_035', 25, .35), ('local_15_015', 15, .15), ('broad_50_035', 50, .35)]:
    coord = umap.UMAP(n_neighbors=neighbors, min_dist=mindist, random_state=42, n_jobs=1).fit_transform(pcs)
    coordinates[label] = coord
    knn_ld = NearestNeighbors(n_neighbors=16).fit(coord).kneighbors(return_distance=False)[:, :15]
    overlap = np.mean([len(set(a).intersection(b)) / 15 for a, b in zip(knn_hd, knn_ld)])
    tw = trustworthiness(pcs[sample], coord[sample], n_neighbors=15)
    rows.append(dict(candidate=label, n_neighbors=neighbors, min_dist=mindist,
                     trustworthiness_15_sample1200=float(tw), knn15_overlap_all5405=float(overlap)))
    print(rows[-1], flush=True)

scores = pd.DataFrame(rows)
scores.to_csv(OUT / 'umap_display_audit.csv', index=False)
old = pd.read_csv(ROOT / 'outputs/v7_8_1_frozen_A0_trajectory_aware_embedding/xenium_breast/xenium_breast_metacells_selected_umap.csv')
assert np.array_equal(old.node_id.to_numpy(), np.arange(len(adata)))
oldxy = old[['umap_1', 'umap_2']].to_numpy()
oldknn = NearestNeighbors(n_neighbors=16).fit(oldxy).kneighbors(return_distance=False)[:, :15]
old_overlap = np.mean([len(set(a).intersection(b)) / 15 for a, b in zip(knn_hd, oldknn)])
old_tw = trustworthiness(pcs[sample], oldxy[sample], n_neighbors=15)
old_comparison = dict(candidate='old_A0_trajectory_selected',
    trustworthiness_15_sample1200=float(old_tw), knn15_overlap_all5405=float(old_overlap),
    selection_uses_frozen_A0_representative_components=True,
    comparable_expression_input_for_diagnostic=True)
pd.DataFrame([old_comparison]).to_csv(OUT / 'umap_old_A0_comparison.csv', index=False)
print(old_comparison, flush=True)
best = scores.sort_values(['trustworthiness_15_sample1200', 'knn15_overlap_all5405'], ascending=False).iloc[0]
baseline = scores.iloc[0]
# A change below 0.005 in trustworthiness does not justify disrupting the approved layout.
selected = str(best.candidate) if best.trustworthiness_15_sample1200 - baseline.trustworthiness_15_sample1200 >= .005 else 'current_25_035'
coord = coordinates[selected]
pd.DataFrame(dict(node_id=np.arange(len(adata)), unit_id=adata.obs_names,
                  umap_1=coord[:, 0], umap_2=coord[:, 1])).to_csv(OUT / 'expression_only_umap.csv', index=False)
(OUT / 'umap_display_selection.json').write_text(json.dumps(dict(selected=selected,
    criterion='Highest sampled expression-neighborhood trustworthiness; retain current layout if gain < 0.005',
    uses_tree_or_root_labels=False, n_metacells=len(adata), sample_size=len(sample)), indent=2), encoding='utf-8')
print('selected', selected, flush=True)
