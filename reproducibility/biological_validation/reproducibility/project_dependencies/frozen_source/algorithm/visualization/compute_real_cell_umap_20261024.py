"""Tree-blind reference UMAP and actual transform for every original cell.

No metacell jitter, root-conditioned offsets, or reuse of node-array indices.
This coordinate system is display only and never enters forest inference.
"""
import os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='2'
os.environ['NUMBA_NUM_THREADS']='4';os.environ['NUMBA_CACHE_DIR']=str(ROOT/'tmp/numba_real_cell_umap')
import json,pickle,hashlib
import numpy as np
import pandas as pd
import anndata as ad
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.manifold import trustworthiness
from sklearn.neighbors import NearestNeighbors
OUT=ROOT/'outputs/Actual_cell_UMAP_20261024'
PROTOCOL={'input':'All167780 original breast cells and313 measured genes. Published labels, roots, trees, pseudotime and outcome programs are NOT inputs to fitting.',
 'preprocess':'All-cell theta100 NB Pearson residuals clipped sqrt(N), global PCA30, float32. Every cell keeps exact original cell ID and raw row.',
 'embedding':'Fit UMAP n_neighbors50 min_dist0.05 n_components2 random_state42 on20000 uniformly sampled actual cells without replacement, sample seed202610480; use native UMAP transform for all remaining cells in15000-cell batches. Reference embedding and transformed coordinates explicitly distinguished.',
 'semantics':'Reference UMAP of actual expression features, not synthetic jitter around metacells. Does not affect roots or any inferred edge. A spatial anchor has no expression coordinate; only actual source cells can be marked in this space.',
 'selection':'One declared layout, no selection for root separation or favorable biological scores; save sampled IDs and fitted model.'}

def run():
 OUT.mkdir(exist_ok=True,parents=True);p=OUT/'PROTOCOL.json'
 if p.exists():assert json.loads(p.read_text())==PROTOCOL
 else:p.write_text(json.dumps(PROTOCOL,indent=2))
 if (OUT/'RAW_CELL_UMAP_COORDINATES.csv').exists() and (OUT/'GEOMETRY_AUDIT.json').exists():print('Existing audited real-cell coordinates retained',flush=True);return
 raw=ad.read_h5ad(ROOT/'outputs/NicheForest_paper_frozen_candidate/P6_frozen_breast/relation_input/event/synthetic.h5ad')
 model_file=OUT/'FITTED_REFERENCE_UMAP.pkl'
 if model_file.exists() and (OUT/'RAW_CELL_PCA30.npy').exists():
  print('Loading saved fitted reference (no refit)',flush=True)
  with model_file.open('rb') as handle:saved=pickle.load(handle)
  model=saved['umap'];pca=saved['pca'];frequency=saved['gene_frequency'];pc=np.load(OUT/'RAW_CELL_PCA30.npy')
 else:
  x=raw.X.toarray().astype(np.float32) if sparse.issparse(raw.X) else np.asarray(raw.X,dtype=np.float32)
  depth=np.maximum(x.sum(1),1);frequency=x.sum(0)/max(x.sum(),1);mu=depth[:,None]*frequency[None,:]
  residual=np.clip((x-mu)/np.sqrt(np.maximum(mu+mu*mu/100,1e-8)),-np.sqrt(len(x)),np.sqrt(len(x)))
  del x,mu
  pca=PCA(30,random_state=42);pc=pca.fit_transform(residual).astype(np.float32);del residual
  np.save(OUT/'RAW_CELL_PCA30.npy',pc);model=None
 ids=np.sort(np.random.default_rng(202610480).choice(raw.n_obs,min(20000,raw.n_obs),replace=False))
 pd.DataFrame({'raw_row':ids,'cell_name':raw.obs_names[ids]}).to_csv(OUT/'REFERENCE_CELLS.csv',index=False)
 import umap
 print('Fitting one tree-blind reference UMAP',len(ids),flush=True)
 if model is None:
  model=umap.UMAP(n_neighbors=50,min_dist=.05,n_components=2,random_state=42,n_jobs=1,transform_seed=42);model.fit(pc[ids])
  with model_file.open('wb') as handle:pickle.dump({'umap':model,'pca':pca,'gene_frequency':frequency,'protocol':PROTOCOL},handle)
 coordinates=np.zeros((raw.n_obs,2),np.float32);coordinates[ids]=model.embedding_
 remaining=np.setdiff1d(np.arange(raw.n_obs),ids)
 for start in range(0,len(remaining),15000):
  batch=remaining[start:start+15000];cache=OUT/f'transformed_batch_{start:06d}.npy'
  if cache.exists():coordinates[batch]=np.load(cache)
  else:
   coordinates[batch]=model.transform(pc[batch]);np.save(cache,coordinates[batch])
  print('Transformed real cells',min(start+15000,len(remaining)),'/',len(remaining),flush=True)
 out=pd.DataFrame({'raw_row':np.arange(raw.n_obs),'cell_name':raw.obs_names.astype(str).str.replace('CELL_','',regex=False),'umap_1':coordinates[:,0],'umap_2':coordinates[:,1],'is_reference_fit':np.isin(np.arange(raw.n_obs),ids)})
 mapped=np.isfinite(coordinates).all(axis=1);out['is_mapped']=mapped
 assert out.cell_name.is_unique
 out.loc[~mapped].to_csv(OUT/'UNMAPPED_CELL_AUDIT.csv',index=False)
 assert mapped.mean()>=.99,('Reference UMAP unsuitable: >1% cells unmapped',int((~mapped).sum()))
 out.to_csv(OUT/'RAW_CELL_UMAP_COORDINATES.csv',index=False)
 check=np.random.default_rng(202610481).choice(np.flatnonzero(mapped),2000,replace=False)
 trust=float(trustworthiness(pc[check],coordinates[check],n_neighbors=15))
 n1=NearestNeighbors(n_neighbors=16).fit(pc[check]).kneighbors(return_distance=False)[:,:15]
 n2=NearestNeighbors(n_neighbors=16).fit(coordinates[check]).kneighbors(return_distance=False)[:,:15]
 recall=float(np.mean([len(set(a)&set(b))/15 for a,b in zip(n1,n2)]))
 (OUT/'GEOMETRY_AUDIT.json').write_text(json.dumps({'n_original_cells':raw.n_obs,'n_reference_cells':len(ids),'n_native_transformed_cells':len(remaining),'n_unmapped':int((~mapped).sum()),'unmapped_policy':'Explicitly excluded from embedding-only views, never imputed or removed from inference','sampled_2000_trustworthiness_k15':trust,'sampled_2000_knn_recall_k15':recall,'fit_uses_root_or_tree_labels':False,'synthetic_jitter':False},indent=2))
 print('Actual-cell UMAP complete',trust,recall,flush=True)

if __name__=='__main__':run()
