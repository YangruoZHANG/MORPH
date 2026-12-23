"""Audit the different normalization used by the graph and state estimator."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='2'
from pathlib import Path
import json,math
import numpy as np
import pandas as pd
import anndata as ad
from scipy import sparse
from scipy.stats import spearmanr
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'outputs/NicheForest_current_research_freeze_20261024'
OUT=ROOT/'outputs/Count_aware_program_revision_v33_20261024'

def residual(x):
    depth=np.maximum(x.sum(1),1);freq=x.sum(0)/max(x.sum(),1);mu=depth[:,None]*freq
    return np.clip((x-mu)/np.sqrt(np.maximum(mu+mu*mu/100,1e-8)),-np.sqrt(len(x)),np.sqrt(len(x)))

def audit(x,labels):
    depth=x.sum(1);n_hvg=min(x.shape[1],max(10,int(math.ceil(2*math.sqrt(x.shape[1])))))
    raw=np.log1p(x);genes=np.argsort(raw.var(0),kind='mergesort')[-n_hvg:]
    old=PCA(3,random_state=20260810).fit_transform(StandardScaler().fit_transform(raw[:,genes]))
    r=residual(x);newgenes=np.argsort(r.var(0),kind='mergesort')[-n_hvg:]
    new=PCA(3,random_state=20260810).fit_transform(StandardScaler().fit_transform(r[:,newgenes]))
    eta=sum(np.sum(labels==q)*(depth[labels==q].mean()-depth.mean())**2 for q in np.unique(labels))/max(np.sum((depth-depth.mean())**2),1e-12)
    return {'n_cells':len(x),'raw_program_PC1_depth_spearman':float(spearmanr(old[:,0],depth).statistic),'pearson_program_PC1_depth_spearman':float(spearmanr(new[:,0],depth).statistic),'old_program_explained_depth_variance_eta2':float(eta),'raw_program_top_HVG_indices':list(map(int,genes)),'count_aware_top_HVG_indices':list(map(int,newgenes))}

def main():
    OUT.mkdir(exist_ok=True);raw=ad.read_h5ad(BASE/'data/BREAST_ORIGINAL_COUNTS.h5ad');obs=pd.read_csv(BASE/'data/MODEL_CELL_INPUT.csv');x=sparse.csr_matrix(raw.X)[obs.raw_row.to_numpy(int)]
    rows=[]
    for rid,identity in [('R0','Stromal'),('R1','B_cell'),('R2','Malignant_epithelial')]:
        frame=pd.read_csv(ROOT/f'outputs/Real_program_consistency_v29_20261024/{rid}_{identity}/NODE_ASSIGNMENTS.csv');ids=frame.node_id.to_numpy(int)
        record=audit(x[ids].toarray().astype(float),frame.learned_expression_program.to_numpy());record.update({'root_id':rid,'identity':identity});rows.append(record);print(json.dumps(record),flush=True)
    (OUT/'NORMALIZATION_MISMATCH_AUDIT.json').write_text(json.dumps(rows,indent=2))

if __name__=='__main__':main()
