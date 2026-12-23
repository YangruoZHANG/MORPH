"""Separate branch-program labels from the effect of fine-edge constraints."""
from pathlib import Path
import json
import anndata as ad
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from run_conditional_gene_holdout_20261023 import evaluate,OUT,ROOT,METHOD,P6,SEEDS

protocol={'purpose':'Additional exploratory ablation: shared expression-branch labels, different fine-tree edges and rooted pseudotime',
          'comparison':'StateConstrained vs RootMSF with exact same branch labels as StateConstrained',
          'inputs':'Previously fixed gene splits, retained common support, candidate edges and weights unchanged',
          'prediction_model':'Same spatial-block ridge predictor, same held-out genes and scaling',
          'selection':'No automatic method promotion; assesses whether previous prediction differences came from branch labels or fine-tree geometry'}
target=OUT/'shared_branch_ablation';target.mkdir(exist_ok=True)
(target/'PROTOCOL.json').write_text(json.dumps(protocol,indent=2))
full=ad.read_h5ad(METHOD/'metacell_adata.h5ad')
old=pd.read_csv(P6/'phase_a/T0_STATE_NODE_ASSIGNMENTS.csv');ids=sorted(old.node_id.unique().astype(int));a=full[ids]
counts=a.X.toarray() if hasattr(a.X,'toarray') else np.asarray(a.X);coords=np.asarray(a.obsm['spatial'])
retention=pd.read_csv(OUT/'SUPPORT_RETENTION_AUDIT.csv');rows=[]
with threadpool_limits(limits=2):
    for seed in SEEDS:
        folder=OUT/str(seed)
        nn=pd.read_csv(folder/'StateConstrained_nodes.csv');bn=pd.read_csv(folder/'RootMSF_nodes.csv');be=pd.read_csv(folder/'RootMSF_edges.csv')
        split=pd.read_csv(folder/'GENE_SPLIT.csv');test=np.flatnonzero(split.role.eq('heldout'))
        lookup=nn.set_index(['root_id','node_id']).branch_id
        bn['branch_id']=[lookup.loc[(r.root_id,int(r.node_id))] for r in bn.itertuples()]
        for r in retention.loc[retention.seed.eq(seed)&retention.comparison_executed,'root_id']:
            rows.append(evaluate(r,'RootMSF_shared_branch_labels',bn,be,counts,test,coords,seed))
pd.DataFrame(rows).to_csv(target/'SHARED_BRANCH_MSF_METRICS.csv',index=False)
nf=pd.read_csv(OUT/'HELDOUT_CONSTRUCTION_METRICS.csv').query("method=='StateConstrained'").set_index(['seed','root_id'])
base=pd.DataFrame(rows).set_index(['seed','root_id'])
delta=nf[['heldout_gene_cv_R2_mean','heldout_edge_roughness']]-base[['heldout_gene_cv_R2_mean','heldout_edge_roughness']]
delta.to_csv(target/'PAIRED_FINE_EDGE_EFFECTS.csv')
summary={'n_pairs':len(delta),'mean_R2_delta_state_minus_shared_label_MSF':float(delta.heldout_gene_cv_R2_mean.mean()),
         'n_positive_R2_delta':int((delta.heldout_gene_cv_R2_mean>0).sum()),
         'n_negative_R2_delta':int((delta.heldout_gene_cv_R2_mean<0).sum()),'successor_promoted':False}
(target/'RESULT_SUMMARY.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
