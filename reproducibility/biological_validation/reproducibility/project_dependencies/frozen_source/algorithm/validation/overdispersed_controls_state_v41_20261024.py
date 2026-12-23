"""Fresh NB mechanism controls; never biological or whole-tree validation."""
import os,sys,json
from pathlib import Path
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='2'
ROOT=Path(__file__).resolve().parents[2]
for p in ['algorithm/experimental','algorithm/experimental/final_tree_method_development']:sys.path.insert(0,str(ROOT/p))
import numpy as np
import pandas as pd
import anndata as ad
from scipy import sparse
from sklearn.metrics import adjusted_rand_score
import branch_program_estimator_v9 as OLD
import count_evidence_state_estimator_v37_20261024 as NEW
BASE=ROOT/'outputs/NicheForest_current_research_freeze_20261024'
OUT=ROOT/'outputs/Overdispersed_state_controls_v41_20261024'

def main():
 OUT.mkdir(parents=True,exist_ok=True)
 protocol={'role':'Fresh negative-binomial mechanism controls, not independent biological replication or final tree acceptance.',
 'null':'Independent gene counts NB(theta=100, mean=observed sampled library depth * pooled gene profile). One underlying gene profile, variable depth and NB overdispersion.',
 'positive':'Two equal profiles; two disjoint top-ten abundance groups raised4x and renormalized. Same prespecified positive-control construction as previous multinomial test.',
 'counts':'3 observed cohorts,10null+10positive draws each,400cells each. All exact counts/truth saved; truth only scored AFTER inference.',
 'seeds':'202614500+100*cohort+repeat+[50 if positive]',
 'decision':'Existing delta plug-in BIC>0; no new fitted threshold. Report all outcomes; finite tests do not prove universal zero false positives.'}
 (OUT/'PROTOCOL.json').write_text(json.dumps(protocol,indent=2))
 raw=ad.read_h5ad(BASE/'data/BREAST_ORIGINAL_COUNTS.h5ad');obs=pd.read_csv(BASE/'data/MODEL_CELL_INPUT.csv');matrix=sparse.csr_matrix(raw.X);rows=[]
 for ci,(rid,identity) in enumerate([('R0','Stromal'),('R1','B_cell'),('R2','Malignant_epithelial')]):
  frame=pd.read_csv(ROOT/f'outputs/Count_aware_program_revision_v33_20261024/real_data/{rid}_{identity}/NODE_ASSIGNMENTS.csv');x=matrix[obs.iloc[frame.node_id.to_numpy(int)].raw_row.to_numpy(int)].toarray();depth=x.sum(1);freq=x.sum(0)/x.sum();rank=np.argsort(freq)[::-1];a=freq.copy();b=freq.copy();a[rank[:10]]*=4;b[rank[10:20]]*=4;a/=a.sum();b/=b.sum()
  for positive in [False,True]:
   for repeat in range(10):
    seed=202614500+ci*100+repeat+50*positive;dest=OUT/str(seed);dest.mkdir(exist_ok=True)
    if (dest/'SCORES.csv').exists():rows.extend(pd.read_csv(dest/'SCORES.csv').to_dict('records'));continue
    rng=np.random.default_rng(seed);truth=np.tile([0,1],200) if positive else np.zeros(400,int);rng.shuffle(truth);exposure=rng.choice(depth,400,replace=True)
    profiles=np.where(truth[:,None]==0,a,b) if positive else np.repeat(freq[None,:],400,axis=0)
    means=exposure[:,None]*profiles;counts=rng.negative_binomial(100,100/(100+means))
    np.savez_compressed(dest/'EXACT_COUNTS_TRUTH.npz',counts=counts,truth=truth,expected_exposure=exposure)
    records=[]
    for name,method in [('RawLog_ForcedMultistate',OLD),('CountAware_OneStateEvidence',NEW)]:
     labels,audit=method.stable_hvg_kmeans(counts,range(400));pred=np.array([labels[i] for i in range(400)])
     records.append({'root_id':rid,'mode':'two_state_positive' if positive else 'one_state_null','seed':seed,'method':name,'n_states':len(np.unique(pred)),'multistate_call':len(np.unique(pred))>1,'ARI':adjusted_rand_score(truth,pred)})
     pd.DataFrame(audit).to_csv(dest/(name+'_AUDIT.csv'),index=False)
    pd.DataFrame(records).to_csv(dest/'SCORES.csv',index=False);rows.extend(records)
   print(rid,'positive' if positive else 'null','complete',flush=True)
   pd.DataFrame(rows).to_csv(OUT/'ALL_SCORES.partial.csv',index=False)
 all_scores=pd.DataFrame(rows);all_scores.to_csv(OUT/'ALL_SCORES.csv',index=False);summary=all_scores.groupby(['mode','method']).agg(n=('seed','size'),multistate_rate=('multistate_call','mean'),mean_ARI=('ARI','mean'));summary.to_csv(OUT/'SUMMARY.csv');print(summary.to_string(),flush=True)

if __name__=='__main__':main()
