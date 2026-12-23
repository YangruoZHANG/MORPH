"""Observed-depth negative controls and known two-state count controls."""
import os,sys,json,math
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='2'
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
for p in ['algorithm/experimental','algorithm/experimental/final_tree_method_development']:sys.path.insert(0,str(ROOT/p))
import numpy as np
import pandas as pd
import anndata as ad
from scipy import sparse
from sklearn.metrics import adjusted_rand_score
import branch_program_estimator_v9 as OLD
from null_checked_state_estimator_v36_20261024 import stable_hvg_kmeans
BASE=ROOT/'outputs/NicheForest_current_research_freeze_20261024'
OUT=ROOT/'outputs/Null_checked_state_revision_v36_20261024/controls'

def main():
    OUT.mkdir(exist_ok=True,parents=True);raw=ad.read_h5ad(BASE/'data/BREAST_ORIGINAL_COUNTS.h5ad');obs=pd.read_csv(BASE/'data/MODEL_CELL_INPUT.csv');x=sparse.csr_matrix(raw.X)[obs.raw_row.to_numpy(int)]
    protocol={'role':'Synthetic mechanism controls parameterized by measured library sizes/gene proportions, not new biological observations. All generated count matrices/truth saved.',
              'cases':'Three previously declared original cohorts.10independent null draws and10two-state positive draws per cohort.400cells sampled from measured library-size distribution,300/313measured-gene proportions retained.',
              'null':'Per-cell multinomial counts from ONE shared gene-proportion vector. Library-depth variation exists, no state/branch process.',
              'positive':'Two equally assigned profiles. First10genes ranked by measured abundance upregulated4x in profileA and next10in profileB. This is explicitly simulated truth and never used to fit either classifier.',
              'selection':'Original raw-log selector versus count-aware eigenvalue permutation null99draws,p<=.05 followed by the fixed original complexity/stability rule. No threshold chosen from outcomes.',
              'metrics':'False multistate calls on one-state null; detection and ARI on two-state control. Discovery p is internal to the estimator, not a biological enrichment claim.'}
    (OUT/'PROTOCOL.json').write_text(json.dumps(protocol,indent=2));rows=[]
    for ci,(rid,identity) in enumerate([('R0','Stromal'),('R1','B_cell'),('R2','Malignant_epithelial')]):
        frame=pd.read_csv(ROOT/f'outputs/Count_aware_program_revision_v33_20261024/real_data/{rid}_{identity}/NODE_ASSIGNMENTS.csv');counts=x[frame.node_id.to_numpy(int)].toarray();library=counts.sum(1).astype(int);freq=counts.sum(0)/counts.sum();genes=np.argsort(freq)[::-1];pa=freq.copy();pb=freq.copy();pa[genes[:10]]*=4;pb[genes[10:20]]*=4;pa/=pa.sum();pb/=pb.sum()
        for mode in ['one_state_null','two_state_positive']:
            for repeat in range(10):
                seed=202613000+ci*100+repeat+(50 if mode=='two_state_positive' else 0);dest=OUT/f'{rid}_{mode}_{seed}';dest.mkdir(exist_ok=True)
                if (dest/'SCORES.csv').exists():rows+=pd.read_csv(dest/'SCORES.csv').to_dict('records');continue
                rng=np.random.default_rng(seed);depth=rng.choice(library,400,replace=True);truth=np.tile([0,1],200) if mode=='two_state_positive' else np.zeros(400,int);rng.shuffle(truth)
                simulated=np.array([rng.multinomial(int(n),freq if mode=='one_state_null' else pa if t==0 else pb) for n,t in zip(depth,truth)])
                np.savez_compressed(dest/'EXACT_SIMULATED_COUNTS_TRUTH.npz',counts=simulated,truth=truth,depth=depth)
                for name,est in [('RawLog_ForcedMultistate',OLD),('CountAware_NullChecked',sys.modules['null_checked_state_estimator_v36_20261024'])]:
                    labels,audit=est.stable_hvg_kmeans(simulated,list(range(400)),complexity_penalty=.1);pred=np.array([labels[i] for i in range(400)]);k=len(np.unique(pred));row={'root_id':rid,'identity':identity,'mode':mode,'seed':seed,'method':name,'selected_states':k,'multistate_call':k>1,'ARI_to_truth':adjusted_rand_score(truth,pred)};rows.append(row);pd.DataFrame(audit).to_csv(dest/f'{name}_SELECTION_AUDIT.csv',index=False)
                pd.DataFrame(rows[-2:]).to_csv(dest/'SCORES.csv',index=False);pd.DataFrame(rows).to_csv(OUT/'ALL_SCORES.partial.csv',index=False)
            print(rid,mode,'ten controls complete',flush=True)
    a=pd.DataFrame(rows);a.to_csv(OUT/'ALL_SCORES.csv',index=False);summary=a.groupby(['mode','method']).agg(n_datasets=('seed','size'),multistate_rate=('multistate_call','mean'),mean_ARI=('ARI_to_truth','mean'));summary.to_csv(OUT/'CONTROL_SUMMARY.csv');print(summary.to_string(),flush=True)

if __name__=='__main__':main()
