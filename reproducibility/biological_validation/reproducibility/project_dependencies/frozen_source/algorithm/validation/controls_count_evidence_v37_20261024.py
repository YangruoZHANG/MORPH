"""Fresh fixed-count controls for the NB profile-evidence safeguard."""
import os,sys,json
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
import count_evidence_state_estimator_v37_20261024 as NEW
BASE=ROOT/'outputs/NicheForest_current_research_freeze_20261024'
OUT=ROOT/'outputs/Count_evidence_state_revision_v37_20261024/controls'

def main():
    OUT.mkdir(exist_ok=True,parents=True);raw=ad.read_h5ad(BASE/'data/BREAST_ORIGINAL_COUNTS.h5ad');obs=pd.read_csv(BASE/'data/MODEL_CELL_INPUT.csv');x=sparse.csr_matrix(raw.X)[obs.raw_row.to_numpy(int)];rows=[]
    protocol={'role':'Fresh synthetic mechanism controls, not independent biological data or final tree validation.','cohorts':'Three fixed observed cohorts supply measured library-size distributions and pooled gene proportions. New seeds202613400..202613659,10null and10positive draws each,400cells each.','null':'One multinomial gene profile with variable sampled observed library depths. No states/branches.','positive':'Two equal profiles with disjoint10most-abundant-gene groups raised4x, same fixed scheme as earlier diagnostic. No truth enters inference.','method':'Original raw-log forced2..6 selector versus count-aware stable proposal plus one-profile NB theta100 plug-in BIC safeguard. ThresholdDeltaBIC>0fixed before these outcomes. No optimized mixture-likelihood or exact Bayes-factor claim.','gate':'Report every null false call and every positive detection/ARI. Engineering component only, not a whole-model superiority or publication acceptance gate.'}
    (OUT/'PROTOCOL.json').write_text(json.dumps(protocol,indent=2))
    for ci,(rid,identity) in enumerate([('R0','Stromal'),('R1','B_cell'),('R2','Malignant_epithelial')]):
        f=pd.read_csv(ROOT/f'outputs/Count_aware_program_revision_v33_20261024/real_data/{rid}_{identity}/NODE_ASSIGNMENTS.csv');counts=x[f.node_id.to_numpy(int)].toarray();depths=counts.sum(1).astype(int);freq=counts.sum(0)/counts.sum();ix=np.argsort(freq)[::-1];pa=freq.copy();pb=freq.copy();pa[ix[:10]]*=4;pb[ix[10:20]]*=4;pa/=pa.sum();pb/=pb.sum()
        for mode in ['one_state_null','two_state_positive']:
            for repeat in range(10):
                seed=202613400+ci*100+repeat+(50 if mode=='two_state_positive' else 0);dest=OUT/f'{rid}_{mode}_{seed}';dest.mkdir(exist_ok=True)
                if (dest/'SCORES.csv').exists():rows+=pd.read_csv(dest/'SCORES.csv').to_dict('records');continue
                rng=np.random.default_rng(seed);depth=rng.choice(depths,400,replace=True);truth=np.tile([0,1],200) if mode=='two_state_positive' else np.zeros(400,int);rng.shuffle(truth);data=np.array([rng.multinomial(int(n),freq if mode=='one_state_null' else pa if t==0 else pb) for n,t in zip(depth,truth)])
                np.savez_compressed(dest/'EXACT_COUNTS_TRUTH.npz',counts=data,truth=truth,depth=depth)
                local=[]
                for name,model in [('RawLog_ForcedMultistate',OLD),('CountAware_OneStateEvidence',NEW)]:
                    labels,audit=model.stable_hvg_kmeans(data,list(range(400)),complexity_penalty=.1);pred=np.array([labels[i] for i in range(400)]);k=len(np.unique(pred));local.append({'root_id':rid,'mode':mode,'seed':seed,'method':name,'selected_states':k,'multistate_call':k>1,'ARI_to_truth':adjusted_rand_score(truth,pred)});pd.DataFrame(audit).to_csv(dest/(name+'_AUDIT.csv'),index=False)
                pd.DataFrame(local).to_csv(dest/'SCORES.csv',index=False);rows+=local;pd.DataFrame(rows).to_csv(OUT/'ALL_SCORES.partial.csv',index=False)
            print(rid,mode,'controls complete',flush=True)
    a=pd.DataFrame(rows);a.to_csv(OUT/'ALL_SCORES.csv',index=False);summary=a.groupby(['mode','method']).agg(n_datasets=('seed','size'),multistate_rate=('multistate_call','mean'),mean_ARI=('ARI_to_truth','mean'));summary.to_csv(OUT/'CONTROL_SUMMARY.csv');print(summary.to_string(),flush=True)

if __name__=='__main__':main()
