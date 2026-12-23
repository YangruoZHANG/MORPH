"""Apply the one-state safeguard to recorded full-cohort proposals."""
import os,sys,json
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='2'
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'algorithm/experimental'))
import numpy as np
import pandas as pd
import anndata as ad
from scipy import sparse
from count_evidence_state_estimator_v37_20261024 import accept_proposal
BASE=ROOT/'outputs/NicheForest_current_research_freeze_20261024'
OUT=ROOT/'outputs/Count_evidence_state_revision_v37_20261024/real_data'

def main():
    OUT.mkdir(exist_ok=True,parents=True);a=ad.read_h5ad(BASE/'data/BREAST_ORIGINAL_COUNTS.h5ad');obs=pd.read_csv(BASE/'data/MODEL_CELL_INPUT.csv');x=sparse.csr_matrix(a.X)[obs.raw_row.to_numpy(int)];rows=[]
    for rid,identity in [('R0','Stromal'),('R1','B_cell'),('R2','Malignant_epithelial')]:
        source=ROOT/f'outputs/Count_aware_program_revision_v33_20261024/real_data/{rid}_{identity}';frame=pd.read_csv(source/'NODE_ASSIGNMENTS.csv');counts=x[frame.node_id.to_numpy(int)].toarray();labels=frame.learned_expression_program.to_numpy();accepted,evidence=accept_proposal(counts,labels);dest=OUT/f'{rid}_{identity}';dest.mkdir(exist_ok=True)
        if not accepted:frame.learned_expression_program='b0'
        frame.to_csv(dest/'NODE_ASSIGNMENTS.csv',index=False)
        evidence.update({'root_id':rid,'identity':identity,'accepted_multiple_expression_states':accepted,'n_final_expression_states':frame.learned_expression_program.nunique(),'full_constructor_accepted':False});(dest/'STATE_EVIDENCE.json').write_text(json.dumps(evidence,indent=2));rows.append(evidence)
        aggregates=[]
        for label in np.unique(labels):
            keep=labels==label;pooled=counts[keep].sum(0);other=counts[~keep].sum(0);p=(pooled+.5)/(pooled.sum()+.5*len(pooled));q=(other+.5)/(other.sum()+.5*len(other));lfc=np.log2(p/q);top=np.argsort(lfc)[::-1][:15]
            aggregates.extend({'root_id':rid,'identity':identity,'state':label,'gene':str(a.var_names[j]),'pooled_log2_ratio_to_other_state':float(lfc[j]),'fraction_detected':float(np.mean(counts[keep,j]>0)),'descriptive_only':True} for j in top)
        pd.DataFrame(aggregates).to_csv(dest/'DESCRIPTIVE_TOP_STATE_GENES.csv',index=False)
        pd.crosstab(frame.learned_expression_program,frame.published_cell_type).to_csv(dest/'ORIGINAL_ANNOTATION_COMPOSITION.csv')
        print(json.dumps(evidence),flush=True);print(pd.DataFrame(aggregates).to_string(index=False),flush=True)
    pd.DataFrame(rows).to_csv(OUT/'ALL_REAL_STATE_EVIDENCE.csv',index=False)

if __name__=='__main__':main()
