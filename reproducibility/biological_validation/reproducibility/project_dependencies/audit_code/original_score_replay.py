"""Replay original R0/R2 scoring functions in an isolated output directory."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
OUT=Path(__file__).resolve().parent;REPO=OUT.parents[1];BASE=REPO/'outputs/biological_reference_validation_20261121';DEST=OUT/'original_score_replay'
sys.path.insert(0,str(REPO/'validation/external_biology'))
import score_ecm
from malignant_followup import local_target,analyze

class ReadOnlyInputsIsolatedOutputs:
    """Only source-file paths are routed; the original scorer is unchanged."""
    def __truediv__(self,relative):
        relative=str(relative)
        if relative in ['data/external_references','data/target_gene_effects.csv','data/target_programmes.csv']:return BASE/relative
        return DEST/relative

def compare(new,old,keys,cols,label):
    merged=old.merge(new,on=keys,suffixes=('_old','_replay'),how='outer',indicator=True);assert merged['_merge'].eq('both').all()
    rows=[]
    for col in cols:
        a=pd.to_numeric(merged[col+'_old'],errors='coerce').to_numpy();b=pd.to_numeric(merged[col+'_replay'],errors='coerce').to_numpy();ok=np.isclose(a,b,atol=1e-10,rtol=1e-10,equal_nan=True)
        rows.append(dict(analysis=label,metric=col,n_rows=len(a),max_abs_error=np.nanmax(np.abs(a-b)) if np.isfinite(a-b).any() else 0.,passed=bool(ok.all())))
    return rows

def main():
    (DEST/'data').mkdir(parents=True,exist_ok=True);(DEST/'metrics').mkdir(exist_ok=True)
    score_ecm.run(ReadOnlyInputsIsolatedOutputs(),20261121)
    checks=compare(pd.read_csv(DEST/'metrics/GSE110021/ecm_activation_concordance.csv'),pd.read_csv(BASE/'metrics/GSE110021/ecm_activation_concordance.csv'),['cohort','day'],['n_evaluable','n_concordant','direction_ci_low','direction_ci_high','effect_spearman_rho'],'original_R0_and_secondary_stromal')
    expr,target,panels=local_target(REPO,BASE,DEST);old=pd.read_csv(BASE/'malignant_followup/dataset_programme_summary.csv');allrows=[];genes=[]
    for (acc,tag),sub in old.groupby(['accession','analysis'],sort=False):
        e=pd.read_csv(BASE/f'malignant_followup/{acc}_{tag}_sample_expression.csv',index_col=0)
        meta=pd.read_csv(BASE/f'malignant_followup/{acc}_{tag}_sample_audit.tsv',sep='\t',index_col=0).loc[e.index]
        rows,detail,_=analyze(acc,e.T,meta,sub.design.iloc[0]=='paired',tag,expr,target,panels,DEST);allrows.extend(rows);genes.extend(detail)
    new=pd.DataFrame(allrows);new.to_csv(DEST/'R2_original_programme_replay.csv',index=False);detail=pd.DataFrame(genes);detail.to_csv(DEST/'R2_original_gene_replay.csv',index=False)
    checks+=compare(new,old,['accession','analysis','programme'],['n','k','effect_rho','reference_programme_delta','programme_low','programme_high'],'original_R2_all_programmes_and_subtypes')
    checks+=compare(detail,pd.read_csv(BASE/'malignant_followup/per_gene_effects.csv'),['accession','analysis','programme','gene'],['morph_delta','reference_delta','reference_low','reference_high','morph_standardized','reference_standardized'],'original_R2_all_genes')
    df=pd.DataFrame(checks);df.to_csv(OUT/'original_R0_R2_scoring_replay_checks.csv',index=False);print(df.to_string(index=False));assert df.passed.all()

if __name__=='__main__':main()
