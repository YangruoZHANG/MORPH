"""Disjoint-gene state-by-reference-stage diagnostics using existing full inputs."""
from pathlib import Path
import sys,hashlib
import numpy as np
import pandas as pd
from scipy.stats import rankdata
OUT=Path(__file__).resolve().parent;REPO=OUT.parents[1];BASE=REPO/'outputs/biological_reference_validation_20261121'
sys.path.insert(0,str(REPO/'validation/external_biology'))
from malignant_followup import read66301,series,probes,map_probes,lesurf_metadata
sys.path.insert(0,str(OUT));import run_audit as a

def similarity(c,acc,e,meta):
    z=np.load(BASE/'data/state_expression_Nuclear.npz',allow_pickle=True);genes=pd.Index(z['genes']);states=pd.read_parquet(BASE/'data/target_states.parquet');m=states[(states.cohort==c)&(states.count_view=='Nuclear')]
    excluded=set(sum(a.PANELS.values(),[]));common=[g for g in genes if g in e.index and g not in excluded]
    x=z['expression'][m.state_id][:,genes.get_indexer(common)];y=e.loc[common].to_numpy().T
    good=(x.std(0)>0)&(y.std(0)>0)&np.isfinite(y).all(0)
    common=np.array(common)[good];x=x[:,good];y=y[:,good]
    assert len(common)>=10
    x=(x-x.mean(0))/x.std(0);y=(y-y.mean(0))/y.std(0)
    rx=np.apply_along_axis(rankdata,1,x);ry=np.apply_along_axis(rankdata,1,y);rx-=rx.mean(1,keepdims=True);ry-=ry.mean(1,keepdims=True)
    sim=(rx@ry.T)/(np.linalg.norm(rx,axis=1)[:,None]*np.linalg.norm(ry,axis=1)[None,:])
    by=pd.DataFrame(sim,columns=e.columns);stages=meta.loc[e.columns,'diagnostic_stage']
    grouped=by.T.groupby(stages).mean().T;grouped.columns=[acc+'::'+str(col) for col in grouped.columns]
    grouped.index=m.state_id.to_numpy();grouped.index.name='state_id'
    pd.DataFrame({'gene':common}).to_csv(OUT/f'{acc}_stage_similarity_disjoint_genes.csv',index=False)
    return grouped,dict(cohort=c,reference_id=acc,n_states=len(m),n_reference_profiles=len(e.columns),n_shared_disjoint_variable_genes=len(common),stage_groups=';'.join(grouped.columns),status='EXPLORATORY_UNCALIBRATED_SIMILARITY',reason='Mean across sample-level disjoint-gene similarities per author stage/condition. No match calls or coverage interval.')

def main():
    cache=BASE/'malignant_followup/references';rows=[];matrices=[];sources=[]
    e=pd.read_parquet(BASE/'data/expression_GSE110021.parquet');m=pd.read_csv(BASE/'data/metadata_GSE110021.tsv',sep='\t',index_col=0);m['diagnostic_stage']='D'+m.day.astype(str)+'_'+m.treatment
    r,rec=similarity('R0-b0','GSE110021',e,m);r.to_csv(OUT/'R0_state_by_reference_stage_similarity.csv');rows.append(rec)
    for acc in ['GSE66301','GSE41227','GSE59246','GSE3893_GPL570']:
        if acc=='GSE66301':
            e,m=read66301(cache);used=[cache/'GSE66301_DCIS_vs_IDC_six_pairs.xlsx']
        elif acc=='GSE3893_GPL570':
            e=pd.read_parquet(BASE/'data/expression_GSE3893_GPL570.parquet');m=pd.read_csv(BASE/'data/metadata_GSE3893.tsv',sep='\t',index_col=0).loc[e.columns];used=[BASE/'data/expression_GSE3893_GPL570.parquet',BASE/'data/metadata_GSE3893.tsv']
        else:
            path=cache/f'{acc}_series_matrix.txt.gz';e,m=series(path)
            if acc=='GSE59246':m=lesurf_metadata(m);e=e.loc[:,m.index];platform=cache/'GPL13607_platform_table.soft.gz'
            else:m['stage']=m.title.str.extract(r'^(DCIS|IBC)')[0].replace('IBC','IDC');platform=cache/'GPL1352.annot.gz'
            e=map_probes(e,probes(platform));used=[path,platform]
        m['diagnostic_stage']=m.stage
        r,rec=similarity('R2-b0',acc,e,m);matrices.append(r);rows.append(rec)
        for p in used:sources.append(dict(path=str(p.relative_to(REPO)),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    pd.concat(matrices,axis=1).to_csv(OUT/'R2_state_by_reference_stage_similarity.csv')
    pd.DataFrame(rows).to_csv(OUT/'reference_stage_similarity_design.csv',index=False);pd.DataFrame(sources).to_csv(OUT/'reference_stage_similarity_source_hashes.csv',index=False)
    print(pd.DataFrame(rows)[['reference_id','n_states','n_reference_profiles','n_shared_disjoint_variable_genes']].to_string(index=False))

if __name__=='__main__':main()
