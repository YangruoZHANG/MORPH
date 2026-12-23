"""Replay core marker statistics using only the compact delivered inputs."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
OUT=Path(__file__).resolve().parent;DATA=OUT/'minimal_statistical_inputs'
sys.path.insert(0,str(OUT/'code/validation/external_biology'))
from score_bulk import score
sys.path.insert(0,str(OUT/'code/cross_method'))
from score_external_comparison import score_ref

def main():
    checks=[]
    states=pd.read_parquet(DATA/'fixed_panel_state_expression.parquet')
    old=pd.read_csv(OUT/'03_internal_quartile_expression.csv')
    for (c,v,g,s),a in states.groupby(['cohort','count_view','gene','quartile']):
        target=old[(old.cohort==c)&(old.view==v)&(old.gene==g)&(old.stage==s)].iloc[0]
        checks.append(dict(item=f'{c}/{v}/{g}/{s} mean, median, SD, n',passed=bool(np.allclose([a.expression.mean(),a.expression.median(),a.expression.std(ddof=0),len(a)],[target['mean'],target['median'],target.sd,target.n_states],atol=1e-12))))
    target=pd.read_parquet(DATA/'R1_original_serialized_target_effects.parquet').set_index('gene').effect
    panel=['MZB1','PRDM1','TNFRSF17','DERL3','SLAMF7','TENT5C']
    for acc,rename,k,n in [('GSE219011',False,6,6),('GSE194123',False,5,5),('GSE194123',True,6,6)]:
        expr=pd.read_parquet(DATA/f'{acc}_measured_gene_expression.parquet');meta=pd.read_csv(DATA/f'{acc}_metadata.tsv',sep='\t',index_col=0)
        if rename:expr=expr.rename(index={'FAM46C':'TENT5C'})
        su,detail,_,_=score(expr,meta,target,panel,20261121)
        checks.append(dict(item=f'{acc} alias corrected={rename} marker counts',passed=su['n_concordant']==k and su['n_evaluable']==n))
        if rename:tent=detail.set_index('gene_symbol').loc['TENT5C','reference_effect']
    expected=pd.read_csv(OUT/'GENE_DISJOINT_BCELL_EXTERNAL_CONCORDANCE.csv')
    for view in ['WholeCell','Nuclear']:
        methods=pd.read_csv(OUT/f'existing_gene_disjoint_refit_matching/{view}/method_effects.csv')
        for acc in ['GSE219011','GSE194123']:
            ref=pd.read_csv(OUT/f'code/cross_method/reference/{acc}_all_measured_effects.csv')
            if acc=='GSE194123':ref=pd.concat([ref[~ref.gene_symbol.eq('TENT5C')],pd.DataFrame([dict(gene_symbol='TENT5C',reference_effect=tent)])],ignore_index=True)
            su,_=score_ref(methods,ref,acc,'Secretory');old=expected[(expected.fitting_view==view)&(expected.reference_id==acc)&(expected.panel=='Secretory')].set_index('method')
            for r in su.itertuples():checks.append(dict(item=f'Existing gene-excluded {view}/{acc}/{r.method}',passed=r.n_evaluable==old.loc[r.method,'n_evaluable'] and r.n_concordant==old.loc[r.method,'n_concordant'] and np.isclose(r.effect_spearman_rho,old.loc[r.method,'effect_spearman_rho'],atol=1e-12)))
    pd.DataFrame(checks).to_csv(OUT/'minimal_replay_checks.csv',index=False)
    assert all(r['passed'] for r in checks)
    print('PASS:',len(checks),'compact-input checks; no raw Xenium/GEO or core algorithm required')

if __name__=='__main__':main()
