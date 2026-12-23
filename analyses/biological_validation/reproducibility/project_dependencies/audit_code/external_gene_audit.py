"""All measured-gene denominators and endpoint values, including exclusions."""
from pathlib import Path
import numpy as np
import pandas as pd
OUT=Path(__file__).resolve().parent;BASE=OUT.parents[1]/'outputs/biological_reference_validation_20261121'

def main():
    f=pd.read_csv(OUT/'internal_gene_effects.csv').query("cohort=='R1-b0' and view=='Nuclear'").set_index('gene')
    mf=pd.read_csv(BASE/'data/target_gene_effects.csv').query("cohort=='R1-b0' and count_view=='Nuclear'").set_index('gene_symbol')
    mq=pd.read_csv(BASE/'data/target_gene_trends.csv').query("cohort=='R1-b0' and count_view=='Nuclear'").pivot(index='stage',columns='gene_symbol',values='expression_mean')
    target=mf.effect_late_minus_early.div(mq.std(ddof=0).replace(0,np.nan))
    rows=[]
    for acc,alias in [('GSE219011',False),('GSE194123',False),('GSE194123',True)]:
        expr=pd.read_csv(BASE/f'data/expression_{acc}.tsv',sep='\t',index_col=0);meta=pd.read_csv(BASE/f'data/metadata_{acc}.tsv',sep='\t',index_col=0).loc[expr.columns]
        if alias:expr=expr.rename(index={'FAM46C':'TENT5C'})
        traj=expr.T.groupby([meta.subject,meta.stage]).mean();a=traj.xs(meta.stage.min(),level='stage');b=traj.xs(meta.stage.max(),level='stage');sub=a.index.intersection(b.index);sd=traj.std(ddof=0).replace(0,np.nan);ref=(b.loc[sub]-a.loc[sub]).div(sd,axis=1).mean(0)
        for gene in f.index:
            x=target[gene];y=ref.get(gene,np.nan)
            reason='missing_reference_symbol' if gene not in expr.index else 'nonfinite_reference_effect_or_zero_reference_variance' if not np.isfinite(y) else 'zero_reference_effect' if y==0 else 'undefined_morph_fourmean_scale' if not np.isfinite(x) else 'zero_morph_effect' if x==0 else 'evaluable'
            rows.append(dict(reference_id=acc,alias_corrected=alias,gene=gene,morph_early=f.loc[gene,'early'],morph_late=f.loc[gene,'late'],morph_raw_effect=f.loc[gene,'raw_effect'],morph_standardized_effect_actual_serialized_input=x,reference_early=a.loc[sub,gene].mean() if gene in a else np.nan,reference_late=b.loc[sub,gene].mean() if gene in b else np.nan,reference_standardized_effect=y,evaluable_legacy=reason=='evaluable',concordant_legacy=reason=='evaluable' and np.sign(x)==np.sign(y),exclusion_reason=reason,n_endpoint_sources=len(sub)))
    d=pd.DataFrame(rows);d.to_csv(OUT/'external_all_measured_gene_audit.csv',index=False)
    d.groupby(['reference_id','alias_corrected','exclusion_reason']).size().reset_index(name='n_genes').to_csv(OUT/'external_gene_evaluability_counts.csv',index=False)
    print(d.groupby(['reference_id','alias_corrected']).agg(n_measured=('gene','size'),n_evaluable=('evaluable_legacy','sum'),n_concordant=('concordant_legacy','sum')).to_string())

if __name__=='__main__':main()
