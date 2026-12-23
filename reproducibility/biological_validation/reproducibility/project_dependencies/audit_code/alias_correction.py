"""Document the actual FAM46C mapping omission and its fixed-gene sensitivity."""
from pathlib import Path
import sys,tarfile,gzip,csv,io
import numpy as np
import pandas as pd
OUT=Path(__file__).resolve().parent;REPO=OUT.parents[1];BASE=REPO/'outputs/biological_reference_validation_20261121'
sys.path.insert(0,str(REPO/'validation/external_biology'));from score_bulk import score

def main():
    raw=[]
    with tarfile.open(BASE/'data/external_references/GSE194123_RAW.tar') as tar:
        for mem in tar.getmembers():
            if not mem.isfile() or not mem.name.endswith('.gz'):continue
            with gzip.open(tar.extractfile(mem),'rb') as stream:
                payload=stream.read()
            with io.StringIO(payload.decode('utf-16' if payload.startswith((b'\xff\xfe',b'\xfe\xff')) else 'utf-8-sig')) as f:
                for r in csv.DictReader(f,delimiter='\t'):
                    if r['GeneName'] in ['FAM46C','TENT5C']:
                        raw.append(dict(file=mem.name,symbol=r['GeneName'],Ensembl=r['GeneId'],RPKM=float(list(r.values())[-1])))
    pd.DataFrame(raw).to_csv(OUT/'GSE194123_raw_TENT5C_alias_audit.csv',index=False)
    e=pd.read_csv(BASE/'data/expression_GSE194123.tsv',sep='\t',index_col=0);meta=pd.read_csv(BASE/'data/metadata_GSE194123.tsv',sep='\t',index_col=0)
    assert 'FAM46C' in e.index and 'TENT5C' not in e.index
    e=e.rename(index={'FAM46C':'TENT5C'});assert e.index.is_unique
    f=pd.read_csv(BASE/'data/target_gene_effects.csv').query("cohort=='R1-b0' and count_view=='Nuclear'").set_index('gene_symbol')
    q=pd.read_csv(BASE/'data/target_gene_trends.csv').query("cohort=='R1-b0' and count_view=='Nuclear'").pivot(index='stage',columns='gene_symbol',values='expression_mean')
    target=f.effect_late_minus_early.div(q.std(ddof=0).replace(0,np.nan));panel=['MZB1','PRDM1','TNFRSF17','DERL3','SLAMF7','TENT5C']
    summary=[];details=[]
    for label,genes in [('Secretory',panel),('all_measured_intersection',list(target.index))]:
        su,by,_,delta=score(e,meta,target,genes,20261121);summary.append(dict(reference_id='GSE194123',analysis='FAM46C_to_TENT5C_alias_corrected_sensitivity',panel=label,**su));details.append(by.assign(panel=label))
        if label=='Secretory':delta.to_csv(OUT/'GSE194123_alias_corrected_subject_effects.csv')
    pd.DataFrame(summary).to_csv(OUT/'GSE194123_alias_corrected_summary.csv',index=False);pd.concat(details).to_csv(OUT/'GSE194123_alias_corrected_gene_effects.csv',index=False)
    d=pd.read_csv(OUT/'05_gene_level_direction_concordance.csv');mask=(d.reference_id=='GSE194123')&(d.gene=='TENT5C');d.loc[mask,'exclusion_reason']='historical_alias_mapping_omission: FAM46C measured as ENSG00000183508; see separate corrected sensitivity';d.to_csv(OUT/'05_gene_level_direction_concordance.csv',index=False)
    # Apply the same mapping sensitivity to every comparator, using the
    # provided common-denominator scorer and unchanged archived effects.
    sys.path.insert(0,str(BASE/'cross_method_benchmark/code'))
    from score_external_comparison import score_ref
    ref=pd.read_csv(BASE/'cross_method_benchmark/code/reference/GSE194123_all_measured_effects.csv')
    corrected=pd.concat(details);v=corrected[(corrected.panel=='Secretory')&(corrected.gene_symbol=='TENT5C')].reference_effect.iloc[0]
    if ref.gene_symbol.eq('TENT5C').any():ref.loc[ref.gene_symbol.eq('TENT5C'),'reference_effect']=v
    else:ref=pd.concat([ref,pd.DataFrame([dict(gene_symbol='TENT5C',reference_effect=v)])],ignore_index=True)
    methods=pd.read_csv(BASE/'cross_method_benchmark/method_effects.csv');comp=[];genes=[]
    for panel in ['Secretory','all_measured_intersection']:
        su,ge=score_ref(methods,ref,'GSE194123_alias_corrected',panel);comp.append(su);genes.append(ge)
    pd.concat(comp).to_csv(OUT/'GSE194123_alias_corrected_four_method_metrics.csv',index=False);pd.concat(genes).to_csv(OUT/'GSE194123_alias_corrected_four_method_genes.csv',index=False)
    print(pd.DataFrame(summary)[['panel','n_evaluable','n_concordant','effect_spearman_rho']].to_string(index=False))

if __name__=='__main__':main()
