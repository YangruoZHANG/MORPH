"""Explicit effect-definition correction and supplementary frozen-order matching."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
OUT=Path(__file__).resolve().parent;REPO=OUT.parents[1];BASE=REPO/'outputs/biological_reference_validation_20261121'
sys.path.insert(0,str(REPO/'validation/external_biology'))
from malignant_followup import contrasts,SEED,DRAWS

def original_programme_dynamics():
    import run_audit as a
    scores=a.read(a.P['fig6_program_scores']).set_index('node_id')
    meta=a.read(a.BASE/'data/target_states.parquet');rows=[];curves=[]
    for c in a.PANELS:
        m=meta[(meta.cohort==c)&(meta.count_view=='Nuclear')];v=scores.loc[m.state_id]
        q=m.quartile.to_numpy();t=m.tau0_rank01.to_numpy()
        for col in v:
            y=v[col].to_numpy();means=np.array([y[q=='S'+str(i)].mean() for i in range(4)])
            rows.append(dict(cohort=c,programme=col,classification=a.classify(means),spearman=a.rho(t,y),peak_stage=int(means.argmax()),trough_stage=int(means.argmin()),**{f'S{i}_mean':means[i] for i in range(4)},S3_minus_S0=means[3]-means[0],status='existing original 43 programme scores; descriptive frozen order association'))
            for i in range(20):
                b=np.minimum((t*20).astype(int),19)==i
                if b.any():curves.append(dict(cohort=c,programme=col,bin=i,tau_center=(i+.5)/20,mean=y[b].mean(),n_states=int(b.sum())))
    pd.DataFrame(rows).to_csv(OUT/'original_43_programme_dynamics.csv',index=False)
    pd.DataFrame(curves).to_csv(OUT/'original_43_programme_curves.csv',index=False)

def matched_baseline_dynamics():
    import run_audit as a
    from scipy.stats import rankdata
    path=BASE/'cross_method_benchmark/method_state_orders.csv'
    orders=pd.read_csv(path);data=np.load(BASE/'data/state_expression_Nuclear.npz',allow_pickle=True)
    ix=pd.Index(data['genes']).get_indexer(a.PANELS['R1-b0']);assert (ix>=0).all()
    common=orders.pivot(index='state_id',columns='method',values='pseudotime').dropna()
    assert len(common)==439
    x=data['expression'][common.index][:,ix]
    # Same state expression and gene weights for every method; no orientation fit.
    z=(x-x.mean(0))/x.std(0,ddof=0);programme=z.mean(1)
    rows=[];curves=[]
    for method in common:
        tau=common[method].to_numpy();r=(rankdata(tau,method='average')-1)/(len(tau)-1);q=np.minimum((r*4).astype(int),3)
        v=np.array([programme[q==i].mean() for i in range(4)])
        rows.append(dict(cohort='R1-b0',method=method,n_states=439,programme='fixed_six_gene_secretory',programme_spearman=a.rho(tau,programme),programme_raw_endpoint=v[3]-v[0],programme_fourmean_standardized_endpoint=(v[3]-v[0])/v.std(ddof=0),dynamics=a.classify(v),gene_disjoint=False,analysis='descriptive existing full-feature order, common 439 states; not independent refit'))
        for j,g in enumerate(a.PANELS['R1-b0']):
            means=np.array([x[q==i,j].mean() for i in range(4)])
            for i in range(4):curves.append(dict(method=method,gene=g,stage=f'S{i}',mean=means[i],n_states=int((q==i).sum()),classification=a.classify(means)))
    b=pd.read_csv(OUT/'14_baseline_method_comparison.csv').drop(columns=['programme_spearman','programme_raw_endpoint','programme_fourmean_standardized_endpoint','dynamics','gene_disjoint','programme'],errors='ignore')
    b=b.merge(pd.DataFrame(rows).drop(columns=['analysis']),on=['cohort','method'],how='left')
    b.to_csv(OUT/'14_baseline_method_comparison.csv',index=False)
    pd.DataFrame(rows).to_csv(OUT/'matched_R1_programme_progression.csv',index=False);pd.DataFrame(curves).to_csv(OUT/'matched_R1_marker_dynamics.csv',index=False)

def main():
    fx=pd.read_csv(OUT/'internal_gene_effects.csv');d=pd.read_csv(OUT/'05_gene_level_direction_concordance.csv')
    states=pd.read_parquet(BASE/'data/target_states.parquet');s=states[(states.cohort=='R2-b0')&(states.count_view=='Nuclear')]
    z=np.load(BASE/'data/state_expression_Nuclear.npz',allow_pickle=True);g=list(z['genes']);x=z['expression'][s.state_id]
    early=x[s.stage.eq(0)].mean(0);late=x[s.stage.eq(1)].mean(0)
    original=d.cohort.eq('R2-b0');d.loc[original,'morph_effect_definition']='published stage labels: invasive minus DCIS; not pseudotime endpoints'
    for i,r in d[original].iterrows():
        if r.gene in g:
            j=g.index(r.gene);d.loc[i,'morph_early']=early[j];d.loc[i,'morph_late']=late[j]
    d.loc[~original,'morph_effect_definition']='fixed frozen pseudotime S3 minus S0'
    # Fill exact reference endpoint expression and maintain original scales.
    sources=[];summary=[];detail=[]
    ms=pd.read_csv(BASE/'malignant_followup/dataset_programme_summary.csv')
    mgenes=pd.read_csv(BASE/'malignant_followup/per_gene_effects.csv')
    f=fx[(fx.cohort=='R2-b0')&(fx.view=='Nuclear')].set_index('gene')
    for (acc,analysis),sub in mgenes.groupby(['accession','analysis']):
        exfile=BASE/f'malignant_followup/{acc}_{analysis}_sample_expression.csv';metafile=BASE/f'malignant_followup/{acc}_{analysis}_sample_audit.tsv'
        if not exfile.exists() or not metafile.exists():continue
        e=pd.read_csv(exfile,index_col=0);meta=pd.read_csv(metafile,sep='\t',index_col=0).loc[e.index]
        for p in [exfile,metafile]:sources.append(dict(path=str(p.relative_to(REPO)),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
        left=e[meta.stage.eq('DCIS')].mean();right=e[meta.stage.eq('IDC')].mean()
        for i,r in d[(d.reference_id==acc)&d.analysis.str.startswith(analysis+'::')].iterrows():
            if r.gene in e:
                d.loc[i,'reference_early']=left[r.gene];d.loc[i,'reference_late']=right[r.gene]
        source=ms[(ms.accession==acc)&(ms.analysis==analysis)]
        paired=source.design.iloc[0]=='paired';delta,boots,pairs=contrasts(e,meta,paired,np.random.default_rng(SEED))
        for programme,panel in sub.groupby('programme'):
            use=[gene for gene in panel.gene if gene in e and gene in f.index]
            if not use:continue
            rows=panel.set_index('gene').loc[use];m=f.loc[use,'standardized_effect'].to_numpy();r=rows.reference_standardized.to_numpy()
            assert np.allclose(delta[e.columns.get_indexer(use)],rows.reference_delta.to_numpy(),atol=1e-10,equal_nan=True), (acc,analysis,programme)
            valid=np.isfinite(m)&np.isfinite(r)&(m!=0)&(r!=0)
            con=(np.sign(m)==np.sign(r))&valid;n=int(valid.sum());k=int(con.sum())
            j=e.columns.get_indexer(use);bd=boots[:,j];bc=(np.sign(bd[:,valid])==np.sign(m[valid])).mean(1) if n else np.full(DRAWS,np.nan)
            summary.append(dict(cohort='R2-b0',reference_id=acc,analysis=analysis,programme=programme,effect_definition='frozen S3 minus S0; four-means SD ddof0',n_evaluable=n,n_concordant=k,spearman=spearmanr(m[valid],r[valid]).statistic if n>=3 else np.nan,concordance_low=np.nanquantile(bc,.025),concordance_high=np.nanquantile(bc,.975),interval='reference source resampling descriptive',n_dcis=int(meta.stage.eq('DCIS').sum()),n_idc=int(meta.stage.eq('IDC').sum()),paired=paired,n_boot=DRAWS))
            for idx,gene in enumerate(use):
                detail.append(dict(cohort='R2-b0',reference_id=acc,analysis=analysis,programme=programme,gene=gene,morph_early=f.loc[gene,'early'],morph_late=f.loc[gene,'late'],morph_raw_effect=f.loc[gene,'raw_effect'],morph_standardized_effect=m[idx],reference_early=left[gene],reference_late=right[gene],reference_effect=r[idx],evaluable=bool(valid[idx]),concordant=bool(con[idx]),morph_effect_definition='supplemental frozen S3 minus S0; not original pathology label contrast'))
    d.to_csv(OUT/'05_gene_level_direction_concordance.csv',index=False)
    pd.DataFrame(summary).to_csv(OUT/'R2_supplemental_frozen_quartile_summary.csv',index=False);pd.DataFrame(detail).to_csv(OUT/'R2_supplemental_frozen_quartile_by_gene.csv',index=False)
    pd.DataFrame(sources).to_csv(OUT/'supplemental_reference_input_hashes.csv',index=False)
    # Separate platform replay from the original mean-level roundoff sensitivity.
    p=OUT/'historical_temporal_replay.csv';test=pd.read_csv(p);print(test.to_string(index=False))
    print('R2 original and supplemental definitions separated',flush=True)
    original_programme_dynamics()
    matched_baseline_dynamics()

if __name__=='__main__':main()
