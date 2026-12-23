"""Compare frozen R2 expression effects with authored pathology labels."""
import csv
import gzip
import io
from pathlib import Path
import re
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from normalize_temporal import soft_samples
from run_all import sha
from score_pathology import platform_mapping, matrix

FOUR = ['FASN','SCD','SQLE','SEC24A']
REACTOME = ['R-HSA-191273','R-HSA-1655829','R-HSA-2426168']
SEED = 20261122
DRAWS = 2000


def series(path):
    meta = {}
    with gzip.open(path,'rt',encoding='utf-8') as stream:
        for line in stream:
            if line.startswith('!series_matrix_table_begin'):
                break
            if line.startswith('!Sample_'):
                key,*values = next(csv.reader([line.rstrip('\r\n')],delimiter='\t'))
                key = key.removeprefix('!Sample_')
                if key.startswith('characteristics_ch1'):
                    fields = {v.partition(': ')[0] for v in values}
                    if len(fields)==1 and all(': ' in v for v in values):
                        key = 'geo_'+next(iter(fields))
                        values = [v.partition(': ')[2] for v in values]
                    else:
                        key = f'characteristics_{len(meta)}'
                if key in meta:
                    key = f'{key}_{len(meta)}'
                meta[key] = values
        x = pd.read_csv(stream,sep='\t',comment='!',index_col=0)
    assert x.columns.is_unique and x.index.is_unique
    return x,pd.DataFrame(meta).set_index('geo_accession').loc[x.columns]


def probes(path):
    if path.name.endswith('.annot.gz'):
        return platform_mapping(path)
    with gzip.open(path,'rt',encoding='utf-8',errors='replace') as stream:
        for line in stream:
            if line.startswith('!platform_table_begin'):
                break
        records=[]
        for line in stream:
            if line.startswith('!platform_table_end'):
                break
            records.append(line)
        else:
            raise ValueError('Missing official platform table end marker')
        table = pd.read_csv(io.StringIO(''.join(records)),sep='\t',dtype=str,low_memory=False)
        assert len(table)==62976,'Unexpected GPL13607 platform size'
    candidates = [c for c in table if re.sub('[^a-z]','',c.lower()) in {'genesymbol','symbol','genename'}]
    if len(candidates)!=1:
        raise ValueError(f'Platform symbol column unresolved: {table.columns.tolist()}')
    col = table[candidates[0]].str.strip().str.upper()
    valid = col.str.fullmatch(r'[A-Z0-9][A-Z0-9_.-]*',na=False)
    return pd.Series(col[valid].to_numpy(),index=table.loc[valid,'ID'].astype(str))


def map_probes(x,mapping):
    x.index = x.index.astype(str)
    ix = x.index.intersection(mapping.index)
    assert len(ix) and mapping.index.is_unique
    return x.loc[ix].groupby(mapping.loc[ix]).median()


def read66301(cache):
    from openpyxl import load_workbook
    book = load_workbook(cache/'GSE66301_DCIS_vs_IDC_six_pairs.xlsx',read_only=True,data_only=True)
    with_meta = []
    try:
        rows=book.active.values
        first, names, description = [next(rows) for _ in range(3)]
        ix = [i for i,n in enumerate(names) if re.fullmatch(r'(DCIS|IDC)\d+',str(n).strip())]
        assert len(ix)==12 and all('Normalized expression values' in description[i] for i in ix)
        ids=[names[i].strip() for i in ix]
        vals = [(str(row[0]).strip().upper(),*[row[i] for i in ix]) for row in rows if row[0] is not None]
    finally:
        book.close()
    data=pd.DataFrame(vals,columns=['feature',*ids]).set_index('feature')
    data=data.apply(pd.to_numeric,errors='coerce').groupby(level=0).median()
    for key in ids:
        label,patient=re.fullmatch(r'(DCIS|IDC)(\d+)',key).groups()
        with_meta.append((key,label,patient,'',description[ix[ids.index(key)]]))
    meta=pd.DataFrame(with_meta,columns=['unit','stage','subject','subtype','label_evidence']).set_index('unit')
    return data,meta


def lesurf_metadata(meta):
    stage=meta['geo_tissue type'].map({'Ductal carcinoma in situ (DCIS)':'DCIS',
                                     'Invasive breast cancer (IBC)':'IDC'})
    result=meta.assign(stage=stage,subject=meta.title.str.replace(r'^(DCIS|IBC)-','',regex=True),
                       subtype=meta['geo_pam50'])
    assert stage.value_counts().to_dict()=={'IDC':56,'DCIS':46}
    primary=result.loc[result.stage.notna()].copy()
    assert primary.subject.is_unique
    from_title=primary.title.str.extract(r'^(DCIS|IBC)-')[0].replace('IBC','IDC')
    assert from_title.equals(primary.stage)
    flagged=primary.description.str.contains('not included in our analyses',case=False,na=False)
    primary['author_qc_flag']=flagged
    return primary.loc[~flagged]


def local_target(repo,root,panel_out):
    target=pd.read_parquet(root/'data/target_states.parquet')
    target=target.loc[target.cohort.eq('R2-b0') & target.count_view.eq('Nuclear')].copy()
    assert len(target)==8298 and target.state_id.is_unique
    assert target.quartile.isin(['S0','S1','S2','S3']).all()
    target['stage_label']=target.published_cell_type.map({'DCIS_1':'DCIS','DCIS_2':'DCIS',
                  'Invasive_Tumor':'IDC','Prolif_Invasive_Tumor':'IDC'})
    assert target.stage_label.value_counts().to_dict()=={'IDC':4154,'DCIS':4144}
    with np.load(root/'data/state_expression_Nuclear.npz',allow_pickle=False) as saved:
        expr=pd.DataFrame(saved['expression'][target.state_id],index=target.state_id,columns=saved['genes'])
    catalog=pd.read_csv(root/'data/target_programmes.csv').query("cohort == 'R2-b0' and member_flag == True")
    panel=catalog.loc[catalog.program_name.eq('Lipid'),'gene_symbol'].tolist()
    assert panel==FOUR
    panels={'Lipid_4':panel,'FASN_SCD_SQLE':panel[:3],
            'Hallmark_Cholesterol':catalog.loc[catalog.program_name.eq('Hallmark_2020::Cholesterol Homeostasis'),'gene_symbol'].tolist()}
    gmt=repo/'SUBMISSION_FINAL/outputs/Figures_124_unified_trajectories_20261025/figure4/source_data/Reactome_2022.gmt'
    for line in gmt.read_text(encoding='utf-8').splitlines():
        title,_,*genes=line.split('\t')
        for rid in REACTOME:
            if title.endswith(rid):
                panels[rid]=sorted(set(genes)&set(expr.columns))
    assert len(panels)==6 and all(panels.values())
    pd.DataFrame([(p,g) for p,gs in panels.items() for g in gs],columns=['programme','gene']).to_csv(panel_out/'locked_panels.csv',index=False)
    target=target.set_index('state_id')
    return expr,target,panels


def corr(x,y):
    if len(x)<3 or not np.ptp(x) or not np.ptp(y):
        return np.nan
    return float(spearmanr(x,y).statistic)


def ci(x):
    a=np.asarray(x)
    v=a[np.isfinite(a)]
    return np.quantile(v,[.025,.975]).tolist() if len(v) else [np.nan,np.nan]


def contrasts(expr, meta, paired, rng):
    # expr has one row per verified unit per stage, in GEO processed units.
    left=expr.loc[meta.stage.eq('DCIS')].to_numpy(dtype=float)
    right=expr.loc[meta.stage.eq('IDC')].to_numpy(dtype=float)
    if paired:
        a=expr.loc[meta.stage.eq('DCIS')].set_axis(meta.loc[meta.stage.eq('DCIS'),'subject'])
        b=expr.loc[meta.stage.eq('IDC')].set_axis(meta.loc[meta.stage.eq('IDC'),'subject'])
        assert a.index.is_unique and b.index.is_unique and set(a.index)==set(b.index)
        pairs=b.reindex(a.index)-a
        if len(pairs)<2:
            raise ValueError('fewer than two verified pairs')
        boot=pairs.to_numpy()[rng.integers(0,len(pairs),(DRAWS,len(pairs)))].mean(axis=1)
        return pairs.mean().to_numpy(),boot,pairs
    if min(len(left),len(right))<2:
        raise ValueError('fewer than two independent source units in a stage')
    boot=right[rng.integers(0,len(right),(DRAWS,len(right)))].mean(axis=1)
    boot-=left[rng.integers(0,len(left),(DRAWS,len(left)))].mean(axis=1)
    return right.mean(axis=0)-left.mean(axis=0),boot,None


def analyze(accession,data,meta,paired,tag,expr,target,panels,out):
    assert data.columns.is_unique and meta.index.is_unique and set(meta.index)==set(data.columns)
    meta=meta.loc[data.columns]
    meta.to_csv(out/f'{accession}_{tag}_sample_audit.tsv',sep='\t')
    x=data.T
    keep=sorted(set().union(*panels.values())&set(x.columns))
    x=x[keep].astype(float).replace([np.inf,-np.inf],np.nan).dropna(axis=1)
    left=expr.loc[target.stage_label.eq('DCIS')]; right=expr.loc[target.stage_label.eq('IDC')]
    local=right.mean()-left.mean()
    rng=np.random.default_rng(SEED)
    delta,boot,pairs=contrasts(x,meta,paired,rng)
    if pairs is not None:
        pairs.to_csv(out/f'{accession}_{tag}_patient_deltas.csv')
    x.to_csv(out/f'{accession}_{tag}_sample_expression.csv')
    sd=x.std(ddof=0)
    local_sd=expr.std(ddof=0)
    rows=[]; details=[]; scores=[]
    for programme,genes in panels.items():
        shared=[g for g in genes if g in x.columns]
        usable=[g for g in shared if sd[g]>0 and local_sd[g]>0]
        if not usable:
            continue
        j=x.columns.get_indexer(usable)
        ref=delta[j]; m=local[usable].to_numpy()
        finite=(m!=0)&(ref!=0)
        k=int(np.sum(np.sign(m[finite])==np.sign(ref[finite])))
        n=int(finite.sum())
        sign_draw=100*np.mean(np.sign(boot[:,j][:,finite])==np.sign(m[finite]),axis=1) if n else []
        sd_here=sd[usable].to_numpy()
        # Score effects are equal-weighted gene offsets in dataset-specific SD.
        prog_boot=(boot[:,j]/sd_here).mean(axis=1)
        rank_boot=ci([corr(m[finite],v[finite]) for v in boot[:,j]])
        sc=((x[usable]-x[usable].mean())/sd[usable]).mean(axis=1)
        local_prog=(local[usable]/local_sd[usable]).mean()
        for unit,value in sc.items():
            scores.append((accession,tag,programme,unit,meta.loc[unit,'stage'],meta.loc[unit,'subject'],value))
        sc_delta=(ref/sd_here).mean()
        coverage='COMPLETE' if len(usable)==len(genes) else 'PARTIAL_COVERAGE'
        if len(usable)==1:
            coverage='SINGLE_MEASURED_GENE'
        rows.append(dict(accession=accession,analysis=tag,design='paired' if paired else 'unpaired',
                         programme=programme,status=coverage,
                         n_dcis=int(meta.stage.eq('DCIS').sum()),n_invasive=int(meta.stage.eq('IDC').sum()),
                         panel_n=len(genes),covered=len(usable),n=n,k=k,concordance_pct=100*k/n if n else np.nan,
                         concordance_low=ci(sign_draw)[0],concordance_high=ci(sign_draw)[1],
                         effect_rho=corr(m[finite],ref[finite]),
                         rho_low=rank_boot[0],rho_high=rank_boot[1],
                         morph_programme_delta=local_prog,reference_programme_delta=sc_delta,
                         programme_low=ci(prog_boot)[0],programme_high=ci(prog_boot)[1],
                         genes=';'.join(usable)))
        for g in genes:
            if g not in usable:
                details.append(dict(accession=accession,analysis=tag,programme=programme,gene=g,eligible=False,
                                    reason='absent_or_constant'))
                continue
            col=x.columns.get_loc(g)
            idx=usable.index(g)
            low,high=ci(boot[:,col])
            details.append(dict(accession=accession,analysis=tag,programme=programme,gene=g,
                         eligible=bool(finite[idx]),reason='' if finite[idx] else 'zero_endpoint',
                         morph_delta=m[idx],reference_delta=ref[idx],reference_low=low,reference_high=high,
                         morph_standardized=m[idx]/local_sd[g],reference_standardized=ref[idx]/sd[g],
                         concordant=bool(finite[idx] and np.sign(m[idx])==np.sign(ref[idx]))))
    return rows,details,scores


def read3893(root, platforms=('GPL96','GPL570')):
    parts=[]; metas=[]; seen=set()
    cache=root/'data/external_references'
    for gpl in platforms:
        data,meta=matrix(cache/f'GSE3893-{gpl}_series_matrix.txt.gz')
        use=~meta.subject.isin(seen)
        chosen=meta.loc[use].copy()
        seen.update(chosen.subject)
        parts.append(map_probes(data.loc[:,chosen.index],probes(cache/f'{gpl}.annot.gz')))
        metas.append(chosen.assign(subtype=''))
    return pd.concat(parts,axis=1,join='inner'),pd.concat(metas)


def sc_audit(cache,out):
    meta=soft_samples(cache/'GSE195861_family.soft.gz')
    meta['sample_id']=meta.title
    meta['sample_pathology']=meta['cell type']
    meta['sample_role']=np.select([meta.title.str.fullmatch(r'P\d+'),meta.title.str.fullmatch(r'M\d+'),
                                   meta['cell type'].eq('DCIS')],['primary IDC','paired lymph node','primary DCIS'],
                                  default='normal')
    meta['patient_pair_group']=meta.title.str.extract(r'^[PM](\d+)$')[0].fillna('')
    meta['barcode_malignancy_status']='MISSING_AUTHOR_BARCODE_LEVEL_LABEL'
    meta.to_csv(out/'GSE195861_sample_audit.tsv',sep='\t')
    base=cache/'GSM5852286_P3_filtered_feature_bc_matrix'
    pieces=[Path(str(base)+s) for s in ('_matrix.mtx.gz','_barcodes.tsv.gz','_features.tsv.gz')]
    if all(p.is_file() for p in pieces):
        from scipy.io import mmread
        with gzip.open(pieces[0],'rb') as stream:
            mat=mmread(stream,spmatrix=False)
        b=pd.read_csv(pieces[1],sep='\t',header=None)
        f=pd.read_csv(pieces[2],sep='\t',header=None)
        assert mat.shape==(len(f),len(b)) and b[0].is_unique and f[0].is_unique
        assert (mat.data>=0).all()
        (out/'GSE195861_matrix_schema.txt').write_text(f'GSM5852286 P3: {mat.shape[0]} feature rows, {mat.shape[1]} cell barcodes, '
                f'{mat.nnz} nonzero entries. Fixed marker genes in features: {sorted(set(FOUR)&set(f[1]))}. '
                'No barcode malignancy label in these files.\n',encoding='utf-8')


def main(repo):
    root=repo/'outputs/biological_reference_validation_20261121'
    out=root/'malignant_followup'
    cache=out/'references'
    expr,target,panels=local_target(repo,root,out)
    sc_audit(cache,out)
    genes=sorted(set().union(*panels.values()))
    local=[]
    for quartile, sub in target.groupby('quartile'):
        values=expr.loc[sub.index,genes]
        for g in genes:
            local.append(dict(quartile=quartile,gene=g,n_states=len(sub),mean=values[g].mean(),
                              median=values[g].median(),rho_to_frozen_pseudotime=corr(expr[g].to_numpy(),target.tau0_raw.to_numpy())))
    pd.DataFrame(local).to_csv(out/'MORPH_R2_gene_by_frozen_quartile.csv',index=False)
    programme=[]
    for name,gs in panels.items():
        std=expr[gs].std(ddof=0).replace(0,np.nan)
        state=((expr[gs]-expr[gs].mean())/std).mean(axis=1)
        for quartile, group in target.groupby('quartile'):
            programme.append((name,quartile,len(group),state.loc[group.index].mean(),corr(state.to_numpy(),target.tau0_raw.to_numpy())))
    pd.DataFrame(programme,columns=['programme','quartile','n_states','programme_z_mean','rho_to_frozen_pseudotime']).to_csv(out/'MORPH_R2_programmes_by_frozen_quartile.csv',index=False)
    rows=[]; details=[]; scores=[]
    status=[('GSE195861','NOT_RUN','No verified malignant epithelial annotation at barcode level; no AUROC')]
    for accession,paired in [('GSE66301',True),('GSE41227',False),('GSE59246',False),('GSE3893',True)]:
        try:
            if accession=='GSE66301':
                data,meta=read66301(cache)
                soft_samples(cache/'GSE66301_family.soft.gz').to_csv(out/'GSE66301_geo_sample_audit.tsv',sep='\t')
            elif accession=='GSE3893':
                data,meta=read3893(root)
            else:
                data,meta=series(cache/f'{accession}_series_matrix.txt.gz')
                meta.to_csv(out/f'{accession}_raw_sample_audit.tsv',sep='\t')
                platform='GPL1352' if accession=='GSE41227' else 'GPL13607'
                if accession=='GSE41227':
                    result=meta.title.str.extract(r'^(DCIS|IBC)\.(S\d+-\d+)-Epi$')
                    assert result.notna().all().all() and result[1].is_unique
                    meta=meta.assign(stage=result[0].replace('IBC','IDC'),subject=result[1],subtype='')
                else:
                    meta=lesurf_metadata(meta)
                    data=data.loc[:,meta.index]
                annot=cache/f'{platform}.annot.gz'
                fallback=cache/f'{platform}_family.soft.gz'
                if platform=='GPL13607':
                    fallback=cache/'GPL13607_platform_table.soft.gz'
                data=map_probes(data,probes(annot if annot.is_file() else fallback))
            groups=[('overall',data,meta)]
            if accession=='GSE3893':
                values,labels=read3893(root,('GPL570',))
                groups.append(('GPL570_sensitivity',values,labels))
            for subtype,group in meta.loc[meta.subtype.ne('')].groupby('subtype'):
                if not paired and group.stage.value_counts().reindex(['DCIS','IDC'],fill_value=0).min()>=3:
                    groups.append((f'subtype_{re.sub("[^A-Za-z0-9]+","_",subtype)}',data.loc[:,group.index],group))
            for tag,subset,labels in groups:
                a,b,c=analyze(accession,subset,labels,paired,tag,expr,target,panels,out)
                rows.extend(a);details.extend(b);scores.extend(c)
            strata=sum(tag.startswith('subtype_') for tag,_,_ in groups)
            sensitivity='; one platform sensitivity comparison' if accession=='GSE3893' else ''
            status.append((accession,'COMPLETE',f'{len(meta)} source-stage observations; {strata} eligible subtype strata{sensitivity}'))
        except (OSError,ValueError,AssertionError,KeyError) as e:
            print(accession,type(e).__name__,e,flush=True)
            status.append((accession,'NOT_RUN',f'{type(e).__name__}: {e}'))
    summary=pd.DataFrame(rows)
    original=pd.read_csv(root/'metrics/GSE3893/pathology_paired_concordance.csv').iloc[0]
    legacy=summary.query("accession=='GSE3893' and programme=='Lipid_4' and analysis=='overall'").iloc[0]
    assert (legacy.k,legacy.n,legacy.n_dcis)==(original.n_concordant,original.n_evaluable,original.n_matched_patients)
    assert np.isclose(legacy.effect_rho,original.paired_effect_rho)
    summary.to_csv(out/'dataset_programme_summary.csv',index=False)
    pd.DataFrame(details).to_csv(out/'per_gene_effects.csv',index=False)
    pd.DataFrame(scores,columns=['accession','analysis','programme','sample','stage','subject_or_specimen','score']).to_csv(out/'sample_programme_scores.csv',index=False)
    pd.DataFrame(status,columns=['accession','status','detail']).to_csv(out/'analysis_status.tsv',sep='\t',index=False)
    print(summary.query("analysis=='overall' and programme=='Lipid_4'").to_string(index=False),flush=True)


if __name__=='__main__':
    main(Path(sys.argv[1]).resolve())
