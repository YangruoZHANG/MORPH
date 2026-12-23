"""Bundle actual source modules and validation evidence without large GEO inputs."""
from pathlib import Path
import sys,shutil,json,hashlib,zipfile,importlib.metadata,ast
import pandas as pd
import numpy as np
OUT=Path(__file__).resolve().parent;REPO=OUT.parents[1];BASE=REPO/'outputs/biological_reference_validation_20261121'
sys.path.insert(0,str(OUT));import run_audit as a

def main():
    a.metadata()
    original_ref=REPO/'data/external_prior_knowledge/breast_original_study_reference'
    provenance=json.loads((original_ref/'VERIFIED_SOURCE_MANIFEST.json').read_text())
    cell_file=original_ref/'xe1_cells.csv.gz'
    with cell_file.open('rb') as stream:cell_md5=hashlib.file_digest(stream,'md5').hexdigest()
    assert cell_md5=='5bbac58bb5edd91bc577603587b6d04e'
    (OUT/'breast_original_source_provenance.json').write_text(json.dumps(dict(source_record='https://zenodo.org/records/10076046',record_title='XeniumPreprintBreastCancerData',sample='xe1; Xenium breast Rep1',source_paper_preprint_DOI='10.1101/2022.10.06.510405',cell_metadata_md5_verified=cell_md5,original_molecule_source=json.loads((original_ref/'VERIFIED_ORIGINAL_MOLECULE_SOURCE.json').read_text()),scope='Same-section original source, not an independent replicate; separate local GSE archive alias remains unresolved'),indent=2))
    inv=pd.read_csv(OUT/'01_trajectory_inventory.csv');inv['accession']='Zenodo record 10076046, xe1 / Xenium breast Rep1; no GEO ID asserted';inv['source_record_url']='https://zenodo.org/records/10076046';inv.to_csv(OUT/'01_trajectory_inventory.csv',index=False)
    cov=pd.read_csv(OUT/'09_reference_state_coverage.csv');cov=cov[cov.get('record_type',pd.Series('initial_sample_similarity',index=cov.index)).ne('final_stage_similarity')];cov['record_type']='initial_sample_similarity'
    staged=pd.read_csv(OUT/'reference_stage_similarity_design.csv').assign(record_type='final_stage_similarity',reliably_covered_states=np.nan)
    pd.concat([cov,staged],ignore_index=True).to_csv(OUT/'09_reference_state_coverage.csv',index=False)
    dest=OUT/'code/validation/external_biology';dest.mkdir(parents=True,exist_ok=True)
    for p in (REPO/'validation/external_biology').glob('*.py'):shutil.copy2(p,dest/p.name)
    nd=OUT/'code/next_validation';nd.mkdir(parents=True,exist_ok=True)
    for name in ['external_transfer.py','audit_existing.py']:shutil.copy2(BASE/'next_validation/scripts'/name,nd/name)
    cd=OUT/'code/cross_method';cd.mkdir(parents=True,exist_ok=True)
    for p in (BASE/'cross_method_benchmark/code').glob('*.py'):shutil.copy2(p,cd/p.name)
    shutil.copytree(BASE/'cross_method_benchmark/code/reference',cd/'reference',dirs_exist_ok=True)
    minimal=OUT/'minimal_statistical_inputs';minimal.mkdir(exist_ok=True)
    for p in (BASE/'malignant_followup').glob('*'):
        if p.name.endswith(('_sample_expression.csv','_sample_audit.tsv','_patient_deltas.csv')) or p.name=='locked_panels.csv':shutil.copy2(p,minimal/p.name)
    allmeta=pd.read_parquet(BASE/'data/target_states.parquet');marker=[]
    for view in ['Nuclear','WholeCell']:
        z=np.load(BASE/f'data/state_expression_{view}.npz',allow_pickle=True);genes=pd.Index(z['genes'])
        for cohort,panel in a.PANELS.items():
            m=allmeta[(allmeta.cohort==cohort)&(allmeta.count_view==view)].copy()
            for gene in panel:
                marker.append(m[['state_id','cohort','count_view','tau0_raw','tau0_rank01','quartile','n_cells','published_cell_type']].assign(gene=gene,expression=z['expression'][m.state_id,genes.get_loc(gene)]))
    pd.concat(marker).to_parquet(minimal/'fixed_panel_state_expression.parquet',index=False)
    targetfx=pd.read_csv(BASE/'data/target_gene_effects.csv').query("cohort=='R1-b0' and count_view=='Nuclear'").set_index('gene_symbol')
    targetq=pd.read_csv(BASE/'data/target_gene_trends.csv').query("cohort=='R1-b0' and count_view=='Nuclear'").pivot(index='stage',columns='gene_symbol',values='expression_mean')
    target=targetfx.effect_late_minus_early.div(targetq.std(ddof=0).replace(0,np.nan));target.rename('effect').rename_axis('gene').reset_index().to_parquet(minimal/'R1_original_serialized_target_effects.parquet',index=False)
    for acc in ['GSE219011','GSE194123']:
        expr=pd.read_csv(BASE/f'data/expression_{acc}.tsv',sep='\t',index_col=0)
        keep=[g for g in expr.index if g in target.index or g=='FAM46C']
        expr.loc[keep].to_parquet(minimal/f'{acc}_measured_gene_expression.parquet')
        met=pd.read_csv(BASE/f'data/metadata_{acc}.tsv',sep='\t',index_col=0)
        met[['subject','stage','title','normalization']].to_csv(minimal/f'{acc}_metadata.tsv',sep='\t')
    packages=['numpy','pandas','scipy','anndata','matplotlib','adjustText','openpyxl','pyarrow','h5py','tabulate','pytest']
    (OUT/'requirements.txt').write_text('\n'.join(f'{p}=={importlib.metadata.version(p)}' for p in packages)+'\n',encoding='utf-8')
    meta=pd.read_parquet(BASE/'data/target_states.parquet');coh=pd.read_csv(a.P['cohorts'])
    # Preserve exact subtype composition by quartile, without inventing branches.
    sub=coh[coh.cohort.isin(a.PANELS)]
    comp=sub.groupby(['cohort','step','published_cell_type']).agg(n_states=('node_id','size'),raw_cells=('n_raw_cells','sum')).reset_index()
    comp.to_csv(OUT/'quartile_cell_type_composition.csv',index=False)
    pd.read_csv(a.P['roots']).to_csv(OUT/'original_regional_anchor_definitions.csv',index=False)
    rootmeta='''# Reproduction

This is an audit of frozen project inputs, not a replacement MORPH algorithm.
Keep this directory under `outputs/` in the original repository. The raw matrices
and GEO files remain at the paths/hashes listed in table 15; they are deliberately
excluded from this small review package. Frozen code and original results are
read only. Included `code/` files are copies of the actual imported modules for
inspection; the normal commands import their original repository paths.

Run in order:
```
python outputs/biological_consistency_comprehensive_audit_20261125/run_audit.py
python outputs/biological_consistency_comprehensive_audit_20261125/supplemental_diagnostics.py
python outputs/biological_consistency_comprehensive_audit_20261125/gse242330_background.py
python outputs/biological_consistency_comprehensive_audit_20261125/alias_correction.py
python outputs/biological_consistency_comprehensive_audit_20261125/extended_baseline_audit.py
python outputs/biological_consistency_comprehensive_audit_20261125/technical_sensitivity.py
python outputs/biological_consistency_comprehensive_audit_20261125/external_gene_audit.py
python outputs/biological_consistency_comprehensive_audit_20261125/reference_stage_similarity.py
python outputs/biological_consistency_comprehensive_audit_20261125/original_score_replay.py
python outputs/biological_consistency_comprehensive_audit_20261125/gene_disjoint_external.py
python outputs/biological_consistency_comprehensive_audit_20261125/figures_and_report.py
python outputs/biological_consistency_comprehensive_audit_20261125/package_delivery.py
```

For a compact statistical replay without raw matrices, after extracting run
`python minimal_replay.py`. It uses only minimal_statistical_inputs and the
included original scoring module. It verifies marker means, medians, SDs,
denominators and the original/alias-corrected temporal sign counts.

Use the recorded environment or install requirements.txt. All count/metadata
inputs must be present; no downloading or fitting occurs in these scripts.
`ANALYSIS_LOCK.json`, `DEFINITION_AUDIT_AMENDMENT.md`, and
`BACKGROUND_CONTROL_LOCK.json` record rules before the corresponding analyses.
The source-module copies use original internal names to preserve import identity.
Public method naming is MORPH. Missing branches/matches/labels remain NOT_RUN.

Tables 01–15 are the requested outputs. R2 original pathology-label contrasts
are explicitly separated from supplemental frozen-pseudotime endpoint contrasts.
Two serialized reference formats can change near-tied rank correlations by
roundoff; the historical replay uses the actual original CSV/TSV inputs.
All state-resampling intervals are descriptive within-section quantities.
``figures/CAPTIONS.md`` defines the source and denominator for every figure.
The audit report is independent of the existing manuscript, which is unchanged.
'''
    (OUT/'README.md').write_text(rootmeta,encoding='utf-8')
    manifest=pd.read_csv(OUT/'15_experiment_reproducibility_manifest.csv')
    more=set(a.INPUTS)|{a.P['fig6_program_scores'],a.P['roots']}
    more.update((BASE/'malignant_followup').glob('*sample_expression.csv'))
    more.update((BASE/'malignant_followup').glob('*sample_audit.tsv'))
    more.update(OUT.glob('*.py'));more.update(OUT.glob('*LOCK.*'));more.update((REPO/'SUBMISSION_FINAL/manuscript').glob('*.tex'))
    more.add(BASE/'data/external_references/GSE194123_RAW.tar')
    more.update((BASE/'cross_method_benchmark/code').glob('*.py'))
    more.update((BASE/'cross_method_benchmark/code/reference').glob('*.csv'))
    more.add(BASE/'cross_method_benchmark/method_state_orders.csv');more.add(BASE/'cross_method_benchmark/method_effects.csv')
    more.update((BASE/'cross_method_benchmark/exploratory').rglob('*.csv'))
    for p in [BASE/'cross_method_benchmark/METHOD_INPUT_PROVENANCE.tsv',BASE/'cross_method_benchmark/coverage_and_orientation.csv']:
        more.add(p)
    native_proven=pd.read_csv(BASE/'cross_method_benchmark/METHOD_INPUT_PROVENANCE.tsv',sep='\t')
    more.update(REPO/s for s in native_proven.archived_order)
    more.add(REPO/'data/external_prior_knowledge/breast_original_study_reference/xe1_cells.csv.gz')
    more.update(original_ref.glob('VERIFIED*.json'))
    for name in ['GSE66301_DCIS_vs_IDC_six_pairs.xlsx','GSE41227_series_matrix.txt.gz','GSE59246_series_matrix.txt.gz','GPL1352.annot.gz','GPL13607_platform_table.soft.gz']:
        more.add(BASE/'malignant_followup/references'/name)
    rb=BASE/'r1_gene_disjoint_robustness'
    more.update(rb/n for n in ['historical_morph_replay.csv','four_method_partial_spearman.csv','refit.py','score.py','LOCKED_PROTOCOL.json','input_manifest.tsv'])
    sm=pd.read_csv(OUT/'08_three_trajectory_summary.csv')
    sm['interval_interpretation']=np.where(sm.cohort.eq('R1-b0'),'paired-source resampling descriptive interval; 2/3 sources, discrete, not population CI',np.where(sm.cohort.eq('R0-b0'),'library resampling in one cell line; not tissue/patient CI','study-specific original reference-source resampling; preserve design and limitations'))
    sm.to_csv(OUT/'08_three_trajectory_summary.csv',index=False)
    b=pd.read_csv(OUT/'14_baseline_method_comparison.csv');label='existing_six_gene_excluded_external_matching'
    if 'analysis' in b:b=b[~b.analysis.fillna('').eq(label)]
    gd=pd.read_csv(OUT/'GENE_DISJOINT_BCELL_EXTERNAL_CONCORDANCE.csv').assign(cohort='R1-b0',analysis=label,status='SUPPLEMENTAL_EXISTING_TARGET_EXCLUDED_REFIT_MATCHING',source_file='GENE_DISJOINT_BCELL_EXTERNAL_CONCORDANCE.csv',held_out_genes='six fixed secretory markers only')
    gd['evaluation_holdout_scope']=np.where(gd.panel.eq('Secretory'),'all six evaluation genes excluded from fitting','only six secretory genes excluded; other broad genes may enter fitting')
    pd.concat([b,gd],ignore_index=True).to_csv(OUT/'14_baseline_method_comparison.csv',index=False)
    more.update(REPO/p for p in pd.read_csv(OUT/'GENE_DISJOINT_SOURCE_FOREST_HASHES.csv').path)
    more.update(rb/n for n in ['unthinned_state_results.csv','feature_roster.csv','LOCKED_PROTOCOL.sha256','root_orientation_audit.csv'])
    definitions=[
        ('state_expression','mean_member ln(1+raw_count*median_positive_raw_cell_depth/max(cell_panel_depth,1))','run_audit.py','x.data=np.log1p','counts, core membership, mean-state operator','03_internal_quartile_expression.csv','Measured expression association within a state'),
        ('standardized_endpoint','(mean S3-mean S0)/SD_ddof0(four quartile means)','run_audit.py','spread=means.std','state expression, fixed quartiles','internal_gene_effects.csv','Relative endpoint expression shift, not lineage accuracy'),
        ('continuous_gene_spearman','Spearman(frozen rank pseudotime, state gene expression)','run_audit.py','spearman=[rho','frozen tau, gene expression','internal_gene_effects.csv','Within-section rank association'),
        ('reference_paired_gene_effect','mean_subject[(late-early)/SD_ddof0(all subject-stage expression)]','../../validation/external_biology/score_bulk.py','delta = (right','verified paired sources and transformed expression','05_gene_level_direction_concordance.csv','Reference endpoint gene contrast'),
        ('direction_concordance','matching finite nonzero signs / evaluable fixed genes','../../validation/external_biology/score_bulk.py','k = int(np.sum','MORPH and reference gene effects','08_three_trajectory_summary.csv','Descriptive expression direction matching'),
        ('gse242330_programme','mean_six ln(1+1e6*stage pooled gene count/stage pooled ALL assay counts)','run_audit.py','mat=np.array','author counts and verified sample tags','07_gse242330_programme_scores.csv','Reference programme expression progression'),
        ('exact_stage_p','count(abs(permuted rho)>=abs(observed rho))/24','run_audit.py','exact_two_sided_p=','four ordered stages','07_gse242330_programme_scores.csv','Exact four-stage permutation evidence'),
        ('descriptive_state_interval','2.5/97.5 percentile of within-quartile state bootstrap delta','run_audit.py','raw_delta_low=','fixed state quartiles, seed, 200 draws','dynamics_descriptive_resampling.csv','Within-section sensitivity, not population CI'),
        ('reference_similarity','across-gene Spearman after within-dataset gene z scores, excluding 14 evaluation genes','run_audit.py','sim=(ar@br.T)','common variable disjoint genes','R0_state_by_reference_similarity.csv','Exploratory similarity, uncalibrated coverage'),
        ('original_R2_effect','mean(invasive state expression)-mean(DCIS state expression)','../../validation/external_biology/malignant_followup.py','local=right.mean()-left.mean()','published stage annotations, state expression','05_gene_level_direction_concordance.csv','Pathology label contrast; not S3-S0'),
        ('matched_background_fraction','(1+matched sets endpoint>=fixed endpoint)/(1+n accepted)','gse242330_background.py','empirical_endpoint_p=','prelocked accepted background sets','gse242330_matched_background_summary.csv','Exploratory reference programme specificity')]
    met=[]
    for metric,formula,file,needle,inputs,output,meaning in definitions:
        p=(OUT/file).resolve();lines=p.read_text(encoding='utf-8-sig').splitlines();where=[i for i,line in enumerate(lines,1) if needle in line]
        met.append(dict(metric=metric,formula=formula,code=str(p.relative_to(REPO)),line=where[0] if where else 'NOT_FOUND',inputs=inputs,output=output,meaning=meaning))
    pd.DataFrame(met).to_csv(OUT/'METRIC_DEFINITIONS.csv',index=False)
    index=[]
    for p in list(OUT.glob('*.py'))+list((REPO/'validation/external_biology').glob('*.py')):
        for node in ast.walk(ast.parse(p.read_text(encoding='utf-8-sig'))):
            if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef)):index.append(dict(file=str(p.relative_to(REPO)),function=node.name,line=node.lineno))
    pd.DataFrame(index).to_csv(OUT/'CODE_FUNCTION_INDEX.csv',index=False)
    ledger=[]
    for r in pd.read_csv(OUT/'retained_historical_gene_disjoint_replay.csv').itertuples():
        ledger.append(dict(score='historical gene-disjoint partial Spearman',view=r.view,value=r.replay_rho,n=r.replay_n,unit='states',order='archived target-excluded refit',response='original nuclear secretory response; count view refers to fitting view',interpretation='Within-section adjusted association, not external time correlation',source='retained_historical_gene_disjoint_replay.csv'))
    for r in pd.read_csv(OUT/'retained_four_method_gene_disjoint_partial.csv').query("method=='MORPH' and response=='programme' and scale_um==250 and scope=='joint_four_method'").itertuples():
        ledger.append(dict(score='matched-four-method gene-disjoint partial Spearman',view=r.view,value=r.rho,n=r.n_states,unit='common states',order='separate target-excluded refits',response='locked original gene-disjoint response',interpretation='Different effective roster from historical single-method test',source='retained_four_method_gene_disjoint_partial.csv'))
    for r in pd.read_csv(OUT/'technical_covariate_sensitivity.csv').itertuples():
        for field,name in [('rho_unadjusted','frozen full-feature score Spearman'),('rho_partial_frozen_order','frozen full-feature adjusted score Spearman')]:
            ledger.append(dict(score=name,view='Nuclear',cohort=r.cohort,value=getattr(r,field),n=r.n_states,unit='states',order='unchanged full-feature frozen order',response='mean cohort-z-scored marker state expression',interpretation='Descriptive sensitivity; not a target-excluded refit',source='technical_covariate_sensitivity.csv'))
    for acc,val,n,source in [('GSE219011',.3142857142857143,6,'historical_temporal_replay.csv'),('GSE194123_historical',.8,5,'historical_temporal_replay.csv'),('GSE194123_alias_corrected',.48571428571428577,6,'GSE194123_alias_corrected_summary.csv')]:
        ledger.append(dict(score='across-gene Spearman',reference=acc,value=val,n=n,unit='genes',order='none: comparison of gene endpoint effects',response='MORPH vs reference gene effects',interpretation='Not pseudotime-versus-time correlation',source=source))
    for profile in [1,2]:ledger.append(dict(score='reference stage programme Spearman',reference='GSE242330',profile=profile,value=1.,n=4,unit='author FACS stages',order='MBC/prePB/PB/PC',response='six-gene stage pseudobulk programme score',interpretation='External programme consistency; no MORPH cells ordered by measured time',source='07_gse242330_programme_scores.csv'))
    pd.DataFrame(ledger).to_csv(OUT/'SCORE_INTERPRETATION_LEDGER.csv',index=False)
    for r in pd.read_csv(OUT/'GENE_DISJOINT_BCELL_EXTERNAL_CONCORDANCE.csv').query("panel=='Secretory'").itertuples():
        ledger.append(dict(score='target-excluded across-gene external effect Spearman',view=r.fitting_view,reference=r.reference_id,method=r.method,value=r.effect_spearman_rho,n=r.n_evaluable,unit='genes',n_common_states=r.n_common_states,order='previous real six-target-excluded refits',response='common nuclear state expression, gene endpoint effects',interpretation='Not measured-time correlation or full-panel held-out broad evaluation',source='GENE_DISJOINT_BCELL_EXTERNAL_CONCORDANCE.csv'))
    pd.DataFrame(ledger).to_csv(OUT/'SCORE_INTERPRETATION_LEDGER.csv',index=False)
    for p in sorted(more):
        r=dict(path=str(p.relative_to(REPO)),role='actual supplementary input or implementation',bytes=p.stat().st_size,sha256=a.sha(p));manifest=pd.concat([manifest[manifest.path!=r['path']],pd.DataFrame([r])],ignore_index=True)
    manifest.to_csv(OUT/'15_experiment_reproducibility_manifest.csv',index=False)
    # Do not include ZIP itself in its own manifest.
    rows=[]
    for p in sorted(OUT.rglob('*')):
            if p.is_file() and p.suffix not in ['.zip','.pyc'] and '__pycache__' not in p.parts and p.name!='DELIVERY_MANIFEST.csv' and 'packaging' not in p.name:rows.append(dict(path=p.relative_to(OUT).as_posix(),bytes=p.stat().st_size,sha256=a.sha(p)))
    pd.DataFrame(rows).to_csv(OUT/'DELIVERY_MANIFEST.csv',index=False)
    archive=OUT/'MORPH_Biological_Consistency_Audit.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(OUT.rglob('*')):
            if p.is_file() and p.suffix not in ['.zip','.pyc'] and '__pycache__' not in p.parts and 'packaging' not in p.name:z.write(p,p.relative_to(OUT))
    with zipfile.ZipFile(archive) as z:assert z.testzip() is None
    print('Verified archive:',archive.name,'bytes',archive.stat().st_size,'sha256',a.sha(archive))

if __name__=='__main__':main()
