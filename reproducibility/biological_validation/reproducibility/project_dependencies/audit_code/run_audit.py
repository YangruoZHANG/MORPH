"""Read-only reconstruction of accepted breast biological validation.

Run from the repository root with Python. Original outputs are never written.
"""
from pathlib import Path
import sys, json, hashlib, itertools, gzip, shutil, platform
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import spearmanr, kendalltau, rankdata
import anndata as ad

OUT=Path(__file__).resolve().parent
REPO=OUT.parents[1]
BASE=REPO/'outputs/biological_reference_validation_20261121'
sys.path.insert(0,str(REPO/'validation/external_biology'))
from run_all import paths
from score_bulk import score
P=paths(REPO)
LOCK=json.loads((OUT/'ANALYSIS_LOCK.json').read_text(encoding='utf-8'))
PANELS=LOCK['panels']; STAGES=['MBC','prePB','PB','PC']; INPUTS=set()

def csv(df,name):
    df.to_csv(OUT/name,index=False)
def read(path,**kwargs):
    path=Path(path);INPUTS.add(path.resolve())
    return pd.read_parquet(path) if path.suffix=='.parquet' else pd.read_csv(path,**kwargs)
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def rho(x,y):
    ok=np.isfinite(x)&np.isfinite(y)
    return spearmanr(np.asarray(x)[ok],np.asarray(y)[ok]).statistic if ok.sum()>2 and np.ptp(np.asarray(x)[ok]) and np.ptp(np.asarray(y)[ok]) else np.nan
def classify(v):
    r=np.ptp(v)
    if r<=1e-12:return 'flat'
    d=np.diff(v);tol=.1*r
    if (d>=-tol).all():return ['early_activation','mid_activation','late_activation'][int(np.argmax(d))] if (d>tol).sum()==1 else 'monotonically_increasing'
    if (d<=tol).all():return 'monotonically_decreasing'
    if np.argmax(v) in [1,2] and max(v[0],v[3])<max(v)-tol:return 'transient_activation'
    if np.argmin(v) in [1,2] and min(v[0],v[3])>min(v)+tol:return 'transient_repression'
    return 'other_non_monotonic'

def internal():
    meta=read(BASE/'data/target_states.parquet');coh=read(P['cohorts']);units=read(P['units'])
    members=read(P['members']);core=read(P['core']); INPUTS.update([P['whole'],P['nuclear'],P['operator']])
    raw=ad.read_h5ad(P['whole']);op=sparse.load_npz(P['operator']).tocsr()
    inventory=[];quarters=[];effects=[];curves=[];replay=[];dynamics=[];profiles={}
    old=read(BASE/'data/target_gene_trends.csv');oldfx=read(BASE/'data/target_gene_effects.csv')
    for view in LOCK['views']:
        counts=sparse.csr_matrix(sparse.load_npz(P['nuclear']) if view=='Nuclear' else raw.X,dtype=float)
        depth=np.asarray(counts.sum(axis=1)).ravel();med=np.median(depth[depth>0])
        x=counts[core.raw_row].multiply((med/np.maximum(depth[core.raw_row],1))[:,None]).tocsr();x.data=np.log1p(x.data)
        x=(op@x).toarray(); genes=np.asarray(raw.var_names)
        cache=BASE/f'data/state_expression_{view}.npz';INPUTS.add(cache)
        saved=np.load(cache,allow_pickle=True)
        replay.append(dict(item=f'{view} raw-to-state all 16985x313',max_abs_error=float(np.max(np.abs(x-saved['expression']))),pass_check=np.allclose(x,saved['expression'],atol=1e-12)))
        for c in PANELS:
            m=meta[(meta.cohort==c)&(meta.count_view==view)].copy();v=x[m.state_id];qs=m.quartile.str[1:].astype(int).to_numpy();tau=m.tau0_rank01.to_numpy();root=c[:2]
            profiles[(c,view)]=(m,v,genes)
            means=np.stack([v[qs==q].mean(0) for q in range(4)])
            spread=means.std(0,ddof=0);effect=np.divide(means[3]-means[0],spread,out=np.full(len(genes),np.nan),where=spread>0)
            for q in range(4):
                z=v[qs==q];s=m.loc[qs==q]
                quarters.append(pd.DataFrame(dict(cohort=c,view=view,stage=f'S{q}',gene=genes,mean=z.mean(0),median=np.median(z,axis=0),sd=z.std(0,ddof=0),n_states=len(z),n_raw_cells=int(s.n_cells.sum()),tau_min=s.tau0_raw.min(),tau_max=s.tau0_raw.max(),rank_min=s.tau0_rank01.min(),rank_max=s.tau0_rank01.max(),is_marker=np.isin(genes,PANELS[c]))))
            fx=pd.DataFrame(dict(cohort=c,view=view,gene=genes,early=means[0],late=means[3],raw_effect=means[3]-means[0],four_means_sd_ddof0=spread,standardized_effect=effect,spearman=[rho(tau,v[:,j]) for j in range(len(genes))],direction=np.sign(means[3]-means[0]),is_marker=np.isin(genes,PANELS[c])))
            effects.append(fx)
            prev=oldfx[(oldfx.cohort==c)&(oldfx.count_view==view)].set_index('gene_symbol').reindex(genes)
            replay.append(dict(item=f'{c} {view} raw endpoint effects',max_abs_error=np.max(np.abs(prev.effect_late_minus_early.to_numpy()-fx.raw_effect)),pass_check=np.allclose(prev.effect_late_minus_early,fx.raw_effect,atol=1e-12)))
            for j,g in enumerate(genes):
                dynamics.append(dict(cohort=c,view=view,gene=g,is_marker=g in PANELS[c],classification=classify(means[:,j]),peak_stage=int(np.argmax(means[:,j])),trough_stage=int(np.argmin(means[:,j])),peak_minus_early=max(means[:,j])-means[0,j],peak_minus_late=max(means[:,j])-means[3,j],**{f'S{k+1}_minus_S{k}':means[k+1,j]-means[k,j] for k in range(3)},S3_minus_S0=means[3,j]-means[0,j]))
            bins=np.minimum((tau*20).astype(int),19)
            for bi in range(20):
                z=v[bins==bi]
                if len(z):curves.append(pd.DataFrame(dict(cohort=c,view=view,bin=bi,tau_center=(bi+.5)/20,gene=genes,mean=z.mean(0),n_states=len(z))))
            if view=='Nuclear':
                nodes=read(P[c]);edge=read(P[c].parent/'FULL_STATE_EDGES.csv');outdeg=edge.source.value_counts();indeg=edge.target.value_counts();ids=set(nodes.node_id)
                ends=nodes[~nodes.node_id.isin(outdeg.index)]
                csv(ends,f'{root}_frozen_terminal_states.csv');csv(m,f'{root}_frozen_state_metadata.csv')
                rawmembers=members[members.unit_node_id.isin(ids)]
                inventory.append(dict(cohort=c,root_id=root,identity=m.identity.iloc[0],unit='coordinate-aggregated same-identity observed-cell state; metacell, not a nucleus',dataset='Xenium breast xe1',accession='NOT_ESTABLISHED_FROM_FROZEN_INPUT',technology='Xenium targeted in situ RNA profiling; 313 genes',raw_dataset_cells=raw.n_obs,retained_core_cells=len(core),n_states=len(m),cohort_raw_cells=len(rawmembers),sum_state_sizes=int(nodes.n_raw_cells.sum()),source_states=int(nodes.is_source_state.sum()),structural_sources=len(ids-set(edge.target)),edges=len(edge),terminal_states=len(ends),split_nodes=int((outdeg>1).sum()),native_branch_labels='NOT_FOUND',branch_validation='NOT_RUN',pseudotime='frozen source-hitting tau=-log(h), alpha=0.97; no CMI refinement',orientation='fixed upstream source ensemble; no external-score flip',subtypes=json.dumps(nodes.published_cell_type.value_counts().to_dict()),quartile_rule='frozen step assignments from source rank; copied without rebinning',source=str(P[c].relative_to(REPO))))
    quart=pd.concat(quarters,ignore_index=True);fx=pd.concat(effects,ignore_index=True)
    csv(pd.DataFrame(inventory).assign(accession='Zenodo record 10076046, xe1 / Xenium breast Rep1; no GEO ID asserted',source_record_url='https://zenodo.org/records/10076046'),'01_trajectory_inventory.csv');csv(quart,'03_internal_quartile_expression.csv');csv(fx,'internal_gene_effects.csv');csv(pd.DataFrame(dynamics),'10_adjacent_stage_expression_effects.csv');csv(pd.concat(curves),'all_genes_continuous_curves.csv');csv(pd.DataFrame(replay),'raw_reconstruction_checks.csv')
    # Bootstrap is descriptive within-section state resampling, never donor CI.
    rng=np.random.default_rng(LOCK['seed']);res=[]
    for (c,view),(m,v,genes) in profiles.items():
        js=[list(genes).index(g) for g in PANELS[c]];q=m.quartile.str[1:].astype(int).to_numpy();v=v[:,js]
        draws=np.stack([np.stack([v[q==k][rng.integers((q==k).sum(),size=(q==k).sum())].mean(0) for k in range(4)]) for _ in range(200)])
        for j,g in enumerate(PANELS[c]):
            cl=[classify(d[:,j]) for d in draws];values=draws[:,3,j]-draws[:,0,j]
            res.append(dict(cohort=c,view=view,gene=g,raw_delta_low=np.quantile(values,.025),raw_delta_high=np.quantile(values,.975),modal_class=max(set(cl),key=cl.count),modal_class_fraction=max(cl.count(a) for a in set(cl))/len(cl),interval_type='descriptive state resampling; not population CI',n_draws=200))
    csv(pd.DataFrame(res),'dynamics_descriptive_resampling.csv')
    return profiles,quart,fx

def external(fx,quart):
    records=[];summaries=[];checks=[]
    for acc in ['GSE219011','GSE194123']:
        expr=read(BASE/f'data/expression_{acc}.tsv',sep='\t',index_col=0);meta=read(BASE/f'data/metadata_{acc}.tsv',sep='\t',index_col=0)
        f=fx[(fx.cohort=='R1-b0')&(fx.view=='Nuclear')].set_index('gene')
        # Replay the scorer's actual CSV inputs, including their decimal
        # serialization. Sub-machine-scale tie changes can alter rank rho.
        prior_fx=read(BASE/'data/target_gene_effects.csv')
        prior_q=read(BASE/'data/target_gene_trends.csv')
        pf=prior_fx[(prior_fx.cohort=='R1-b0')&(prior_fx.count_view=='Nuclear')].set_index('gene_symbol')
        pq=prior_q[(prior_q.cohort=='R1-b0')&(prior_q.count_view=='Nuclear')].pivot(index='stage',columns='gene_symbol',values='expression_mean')
        target=pf.effect_late_minus_early.div(pq.std(ddof=0).replace(0,np.nan))
        traj=expr.T.groupby([meta.loc[expr.columns].subject,meta.loc[expr.columns].stage]).mean();a=traj.xs(min(meta.stage),level='stage');b=traj.xs(max(meta.stage),level='stage');subjects=a.index.intersection(b.index)
        for label,panel in [('Secretory',PANELS['R1-b0']),('all_measured_intersection',list(target.index))]:
            su,detail,_,delta=score(expr,meta,target,panel,20261121)
            summaries.append(dict(cohort='R1-b0',reference_id=acc,analysis=label,**su))
            if label=='Secretory':
                csv(delta.reset_index(),f'{acc}_paired_subject_effects.csv')
                for g in panel:
                    r=detail.set_index('gene_symbol');valid=g in r.index and bool(r.loc[g,'evaluable'])
                    reason='evaluable' if valid else 'absent_reference_symbol' if g not in expr.index else 'zero_variance_or_nonfinite_or_zero_effect'
                    records.append(dict(cohort='R1-b0',reference_id=acc,analysis=label,gene=g,morph_early=f.loc[g,'early'],morph_late=f.loc[g,'late'],morph_raw_effect=f.loc[g,'raw_effect'],morph_standardized_effect=f.loc[g,'standardized_effect'],reference_early=float(a.loc[subjects,g].mean()) if g in a else np.nan,reference_late=float(b.loc[subjects,g].mean()) if g in b else np.nan,reference_effect=float(r.loc[g,'reference_effect']) if g in r.index else np.nan,evaluable=valid,concordant=bool(r.loc[g,'concordant']) if g in r.index else False,exclusion_reason=reason,n_paired_sources=len(subjects),effect_scale='reference standardized within subject-stage profiles ddof=0',source=f'data/expression_{acc}.parquet + metadata TSV'))
            hist=read(BASE/f'metrics/{acc}/temporal_concordance_summary.csv');h=hist[hist.target_programme==label].iloc[0]
            for k in ['n_evaluable','n_concordant','effect_spearman_rho']:
                checks.append(dict(reference=acc,panel=label,metric=k,historical=h[k],recomputed=su[k],absolute_difference=abs(h[k]-su[k]),pass_check=np.isclose(h[k],su[k],atol=1e-12,equal_nan=True)))
    # Preserve all R0 activation contrasts, including secondary stromal cohort.
    ecm=read(BASE/'metrics/GSE110021/ecm_activation_by_gene.csv')
    em=read(BASE/'metrics/GSE110021/ecm_activation_concordance.csv')
    for r in ecm.to_dict('records'):
        f=fx[(fx.cohort==r['cohort'])&(fx.view=='Nuclear')&(fx.gene==r['gene_symbol'])]
        row=f.iloc[0] if len(f) else None
        records.append(dict(cohort=r['cohort'],reference_id='GSE110021',analysis=f"TGFb_minus_control_D{r['day']}",gene=r['gene_symbol'],morph_early=row.early if row is not None else np.nan,morph_late=row.late if row is not None else np.nan,morph_raw_effect=r['morph_effect'],morph_standardized_effect=row.standardized_effect if row is not None else np.nan,reference_effect=r['reference_effect'],evaluable=r['evaluable'],concordant=r['concordant'],exclusion_reason='evaluable' if r['evaluable'] else 'zero_or_nonfinite',source='metrics/GSE110021/ecm_activation_by_gene.csv',effect_scale='MORPH raw, reference standardized; no scale equality assumed'))
    for r in em.to_dict('records'):summaries.append(dict(**r,analysis=f"TGFb_minus_control_D{r['day']}"))
    mal=read(BASE/'malignant_followup/per_gene_effects.csv');ms=read(BASE/'malignant_followup/dataset_programme_summary.csv')
    for r in mal.to_dict('records'):
        f=fx[(fx.cohort=='R2-b0')&(fx.view=='Nuclear')&(fx.gene==r['gene'])];row=f.iloc[0] if len(f) else None
        records.append(dict(cohort='R2-b0',reference_id=r['accession'],analysis=r['analysis']+'::'+r['programme'],gene=r['gene'],morph_early=row.early if row is not None else np.nan,morph_late=row.late if row is not None else np.nan,morph_raw_effect=r['morph_delta'],morph_standardized_effect=r['morph_standardized'],reference_effect=r['reference_standardized'],reference_raw_effect=r['reference_delta'],reference_low=r['reference_low'],reference_high=r['reference_high'],evaluable=r['eligible'],concordant=r['concordant'],exclusion_reason=r['reason'] if pd.notna(r['reason']) else 'evaluable',source='malignant_followup/per_gene_effects.csv',effect_scale='original R2 scorer; see retained source'))
    for r in ms.to_dict('records'):summaries.append(dict(cohort='R2-b0',reference_id=r['accession'],analysis=r['analysis']+'::'+r['programme'],n_evaluable=r['n'],n_concordant=r['k'],effect_spearman_rho=r['effect_rho'],status=r['status'],n_dcis=r['n_dcis'],n_invasive=r['n_invasive'],design=r['design'],reference_programme_delta=r['reference_programme_delta'],programme_low=r['programme_low'],programme_high=r['programme_high']))
    # Explicitly preserve original pathology platform policy and negative result.
    old=read(BASE/'metrics/GSE3893/pathology_by_gene.csv')
    for r in old.to_dict('records'):
        records.append(dict(cohort='R2-b0',reference_id='GSE3893',analysis='original::'+r['platform_policy'],gene=r['gene_symbol'],morph_raw_effect=r['morph_effect'],reference_effect=r['reference_effect'],evaluable=r['evaluable'],concordant=r['concordant'],source='metrics/GSE3893/pathology_by_gene.csv',effect_scale='raw original endpoint scales; do not compare magnitudes across platforms'))
    df=pd.DataFrame(records);df['morph_direction']=np.sign(df.morph_raw_effect);df['reference_direction']=np.sign(df.reference_effect)
    csv(df,'05_gene_level_direction_concordance.csv');csv(pd.DataFrame(summaries),'08_three_trajectory_summary.csv');csv(pd.DataFrame(checks),'historical_temporal_replay.csv')
    return df,pd.DataFrame(summaries)

def gse242330():
    # Reuse the actual cached-raw parser without executing its downloader/main.
    sys.path.insert(0,str(BASE/'next_validation/scripts'))
    import external_transfer as et
    import tarfile
    from openpyxl import load_workbook
    refs=BASE/'next_validation/references';INPUTS.update(refs/f'GSE242330_{n}' for n in ['RAW.tar','SampleTag.xlsx','family.soft.gz'])
    rows=[];scores=[];pairs=[];sensitivity=[];parity=[]
    book=load_workbook(refs/'GSE242330_SampleTag.xlsx',data_only=True,read_only=True)
    old=read(BASE/'next_validation/external_stage_programme_scores.csv')
    with tarfile.open(refs/'GSE242330_RAW.tar') as tar:
        for rep,gsm in enumerate(['GSM7758185','GSM7758186'],1):
            tags,_=et.get_tags(book,rep)
            with gzip.open(tar.extractfile(f'{gsm}_NPCD_rep{rep}_RSEC_ReadsPerCell.csv.gz'),'rt',encoding='utf-8') as stream:
                pooled,tally,features,indices,seen,nfeatures=et.aggregate(stream,tags)
            mat=np.array([[np.log1p(pooled[s][g]/pooled[s]['total']*1e6) for g in PANELS['R1-b0']] for s in STAGES]);v=mat.mean(1)
            for k,s in enumerate(STAGES):
                for j,g in enumerate(PANELS['R1-b0']):rows.append(dict(replicate=rep,GSM=gsm,stage=s,stage_index=k,gene=g,assay_symbol=features[g],pooled_count=pooled[s][g],total_all_assay_count=pooled[s]['total'],ln1p_CPM=mat[k,j],programme_contribution=mat[k,j]/6,n_cells=tally[s],n_assay_features=nfeatures))
                oldv=old[(old.replicate==rep)&(old.stage==s)&(old.panel=='fixed_secretory')].programme_score.iloc[0]
                scores.append(dict(replicate=rep,GSM=gsm,stage=s,stage_index=k,n_cells=tally[s],programme_score=v[k],adjacent_difference=v[k]-v[k-1] if k else np.nan,PC_minus_MBC=v[3]-v[0],spearman=rho(np.arange(4),v),kendall=kendalltau(np.arange(4),v).statistic,exact_two_sided_p=sum(abs(rho(np.arange(4),np.array(p)))>=abs(rho(np.arange(4),v))-1e-12 for p in itertools.permutations(v))/24,independent_donor='UNVERIFIED',score_definition='mean of six ln(1+CPM) after stage pseudobulk; total whole assay denominator'))
                parity.append(dict(replicate=rep,stage=s,old=oldv,recomputed=v[k],difference=v[k]-oldv,pass_check=np.isclose(v[k],oldv,atol=1e-12)))
            for i,j in itertools.combinations(range(4),2):pairs.append(dict(replicate=rep,early=STAGES[i],late=STAGES[j],difference=v[j]-v[i],concordant=v[j]>v[i]))
            for j,g in enumerate(PANELS['R1-b0']):
                for typ,sv in [('single_gene',mat[:,j]),('leave_one_gene_out',np.delete(mat,j,axis=1).mean(1))]:
                    sensitivity.append(dict(replicate=rep,gene=g,type=typ,spearman=rho(np.arange(4),sv),kendall=kendalltau(np.arange(4),sv).statistic,endpoint_delta=sv[3]-sv[0],positive_adjacent=int((np.diff(sv)>0).sum())))
    book.close()
    csv(pd.DataFrame(rows),'06_gse242330_stage_gene_expression.csv');csv(pd.DataFrame(scores),'07_gse242330_programme_scores.csv');csv(pd.DataFrame(pairs),'gse242330_six_stage_pairs.csv');csv(pd.DataFrame(sensitivity),'gse242330_gene_sensitivity.csv');csv(pd.DataFrame(parity),'gse242330_raw_replay_checks.csv')
    return pd.DataFrame(scores)

def coverage(profiles):
    records=[]
    for c,acc in [('R0-b0','GSE110021'),('R2-b0','GSE3893_GPL570')]:
        m,x,genes=profiles[(c,'Nuclear')];e=read(BASE/f'data/expression_{acc}.parquet')
        common=[g for g in genes if g in e.index and g not in sum(PANELS.values(),[])]
        a=x[:,[list(genes).index(g) for g in common]];b=e.loc[common].to_numpy().T
        use=(a.std(0)>0)&(b.std(0)>0);a=a[:,use];b=b[:,use];common=np.array(common)[use]
        if len(common)<10:
            records.append(dict(cohort=c,reference_id=acc,status='NOT_RUN',reason='Fewer than 10 disjoint variable shared genes'));continue
        a=(a-a.mean(0))/a.std(0);b=(b-b.mean(0))/b.std(0)
        ar=np.apply_along_axis(rankdata,1,a);br=np.apply_along_axis(rankdata,1,b)
        ar-=ar.mean(1,keepdims=True);br-=br.mean(1,keepdims=True)
        sim=(ar@br.T)/(np.linalg.norm(ar,axis=1)[:,None]*np.linalg.norm(br,axis=1)[None,:])
        d=pd.DataFrame(sim,columns=e.columns);d.insert(0,'quartile',m.quartile.to_numpy());d.insert(0,'state_id',m.state_id.to_numpy());csv(d,f'{c[:2]}_state_by_reference_similarity.csv')
        (OUT/f'{c[:2]}_coverage_genes.txt').write_text('\n'.join(common),encoding='utf-8')
        records.append(dict(cohort=c,reference_id=acc,status='EXPLORATORY_SIMILARITY_ONLY',n_states=len(m),shared_disjoint_variable_genes=len(common),n_reference_samples=len(e.columns),match_confidence='NOT_CALIBRATED',reliably_covered_states=np.nan,reason='Cross-platform similarity has no independent state-match threshold. No claim of missing intermediate stage. All evaluation markers excluded.'))
    csv(pd.DataFrame(records),'09_reference_state_coverage.csv')
    csv(pd.DataFrame([dict(cohort=c,status='NOT_RUN',full_trajectory_preserved=True,reason='No validated independent state correspondence or coverage interval; interval optimisation prohibited',n_full_states=len(profiles[(c,'Nuclear')][0])) for c in PANELS]),'12_coverage_matched_comparison.csv')
    csv(pd.DataFrame([dict(cohort=c,status='NOT_RUN',reason='Frozen nodes have no native branch IDs; b0 is cohort, not branch. Topological split nodes and terminals in inventory do not establish biological branches.',minimum_states=50,minimum_endpoint_states=10) for c in PANELS]),'11_branch_specific_validation.csv')

def reuse():
    enr=read(P['enrichment']);enr=enr[enr.cohort.isin(PANELS)].copy();enr['analysis']='existing frozen spatial-block competitive enrichment; not new unmatched-state discovery';enr['source_file']=str(P['enrichment'].relative_to(REPO));csv(enr,'13_additional_programme_enrichment.csv')
    catalog=read(P['catalog']);csv(catalog,'original_43_programme_catalog.csv')
    b=read(BASE/'cross_method_benchmark/results/four_method_external_metrics.csv');b['cohort']='R1-b0';b['status']='EXISTING_MATCHED_ANALYSIS';b['source_file']='cross_method_benchmark/results/four_method_external_metrics.csv'
    missing=pd.DataFrame([dict(cohort=c,status='NOT_RUN',reason='No audited matched four-method state-order export identified for this cohort in prior cross_method_benchmark',method=method) for c in ['R0-b0','R2-b0'] for method in ['CellRank-on-DPT','PAGA+DPT','Palantir']])
    csv(pd.concat([b,missing],ignore_index=True),'14_baseline_method_comparison.csv')
    for f in ['cross_method_benchmark/gene_denominator_audit.csv','cross_method_benchmark/CROSS_METHOD_FINAL_REPORT.md','followup/exclusion_by_gene.csv','followup/marker_paired_effects.csv','followup/subject_and_lodo.csv','followup/marker_matched_pseudo_sets.csv','malignant_followup/SAMPLE_LABEL_AUDIT.md','malignant_followup/source_manifest.tsv','next_validation/02_DATA_ACCESS_AND_METADATA_AUDIT.tsv']:
        p=BASE/f
        if p.exists():
            INPUTS.add(p);dest=OUT/'retained_audits'/f;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest)

def metadata():
    rows=[]
    for acc in ['GSE219011','GSE194123','GSE110021','GSE3893','GSE195861','GSE66301','GSE41227','GSE59246','GSE176078','GSE242330','GSE269194']:
        candidates=list((BASE/'data/external_references').glob(f'{acc}*family*'))+list((BASE/'next_validation/references').glob(f'{acc}*family*'))+list((BASE/'malignant_followup').rglob(f'{acc}*soft*'))
        info={}
        for p in candidates[:1]:
            INPUTS.add(p)
            try:
                with gzip.open(p,'rt',encoding='utf-8',errors='replace') as f:
                    for line in f:
                        if line.startswith('^SAMPLE'):break
                        if line.startswith('!Series_') and ' = ' in line:
                            k,v=line.rstrip().split(' = ',1);info.setdefault(k,[]).append(v)
            except (EOFError,OSError):pass
        if not info:
            matrix=BASE/f'malignant_followup/references/{acc}_series_matrix.txt.gz'
            if matrix.exists():
                INPUTS.add(matrix)
                import csv as csv_module
                with gzip.open(matrix,'rt',encoding='utf-8',errors='replace') as stream:
                    for line in stream:
                        if line.startswith('!Sample_'):break
                        if line.startswith('!Series_'):
                            fields=next(csv_module.reader([line.rstrip()],delimiter='\t'))
                            info.setdefault(fields[0],[]).extend(fields[1:])
                candidates=[matrix]
        meta=BASE/f'data/metadata_{acc}.tsv'
        d=read(meta,sep='\t') if meta.exists() else pd.DataFrame()
        rows.append(dict(reference_id=acc,title='; '.join(info.get('!Series_title',['NOT_FOUND_IN_CACHED_SERIES_METADATA'])),PMID=';'.join(info.get('!Series_pubmed_id',[])),design='; '.join(info.get('!Series_overall_design',[])),summary='; '.join(info.get('!Series_summary',[])),n_metadata_samples=len(d) if len(d) else np.nan,organism='Homo sapiens',sample_ids=';'.join(d.gsm.astype(str)) if 'gsm' in d else 'see retained source label audit',normalization=';'.join(d.normalization.dropna().unique()) if 'normalization' in d else 'see original scoring source and retained label audit',URL=f'https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={acc}',cache=str(candidates[0].relative_to(REPO)) if candidates else 'NOT_FOUND',limitation='No independent lineage ground truth; study-specific inference units retained'))
    csv(pd.DataFrame(rows),'04_external_reference_metadata.csv')

def main():
    OUT.mkdir(exist_ok=True);INPUTS.add(OUT/'ANALYSIS_LOCK.json')
    if '--check-only' in sys.argv:
        from run_all import audit
        target=OUT/'check_only';target.mkdir(exist_ok=True)
        audit(REPO,target,P)
        print('PASS: existing offline input audit; no download, export or core inference',flush=True)
        return
    print('Starting read-only reconstruction',flush=True)
    profiles,q,fx=internal();print('Raw reconstruction and all gene dynamics complete',flush=True)
    external(fx,q);print('Temporal score replay and all negative results assembled',flush=True)
    gse242330();print('GSE242330 raw counts/tag replay complete',flush=True)
    coverage(profiles);reuse();metadata()
    inputs=[]
    for p in sorted(INPUTS):
        inputs.append(dict(path=str(p.relative_to(REPO)),role='source input or actual implementation',bytes=p.stat().st_size,sha256=sha(p)))
    for p in [*Path(__file__).parent.glob('*.py'),*list((REPO/'validation/external_biology').glob('*.py')),BASE/'next_validation/scripts/external_transfer.py',P['fig3_script'],P['marker_script']]:
        inputs.append(dict(path=str(p.relative_to(REPO)),role='executed or audited source code',bytes=p.stat().st_size,sha256=sha(p)))
    csv(pd.DataFrame(inputs).drop_duplicates('path'),'15_experiment_reproducibility_manifest.csv')
    import scipy,matplotlib
    (OUT/'runtime.json').write_text(json.dumps(dict(python=sys.version,platform=platform.platform(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,anndata=ad.__version__,matplotlib=matplotlib.__version__,seed=LOCK['seed']),indent=2),encoding='utf-8')
    print('Finished audit tables',flush=True)

if __name__=='__main__':main()
