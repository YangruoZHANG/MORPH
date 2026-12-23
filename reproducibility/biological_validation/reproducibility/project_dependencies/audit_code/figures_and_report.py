"""Publication plots and evidence-grounded draft sections; run after run_audit.py."""
from pathlib import Path
import json,sys,itertools,hashlib,zipfile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from adjustText import adjust_text

OUT=Path(__file__).resolve().parent;REPO=OUT.parents[1];BASE=REPO/'outputs/biological_reference_validation_20261121'
sys.path.insert(0,str(REPO/'validation/external_biology'))
from run_all import paths,literal
P=paths(REPO);PANELS=json.loads((OUT/'ANALYSIS_LOCK.json').read_text())['panels']
F=OUT/'figures';F.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':12,'axes.labelsize':10,'pdf.fonttype':42,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False})
COLORS=['#A84A65','#367CAD','#32866D'];TITLES=['R0 stromal ECM','R1 B-cell secretory','R2 epithelial lipid-related']
CAP=[]
def read(n):return pd.read_csv(OUT/n)
def save(fig,name,caption,data):
    for ext in ['pdf','svg','png']:fig.savefig(F/f'{name}.{ext}',bbox_inches='tight',dpi=300)
    plt.close(fig);CAP.append(f'## {name}\n\n{caption}\n\nSource data: '+', '.join(data)+'\n')
def table(d):return d.to_markdown(index=False,floatfmt='.6g')

def figures():
    q=read('03_internal_quartile_expression.csv');fx=read('internal_gene_effects.csv');inv=read('01_trajectory_inventory.csv')
    fig,axs=plt.subplots(3,2,figsize=(8,10),layout='constrained')
    for j,c in enumerate(PANELS):
        nodes=pd.read_csv(P[c]);edges=pd.read_csv(P[c].parent/'FULL_STATE_EDGES.csv');xy=nodes.set_index('node_id')[['spatial_x','spatial_y']];segs=np.stack([xy.loc[edges.source].to_numpy(),xy.loc[edges.target].to_numpy()],1)
        axs[j,0].add_collection(LineCollection(segs,color='#BFC4C7',lw=.3,alpha=.5));pts=axs[j,0].scatter(nodes.spatial_x,nodes.spatial_y,c=nodes.pseudotime,cmap='viridis',s=2,rasterized=True);axs[j,0].set_aspect('equal');axs[j,0].invert_yaxis();axs[j,0].set_title(TITLES[j]+f'\nn={len(nodes):,} states');axs[j,0].set(xlabel='Tissue x (µm)',ylabel='Tissue y (µm)');fig.colorbar(pts,ax=axs[j,0],label='Frozen structural pseudotime',shrink=.65)
        m=pd.read_csv(OUT/f'{c[:2]}_frozen_state_metadata.csv');axs[j,1].hist(m.tau0_raw,bins=25,color=COLORS[j]);axs[j,1].set(xlabel='Frozen structural pseudotime',ylabel='States');axs[j,1].text(.97,.95,f"{int(inv.iloc[j].terminal_states)} terminal nodes\nNative biological branch IDs unavailable",ha='right',va='top',transform=axs[j,1].transAxes,fontsize=8)
    save(fig,'A_frozen_trajectory_structure','Actual frozen parent edges and observed representative coordinates; one breast section. State units are exact-member metacells. Tree terminal nodes do not establish biological branches. No tree or ordering was refit.',['01_trajectory_inventory.csv','R0_frozen_state_metadata.csv','R1_frozen_state_metadata.csv','R2_frozen_state_metadata.csv'])
    fig,axs=plt.subplots(1,3,figsize=(8,3.8),layout='constrained')
    for j,c in enumerate(PANELS):
        d=q[(q.cohort==c)&(q.view=='Nuclear')&q.is_marker];a=d.pivot(index='gene',columns='stage',values='mean').reindex(PANELS[c]);z=a.sub(a.mean(1),axis=0).div(a.std(1,ddof=0).replace(0,np.nan),axis=0).fillna(0);im=axs[j].imshow(z,cmap='RdBu_r',vmin=-1.7,vmax=1.7,aspect='auto');axs[j].set_yticks(range(len(a)),a.index);axs[j].set_xticks(range(4),a.columns);axs[j].set_title(TITLES[j]);fig.colorbar(im,ax=axs[j],shrink=.6,label='Four-means gene z score')
    save(fig,'B_all_fixed_markers','Original evaluation panels; mean state expression in frozen pseudotime quartiles, gene-wise z-scored across four means for display only. Nuclear raw counts are median-depth normalized per raw cell, ln(1+x), then averaged over exact state members. State counts and raw expression statistics are in source data.',['03_internal_quartile_expression.csv'])
    d=read('05_gene_level_direction_concordance.csv');pan=[('R0-b0','GSE110021','TGFb_minus_control_D1'),('R0-b0','GSE110021','TGFb_minus_control_D20'),('R1-b0','GSE219011','Secretory'),('R1-b0','GSE194123','Secretory')]+[('R2-b0',a,'overall::Lipid_4') for a in ['GSE66301','GSE41227','GSE59246','GSE3893']]
    fig,axs=plt.subplots(2,4,figsize=(14,7),layout='constrained')
    for ax,(c,acc,an) in zip(axs.flat,pan):
        z=d[(d.cohort==c)&(d.reference_id==acc)&(d.analysis==an)].drop_duplicates('gene');x=z.morph_standardized_effect if c=='R1-b0' else z.morph_raw_effect;y=z.reference_raw_effect if c=='R2-b0' else z.reference_effect
        ax.axhline(0,color='.7',lw=.7);ax.axvline(0,color='.7',lw=.7);ax.scatter(x,y,color=COLORS[list(PANELS).index(c)])
        texts=[]
        for _,r in z.iterrows():
            if np.isfinite(x.loc[r.name]) and np.isfinite(y.loc[r.name]):texts.append(ax.text(x.loc[r.name],y.loc[r.name],r.gene,fontsize=8))
        ax.margins(x=.18,y=.18)
        finite=np.isfinite(x.to_numpy())&np.isfinite(y.to_numpy())
        adjust_text(texts,ax=ax,x=x.to_numpy()[finite],y=y.to_numpy()[finite],iter_lim=100,arrowprops=dict(arrowstyle='-',color='.5',lw=.5))
        ax.set_title(acc+'\n'+c+' '+an.split('::')[0],fontsize=10);ax.set(xlabel='MORPH raw stage-label difference' if c=='R2-b0' else 'MORPH standardized endpoint effect' if c=='R1-b0' else 'MORPH raw pseudotime difference',ylabel='Reference raw stage difference' if c=='R2-b0' else 'Reference standardized effect')
    fig.canvas.draw();individual=F/'individual_external_panels';individual.mkdir(exist_ok=True)
    for ax,(c,acc,an) in zip(axs.flat,pan):
        bbox=ax.get_tightbbox(fig.canvas.get_renderer()).transformed(fig.dpi_scale_trans.inverted()).padded(.04)
        for ext in ['pdf','svg','png']:fig.savefig(individual/f'{c[:2]}_{acc}_{an.replace("::","_")}.{ext}',bbox_inches=bbox,dpi=300)
    save(fig,'C_all_external_effects','Original native-effect definitions retained: R0 raw S3−S0 versus standardized activation effect; R1 standardized pseudotime versus standardized temporal effect; R2 raw invasive−DCIS label contrast on both sides. These are separate axes and are not equal-scale cross-platform comparisons. R1 GSE194123 historical 5-gene analysis is shown; alias-corrected six-gene analysis is separate. GSE195861 malignant annotation is missing and analysis is NOT_RUN. All subtype and platform sensitivity rows retained. R1 n=6/5; R0/R2 n=4. Individual panels are separately exported at legible native type size for multipage Supplementary use; the full grid is a review overview.',['05_gene_level_direction_concordance.csv','08_three_trajectory_summary.csv','R2_supplemental_frozen_quartile_summary.csv'])
    sup=read('R2_supplemental_frozen_quartile_by_gene.csv');fig,axs=plt.subplots(2,2,figsize=(8,6.8),layout='constrained')
    for ax,acc in zip(axs.flat,['GSE66301','GSE41227','GSE59246','GSE3893']):
        z=sup[(sup.reference_id==acc)&(sup.analysis=='overall')&(sup.programme=='Lipid_4')];ax.scatter(z.morph_standardized_effect,z.reference_effect,color=COLORS[2]);ax.axhline(0,color='.65',lw=.6);ax.axvline(0,color='.65',lw=.6)
        tx=[ax.text(r.morph_standardized_effect,r.reference_effect,r.gene,fontsize=8) for r in z.itertuples()];ax.margins(.2);adjust_text(tx,ax=ax,iter_lim=100,arrowprops=dict(arrowstyle='-',color='.5',lw=.5));ax.set_title(acc+f'\n{int(z.concordant.sum())}/{int(z.evaluable.sum())} directions');ax.set(xlabel='MORPH standardized S3−S0',ylabel='Reference standardized stage effect')
    save(fig,'C2_R2_fixed_pseudotime_effects','Supplemental fixed-quartile R2 comparison, explicitly separate from the original invasive−DCIS grouping. All four genes and all four completed primary pathology references retained. MORPH standardized effects use four-quartile-means population SD; reference effects use the original study-specific standardization. No change to orientation, panel, roots or states; no claim of lineage accuracy.',['R2_supplemental_frozen_quartile_by_gene.csv','R2_supplemental_frozen_quartile_summary.csv'])
    s=read('07_gse242330_programme_scores.csv');fig,axs=plt.subplots(1,2,figsize=(8,3.8),layout='constrained')
    for ax,(rep,z) in zip(axs,s.groupby('replicate')):
        z=z.sort_values('stage_index');ax.plot(range(4),z.programme_score,'o-',color=COLORS[1]);ax.set_xticks(range(4),z.stage);ax.set_ylim(2,7.4)
        for k,r in enumerate(z.itertuples()):ax.annotate(f'{r.programme_score:.3f}\nn={r.n_cells}',(k,r.programme_score),xytext=(0,8),textcoords='offset points',ha='center',fontsize=9)
        ax.set_title(f"Author experimental profile {rep}\nPC−MBC={z.PC_minus_MBC.iloc[0]:.3f}; ρ=τ=1");ax.set_ylabel('Mean six-gene ln(1+stage-pseudobulk CPM)')
    save(fig,'D_GSE242330_actual_stage_scores','Eight actual stage scores from cached raw author count files joined to author sample tags. Denominator sums all assayed genes before ln(1+CPM); equal six-gene weights. Author profiles are not verified independent donors. Correlation n=4 stages/profile, exact two-sided stage-permutation p=2/24=0.0833; six pairwise directions share stages and are not six independent replicates.',['06_gse242330_stage_gene_expression.csv','07_gse242330_programme_scores.csv'])
    fig,axs=plt.subplots(1,2,figsize=(8,6.5),layout='constrained')
    for ax,r in zip(axs,['R0','R2']):
        a=read(f'{r}_state_by_reference_stage_similarity.csv');v=a.drop(columns=['state_id']);m=read(f'{r}_frozen_state_metadata.csv').set_index('state_id').loc[a.state_id];order=np.argsort(m.tau0_rank01.to_numpy(),kind='stable');im=ax.imshow(v.iloc[order],aspect='auto',cmap='RdBu_r',vmin=-.5,vmax=.5,rasterized=True);ax.set_title(f'{r}: disjoint-gene stage similarity\nUncalibrated, no match calls',fontsize=10);ax.set_xticks(range(len(v.columns)),[c.replace('::','\n') for c in v.columns],rotation=90,fontsize=7);ns=m.quartile.value_counts().reindex(['S0','S1','S2','S3']).to_numpy();ends=np.cumsum(ns);ax.set_yticks(ends-ns/2,[f'S{i}\nn={n}' for i,n in enumerate(ns)],fontsize=8)
        for end in ends[:-1]:ax.axhline(end-.5,color='white',lw=.6)
        fig.colorbar(im,ax=ax,label='Mean sample-level gene-rank similarity',shrink=.7)
    save(fig,'E_exploratory_reference_similarity','Frozen states ordered by actual rank pseudotime against author reference stages/conditions. Similarity averages sample-level disjoint-gene correlations within each labelled reference stage; it is not calibrated coverage. All 14 evaluation markers excluded. R0 uses day/treatment; R2 uses DCIS/IDC in four references, with the single GPL570 platform subset explicitly labelled for GSE3893. Within-dataset gene centering does not remove every platform/composition effect. No state is declared covered or absent.',['reference_stage_similarity_design.csv','R0_state_by_reference_stage_similarity.csv','R2_state_by_reference_stage_similarity.csv'])
    fig,axs=plt.subplots(1,3,figsize=(8,3.8),layout='constrained')
    for ax,(c,genes) in zip(axs,PANELS.items()):
        for g in genes:
            v=q[(q.cohort==c)&(q.view=='Nuclear')&(q.gene==g)].sort_values('stage')['mean'].to_numpy();sd=v.std();ax.plot(range(4),(v-v.mean())/sd if sd else np.zeros(4),'o-',label=g)
        ax.set_title(c+' all fixed markers');ax.set_xticks(range(4),['S0','S1','S2','S3']);ax.set_ylabel('Four-means z score');ax.legend(fontsize=8)
    save(fig,'F_complete_marker_dynamics','All markers displayed under identical rules, including flat and non-monotonic genes. Four-mean classification and 20-bin continuous curves are archived. Descriptive state bootstrap does not replace tissue replication. Native branch labels were unavailable; branch-specific validation is NOT_RUN.',['10_adjacent_stage_expression_effects.csv','all_genes_continuous_curves.csv','dynamics_descriptive_resampling.csv'])
    full=read('08_three_trajectory_summary.csv');labels=[];vals=[]
    for c,acc,an in [('R0-b0','GSE110021','TGFb_minus_control_D1'),('R0-b0','GSE110021','TGFb_minus_control_D20'),('R1-b0','GSE219011','Secretory'),('R1-b0','GSE194123','Secretory')]+[('R2-b0',a,'overall::Lipid_4') for a in ['GSE3893','GSE66301','GSE41227','GSE59246']]:
        row=full[(full.cohort==c)&(full.reference_id==acc)&(full.analysis==an)].iloc[0];labels.append(c[:2]+' '+acc+(' D'+an.rsplit('D',1)[1] if c=='R0-b0' else ''));vals.append(row.n_concordant/row.n_evaluable)
    pd.DataFrame(dict(comparison=labels,concordance=vals)).to_csv(F/'G_source_data.csv',index=False)
    fig,ax=plt.subplots(figsize=(8,4),layout='constrained');ax.barh(labels[::-1],np.array(vals[::-1])*100,color='#8199AD');ax.set_xlim(0,115);ax.set_xlabel('Original marker direction concordance (%)');ax.set_title('Original comparisons retained; coverage-matched analysis NOT_RUN');ax.text(1.01,.5,'Independent matching\ninterval unavailable.\nNo interval search.',transform=ax.transAxes,va='center',fontsize=9)
    save(fig,'G_full_comparisons_and_matched_blocker','Full-trajectory proportions only. Marker denominators are 4,4,6,5,4,4,4,4, respectively. No coverage-matched score was generated because an independent match interval is unestablished. Bars do not establish lineage accuracy or direct method superiority.',['08_three_trajectory_summary.csv','12_coverage_matched_comparison.csv'])
    e=read('13_additional_programme_enrichment.csv');fig,axs=plt.subplots(3,1,figsize=(8,10),layout='constrained')
    for ax,c in zip(axs,PANELS):
        z=e[(e.cohort==c)&(e.q_global<.05)].sort_values(['q_global','p']).drop_duplicates('term').head(8)
        if len(z):
            names=[t[:45] for t in z.term];ax.barh(names[::-1],-np.log10(np.maximum(z.q_global.to_numpy()[::-1],1e-300)),color=COLORS[list(PANELS).index(c)]);ax.set_xlabel('−log10(original global q)')
        else:ax.text(.5,.5,'No terms with original global q<0.05',ha='center',transform=ax.transAxes)
        ax.set_title(c+' existing enrichment')
    save(fig,'H_existing_spatial_block_enrichment','Display of at most eight terms per cohort with smallest original global q<0.05; complete tests including nonsignificant terms retained. Background is the 313-gene assay; original spatial-block competitive test, not new unmatched-state enrichment. These associations do not establish additional externally missing states.',['13_additional_programme_enrichment.csv'])
    bg=read('gse242330_matched_background_all_attempts.csv');bs=read('gse242330_matched_background_summary.csv')
    fig,axs=plt.subplots(1,2,figsize=(8,3.8),layout='constrained')
    for ax,(rep,v) in zip(axs,bg[bg.accepted].groupby('profile')):
        target=bs[bs.profile==rep].target_endpoint.iloc[0];ax.hist(v.endpoint_delta,bins=15,color='#AAB7C1',edgecolor='white');ax.axvline(target,color=COLORS[1],lw=2,label=f'Fixed panel: {target:.3f}');ax.set_title(f'GSE242330 profile {rep}\n58/10,000 matched sets accepted');ax.set(xlabel='Programme PC−MBC',ylabel='Accepted background sets');ax.legend(fontsize=9)
    save(fig,'I_exploratory_matched_background','Exploratory fixed-seed background analysis. Candidate pools match eight-stage mean logCPM and cell detection; fixed acceptance also constrains detection difference and mean within-set across-stage correlation. All 10,000 attempts and rejections retained; 58 unique sets met criteria. Reference feature rosters differ (30,322/30,432); alignment preserves full per-profile library denominators. One-sided empirical endpoint exceedance p=1/59 in each profile; controls are dependent and this is not a population test or a MORPH-versus-baseline comparison.',['BACKGROUND_CONTROL_LOCK.json','gse242330_matched_background_all_attempts.csv','gse242330_matched_background_summary.csv'])
    b=read('matched_R1_programme_progression.csv');fig,ax=plt.subplots(figsize=(8,3.5),layout='constrained');ax.barh(b.method,b.programme_spearman,color=[COLORS[1] if m=='MORPH' else '#AAB7C1' for m in b.method]);ax.set(xlim=(0,1),xlabel='Spearman: native pseudotime vs common secretory score',title='R1 matched 439-state descriptive programme association')
    for i,r in enumerate(b.itertuples()):ax.text(r.programme_spearman+.015,i,f'{r.programme_spearman:.3f}',va='center')
    save(fig,'J_matched_method_programme_association','All methods use the same 439 states, same nuclear state expression and fixed six-gene score (cohort-standardized genes, equal weights). Original full-feature archived order, not gene-disjoint refits. Native orientation preserved. Shared DPT methods have identical ranks; no branch scores assigned. Association is descriptive and does not establish lineage accuracy.',['matched_R1_programme_progression.csv','matched_R1_marker_dynamics.csv'])
    (F/'CAPTIONS.md').write_text('\n'.join(CAP),encoding='utf-8')

def provenance():
    # Use original literal marker definitions, not an externally optimised panel.
    markers=literal(P['marker_script'],'MARKERS');markers['Lipid_related']=PANELS['R2-b0']
    prior=literal(REPO/'SUBMISSION_FINAL/algorithm/validation/audit_multifamily_nuclear_identity_v54_20261024.py','MARKERS');prior=set(sum(prior.values(),[]))
    names={'PCOLCE':'procollagen C-endopeptidase enhancer','FBLN1':'fibulin 1','MMP2':'matrix metallopeptidase 2','MMP1':'matrix metallopeptidase 1','MZB1':'marginal zone B and B1 cell specific protein','PRDM1':'PR/SET domain 1','TNFRSF17':'TNF receptor superfamily member 17','DERL3':'derlin 3','SLAMF7':'SLAM family member 7','TENT5C':'terminal nucleotidyltransferase 5C','FASN':'fatty acid synthase','SCD':'stearoyl-CoA desaturase','SQLE':'squalene epoxidase','SEC24A':'SEC24 homolog A, COPII coat complex component'}
    biology={'PCOLCE':('Procollagen processing','7523404','https://pubmed.ncbi.nlm.nih.gov/7523404/'),'FBLN1':('Extracellular matrix organization','NOT_VERIFIED','https://www.ncbi.nlm.nih.gov/gene/2192'),'MMP2':('Matrix proteolysis','NOT_VERIFIED','https://www.ncbi.nlm.nih.gov/gene/4313'),'MMP1':('Collagen proteolysis','NOT_VERIFIED','https://www.ncbi.nlm.nih.gov/gene/4312'),'MZB1':('ER cochaperone; immunoglobulin secretion','21093319;30257949','https://pubmed.ncbi.nlm.nih.gov/30257949/'),'PRDM1':('Plasma-cell commitment transcriptional regulator','15772984;DOI:10.1002/path.1752','https://pubmed.ncbi.nlm.nih.gov/15772984/'),'TNFRSF17':('BCMA; plasma-cell associated survival receptor','NOT_VERIFIED','https://pmc.ncbi.nlm.nih.gov/articles/PMC5560601/'),'DERL3':('ER-associated protein quality control','16449189','https://reactome.org/content/detail/R-HSA-8866516'),'SLAMF7':('Immune receptor, plasma-cell associated not lineage-specific','NOT_VERIFIED','https://pmc.ncbi.nlm.nih.gov/articles/PMC5560601/'),'TENT5C':('Immunoglobulin mRNA polyadenylation; alias FAM46C','DOI:10.1038/s41467-020-15835-3','https://www.nature.com/articles/s41467-020-15835-3'),'FASN':('Fatty-acid synthesis','NOT_VERIFIED','https://www.ncbi.nlm.nih.gov/gene/2194'),'SCD':('Fatty-acid desaturation','NOT_VERIFIED','https://www.ncbi.nlm.nih.gov/gene/6319'),'SQLE':('Sterol synthesis','NOT_VERIFIED','https://www.ncbi.nlm.nih.gov/gene/6713'),'SEC24A':('COPII cargo trafficking; not a lipid enzyme','NOT_VERIFIED','https://www.ncbi.nlm.nih.gov/gene/10802')}
    for gene,ident,url in [
        ('FBLN1','DOI:10.1172/jci.insight.124529','https://content.the-jci.org/articles/view/124529'),
        ('MMP1','1392165','https://pubmed.ncbi.nlm.nih.gov/1392165/'),
        ('MMP2','25469981','https://pubmed.ncbi.nlm.nih.gov/25469981/'),
        ('TNFRSF17','28817638;DOI:10.1371/journal.pone.0183264','https://pmc.ncbi.nlm.nih.gov/articles/PMC5560601/'),
        ('SLAMF7','28817638;DOI:10.1371/journal.pone.0183264','https://pmc.ncbi.nlm.nih.gov/articles/PMC5560601/'),
        ('DERL3','16449189;DOI:10.1083/jcb.200507057','https://pubmed.ncbi.nlm.nih.gov/16449189/'),
        ('FASN','8022791;DOI:10.1073/pnas.91.14.6379','https://pmc.ncbi.nlm.nih.gov/articles/PMC44205/'),
        ('SCD','29849946;DOI:10.18632/oncotarget.25273','https://pubmed.ncbi.nlm.nih.gov/29849946/'),
        ('SQLE','18728668','https://pubmed.ncbi.nlm.nih.gov/18728668/'),
        ('SEC24A','23580231;DOI:10.7554/eLife.00444','https://pubmed.ncbi.nlm.nih.gov/23580231/')]:
        biology[gene]=(biology[gene][0],ident,url)
    fx=read('internal_gene_effects.csv');rows=[]
    for panel,genes in markers.items():
        c='R0-b0' if panel=='ECM' else 'R1-b0' if panel=='Secretory' else 'R2-b0'
        for g in genes:
            f=fx[(fx.cohort==c)&(fx.view=='Nuclear')&(fx.gene==g)];bi=biology.get(g,('Illustrative epithelial identity/state marker','NOT_VERIFIED','NOT_VERIFIED'))
            rows.append(dict(cohort=c,panel=panel,gene=g,standard_name=names.get(g,'NOT_VERIFIED'),function=bi[0],citation_id=bi[1],citation_url=bi[2],fixed_source=str(P['marker_script'].relative_to(REPO)) if panel!='Lipid_related' else str(P['fig3_script'].relative_to(REPO)),selection_provenance='archived fixed panel; original selection process NOT_DOCUMENTED; no claim of preregistration',date_evidence='dated 2026-10-25/29 source in immutable snapshot; not independent proof of selection timing',used_in_identity_prior=g in prior,used_in_full_feature_geometry=g not in prior,used_for_display_annotation=True,root_selection='no direct per-marker root selection found; supplied source roster retained',gene_disjoint='excluded entire target panel in separate refits; current endpoint matching uses frozen full-feature order',external_gene_selection='no reference-dependent panel selection found; original historical intent cannot be certified',nuclear_raw_effect=f.raw_effect.iloc[0] if len(f) else np.nan,nuclear_direction=f.direction.iloc[0] if len(f) else np.nan))
    pd.DataFrame(rows).to_csv(OUT/'02_marker_panel_provenance.csv',index=False)

def report():
    inv=read('01_trajectory_inventory.csv');summary=read('08_three_trajectory_summary.csv');scores=read('07_gse242330_programme_scores.csv');dyn=read('10_adjacent_stage_expression_effects.csv');q=read('03_internal_quartile_expression.csv');fx=read('internal_gene_effects.csv');base=read('14_baseline_method_comparison.csv')
    evidence='In one frozen Xenium breast section, MORPH-associated expression changes show coherent B-cell secretory reference matching but mixed stromal activation and epithelial pathology matching; this establishes scoped expression consistency, not experimentally observed lineage accuracy.'
    methods='''We analysed the accepted, frozen region-conditioned MORPH forest without changing states, roots, tree edges, marker definitions or orientation. R0 stromal, R1 B-cell and R2 malignant epithelial cohorts were defined by the original regional and identity constraints. A state was an observed-cell metacell with preserved exact membership, rather than an independent patient or a single nucleus. Structural pseudotime was the frozen source-hitting order; R2 construction retained its clinical-stage prior. We reused the original quartile assignments and weighted each state equally.

For each raw cell, counts from the 313-gene measured panel were divided by its total measured-panel count (floored at one) and multiplied by the median positive depth over the original raw-cell population. We applied the natural logarithm ln(1+x) before averaging across the exact raw members of each state. Whole-cell and nuclear count views were reconstructed separately. For gene g and quartile k, mu[g,k] was the arithmetic mean across states. The raw endpoint effect was mu[g,3]-mu[g,0]. The standardized effect was this difference divided by the population standard deviation (ddof=0) of the four quartile means. Zero spread yielded NA. We retained zeros, all assayed genes, and non-monotonic profiles. Continuous descriptive curves used 20 equal-width rank-pseudotime bins. Marker quartile means, medians, population standard deviations, state and raw-cell counts were archived. This evaluation scale differs from the within-identity gene z scores used in the accepted main-figure heatmap; the latter was not regenerated or reinterpreted as the external scoring scale.

For GSE219011 and GSE194123, we reused the verified sample labels and transformed expression tables. Repeated samples at the same subject and time were averaged. The endpoint contrast was computed within sources observed at both earliest and latest available times, divided gene-wise by the population standard deviation across all subject-stage profiles, and averaged across paired sources. Finite nonzero effects in both datasets defined the historical single-method evaluable denominator. Direction concordance was the number of equal nonzero signs divided by the evaluable genes; across-gene Spearman correlation compared gene effects, rather than cell times. Resampling two or three paired sources provides a discrete descriptive source-resampling interval, not a population confidence interval. The mean of symmetric sign flips is 50% by construction and is not an informative negative-control performance result. Existing actual sign-flip draws, leave-one-source-out results and expression-matched exploratory pseudo-sets were retained separately.

The GSE242330 calculation was replayed from the cached author read-count CSVs and the author cell-index/sample-tag workbook. We preserved the FACS-labelled order MBC, prePB, PB and PC. For each author experimental profile and stage, counts were pooled across retained cells; the denominator summed all assay features and all included cells. Each of the six fixed genes contributed one sixth of ln(1+10^6*pooled_gene_count/pooled_all_gene_count). No per-cell CPM, z score or background correction entered this score. TENT5C was mapped to the author alias FAM46C. Exact two-sided stage-order permutation tests enumerated all 24 permutations. We retained all single-gene and six leave-one-gene-out results. Experimental-profile identifiers did not establish distinct donor identities.

The stromal comparison retained TGF-beta versus control in WI-38 at days 1 and 20, with three libraries per arm from one cell line. The pathology analyses retained the original paired/unpaired study designs: GSE66301 comprised six workbook-defined pairs; GSE41227 comprised 11 unpaired epithelial specimens per group; GSE59246 comprised 45 DCIS and 56 invasive specimens with author PAM50 strata; GSE3893 retained nine matched tumours with one platform per tumour. These contrasts were not treated as observed cell lineages. We preserved all programme and subtype results, including negative effects. GSE195861 was not scored without barcode-level malignant annotation and independent state labels.

For exploratory reference similarity, we excluded all 14 evaluation genes, used variable shared genes and standardized each gene separately within target and reference. We then computed across-gene rank correlations between each frozen state and reference sample. Cross-platform similarity lacked a calibrated match/rejection threshold and was not used to define coverage-matched intervals. Native biological branch IDs were not present in the audited frozen node exports, so branch-specific validation was not run. Descriptive dynamic classes used a tolerance of 10% of the four-means range, with monotonic classes evaluated before intermediate maxima/minima. We used 200 within-quartile state resamples, seed 20261125, only to describe within-section sensitivity. Complete original competitive spatial-block enrichment tests were reused with their original 313-gene background and global q values; they were not labelled as new enrichment in unmatched states.

The previous R1 four-method benchmark was retained with the same 439 states, common nuclear evaluation expression, fixed native source orientations and common reference denominators. Its finite-or-zero method-effect rule yields denominators 231 and 265, distinct from the legacy single-method 227 and 260. CellRank-on-DPT and PAGA+DPT shared the same continuous ranking. No scores were extrapolated to unaudited R0/R2 comparator orders.
'''
    primary=summary[(summary.cohort=='R1-b0')];r0=summary[summary.cohort=='R0-b0'];r2=summary[(summary.cohort=='R2-b0')&summary.analysis.str.endswith('Lipid_4',na=False)]
    r1text=table(primary[['reference_id','analysis','n_concordant','n_evaluable','effect_spearman_rho']])
    scored=scores[['replicate','stage','n_cells','programme_score','adjacent_difference']]
    results=f'''The frozen cohort audit recovered {int(inv.iloc[0].n_states):,} stromal states, {int(inv.iloc[1].n_states):,} B-cell states and {int(inv.iloc[2].n_states):,} malignant epithelial states. Their exact raw-cell memberships were {int(inv.iloc[0].cohort_raw_cells):,}, {int(inv.iloc[1].cohort_raw_cells):,} and {int(inv.iloc[2].cohort_raw_cells):,}, respectively. All arose from a single targeted Xenium section with 167,780 raw cells and 99,224 retained core cells; cohort memberships need not partition the entire section. Reconstruction from the original count matrices reproduced both complete cached 16,985-by-313 state-expression matrices exactly. Endpoint differences agreed with their prior exports to floating-point rounding.

The original R1 marker direction results were reproduced: GSE219011 matched 6/6 genes with across-gene rho=0.314286, and GSE194123 matched 5/5 evaluable genes with rho=0.8. TENT5C was absent from the normalized GSE194123 reference-symbol index; it was not counted as a negative or as evidence of no biological expression. These comparisons involved two endpoint-paired donors (A and C) and three paired experiment identifiers, respectively. The historical full measured intersections yielded 152/227 and 165/260 matching signs. These are descriptive agreements between expression contrasts and do not measure trajectory ancestry accuracy.

{r1text}

In GSE242330, the fixed secretory score increased across all four author FACS stages in both experimental profiles. Profile 1 yielded PC-minus-MBC={scores.iloc[0].PC_minus_MBC:.6f}; profile 2 yielded {scores.iloc[4].PC_minus_MBC:.6f}. Each profile had Spearman rho=1, Kendall tau=1, and six positive pairwise stage contrasts. The exact two-sided permutation probability was 0.083333 for four ordered stages. Profile identities could not be certified as independent donors. The observed stage scores were:

{table(scored)}

R0 did not show uniformly consistent external activation matching: the four ECM markers matched 2/4 signs at both day-1 and day-20 WI-38 TGF-beta contrasts. This comparison contrasts a tumour-associated stromal order with stimulation of one lung fibroblast cell line and does not supply a breast CAF lineage reference. The secondary R2 stromal cohort retained the original 1/4 and 3/4 results; it was not substituted for the malignant epithelial cohort.

The malignant epithelial four-gene panel showed mixed pathology reference agreement:

{table(r2[['reference_id','analysis','n_concordant','n_evaluable','effect_spearman_rho','status']])}

The original GSE3893 1/4 result and rho=-1 were retained. GSE59246 subtype strata ranged from 0/4 (Basal and Her2) to 3/4 (LumB); these subgroup results were not selected to replace the overall 2/4. The GSE195861 expression files did not establish barcode-level malignancy annotation, so a malignant-state comparison and AUROC remained NOT_RUN.

Four-method comparison retained the original matched denominators and unfavourable MORPH results. For GSE219011, MORPH matched 152/231 signs versus 162/231 for shared DPT and 163/231 for Palantir. For GSE194123, MORPH matched 165/265 versus 170/265 for all three comparator labels. The marker sign fractions tied, but they did not establish superior broad expression recovery. These results provide no support for a general MORPH advantage in this endpoint matching task.
'''
    discussion='''The strongest external biological consistency evidence concerned the B-cell secretory programme. Its fixed markers showed matching endpoint directions in two in-vitro temporal references, and an independently labelled four-stage reference showed increasing pooled programme expression. These observations support the interpretation of the measured programme along the frozen tissue order. They do not correlate MORPH pseudotime directly with experimental time, establish plasma-cell ancestry, or establish superiority to alternative orderings.

The stromal and epithelial results constrain broader claims. WI-38 TGF-beta stimulation differs from breast tumour stromal heterogeneity in tissue, disease context and experimental perturbation. DCIS-versus-invasive bulk or microdissected specimen contrasts differ from single-cell metabolic state changes and are sensitive to subtype composition. The GSE59246 subtype results demonstrate heterogeneity but do not identify its causal contribution to each discordant gene. R2 additionally used clinical stage as an input prior, making a claim of independent stage recovery inappropriate. The four-gene lipid-related panel includes SEC24A, a cargo-trafficking component, and is not a complete metabolic pathway assay. Technical effects, restricted 313-gene measurement, and error in the inferred order remain plausible alternatives to biological context mismatch.

The current data do not demonstrate that weak reference matching is caused by missing intermediate states or that MORPH discovers additional validated branches. Exploratory similarities exclude the evaluation markers but lack an independently calibrated match threshold. The reference samples therefore cannot establish reliably uncovered tissue states. Native biological branch labels were absent from the audited exports; topological leaves or region–identity cohort suffixes cannot substitute for such labels. Non-monotonic expression profiles and existing pathway associations are candidate within-section dynamics, not proof of externally missing states or new biological discoveries. No coverage interval was selected to improve concordance.

All uncertainty must be interpreted at its actual sampling level. Thousands of observed cells or hundreds of states from a single section do not supply patient replication. Four-stage correlations have only four observations; two or three paired reference sources support discrete sensitivity summaries. Symmetric sign-flip means near 50% are mathematical baselines rather than evidence that the method separates specific negatives. Unresolved sample overlap, marker selection provenance and missing barcode-level malignant annotation further bound generalisation. Independent tissue replication, validated branch/state mapping and a broader, target-disjoint molecular assay would be required for stronger claims.
'''
    for n,t in [('MANUSCRIPT_METHODS_BIOLOGICAL_VALIDATION.md',methods),('MANUSCRIPT_RESULTS_BIOLOGICAL_VALIDATION.md',results),('MANUSCRIPT_DISCUSSION_BIOLOGICAL_VALIDATION.md',discussion)]: (OUT/n).write_text(t,encoding='utf-8')
    selected=fx[(fx.view=='Nuclear')&fx.is_marker][['cohort','gene','early','late','raw_effect','standardized_effect','spearman']]
    counts=dyn[dyn.view.eq('Nuclear')&dyn.is_marker].groupby(['cohort','classification']).size().reset_index(name='n_markers')
    sourcecode='`validation/external_biology/run_all.py` (export), `score_bulk.py` (score), `score_ecm.py`, `score_pathology.py`, `malignant_followup.py`, and `next_validation/scripts/external_transfer.py`. Exact SHA-256 values are in table 15. Frozen manuscript main.tex, text_revision_20261118.tex and original visual source scripts were inspected without changes.'
    report=f'''# MORPH 生物学一致性完整审计（2026-11-25）

{evidence}

## 执行范围与单位

{sourcecode}

{table(inv[['cohort','n_states','cohort_raw_cells','source_states','terminal_states','split_nodes']])}

每个 state 是同身份、局部分期与坐标约束下聚合的实际细胞状态，保留精确成员；不是独立患者、单个核或有实测时间的状态。分支拆分节点与末端数仅为图统计，不能作为生物分支数量。R2 原始标签 4,144 DCIS 与 4,154 invasive。原始 raw accession 未在冻结输入中独立确认，不能用外部 GEO accession 冒充。

## 原始数据到分数

原始 167780×313 counts，核内和 whole-cell 分别按 raw-cell 的测量面板深度缩放至正深度中位数，先 ln(1+x)，后按状态精确成员求均值；同一个 state 等权。S0–S3 使用冻结分组，没有按外部结果改方向。delta=mean(S3)-mean(S0)；standardized delta=delta/std([mean(S0),...,mean(S3)], ddof=0)，零方差为 NA。连续 Spearman 使用固定 rank pseudotime 对逐状态表达；跨基因 Spearman 则比较两套 gene effects。这两种 rho 不是同一指标。

复算两套完整状态表达矩阵最大误差为0；各原始 endpoint effect 最大误差约2.22e-16。四个旧 temporal-summary 结果（marker和全交集）逐指标检查见 historical_temporal_replay.csv。GSE242330 从原始 TAR+SampleTag 重放，八个得分与旧结果一致，见 gse242330_raw_replay_checks.csv。

## 三条轨迹所有原面板内部数值（Nuclear）

{table(selected)}

## 非单调动态的统一规则结果

{table(counts)}

全部313基因、双表达视图、四阶段均值/中位数/SD/分母、相邻差值和20箱连续曲线已输出。全部 marker 的200次状态重采样为单切片描述性敏感性，不能称总体CI；没有根据曲线外观挑选基因。

## 全部外部结果与公平比较

{results}

## 标志基因来源与非独立性

02表恢复 ECM、Secretory、Lipid_related 及原 Luminal/Basal/Cycling/Junction 面板。源代码日期与冻结快照支持其为既有固定面板，但原始筛选过程没有独立时间戳/预注册证明，因此不将其称为严格 prespecified。身份先验基因从建图特征剔除；其余面板基因可能进入全特征几何，不能将冻结树匹配当作 target-excluded refit。单独的 gene-disjoint 结果只在其自身重拟合定义下成立。

## R0/R2 弱一致性的诊断结论

可观察事实是 R0 tumour stroma 对 WI-38 刺激存在组织/场景差异；R2 pathology 比较有亚型异质性，且存在 stage prior。它们是适用范围限制，尚不能证明这些差异造成全部弱一致性。无独立匹配阈值，09表仅是评价基因排除后的探索性跨平台相似度，不能宣布参考缺中间状态。11、12表明确 NOT_RUN，原因是缺 native biological branch IDs 与独立 coverage interval。不能把这些缺口解释成 MORPH 捕捉更多状态的优势。

## 额外程序与统计边界

13表保留原冻结 spatial-block competitive enrichment 的全部正负结果，313个测量基因作背景与原 global q；没有伪称重新对未匹配状态做DE或证明新发现。GSE242330 四阶段 n=4，exact two-sided p=.083333；2个profile不是已证明独立供体。GSE219011/GSE194123 2/3个来源 resampling 的区间只能叫 paired-subject resampling descriptive interval。原 negative_control_score=50 的对称翻转均值没有辨别力；实际draw、LODO与matched pseudo-set保存在 retained_audits。

## 可写与不能写

- 主文可报告 B-cell 固定表达程序的描述性外部一致性和真实八阶段分数，限定2个profile、2/3个endpoint来源；相关结果不是时间排序准确率。
- 主文不能声称四方法外部比较MORPH领先；当前共同分母比较MORPH落后，须保留。
- R0混合、R2负/混合结果和全部亚型分析建议Supplementary透明呈现，图C/G对应；图B/D可作为解释性主文候选。
- 额外状态覆盖、额外生物分支、coverage-matched改善、新生物学发现尚无足够证据；图E/H为探索性或既有富集，不能上升为这些结论。
- GSE195861 malignant-state与AUROC缺barcode-level标签；GSE176078和GSE269194保留原NOT_RUN。原始数据accession、部分marker的论文级PMID/DOI核验仍存在缺口，02/04表逐项标记，不补写。

## 文件、命令与证据位置

本目录01–15表覆盖用户要求；所有数字定位到CSV的cohort/reference_id/analysis/gene键，不依赖不稳定行号。输入SHA256与实际脚本在15表，软件版本在runtime.json。

运行 `D:/anaconda3/python.exe outputs/biological_consistency_comprehensive_audit_20261125/run_audit.py` 后运行同目录 `figures_and_report.py`。原始大矩阵不包含在精简复现包，按15表路径取用。图A–H输出PDF/SVG/300dpiPNG，源数据与说明在figures/CAPTIONS.md。未直接修改任何manuscript或冻结结果。
'''
    (OUT/'BIOLOGICAL_CONSISTENCY_AUDIT.md').write_text(report,encoding='utf-8')
    (OUT/'SUPPLEMENTARY_BIOLOGICAL_VALIDATION.md').write_text('## Supplementary evidence\n\n'+table(selected)+'\n\n'+table(counts)+'\n\n'+discussion+'\n\n'+(F/'CAPTIONS.md').read_text(encoding='utf-8'),encoding='utf-8')
    (OUT/'TERMINOLOGY_AND_CLAIMS.md').write_text('Argument: '+evidence+'\n\nMORPH = accepted breast constructor; state = exact-member metacell; cohort = region–identity subset; structural pseudotime = frozen source-hitting order; gene effect = standardized endpoint expression difference; programme score = explicitly stated expression aggregation; concordance = gene direction agreement, never lineage accuracy.\n\nClaims: fixed secretory expression consistency SUPPORTED descriptively; general baseline superiority UNSUPPORTED; missing external intermediate states NOT_ESTABLISHED; native branch-specific biology NOT_RUN.\n\nParagraph map: Methods provenance/units → normalization/effects → references → stage score → exploratory diagnostics → comparators. Results inventory → R1 → GSE242330 → R0/R2 negatives → baseline. Discussion biological interpretation → competing causes → missing evidence → replication limits.\n',encoding='utf-8')
    supplementary=read('R2_supplemental_frozen_quartile_summary.csv')
    comparison=supplementary[(supplementary.programme=='Lipid_4')&(supplementary.analysis=='overall')]
    note='''\n\n## Distinguishing original pathology contrasts from pseudotime endpoint effects

The source audit established that the original R2 results compared the MORPH invasive and DCIS annotation groups, standardized by the spread over all R2 states. They did not compare S3 with S0. For example, SEC24A had an original stage-label delta of -0.030693, whereas its frozen-quartile delta was +0.040318. The original 1/4 GSE3893 result and all original four-dataset findings therefore remain stage-label comparisons. They must not be presented as validation of pseudotime endpoints.

We additionally compared the unchanged S3-minus-S0 effects against all existing reference analyses under the locked four-means standardization rule, without changing gene panels or orientation. The primary four-gene results were:

'''+table(comparison[['reference_id','n_concordant','n_evaluable','spearman','concordance_low','concordance_high']])+'''

The supplemental endpoint results did not rescue epithelial agreement. These are separate definitions and must be shown alongside, rather than replacing, the original pathology results. Intervals resample original reference source units only. No state-coverage interval was selected.

An exact temporal replay also required the original TSV expression inputs, not merely their Parquet counterpart. Recomputing mathematically equivalent endpoint effects from unrounded arrays or differently serialized reference tables changed GSE194123 full-gene rho by approximately 0.000244 through near-tied rank values; matching signs and 260-gene denominator were unchanged. Replaying the actual CSV/TSV scorer inputs restored rho=0.3733949592512632 to floating-point precision. The serialized-input replay is the historical reproduction result, and raw-array sensitivity is disclosed separately.
'''
    for name in ['BIOLOGICAL_CONSISTENCY_AUDIT.md','MANUSCRIPT_METHODS_BIOLOGICAL_VALIDATION.md','MANUSCRIPT_RESULTS_BIOLOGICAL_VALIDATION.md','SUPPLEMENTARY_BIOLOGICAL_VALIDATION.md']:
        p=OUT/name;p.write_text(p.read_text(encoding='utf-8')+note,encoding='utf-8')
    bnote='''\n\n## Exploratory matched-background and matched-method programme analyses

An additional rule-locked GSE242330 analysis used all author assay features to estimate cell detection and eight-stage mean expression. Each marker had 100 nearest background candidates in standardized detection/mean-expression space. We made 10,000 fixed-seed six-gene draws, rejected duplicates, and required each gene detection difference <=0.10 and mean within-panel across-stage correlation difference <=0.10. No further draws were made to improve results. Fifty-eight sets met the conditions; all attempts and rejection variables are archived. Their median PC-minus-MBC scores were 0.471096 and 1.223421, compared with the fixed panel's 3.680509 and 3.065978. No accepted set exceeded either observed endpoint, yielding a conservative plus-one empirical fraction of 1/59=0.016949 per profile. This exploratory reference-specific comparison has a small matched-set pool and dependent controls; it supports programme specificity under those matching rules, not trajectory accuracy or superiority of MORPH.

On the existing common 439-state roster, the same fixed six-gene nuclear score correlated with full-feature native ordering at rho=0.452535 for MORPH, 0.636590 for both shared-DPT labels, and 0.603558 for Palantir. These are newly calculated descriptive full-feature score associations, distinct from earlier gene-disjoint partial-rank results. All four quartile programme profiles were monotonically increasing under the common rule. MORPH did not lead this association metric. The full 43 original programme-score dynamics were retained for all three cohorts without changing the gene definitions.
'''
    for name in ['BIOLOGICAL_CONSISTENCY_AUDIT.md','MANUSCRIPT_METHODS_BIOLOGICAL_VALIDATION.md','MANUSCRIPT_RESULTS_BIOLOGICAL_VALIDATION.md','SUPPLEMENTARY_BIOLOGICAL_VALIDATION.md']:
        p=OUT/name;p.write_text(p.read_text(encoding='utf-8')+bnote,encoding='utf-8')
    alias=read('GSE194123_alias_corrected_summary.csv');across=read('GSE194123_alias_corrected_four_method_metrics.csv')
    anote='''\n\n## Corrected interpretation of the GSE194123 missing marker

Inspection of all nine raw GSE194123 sample tables identified FAM46C, Ensembl ENSG00000183508, the established alias of TENT5C. FAM46C was also present in the original normalized expression matrix. Thus the historical five-gene denominator resulted from an alias-mapping omission, not unmeasured or undetected TENT5C. The historical 5/5 result is retained explicitly as an audit reproduction, not recommended as the complete six-gene evaluation. The raw symbol/ID/RPKM audit and a rule-locked exact FAM46C-to-TENT5C sensitivity were archived.

With only this symbol mapping corrected and all targets, source labels, endpoints and score code unchanged, the original six-gene panel gave 6/6 direction matches and across-gene rho=0.485714 (rather than the historical five-gene rho=0.8). The legacy-style full intersection became 166/261 with rho=0.379477. This correction is a fixed gene-identity repair, not a new selected marker. Other possible assay aliases were not declared comprehensively resolved.

The same alias correction was applied to all four methods using the supplied common-denominator scorer and their unchanged 439-state effects:

'''+table(across[['panel','method','n_concordant','n_evaluable','effect_spearman_rho']])+'''

All methods matched six marker directions; broad agreement remained lower for MORPH (166/266) than for the three comparator labels (171/266). The mapping correction does not establish a method advantage. For prospective manuscript reporting, use the complete alias-resolved fixed panel, disclose the historical omission, and retain both original and corrected broad denominators with their definitions.
'''
    for name in ['BIOLOGICAL_CONSISTENCY_AUDIT.md','MANUSCRIPT_METHODS_BIOLOGICAL_VALIDATION.md','MANUSCRIPT_RESULTS_BIOLOGICAL_VALIDATION.md','SUPPLEMENTARY_BIOLOGICAL_VALIDATION.md']:
        p=OUT/name;text=p.read_text(encoding='utf-8')
        text=text.replace('TENT5C was absent from the normalized GSE194123 reference-symbol index; it was not counted as a negative or as evidence of no biological expression.','The historical normalized GSE194123 index lacked the official TENT5C symbol; subsequent raw-input inspection identified its unconverted alias FAM46C (see the corrected analysis below).')
        p.write_text(text+anote,encoding='utf-8')
    enote='''\n\n## Available R0/R2 archived comparator orders and their limitations

Further source tracing located real R0 and R2 native comparator orders in the existing benchmark's exploratory subdirectories. They contain 1,201 common evaluation states per cohort, covering 46.21% of the frozen R0 roster and 14.47% of R2. These are genuine saved numeric orders, not reconstructed images. Their original provenance audit verified state-ID/count/PCA crosswalks and supplied starts. We retained the old projected comparisons and extended the existing scorer to all completed R2 reference analyses, keeping the fixed four genes and standardized reference effects common across methods.

These analyses are exploratory projections because MORPH was fitted on the full frozen cohort whereas the archived baselines were fitted on the 1,201-state subset. Equality of the evaluation roster does not establish equality of fitting inputs. Full-cohort, strictly same-input R0/R2 comparison remains NOT_RUN under the instruction not to refit core trajectories. No method advantage is inferred from these projections; complete outputs, including every subtype and adverse result, are retained in table 14 and R0_R2_exploratory_programme_comparison.csv. The supplied native sources and hashes are in R0_R2_native_order_source_hashes.csv and the final manifest.
'''
    for name in ['BIOLOGICAL_CONSISTENCY_AUDIT.md','MANUSCRIPT_METHODS_BIOLOGICAL_VALIDATION.md','MANUSCRIPT_RESULTS_BIOLOGICAL_VALIDATION.md','SUPPLEMENTARY_BIOLOGICAL_VALIDATION.md']:
        p=OUT/name;p.write_text(p.read_text(encoding='utf-8')+enote,encoding='utf-8')
    tech=read('technical_covariate_sensitivity.csv')
    tnote='''\n\n## Technical sensitivity and distinct correlation definitions

We additionally evaluated the unchanged frozen nuclear order against the same fixed-panel score after controlling ranked non-target nuclear depth, nucleus area, state mass and tissue x/y. Raw-cell area was joined by the verified author cell ID; exact state membership defined mean log depth/area. Rank residuals were obtained by ordinary least squares with an intercept. No core trajectory was refitted, and no independent-state p value was assigned. The coefficients were:

'''+table(tech[['cohort','n_states','rho_unadjusted','rho_partial_frozen_order']])+'''

These descriptive associations persisted under the specified technical covariates, but they do not identify a causal programme or prove that technical/ordering effects are absent. Original cycling/stress programme associations were also archived without selecting favourable covariates; gene overlap limits their independence. A single section provides no tissue/batch replication.

The earlier gene-disjoint partial coefficients (WholeCell fitting view 0.443714 on 438 states and Nuclear fitting view 0.566514 on 412 states) use actual separate target-excluded refits and their original nuclear response definition. The current frozen-order coefficients use a different score definition and the full cohorts. The common four-method refit analysis additionally has its own 429/384-state denominators. These results are not interchangeable. SCORE_INTERPRETATION_LEDGER.csv distinguishes these coefficients from across-gene GEO correlations (n=6 or n=5) and reference-only four-stage correlations (n=4).

Reference expression scales were preserved: GSE219011 used author DESeq2 VST values; GSE194123 used ln(1+author RPKM). GSE110021 used author voom values averaged across four lanes per library. GSE66301 used the workbook's submitted normalized RNA-seq expression values without imposing an undocumented extra logarithm; the workbook does not establish a precise physical unit beyond that description. GSE41227 used the dChip-processed GPL1352 values, with unambiguous probes collapsed by median; GSE59246 used author RMA-background-corrected, log2-transformed, quantile-normalized GPL13607 values. GSE3893 used RMAExpress processed values under the established one-platform-per-tumour policy. No absolute expression equality across platforms was assumed.

MBC denotes memory B cell, prePB pre-plasmablast, PB plasmablast and PC plasma cell. Stage labels came from the authors' FACS populations, not from the evaluated secretory panel. The external four-stage analysis does not assign measured dates to the tissue states.
'''
    for name in ['BIOLOGICAL_CONSISTENCY_AUDIT.md','MANUSCRIPT_METHODS_BIOLOGICAL_VALIDATION.md','MANUSCRIPT_RESULTS_BIOLOGICAL_VALIDATION.md','SUPPLEMENTARY_BIOLOGICAL_VALIDATION.md']:
        p=OUT/name;p.write_text(p.read_text(encoding='utf-8')+tnote,encoding='utf-8')
    # Consolidated manuscript fragments: keep the full chronological evidence
    # audit above, but do not make readers resolve repeated interim wording.
    finalmethods=methods+'''

### Marker provenance, identity mapping and expression units

We retained the archived ECM (PCOLCE, FBLN1, MMP2, MMP1), B-cell secretory (MZB1, PRDM1, TNFRSF17, DERL3, SLAMF7, TENT5C), and epithelial lipid-related (FASN, SCD, SQLE, SEC24A) panels. Their original selection history could not be independently preregistered; they are described as fixed archival panels. Full-feature tissue ordering can include target genes outside the excluded identity priors. Consequently these endpoint comparisons are not target-gene-excluded refits. The complete original epithelial identity/state panels and 43-programme catalogue were preserved, including exclusions and identity-prior overlaps.

GSE219011 expression was author DESeq2 VST, and GSE194123 expression was ln(1+author RPKM). A raw-file audit showed that the historical GSE194123 symbol filter omitted TENT5C because it retained the author alias FAM46C (ENSG00000183508). We preserved the historical output and performed a separately labelled exact alias correction using the unchanged scoring function, endpoints and gene set. We applied the same correction to all comparator methods. Broader historical and corrected intersections are reported separately. GSE110021 used author voom expression averaged across four lanes per library. GSE66301 used the author's normalized RNA-seq worksheet without an undocumented additional transform; its precise physical unit beyond that description was unresolved. GSE41227 used dChip-processed array values; GSE59246 used author background correction, log2 transformation and quantile normalization. GSE3893 used RMAExpress values. Unambiguous array probes were collapsed to gene symbols by median.

### Exploratory sensitivity analyses

The GSE242330 background analysis was locked before scoring the control draws. Each target gene had 100 nearest candidates in standardized mean eight-stage logCPM and cell-detection space. Ten thousand fixed-seed six-gene draws were made, rejecting duplicate genes and requiring each matched detection difference <=0.10 and the mean within-set across-stage correlation difference <=0.10. All attempted and rejected draws were retained. The plus-one empirical endpoint exceedance fraction used only accepted sets and was treated as exploratory. This was not a test of MORPH ordering against true time. MBC, prePB, PB and PC denote memory B cells, pre-plasmablasts, plasmablasts and plasma cells, respectively; these labels came from the authors' FACS populations.

For technical sensitivity, programme genes were z-scored across the fixed cohort states and equally averaged. We ranked this response and the unchanged pseudotime and residualized each on an intercept, ranked mean ln(1+non-target nuclear depth), mean ln(1+nucleus area), ln(1+state raw-cell mass), and representative tissue x/y. Pearson correlation of the two rank-residual vectors defined partial Spearman. Exact-member aggregation and verified author cell IDs defined the depth/area covariates. These coefficients were descriptive, without iid state p values, and were not labelled as gene-disjoint refits. Previously completed gene-disjoint results were retained with their distinct response, fitting view and effective state denominator.

Real archived R0/R2 baseline orders covered 1,201 evaluation states each. MORPH had been fitted on the full frozen cohort and the baselines on the subset, so these comparisons were labelled exploratory projections, despite common evaluation expression and states. No full-cohort same-input R0/R2 refit was performed. The existing comparator scorer and all available negative/subtype analyses were reused without selecting favourable intervals or datasets.
'''
    comparison=read('R2_supplemental_frozen_quartile_summary.csv').query("programme=='Lipid_4' and analysis=='overall'")
    original=r2[r2.analysis.eq('overall::Lipid_4')]
    rr=original[['reference_id','n_concordant','n_evaluable','effect_spearman_rho']].rename(columns={'n_concordant':'original_label_k','n_evaluable':'original_label_n','effect_spearman_rho':'original_label_rho'}).merge(comparison[['reference_id','n_concordant','n_evaluable','spearman']],on='reference_id').rename(columns={'n_concordant':'frozen_quartile_k','n_evaluable':'frozen_quartile_n','spearman':'frozen_quartile_rho'})
    finalresults=f'''### Frozen tissue cohorts and reconstruction fidelity

The accepted forest contained 2,599 R0 stromal states (18,489 observed cells), 439 R1 B-cell states (1,637 cells), and 8,298 R2 malignant epithelial states (51,471 cells). These were exact-member metacells from one breast section, not independent specimens. The full source had 167,780 raw cells, with 99,224 retained core cells. Reconstruction from raw counts reproduced both complete cached 16,985-by-313 state-expression matrices exactly. Frozen quartiles and orientation were retained. R2 included 4,144 states annotated as DCIS and 4,154 as invasive/proliferating invasive, with clinical stage already a construction prior.

### B-cell secretory expression showed bounded external consistency

The fixed six-gene secretory panel showed 6/6 matching directions against GSE219011, with across-gene rho=0.314286. Against GSE194123, correcting the documented FAM46C-to-TENT5C mapping omission yielded 6/6 matching directions and rho=0.485714. The historical five-gene result (5/5, rho=0.8) was reproduced and retained as an audit record. It was not interpreted as the complete panel result. GSE219011 had two endpoint-paired donors, A and C; GSE194123 had three paired experiment identifiers. The historical whole measured intersections gave 152/227 and 165/260 matching directions; the alias-corrected legacy-style GSE194123 intersection gave 166/261. The number of paired reference sources, rather than the number of tissue states, constrained uncertainty.

The GSE242330 reference programme score increased at all four author FACS stages in both experimental profiles. All eight values and stage cell counts were:

{table(scored)}

PC-minus-MBC was +3.680509 and +3.065978, respectively. Each four-stage profile gave Spearman rho=1, Kendall tau=1 and six positive pairwise stage differences. The exact two-sided stage-permutation probability was 2/24=0.083333. The two profile identifiers did not establish two independent donors. Single-gene and all six leave-one-gene-out sensitivities were retained. Of 10,000 fixed-seed background-set attempts, 58 met the locked matching criteria; their median endpoint changes were 0.471096 and 1.223421, and none exceeded the fixed panel. The exploratory plus-one exceedance fraction was 1/59 in both profiles. These reference-only results concern the expression programme and do not correlate tissue pseudotime with measured time.

### Stromal and epithelial comparisons retained negative evidence

R0 ECM directions matched 2/4 genes in both day-1 and day-20 WI-38 TGF-beta contrasts. The two contrasts did not necessarily match the same genes. The separate R2 stromal cohort retained its original 1/4 and 3/4 results. This secondary stromal cohort was not substituted for the malignant epithelial cohort.

The original malignant epithelial validation contrasted invasive versus DCIS annotation groups within MORPH; it did not use pseudotime endpoints. Supplemental fixed S3-minus-S0 matching produced the following distinct results:

{table(rr)}

For SEC24A, the original label-group effect was -0.030693, whereas the frozen S3-minus-S0 effect was +0.040318. The supplemental definition did not rescue pathology agreement. The original GSE3893 1/4, rho=-1 result was retained. GSE59246 subtype results ranged from 0/4 to 3/4 under the original definition; no subgroup replaced the overall result. GSE195861 malignant-state scoring and AUROC remained NOT_RUN because no verified barcode-level malignant/state annotation was available in the audited inputs.

### Technical sensitivity and comparative limits

On unchanged nuclear ordering, the fixed-panel score associations and covariate-adjusted sensitivities were:

{table(tech[['cohort','n_states','rho_unadjusted','rho_partial_frozen_order']])}

These within-section associations persisted under the specified controls, but they were not target-excluded refits or evidence against all technical confounding. Complete marker and original 43-programme curves, non-monotonic classifications and cycling/stress associations were retained. Exploratory disjoint-gene reference similarities did not establish independently calibrated state matches. Native biological branch labels were absent from the accepted exports. Branch-specific and coverage-matched validation therefore remained NOT_RUN; no additional externally missing state or biological branch was established.

The strict existing R1 comparison used the same 439 evaluation states. For GSE219011, MORPH matched 152/231 broad gene directions, shared DPT 162/231 and Palantir 163/231. For GSE194123, the historical values were 165/265 versus 170/265; the shared alias correction gave 166/266 versus 171/266. The fixed six-gene score associated with full-feature ordering at rho=0.452535 for MORPH, 0.636590 for both shared-DPT labels and 0.603558 for Palantir. MORPH did not lead these measures. R0/R2 archived 1,201-state projections covered 46.21%/14.47% of full cohorts and retained different fitting rosters, so they were exploratory rather than strict same-input method comparisons.
'''
    source_note='''The original same-study breast source was traced through the verified cell/molecule manifests to [XeniumPreprintBreastCancerData, Zenodo record 10076046](https://zenodo.org/records/10076046), specifically xe1 / Xenium breast replicate 1 (source preprint DOI 10.1101/2022.10.06.510405). The cached xe1 cell-file MD5 matches the public record. Only this section was analysed here; the record's other modalities/section were not counted as new replicates. The unresolved accession of the separate local archive alias GSE must not be transferred to this identified Xenium source.\n\n'''
    finalmethods=source_note+finalmethods+'\nThe GSE242330 stage pseudobulk implicitly weights cells by their assayed library contribution; the six genes, rather than individual cells, have equal score weights. This differs from equally weighting the Xenium state units.\n'
    audit=OUT/'BIOLOGICAL_CONSISTENCY_AUDIT.md';audit_text=audit.read_text(encoding='utf-8').replace('原始 raw accession 未在冻结输入中独立确认，不能用外部 GEO accession 冒充。','原始 Xenium xe1 来源已由同研究细胞/分子 manifest 追踪到 Zenodo record 10076046；不虚构 GEO ID。另一个本地 GSE alias 的来源未解问题须与此区分。')
    audit.write_text(audit_text+'\n\n## Original breast source and stage-similarity audit\n\n'+source_note+'Stage-wise diagnostic matrices additionally use 99 variable disjoint genes for GSE110021 and 292/288/286/287 for GSE66301/GSE41227/GSE59246/GSE3893-GPL570. High shared-gene availability in these pathology references does not establish matched malignant cell states. Bulk stage labels and uncalibrated similarities cannot prove absence of intermediate states.\n',encoding='utf-8')
    (OUT/'MANUSCRIPT_METHODS_BIOLOGICAL_VALIDATION.md').write_text(finalmethods,encoding='utf-8')
    (OUT/'MANUSCRIPT_RESULTS_BIOLOGICAL_VALIDATION.md').write_text(finalresults,encoding='utf-8')
    gd=read('GENE_DISJOINT_BCELL_EXTERNAL_CONCORDANCE.csv').query("panel=='Secretory'")
    gdnote='''\n\n### External matching of existing six-gene-excluded refits

The already completed four-method gene-excluded orders were also scored against the same references, without fitting another forest. Feature flags and protocol hashes confirmed removal of all six secretory markers from fitting. The common finite rosters were 429/439 for WholeCell fitting and 384/439 for Nuclear fitting. Both were evaluated on the same frozen nuclear expression definition. All methods matched 6/6 marker directions in both references, including the TENT5C alias correction. Across-gene effect-rank correlations were:

'''+table(gd[['reference_id','fitting_view','method','n_concordant','n_evaluable','effect_spearman_rho']])+'''

MORPH had the more positive six-gene effect correlation in GSE219011 in both fitting views, whereas shared DPT was higher in GSE194123. These are six-gene comparisons with only two/three endpoint-paired reference sources, and all methods tied on marker directions. They support retained target-excluded programme consistency, rather than universal method superiority or lineage accuracy. The full measured-gene comparisons, coverage and original forest hashes are retained without selecting a favourable view. Only the fixed six markers were excluded; the broad measured-gene panel is not an entirely held-out evaluation panel.
'''
    for name in ['BIOLOGICAL_CONSISTENCY_AUDIT.md','MANUSCRIPT_RESULTS_BIOLOGICAL_VALIDATION.md','SUPPLEMENTARY_BIOLOGICAL_VALIDATION.md']:
        p=OUT/name;p.write_text(p.read_text(encoding='utf-8')+gdnote,encoding='utf-8')
    p=OUT/'MANUSCRIPT_METHODS_BIOLOGICAL_VALIDATION.md';p.write_text(p.read_text(encoding='utf-8')+'\nThe additional target-excluded external matching reused previously completed real four-method refits, verified all six feature exclusions and preserved their native orientations and common finite state mappings. We reused the supplied state-effect calculator and common-denominator reference scorer, including finite zero method effects and the same alias correction. No additional core fitting was performed. Nuclear expression was the common evaluation view for both fitting views; per-view coverage and complete forest hashes accompany the results.\n',encoding='utf-8')

def gene_disjoint_figure():
    d=read('GENE_DISJOINT_BCELL_EXTERNAL_CONCORDANCE.csv').query("panel=='Secretory'")
    d=d.assign(row=d.reference_id+' / '+d.fitting_view)
    a=d.pivot(index='row',columns='method',values='effect_spearman_rho').reindex(columns=['MORPH','CellRank-on-DPT','PAGA+DPT','Palantir'])
    fig,ax=plt.subplots(figsize=(8.5,3.5),layout='constrained');im=ax.imshow(a,cmap='RdBu_r',vmin=-1,vmax=1,aspect='auto');ax.set_xticks(range(4),a.columns,rotation=15,ha='right');ax.set_yticks(range(len(a)),a.index);ax.set_title('Existing six-gene-excluded refits: external effect ranking')
    for i in range(len(a)):
        for j in range(4):ax.text(j,i,f'{a.iloc[i,j]:.3f}',ha='center',va='center',color='white' if abs(a.iloc[i,j])>.6 else 'black')
    fig.colorbar(im,ax=ax,label='Across-gene Spearman (n=6)')
    caption='Existing target-excluded refits; no new core fitting. All four methods use identical common evaluation states per fitting view (429 WholeCell-fit; 384 Nuclear-fit of 439 offered) and the same nuclear evaluation expression, fixed six genes, original native direction and corrected GSE194123 alias. Marker signs are 6/6 for every cell of the matrix. Correlations are across six gene effects, not pseudotime versus measured time. Two/three paired reference sources constrain interpretation; complete broad-gene results are retained.'
    save(fig,'K_existing_gene_disjoint_external_matching',caption,['GENE_DISJOINT_BCELL_EXTERNAL_CONCORDANCE.csv','GENE_DISJOINT_SOURCE_FOREST_HASHES.csv'])
    p=F/'CAPTIONS.md';text=p.read_text(encoding='utf-8');text=text.split('## K_existing_gene_disjoint_external_matching')[0];p.write_text(text+'\n'+CAP[-1],encoding='utf-8')

def validate():
    expected=['01_trajectory_inventory.csv','02_marker_panel_provenance.csv','03_internal_quartile_expression.csv','04_external_reference_metadata.csv','05_gene_level_direction_concordance.csv','06_gse242330_stage_gene_expression.csv','07_gse242330_programme_scores.csv','08_three_trajectory_summary.csv','09_reference_state_coverage.csv','10_adjacent_stage_expression_effects.csv','11_branch_specific_validation.csv','12_coverage_matched_comparison.csv','13_additional_programme_enrichment.csv','14_baseline_method_comparison.csv','15_experiment_reproducibility_manifest.csv']
    checks={n:(OUT/n).is_file() and len(read(n))>0 for n in expected}
    for n in ['raw_reconstruction_checks.csv','historical_temporal_replay.csv','gse242330_raw_replay_checks.csv']:checks[n]=bool(read(n).pass_check.all())
    checks['eight_stage_scores']=len(read('07_gse242330_programme_scores.csv'))==8
    checks['all_panel_genes']=read('06_gse242330_stage_gene_expression.csv').groupby(['replicate','stage']).size().eq(6).all().item()
    checks['original_R0_R2_scorer_replay']=bool(read('original_R0_R2_scoring_replay_checks.csv').passed.all())
    gd=read('GENE_DISJOINT_BCELL_EXTERNAL_CONCORDANCE.csv').query("panel=='Secretory'")
    checks['existing_gene_excluded_reference_matching']=len(gd)==16 and gd.n_evaluable.eq(6).all().item() and gd.n_concordant.eq(6).all().item()
    checks['gene_disjoint_figure']=all((F/f'K_existing_gene_disjoint_external_matching.{ext}').exists() for ext in ['pdf','svg','png'])
    checks['eight_figures_three_formats']=all((F/f'{name}.{ext}').exists() for name in ['A_frozen_trajectory_structure','B_all_fixed_markers','C_all_external_effects','D_GSE242330_actual_stage_scores','E_exploratory_reference_similarity','F_complete_marker_dynamics','G_full_comparisons_and_matched_blocker','H_existing_spatial_block_enrichment'] for ext in ['pdf','svg','png'])
    (OUT/'QA.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
    assert all(checks.values()),checks
    manifest=read('15_experiment_reproducibility_manifest.csv')
    for p in OUT.glob('*.py'):
        record=dict(path=str(p.relative_to(REPO)),role='executed audit/report implementation',bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest());manifest=pd.concat([manifest[manifest.path!=record['path']],pd.DataFrame([record])],ignore_index=True)
    manifest.to_csv(OUT/'15_experiment_reproducibility_manifest.csv',index=False)
    with zipfile.ZipFile(OUT/'MORPH_Biological_Consistency_Audit.zip','w',zipfile.ZIP_DEFLATED) as z:
        for p in OUT.rglob('*'):
            if p.is_file() and p.suffix not in ['.zip','.pyc'] and '__pycache__' not in p.parts:z.write(p,p.relative_to(OUT))
    print('QA passed; reports, eight figure sets and reproducibility ZIP created',flush=True)

if __name__=='__main__':
    provenance();figures();gene_disjoint_figure();report();validate()
