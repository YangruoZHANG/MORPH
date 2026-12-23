"""Locked author-label, patient-unit evaluation; no inferred external time or malignancy."""
from common import *
from sklearn.metrics import roc_auc_score,average_precision_score
from itertools import combinations
def main():
 D=O/'external_statistical_inputs';meta=read(D/'atlas_evaluation_metadata.csv.gz',index_col=0,low_memory=False);corrected=D/'atlas_evaluation_expression_alias_corrected.npz';data=np.load(corrected if corrected.exists() else D/'atlas_evaluation_expression.npz',allow_pickle=True);assert meta.index.tolist()==data['barcodes'].tolist();x=data['expression'].astype(float);genes=list(data['genes']);features=read(D/'atlas_original_features.tsv',sep='\t',header=None)[0].astype(str)
 if corrected.exists():
  from repair_atlas_aliases import canonical
  features=canonical(features)
 else:features=features.replace({'FAM46C':'TENT5C'})
 present=set(features);cat=read(P['catalog']);panels={'fixed_ECM_four':['PCOLCE','FBLN1','MMP2','MMP1'],**dict(zip(cat.program,cat.measured_genes.str.split(';')))};coverage=[]
 for name,gs in panels.items():coverage.append(dict(programme=name,n_defined=len(gs),n_present=len(set(gs)&present),missing_genes=';'.join(g for g in gs if g not in present),status='RUN' if set(gs)<=present else 'NOT_RUN: incomplete original measured template'))
 save(coverage,'external_programme_gene_coverage.csv');assert set(panels['fixed_ECM_four'])<=present
 caf=meta.celltype_major.eq('CAFs').to_numpy();cm=meta.loc[caf].copy();cx=x[caf];pos=cm.celltype_subset.isin(['CAFs myCAF like s4','CAFs myCAF like s5']).to_numpy();neg=cm.celltype_subset.isin(['CAFs MSC iCAF-like s1','CAFs MSC iCAF-like s2']).to_numpy();binary=pos|neg;assert (cm.celltype_subset.isin(['CAFs Transitioning s3'])|binary).all();y=pos.astype(int);patient=cm['orig.ident'].to_numpy();patients=sorted(cm['orig.ident'].unique());cell_scores=[];patient_metrics=[];patient_effects=[];stage_means=[];statuses=[]
 # All author states, including transitioning s3, retained in per-patient means.
 for (pat,state),ii in cm.groupby(['orig.ident','celltype_subset']).indices.items():
  for j,g in enumerate(genes):stage_means.append(dict(patient=pat,author_state=state,gene=g,n_cells=len(ii),mean_log_normalized=cx[ii,j].mean() if g in present else np.nan,detection_fraction=float((cx[ii,j]>0).mean()) if g in present else np.nan,assayed=g in present))
 for pat in patients:
  test=(patient==pat)&binary;train=(patient!=pat)&binary;npos=int((test&pos).sum());nneg=int((test&neg).sum());eligible=npos>=20 and nneg>=20
  statuses.append(dict(patient=pat,clinical_subtype=cm.loc[cm['orig.ident'].eq(pat),'subtype'].iloc[0],n_myCAF=npos,n_MSC_iCAF=nneg,n_transition=int(((patient==pat)&~binary).sum()),evaluable=eligible,reason='>=20 cells in both classes' if eligible else 'insufficient cells in one/both fixed classes'))
  mu=cx[train].mean(0);sd=np.maximum(cx[train].std(0),1e-12);z=(cx[test]-mu)/sd;truth=y[test]
  for name,gs in panels.items():
   if not set(gs)<=present:continue
   score=z[:,[genes.index(g) for g in gs]].mean(1)
   auc=roc_auc_score(truth,score) if eligible else np.nan;ap=average_precision_score(truth,score) if eligible else np.nan
   patient_metrics.append(dict(patient=pat,clinical_subtype=statuses[-1]['clinical_subtype'],programme=name,n_myCAF=npos,n_MSC_iCAF=nneg,positive_prevalence=npos/max(npos+nneg,1),AUROC=auc,AUPRC=ap,status='RUN' if eligible else 'INSUFFICIENT_CLASS_CELLS',training_patients=len(patients)-1,labels='author myCAF s4/s5 vs MSC/iCAF s1/s2; unordered expression-derived annotations',score='fixed equal gene weights; train-patient mean/SD; high-score=myCAF; never inverted',independent_lineage_ground_truth=False))
   if name=='fixed_ECM_four':
    for bc,tr,sc in zip(cm.index[test],truth,score):cell_scores.append(dict(barcode=bc,patient=pat,label=int(tr),score=sc,eligible_patient=eligible))
  if eligible:
   a=cx[(patient==pat)&pos].mean(0);b=cx[(patient==pat)&neg].mean(0)
   for g in panels['fixed_ECM_four']:
    j=genes.index(g);patient_effects.append(dict(patient=pat,clinical_subtype=statuses[-1]['clinical_subtype'],gene=g,myCAF_mean=a[j],MSC_iCAF_mean=b[j],effect=a[j]-b[j],n_myCAF=npos,n_MSC_iCAF=nneg))
 save(statuses,'external_CAF_patient_eligibility.csv');save(patient_metrics,'external_CAF_patient_metrics.csv');save(patient_effects,'external_CAF_patient_gene_effects.csv');save(cell_scores,'external_CAF_heldout_cell_scores.csv');save(stage_means,'external_CAF_all_author_state_gene_means.csv')
 metrics=pd.DataFrame(patient_metrics);summary=[];rng=np.random.default_rng(SEED)
 for name,sub in metrics.groupby('programme',sort=False):
  valid=sub[sub.status.eq('RUN')];values=valid[['AUROC','AUPRC']].to_numpy();boots=values[rng.integers(len(values),size=(1000,len(values)))].mean(1) if len(values) else np.empty((0,2))
  summary.append(dict(reference='GSE176078',cohort='R0-b0',analysis='author_CAF_unordered_functional_state_recognition',programme=name,status='RUN' if len(valid) else 'NOT_RUN',n_patients_total=len(patients),n_patients_evaluable=len(valid),n_evaluation_cells=int((valid.n_myCAF+valid.n_MSC_iCAF).sum()),macro_AUROC=valid.AUROC.mean(),AUROC_low=np.quantile(boots[:,0],.025) if len(boots) else np.nan,AUROC_high=np.quantile(boots[:,0],.975) if len(boots) else np.nan,macro_AUPRC=valid.AUPRC.mean(),AUPRC_low=np.quantile(boots[:,1],.025) if len(boots) else np.nan,AUPRC_high=np.quantile(boots[:,1],.975) if len(boots) else np.nan,mean_positive_prevalence=valid.positive_prevalence.mean(),bootstrap_unit='patient;1000 draws',interpretation='recognition of author cross-sectional functional labels; not temporal/lineage accuracy; secondary programmes not selected for performance'))
 effects=pd.DataFrame(patient_effects).pivot(index='patient',columns='gene',values='effect').loc[:,panels['fixed_ECM_four']];frozen=read(A/'internal_gene_effects.csv');fm=frozen[frozen.cohort.eq('R0-b0')&frozen.view.eq('Nuclear')].set_index('gene');morph=fm.loc[effects.columns,'raw_effect'].to_numpy();ref=effects.mean(0).to_numpy();boots=effects.to_numpy()[np.random.default_rng(SEED).integers(len(effects),size=(1000,len(effects)))].mean(1);direction=(np.sign(ref)==np.sign(morph))&(ref!=0)&(morph!=0);rhos=np.array([spearmanr(morph,b).statistic for b in boots]);con=(np.sign(boots)==np.sign(morph)).mean(1);detail=[]
 for j,g in enumerate(effects.columns):detail.append(dict(gene=g,n_paired_patients=len(effects),morph_frozen_S3_minus_S0=morph[j],reference_unordered_myCAF_minus_MSC_iCAF=ref[j],reference_low=np.quantile(boots[:,j],.025),reference_high=np.quantile(boots[:,j],.975),direction_concordant=bool(direction[j]),direction_is_temporal=False))
 save(detail,'external_CAF_four_gene_contrast.csv')
 summary.append(dict(reference='GSE176078',cohort='R0-b0',analysis='unordered_myCAF_vs_MSC_iCAF_vs_frozen_endpoint',programme='fixed_ECM_four',status='RUN',n_patients_evaluable=len(effects),n_genes=4,n_concordant=int(direction.sum()),direction_fraction=float(direction.mean()),direction_low=np.quantile(con,.025),direction_high=np.quantile(con,.975),across_gene_spearman=spearmanr(morph,ref).statistic,spearman_low=np.quantile(rhos,.025),spearman_high=np.quantile(rhos,.975),bootstrap_unit='paired reference patient, not genes or Xenium states',interpretation='functional contrast agreement, NOT same estimand as WI-38 stimulus/time; no lineage accuracy or reference-selection improvement claim'))
 # R2: actual author cancer labels, never Normal Epithelial. Keep all subtype/state means.
 cancer=meta.celltype_major.eq('Cancer Epithelial').to_numpy();rm=meta.loc[cancer];rx=x[cancer];r2genes=['FASN','SCD','SQLE','SEC24A'];assert set(r2genes)<=present
 r2=[]
 for (pat,clinical,state),ii in rm.groupby(['orig.ident','subtype','celltype_subset']).indices.items():
  for g in r2genes:
   j=genes.index(g);r2.append(dict(patient=pat,clinical_subtype=clinical,author_cancer_state=state,gene=g,n_cells=len(ii),mean_log_normalized=float(rx[ii,j].mean()),detection_fraction=float((rx[ii,j]>0).mean()),label_source='author Cancer Epithelial; normal epithelial excluded',temporal_order=False))
 save(r2,'external_R2_all_patient_state_gene_means.csv')
 pm=np.stack([rx[rm['orig.ident'].eq(pat)].mean(0) for pat in sorted(rm['orig.ident'].unique())]);gene_summary=[]
 for j,g in enumerate(r2genes):
  ii=genes.index(g);gene_summary.append(dict(gene=g,n_patients=len(pm),equal_patient_mean=float(pm[:,ii].mean()),sd_across_patients=float(pm[:,ii].std()),source='author Cancer Epithelial, unordered all subtypes'))
 save(gene_summary,'external_R2_patient_gene_summary.csv');pair_rows=[]
 targetmeta=read(B/'data/target_states.parquet');target=targetmeta[targetmeta.cohort.eq('R2-b0')&targetmeta.count_view.eq('Nuclear')];local=np.load(B/'data/state_expression_Nuclear.npz',allow_pickle=True)['expression'][target.state_id]
 rng=np.random.default_rng(SEED)
 for g1,g2 in combinations(r2genes,2):
  i,j=genes.index(g1),genes.index(g2);rr=spearmanr(pm[:,i],pm[:,j]).statistic;draw=[]
  for _ in range(1000):
   kk=rng.integers(len(pm),size=len(pm));draw.append(spearmanr(pm[kk,i],pm[kk,j]).statistic)
  pair_rows.append(dict(gene1=g1,gene2=g2,n_external_patients=len(pm),external_patient_spearman=rr,patient_boot_low=np.quantile(draw,.025),patient_boot_high=np.quantile(draw,.975),morph_state_spearman=spearmanr(local[:,i],local[:,j]).statistic,morph_n_states=len(local),scope='exploratory coexpression; no metabolic state truth; normalization dependence retained; not across-time effect agreement'))
 save(pair_rows,'external_R2_gene_pair_coexpression.csv')
 # All43 programme means using fixed reference-all-cancer-cell z to describe author state profiles, not classification.
 mu=rx.mean(0);sd=np.maximum(rx.std(0),1e-12);rz=(rx-mu)/sd;programrows=[]
 r2_panels={**dict(zip(cat.program,cat.measured_genes.str.split(';'))),'fixed_lipid_four':r2genes,'fixed_lipid_three':['FASN','SCD','SQLE']}
 for (pat,clinical,state),ii in rm.groupby(['orig.ident','subtype','celltype_subset']).indices.items():
  for prog,gs in r2_panels.items():
   if not set(gs)<=present:continue
   programrows.append(dict(patient=pat,clinical_subtype=clinical,author_cancer_state=state,programme=prog,n_cells=len(ii),score=float(rz[ii][:,[genes.index(g) for g in gs]].mean()),scope='unordered author cancer states; no AUROC or temporal orientation'))
 save(programrows,'external_R2_all_programme_patient_state_scores.csv')
 summary.append(dict(reference='GSE176078',cohort='R2-b0',analysis='author_cancer_epithelial_expression_patterns',programme='FASN_SCD_SQLE_SEC24A',status='RUN_DESCRIPTIVE',n_patients_total=rm['orig.ident'].nunique(),n_evaluation_cells=int(cancer.sum()),n_author_states=rm.celltype_subset.nunique(),n_gene_pairs=6,interpretation='all clinical/state categories retained; state/coexpression descriptions only; no independent ordered metabolic-state truth, no AUROC'))
 summary.append(dict(reference='GSE195861',cohort='R2-b0',analysis='malignant_epithelial_reference',programme='fixed_lipid_four',status='NOT_RUN',interpretation='no author malignant barcode labels; HTAN metadata omits barcode and cannot safely join; no inferred malignancy substituted'))
 save(summary,'NEW_EXTERNAL_REFERENCE_RESULTS.csv')
 # Preserve source selection status once actual score artifacts exist.
 p=O/'reference_candidate_decisions.csv';cd=pd.read_csv(p);cd.loc[cd.accession.eq('GSE176078/SCP1039'),'status']='RUN: verified author barcode-joined counts; unordered CAF recognition + cancer state description';cd.to_csv(p,index=False)
 print(pd.DataFrame(summary)[['reference','cohort','analysis','programme','status','n_patients_evaluable','macro_AUROC','n_concordant','across_gene_spearman']].to_string(index=False),flush=True)
if __name__=='__main__':main()
