from common import *
def main():
 d=read(O/'external_R2_all_programme_patient_state_scores.csv');out=[];rng=np.random.default_rng(SEED)
 # Exactly one observation per patient/state/programme; not one observation per cell.
 for (state,prog),s in d.groupby(['author_cancer_state','programme']):
  assert s.patient.is_unique;v=s.score.to_numpy();draw=v[rng.integers(len(v),size=(1000,len(v)))].mean(1) if len(v)>=2 else np.array([np.nan])
  out.append(dict(reference='GSE176078',author_state=state,programme=prog,n_patients=len(v),n_cells=int(s.n_cells.sum()),equal_patient_mean=v.mean(),patient_boot_low=np.nanquantile(draw,.025) if len(v)>=2 else np.nan,patient_boot_high=np.nanquantile(draw,.975) if len(v)>=2 else np.nan,scope='unordered expression-derived cancer epithelial state; descriptive patient resampling; no minimum-cell postselection'))
 save(out,'external_R2_programme_state_summary.csv')
 pm=[]
 for (pat,clinical,prog),s in d.groupby(['patient','clinical_subtype','programme']):pm.append(dict(patient=pat,clinical_subtype=clinical,programme=prog,n_cells=int(s.n_cells.sum()),score=float(np.average(s.score,weights=s.n_cells))))
 pm=pd.DataFrame(pm);pm.to_csv(O/'external_R2_programme_patient_scores.csv',index=False);rows=[]
 for (clinical,prog),s in pm.groupby(['clinical_subtype','programme']):
  v=s.score.to_numpy();draw=v[rng.integers(len(v),size=(1000,len(v)))].mean(1) if len(v)>=2 else np.array([np.nan]);rows.append(dict(reference='GSE176078',clinical_subtype=clinical,programme=prog,n_patients=len(v),n_cells=int(s.n_cells.sum()),equal_patient_mean=v.mean(),patient_boot_low=np.nanquantile(draw,.025) if len(v)>=2 else np.nan,patient_boot_high=np.nanquantile(draw,.975) if len(v)>=2 else np.nan,scope='author clinical ER+/HER2+/TNBC, not PAM50; all categories retained'))
 save(rows,'external_R2_programme_clinical_summary.csv');print('R2 all programme patient/state and clinical intervals saved; no time/label AUROC')
if __name__=='__main__':main()
