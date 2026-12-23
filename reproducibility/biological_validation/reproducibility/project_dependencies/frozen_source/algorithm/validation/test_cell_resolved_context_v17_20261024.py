"""Exact-cell receptor-gated context test for the regional T-cell component.

All six pairs and all seven original T-response panels are registered, with
overlap/low-receptor abstentions. No signal is required for the model to fit.
"""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='2'
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
import anndata as ad
from scipy import sparse
from scipy.spatial import cKDTree
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'algorithm/experimental'))
from niche_conditioned_identity_forests_v15_20261023 import load,per_identity_candidates
from cell_resolved_multipath_v14_20261023 import support_sets,constructors
from test_external_field_coupling_20261023 import fit_predict,bh
from test_receptor_gated_context_v11_20261023 import PAIRS,PROGRAMS
OUT=ROOT/'outputs/Cell_resolved_context_v17_20261024'
PROTOCOL={
 'scope':'Same original cells and within-identity geometry as the T-cell component of the regional-anchor alternative. No clinical-stage prior used for T cells.',
 'pairs':PAIRS,'responses':PROGRAMS,
 'measurement':'Actual recipient-cell neighbors at30/60/100um Gaussian sigma=r/2, all-neighbor denominator. Sources tumor/myeloid/stromal, receptor binary detection in recipient. No unit-centroid or spatial tile.',
 'responses':'Non-panel depth-normalized gene-z means. Whole response panel excluded from graph; skip overlap with LR gene, minimum20 receptor-positive and20 ligand-exposed/receptor-positive recipient cells, else p=1 abstention.',
 'model':'Spatial4fold CV Ridge alpha10, training-fold standardization. Base intrinsic PC5 excluding response+LR, tau and tau^2, depth, x/y, nine spatialRBF, source density, ligand fraction, receptor detection, and separate main-effect x tau. Alternative adds LR product and its tau/tau^2 interactions.',
 'statistics':'Primary60um, gain>=.01, absolute context R2>0, >=3positive folds, whole500umblock9999signflip with>=12blocks, BH over all eligible/low-power primary combinations; positive gain at30and100um. No causal claim.',
 'refinement':'Any passing event needs an independent heldout-gene edge-reconstruction test before changing a tree. If none pass, context update is exactly zero, not a forced set of promotion/inhibition links.',
 'protected':'No AMCP, original score, Fig3 or historical artifact overwritten.'}

def run():
 OUT.mkdir(exist_ok=True,parents=True);pp=OUT/'PROTOCOL.json'
 if pp.exists():assert json.loads(pp.read_text())==json.loads(json.dumps(PROTOCOL))
 else:pp.write_text(json.dumps(PROTOCOL,indent=2))
 raw,allcounts,allobs,roots=load()
 choose=np.flatnonzero(allobs.identity.isin(['CD4_T','CD8_T']));counts=allcounts[choose].toarray();obs=allobs.iloc[choose].reset_index(drop=True)
 xy=obs[['spatial_x','spatial_y']].to_numpy()
 cells=pd.read_csv(ROOT/'outputs/Manuscript_method_biology_alignment_20261022/RAW_CELLS_WITH_PUBLISHED_ANNOTATIONS.csv',dtype={'cell_name':str})
 rawrows=obs.raw_row.to_numpy(int);x=sparse.csc_matrix(raw.X)
 genes={g:(x[:,raw.var_names.get_loc(g)].toarray().ravel()>0).astype(float) for g in {x for _,l,r in PAIRS for x in [l,r]}}
 populations={
 'Tumor':cells.published_cell_type.isin(['Invasive_Tumor','Prolif_Invasive_Tumor','DCIS_1','DCIS_2']).to_numpy(),
 'Myeloid':cells.published_cell_type.isin(['Macrophages_1','Macrophages_2','IRF7+_DCs','LAMP3+_DCs']).to_numpy(),
 'Stromal':cells.published_cell_type.eq('Stromal').to_numpy()}
 dist=cKDTree(xy).sparse_distance_matrix(cKDTree(cells[['spatial_x','spatial_y']].to_numpy()),100,output_type='coo_matrix')
 fields={}
 for radius in [30,60,100]:
  keep=dist.data<=radius;w=sparse.csr_matrix((np.exp(-.5*(dist.data[keep]/(radius/2))**2),(dist.row[keep],dist.col[keep])),shape=dist.shape)
  w=sparse.diags(1/np.maximum(np.asarray(w.sum(1)).ravel(),1))@w
  for population,l,r in PAIRS:fields[radius,population,l,r]=(np.asarray(w@(populations[population]*genes[l])).ravel(),np.asarray(w@populations[population]).ravel(),genes[r][rawrows])
 catalog=pd.read_csv(ROOT/'outputs/Count_aware_state_forest_v6_20261023/PROGRAM_CATALOG.csv');rows=[];skips=[]
 for index,panel in catalog.iterrows():
  if panel.family!='external_curated' or panel.gene_set not in PROGRAMS:continue
  target=[raw.var_names.get_loc(g) for g in panel.panel_genes.split(';') if g in raw.var_names];targetnames=set(raw.var_names[target])
  train=np.setdiff1d(np.arange(raw.n_vars),target);depth=np.maximum(counts[:,train].sum(1),1)
  zz=np.log1p(counts[:,target]/depth[:,None]*np.median(depth));z=np.zeros(zz.shape)
  for identity in obs.identity.unique():
   ids=np.flatnonzero(obs.identity.eq(identity));z[ids]=StandardScaler().fit_transform(zz[ids])
  yall=z.mean(1);matrix,pcs=per_identity_candidates(sparse.csr_matrix(counts),obs,genes=train);support,_=support_sets(matrix,obs,roots)
  fits={k:constructors(matrix,v) for k,v in support.items()}
  for population,l,r in PAIRS:
   if l in targetnames or r in targetnames:
    skips.append({'program':panel.gene_set,'source':population,'ligand':l,'receptor':r,'reason':'overlap with response panel'});continue
   features=np.setdiff1d(train,[raw.var_names.get_loc(l),raw.var_names.get_loc(r)])
   log=np.log1p(counts[:,features]/np.maximum(counts[:,features].sum(1,keepdims=True),1)*1e4)
   pc=np.zeros((len(obs),5))
   for identity in obs.identity.unique():
    ids=np.flatnonzero(obs.identity.eq(identity));pc[ids]=PCA(5,random_state=42).fit_transform(StandardScaler().fit_transform(log[ids]))
   for radius in [30,60,100]:
    ligand,density,receptor=fields[radius,population,l,r]
    for key,item in fits.items():
     ids=item['nodes'];coords=xy[ids];y=yall[ids];tau=item['tau']/(max(item['tau']) or 1);ll=ligand[ids];rr=receptor[ids];product=ll*rr
     eligible=(np.sum(rr>0)>=20 and np.sum((rr>0)&(ll>0))>=20)
     rec={'program':panel.gene_set,'root_id':key[0],'identity':key[1],'source':population,'ligand':l,'receptor':r,'radius_um':radius,
      'n_cells':len(ids),'n_receptor_positive':int((rr>0).sum()),'n_LR_exposed':int(((rr>0)&(ll>0)).sum()),'low_power_abstention':not eligible}
     if not eligible:
      rec.update({'base_R2':np.nan,'context_R2':np.nan,'R2_gain':np.nan,'positive_folds':0,'block_p':1.});rows.append(rec);continue
     centers=np.array([(a,b) for a in np.linspace(0,5500,3) for b in np.linspace(0,5500,3)])
     rbf=np.exp(-((coords[:,None,:]-centers)**2).sum(2)/(2*1200**2))
     base=np.column_stack([pc[ids],tau,tau*tau,depth[ids],coords,rbf,density[ids],ll,rr,ll*tau,rr*tau]);alt=np.column_stack([base,product,product*tau,product*tau*tau])
     bx=pd.qcut(pd.Series(coords[:,0]).rank(method='first'),4,labels=False).to_numpy();by=pd.qcut(pd.Series(coords[:,1]).rank(method='first'),4,labels=False).to_numpy()
     p0,fold=fit_predict(base,y,bx*4+by);p1,_=fit_predict(alt,y,bx*4+by);error=(y-p0)**2-(y-p1)**2;var=max(np.var(y),1e-8);gain=error.mean()/var
     _,block=np.unique(np.floor(coords/500).astype(int),axis=0,return_inverse=True);sums=np.bincount(block,weights=error);p=1.
     if gain>0 and len(sums)>=12:
      rng=np.random.default_rng(202610430+index);exceed=0
      for start in range(0,9999,1000):exceed+=np.sum(np.abs(rng.choice([-1,1],size=(min(1000,9999-start),len(sums)))@sums)>=abs(sums.sum()))
      p=(1+exceed)/10000
     rec.update({'base_R2':1-np.mean((y-p0)**2)/var,'context_R2':1-np.mean((y-p1)**2)/var,'R2_gain':gain,
      'positive_folds':int(sum(error[fold==k].mean()>0 for k in range(4))),'block_p':p,'n_spatial_blocks':len(sums)})
     rows.append(rec)
  print('exact-cell context',panel.gene_set,flush=True)
 result=pd.DataFrame(rows);primary=result.radius_um.eq(60);result['q_primary']=np.nan;result.loc[primary,'q_primary']=bh(result.loc[primary,'block_p']);result['eligible_update_test']=False
 for _,part in result.groupby(['program','root_id','identity','source','ligand','receptor']):
  p=part.loc[part.radius_um.eq(60)]
  if len(p)!=1:continue
  r=p.iloc[0]
  result.loc[p.index,'eligible_update_test']=bool(len(part)==3 and part.R2_gain.gt(0).all() and r.context_R2>0 and r.R2_gain>=.01 and r.positive_folds>=3 and r.q_primary<=.1)
 result.to_csv(OUT/'ALL_CONTEXT_TESTS.csv',index=False);pd.DataFrame(skips).to_csv(OUT/'RESPONSE_OVERLAP_ABSTENTIONS.csv',index=False)
 status={'n_primary_hypotheses':int(primary.sum()),'n_low_power_primary':int(result.loc[primary,'low_power_abstention'].sum()),'n_passing':int(result.eligible_update_test.sum()),'causal_calls':0,'context_T1_adopted':False}
 (OUT/'STATUS.json').write_text(json.dumps(status,indent=2));print(status,flush=True);print(result.loc[result.eligible_update_test].to_string(index=False),flush=True)

if __name__=='__main__':run()
