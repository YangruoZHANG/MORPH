"""Fixed-family, full-pipeline gene-panel exclusion for source-pure units.

Coordinates and unit membership are independent of expression genes. Source
sets/identity/stage are explicit supplied priors, not held-out evidence.
"""
import os,sys,json,argparse
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='2'
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
for rel in ['algorithm/experimental','algorithm/validation']:sys.path.insert(0,str(ROOT/rel))
import source_preserving_state_units_v22_20261024 as M
from root_region_state_forest_v5_20261023 import partial_ranks,bh
import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import rankdata,spearmanr
from sklearn.preprocessing import StandardScaler
OUT=M.OUT/'validation'
PANELS={'STROMAL_REMODELLING':['LUM','POSTN','PCOLCE','FBLN1','MMP2','MMP1'],'NAIVE_B_ASSOCIATED':['TCL1A','BANK1','MS4A1','CD19','CD79B'],'SECRETORY_B':['MZB1','PRDM1','TNFRSF17','DERL3','SLAMF7','TENT5C'],'BASAL_IDENTITY':['KRT5','KRT14','KRT15','KRT6B']}
PROTOCOL={'family':'All four previously declared panels crossed with EVERY supported pooled root/identity forest, per method. Not selection of a favorable panel or an old q value.','models':['Multipath','Matched_SPT'],'exclusion':'Entire measured target panel removed before depth/residual/PCA/candidates/affinity/potential. Coordinate-only groups remain fixed; identity/stage/source are supplied priors.','target':'Non-panel depth-normalized log counts, within-identity raw-cell gene z scores, then mean across exact unit members. No display smoothing or winner-take-all labels used in testing.','covariates':'Rank non-panel count depth per original cell, raw cell mass of unit, and measured representative x/y; partial-rank test.','test':'9999 spatial-block sign flips at250/500/750um; at least12blocks; absrho<.3 conservatively p=1; BH across all4panels xallrootidentityforests, separately per method and scale; require absrho>=.3,LOOsign>=.8,q<=.1at all scales, full-data sign agreement.','scope':'Development biological corroboration on one section; not ancestry/causality/independent biological replication. No marker-directed construction or geometric acceptance gate.'}

def test(ids,tau,score,z,units,depth,index,stage_adjusted=False):
 xy=units[['spatial_x','spatial_y']].to_numpy();mass=units.n_raw_cells.to_numpy()
 covariates=[depth[ids],mass[ids],xy[ids]]
 if stage_adjusted:covariates.append(units.stage.to_numpy()[ids])
 design=rankdata(np.column_stack(covariates),axis=0)
 design=(design-design.mean(0))/np.maximum(design.std(0),1);design=np.column_stack([np.ones(len(ids)),design])
 a,b,rho=partial_ranks(tau,score[ids],design)
 loo=[np.sign(partial_ranks(tau,z[ids][:,[k for k in range(z.shape[1]) if k!=j]].mean(1),design)[2])==np.sign(rho) for j in range(z.shape[1])]
 result={'partial_rho':float(rho),'LOO_sign_agreement':float(np.mean(loo)),'n_observed_units':len(ids),'n_raw_cells':int(mass[ids].sum()),'effect_screened':bool(abs(rho)<.3)}
 for scale in [250,500,750]:
  _,block=np.unique(np.floor(xy[ids]/scale).astype(int),axis=0,return_inverse=True);sums=np.bincount(block,weights=a*b);p=1.
  if abs(rho)>=.3 and len(sums)>=12:
   rng=np.random.default_rng(202610900+index+scale);exceed=0
   for start in range(0,9999,1000):
    null=np.abs(rng.choice([-1,1],size=(min(1000,9999-start),len(sums)))@sums);exceed+=np.sum(null>=abs(sums.sum()))
   p=(1+exceed)/10000
  result[f'p_{scale}']=p;result[f'n_blocks_{scale}']=len(sums)
 return result

def main():
 p=argparse.ArgumentParser();p.add_argument('--all-panels',action='store_true');p.add_argument('--stage-adjusted',action='store_true');args=p.parse_args()
 out=OUT/(('all53' if args.all_panels else 'declared4')+('_stage_adjusted' if args.stage_adjusted else ''));out.mkdir(parents=True,exist_ok=True)
 protocol=dict(PROTOCOL)
 if args.stage_adjusted:protocol['additional_sensitivity']='Also condition partial ranks on the supplied DCIS/invasive stage. Preserve the unadjusted analysis; do not treat the stage prior as independent validation.'
 pp=out/'PROTOCOL.json'
 if pp.exists():assert json.loads(pp.read_text())==protocol
 else:pp.write_text(json.dumps(protocol,indent=2))
 a=ad.read_h5ad(M.OUT/'EXACT_POOLED_COUNTS.h5ad');units=pd.read_csv(M.OUT/'EXACT_OBSERVATION_UNITS.csv').set_index('node_id');member=pd.read_csv(M.OUT/'EXACT_UNIT_MEMBERS.csv')
 raw,obs,_,_=M.load();rawcounts=sparse.csr_matrix(raw.X)[obs.raw_row.to_numpy(int)].astype(float)
 if M.MEAN_PC:M.configure_raw_geometry(rawcounts,obs,member)
 unitof=member.set_index('raw_node_id').loc[obs.index,'unit_node_id'].to_numpy(int)
 aggregate=sparse.csr_matrix((np.ones(len(obs)),(unitof,np.arange(len(obs)))),shape=(len(units),len(obs)))
 mean=sparse.diags(1/units.n_raw_cells.to_numpy())@aggregate
 full=pd.read_csv(M.OUT/'STATE_NODE_ASSIGNMENTS.csv');rows=[]
 catalog=PANELS
 if args.all_panels:
  cat=pd.read_csv(M.BASE/'evidence/LOCKED_PROGRAM_CATALOG.csv');catalog=dict(zip(cat.program,[s.split(';') for s in cat.panel_genes]))
 for index,(name,genes) in enumerate(catalog.items()):
  checkpoint=out/f'panel_{index:02d}.json'
  if checkpoint.exists():rows+=json.loads(checkpoint.read_text());print('resume',name,flush=True);continue
  target=np.array([raw.var_names.get_loc(g) for g in genes if g in raw.var_names]);assert len(target)>=3
  train=np.setdiff1d(np.arange(raw.n_vars),target);rawdepth=np.maximum(np.asarray(rawcounts[:,train].sum(1)).ravel(),1)
  values=np.log1p(rawcounts[:,target].toarray()/rawdepth[:,None]*np.median(rawdepth));rawz=np.zeros(values.shape)
  for ident in obs.identity.unique():
   ix=np.flatnonzero(obs.identity.to_numpy()==ident);rawz[ix]=StandardScaler().fit_transform(values[ix])
  z=mean@rawz;score=z.mean(1);depth=np.asarray(mean@rawdepth).ravel()
  graph=M.geometry(a.X,units,genes=train);fits,_=M.fit_all(graph,units);result=[]
  for (rid,ident),fit in fits.items():
   ids=fit['nodes']
   if len(ids)<20:continue
   f=full.loc[full.root_id.eq(rid)&full.identity.eq(ident)];fid=f.node_id.to_numpy(int)
   fullrho=float(spearmanr(f.pseudotime,score[fid]).statistic)
   for method,field in [('Multipath','tau'),('Matched_SPT','SPT_tau')]:
    r=test(ids,fit[field],score,z,units,depth,index,args.stage_adjusted);r.update({'program':name,'root_id':rid,'identity':ident,'method':method,'full_data_rho':fullrho});result.append(r)
  checkpoint.write_text(json.dumps(result,indent=2));rows+=result;pd.DataFrame(rows).to_csv(out/'ALL_TESTS.partial.csv',index=False)
  print(name,'panel-excluded rebuild complete',flush=True)
 result=pd.DataFrame(rows)
 for method in result.method.unique():
  keep=result.method.eq(method)
  for scale in [250,500,750]:result.loc[keep,f'q_{scale}']=bh(result.loc[keep,f'p_{scale}'])
 result['qualified']=result.partial_rho.abs().ge(.3)&result.LOO_sign_agreement.ge(.8)&result[[f'q_{s}' for s in [250,500,750]]].le(.1).all(axis=1)
 result['usable_for_naming']=result.qualified&(np.sign(result.partial_rho)==np.sign(result.full_data_rho))
 result.to_csv(out/'ALL_NEW_PANEL_TESTS.csv',index=False)
 print(result.loc[result.method.eq('Multipath')&result.usable_for_naming,['root_id','identity','program','partial_rho','full_data_rho']].to_string(index=False),flush=True)
 expected=[('R0','Stromal','STROMAL_REMODELLING'),('R1','B_cell','NAIVE_B_ASSOCIATED'),('R1','B_cell','SECRETORY_B'),('R2','Malignant_epithelial','BASAL_IDENTITY')]
 if not args.all_panels:
  final=result.set_index(['method','root_id','identity','program']);checks={f'{r}/{i}/{p}':bool(final.loc[('Multipath',r,i,p),'usable_for_naming']) for r,i,p in expected}
  (out/'DECLARED_CASE_DECISION.json').write_text(json.dumps({'checks':checks,'all_declared_examples_supported':all(checks.values()),'final_release_accepted':False,'note':'A positive marker result alone does not validate tree topology or physical development.'},indent=2))

if __name__=='__main__':main()
