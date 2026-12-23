"""New whole-panel-exclusion checks, never inherited frozen q values.

Four already declared identity/state illustration panels crossed over all
three candidate cohorts:12 hypotheses per constructor. Secondary development
validation, not independent biological replication or genome-wide enrichment.
"""
import os,sys,json,argparse
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='2'
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
for rel in ['algorithm/experimental','algorithm/validation']:sys.path.insert(0,str(ROOT/rel))
import improve_trajectory_continuity_v20_20261024 as M
import validate_niche_programs_v16_20261024 as V
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import spearmanr
from sklearn.preprocessing import StandardScaler
PANELS={
 'STROMAL_REMODELLING':['LUM','POSTN','PCOLCE','FBLN1','MMP2','MMP1'],
 'NAIVE_B_ASSOCIATED':['TCL1A','BANK1','MS4A1','CD19','CD79B'],
 'SECRETORY_B':['MZB1','PRDM1','TNFRSF17','DERL3','SLAMF7','TENT5C'],
 'BASAL_IDENTITY':['KRT5','KRT14','KRT15','KRT6B']}

def main():
 p=argparse.ArgumentParser();p.add_argument('--panel',choices=list(PANELS));args=p.parse_args();out=M.OUT/'new_program_validation';out.mkdir(exist_ok=True,parents=True)
 (out/'REGISTERED_FAMILY.json').write_text(json.dumps({'panels':PANELS,'crossed_cohorts':M.CASES,'n_tests_per_constructor':12,'scope':'Secondary development; original annotation and stage are inputs; frozen q values not reused. Full-family correction only after all panels finish.'},indent=2))
 raw,obs,nodes,edges=M.load();counts=sparse.csr_matrix(raw.X)[obs.raw_row.to_numpy(int)].astype(float);xy=obs[['spatial_x','spatial_y']].to_numpy();identity=obs.identity.to_numpy()
 which=[args.panel] if args.panel else list(PANELS)
 for index,name in enumerate(PANELS):
  if name not in which:continue
  target=np.array([raw.var_names.get_loc(g) for g in PANELS[name] if g in raw.var_names]);train=np.setdiff1d(np.arange(raw.n_vars),target);depth=np.maximum(np.asarray(counts[:,train].sum(1)).ravel(),1)
  values=np.log1p(counts[:,target].toarray()/depth[:,None]*np.median(depth));z=np.zeros(values.shape)
  for ident in np.unique(identity):
   ids=np.flatnonzero(identity==ident);z[ids]=StandardScaler().fit_transform(values[ids])
  score=z.mean(1);tests=[];fulltrend=[];curves=[]
  for rid,ident in M.CASES:
   own=np.flatnonzero(identity==ident);local,pc=M.geometry(counts[own],xy[own],genes=train);coo=local.tocoo();matrix=sparse.csr_matrix((coo.data,(own[coo.row],own[coo.col])),shape=(len(obs),len(obs)))
   frame=nodes.loc[nodes.root_id.eq(rid)&nodes.identity.eq(ident)];fit=M.fit_cohort(matrix,obs,frame)
   for method,field in [('Multipath','tau'),('SPT','SPT_tau')]:
    result=V.test(fit,field,score,z,xy,depth,100+index);result.update({'program':name,'root_id':rid,'identity':ident,'method':method});tests.append(result)
   full=pd.read_csv(M.OUT/(rid+'_NODES.csv')).set_index('node_id');common=full.index.to_numpy(int)
   fulltrend.append({'program':name,'root_id':rid,'identity':ident,'full_data_rho':spearmanr(full.pseudotime,score[common]).statistic})
   bins=pd.qcut(pd.Series(full.pseudotime.to_numpy()).rank(method='first'),10,labels=False).to_numpy()
   for b in range(10):curves.append({'program':name,'root_id':rid,'identity':ident,'decile':b,'mean_order':float(full.pseudotime.to_numpy()[bins==b].mean()),'mean_score':float(score[common[bins==b]].mean()),'n':int((bins==b).sum())})
   print(name,rid,'panel-excluded fit complete',flush=True)
  (out/(name+'.json')).write_text(json.dumps({'tests':tests,'descriptive':fulltrend,'curves':curves},indent=2))
 if not all((out/(name+'.json')).exists() for name in PANELS):
  print('Partial family retained. No final q values.',flush=True);return
 tests=[];trends=[];curves=[]
 for name in PANELS:
  saved=json.loads((out/(name+'.json')).read_text());tests+=saved['tests'];trends+=saved['descriptive'];curves+=saved['curves']
 result=pd.DataFrame(tests)
 for method in ['Multipath','SPT']:
  keep=result.method.eq(method)
  for scale in [250,500,750]:result.loc[keep,f'q_{scale}']=V.bh(result.loc[keep,f'p_{scale}'])
 result['qualified']=result.partial_rho.abs().ge(.3)&result.LOO_sign_agreement.ge(.8)&result[[f'q_{s}' for s in [250,500,750]]].le(.1).all(axis=1)
 result=result.merge(pd.DataFrame(trends),on=['program','root_id','identity'],how='left');result['full_sign_agrees']=np.sign(result.partial_rho)==np.sign(result.full_data_rho)
 result.to_csv(out/'ALL_NEW_TESTS.csv',index=False);pd.DataFrame(curves).to_csv(out/'NEW_FULL_FIT_DESCRIPTIVE_DECILES.csv',index=False)
 print(result.loc[result.method.eq('Multipath'),['program','root_id','identity','partial_rho','qualified','full_sign_agrees']].to_string(index=False),flush=True)

if __name__=='__main__':main()
