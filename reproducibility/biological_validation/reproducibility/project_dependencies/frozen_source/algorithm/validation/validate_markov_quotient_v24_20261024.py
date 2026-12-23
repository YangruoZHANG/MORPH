"""Whole-panel rebuild including molecular grouping; no grouping leakage."""
import os,sys,json,argparse
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='2'
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
for rel in ['algorithm/experimental','algorithm/validation']:sys.path.insert(0,str(ROOT/rel))
import source_preserving_markov_quotient_v24_20261024 as Q
import validate_state_units_v22_20261024 as V
from root_region_state_forest_v5_20261023 import bh
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import spearmanr
from sklearn.preprocessing import StandardScaler

def mean_members(member,n_units,n_cells):
 labels=member.set_index('raw_node_id').loc[np.arange(n_cells),'unit_node_id'].to_numpy(int);mass=np.bincount(labels,minlength=n_units)
 return sparse.diags(1/mass)@sparse.csr_matrix((np.ones(n_cells),(labels,np.arange(n_cells))),shape=(n_units,n_cells))

def main():
 p=argparse.ArgumentParser();p.add_argument('--all-panels',action='store_true');args=p.parse_args()
 out=Q.OUT/'validation'/('all53' if args.all_panels else 'declared4');out.mkdir(parents=True,exist_ok=True)
 (out/'PROTOCOL.json').write_text(json.dumps({'panels':'Original53catalog' if args.all_panels else 'Four previously declared panels, all root/identity forests','fit':'Exclude every tested gene before RAW depth/residual/PCA/graph/affinity, before molecular grouping and before exact quotient inference. Rebuild everything.','priors':'Frozen raw source IDs, published identities and clinical stage are inputs; not independent validation.','statistics':'Raw-cell target log scores normalized by non-panel depth, within-identity gene z, then mean per exact current unit. Partial ranks control raw-cell exposure/unit size/x/y, with and without the supplied stage.9999 block sign flips,250/500/750um. Joint BH over all programs/rootidentity/adjustment variants per method.','acceptance':'absrho>=.3,LOOsign>=.8,q<=.1allscales and full-fit sign agreement. Stage-adjusted outcomes reported separately; do not treat prior-imposed stage order as discovered biology.','scope':'One-section gene holdout, not biological replication or ancestry proof; no inherited q values.'},indent=2))
 raw,obs,source,roots=Q.M.load();counts=sparse.csr_matrix(raw.X)[obs.raw_row.to_numpy(int)].astype(float)
 full=pd.read_csv(Q.OUT/'STATE_NODE_ASSIGNMENTS.csv');fu=pd.read_csv(Q.OUT/'EXACT_OBSERVATION_UNITS.csv').set_index('node_id');fm=pd.read_csv(Q.OUT/'EXACT_UNIT_MEMBERS.csv');fullmean=mean_members(fm,len(fu),len(obs))
 catalog=V.PANELS
 if args.all_panels:
  c=pd.read_csv(Q.M.BASE/'evidence/LOCKED_PROGRAM_CATALOG.csv');catalog=dict(zip(c.program,[s.split(';') for s in c.panel_genes]))
 rows=[]
 for index,(name,genes) in enumerate(catalog.items()):
  checkpoint=out/f'panel_{index:02d}.json'
  if checkpoint.exists():rows+=json.loads(checkpoint.read_text());continue
  target=np.array([raw.var_names.get_loc(g) for g in genes if g in raw.var_names]);assert len(target)>=3
  train=np.setdiff1d(np.arange(raw.n_vars),target);depth=np.maximum(np.asarray(counts[:,train].sum(1)).ravel(),1)
  values=np.log1p(counts[:,target].toarray()/depth[:,None]*np.median(depth));rawz=np.zeros(values.shape)
  for ident in obs.identity.unique():
   ix=np.flatnonzero(obs.identity.to_numpy()==ident);rawz[ix]=StandardScaler().fit_transform(values[ix])
  fitted=Q.fit(counts,obs,source,genes=train);units=fitted['units'];mean=mean_members(fitted['members'],len(units),len(obs));z=mean@rawz;score=z.mean(1);exposure=np.asarray(mean@depth).ravel();fullscore=(fullmean@rawz).mean(1)
  local=[]
  for (rid,identity),fit in fitted['fits'].items():
   ids=fit['nodes']
   if len(ids)<20:continue
   f=full.loc[full.root_id.eq(rid)&full.identity.eq(identity)];fid=f.node_id.to_numpy(int);fullrho=float(spearmanr(f.pseudotime,fullscore[fid]).statistic)
   for method,field in [('Quotient_Multipath','tau'),('Quotient_SPT','SPT_tau')]:
    for adjusted in [False,True]:
     record=V.test(ids,fit[field],score,z,units,exposure,index,adjusted);record.update({'program':name,'root_id':rid,'identity':identity,'method':method,'stage_adjusted':adjusted,'full_data_rho':fullrho});local.append(record)
  checkpoint.write_text(json.dumps(local,indent=2));rows+=local;pd.DataFrame(rows).to_csv(out/'ALL_TESTS.partial.csv',index=False);print(name,'including grouped-unit rebuild complete',flush=True)
 result=pd.DataFrame(rows)
 for method in result.method.unique():
  mask=result.method.eq(method)
  for scale in [250,500,750]:result.loc[mask,f'q_{scale}']=bh(result.loc[mask,f'p_{scale}'])
 result['qualified']=result.partial_rho.abs().ge(.3)&result.LOO_sign_agreement.ge(.8)&result[[f'q_{s}' for s in [250,500,750]]].le(.1).all(axis=1);result['usable_for_naming']=result.qualified&(np.sign(result.partial_rho)==np.sign(result.full_data_rho));result.to_csv(out/'ALL_NEW_PANEL_TESTS.csv',index=False)
 selected=result.loc[result.method.eq('Quotient_Multipath')&result.usable_for_naming&((result.root_id.eq('R0')&result.identity.eq('Stromal'))|(result.root_id.eq('R1')&result.identity.eq('B_cell'))|(result.root_id.eq('R2')&result.identity.eq('Malignant_epithelial')))]
 print(selected[['root_id','identity','program','stage_adjusted','partial_rho','full_data_rho']].to_string(index=False),flush=True)

if __name__=='__main__':main()
