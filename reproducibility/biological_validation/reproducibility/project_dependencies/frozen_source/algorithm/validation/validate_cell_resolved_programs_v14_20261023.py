"""Whole-program exclusion and conservative spatial-block evidence audit.

Scores use non-panel library totals. All panels and all root/identity groups
are retained, rather than selecting a pathway that agrees with a desired fate.
"""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='2'
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
from scipy.stats import rankdata,spearmanr
from sklearn.preprocessing import StandardScaler
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'algorithm/experimental'))
from cell_resolved_multipath_v14_20261023 import candidate,support_sets,constructors,load_input
from root_region_state_forest_v5_20261023 import bh,partial_ranks
OUT=ROOT/'outputs/Cell_resolved_program_validation_v14_20261023'
PROTOCOL={
 'panels':'Every original 43 primary measured panel, including sparse or unfavourable outcomes',
 'leakage':'Before every fit exclude all measured target-panel genes from library total, Pearson residuals, PCA, candidate graph, source memberships and potential. Published CD4/CD8 identities remain explicit inputs.',
 'response':'Per-cell log1p target counts divided by NON-PANEL measured total times its global median, then gene z-score within identity. Mean over measured target genes. No full-total compositional denominator.',
 'statistics':'Partial Spearman controlling ranks of non-panel depth and spatial x/y. Whole 250/500/750um blocks of partial-rank cross-products, 9999 Rademacher sign flips, >=12 blocks. BH separately at each scale across all panel/group hypotheses.',
 'qualification':'abs(rho)>=.3, q<=.1 at ALL 3 spatial scales, >=.8 leave-one-target-gene sign agreement. No independent biological replicate and no causality claim.',
 'comparisons':'Matched SPT on same excluded-panel graph and exact supports. Full-data correlations shown descriptively and never assigned heldout p-values.',
 'coherence':'Require full-data sign agreement for biological naming. No conversion between published CD4/CD8 identity or into another cell type is possible in these within-identity graphs.'}

def test(item,method,score,z,coords,depth,target,seed):
 ids=item['nodes'];tau=item['tau'] if method=='Hitting_0.97' else item['SPT_tau']
 cov=np.column_stack([depth[ids],coords[ids]]);cov=rankdata(cov,axis=0);cov=(cov-cov.mean(0))/np.maximum(cov.std(0),1)
 design=np.column_stack([np.ones(len(ids)),cov]);a,b,rho=partial_ranks(tau,score[ids],design)
 loo=[]
 for j in range(z.shape[1]):
  ix=[k for k in range(z.shape[1]) if k!=j]
  loo.append(np.sign(partial_ranks(tau,z[ids][:,ix].mean(1),design)[2])==np.sign(rho))
 out={'partial_rho':float(rho),'n_cells':len(ids),'LOO_sign_agreement':float(np.mean(loo))}
 for scale in [250,500,750]:
  _,blocks=np.unique(np.floor(coords[ids]/scale).astype(int),axis=0,return_inverse=True)
  sums=np.bincount(blocks,weights=a*b)
  p=1.
  if len(sums)>=12:
   rng=np.random.default_rng(seed+scale);null=[]
   for start in range(0,9999,1000):
    signs=rng.choice([-1,1],size=(min(1000,9999-start),len(sums)))
    null.extend(np.abs(signs@sums))
   p=(1+np.sum(np.array(null)>=abs(sums.sum())))/10000
  out[f'p_{scale}']=p;out[f'n_blocks_{scale}']=len(sums)
 return out

def run():
 OUT.mkdir(exist_ok=True,parents=True);pp=OUT/'PROTOCOL.json'
 if pp.exists():assert json.loads(pp.read_text())==PROTOCOL
 else:pp.write_text(json.dumps(PROTOCOL,indent=2))
 raw,counts,obs,roots=load_input();xy=obs[['spatial_x','spatial_y']].to_numpy();identity=obs.identity.to_numpy()
 full,pc=candidate(counts,xy,identity);ff,_=support_sets(full,obs,roots);fullfits={k:constructors(full,v) for k,v in ff.items()}
 catalog=pd.read_csv(ROOT/'outputs/Count_aware_state_forest_v6_20261023/PROGRAM_CATALOG.csv')
 rows=[];descriptive=[];gene_manifest=[];bins=[]
 for index,row in enumerate(catalog.itertuples()):
  target=np.array([raw.var_names.get_loc(g) for g in row.panel_genes.split(';') if g in raw.var_names]);train=np.setdiff1d(np.arange(raw.n_vars),target)
  name=row.family+'::'+row.gene_set
  gene_manifest.extend([{'program':name,'excluded_gene':raw.var_names[i]} for i in target])
  depth=np.maximum(counts[:,train].sum(1),1)
  scores=np.log1p(counts[:,target]/depth[:,None]*np.median(depth));z=np.zeros(scores.shape)
  for ident in np.unique(identity):
   ids=np.flatnonzero(identity==ident);z[ids]=StandardScaler().fit_transform(scores[ids])
  score=z.mean(1)
  matrix,_=candidate(counts,xy,identity,genes=train);fits,audit=support_sets(matrix,obs,roots)
  for key,item in fits.items():
   fitted=constructors(matrix,item)
   for method in ['Hitting_0.97','State_SPT']:
    rec=test(fitted,method,score,z,xy,depth,target,202610370+index)
    rec.update({'program':name,'program_index':index,'root_id':key[0],'identity':key[1],'method':method})
    rows.append(rec)
   actual=fullfits[key];ids=actual['nodes'];rr=spearmanr(actual['tau'],score[ids]).statistic
   held=spearmanr(fitted['tau'],score[fitted['nodes']]).statistic
   descriptive.append({'program':name,'root_id':key[0],'identity':key[1],'full_data_spearman':rr,'heldout_unadjusted_spearman':held,'n_cells':len(ids)})
   q=pd.qcut(pd.Series(actual['tau']).rank(method='first'),10,labels=False).to_numpy()
   for b in range(10):
    use=ids[q==b];bins.append({'program':name,'root_id':key[0],'identity':key[1],'pseudotime_decile':b,'n_cells':len(use),'mean_score':score[use].mean(),'median_score':np.median(score[use]),'mean_tau':actual['tau'][q==b].mean()})
  pd.DataFrame(rows).to_csv(OUT/'ALL_PROGRAM_TESTS.partial.csv',index=False)
  print('cell-level whole-panel exclusion',index,name,flush=True)
 tests=pd.DataFrame(rows)
 for scale in [250,500,750]:
  tests[f'q_{scale}']=np.nan
  for method in tests.method.unique():
   sel=tests.method.eq(method);tests.loc[sel,f'q_{scale}']=bh(tests.loc[sel,f'p_{scale}'])
 tests['qualified']=tests.partial_rho.abs().ge(.3)&tests.LOO_sign_agreement.ge(.8)&tests[[f'q_{s}' for s in [250,500,750]]].le(.1).all(axis=1)
 desc=pd.DataFrame(descriptive);tests=tests.merge(desc[['program','root_id','identity','full_data_spearman']],on=['program','root_id','identity'],how='left')
 tests['full_data_sign_agrees']=np.sign(tests.partial_rho)==np.sign(tests.full_data_spearman)
 tests['usable_for_full_data_naming']=tests.qualified&tests.full_data_sign_agrees
 tests.to_csv(OUT/'ALL_PROGRAM_TESTS.csv',index=False);desc.to_csv(OUT/'FULL_DATA_DESCRIPTIVE_TRENDS.csv',index=False)
 pd.DataFrame(gene_manifest).to_csv(OUT/'EXCLUDED_GENE_MANIFEST.csv',index=False)
 pd.DataFrame(bins).to_csv(OUT/'FULL_DATA_PROGRAM_DECILES.csv',index=False)
 print(tests.groupby('method')[['qualified','usable_for_full_data_naming']].sum().to_string(),flush=True)
 print(tests.loc[tests.usable_for_full_data_naming&tests.method.eq('Hitting_0.97'),['root_id','identity','program','partial_rho','full_data_spearman']].to_string(index=False),flush=True)

if __name__=='__main__':run()
