"""Complete, gene-disjoint catalog audit of the registered regional-state model.

All original catalog panels are listed; panels overlapping identity priors are
not silently trimmed into independent tests. Existing secondary remainders and
mechanism tests enter the same final family. No main-paper artifact is changed.
"""
import os,sys,json,argparse
from pathlib import Path
os.environ['NICHEFOREST_COUNT_SPATIAL_AGREEMENT']='1'
os.environ['NICHEFOREST_POSITIVE_ITERATION']='1'
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='2'
ROOT=Path(__file__).resolve().parents[2]
for p in ['algorithm/reference/experimental','algorithm/reference/validation']:sys.path.insert(0,str(ROOT/p))
import numpy as np
import pandas as pd
import anndata as ad
from scipy import sparse
from scipy.stats import spearmanr
from sklearn.preprocessing import StandardScaler
from rebuild_regional_source_ensembles_v63_20261025 import geometry,supports,fit,MARKERS,test,bh
from validate_core_original_program_catalog_v52_20261024 import catalog
from validate_nonidentity_remainder_programs_v61_20261025 import APPLICABLE

DATA=ROOT/'data/breast'
REFERENCE=ROOT/'results/breast_morph'

def applicability(panel,identity):
 if panel.startswith('T_'):return identity in ['CD4_T','CD8_T']
 if panel=='STROMAL_ECM_NONIDENTITY':return identity in ['Stromal','Perivascular']
 if panel in APPLICABLE:return identity in APPLICABLE[panel]
 # Curated lineage signatures cannot rename a different supplied lineage.
 names={'NAIVE_MEMORY_T':['CD4_T','CD8_T'],'CYTOTOXIC_EFFECTOR':['CD4_T','CD8_T'],'CHECKPOINT_EXHAUSTION':['CD4_T','CD8_T'],'TREG_LIKE':['CD4_T'],'NK_LIKE':['CD8_T'],'DENDRITIC_LIKE':['Dendritic','Macrophage']}
 return identity in names[panel.split('::')[-1]] if panel.split('::')[-1] in names else True

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--view',choices=['WholeCell','Nuclear']);ap.add_argument('--mode',default='ensemble',choices=['ensemble','pool_only','source_only']);ap.add_argument('--summarize',action='store_true');ap.add_argument('--saved',action='store_true',help='Use the deposited panel-level results for the full-family summary.');ap.add_argument('--output',type=Path,default=ROOT/'outputs/programme_catalogue');args=ap.parse_args();dest=args.output.resolve()/args.mode;dest.mkdir(parents=True,exist_ok=True)
 if args.mode!='ensemble':ap.error('The deposited forest is the ensemble analysis.')
 if dest.is_relative_to(REFERENCE):ap.error('Choose a result directory outside the frozen reference.')
 if args.saved and not args.summarize:ap.error('--saved requires --summarize.')
 raw=ad.read_h5ad(DATA/'BREAST_ORIGINAL_COUNTS.h5ad');genes=pd.Index(raw.var_names)
 # catalog() uses an import-time identity prior; explicitly implement the full
 # six-family separation regardless of caller environment.
 cat=catalog(genes);prior=set(sum(MARKERS.values(),[]))
 cat['nuclear_identity_prior_overlap']=cat.measured_genes.map(lambda s:';'.join(sorted(set(s.split(';'))&prior)))
 cat['eligible_independent_gene_test']=cat.n_measured_genes.ge(3)&cat.nuclear_identity_prior_overlap.eq('')
 cat['exclusion_reason']=np.where(cat.nuclear_identity_prior_overlap.ne(''),'identity-prior overlap',np.where(cat.n_measured_genes.lt(3),'fewer than3 measured genes',''))
 cat.to_csv(dest/'EVERY_ORIGINAL_PROGRAM_AND_EXCLUSION.csv',index=False)
 if args.summarize:
  frames=[pd.read_csv(REFERENCE/'ALL_UNIT_LEVEL_FUNCTION_TESTS.csv')]
  for view in ['WholeCell','Nuclear']:
   for r in cat.loc[cat.eligible_independent_gene_test].itertuples():
    folder=REFERENCE/'programme_holdout' if args.saved else dest
    file=folder/view/f'panel_{r.index:02d}.json'
    if not file.exists():raise RuntimeError(f'Incomplete family: {file}')
    frames.append(pd.DataFrame(json.loads(file.read_text())['tests']))
  a=pd.concat(frames,ignore_index=True)
  for scale in [250,500,750]:a[f'q_complete_{scale}']=bh(a[f'p_{scale}'].to_numpy())
  a['naming_identity_applicable']=[applicability(r.panel,r.identity) for r in a.itertuples()]
  a['qualified_complete']=a.partial_rho.abs().ge(.3)&a.LOO_sign_agreement.ge(.8)&a[[f'q_complete_{s}' for s in [250,500,750]]].le(.1).all(axis=1)
  a['full_sign_agrees']=np.sign(a.partial_rho)==np.sign(a.full_data_descriptive_SR)
  a['usable_for_conditional_state_naming']=a.qualified_complete&a.full_sign_agrees&a.naming_identity_applicable
  a.to_csv(dest/'COMPLETE_FAMILY_STATE_ASSOCIATIONS.csv',index=False)
  a.loc[a.usable_for_conditional_state_naming].to_csv(dest/'QUALIFIED_IDENTITY_APPLICABLE_ASSOCIATIONS.csv',index=False)
  decision={'n_original_panels':len(cat),'n_original_panels_eligible':int(cat.eligible_independent_gene_test.sum()),'n_all_tests':len(a),'n_qualified_identity_applicable':int(a.usable_for_conditional_state_naming.sum()),'whole_constructor_publication_accepted':False,'statistical_scope':'Conditional association in this single targeted-gene tissue section, not experimental ancestry or causal cross-lineage influence.'}
  if args.saved:
   expected=pd.read_csv(REFERENCE/'programme_holdout/COMPLETE_FAMILY_STATE_ASSOCIATIONS.csv')
   pd.testing.assert_frame_equal(a,expected,check_dtype=False,check_exact=False,rtol=1e-10,atol=1e-12)
  (dest/'DECISION.json').write_text(json.dumps(decision,indent=2));print(json.dumps(decision,indent=2));print(a.loc[a.usable_for_conditional_state_naming,['count_view','root_id','identity','panel','method','partial_rho']].to_string(index=False));return
 if args.view is None:raise ValueError('Choose count-view worker or complete-family summary.')
 folder=dest/args.view;folder.mkdir(exist_ok=True);obs=pd.read_csv(DATA/'EXACT_CORE_CELL_INPUT.csv',dtype={'cell_name':str});units=pd.read_csv(DATA/'EXACT_STATE_UNITS.csv',dtype={'representative_cell_name':str});mean=sparse.load_npz(DATA/'MEAN_STATE_OPERATOR.npz');rows=obs.raw_row.to_numpy(int);nuc=sparse.load_npz(DATA/'NUCLEAR_Q20_ORIGINAL_CELL_GENE_ORDER.npz')[rows];x=sparse.csr_matrix(raw.X)[rows] if args.view=='WholeCell' else nuc
 cells=pd.read_csv(DATA/'PUBLISHED_CELL_METADATA.csv',dtype={'cell_name':str});meta=pd.read_csv(DATA/'xe1_cells.csv.gz').set_index('cell_id');area=mean@np.log1p(meta.loc[cells.iloc[rows].cell_name.astype(int)].nucleus_area.to_numpy());xy=units[['spatial_x','spatial_y']].to_numpy();retained=genes.get_indexer(sorted(set(genes)-prior));full={}
 for file in (REFERENCE/'ensembles'/args.view).glob('*/FULL_STATE_NODES.csv'):
  rid,identity=file.parent.name.split('_',1);a=pd.read_csv(file);full[rid,identity]={'nodes':a.node_id.to_numpy(int),'tau':a.pseudotime.to_numpy(float),'seeds':np.sort(a.loc[a.is_source_state,'node_id'].to_numpy(int))}
 for r in cat.loc[cat.eligible_independent_gene_test].itertuples():
  file=folder/f'panel_{r.index:02d}.json'
  if file.exists():continue
  held=genes.get_indexer(r.measured_genes.split(';'));train=np.setdiff1d(retained,held);dep=np.maximum(np.asarray(nuc[:,np.setdiff1d(np.arange(raw.n_vars),held)].sum(1)).ravel(),1);value=np.log1p(nuc[:,held].toarray()/dep[:,None]*np.median(dep));z=np.zeros_like(value)
  for identity in obs.identity.unique():
   ids=np.flatnonzero(obs.identity.eq(identity));z[ids]=StandardScaler().fit_transform(value[ids])
  z=np.asarray(mean@z);score=z.mean(1);depth=np.asarray(mean@np.log1p(dep)).ravel();g,_=geometry(x,obs,units,mean,train);items,_=supports(g,units);records=[]
  for key,item in items.items():
   f=fit(g,units,key,item)
   if len(f['nodes'])<20:continue
   original=full[key];np.testing.assert_array_equal(np.sort(f['seeds']),original['seeds']);description=float(spearmanr(original['tau'],score[original['nodes']]).statistic)
   for method,field in [('Multipath','tau'),('Matched_SPT','SPT_tau')]:
    rec=test(f,field,score,z,depth,area,xy,500+int(r.index),extra_nuisance=np.log1p(units.n_raw_cells.to_numpy()));rec.update({'panel':r.program,'count_view':args.view,'root_id':key[0],'identity':key[1],'method':method,'full_data_descriptive_SR':description});records.append(rec)
  file.write_text(json.dumps({'entire_panel_withheld':r.measured_genes.split(';'),'tests':records},indent=2));print(args.mode,args.view,r.program,'complete',flush=True)

if __name__=='__main__':main()
