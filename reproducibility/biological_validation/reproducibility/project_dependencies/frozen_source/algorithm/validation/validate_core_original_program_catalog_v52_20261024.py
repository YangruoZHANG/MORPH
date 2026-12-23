"""Full original program-catalog follow-up on nuclear-supported identity cores.

Panel workers write no partial-family q-values. A separate complete-family
summary includes the four already-declared mechanistic panels and both count
views/constructors, to prevent favorable-program-only reporting.
"""
import os,sys,json,argparse,hashlib
from pathlib import Path
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='2'
ROOT=Path(__file__).resolve().parents[2]
for p in ['algorithm/experimental','algorithm/validation']:sys.path.insert(0,str(ROOT/p))
import numpy as np
import pandas as pd
import anndata as ad
from scipy import sparse
from scipy.stats import spearmanr
from sklearn.preprocessing import StandardScaler
from cell_resolved_multipath_v14_20261023 import support_sets,constructors
from root_region_state_forest_v5_20261023 import bh
from rebuild_nuclear_supported_cores_v51_20261024 import make_graph,test,fit_identity,configure_identity_feature_columns,IDENTITY,PANELS,MULTIFAMILY,ALL_IDENTITIES,MARKER_DISJOINT
BASE=ROOT/'outputs/NicheForest_current_research_freeze_20261024'
CORE=ROOT/'outputs/Nuclear_supported_identity_cores_v51_20261024'
OUT=ROOT/'outputs/Nuclear_core_full_catalog_v52_20261024'
if MULTIFAMILY:
 CORE=ROOT/'outputs/Multifamily_supported_identity_cores_v55_20261024'
 OUT=ROOT/'outputs/Multifamily_core_full_catalog_v56_20261024'
if ALL_IDENTITIES:
 CORE=ROOT/'outputs/All_lineage_nuclear_supported_cores_v57_20261025'
 OUT=ROOT/'outputs/All_lineage_core_full_catalog_v58_20261025'
if MARKER_DISJOINT:
 CORE=ROOT/'outputs/Marker_disjoint_lineage_state_forests_v59_20261025'
 OUT=ROOT/'outputs/Marker_disjoint_full_catalog_v60_20261025'

def catalog(genes):
 original=pd.read_csv(ROOT/'outputs/Count_aware_state_forest_v6_20261023/PROGRAM_CATALOG.csv');marker=set(sum(IDENTITY.values(),[]));rows=[]
 for index,r in original.iterrows():
  measured=sorted(set(str(r.panel_genes).split(';'))&set(genes));overlap=sorted(set(measured)&marker);rows.append({'index':int(index),'program':str(r.family)+'::'+str(r.gene_set),'measured_genes':';'.join(measured),'n_measured_genes':len(measured),'nuclear_identity_prior_overlap':';'.join(overlap),'eligible_independent_gene_test':len(measured)>=3 and not overlap,'exclusion_reason':'identity-prior overlap' if overlap else 'fewer than3 measured genes' if len(measured)<3 else ''})
 return pd.DataFrame(rows)

def summarize(cat):
 frames=[];expected=cat.loc[cat.eligible_independent_gene_test]
 for view in ['WholeCell','Nuclear']:
  for r in expected.itertuples():
   path=OUT/view/f'panel_{r.index:02d}.json'
   if not path.exists():raise RuntimeError(f'Complete-family summary blocked: missing {path}')
   record=json.loads(path.read_text());frame=pd.DataFrame(record['tests']);frame['panel']=r.program;frame['evidence_family']='original_catalog';frames.append(frame)
 secondary=pd.read_csv(CORE/'ALL_NUCLEAR_FUNCTION_TESTS.csv');secondary['evidence_family']='prespecified_mechanism_panels';frames.append(secondary)
 a=pd.concat(frames,ignore_index=True)
 for scale in [250,500,750]:a[f'q_joint_{scale}']=bh(a[f'p_{scale}'].to_numpy())
 a['qualified_joint']=a.partial_rho.abs().ge(.3)&a.LOO_sign_agreement.ge(.8)&a[[f'q_joint_{scale}' for scale in [250,500,750]]].le(.1).all(axis=1);a['full_sign_agrees']=np.sign(a.partial_rho)==np.sign(a.full_data_descriptive_SR);a['usable_for_state_naming_joint']=a.qualified_joint&a.full_sign_agrees;a.to_csv(OUT/'COMPLETE_FAMILY_NUCLEAR_FUNCTION_TESTS.csv',index=False);a.loc[a.usable_for_state_naming_joint].to_csv(OUT/'QUALIFIED_CONDITIONAL_STATE_ASSOCIATIONS.csv',index=False)
 decision={'original_catalog_panels':len(cat),'original_panels_withheld_from_independent_claims':int((~cat.eligible_independent_gene_test).sum()),'independent_original_panels_tested_in_both_views':len(expected),'total_tests_including_all_views_roots_identities_methods_and_mechanism_panels':len(a),'n_qualified_state_associations':int(a.usable_for_state_naming_joint.sum()),'whole_constructor_publication_accepted':False,'nuclear_identity_eligibility_prior_is_independent_celltype_validation':False,'biological_lineage_or_causal_tumor_influence_proven':False,'figures_pptx_latex_and_fig3_modified':False};(OUT/'DECISION.json').write_text(json.dumps(decision,indent=2));print(json.dumps(decision,indent=2));print(a.loc[a.usable_for_state_naming_joint,['count_view','root_id','identity','panel','method','partial_rho']].to_string(index=False),flush=True)

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--view',choices=['WholeCell','Nuclear']);parser.add_argument('--summarize',action='store_true');args=parser.parse_args();OUT.mkdir(parents=True,exist_ok=True);raw=ad.read_h5ad(BASE/'data/BREAST_ORIGINAL_COUNTS.h5ad');genes=pd.Index(raw.var_names);cat=catalog(genes);cat.to_csv(OUT/'LOCKED_ORIGINAL_PANEL_CATALOG_AND_EXCLUSIONS.csv',index=False)
 protocol={'scope':'Complete original program-catalog follow-up, not an unconstrained search for favorable new panels. Same nuclear-supported T/stromal cells, geometry, roots, source rules, models and statistic as the declared v51 mechanism test.','exclusions':'Skip independent significance claims for any original panel overlapping any of the9 nuclear identity-gating genes, or with fewer than3 measured genes. Every original panel/exclusion retained in the locked catalog. Do not silently remove overlapping genes and rename the old panel.','counts':'Primary functional response is nucleus-overlapping measured-gene activity; whole-cell versus nucleus feature views are explicit. Every tested panel excluded from all inference features before any normalization/PCA/candidate/support/order step.','family':'Final BH jointly over ALL eligible original panels plus ALL4 prespecified mechanism panels, both feature views, both methods, all eligible roots and identities, separately per block scale. Workers emit no partial q-values.','sources':'Assert actual regional source-cell IDs unchanged across full and held-panel fits within the new QC population. This source contract is not the old P6 single-founder contract.','interpretation':'Conditional program-state associations in measured genes; not genome-wide GSEA, independent celltyping truth, cell conversion, migration or causal promotion/inhibition.','original_root_and_scoring_protection':'Selected-root CSV and original scorer remain unchanged.'};(OUT/'PROTOCOL.json').write_text(json.dumps(protocol,indent=2))
 configure_identity_feature_columns(genes)
 if MARKER_DISJOINT:
  protocol['identity_function_separation']='All27 identity-prior genes excluded from every full/held-panel trajectory geometry; no marked identity gene can drive the state order.'
  (OUT/'PROTOCOL.json').write_text(json.dumps(protocol,indent=2))
 if args.summarize:summarize(cat);return
 if args.view is None:raise ValueError('Choose a count-view worker or complete-family summary.')
 dest=OUT/args.view;dest.mkdir(exist_ok=True);obs=pd.read_csv(CORE/'EXACT_CORE_CELL_INPUT.csv',dtype={'cell_name':str});rows=obs.raw_row.to_numpy(int);nuc=sparse.load_npz(ROOT/'outputs/Original_nuclear_molecule_audit_v46_20261024/NUCLEAR_Q20_ORIGINAL_CELL_GENE_ORDER.npz')[rows];x=sparse.csr_matrix(raw.X)[rows] if args.view=='WholeCell' else nuc;xy=obs[['spatial_x','spatial_y']].to_numpy();cells=pd.read_csv(BASE/'data/PUBLISHED_CELL_METADATA.csv',dtype={'cell_name':str});metadata=pd.read_csv(ROOT/'data/external_prior_knowledge/breast_original_study_reference/xe1_cells.csv.gz').set_index('cell_id');area=metadata.loc[cells.iloc[rows].cell_name.astype(int)].nucleus_area.to_numpy();roots=pd.read_csv(BASE/'data/CANONICAL_SPATIAL_ANCHORS.csv');sourceaudit=pd.read_csv(CORE/'ALL_REAPPLIED_REGIONAL_SOURCE_AUDITS.csv');sourceaudit=sourceaudit.loc[sourceaudit.count_view.eq(args.view)].set_index(['root_id','identity']);full={}
 for file in (CORE/args.view).glob('*/FULL_NODE_ASSIGNMENTS.csv'):
  rid,identity=file.parent.name.split('_',1);f=pd.read_csv(file);full[rid,identity]={'nodes':f.node_id.to_numpy(int),'tau':f.pseudotime.to_numpy(float)}
 for r in cat.loc[cat.eligible_independent_gene_test].itertuples():
  path=dest/f'panel_{r.index:02d}.json'
  if path.exists():print(args.view,r.program,'existing complete checkpoint retained',flush=True);continue
  target=np.array([genes.get_loc(g) for g in r.measured_genes.split(';')]);train=np.setdiff1d(np.arange(raw.n_vars),target);depth=np.maximum(np.asarray(nuc[:,train].sum(1)).ravel(),1);value=np.log1p(nuc[:,target].toarray()/depth[:,None]*np.median(depth));z=np.zeros_like(value)
  for identity in obs.identity.unique():
   ix=np.flatnonzero(obs.identity.eq(identity));z[ix]=StandardScaler().fit_transform(value[ix])
  score=z.mean(1);g=make_graph(x,obs,train);supports,source=support_sets(g,obs,roots)
  for row in source.itertuples():
   declared=sourceaudit.loc[row.root_id,row.identity]
   def normalized_ids(value):
    if pd.isna(value) or str(value)=='':return ()
    return tuple(sorted(map(int,str(value).split(';'))))
   assert int(row.n_seeds)==int(declared.n_seeds) and normalized_ids(row.seed_ids)==normalized_ids(declared.seed_ids),'Heldout panel altered actual source IDs/counts (not merely empty CSV serialization).'
  result=[]
  for key,item in supports.items():
   fit=fit_identity(g,obs,key,item)
   if fit is None:continue
   if len(fit['nodes'])<20:continue
   rid,identity=key;f=full[key];description=float(spearmanr(f['tau'],score[f['nodes']]).statistic)
   for method,field in [('Multipath','tau'),('Matched_SPT','SPT_tau')]:
    record=test(fit,field,score,z,depth,area,xy,100+int(r.index));record.update({'panel':r.program,'count_view':args.view,'root_id':rid,'identity':identity,'method':method,'full_data_descriptive_SR':description});result.append(record)
  path.write_text(json.dumps({'index':int(r.index),'program':r.program,'entire_withheld_panel_genes':r.measured_genes.split(';'),'nuclear_identity_gene_overlap':[],'actual_regional_source_roster_verified':True,'tests':result},indent=2));print(args.view,r.program,'complete held-panel checks',flush=True)
 print(args.view,'all eligible original panels complete; no worker q-values emitted',flush=True)

if __name__=='__main__':main()
