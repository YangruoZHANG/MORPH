"""Pre-existing secondary programs, with identity-prior genes separated out.

No favorable new genes are added: take every existing v16 secondary panel,
record all removals/insufficient/duplicate panels, and test each >=3-gene
nonidentity remainder while withholding its ENTIRE original parent panel.
"""
import os,sys,json,argparse
from pathlib import Path
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='2'
ROOT=Path(__file__).resolve().parents[2]
for p in ['algorithm/validation','algorithm/experimental']:sys.path.insert(0,str(ROOT/p))
import numpy as np
import pandas as pd
import anndata as ad
from scipy import sparse
from scipy.stats import spearmanr
from sklearn.preprocessing import StandardScaler
from cell_resolved_multipath_v14_20261023 import support_sets
from root_region_state_forest_v5_20261023 import bh
from validate_niche_programs_v16_20261024 import EXTRA
from rebuild_nuclear_supported_cores_v51_20261024 import make_graph,test,fit_identity,configure_identity_feature_columns,IDENTITY,PANELS,MARKER_DISJOINT,ALL_IDENTITIES
BASE=ROOT/'outputs/NicheForest_current_research_freeze_20261024'
CORE=ROOT/('outputs/Marker_disjoint_lineage_state_forests_v59_20261025' if MARKER_DISJOINT else 'outputs/All_lineage_nuclear_supported_cores_v57_20261025')
PRIMARY=ROOT/('outputs/Marker_disjoint_full_catalog_v60_20261025' if MARKER_DISJOINT else 'outputs/All_lineage_core_full_catalog_v58_20261025')
OUT=CORE/'complete_function_evidence'
APPLICABLE={'LUMINAL_IDENTITY':['Malignant_epithelial','Myoepithelial'],'BASAL_IDENTITY':['Malignant_epithelial','Myoepithelial'],'EPITHELIAL_JUNCTION':['Malignant_epithelial','Myoepithelial'],'SECRETORY_B':['B_cell'],'NAIVE_B_ASSOCIATED':['B_cell'],'B_CELL_IDENTITY':['B_cell'],'STROMAL_REMODELLING':['Stromal','Perivascular'],'CONTRACTILE_STATE':['Stromal','Perivascular','Myoepithelial'],'INFLAMMATORY_MACROPHAGE':['Macrophage','Dendritic'],'C1Q_MRC1_MACROPHAGE':['Macrophage','Dendritic']}

def build_catalog(genes):
 prior=set(sum(IDENTITY.values(),[]));duplicates={frozenset(g) for g in PANELS.values()};rows=[]
 for index,(name,original) in enumerate(EXTRA.items()):
  parent=sorted(set(original)&set(genes));remainder=sorted(set(parent)-prior);eligible=len(remainder)>=3 and frozenset(remainder) not in duplicates
  rows.append({'index':index,'parent_program':name,'program':'secondary_nonidentity_remainder::'+name,'entire_parent_panel_withheld':';'.join(parent),'nonidentity_score_genes':';'.join(remainder),'removed_identity_prior_genes':';'.join(sorted(set(parent)&prior)),'n_score_genes':len(remainder),'eligible':eligible,'exclusion_reason':'fewer than3 nonidentity genes' if len(remainder)<3 else 'duplicate of prespecified mechanism panel' if frozenset(remainder) in duplicates else '','identity_applicability_for_naming':';'.join(APPLICABLE[name])})
 return pd.DataFrame(rows)

def summarize(cat):
 primary=pd.read_csv(PRIMARY/'COMPLETE_FAMILY_NUCLEAR_FUNCTION_TESTS.csv');primary['program_role']=np.where(primary.evidence_family.eq('original_catalog'),'original_catalog','mechanism_panel');frames=[primary]
 for view in ['WholeCell','Nuclear']:
  for r in cat.loc[cat.eligible].itertuples():
   file=OUT/view/f'panel_{r.index:02d}.json'
   if not file.exists():raise RuntimeError(f'Cannot emit complete-family evidence: missing {file}')
   frame=pd.DataFrame(json.loads(file.read_text())['tests']);frame['program_role']='secondary_nonidentity_remainder';frames.append(frame)
 a=pd.concat(frames,ignore_index=True)
 for scale in [250,500,750]:a[f'q_complete_{scale}']=bh(a[f'p_{scale}'].to_numpy())
 a['qualified_complete']=a.partial_rho.abs().ge(.3)&a.LOO_sign_agreement.ge(.8)&a[[f'q_complete_{s}' for s in [250,500,750]]].le(.1).all(axis=1);a['full_sign_agrees']=np.sign(a.partial_rho)==np.sign(a.full_data_descriptive_SR);a['naming_identity_applicable']=a.naming_identity_applicable.fillna(True);a['usable_for_state_naming_complete']=a.qualified_complete&a.full_sign_agrees&a.naming_identity_applicable;a.to_csv(OUT/'COMPLETE_PRIMARY_SECONDARY_AND_MECHANISM_FAMILY.csv',index=False);a.loc[a.usable_for_state_naming_complete].to_csv(OUT/'QUALIFIED_INTRINSIC_STATE_ASSOCIATIONS.csv',index=False)
 decision={'n_all_tests':len(a),'n_qualified_identity_applicable_state_associations':int(a.usable_for_state_naming_complete.sum()),'all_remainders_derived_from_original_secondary_catalog':True,'no_genes_added_to_obtain_favorable_results':True,'all_identity_gene_removals_exclusions_and_duplicates_recorded':True,'whole_constructor_publication_accepted':False,'independent_celltype_truth_or_cell_ancestry_proven':False,'original_root_finding_scoring_and_fig3_modified':False};(OUT/'DECISION.json').write_text(json.dumps(decision,indent=2));print(json.dumps(decision,indent=2));print(a.loc[a.usable_for_state_naming_complete,['count_view','root_id','identity','panel','method','partial_rho']].to_string(index=False),flush=True)

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--view',choices=['WholeCell','Nuclear']);parser.add_argument('--summarize',action='store_true');args=parser.parse_args();assert ALL_IDENTITIES,'Run with the registered all-identity core configuration.';OUT.mkdir(parents=True,exist_ok=True);raw=ad.read_h5ad(BASE/'data/BREAST_ORIGINAL_COUNTS.h5ad');genes=pd.Index(raw.var_names);configure_identity_feature_columns(genes);cat=build_catalog(genes);cat.to_csv(OUT/'LOCKED_REMAINDER_CATALOG_EXCLUSIONS_AND_APPLICABILITY.csv',index=False)
 protocol={'scope':'All pre-existing secondary panels from v16, not new hand-picked gene sets.','identity_separation':'Score only the nonidentity remainder,>=3 measured genes, but withhold the ENTIRE original parent panel before normalization/geometry/support/order. Removed markers, excluded insufficient panels and duplicate gene sets are all listed. A remainder is not falsely called the full original program.','statistics':'Same source/identity/area/depth/spatial-block controls as the core experiment. Complete final BH includes EVERY eligible original-catalog, mechanism and remainder test in both views/methods/all roots and identities. No partial-family q-values.','interpretation':'Nuclear gene-state associations conditional on supplied identities and regional root anchors. Cell-type-inapplicable signatures are retained diagnostically but cannot name that lineage or imply cell conversion.','root_contract':'Actual source-cell IDs must match the full-fit roster, including clinical-stage source selection in epithelial cells.','no_paper_artifact_overwrite':True};(OUT/'PROTOCOL.json').write_text(json.dumps(protocol,indent=2))
 if args.summarize:summarize(cat);return
 if args.view is None:raise ValueError('Choose a count view or complete-family summary.')
 dest=OUT/args.view;dest.mkdir(exist_ok=True);obs=pd.read_csv(CORE/'EXACT_CORE_CELL_INPUT.csv',dtype={'cell_name':str});rows=obs.raw_row.to_numpy(int);nuc=sparse.load_npz(ROOT/'outputs/Original_nuclear_molecule_audit_v46_20261024/NUCLEAR_Q20_ORIGINAL_CELL_GENE_ORDER.npz')[rows];x=sparse.csr_matrix(raw.X)[rows] if args.view=='WholeCell' else nuc;xy=obs[['spatial_x','spatial_y']].to_numpy();cells=pd.read_csv(BASE/'data/PUBLISHED_CELL_METADATA.csv',dtype={'cell_name':str});metadata=pd.read_csv(ROOT/'data/external_prior_knowledge/breast_original_study_reference/xe1_cells.csv.gz').set_index('cell_id');area=metadata.loc[cells.iloc[rows].cell_name.astype(int)].nucleus_area.to_numpy();roots=pd.read_csv(BASE/'data/CANONICAL_SPATIAL_ANCHORS.csv');full={}
 for file in (CORE/args.view).glob('*/FULL_NODE_ASSIGNMENTS.csv'):
  rid,identity=file.parent.name.split('_',1);f=pd.read_csv(file);full[rid,identity]={'nodes':f.node_id.to_numpy(int),'tau':f.pseudotime.to_numpy(float),'seeds':np.sort(f.loc[f.is_regional_source,'node_id'].to_numpy(int))}
 for r in cat.loc[cat.eligible].itertuples():
  file=dest/f'panel_{r.index:02d}.json'
  if file.exists():print(args.view,r.program,'existing completed checkpoint retained',flush=True);continue
  target=genes.get_indexer(r.nonidentity_score_genes.split(';'));exclude=genes.get_indexer(r.entire_parent_panel_withheld.split(';'));train=np.setdiff1d(np.arange(raw.n_vars),exclude);depth=np.maximum(np.asarray(nuc[:,train].sum(1)).ravel(),1);value=np.log1p(nuc[:,target].toarray()/depth[:,None]*np.median(depth));z=np.zeros_like(value)
  for identity in obs.identity.unique():
   ix=np.flatnonzero(obs.identity.eq(identity));z[ix]=StandardScaler().fit_transform(value[ix])
  score=z.mean(1);g=make_graph(x,obs,train);supports,_=support_sets(g,obs,roots);result=[]
  for key,item in supports.items():
   fit=fit_identity(g,obs,key,item)
   if fit is None or len(fit['nodes'])<20:continue
   rid,identity=key;f=full[key];np.testing.assert_array_equal(np.sort(fit['seeds']),f['seeds']);description=float(spearmanr(f['tau'],score[f['nodes']]).statistic)
   for method,field in [('Multipath','tau'),('Matched_SPT','SPT_tau')]:
    rec=test(fit,field,score,z,depth,area,xy,200+int(r.index));rec.update({'panel':r.program,'count_view':args.view,'root_id':rid,'identity':identity,'method':method,'full_data_descriptive_SR':description,'naming_identity_applicable':identity in r.identity_applicability_for_naming.split(';')});result.append(rec)
  file.write_text(json.dumps({'parent_program':r.parent_program,'entire_parent_panel_excluded_from_features':r.entire_parent_panel_withheld.split(';'),'scored_nonidentity_genes':r.nonidentity_score_genes.split(';'),'actual_source_roster_verified':True,'tests':result},indent=2));print(args.view,r.program,'all-lineage held-out nuclear checks complete',flush=True)
 print(args.view,'all registered remainders complete; final q-values not emitted by worker.',flush=True)

if __name__=='__main__':main()
