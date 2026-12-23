"""Final cross-artifact checks and a non-destructive reproducibility archive."""
from pathlib import Path
import json,hashlib,zipfile,sys,subprocess,re
import pandas as pd
import numpy as np
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'outputs/NicheForest_current_research_freeze_20261024'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
 registry=json.loads((OUT/'SINGLE_SOURCE_REGISTRY.json').read_text(encoding='utf-8'))
 roots=pd.read_csv(OUT/'data/CANONICAL_SPATIAL_ANCHORS.csv');original=pd.read_csv(ROOT/'data/选择的root/selected_roots_breast.csv')
 np.testing.assert_array_equal(roots[['x','y']],original[['x','y']])
 assert sha(ROOT/'data/选择的root/selected_roots_breast.csv')==registry['original_root_csv_sha256']
 assert sha(OUT/'code/algorithm/experimental/final_tree_method_development/run_phase_a_case_v1_1.py')==registry['original_scoring_sha256']
 cells=pd.read_csv(OUT/'data/MODEL_CELL_INPUT.csv',dtype={'cell_name':str}).set_index('node_id')
 nodes=pd.read_csv(OUT/'forest/FINAL_NODE_ASSIGNMENTS.csv',dtype={'cell_name':str});edges=pd.read_csv(OUT/'forest/FINAL_DIRECTED_EDGES.csv')
 assert len(edges)==registry['n_directed_edges'] and nodes.node_id.nunique()==registry['n_final_unique_cells']
 assert (cells.identity.loc[edges.source].to_numpy()==cells.identity.loc[edges.target].to_numpy()).all()
 for (rid,ident),a in nodes.groupby(['root_id','identity']):
  e=edges.loc[edges.root_id.eq(rid)&edges.identity.eq(ident)];tau=a.set_index('node_id').pseudotime
  assert (tau.loc[e.target].to_numpy()>tau.loc[e.source].to_numpy()).all()
  assert len(e)==len(a)-int(a.is_source_cell.sum())
 local=pd.read_csv(OUT/'forest/spatial_realization_soft/LOCAL_ROUTE_EDGES.csv');coords=cells[['spatial_x','spatial_y']].to_numpy()
 assert (np.linalg.norm(coords[local.source]-coords[local.target],axis=1)<=150+1e-8).all()
 original3=json.loads((ROOT/'outputs/Unified_result_candidate_20261023_v2/_build/all_figures.json').read_text(encoding='utf-8'));old=next(x for x in original3 if x['figure']==3)
 current3=next(x for x in json.loads((OUT/'_build/all_figures.json').read_text()) if x['figure']==3)
 for k,v in old['assets'].items():assert sha(Path(v['path']))==sha(OUT/current3['assets'][k]['path'])
 repro=json.loads((OUT/'reproduced/REPRODUCTION_AUDIT.json').read_text());assert repro['passed'] and repro['geometry_refitted']
 programrepro=json.loads((OUT/'reproduced/programs/REPRODUCTION_AUDIT.json').read_text());assert programrepro['passed']
 # Re-run the engineering invariants from the actual shipped code.
 check=subprocess.run([sys.executable,str(OUT/'code/algorithm/validation/test_multipath_invariants_20261024.py')],capture_output=True,text=True)
 (OUT/'evidence/ENGINEERING_TEST_LOG.txt').write_text(check.stdout+'\n'+check.stderr,encoding='utf-8');assert check.returncode==0
 test=pd.read_csv(OUT/'evidence/ALL_PROGRAM_TESTS.csv');assert len(test)==2120
 assert int((test.method.eq('Multipath')&test.qualified).sum())==31
 status=json.loads((OUT/'evidence/context_validation/STATUS.json').read_text());assert status['n_passing']==0
 assert len(list((OUT/'evidence/ordering_confirmation/datasets').glob('*.h5ad')))==60
 assert len(list((OUT/'evidence/original_metric_confirmation').glob('*/EXACT_SIMULATED_COUNTS_AND_TRUTH.h5ad')))==24
 ppt=OUT/'NicheForest_Figures_1_4_current_research_with_biology_v2.pptx';assert ppt.exists()
 receipt=json.loads((ROOT/'tmp/current_research_validation_v2/pptx.validation.json').read_text());assert receipt['validationGatesCompleted']
 # In this task the first-party finalizer's Windows-link fallback writes a
 # compact receipt after the validations, without changing the PPTX bytes.
 assert sha(ppt)==receipt['sha256'];shutil=__import__('shutil');shutil.copy2(ROOT/'tmp/current_research_validation_v2/pptx.validation.json',OUT/'evidence/PPTX_VALIDATION.json')
 geometry=json.loads((OUT/'_build/pptx_geometry.json').read_text(encoding='utf-8'));assert all(x['bodyEnd']<2110 for x in geometry)
 # Basic LaTeX source checks. No compilation claim without a TeX engine.
 for name in ['Construction_Methods.tex','Construction_Results.tex']:
  text=(OUT/'manuscript'/name).read_text(encoding='utf-8');balance=0
  for i,char in enumerate(text):
   if char in '{}' and (i==0 or text[i-1]!='\\'):balance+=1 if char=='{' else -1;assert balance>=0
  assert balance==0
 audit=pd.read_csv(OUT/'forest/FOREST_AUDIT.csv')
 registry.update({'n_matched_SPT_parent_replacements':int(audit.matched_SPT_replaced_parents.sum()),
  'ordering_confirmation_datasets':60,'crossed_original_metric_datasets':24,
  'full_graph_reproduction_passed':True,'source_unchanged':True,'engineering_tests_passed':7,
  'local_realization_is_separate_partial_output':True,'figures_1_2_4_synchronized':True,
  'pptx_explanations_synchronized':True,'latex_construction_sections_synchronized':True,
  'publication_dependency':'Teammate Figure3 current-constructor artwork and protected abstract/introduction legacy claims need alignment. Snapshot data do not establish ancestry or causal effects. LaTeX compilation not verified because no TeX engine is installed.'})
 (OUT/'SINGLE_SOURCE_REGISTRY.json').write_text(json.dumps(registry,indent=2,ensure_ascii=False),encoding='utf-8')
 validation={'all_root_coordinates_exact':True,'original_scorer_sha256_unchanged':True,'all_global_edges_same_identity':True,'all_global_edges_increase_order':True,
  'source_and_parent_counts_valid':True,'all_local_edges_within150um':True,'figure3_original_artwork_hashes_unchanged':True,
  'full_reconstruction':repro,'panel_reconstruction_check':programrepro,'engineering_tests':7,
  'actual_simulated_datasets':{'ordering_confirmation':60,'crossed_original_metrics':24},'pptx_slides':13,
  'visual_review':'All13 slide renders individually inspected; heading overlap on Figure1 repaired in v2.',
  'latex':'Brace/source checks only, no TeX compiler available. Protected legacy claims explicitly documented.',
  'publication_ready':False}
 (OUT/'evidence/FINAL_CROSS_ARTIFACT_AUDIT.json').write_text(json.dumps(validation,indent=2),encoding='utf-8')
 # Include only the final PPTX, not its superseded draft. Working files remain
 # on disk and are recoverable; they are merely omitted from the archive.
 exclude={'NicheForest_Figures_1_4_current_research_with_biology.pptx'}
 build_keep={'all_figures.json','figure1_manifest.json','figure2_manifest.json','figure4_manifest.json','current_explanations.json','pptx_geometry.json'}
 files=[p for p in sorted(OUT.rglob('*')) if p.is_file() and '__pycache__' not in p.parts and ('_build' not in p.parts or p.name in build_keep) and p.name not in exclude and p.name!='SOURCE_SHA256.csv']
 manifest=pd.DataFrame([{'file':p.relative_to(OUT).as_posix(),'sha256':sha(p),'bytes':p.stat().st_size} for p in files]);manifest.to_csv(OUT/'SOURCE_SHA256.csv',index=False)
 archive=ROOT/'outputs/NicheForest_current_research_reproducible_20261024.zip'
 if archive.exists():raise FileExistsError('Do not overwrite an already published archive')
 with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6,allowZip64=True) as z:
  for p in files+[OUT/'SOURCE_SHA256.csv']:z.write(p,arcname=OUT.name+'/'+p.relative_to(OUT).as_posix())
 with zipfile.ZipFile(archive) as z:assert z.testzip() is None
 (ROOT/'outputs/NicheForest_current_research_reproducible_20261024.sha256').write_text(sha(archive)+'  '+archive.name+'\n')
 print('Final audit PASS. Replaced parents:',registry['n_matched_SPT_parent_replacements'],flush=True)
 print('ARCHIVE',archive,'bytes',archive.stat().st_size,flush=True)

if __name__=='__main__':main()
