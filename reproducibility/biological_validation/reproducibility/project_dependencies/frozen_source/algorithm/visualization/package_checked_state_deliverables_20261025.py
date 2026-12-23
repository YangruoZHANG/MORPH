"""Assemble documents/source indexes, not a claim of portable raw-data release."""
import json,hashlib,zipfile,shutil,re
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'outputs/Checked_visualization_suite_20261025';MODEL=ROOT/'outputs/Count_spatial_agreement_states_v70_20261025/ensemble';MAN=OUT/'manuscript'

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
 sections=[MAN/'Construction_Methods.tex',MAN/'Construction_Results.tex',MAN/'Figure_legends.tex']
 # Mechanical assembly of the authored sections into one copyable snippet.
 combined='\n\n'.join(p.read_text(encoding='utf8') for p in sections)
 (MAN/'Construction_Methods_Results_and_Legends.tex').write_text(combined,encoding='utf8')
 depth=0
 for line in combined.splitlines():
  line=re.split(r'(?<!\\)%',line)[0]
  for char in re.sub(r'\\[{}]','',line):
   if char=='{':depth+=1
   elif char=='}':depth-=1
   if depth<0:raise AssertionError('Unbalanced LaTeX braces')
 assert depth==0
 labels=re.findall(r'\\label\{([^}]+)\}',combined);assert len(set(labels))==len(labels)
 refs=re.findall(r'\\ref\{([^}]+)\}',combined);assert set(refs)<=set(labels)
 for stem in ['Figure1_checked_state_forests','Figure2_checked_state_forests','Figure4_checked_state_forests']:assert (OUT/(stem+'.pdf')).is_file()
 sources={
 'current_model':str(MODEL),
 'raw_counts':str(ROOT/'outputs/NicheForest_current_research_freeze_20261024/data/BREAST_ORIGINAL_COUNTS.h5ad'),
 'nuclear_counts':str(ROOT/'outputs/Original_nuclear_molecule_audit_v46_20261024/NUCLEAR_Q20_ORIGINAL_CELL_GENE_ORDER.npz'),
 'fixed_original_metadata':str(ROOT/'outputs/NicheForest_current_research_freeze_20261024/data/PUBLISHED_CELL_METADATA.csv'),
 'fixed_expression_coordinates':str(ROOT/'outputs/NicheForest_current_research_freeze_20261024/data/RAW_CELL_UMAP_COORDINATES.csv'),
 'unchanged_source_cell_roster':str(ROOT/'outputs/Marker_disjoint_lineage_state_forests_v59_20261025/EXACT_OBSERVED_REGIONAL_SOURCE_CELL_CONTRACT.csv'),
 'all_function_tests':str(MODEL/'complete_catalog/COMPLETE_FAMILY_STATE_ASSOCIATIONS.csv'),
 'technical_thinning':str(MODEL/'technical_thinning/EVERY_FOREST_THREE_TECHNICAL_REPEATS.csv'),
 'spatial_only_control':str(ROOT/'outputs/Count_spatial_agreement_spatial_control_v70_20261025/ALL_MOLECULAR_VS_SPATIAL_EFFECTS.csv'),
 'current_development_scores':str(ROOT/'outputs/Count_spatial_agreement_matched_unit_benchmark_v70_20261025/ALL_MATCHED_UNIT_SCORES.csv'),
 'previous_development_scores':str(ROOT/'outputs/Regional_state_matched_unit_benchmark_v66_20261025/ALL_MATCHED_UNIT_SCORES.csv'),
 'native_methods':str(MODEL/'native_methods'),
 'historical_fig3':'Unchanged assets verified by _build/UNCHANGED_FIG3_ASSET_HASHES.json; not current-constructor validation',
 'root_finding_modified':False,'original_scoring_modified':False,
 'biological_claim':'Observed within-identity state organization. R2 clinical direction is an input prior. No experimentally validated ancestry or causal cross-tree influence.',
 'publication_ready_claimed':False,
 'latex_verification':'Balanced braces, internal figure references and figure paths checked. No TeX compilation claimed.'}
 for name,value in sources.items():
  if isinstance(value,str) and value.startswith(str(ROOT)):
   assert Path(value).exists(),name
 (OUT/'source_data/SINGLE_CURRENT_SOURCE_REGISTRY.json').write_text(json.dumps(sources,indent=2),encoding='utf8')
 copies=[MODEL/'complete_catalog/COMPLETE_FAMILY_STATE_ASSOCIATIONS.csv',MODEL/'complete_catalog/EVERY_ORIGINAL_PROGRAM_AND_EXCLUSION.csv',MODEL/'technical_thinning/EVERY_FOREST_THREE_TECHNICAL_REPEATS.csv',Path(sources['spatial_only_control']),Path(sources['current_development_scores'])]
 for f in copies:shutil.copyfile(f,OUT/'source_data'/f.name)
 code=[ROOT/'algorithm/experimental/count_spatial_agreement_kernel_v70_20261025.py',ROOT/'algorithm/validation/audit_checked_state_release_20261025.py',ROOT/'algorithm/visualization/render_checked_state_suite_20261025.py',ROOT/'algorithm/visualization/build_checked_state_pptx_20261025.mjs',Path(__file__)]
 (OUT/'code').mkdir(exist_ok=True)
 for f in code:shutil.copyfile(f,OUT/'code'/f.name)
 final=OUT/'NicheForest_Figures_1_4_checked_with_biology_20261025_v2.pptx';assert final.is_file()
 selected=[*OUT.glob('Figure*.png'),*OUT.glob('Figure*.pdf'),*OUT.glob('Figure*.svg'),final,OUT/'交付说明.md',*MAN.glob('*.tex'),*list((OUT/'panels').glob('*')),*list((OUT/'source_data').glob('*')),*list((OUT/'code').glob('*'))]
 selected=[f for f in selected if f.is_file()];hashes=[{'file':str(f.relative_to(OUT)),'bytes':f.stat().st_size,'sha256':sha(f)} for f in selected]
 index=OUT/'DELIVERY_SHA256.json';index.write_text(json.dumps(hashes,indent=2),encoding='utf8')
 archive=OUT/'Checked_Figures_PPTX_LaTeX_and_SourceTables_20261025.zip'
 with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
  for f in selected+[index]:z.write(f,arcname=str(f.relative_to(OUT)))
 with zipfile.ZipFile(archive) as z:assert z.testzip() is None
 print(json.dumps({'delivered_files':len(hashes),'archive':str(archive),'archive_bytes':archive.stat().st_size,'all_source_paths_exist':True,'latex_structural_checks':True,'full_raw_data_portable_reproduction_package':False},indent=2))

if __name__=='__main__':main()
