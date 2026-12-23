from common import *
import shutil,importlib.metadata,platform
def main():
 D=O/'statistical_inputs';D.mkdir(exist_ok=True);mapping={};records=[]
 def copy(src,dst):
  dst.parent.mkdir(parents=True,exist_ok=True)
  if src.resolve()!=dst.resolve():shutil.copy2(src,dst)
  records.append(dict(source=str(src.relative_to(R)),packaged_input=str(dst.relative_to(O)),bytes=dst.stat().st_size,sha256=sha(dst)))
 for c in COHORTS:
  for name in ['FULL_STATE_NODES.csv','FULL_STATE_EDGES.csv']:copy(P[c].with_name(name),D/'cohorts'/c/name)
  mapping[c]=f'cohorts/{c}/FULL_STATE_NODES.csv'
  copy(B/f'cross_method_benchmark/exploratory/{c}/method_state_orders.csv',D/f'base/cross_method_benchmark/exploratory/{c}/method_state_orders.csv')
 for key in ['catalog','fig6_program_scores','go_catalog','reactome_catalog']:
  dst=D/'definitions'/P[key].name;copy(P[key],dst);mapping[key]=str(dst.relative_to(D)).replace('\\','/')
 for name in ['target_states.parquet','state_expression_Nuclear.npz','state_expression_WholeCell.npz']:copy(B/'data'/name,D/'base/data'/name)
 copy(B/'malignant_followup/dataset_programme_summary.csv',D/'base/malignant_followup/dataset_programme_summary.csv')
 copy(A/'internal_gene_effects.csv',D/'prior_audit/internal_gene_effects.csv')
 # Original read-only interface helpers are preserved verbatim; no core solver included or modified.
 for name in ['run_all.py','normalize_temporal.py']:
  copy(R/'validation/external_biology'/name,O/'vendor'/name)
 (D/'input_map.json').write_text(json.dumps(mapping,indent=2),encoding='utf-8');save(records,'STATISTICAL_INPUT_SOURCE_MANIFEST.csv')
 packages=['numpy','pandas','scipy','matplotlib','scikit-learn','anndata','h5py','pyarrow','requests','beautifulsoup4','pypdf','pillow','tabulate'];versions={k:importlib.metadata.version(k) for k in packages}
 (O/'requirements.txt').write_text('\n'.join(f'{k}=={v}' for k,v in versions.items())+'\n',encoding='utf-8');(O/'RUNTIME_ENVIRONMENT.json').write_text(json.dumps(dict(python=sys.version,platform=platform.platform(),packages=versions),indent=2),encoding='utf-8');print('Portable numerical inputs prepared',len(records),'source files')
if __name__=='__main__':main()
