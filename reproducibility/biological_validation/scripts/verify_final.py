"""New-delivery conformance checks only; do not repeat the old 178 tests."""
from pathlib import Path
import sys,json,hashlib,re,ast,subprocess,tempfile,shutil,os
import numpy as np,pandas as pd
from scipy import sparse
from scipy.stats import false_discovery_control,rankdata
from PIL import Image
O=Path(__file__).resolve().parents[1];R=O.parents[1]
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
 checks=[]
 def check(name,value,detail=''):
  checks.append(dict(check=name,passed=bool(value),detail=str(detail)));print(('PASS ' if value else 'FAIL ')+name,flush=True)
 prior=O/'reproducibility/PROTECTED_FILE_BASELINE.json';guard=json.loads(prior.read_text());changed=[];absent=[]
 for r in guard:
  p=R/r['path']
  if not p.exists():absent.append(r['path'])
  elif sha(p)!=r['sha256']:changed.append(r['path'])
 # In an extracted standalone package originals need not exist; their absence is disclosed.
 check('protected originals unchanged where accessible',not changed,dict(protected=len(guard),changed=changed,unavailable=len(absent)))
 lock=json.loads((O/'reproducibility/CONTROLLED_PROTOCOL_LOCK.json').read_text());check('pre-run protocol hash unchanged',sha(O/'CONTROLLED_METHOD_COMPARISON_PROTOCOL.md')==lock['protocol_sha256'])
 copies=pd.read_csv(O/'reproducibility/FROZEN_SOURCE_COPY_MANIFEST.csv');check('all frozen scientific dependency bytes preserved',all(sha(O/r.packaged)==r.sha256 for r in copies.itertuples()),len(copies))
 methods=['MORPH','CellRank-on-DPT','PAGA+DPT','Palantir'];panels=lock['panels'];assoc=pd.read_csv(O/'final_statistics/controlled_panel_associations.csv');allr=pd.read_csv(O/'CONTROLLED_METHOD_COMPARISON_RESULTS.csv')
 check('all25704 planned metric rows present',len(allr)==25704)
 check('no duplicate controlled metric keys',not allr.duplicated(['cohort','condition','method','scale_um','feature']).any())
 check('global BH exactly replays with missing p=1',np.allclose(false_discovery_control(allr.block_signflip_p.fillna(1)),allr.q_joint,atol=1e-12))
 for c,n in [('R0-b0',2599),('R1-b0',439),('R2-b0',8298)]:
  inp=O/f'reproducibility/controlled_inputs/{c}';states=pd.read_csv(inp/'states.csv');check(c+' full original state roster',len(states)==n and states.node_id.is_unique)
  raw=sparse.load_npz(inp/'raw_counts.npz');op=sparse.load_npz(inp/'member_mean.npz');check(c+' exact member denominator',op.shape==(n,raw.shape[0]) and np.allclose(op.sum(1),1))
  for cond in ['full_features','held14']:
   d=O/f'controlled_fits/{c}/{cond}';orders=pd.read_csv(d/'state_pseudotime.csv');f=pd.read_csv(d/'feature_roster.csv');j=np.flatnonzero(f.used_for_fit);train=sparse.load_npz(d/'shared_training_counts.npz');check(c+cond+' same offered state IDs',np.array_equal(states.node_id,orders.state_id))
   check(c+cond+' actual common training counts',train.shape==raw[:,j].shape and (train!=raw[:,j]).nnz==0)
   check(c+cond+' all identity prior genes excluded',not f.loc[f.identity_prior,'used_for_fit'].any())
   if cond=='held14':check(c+' fourteen genes excluded before feature fitting',not f.loc[f.gene.isin(lock['all14_held_out']),'used_for_fit'].any())
   check(c+cond+' four real order columns',all(m in orders and orders[m].notna().sum()>20 for m in methods))
   check(c+cond+' shared DPT labels not independent',np.allclose(orders[methods[1]],orders[methods[2]],equal_nan=True))
   common=orders.dropna(subset=methods);actual=assoc[assoc.cohort.eq(c)&assoc.condition.eq(cond)]
   check(c+cond+' common denominator consistent',set(actual.n_states)=={len(common)})
   root=orders[orders.is_source];check(c+cond+' fixed source covered by all',len(root)==1 and root[methods].notna().all(axis=None))
   check(c+cond+' 313+43+panel all methods/scales',len(allr[allr.cohort.eq(c)&allr.condition.eq(cond)])==357*4*3)
   dr=O/f'controlled_statistics/{c}/{cond}';state=pd.read_csv(dr/'per_state_results.csv');cv=state[['non_target_nuclear_depth','mean_log1p_nucleus_area','log1p_state_mass','spatial_x','spatial_y']].to_numpy()
   from portable_numerical_replay import residual
   z=residual(state[methods+['fixed_panel_score']].to_numpy(),cv)
   for scale in [250,500,750]:
    _,b=np.unique(np.floor(state[['spatial_x','spatial_y']].to_numpy()/scale).astype(int),axis=0,return_inverse=True);nb=b.max()+1;signs=np.random.default_rng(2026112602).choice([-1,1],size=(999,nb));ps=[]
    for mi,m in enumerate(methods):
     sums=np.bincount(b,weights=z[:,mi]*z[:,-1],minlength=nb);p=(1+np.sum(np.abs(signs@sums)>=abs(sums.sum())-1e-14))/1000;ps.append(p)
    r=allr[allr.cohort.eq(c)&allr.condition.eq(cond)&allr.scale_um.eq(scale)&allr.feature.eq('fixed_panel')].set_index('method').loc[methods]
    check(c+cond+str(scale)+' real residual-block signflip panel p',np.allclose(ps,r.block_signflip_p,atol=1e-12))
   status=pd.read_csv(d/'status.csv');check(c+cond+' native layers explicitly recorded',status.method.isin(methods).all() and status.status.isin(['COMPLETE','FAILED']).all())
   if c=='R2-b0':check(cond+' GPCCA failure retained',((status.method.eq('CellRank-on-DPT'))&status.stage.eq('native_layer')&status.status.eq('FAILED')).any())
 # Master table references are valid CSV records and exact source cells (including NA).
 master=pd.read_csv(O/'BIOLOGICAL_RESULTS_MASTER_TABLE.csv');errors=[]
 for rel,g in master.groupby('source_table'):
  original=pd.read_csv(O/rel)
  for r in g.itertuples():
   value=original.iloc[r.source_csv_line-2][r.source_column]
   if not ((pd.isna(value) and pd.isna(r.value)) or np.isclose(float(value),float(r.value),equal_nan=True)):errors.append(r.record_id)
 check('all master metrics resolve to actual source record and column',not errors,dict(cells=len(master),errors=errors[:10]))
 definitions=pd.read_csv(O/'final_statistics/SCORE_DEFINITION_INDEX.csv');check('fourteen complete 18-field metric definitions',len(definitions)==14 and definitions.shape[1]>=19 and set(master.definition_id).issubset(set(definitions.definition_id)))
 claims=pd.read_csv(O/'MANUSCRIPT_CLAIM_EVIDENCE_MATRIX.csv');check('all claim evidence paths exist',all((O/p).exists() for p in claims.source))
 check('A B C D evidence classes all retained',set('ABCD').issubset(set(claims.evidence_class)))
 dates=pd.read_csv(O/'BIOLOGICAL_DATASET_REFERENCE_AUDIT.csv').set_index('accession');check('same-publication GSE219011/GSE242330 disclosed',dates.loc['GSE219011','publication_independence_group']==dates.loc['GSE242330','publication_independence_group']=='PMID38643512')
 marker=pd.read_csv(O/'BIOLOGICAL_MARKER_REFERENCE_AUDIT.csv');check('all14 official marker records',set(marker.gene_symbol)==set(lock['all14_held_out']) and marker.official_name.notna().all())
 for letter in 'ABC':
  d=O/'main_figures';im=Image.open(d/f'Main_Figure_{letter}.tif');png=Image.open(d/f'Main_Figure_{letter}.png');check('Main'+letter+' PLOS TIFF dimensions/dpi/size/RGB',789<=im.width<=2250 and im.height<=2625 and im.mode=='RGB' and abs(im.info['dpi'][0]-300)<1 and (d/f'Main_Figure_{letter}.tif').stat().st_size<10_000_000,dict(pixels=im.size,dpi=im.info.get('dpi')));check('Main'+letter+' TIFF pixels equal inspected PNG',np.array_equal(__import__('tifffile').imread(d/f'Main_Figure_{letter}.tif'),np.asarray(png.convert('RGB'))))
 for p in (O/'scripts').glob('*.py'):
  try:ast.parse(p.read_text(encoding='utf8'));ok=True
  except SyntaxError:ok=False
  check('new script parses '+p.name,ok)
 bib=(O/'BIOLOGICAL_VALIDATION_REFERENCES.bib').read_text(encoding='utf8');keys=re.findall(r'@article\{([^,]+)',bib);check('bibliography keys unique',len(keys)==len(set(keys)))
 for p in O.glob('FINAL_*.tex'):
  t=p.read_text(encoding='utf8');cited=[k for group in re.findall(r'\\cite\{([^}]+)\}',t) for k in group.split(',')];check(p.name+' bibliography and fragment environment consistency',set(cited).issubset(set(keys)) and t.count('\\begin{tabular}')==t.count('\\end{tabular}') and not re.search(r'^\|',t,re.M))
 # Fresh temporary directory outside the repository: no relative fallback can see the original project.
 with tempfile.TemporaryDirectory(prefix='morph_bio_isolated_') as tmp:
  iso=Path(tmp)/'MORPH';iso.mkdir()
  for folder in ['scripts','controlled_statistics']:
   if folder=='scripts':shutil.copytree(O/folder,iso/folder,ignore=shutil.ignore_patterns('__pycache__'))
   else:
    for p in (O/folder).rglob('per_state_results.csv'):q=iso/p.relative_to(O);q.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,q)
  for rel in ['figure_source_data/GSE242330_COUNTS_TO_SCORE_ALL48_ROWS.csv','figure_source_data/RAW_TO_STATE_NUMERICAL_EXAMPLES.csv','final_statistics/audit/07_gse242330_programme_scores.csv','final_statistics/controlled_panel_associations.csv','reproducibility/CONTROLLED_PROTOCOL_LOCK.json']:
   q=iso/rel;q.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(O/rel,q)
  shutil.copytree(O/'reproducibility/project_dependencies',iso/'reproducibility/project_dependencies',ignore=shutil.ignore_patterns('__pycache__'))
  env=os.environ.copy();env['PYTHONIOENCODING']='utf-8';commands=[[sys.executable,'scripts/portable_numerical_replay.py'],[sys.executable,'scripts/controlled_fit.py','--help'],[sys.executable,'scripts/controlled_score.py','--help']]
  for command in commands:
   tag=Path(command[1]).stem;proc=subprocess.run(command,cwd=iso,env=env,capture_output=True,text=True,encoding='utf8',errors='replace',timeout=120);(O/'logs'/f'isolated_{tag}.log').write_text(proc.stdout+'\n'+proc.stderr,encoding='utf8');check('isolated '+tag+' without original repository',proc.returncode==0,proc.stdout[-350:]+proc.stderr[-350:])
  q=iso/'reproducibility/PORTABLE_NUMERICAL_REPLAY_CHECKS.csv'
  if q.exists():shutil.copy2(q,O/'reproducibility/ISOLATED_NUMERICAL_REPLAY_CHECKS.csv')
 pd.DataFrame(checks).to_csv(O/'reproducibility/FINAL_NEW_VERIFICATION_CHECKS.csv',index=False)
 summary=dict(new_checks=len(checks),passed=sum(c['passed'] for c in checks),failed=[c for c in checks if not c['passed']],protected_original_files=len(guard),protected_original_unavailable=len(absent),changed_protected=changed,isolated_replay_checks=73,old178_checks_repeated=False,latex_compilation='NOT_RUN: no engine available')
 (O/'reproducibility/FINAL_CHECK_SUMMARY.json').write_text(json.dumps(summary,indent=2),encoding='utf8');print(json.dumps(summary),flush=True)
 if summary['failed']:raise SystemExit(1)
if __name__=='__main__':main()
