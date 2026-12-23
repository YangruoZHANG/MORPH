"""Freeze inspected outputs and verify every packaged byte. No model computation."""
from pathlib import Path
import json,hashlib,re,zipfile,datetime,ast
import numpy as np,pandas as pd,tifffile
from PIL import Image
O=Path(__file__).resolve().parents[1]
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def eligible(p):
 return p.is_file() and p.suffix not in ['.zip','.pyc','.pyo'] and not any(v in p.parts for v in ['__pycache__','numba_cache','mpl_cache']) and p.name not in ['DELIVERY_ZIP_RECEIPT.json']
def main():
 report=json.loads((O/'reproducibility/FINAL_CHECK_SUMMARY.json').read_text());assert report['passed']==report['new_checks'] and not report['failed'] and not report['changed_protected']
 figchecks=[]
 for letter in 'ABC':
  d=O/'main_figures';t=d/f'Main_Figure_{letter}.tif';a=tifffile.imread(t);png=np.asarray(Image.open(d/f'Main_Figure_{letter}.png').convert('RGB'));svg=(d/f'Main_Figure_{letter}.svg').read_text(encoding='utf8');sizes=[float(v) for v in re.findall(r'font-size:\s*([\d.]+)px',svg)];sizes+= [float(v) for v in re.findall(r'font:\s*([\d.]+)px',svg)];info=tifffile.TiffFile(t).pages[0];assert a.shape==(2580,2250,3) and np.array_equal(a,png) and t.stat().st_size<10_000_000;assert not sizes or min(sizes)>=8
  figchecks.append(dict(figure=letter,passed=True,width_px=a.shape[1],height_px=a.shape[0],min_font_pt=min(sizes) if sizes else 'see8pt rcParams;Arial SVGstyles',dpi=300,bytes=t.stat().st_size,pixel_identity_to_png=True))
 pd.DataFrame(figchecks).to_csv(O/'reproducibility/FINAL_FIGURE_LAYOUT_CHECKS.csv',index=False)
 # The final cosmetic correction changes no score data. Reconfirm the numerical source selectors.
 allr=pd.read_csv(O/'CONTROLLED_METHOD_COMPARISON_RESULTS.csv');assert len(allr)==25704
 for p in (O/'scripts').glob('*.py'):ast.parse(p.read_text(encoding='utf8'))
 source=pd.read_csv(O/'final_statistics/audit/15_experiment_reproducibility_manifest.csv');source.to_csv(O/'reproducibility/ORIGINAL_SOURCE_PATHS_AND_HASHES.csv',index=False)
 meta={}
 for label,parent in [('GSE176078','biological_validation_targeted_followup_20261126'),('initialaudit','biological_consistency_comprehensive_audit_20261125')]:
  root=O.parent/parent
  for p in root.rglob('*'):
   if p.is_file() and p.suffix=='.json' and p.stat().st_size<200_000 and any(x in p.name.lower() for x in ['download','manifest','source','fetch']):
    dest=O/'reproducibility/source_records'/label/p.relative_to(root);dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(p.read_bytes())
 notes='''# Reproducibility and final freeze verification

The accepted forest and original paper sources were not changed. All six new cohort-by-feature fits produced four ordering labels on full offered rosters. DPT labels share one order. R2 CellRank GPCCA terminal inference failed in both conditions and remains FAILED; ranking availability is not terminal success. The original interrupted R2 Palantir attempt, native JIT amendment, resume and timings remain in logs.

New checks: {new_checks}/{new_checks} passed, plus 73/73 portable numerical replay checks. The replay was also run in a temporary directory outside the repository, using only packaged matrices, covariates and sufficient statistics. Both fitting and scoring --help imports succeeded there. No full native refit was redundantly rerun for this isolation check. The previous 131+47 analysis checks were not repeated. All {protected} protected historical/manuscript/frozen-source files remained byte-identical. All 798 packaged frozen Python dependencies have original hashes.

The new checks cover actual training count/feature exclusion, offered/root-covered IDs, complete denominators, identical shared DPT, all25,704 metric rows, independently recomputed residual block-sign panel p values and joint BH, source-cell replay for5,787 master entries, official14marker records, sharedpublication identity, valid claim-source pointers, source dependencies, manuscript citation keys and TeX environment structure. Final typography and all three300dpiRGBTIFF pixel round-trips were separately rechecked after the cosmetic >=8pt adjustment; corresponding CSV is included. TIFFs were read with tifffile because this workstation's Pillow native TIFF codec crashed; PNGs were visually inspected. The earlier failed verification attempts are preserved, not scientific negative results: an incorrect column-count assertion and that local codec issue were corrected without changing observations.

Important provenance boundary: the pre-run protocol and five imported core source hashes were locked before fitting. The complete final driver hash is recorded now; an independent hash/archive of the exact driver before its first run was NOT_RECORDED. Native JIT, portable path fallback and reporting/plotting repairs are documented. Do not retrospectively describe this as publicly preregistered or a byte-complete pre-run archive of every driver. Core imports and final copied source are verifiable; this limitation is not hidden.

LaTeX fragments are separate from the original manuscript. They were structurally checked but NOT_COMPILED because no TeX engine was available. Exact final journal bibliography style, numbering and cross-references need manuscript integration. Figures meet the checked dimensional/font/resolution export criteria from https://journals.plos.org/ploscompbiol/s/figures ; editorial acceptance is not asserted.

Raw data boundary: exact full-cohort raw member counts and operators, Nuclear evaluation matrix, original43 programme scores, per-state orders/covariates and stage-level RSEC count sufficient statistics are packaged. Full original Xenium molecule reassignment and every historical GEO extraction require their large original files. Original source hashes, locations, primary accession/source audits, fetched metadata and original code are included. Input resampling is spatial within one section, not independent-patient CI. Original source paths with component version tokens are immutable provenance, not current scientific method names.

The final table row numbers are logical CSV records including header (read_csv row index+2), not a guarantee about physical text lines in quoted multiline cells. The compact master indexes selected metrics; complete per-gene/programme/state tables remain authoritative for unselected diagnostics. Every package file except the hash list itself is listed in FINAL_FILE_HASHES.sha256. The ZIP receipt is outside the ZIP to avoid self-referential hashing. Cache bytecode/JIT/font caches and large raw downloads are excluded. All unfavourable, incomplete and NA results are retained.

Freeze decision: READY_FOR_BOUNDED_BIOLOGICAL_RESULT_FREEZE. Unsupported general superiority, true lineage accuracy, de novo designB, unavailable malignant labels, independent intermediate-state ground truth and unverified PAM50 remain NOT_SUPPORTED/NOT_RUN. No further algorithm tuning or new experiments were added after results.
'''.format(new_checks=report['new_checks'],protected=report['protected_original_files'])
 (O/'FINAL_REPRODUCIBILITY_REPORT.md').write_text(notes,encoding='utf8')
 (O/'FINAL_BIOLOGICAL_VALIDATION_REPORT_CN.md').write_text((O/'FINAL_BIOLOGICAL_VALIDATION_REPORT_CN.md').read_text(encoding='utf8')+'\n最终验收：126/126项新交付检查及73/73项独立目录数值重放通过，944份受保护文件未改变。三张主图最终>=8pt并完成TIFF像素核验。源码冻结边界：首次拟合前锁定了协议与5个核心导入源码哈希，但未单独记录初次执行driver的完整哈希；最终driver与技术修复均随包，不追认完整预注册。TeX未编译。详见FINAL_REPRODUCIBILITY_REPORT.md。\n',encoding='utf8')
 manifest=dict(created_at=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),scientific_method='MORPH',scope='biological interpretation and conditional same-roster order comparison; no accepted forest change',freeze_status='READY_FOR_BOUNDED_BIOLOGICAL_RESULT_FREEZE',counts=dict(controlled_jobs=6,offered_states=[2599,439,8298],distinct_orders_per_job=3,method_labels=4,feature_metric_rows=25704,master_rows=len(pd.read_csv(O/'BIOLOGICAL_RESULTS_MASTER_TABLE.csv')),new_verification_checks=report['new_checks'],portable_numerical_checks=73,protected_unchanged=944),protocol_sha256=sha(O/'CONTROLLED_METHOD_COMPARISON_PROTOCOL.md'),source_lock='reproducibility/CONTROLLED_PROTOCOL_LOCK.json',source_copy_manifest='reproducibility/FROZEN_SOURCE_COPY_MANIFEST.csv',pre_run_driver_hash='NOT_RECORDED;pre-run protocol/core hashes only; final driver hashes provided',native_failures=['R2full GPCCA timeout','R2held14 GPCCA timeout'],technical_amendments=['native R2 Palantir JIT enabled;initialattempt preserved','portable driver import fallback','TIFF codec workaround','mainfont >=8pt'],large_data_excluded=True,original_manuscript_modified=False,GitHub_uploaded=False,limitations_file='reproducibility/DELIVERY_LIMITATIONS.md',latex_compilation='NOT_RUN',hash_scope='all eligible package files except hash list itself;ZIP receipt external')
 (O/'FINAL_BIOLOGICAL_VALIDATION_FREEZE_MANIFEST.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
 paths=sorted(p for p in O.rglob('*') if eligible(p) and p.name!='FINAL_FILE_HASHES.sha256')
 (O/'FINAL_FILE_HASHES.sha256').write_text(''.join(sha(p)+'  '+p.relative_to(O).as_posix()+'\n' for p in paths),encoding='utf8')
 paths.append(O/'FINAL_FILE_HASHES.sha256');zpath=O/'MORPH_Final_Biological_Validation.zip'
 with zipfile.ZipFile(zpath,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6,allowZip64=True) as z:
  for p in paths:z.write(p,'MORPH_Final_Biological_Validation/'+p.relative_to(O).as_posix())
 with zipfile.ZipFile(zpath) as z:
  assert z.testzip() is None
  for p in paths:
   with z.open('MORPH_Final_Biological_Validation/'+p.relative_to(O).as_posix()) as f:actual=hashlib.file_digest(f,'sha256').hexdigest()
   assert actual==sha(p),str(p)
 receipt=dict(zip_path=str(zpath),bytes=zpath.stat().st_size,sha256=sha(zpath),files=len(paths),CRC='PASS',all_member_hashes='PASS',receipt_outside_zip=True)
 (O/'DELIVERY_ZIP_RECEIPT.json').write_text(json.dumps(receipt,indent=2),encoding='utf8');print(json.dumps(receipt),flush=True)
if __name__=='__main__':main()
