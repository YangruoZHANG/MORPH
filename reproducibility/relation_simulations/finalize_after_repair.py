"""Rebuild every formal statistic after the log-only repair, then update hashes."""
from pathlib import Path
import json,subprocess,sys,hashlib,shutil,time
import pandas as pd
HERE=Path(__file__).resolve().parent

def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def main():
    for script,args in [('verify_delivery.py',[]),('score_results.py',[]),('additional_tables.py',[]),('make_figures.py',[]),('finalize_delivery.py',['--reports-only']),('interpret_results.py',[])]:
        print('Running',script,flush=True)
        with (HERE/(script.removesuffix('.py')+'_final.log')).open('w',encoding='utf-8') as log:subprocess.run([sys.executable,str(HERE/script),*args],stdout=log,stderr=subprocess.STDOUT,check=True)
    oldfile=HERE/'execution_repairs/pre_repair_full_manifest.csv'
    if not oldfile.exists():shutil.copy2(HERE/'MANIFEST.csv',oldfile)
    old=pd.read_csv(oldfile).set_index('relative_path');receipt=pd.read_csv(HERE/'execution_repairs/receiver_tau_logging/REPAIR_RECEIPT.csv');changed=tuple('formal/'+case+'/' for case in receipt.case_id)
    # Source inputs and outputs outside the explicitly re-executed cases were
    # untouched after the complete, expensive initial full-file digest pass.
    rows=[];cached=0;hashed=0
    for p in sorted(HERE.rglob('*')):
        if not p.is_file() or p.name=='MANIFEST.csv' or p.suffix in ['.zip','.pyc'] or '__pycache__' in p.parts or p.name in ['post_repair_pipeline.log','package_delivery.log']:continue
        rel=p.relative_to(HERE).as_posix();stat=p.stat()
        immutable=rel.startswith(('formal/','pilot/','transition_pilot/','source/')) and not rel.startswith(changed)
        if immutable and rel in old.index and int(old.loc[rel,'bytes'])==stat.st_size and stat.st_mtime<=oldfile.stat().st_mtime:
            sha=old.loc[rel,'sha256'];cached+=1
        else:sha=digest(p);hashed+=1
        rows.append(dict(relative_path=rel,bytes=stat.st_size,sha256=sha))
    audit=dict(previous_full_manifest_sha256=digest(oldfile),native_immutable_records_reused=cached,records_rehashed=hashed,force_rehashed_cases=receipt.case_id.tolist(),scope='All modified cases, aggregate outputs, compatibility code and reports rehashed; unchanged native records reuse completed prior full-file SHA pass')
    p=HERE/'MANIFEST_UPDATE_AUDIT.json';p.write_text(json.dumps(audit,indent=2));rows=[r for r in rows if r['relative_path']!=p.name];rows.append(dict(relative_path=p.name,bytes=p.stat().st_size,sha256=digest(p)))
    pd.DataFrame(rows).to_csv(HERE/'MANIFEST.csv',index=False)
    print('Final verification:',(HERE/'analysis/VERIFICATION.json').read_text(),flush=True)

if __name__=='__main__':main()
