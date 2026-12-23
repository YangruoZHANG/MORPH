"""Resume only failed C refinements from saved native evidence, preserving failures."""
from pathlib import Path
import json,shutil,time,hashlib
import pandas as pd
import run_experiments as driver
from refinement_audit_compat import install
HERE=Path(__file__).resolve().parent

def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def main():
    install(driver);dest=HERE/'execution_repairs/receiver_tau_logging';dest.mkdir(parents=True,exist_ok=True)
    if (HERE/'formal_C_status.csv').exists() and not (dest/'formal_C_status_before_repair.csv').exists():shutil.copy2(HERE/'formal_C_status.csv',dest/'formal_C_status_before_repair.csv')
    protocol=dict(reason='Missing receiver_tau_start attribute used only in native accepted-swap audit, not in decisions',native_source_unchanged=sha(HERE/'source/run_phase_c_oracle_refinement_v6.py'),base_driver_unchanged=sha(HERE/'run_experiments.py'),compatibility_sha256=sha(HERE/'refinement_audit_compat.py'),repair_sha256=sha(Path(__file__)),input_policy='Saved native CMI-E evidence and unchanged inputs; no detector rerun; missing true-scale metadata recorded as null rather than fabricated onset')
    (HERE/'C_INTERFACE_COMPATIBILITY_LOCK.json').write_text(json.dumps(protocol,indent=2))
    rows=[]
    for spec in driver.roster(False):
        if spec['experiment']!='C':continue
        d=HERE/'formal'/spec['case_id'];status=json.loads((d/'STATUS.json').read_text())
        if status['status']=='COMPLETE':continue
        assert 'receiver_tau_start' in status.get('error',''),status
        before=dest/spec['case_id'];before.mkdir(exist_ok=True)
        for name in ['STATUS.json','ERROR.txt']:
            if not (before/name).exists():shutil.copy2(d/name,before/name)
        if (d/'refinement').exists() and not (before/'refinement').exists():shutil.copytree(d/'refinement',before/'refinement')
        paths=[*list((d/'event').glob('*')),*list((d/'phase_a').glob('*')),d/'program_catalog.csv',d/'predictions/full/relations_with_truth.csv']
        original={p.relative_to(d).as_posix():sha(p) for p in paths if p.is_file()}
        evidence=pd.read_csv(d/'predictions/full/relations_with_truth.csv',keep_default_na=False)
        started=time.time();driver.refine_case(spec,d,evidence)
        after={p.relative_to(d).as_posix():sha(p) for p in paths if p.is_file()};assert original==after
        structural=pd.read_csv(d/'refinement/per_case_metrics.csv');assert len(structural)==4 and structural[['candidate_legal','connected','acyclic','root_protected']].all().all()
        (d/'STATUS.json').write_text(json.dumps(dict(**spec,status='COMPLETE',elapsed_seconds=status.get('elapsed_seconds',0)+time.time()-started,execution_repair='log-only missing field; original ERROR.txt preserved',repair_seconds=time.time()-started),indent=2))
        (before/'unchanged_input_hashes.json').write_text(json.dumps(original,indent=2))
        rows.append(dict(case_id=spec['case_id'],seed=spec['seed'],previous_status='FAILED',final_status='COMPLETE',native_detector_rerun=False,inputs_identical=True,repair_seconds=time.time()-started))
        print(spec['case_id'],'refinement completed from saved evidence',flush=True)
    pd.DataFrame(rows).to_csv(dest/'REPAIR_RECEIPT.csv',index=False)
    pd.DataFrame([json.loads((HERE/'formal'/s['case_id']/'STATUS.json').read_text()) for s in driver.roster(False) if s['experiment']=='C']).to_csv(HERE/'formal_C_status.csv',index=False)
    print('Repaired',len(rows),'cases; native sources, data, detector results and thresholds unchanged',flush=True)

if __name__=='__main__':main()
