"""Delivery checks with platform-independent path normalization."""
from pathlib import Path
import json
import csv
import hashlib
import sys
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import run_experiments as run

def main():
    lock=json.loads((HERE/'PROTOCOL_LOCK.json').read_text())
    for rel,expected in lock['source_sha256'].items():assert run.digest(HERE/rel)==expected,rel
    assert json.loads((HERE/'SOURCE_SNAPSHOT.json').read_text())=={p.name:run.digest(p) for p in (HERE/'source').glob('*.py')}
    c_lock=json.loads((HERE/'C_PROTOCOL_LOCK.json').read_text())
    assert run.digest(HERE/'run_transition_refinement.py')==c_lock['generator_sha256']
    assert run.digest(HERE/'C_GENERATOR_AMENDMENT.md')==c_lock['amendment_sha256']
    specs=run.roster(False);pilot=run.roster(True)
    assert len(specs)==600 and len(set(s['seed'] for s in specs))==600
    assert not set(s['seed'] for s in specs)&set(s['seed'] for s in pilot)
    assert not set(s['seed'] for s in specs)&set(c_lock['pilot_seeds'])
    history=HERE.parent/'teammate_relation_benchmark/summary/combined_cmie_predictions_v2.csv'
    historical=pd.read_csv(history if history.exists() else HERE/'reference/historical_signed_lr_seed_roster.csv')
    assert not set(historical.seed)&set(s['seed'] for s in specs)
    rows=[]
    for spec in specs:
        d=HERE/'formal'/spec['case_id'];s=json.loads((d/'STATUS.json').read_text());assert s['seed']==spec['seed']
        entry={**spec,'status':s['status'],'input_checked':False,'paired_commands_identical_except_switch':None}
        if s['status']=='COMPLETE':
            assert json.loads((d/'INPUT_CHECK.json').read_text())['passed'];entry['input_checked']=True
            truth=pd.read_csv(d/'event/relation_truth.csv',keep_default_na=False);assert len(truth)==6
            arms=['full','no_env'] if spec['experiment'] in ['A','B'] else ['full']
            for arm in arms:
                t=pd.read_csv(d/'predictions'/arm/'relations_with_truth.csv');assert len(t)==6 and t.case_id.eq(spec['case_id']).all()
                evidence=pd.read_csv(d/'predictions'/arm/'consensus/PHASE_B_CMI_E_EVIDENCE.csv');assert len(evidence)==6
            if len(arms)==2:
                for scale in ['scale065','scale080']:
                    full=json.loads((d/'predictions/full'/f'{scale}_COMMAND.json').read_text());no=json.loads((d/'predictions/no_env'/f'{scale}_COMMAND.json').read_text());assert no[-1]=='--disable-environment-programs'
                    norm=lambda cmd:[str(v).replace('\\','/').replace('/full/','/ARM/').replace('/no_env/','/ARM/') for v in cmd]
                    assert norm(full)==norm(no[:-1])
                entry['paired_commands_identical_except_switch']=True
            if spec['experiment']=='C':
                c=pd.read_csv(d/'refinement/per_case_metrics.csv');assert len(c)==4
                for label in ['connected','acyclic','root_protected','candidate_legal']:entry[label]=bool(c[label].all())
                assert c[['connected','acyclic','root_protected','candidate_legal']].all().all(),spec['case_id']
        rows.append(entry)
    (HERE/'analysis').mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(HERE/'analysis/completeness_audit.csv',index=False)
    success=sum(row['status']=='COMPLETE' for row in rows)
    output={'completed':success,'planned':600,'failures':600-success,'native_source_hashes_passed':True,'frozen_protocol_passed':True,'seed_independence_passed':True,'paired_arm_command_check_passed':True,'scope':'Controlled new Phase B/C/D experiments; no signed-LR pooling'}
    (HERE/'analysis/VERIFICATION.json').write_text(json.dumps(output,indent=2));print(json.dumps(output,indent=2))

if __name__=='__main__':main()
