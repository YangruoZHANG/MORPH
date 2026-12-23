"""Audit frozen sources, input truth contracts and all retained formal runs."""
from pathlib import Path
import hashlib
import json
import sys
import pandas as pd
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import run_experiments as run

def main():
    lock=json.loads((HERE/'PROTOCOL_LOCK.json').read_text())
    for path,expected in lock['source_sha256'].items():assert run.digest(HERE/path)==expected,path
    specs=run.roster(False);pilot=run.roster(True)
    assert len(specs)==600 and len({s['seed'] for s in specs})==600
    assert not {s['seed'] for s in specs}&{s['seed'] for s in pilot}
    manifest=pd.read_csv(HERE.parent/'teammate_relation_benchmark/summary/combined_cmie_predictions_v2.csv')
    assert not set(manifest.seed)&{s['seed'] for s in specs}
    results=[]
    for spec in specs:
        directory=HERE/'formal'/spec['case_id'];status=json.loads((directory/'STATUS.json').read_text())
        assert status['seed']==spec['seed']
        arms=['full','no_env'] if spec['experiment'] in ['A','B'] else ['full']
        if status['status']=='COMPLETE':
            assert json.loads((directory/'INPUT_CHECK.json').read_text())['passed']
            for arm in arms:
                rows=pd.read_csv(directory/'predictions'/arm/'consensus/PHASE_B_CMI_E_EVIDENCE.csv')
                assert len(rows)==6 and not rows.duplicated(['source_root','receiver_root']).any()
            if 'no_env' in arms:
                for scale in ['scale065','scale080']:
                    full=json.loads((directory/'predictions/full'/f'{scale}_COMMAND.json').read_text())
                    no=json.loads((directory/'predictions/no_env'/f'{scale}_COMMAND.json').read_text())
                    assert no[-1]=='--disable-environment-programs'
                    norm=lambda cmd:[str(v).replace('/full/','/ARM/').replace('/no_env/','/ARM/') for v in cmd]
                    assert norm(full)==norm(no[:-1])
        results.append(dict(experiment=spec['experiment'],case_id=spec['case_id'],status=status['status']))
    table=pd.DataFrame(results);table.to_csv(HERE/'analysis/completeness_audit.csv',index=False)
    print(table.groupby(['experiment','status']).size().to_string())
    print('Verified frozen source hashes, 600 unique formal seeds, pilot and historical independence, and native paired-arm commands.')

if __name__=='__main__':main()
