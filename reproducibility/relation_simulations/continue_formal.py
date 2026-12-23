"""Continue the approved A -> B -> C queue and the delivery checks."""
from pathlib import Path
import json
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent

def execute(args,name):
    print('Starting',name,flush=True)
    with (HERE/(name+'.log')).open('w',encoding='utf-8') as log:
        proc=subprocess.run([sys.executable,*args],cwd=HERE,stdout=log,stderr=subprocess.STDOUT)
    print('Finished',name,'exit',proc.returncode,flush=True)
    if proc.returncode:raise RuntimeError(f'{name} failed; inspect {name}.log')

while True:
    statuses=[]
    for path in (HERE/'formal').glob('A_*/STATUS.json'):
        try:statuses.append(json.loads(path.read_text()))
        except (OSError,json.JSONDecodeError):pass
    print('A finished',len(statuses),'of 240;',sum(s['status']=='FAILED' for s in statuses),'failed',flush=True)
    if len(statuses)==240:break
    time.sleep(30)
execute(['run_experiments.py','formal','--experiment','B','--workers','12'],'formal_B')
execute(['run_transition_refinement.py','formal','--workers','12'],'formal_C')
execute(['verify_delivery.py'],'verification')
execute(['score_results.py'],'scoring')
execute(['additional_tables.py'],'additional_tables')
execute(['make_figures.py'],'figure_generation')
execute(['finalize_delivery.py'],'finalize_delivery')
print('All approved formal batches and delivery stages completed.',flush=True)
