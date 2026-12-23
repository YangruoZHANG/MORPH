from pathlib import Path
import sys,json,traceback,time
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import run_experiments as run
for spec in run.roster(True):
    if spec['experiment']!='C':continue
    directory=HERE/'pilot'/spec['case_id']
    try:
        evidence=run.run_phase_b(spec,directory,'full')
        run.refine_case(spec,directory,evidence)
        status=dict(spec,status='COMPLETE',interface_repair_only=True)
    except Exception as exc:
        (directory/'INTERFACE_REPAIR_ERROR.txt').write_text(traceback.format_exc())
        status=dict(spec,status='FAILED',error=str(exc))
    (directory/'STATUS.json').write_text(json.dumps(status,indent=2))
    print(spec['case_id'],status['status'],status.get('error',''),flush=True)
