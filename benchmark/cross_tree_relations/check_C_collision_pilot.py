from pathlib import Path
import json
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import run_transition_refinement as run
spec=dict(experiment='C',case_id='C_ineligible_collision_check',scenario='ineligible',effect=.65,rep=15,seed=927330199,signature_effect=.65)
result=run.run_transition_case(spec,True)
print(json.dumps(result,indent=2))
if result['status']!='COMPLETE':raise SystemExit(2)
lock_file=HERE/'C_PROTOCOL_LOCK.json'
lock=json.loads(lock_file.read_text())
if spec['seed'] not in lock['pilot_seeds']:lock['pilot_seeds'].append(spec['seed'])
lock['additional_collision_eligibility_pilot']='passed before formal C generation; no source, generator or threshold changes'
lock_file.write_text(json.dumps(lock,indent=2))
