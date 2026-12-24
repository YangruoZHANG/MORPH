#!/usr/bin/env python3
from __future__ import annotations
import hashlib, importlib.metadata, json, platform, subprocess, sys
from pathlib import Path

HERE=Path(__file__).resolve().parent; ROOT=HERE.parent
FILES=[
 ROOT/"CMI_E_reproducible/code/run_phase_b_relation_detector_v5.py",
 ROOT/"CMI_E_reproducible/code/run_phase_b_multichannel_detector_v6.py",
 ROOT/"CMI_E_reproducible/code/run_phase_b_multiscale_consensus_v1.py",
 ROOT/"phase_source/run_phase_c_oracle_refinement_v1.py",
 ROOT/"phase_source/run_phase_c_oracle_refinement_v6.py",
 ROOT/"phase_source/run_phase_d_inferred_refinement_v3.py",
 HERE/"generate_cases.py",HERE/"run_experiments.py",HERE/"summarize.py",
 HERE/"PROTOCOL.md",
]
def digest(p:Path)->str: return hashlib.sha256(p.read_bytes()).hexdigest()
packages=["numpy","scipy","pandas","anndata","scikit-learn","h5py","networkx","matplotlib","seaborn"]
payload={"lock_version":"MORPH_ABC_PROTOCOL_LOCK_20261125_V1","locked_at_client_date":"2026-11-25",
 "generator":"NEW_GENERATOR_FROM_PROTOCOL_20261125_V4","formal_sizes":{"A":240,"B":180,"C":180},
 "formal_seed_ranges":{"A":[926110000,926110239],"B":[926120000,926120179],"C":[926130000,926130179]},
 "pilot_excluded":True,"permutations":399,"bootstrap_replicates":5000,"bootstrap_seed":926199001,
 "algorithm_parameters":{"q_cutoff":0.15,"effect_cutoff":0.10,"raw_effect_cutoff":0.15,"minimum_oof_gain":-0.10,
  "primary_significance":"conjunctive","collision_environment_trust_min":0.30,"competition_scope":"event-local",
  "contact_scales":[0.65,0.80],"phase_d_gamma":0.35},
 "python":{"executable":sys.executable,"version":platform.python_version()},
 "packages":{name:importlib.metadata.version(name) for name in packages},
 "files":{str(p.relative_to(ROOT)).replace("\\","/"):digest(p) for p in FILES}}
(HERE/"PROTOCOL_LOCK.json").write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding="utf-8")
subprocess.run([sys.executable,"-m","pip","freeze"],check=True,stdout=(HERE/"environment_freeze.txt").open("w",encoding="utf-8"))
print(json.dumps(payload,ensure_ascii=False,indent=2))
