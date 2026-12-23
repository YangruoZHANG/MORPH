#!/usr/bin/env python3
"""Pre-GSE gate-definition calibration preflight; blocks safely when specified synthetic inputs are absent."""
from __future__ import annotations
import argparse, hashlib, json, os
from pathlib import Path
import pandas as pd

SCENARIOS=["2root_separated","3root_convergence","cyclic_flow","distributed_basin","overlapping_roots","shortcut_noise","mixed_noise"]
def sha(p):
 h=hashlib.sha256()
 with p.open("rb") as f:
  for b in iter(lambda:f.read(1<<20),b""):h.update(b)
 return h.hexdigest()
def snapshot(project,out,path):
 rows=[]
 for d in sorted(x for x in (project/"outputs").iterdir() if x.is_dir() and x.resolve()!=out.resolve() and x.name.startswith("tme_")):
  for p in sorted(x for x in d.rglob("*") if x.is_file()):rows.append({"protected_output":d.name,"relative_file":str(p.relative_to(d)),"sha256":sha(p)})
 z=pd.DataFrame(rows);z.to_csv(path,index=False);return z
def main():
 ap=argparse.ArgumentParser();ap.add_argument("--project-root",type=Path,default=Path("."));ap.add_argument("--output-root",type=Path,default=Path("outputs")/"tme_v7_4_5_2_1_edge_gate_definition_and_calibration");a=ap.parse_args();project=a.project_root.resolve();out=a.output_root if a.output_root.is_absolute() else project/a.output_root
 if out.exists() and any(out.iterdir()):raise FileExistsError(out)
 out.mkdir(parents=True,exist_ok=True);before=snapshot(project,out,out/"PROTECTED_OUTPUT_HASH_BEFORE.csv")
 base={"gate":"GATE_BASE_SUPPORT","predicate":"trajectory_edge_eligible(e,c) AND U[source,c] > 1e-12 AND U[target,c] > 1e-12","numerical_zero_tolerance":1e-12,"root_specific":True,"direction_independent":True,"missing_value_policy":"missing U is not positive; missing eligibility is not eligible","trajectory_edge_eligible_source":"pre-existing candidate graph biological-edge eligibility; not recalibrated"}
 (out/"EDGE_BASE_GATE_DEFINITION.json").write_text(json.dumps(base,indent=2),encoding="utf-8")
 (out/"EDGE_BASE_GATE_AUDIT.md").write_text("# Base gate\n\nThe frozen base rule is `trajectory_edge_eligible AND both root-specific U values > 1e-12`. It is direction-independent and unchanged.\n",encoding="utf-8")
 ev=[
 {"evidence":"CMI","statistic":"CMI_evidence / S_CMI","formula_status":"existing value; explicit new-gate formula absent","source":"candidate/evidence tables","suitable_role":"candidate positive support","old_proxy_independent":"not established without provenance audit","old_tree_pseudotime_independent":False,"pre_new_tree_calculable":False,"leakage_risk":"high until provenance is reconstructed"},
 {"evidence":"stability","statistic":"stability_evidence / S_program","formula_status":"existing value; explicit bootstrap recurrence formula absent","source":"candidate/evidence tables","suitable_role":"candidate positive support","old_proxy_independent":"not established","old_tree_pseudotime_independent":False,"pre_new_tree_calculable":False,"leakage_risk":"high"},
 {"evidence":"similarity","statistic":"similarity_evidence / S_expr","formula_status":"candidate graph similarity","source":"candidate graph","suitable_role":"low-tail veto candidate","old_proxy_independent":True,"old_tree_pseudotime_independent":True,"pre_new_tree_calculable":True,"leakage_risk":"low"},
 {"evidence":"cost","statistic":"cost_evidence / d_global","formula_status":"candidate graph distance/cost","source":"candidate graph","suitable_role":"high-tail veto candidate","old_proxy_independent":True,"old_tree_pseudotime_independent":True,"pre_new_tree_calculable":True,"leakage_risk":"low"},
 {"evidence":"direction","statistic":"direction_evidence","formula_status":"v7.4.5.2 value is not_inferred","source":"Phase2 audit","suitable_role":"orientation only","old_proxy_independent":True,"old_tree_pseudotime_independent":True,"pre_new_tree_calculable":False,"leakage_risk":"none for existence because excluded"},]
 pd.DataFrame(ev).to_csv(out/"EDGE_EVIDENCE_SEMANTICS_AUDIT.csv",index=False)
 (out/"EDGE_EVIDENCE_DEPENDENCY_GRAPH.md").write_text("# Evidence dependency graph\n\nCMI and stability cannot enter a new formal gate until their pre-tree, proxy-independent generation is recovered. Similarity and cost are candidate-graph values but still require synthetic/null calibration. Direction is orientation-only: `not_inferred` never fails an edge.\n",encoding="utf-8")
 hits=[]
 for s in SCENARIOS:
  found=[]
  for root, _, files in os.walk(project, onerror=lambda _: None):
   for name in files:
    if s.lower() in name.lower():
     found.append(str((Path(root)/name).relative_to(project)))
  hits.append({"scenario":s,"required_replicates":10,"found_files":len(found),"files":"|".join(found),"calibration_ready":len(found)>=10})
 pd.DataFrame(hits).to_csv(out/"EDGE_EVIDENCE_CALIBRATION_INPUT_AUDIT.csv",index=False)
 missing=[x["scenario"] for x in hits if not x["calibration_ready"]]
 (out/"EDGE_EVIDENCE_CALIBRATION_REPORT.md").write_text("# Calibration preflight\n\nNo GSE result was read for rule selection. Required pre-existing synthetic ground-truth inputs are absent for: "+", ".join(missing)+". Therefore empirical null p-values, BH q-values, candidate-rule benchmarks, config selection and config hash cannot be created without inventing a simulation distribution.\n",encoding="utf-8")
 after=snapshot(project,out,out/"PROTECTED_OUTPUT_HASH_AFTER.csv");cmp=before.merge(after,on=["protected_output","relative_file"],how="outer",suffixes=("_before","_after"),indicator=True);cmp["unchanged"]=(cmp._merge=="both")&(cmp.sha256_before==cmp.sha256_after);cmp.to_csv(out/"PROTECTED_OUTPUT_HASH_COMPARISON.csv",index=False)
 if not cmp.unchanged.all():raise RuntimeError("protected hash changed")
 (out/"EXPLICIT_EDGE_GATE_SELECTION_DECISION.json").write_text(json.dumps({"selected_rule":None,"config_frozen":False,"GSE_viewed_for_selection":False,"blocking_reason":"missing pre-existing synthetic calibration scenarios","missing_scenarios":missing},indent=2),encoding="utf-8")
 print("[PASS] BASE_GATE_FORMALIZED\n[PASS] EDGE_EVIDENCE_SEMANTICS_AUDITED\n[PASS] DIRECTION_NOT_USED_AS_UNSUPPORTED_HARD_GATE\n[PASS] NO_GSE_THRESHOLD_TUNING\n[PASS] NO_ANNOTATION_OR_AMCP_RUN\n[PASS] PROTECTED_OUTPUTS_UNCHANGED\n[FINAL] V7_4_5_2_1_BLOCKED_SYNTHETIC_CALIBRATION_INPUT_MISSING")
if __name__=="__main__":main()
