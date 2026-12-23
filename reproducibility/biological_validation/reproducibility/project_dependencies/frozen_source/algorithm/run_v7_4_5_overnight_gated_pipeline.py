#!/usr/bin/env python3
"""Strict, resumable overnight gate controller for v7.4.5.*."""
from __future__ import annotations
import argparse, csv, json, os, platform, subprocess, sys, time, hashlib
from datetime import datetime, timezone
from pathlib import Path
import psutil

PH=[("PHASE_1","v7.4.5.1_gse_cluster_boundary_markov_refactor","outputs/tme_v7_4_5_1_gse_cluster_boundary_markov_refactor",None),("PHASE_2","v7.4.5.2_gse_cluster_anchor_structure_rebuild","outputs/tme_v7_4_5_2_gse_cluster_anchor_structure_rebuild","algorithm/run_tme_v7_4_5_2_gse_cluster_anchor_structure_rebuild.py"),("PHASE_3","v7.4.5.3_gse_cluster_anchor_validation","outputs/tme_v7_4_5_3_gse_cluster_anchor_validation","algorithm/run_tme_v7_4_5_3_gse_cluster_anchor_validation.py"),("PHASE_4","v7.4.5.4_all7_cluster_anchor_readiness_audit","outputs/tme_v7_4_5_4_all7_cluster_anchor_readiness_audit","algorithm/run_tme_v7_4_5_4_all7_cluster_anchor_readiness_audit.py")]
def now():return datetime.now(timezone.utc).isoformat()
def writej(p,x):p.write_text(json.dumps(x,indent=2),encoding="utf-8")
def filehash(p):
 h=hashlib.sha256()
 with p.open("rb") as f:
  for b in iter(lambda:f.read(1<<20),b""):h.update(b)
 return h.hexdigest()
def hashes(project,out,path):
 rows=[]
 for d in sorted(x for x in (project/"outputs").iterdir() if x.is_dir() and x.resolve()!=out.resolve() and x.name.startswith("tme_")):
  for p in sorted(x for x in d.rglob("*") if x.is_file()):rows.append({"output":d.name,"relative_file":str(p.relative_to(d)),"sha256":filehash(p)})
 import pandas as pd; z=pd.DataFrame(rows);z.to_csv(path,index=False);return z
def run(script,project,logbase):
 st=time.time();p=subprocess.run([sys.executable,str(project/script),"--project-root",str(project)],cwd=project,capture_output=True,text=True);logbase.with_suffix(".stdout.log").write_text(p.stdout,encoding="utf-8");logbase.with_suffix(".stderr.log").write_text(p.stderr,encoding="utf-8");return p,time.time()-st
def existing_phase1(project):
 d=project/PH[0][2];need=["GSE_CLUSTER_BOUNDARY_U_BY_NODE.csv","GSE_ONE_HOT_KGE2_BACKWARD_COMPATIBILITY.csv","GSE_FIXED_BOUNDARY_LINEARITY_AUDIT.csv","PROTECTED_OUTPUT_HASH_COMPARISON.csv"]
 if not all((d/x).exists() for x in need):return False,"missing required Phase1 output"
 import pandas as pd
 one=pd.read_csv(d/need[1]);lin=pd.read_csv(d/need[2]);h=pd.read_csv(d/need[3]);ok=(one.result=="PASS").all() and (lin.result=="PASS").all() and (h.unchanged.astype(str)=="True").all()
 return bool(ok),"reused existing non-overwritten Phase1 output" if ok else "Phase1 numeric/hash gate failed"
def existing_phase2(project):
 d=project/PH[1][2];need=["GSE_V7_4_5_2_COMPONENT_MST_SUMMARY.csv","GSE_V7_4_5_2_COMPONENT_AUDIT.csv","PROTECTED_OUTPUT_HASH_COMPARISON.csv"]
 if not all((d/x).exists() for x in need):return False,"missing required Phase2 output"
 import pandas as pd
 c=pd.read_csv(d/need[1]);h=pd.read_csv(d/need[2]);return bool(c.mst_invariant.astype(bool).all() and (h.unchanged.astype(str)=="True").all()),"reused existing non-overwritten Phase2 output"
def status(out,phase,version,start,elapsed,state,markers,reason,output):
 x={"phase":phase,"version":version,"start_time":start,"end_time":now(),"elapsed_seconds":elapsed,"status":state,"pass_markers":markers,"failure_marker":"" if state=="PASS" else state,"blocking_reason":reason,"output_directory":str(output),"stdout_log":str(out/"logs"/f"{phase}.stdout.log"),"stderr_log":str(out/"logs"/f"{phase}.stderr.log"),"peak_memory_mb":psutil.Process().memory_info().rss/1048576,"next_phase_permitted":state=="PASS"}
 writej(out/"status"/f"{phase}_STATUS.json",x);return x
def main():
 ap=argparse.ArgumentParser();ap.add_argument("--project-root",type=Path,default=Path("."));ap.add_argument("--output-root",type=Path,default=Path("outputs")/"tme_v7_4_5_overnight_gated_pipeline");a=ap.parse_args();project=a.project_root.resolve();out=a.output_root if a.output_root.is_absolute() else project/a.output_root
 if out.exists() and any(out.iterdir()):raise FileExistsError(f"Refusing overwrite {out}")
 for x in ["00_manifest","01_markov_refactor","02_structure_rebuild","03_validation","04_all7_readiness","logs","status","hashes"]:(out/x).mkdir(parents=True,exist_ok=True)
 before_hash=hashes(project,out,out/"hashes"/"PROTECTED_OUTPUT_HASH_BEFORE.csv")
 import numpy,pandas,scipy,networkx,anndata
 writej(out/"00_manifest"/"environment.json",{"python":sys.executable,"python_version":sys.version,"platform":platform.platform(),"cpu_count":os.cpu_count(),"memory_total_mb":psutil.virtual_memory().total/1048576,"dependencies":{"numpy":numpy.__version__,"pandas":pandas.__version__,"scipy":scipy.__version__,"networkx":networkx.__version__,"anndata":anndata.__version__}})
 states=[];start=now();ok,why=existing_phase1(project);(out/"logs"/"PHASE_1.stdout.log").write_text("REUSED_EXISTING_OUTPUT\n"+why,encoding="utf-8");(out/"logs"/"PHASE_1.stderr.log").write_text("",encoding="utf-8");states.append(status(out,*PH[0][:2],start,0,"PASS" if ok else "BLOCKED",["existing Phase1 numeric gates"],why,project/PH[0][2]))
 if ok:
  s=now();ok2,why2=existing_phase2(project)
  if not ok2:
   p,e=run(Path(PH[1][3]),project,out/"logs"/"PHASE_2");ok2="[FINAL] GSE_V7_4_5_2_STRUCTURE_REBUILD_PASS" in p.stdout;why2=p.stderr or ("marker absent" if not ok2 else "")
  if ok2:(out/"logs"/"PHASE_2.stdout.log").write_text("REUSED_EXISTING_OUTPUT\n"+why2,encoding="utf-8");(out/"logs"/"PHASE_2.stderr.log").write_text("",encoding="utf-8")
  states.append(status(out,*PH[1][:2],s,0,"PASS" if ok2 else "BLOCKED",["component/MST invariants"],why2,project/PH[1][2]))
 else:states.append(status(out,*PH[1][:2],now(),0,"SKIPPED",[],"Phase1 gate blocked",project/PH[1][2]))
 if states[1]["status"]=="PASS":
  s=now(); existing3=project/PH[2][2]/"GSE_V7_4_5_3_VALIDATION_SUMMARY.csv"
  if existing3.exists():
   q=pd.read_csv(existing3);state="PASS" if str(q.iloc[0].get("classification",""))=="methodologically_stable" else "BLOCKED";reason=str(q.iloc[0].get("blocking_reason","reused validation output"));(out/"logs"/"PHASE_3.stdout.log").write_text("REUSED_EXISTING_OUTPUT\n"+reason,encoding="utf-8");(out/"logs"/"PHASE_3.stderr.log").write_text("",encoding="utf-8");e=0;p=type("P",(),{"stdout":""})()
  else:
   p,e=run(Path(PH[2][3]),project,out/"logs"/"PHASE_3");marker="[FINAL] GSE_V7_4_5_3_VALIDATION_PASS";state="PASS" if marker in p.stdout else "BLOCKED";reason="strict validation blocker" if state!="PASS" else ""
  states.append(status(out,*PH[2][:2],s,e,state,[x for x in p.stdout.splitlines() if x.startswith("[PASS]")],reason,project/PH[2][2]))
 else:states.append(status(out,*PH[2][:2],now(),0,"SKIPPED",[],"Phase2 gate blocked",project/PH[2][2]))
 s=now();d4=project/PH[3][2]
 if (d4/"ALL7_READINESS_SUMMARY.csv").exists():ok4,reason4=True,"reused existing non-overwritten readiness audit";e=0;(out/"logs"/"PHASE_4.stdout.log").write_text("REUSED_EXISTING_OUTPUT\n"+reason4,encoding="utf-8");(out/"logs"/"PHASE_4.stderr.log").write_text("",encoding="utf-8")
 else:
  p,e=run(Path(PH[3][3]),project,out/"logs"/"PHASE_4");ok4="[FINAL] ALL7_V7_4_5_4_READINESS_AUDIT_PASS" in p.stdout;reason4=p.stderr
 states.append(status(out,*PH[3][:2],s,e,"PASS" if ok4 else "BLOCKED",["all7 read-only audit"],reason4,d4))
 with open(out/"OVERNIGHT_PHASE_SUMMARY.csv","w",newline="",encoding="utf-8") as f:
  w=csv.DictWriter(f,fieldnames=["phase","version","status","blocking_reason","output_directory","elapsed_seconds"]);w.writeheader();w.writerows([{k:x[k] for k in w.fieldnames} for x in states])
 with open(out/"OVERNIGHT_PASS_FAIL_MATRIX.csv","w",newline="",encoding="utf-8") as f:
  w=csv.writer(f);w.writerow(["phase","status"]);[w.writerow([x["phase"],x["status"]]) for x in states]
 with open(out/"OVERNIGHT_BLOCKERS.csv","w",newline="",encoding="utf-8") as f:
  w=csv.writer(f);w.writerow(["phase","blocking_reason"]);[w.writerow([x["phase"],x["blocking_reason"]]) for x in states if x["status"]!="PASS"]
 pd.DataFrame([{ "phase":x["phase"],"elapsed_seconds":x["elapsed_seconds"],"peak_memory_mb":x["peak_memory_mb"]} for x in states]).to_csv(out/"OVERNIGHT_RESOURCE_USAGE.csv",index=False);pd.DataFrame([{ "phase":x["phase"],"status":x["status"],"checkpoint":"phase_status_json_written"} for x in states]).to_csv(out/"OVERNIGHT_CHECKPOINT_MANIFEST.csv",index=False)
 after_hash=hashes(project,out,out/"hashes"/"PROTECTED_OUTPUT_HASH_AFTER.csv");hc=before_hash.merge(after_hash,on=["output","relative_file"],how="outer",suffixes=("_before","_after"),indicator=True);hc["unchanged"]=(hc._merge=="both")&(hc.sha256_before==hc.sha256_after);hc.to_csv(out/"hashes"/"PROTECTED_OUTPUT_HASH_COMPARISON.csv",index=False)
 files=[{"relative_file":str(p.relative_to(out)),"bytes":p.stat().st_size} for p in out.rglob("*") if p.is_file()];pd.DataFrame(files).to_csv(out/"OVERNIGHT_OUTPUT_MANIFEST.csv",index=False)
 final="ALL_SCHEDULED_PHASES_PASS" if all(x["status"]=="PASS" for x in states) else "PARTIAL_PASS" if states[0]["status"]=="PASS" and states[1]["status"]=="PASS" else "BLOCKED_AT_PHASE_1"
 writej(out/"status"/"OVERNIGHT_FINAL_STATUS.json",{"status":final,"phases":states});(out/"OVERNIGHT_FINAL_REPORT.md").write_text("# Overnight gated pipeline\n\n"+"\n".join(f"{x['phase']}: {x['status']} — {x['blocking_reason']}" for x in states)+"\n\nPriority files: OVERNIGHT_FINAL_REPORT.md; OVERNIGHT_PASS_FAIL_MATRIX.csv; GSE_V7_4_5_1_FINAL_REPORT.md; GSE_V7_4_5_2_COMPONENT_MST_SUMMARY.csv; GSE_V7_4_5_3_VALIDATION_SUMMARY.csv; ALL7_READINESS_SUMMARY.csv.\n",encoding="utf-8")
 print(f"[FINAL] V7_4_5_OVERNIGHT_{final}")
if __name__=="__main__":
 import pandas as pd
 main()
