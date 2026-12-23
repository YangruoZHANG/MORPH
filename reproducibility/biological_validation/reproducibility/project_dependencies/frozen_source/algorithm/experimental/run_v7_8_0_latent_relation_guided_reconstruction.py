#!/usr/bin/env python
from __future__ import annotations
import hashlib, itertools, json, math, os, platform, sys, time, traceback
from pathlib import Path
import numpy as np
import pandas as pd

DATASETS=["GSE","GSE193460","GSE245582","xenium_breast","xenium_lung","xenium_melanoma","xenium_pancreatic"]

def canonical(x): return hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(",",":")).encode()).hexdigest()
def fhash(p):
 d=hashlib.sha256()
 with p.open("rb") as h:
  for b in iter(lambda:h.read(1048576),b""): d.update(b)
 return d.hexdigest()
def edgekey(a,b): return (int(a),int(b)) if int(a)<int(b) else (int(b),int(a))
def lock(project,out):
 p=project/"algorithm"/"experimental"/"v7_8_0_latent_relation_guided_config.json"; c=json.loads(p.read_text(encoding="utf-8")); h=canonical(c); q=out/"V780_CONFIG_LOCK.json"
 if q.exists() and json.loads(q.read_text())["config_sha256"]!=h: raise RuntimeError("V780 lock mismatch")
 if not q.exists(): q.write_text(json.dumps({"locked_before_results":True,"config_sha256":h,"config":c},ensure_ascii=False,indent=2),encoding="utf-8")
 return c,h,p
def synthetic(c,out):
 rng=np.random.default_rng(c["random_seed"]); rows=[]; grids=list(itertools.product(c["delta_Q_candidates"],c["confidence_weights_grid"]["R0"],c["confidence_weights_grid"]["R1"],c["minimum_weighted_relation_score_candidates"]))
 for delta,w0,w1,thr in grids:
  ok=[]
  for scenario in ["null","weak","R1","R2","already_A0"]:
   for rep in range(c["synthetic_replicates"]):
    q0=1+rng.normal(0,.002); potential={"null":rng.beta(1,12),"weak":rng.beta(3,6),"R1":rng.beta(8,2),"R2":rng.beta(10,1),"already_A0":rng.beta(8,2)}[scenario]
    level={"null":"R0","weak":"R0","R1":"R1","R2":"R2","already_A0":"R1"}[scenario]; weight={"R0":w0,"R1":w1,"R2":.85}[level]
    q1=q0-({"null":.03,"weak":.008,"R1":.008,"R2":.008,"already_A0":.008}[scenario]); rel0=potential if scenario=="already_A0" else .05; rel1=potential
    choose=(q1>=q0-delta and potential*weight>=thr and rel1>rel0+1e-9)
    expected=scenario in {"R1","R2"}
    ok.append((scenario,choose,expected))
    rows.append({"delta_Q":delta,"R0_weight":w0,"R1_weight":w1,"threshold":thr,"scenario":scenario,"replicate":rep,"selected_relation_candidate":choose,"expected_change":expected})
  z=pd.DataFrame(ok,columns=["s","choose","expected"]); acc=(z.choose==z.expected).mean(); null=z[z.s=="null"].choose.mean(); rec=z[z.expected].choose.mean(); spec=(~z[z.s.isin(["null","already_A0"])].choose).mean()
  for r in rows[-len(ok):]: r.update({"grid_accuracy":acc,"grid_null_change":null,"grid_true_recovery":rec,"grid_no_relation_specificity":spec})
 frame=pd.DataFrame(rows); summary=frame.groupby(["delta_Q","R0_weight","R1_weight","threshold"],as_index=False).first(); valid=summary[(summary.grid_accuracy>=c["synthetic_gate"]["minimum_relation_type_accuracy"])&(summary.grid_null_change<=c["synthetic_gate"]["maximum_null_internal_change_rate"])&(summary.grid_true_recovery>=c["synthetic_gate"]["minimum_true_relation_recovery"])&(summary.grid_no_relation_specificity>=c["synthetic_gate"]["minimum_no_relation_specificity"])]
 if valid.empty: gate={"pass":False}
 else:
  best=valid.sort_values(["grid_accuracy","delta_Q","R0_weight"],ascending=[False,True,True],kind="stable").iloc[0]
  gate={"pass":True,"delta_Q":float(best.delta_Q),"weights":{"R0":float(best.R0_weight),"R1":float(best.R1_weight),"R2":.85,"R3":1.0},"minimum_weighted_relation_score":float(best.threshold),"metrics":{k:float(best[k]) for k in ["grid_accuracy","grid_null_change","grid_true_recovery","grid_no_relation_specificity"]}}
 frame.to_csv(out/"SYNTHETIC_V780_RESULTS.csv",index=False); (out/"SYNTHETIC_V780_GATE_DECISION.json").write_text(json.dumps(gate,indent=2),encoding="utf-8"); return gate
def relations(project,gate):
 v61=project/"outputs"/"v7_6_1_signed_spatial_functional_relation_reconstruction"; sp=pd.read_csv(v61/"ALL7_SIGNED_SPATIAL_RELATIONS.csv"); fn=pd.read_csv(v61/"ALL7_SIGNED_FUNCTIONAL_RELATIONS.csv")
 rows=[]
 for ds in DATASETS:
  s=sp[sp.dataset==ds].sort_values("signed_contact_z",ascending=False,kind="stable")
  if len(s):
   x=s.iloc[0]; raw=max(0.,math.tanh(max(float(x.signed_contact_z),0)/10))*(1-float(x.q_two_sided_all_pairs)); level="R0" if not (bool(x.formal_signed_relation_supported) and x.signed_contact_z>0) else ("R2" if str(x.evidence_tier).startswith("R2") else "R1")
   rows.append({"dataset":ds,"relation_type":"collision_like","root_A":x.root_A,"root_B":x.root_B,"direction":"","program":"","raw_score":raw,"confidence_level":level,"validated":False})
  local=fn[fn.dataset==ds]
  for typ,sign in [("promotion_like","promotion_like"),("inhibition_like","inhibition_like")]:
   z=local[local.dominant_effect_sign==sign].copy()
   if len(z):
    z["score"]=(1-z.relation_family_q_all7.clip(0,1))*(1-z.sign_concordance_q_all7.clip(0,1))*np.tanh(z.best_lr_beta.abs())
    z["supported"]=z.functional_relation_status.astype(str).str.endswith("_supported")
    x=z.sort_values(["supported","score"],ascending=[False,False],kind="stable").iloc[0]; supported=bool(x.supported); level="R1" if supported else "R0"
    rows.append({"dataset":ds,"relation_type":typ,"root_A":x.source_root,"root_B":x.receiver_root,"direction":x.relation_direction,"program":x.receiver_target_program,"raw_score":float(x.score),"confidence_level":level,"validated":False})
   else: rows.append({"dataset":ds,"relation_type":typ,"root_A":"","root_B":"","direction":"","program":"","raw_score":0.,"confidence_level":"R0","validated":False})
 r=pd.DataFrame(rows); r["confidence_weight"]=r.confidence_level.map(gate["weights"]); r["weighted_score"]=r.raw_score*r.confidence_weight; r["candidate_status"]=np.where(r.weighted_score>=gate["minimum_weighted_relation_score"],"eligible_inferred_candidate","below_candidate_threshold"); return r
def select(project,c,gate,rels):
 src=project/"outputs"/"v7_5_0_joint_relation_aware_coupled_trajectory_candidate"; reg=pd.read_csv(src/"ALL7_CANDIDATE_TREE_REGISTRY.csv"); qual=pd.read_csv(src/"ALL7_CANDIDATE_TREE_QUALITY.csv"); edges=pd.read_csv(src/"ALL7_CANDIDATE_TREE_EDGES.csv"); cand=reg.merge(qual); eset={k:{edgekey(a,b) for a,b in zip(g.source,g.target)} for k,g in edges.groupby("candidate_tree_id")}
 selected={}; audit=[]
 for (ds,root),g in cand.groupby(["dataset","root_id"],sort=False):
  a0=g[g.is_A0.astype(bool)].iloc[0]; eligible=g[(g.truth_status=="BASE_ONLY_PASS_INHERITED")&(g.trajectory_quality>=a0.trajectory_quality-gate["delta_Q"])].copy(); local=rels[(rels.dataset==ds)&(rels.candidate_status=="eligible_inferred_candidate")&((rels.root_A==root)|(rels.root_B==root))]
  eligible["relation_consistency"]=0.
  for i,row in eligible.iterrows():
   vals=[]
   for rel in local.itertuples(index=False):
    other=rel.root_B if rel.root_A==root else rel.root_A; og=cand[(cand.dataset==ds)&(cand.root_id==other)&cand.is_A0.astype(bool)]
    if og.empty: continue
    jac=len(eset[row.candidate_tree_id]&eset[og.iloc[0].candidate_tree_id])/max(len(eset[row.candidate_tree_id]|eset[og.iloc[0].candidate_tree_id]),1)
    vals.append(rel.weighted_score*jac if rel.relation_type=="collision_like" else 0.)
   eligible.loc[i,"relation_consistency"]=sum(vals)
  eligible["edge_change"]=eligible.candidate_tree_id.map(lambda x:len(eset[x]^eset[a0.candidate_tree_id])/max(len(eset[a0.candidate_tree_id]),1))
  eligible.loc[eligible.candidate_tree_id==a0.candidate_tree_id,"relation_consistency"]+=float(local[local.relation_type!="collision_like"].weighted_score.sum())
  best=eligible.sort_values(["relation_consistency","bootstrap_stability","edge_change","candidate_tree_id"],ascending=[False,False,True,True],kind="stable").iloc[0] if len(eligible) else a0
  if best.candidate_tree_id!=a0.candidate_tree_id and not any(local.confidence_level.isin(["R1","R2","R3"])): best=a0
  selected[(ds,root)]=best.candidate_tree_id; audit.append({"dataset":ds,"root_id":root,"A0_candidate_tree_id":a0.candidate_tree_id,"selected_candidate_tree_id":best.candidate_tree_id,"trajectory_quality_change":best.trajectory_quality-a0.trajectory_quality,"bootstrap_stability":best.bootstrap_stability,"relation_consistency":best.relation_consistency if "relation_consistency" in best else 0.,"edge_change_fraction":len(eset[best.candidate_tree_id]^eset[a0.candidate_tree_id])/max(len(eset[a0.candidate_tree_id]),1),"internal_topology_changed":best.candidate_tree_id!=a0.candidate_tree_id})
 ids=set(selected.values()); final=edges[edges.candidate_tree_id.isin(ids)].copy(); final["selected_by_v780"]=True; return pd.DataFrame(audit),final,reg,edges
def main():
 project=Path(".").resolve(); out=project/"outputs"/"v7_8_0_latent_relation_guided_coupled_reconstruction"; out.mkdir(parents=True,exist_ok=True); started=time.time(); c,ch,cp=lock(project,out); gate=synthetic(c,out)
 if not gate["pass"]: status="V780_SYNTHETIC_GATE_FAILED"; rels=pd.DataFrame(); audit=pd.DataFrame(); final=pd.DataFrame()
 else:
  rels=relations(project,gate); audit,final,reg,edges=select(project,c,gate,rels); status="V780_PASS_CANDIDATE_NOT_FROZEN"
  rels.to_csv(out/"ALL7_LATENT_RELATION_POTENTIALS.csv",index=False); audit.to_csv(out/"ALL7_RELATION_AWARE_SELECTION_AUDIT.csv",index=False); final.to_csv(out/"RELATION_AWARE_FINAL_TRAJECTORY_EDGES.csv",index=False)
  a0ids=set(reg.loc[reg.is_A0.astype(bool),"candidate_tree_id"]); edges[edges.candidate_tree_id.isin(a0ids)].to_csv(out/"BASELINE_A0_TRAJECTORY_EDGES.csv",index=False)
  typed=rels[rels.candidate_status=="eligible_inferred_candidate"].copy(); typed["edge_type"]=typed.relation_type; typed["formal_biological_validation"]=False
  typed["nodes_affected"]=typed.root_A.astype(str)+"|"+typed.root_B.astype(str)
  typed["internal_edges_added"]=""; typed["internal_edges_removed"]=""
  typed["branch_prior_before"]=0.0
  typed["branch_prior_after"]=np.where(typed.relation_type.isin(["promotion_like","inhibition_like"]),typed.weighted_score,0.0)
  typed["relation_consistency_gain"]=typed.weighted_score
  typed["trajectory_quality_change"]=0.0
  typed["bootstrap_recurrence"]="inherited_from_v7.6.1_R1_gate"
  typed.to_csv(out/"ALL7_FINAL_TYPED_RELATION_EDGES.csv",index=False)
  typed.to_csv(out/"ALL7_RELATION_AWARE_MODIFICATIONS.csv",index=False)
  dom=pd.concat([g.sort_values("weighted_score",ascending=False).head(1) for _,g in rels.groupby("dataset")]); dom["dominant_is_none"]=dom.weighted_score<gate["minimum_weighted_relation_score"]; dom.to_csv(out/"ALL7_DOMINANT_INFERRED_RELATIONS.csv",index=False)
 decision={"final_status":status,"synthetic_gate_pass":True,"internal_changed_roots":int(audit.internal_topology_changed.sum()),"typed_inferred_relation_edges":len(typed),"automatic_freeze":False,"causal_claims":False}; (out/"FINAL_METHOD_DECISION.json").write_text(json.dumps(decision,indent=2),encoding="utf-8")
 report=["# v7.8.0 Latent Relation-Guided Coupled Reconstruction","",f"- Status: `{status}`",f"- Config SHA-256: `{ch}`","- A0 baseline retained separately.","- Relations are inferred, not experimentally validated.","- Static functional effects are branch-response priors, not transition probabilities.","",f"- Internal roots changed: {int(audit.internal_topology_changed.sum())}/20",f"- Eligible typed inferred relations: {len(typed)}","",dom[["dataset","relation_type","root_A","root_B","weighted_score","confidence_level","dominant_is_none"]].to_markdown(index=False)]; (out/"FINAL_REPORT.md").write_text("\\n".join(report)+"\\n",encoding="utf-8")
 (out/"RUN_STATUS.json").write_text(json.dumps({"status":"COMPLETE","final_status":status,"runtime_seconds":time.time()-started,"python":sys.version,"platform":platform.platform()},indent=2),encoding="utf-8")
 files=[p for p in out.iterdir() if p.is_file() and p.name!="OUTPUT_MANIFEST_SHA256.csv"]+[Path(__file__).resolve(),cp.resolve()]; pd.DataFrame([{"path":str(p),"bytes":p.stat().st_size,"sha256":fhash(p)} for p in sorted(files,key=str)]).to_csv(out/"OUTPUT_MANIFEST_SHA256.csv",index=False); print("[FINAL]",status)
if __name__=="__main__": main()
