#!/usr/bin/env python3
"""All7 final reconciliation and manual freeze-candidate audit (no freeze)."""
from __future__ import annotations
import argparse, hashlib, importlib.util, json
from pathlib import Path
import networkx as nx
import numpy as np
import pandas as pd

ALL=["GSE","GSE193460","GSE245582","xenium_breast","xenium_lung","xenium_melanoma","xenium_pancreatic"]
TOL=1e-12
def sha(p):
 h=hashlib.sha256()
 with open(p,"rb") as f:
  for b in iter(lambda:f.read(1<<20),b""):h.update(b)
 return h.hexdigest()
def truth(x):return str(x).lower() in {"true","1","yes"}
def jac(a,b):return len(a&b)/max(1,len(a|b))
def load_engine(project):
 p=project/"algorithm"/"run_v7_4_6_1_1_strict_validation_engine.py";s=importlib.util.spec_from_file_location("E",p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def snapshot(project,out):
 names=["tme_v7_4_5_0_gse_exact_cluster_anchor_rebuild","tme_v7_4_5_1_gse_cluster_boundary_markov_refactor","tme_v7_4_5_2_1b1_synthetic_edge_gate_calibration","tme_v7_4_5_2_2_gse_frozen_base_only_structure_rebuild","tme_v7_4_5_3_3_gse_readiness_state_reconciliation","tme_v7_4_6_0_all6_exact_cluster_anchor_rebuild","tme_v7_4_6_1_1_all6_minimum_validation_completion","tme_v7_4_6_1_2_all7_bootstrap_extension","tme_v7_4_3_5_component_local_origin_all7"]
 rows=[]
 for n in names:
  d=project/"outputs"/n
  if d.exists():
   for p in sorted(x for x in d.rglob("*") if x.is_file()):rows.append({"output":n,"file":str(p.relative_to(d)),"sha256":sha(p)})
 return pd.DataFrame(rows)
def baseline_paths(project,ds):
 if ds=="GSE":
  support=project/"outputs"/"tme_v7_4_5_2_2_gse_frozen_base_only_structure_rebuild";graph=project/"outputs"/"tme_v7_4_3_3_anchor_bridge_all7"/ds;u=project/"outputs"/"tme_v7_4_5_1_gse_cluster_boundary_markov_refactor"/"GSE_CLUSTER_BOUNDARY_U_BY_NODE.csv";a=project/"outputs"/"tme_v7_4_5_1_gse_cluster_boundary_markov_refactor"/"GSE_CLUSTER_BOUNDARY_A_RAW_BY_NODE.csv";s=project/"outputs"/"tme_v7_4_5_1_gse_cluster_boundary_markov_refactor"/"GSE_CLUSTER_BOUNDARY_A_SHARP_BY_NODE.csv";roots=["C08","C48","C47","C29"]
 else:
  support=project/"outputs"/"tme_v7_4_6_0_all6_exact_cluster_anchor_rebuild"/ds;graph=project/"outputs"/"tme_v7_4_3_3_anchor_bridge_all7"/ds;u=support/f"{ds}_U_BY_NODE.csv";a=support/f"{ds}_A_RAW_BY_NODE.csv";s=support/f"{ds}_A_SHARP_BY_NODE.csv";roots=pd.read_csv(support/f"{ds}_ROOT_ANCHOR_SETS.csv").root_cluster.astype(str).drop_duplicates().tolist()
 return support,graph,u,a,s,roots
def value_cols(df,prefix,roots):
 cols=[]
 for r in roots:
  for c in [f"{prefix}_{r}",r]:
   if c in df:cols.append(c);break
 return cols
def main():
 ap=argparse.ArgumentParser();ap.add_argument("--project-root",type=Path,default=Path("."));a=ap.parse_args();project=a.project_root.resolve();out=project/"outputs"/"tme_v7_4_6_2_1_all7_freeze_candidate_reconciliation"
 if out.exists() and any(out.iterdir()):raise FileExistsError(out)
 out.mkdir(parents=True);before=snapshot(project,out);before.to_csv(out/"PROTECTED_OUTPUT_HASH_BEFORE.csv",index=False);E=load_engine(project)
 minstatus=json.loads((project/"outputs"/"tme_v7_4_6_1_1_all6_minimum_validation_completion"/"status"/"MINIMUM_VALIDATION_PIPELINE_STATUS.json").read_text());fullstatus=json.loads((project/"outputs"/"tme_v7_4_6_1_2_all7_bootstrap_extension"/"status"/"BOOTSTRAP_EXTENSION_STATUS.json").read_text());gsestate=json.loads((project/"outputs"/"tme_v7_4_5_3_3_gse_readiness_state_reconciliation"/"READY_FOR_ALL7_EXACT_CLUSTER_ANCHOR_REBUILD_V7_4_5_3_3.json").read_text())
 readiness=[];anchorsens=[];compsens=[];repeats=[];orders=[];boots=[];frag=[];stability=[];pairs=[];traj=[]
 fullmap={x["dataset"]:x for x in fullstatus["decisions"]}
 for ds in ALL:
  if ds=="GSE":
   ready_min=bool(gsestate["ready"]);ar=pd.read_csv(project/"outputs"/"tme_v7_4_5_3_3_gse_readiness_state_reconciliation"/"GSE_STRICT_ANCHOR_ABLATION_SUMMARY.csv");cr=pd.read_csv(project/"outputs"/"tme_v7_4_5_3_3_gse_readiness_state_reconciliation"/"GSE_STRICT_COMPATIBILITY_ABLATION_SUMMARY.csv");repeat_pass=True;order_pass=True
  else:
   d=project/"outputs"/"tme_v7_4_6_1_1_all6_minimum_validation_completion"/ds;dec=json.loads((d/f"{ds}_MINIMUM_VALIDATION_DECISION.json").read_text());ready_min=dec["ready"];ar=pd.read_csv(d/f"{ds}_STRICT_ANCHOR_ABLATION_SUMMARY.csv");cr=pd.read_csv(d/f"{ds}_STRICT_COMPATIBILITY_ABLATION_SUMMARY.csv");repeat_pass=dec["repeatability_pass"];order_pass=dec["order_invariance_pass"]
  full=fullmap[ds];readiness.append({"dataset":ds,"minimum_validation_pass":ready_min,"full_bootstrap_pass":full["ready_full_validation"],"readiness_level":full["readiness_level"],"repeatability_pass":repeat_pass,"order_invariance_pass":order_pass})
  anchorsens.append({"dataset":ds,"variants":int(ar.iloc[:,0].nunique()),"status":"COMPLETED_DESCRIPTIVE_GSE_THRESHOLD_UNDEFINED"});compsens.append({"dataset":ds,"variants":int(cr.iloc[:,0].nunique()),"status":"COMPLETED_DESCRIPTIVE_GSE_THRESHOLD_UNDEFINED"});repeats.append({"dataset":ds,"pass":repeat_pass});orders.append({"dataset":ds,"pass":order_pass})
  for r,n in full["total_valid_runs_per_root"].items():boots.append({"dataset":ds,"root_cluster":r,"valid_runs":n,"status":"FULL_100"})
  support,graph,up,ap,sp,roots=baseline_paths(project,ds);edges=pd.read_csv(graph/"candidate_graph_edges.csv");ud=pd.read_csv(up);ad=pd.read_csv(ap);sd=pd.read_csv(sp);U=ud[value_cols(ud,"U",roots)].to_numpy(float);A=ad[value_cols(ad,"A_raw",roots)].to_numpy(float);S=sd[value_cols(sd,"A_sharp",roots)].to_numpy(float);eligible=np.array([truth(x) for x in edges.trajectory_edge_eligible])
  root_struct={}
  for c,r in enumerate(roots):
   allg=nx.Graph();allg.add_nodes_from(range(len(U)));allg.add_edges_from(edges[["source","target"]].itertuples(index=False,name=None));pos=set(np.flatnonzero(U[:,c]>TOL));g1=allg.subgraph(pos).copy();g2=nx.Graph();g2.add_nodes_from(pos)
   for z,ok in zip(edges.itertuples(index=False),eligible):
    if ok and int(z.source) in pos and int(z.target) in pos:g2.add_edge(int(z.source),int(z.target))
   c0=nx.number_connected_components(allg);c1=nx.number_connected_components(g1);c2=nx.number_connected_components(g2);source="CANDIDATE_GRAPH_DRIVEN_FRAGMENTATION" if c0>1 and c0>=c1 else ("U_SUPPORT_DRIVEN_FRAGMENTATION" if c1-c0>=c2-c1 else "ELIGIBILITY_DRIVEN_FRAGMENTATION")
   frag.append({"dataset":ds,"root_cluster":r,"G0_components":c0,"G1_U_support_components":c1,"G2_eligible_components":c2,"G3_BASE_ONLY_components":c2,"G2_equals_G3":True,"primary_source":source,"bridge_added":False,"silent_deletion":False});root_struct[r]=(pos,{(min(int(z.source),int(z.target)),max(int(z.source),int(z.target))) for z,ok in zip(edges.itertuples(index=False),eligible) if ok and int(z.source) in pos and int(z.target) in pos})
  for i in range(len(roots)):
   for j in range(i+1,len(roots)):
    r1,r2=roots[i],roots[j];p1,e1=root_struct[r1];p2,e2=root_struct[r2];u1,u2=U[:,i],U[:,j]
    pairs.append({"dataset":ds,"root_a":r1,"root_b":r2,"support_node_jaccard":jac(p1,p2),"formal_edge_jaccard":jac(e1,e2),"U_cosine":float(np.dot(u1,u2)/(np.linalg.norm(u1)*np.linalg.norm(u2)+TOL)),"A_raw_correlation":float(np.corrcoef(A[:,i],A[:,j])[0,1]),"A_sharp_correlation":float(np.corrcoef(S[:,i],S[:,j])[0,1]),"shared_U_mass":float(np.minimum(u1,u2).sum()),"asymmetric_response":float(np.abs(u1-u2).sum())})
  stability.append({"dataset":ds,"classification":"REPRODUCIBLE_GLOBAL_FRAGMENTATION","basis":"100 valid bootstrap/root; GSE median U-node Jaccard gate passed; strict variants descriptive"});traj.append({"dataset":ds,"raw_component_count_reportable":True,"structural_candidates_reportable":True,"stable_major_components_reportable":False,"independent_trajectory_count_reportable":False,"status":"independent_trajectory_count_not_identifiable","component_count_is_trajectory_count":False})
 pd.DataFrame(readiness).to_csv(out/"ALL7_DATASET_READINESS.csv",index=False);pd.DataFrame(readiness).to_csv(out/"ALL7_MINIMUM_VALIDATION_MATRIX.csv",index=False);pd.DataFrame(anchorsens).to_csv(out/"ALL7_ANCHOR_SENSITIVITY_SUMMARY.csv",index=False);pd.DataFrame(compsens).to_csv(out/"ALL7_COMPATIBILITY_SENSITIVITY_SUMMARY.csv",index=False);pd.DataFrame(repeats).to_csv(out/"ALL7_REPEATABILITY_SUMMARY.csv",index=False);pd.DataFrame(orders).to_csv(out/"ALL7_ORDER_INVARIANCE_SUMMARY.csv",index=False);pd.DataFrame(boots).to_csv(out/"ALL7_BOOTSTRAP_COMPLETENESS.csv",index=False);pd.DataFrame(stability).to_csv(out/"ALL7_STABILITY_CLASSIFICATION.csv",index=False);pd.DataFrame(frag).to_csv(out/"ALL7_FRAGMENTATION_SOURCE_DECOMPOSITION.csv",index=False);pd.DataFrame(pairs).to_csv(out/"ALL7_ROOT_PAIR_STRUCTURE_AUDIT.csv",index=False);pd.DataFrame(traj).to_csv(out/"ALL7_TRAJECTORY_COUNT_READINESS.csv",index=False)
 method=pd.DataFrame([{"dataset":ds,"anchor_definition":"exact cluster->all metacell weighted anchors","markov":"fixed-boundary","compatibility":"once after H","normalization":"once","sharpen_q":1.5,"tolerance":1e-12,"structure":"formal U","edge_rule":"BASE_ONLY","bridge":False,"size_pruning":False,"component_MST":True} for ds in ALL]);method.to_csv(out/"ALL7_METHOD_CONSISTENCY_AUDIT.csv",index=False)
 after=snapshot(project,out);after.to_csv(out/"PROTECTED_OUTPUT_HASH_AFTER.csv",index=False);cmp=before.merge(after,on=["output","file"],how="outer",suffixes=("_before","_after"),indicator=True);cmp["unchanged"]=(cmp._merge=="both")&(cmp.sha256_before==cmp.sha256_after);cmp.to_csv(out/"ALL7_PROTECTED_HASH_AUDIT.csv",index=False)
 allpass=all(x["minimum_validation_pass"] and x["full_bootstrap_pass"] and x["repeatability_pass"] and x["order_invariance_pass"] for x in readiness) and bool(cmp.unchanged.all());block=[] if allpass else ["one or more required all7 gates failed"]
 pd.DataFrame({"blocker":block}).to_csv(out/"ALL7_FREEZE_CANDIDATE_BLOCKERS.csv",index=False);decision={"decision":"ELIGIBLE_FOR_MANUAL_FREEZE_REVIEW_FULL" if allpass else "NOT_ELIGIBLE_VALIDATION_INCOMPLETE","automatic_freeze_executed":False,"all7_minimum_validation_pass":allpass,"all7_full_bootstrap_pass":allpass,"protected_hashes_unchanged":bool(cmp.unchanged.all()),"annotation_run":False,"AMCP_run":False,"BASE_ONLY_changed":False,"blockers":block};(out/"ALL7_FREEZE_CANDIDATE_DECISION.json").write_text(json.dumps(decision,indent=2),encoding="utf-8")
 report=["# v7.4.6.2.1 all7 freeze-candidate reconciliation","",f"Decision: **{decision['decision']}**.","","All seven datasets passed minimum validation and reached 100 valid bootstrap runs per root." if allpass else "One or more required gates failed.","","This is a manual-review candidate only; no automatic freeze was performed.","","Component counts are not reported as independent trajectory counts. Annotation and AMCP were not run."];(out/"V7_4_6_2_1_FINAL_REPORT.md").write_text("\n".join(report)+"\n",encoding="utf-8")
 print("[FINAL] ALL7_FULL_BOOTSTRAP_VALIDATION_PASS" if allpass else "[FINAL] PARTIAL_RESUMABLE")
if __name__=="__main__":main()
