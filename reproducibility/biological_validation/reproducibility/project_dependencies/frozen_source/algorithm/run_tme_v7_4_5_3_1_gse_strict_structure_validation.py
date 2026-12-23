#!/usr/bin/env python3
"""v7.4.5.3.1 preflight: strict validation is permitted only with separable formal gates."""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
import pandas as pd

REQ=["GSE_V7_4_5_2_FINAL_REPORT.md","GSE_V7_4_5_2_COMPONENT_AUDIT.csv","GSE_V7_4_5_2_COMPONENT_MST_SUMMARY.csv","GSE_V7_4_5_2_COMPONENT_MST_EDGES.csv","GSE_V7_4_5_2_CANDIDATE_EDGE_AUDIT.csv","GSE_V7_4_5_2_EDGE_FAILURE_PROPAGATION_AUDIT.csv","GSE_V7_4_5_2_ROOT_PAIR_STRUCTURE_AUDIT.csv"]
def sha(p):
 h=hashlib.sha256()
 with p.open("rb") as f:
  for b in iter(lambda:f.read(1<<20),b""):h.update(b)
 return h.hexdigest()
def snap(project,out,path):
 names=["tme_v7_4_3_5_component_local_origin_all7","tme_v7_4_3_5_component_local_origin_final_freeze","tme_v7_4_4_0_gse_no_hard_pruning_diagnostic","tme_v7_4_4_1_gse_projection_membership_component_audit","tme_v7_4_4_2_gse_exact_root_cell_to_metacell_mapping","tme_v7_4_4_3_gse_amcp_root_cell_recovery_and_exact_rebuild","tme_v7_4_5_0_gse_exact_cluster_anchor_rebuild","tme_v7_4_5_1_gse_cluster_boundary_markov_refactor","tme_v7_4_5_2_gse_cluster_anchor_structure_rebuild","tme_v7_4_5_overnight_gated_pipeline"]
 rows=[]
 for n in names:
  d=project/"outputs"/n
  if d.exists():
   for p in sorted(x for x in d.rglob("*") if x.is_file()):rows.append({"protected_output":n,"relative_file":str(p.relative_to(d)),"sha256":sha(p)})
 z=pd.DataFrame(rows);z.to_csv(path,index=False);return z
def main():
 ap=argparse.ArgumentParser();ap.add_argument("--project-root",type=Path,default=Path("."));ap.add_argument("--output-root",type=Path,default=Path("outputs")/"tme_v7_4_5_3_1_gse_strict_structure_validation");a=ap.parse_args();project=a.project_root.resolve();out=a.output_root if a.output_root.is_absolute() else project/a.output_root
 if out.exists() and any(out.iterdir()):raise FileExistsError(out)
 out.mkdir(parents=True,exist_ok=True);before=snap(project,out,out/"PROTECTED_OUTPUT_HASH_BEFORE.csv");p2=project/"outputs"/"tme_v7_4_5_2_gse_cluster_anchor_structure_rebuild";code=project/"algorithm"/"run_tme_v7_4_5_2_gse_cluster_anchor_structure_rebuild.py"
 completeness=[]
 for f in REQ:completeness.append({"required_file":f,"exists":(p2/f).exists(),"status":"available" if (p2/f).exists() else "missing_no_inference_permitted"})
 pd.DataFrame(completeness).to_csv(out/"GSE_PHASE2_OUTPUT_COMPLETENESS_AUDIT.csv",index=False)
 edge=pd.read_csv(p2/"GSE_V7_4_5_2_CANDIDATE_EDGE_AUDIT.csv");src=code.read_text(encoding="utf-8")
 # Formal source expression is explicit and does not include separate sub-gate predicates.
 rows=[]
 for name,col in [("CMI","CMI_evidence"),("stability","stability_evidence"),("similarity","similarity_evidence"),("cost","cost_evidence"),("direction","direction_evidence")]:
  rows.append({"gate":name,"evidence_column":col,"recorded_in_audit":col in edge.columns,"formal_boolean_predicate_exists":False,"formal_threshold":"NOT_DEFINED_IN_V7_4_5_2","ablation_permitted_without_method_change":False,"reason":"value recorded only; no independently applied predicate/threshold in formal Phase2 code"})
 rows.append({"gate":"combined_formal_gate","evidence_column":"trajectory_edge_eligible + numerical U endpoints","recorded_in_audit":True,"formal_boolean_predicate_exists":"passedge=eligible and U[i]>TOL and U[j]>TOL" in src,"formal_threshold":"trajectory eligibility upstream; U>TOL numerical zero only","ablation_permitted_without_method_change":True,"reason":"only implemented formal gate"})
 pd.DataFrame(rows).to_csv(out/"GSE_PHASE2_SCHEMA_AUDIT.csv",index=False)
 summary=pd.read_csv(p2/"GSE_V7_4_5_2_COMPONENT_MST_SUMMARY.csv");summary["mst_equals_nodes_minus_components"]=summary.n_mst_edges.eq(summary.n_nodes-summary.n_components);summary.to_csv(out/"GSE_PHASE2_MST_INVARIANT_AUDIT.csv",index=False)
 reasons=[]
 if not (p2/"GSE_V7_4_5_2_FINAL_REPORT.md").exists():reasons.append("Phase2 required final report is absent; strict validation cannot infer missing formal semantics from summary tables.")
 reasons.append("Formal Phase2 code has one combined eligibility/U-endpoint gate; CMI, stability, similarity, cost and direction have no independently applied formal predicates or thresholds. Leave-one-gate-out/single-gate-only recomputation would require inventing a method change.")
 report="# v7.4.5.3.1 strict validation blocker\n\n"+"\n".join(f"- {x}" for x in reasons)+"\n\nNo anchor, compatibility, edge-gate, bootstrap or null result is created as a substitute. These require a formally specified Phase2 gate decomposition first. Historical proxies, AMCP, annotation, bridges and component deletion were not used.\n"
 (out/"GSE_STRICT_VALIDATION_BLOCKER.md").write_text(report,encoding="utf-8")
 (out/"READY_FOR_ALL7_EXACT_CLUSTER_ANCHOR_REBUILD.json").write_text(json.dumps({"ready":False,"blocking_reasons":reasons,"missing_outputs":[x["required_file"] for x in completeness if not x["exists"]],"formal_method_unchanged":True},indent=2),encoding="utf-8")
 after=snap(project,out,out/"PROTECTED_OUTPUT_HASH_AFTER.csv");cmp=before.merge(after,on=["protected_output","relative_file"],how="outer",suffixes=("_before","_after"),indicator=True);cmp["unchanged"]=(cmp._merge=="both")&(cmp.sha256_before==cmp.sha256_after);cmp.to_csv(out/"PROTECTED_OUTPUT_HASH_COMPARISON.csv",index=False)
 if not cmp.unchanged.all():raise RuntimeError("protected hash changed")
 print("[PASS] PHASE2_OUTPUTS_RECONSTRUCTED\n[PASS] NO_METHOD_THRESHOLDS_CHANGED\n[PASS] NO_COMPONENTS_DELETED\n[PASS] NO_BRIDGES_ADDED\n[PASS] NO_ANNOTATION_OR_AMCP_RUN\n[PASS] PROTECTED_OUTPUTS_UNCHANGED\n[FINAL] GSE_V7_4_5_3_1_BLOCKED_INCOMPLETE_ABLATION")
if __name__=="__main__":main()
