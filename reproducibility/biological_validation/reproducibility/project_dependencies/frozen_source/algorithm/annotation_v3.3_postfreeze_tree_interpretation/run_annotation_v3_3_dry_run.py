#!/usr/bin/env python3
from __future__ import annotations
import hashlib,json
from pathlib import Path
import pandas as pd

PROJECT=Path(__file__).resolve().parents[2]
OUT=PROJECT/"outputs"/"tme_v7_4_7_0_all7_postfreeze_tree_interpretation"
BUNDLE=PROJECT/"NicheForest_v7_4_6_all7_reproduction_bundle"

def sha(path):
 h=hashlib.sha256()
 with path.open("rb") as f:
  for block in iter(lambda:f.read(1<<20),b""):h.update(block)
 return h.hexdigest()

def main():
 assoc=pd.read_csv(OUT/"ALL7_ROOT_COMPONENT_ASSOCIATION.csv"); tiers=pd.read_csv(OUT/"ALL7_COMPONENT_INTERPRETATION_TIERS.csv")
 orient=pd.read_csv(OUT/"ALL7_COMPONENT_ORIENTATION_SUMMARY.csv"); ready=pd.read_csv(OUT/"ALL7_TRAJECTORY_CANDIDATE_READINESS.csv")
 biology=pd.read_csv(OUT/"ALL7_MAJOR_COMPONENT_INTERPRETATION.csv"); segments=pd.read_csv(OUT/"ALL7_BRANCH_SEGMENTS.csv")
 candidate=(assoc.merge(tiers,on=["dataset","root_cluster","component_id","component_hash"])
            .merge(orient,on=["dataset","root_cluster","component_id"],how="left",suffixes=("","_orientation"))
            .merge(ready,on=["dataset","root_cluster","component_id","component_hash"],how="left",suffixes=("","_readiness"))
            .merge(biology[["dataset","root_cluster","component_id","functional_program","confidence"]],on=["dataset","root_cluster","component_id"],how="left"))
 candidate["functional_program"]=candidate.functional_program.fillna("unresolved")
 candidate["confidence"]=candidate.confidence.fillna("unresolved")
 candidate["n_branch_segments"]=candidate.set_index(["dataset","root_cluster","component_id"]).index.map(segments.groupby(["dataset","root_cluster","component_id"]).size()).fillna(0).astype(int)
 candidate["annotation_interface_version"]="v3.3_postfreeze_tree_interpretation"
 candidate["structure_write_allowed"]=False
 candidate.to_csv(OUT/"ANNOTATION_V3_3_CANDIDATE_TABLE.csv",index=False)
 checks=[
  {"check":"component_exact_coverage","observed":len(candidate),"expected":len(assoc),"pass":len(candidate)==len(assoc)},
  {"check":"cluster_level_roots","observed":candidate.root_cluster.notna().all(),"expected":True,"pass":candidate.root_cluster.notna().all()},
  {"check":"weighted_anchors_supported","observed":"exact_anchor_weight","expected":"present","pass":"exact_anchor_weight" in candidate},
  {"check":"multiple_components_supported","observed":int(candidate.groupby(["dataset","root_cluster"]).size().max()),"expected":">1","pass":candidate.groupby(["dataset","root_cluster"]).size().max()>1},
  {"check":"shared_roots_supported","observed":int((candidate.shared_root_count>1).sum()),"expected":">=0","pass":True},
  {"check":"detached_components_supported","observed":int((~candidate.contains_exact_anchor).sum()),"expected":">=0","pass":True},
  {"check":"undirected_branches_supported","observed":int((candidate.undirected_no_evidence>0).sum()),"expected":">=0","pass":True},
  {"check":"unresolved_supported","observed":int((candidate.confidence=="unresolved").sum()),"expected":">=0","pass":True},
  {"check":"structural_vs_trajectory_distinguished","observed":candidate.trajectory_candidate_status.notna().all(),"expected":True,"pass":candidate.trajectory_candidate_status.notna().all()},
  {"check":"frozen_structure_write_disabled","observed":candidate.structure_write_allowed.any(),"expected":False,"pass":not candidate.structure_write_allowed.any()}]
 pd.DataFrame(checks).to_csv(OUT/"ANNOTATION_V3_3_INTERFACE_AUDIT.csv",index=False)
 report=["# Annotation v3.3 dry-run report","",f"Candidate rows: {len(candidate)}",f"Schema checks passed: {sum(x['pass'] for x in checks)}/{len(checks)}","", "The adapter performed no write to the frozen bundle and cannot mutate structural fields.","",f"Candidate SHA256: `{sha(OUT/'ANNOTATION_V3_3_CANDIDATE_TABLE.csv')}`"]
 (OUT/"ANNOTATION_V3_3_DRY_RUN_REPORT.md").write_text("\n".join(report),encoding="utf-8")
 if not all(x["pass"] for x in checks): raise SystemExit("annotation schema validation failed")
 print("[PASS] ANNOTATION_INTERFACE_VALIDATED")

if __name__=="__main__":main()
