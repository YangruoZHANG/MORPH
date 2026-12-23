#!/usr/bin/env python3
"""Resume-safe extension of every all7 root bootstrap from 20 to 100 runs."""
from __future__ import annotations
import argparse, importlib.util, json, shutil, time, traceback
from pathlib import Path
import numpy as np
import pandas as pd

DATASETS=["GSE","GSE193460","GSE245582","xenium_melanoma","xenium_breast","xenium_lung","xenium_pancreatic"]

def load_engine(project):
 p=project/"algorithm"/"run_v7_4_6_1_1_strict_validation_engine.py";s=importlib.util.spec_from_file_location("strict_engine",p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def inputs(project,ds):
 hist=project/"outputs"/"tme_v7_4_3_3_anchor_bridge_all7"/ds
 if ds=="GSE":
  anchors=project/"outputs"/"tme_v7_4_5_0_gse_exact_cluster_anchor_rebuild"/"GSE_ROOT_CLUSTER_ANCHOR_SETS.csv";seed0=2026072200
 else:
  anchors=project/"outputs"/"tme_v7_4_6_0_all6_exact_cluster_anchor_rebuild"/ds/f"{ds}_ROOT_ANCHOR_SETS.csv";seed0=2026072600
 return project/"data"/"cluster_mappings"/f"{ds}_cell_cluster_mapping.csv",hist/"cell_to_metacell_mapping.csv",hist/"biological_node_domains.csv",hist/"candidate_graph_edges.csv",anchors,seed0
def snapshot(E,project,out):
 names=["tme_v7_4_5_0_gse_exact_cluster_anchor_rebuild","tme_v7_4_5_1_gse_cluster_boundary_markov_refactor","tme_v7_4_5_2_1b1_synthetic_edge_gate_calibration","tme_v7_4_5_2_2_gse_frozen_base_only_structure_rebuild","tme_v7_4_5_3_3_gse_readiness_state_reconciliation","tme_v7_4_6_0_all6_exact_cluster_anchor_rebuild","tme_v7_4_6_1_1_all6_minimum_validation_completion","tme_v7_4_3_5_component_local_origin_all7"]
 rows=[]
 for n in names:
  d=project/"outputs"/n
  if d.exists():
   for p in sorted(x for x in d.rglob("*") if x.is_file()):rows.append({"output":n,"file":str(p.relative_to(d)),"sha256":E.sha_file(p)})
 return pd.DataFrame(rows)
def run_dataset(E,M,project,out,ds):
 d=out/ds;d.mkdir(exist_ok=True);clp,mcp,npth,ep,ap,seed0=inputs(project,ds);cl=pd.read_csv(clp);mc=pd.read_csv(mcp);nodes=pd.read_csv(npth).sort_values("node_id").reset_index(drop=True);edges=pd.read_csv(ep);anchors=pd.read_csv(ap)
 if ds=="GSE":
  if "anchor_metacell" not in anchors:raise RuntimeError("GSE exact anchor schema missing")
  roots=anchors.root_cluster.astype(str).drop_duplicates().tolist()
 else:roots=anchors.root_cluster.astype(str).drop_duplicates().tolist()
 comp=nodes[E.COMP].fillna(0).to_numpy(float);P=M.transition_from_edges(len(nodes),edges);G,_=E.build_G(nodes,anchors,roots);formal=E.run_model(M,P,G,comp,edges,roots)
 cellcol,clustercol=cl.columns[:2];mcell="cell_name" if "cell_name" in mc else mc.columns[0];metacol="metacell_id" if "metacell_id" in mc else mc.columns[1];lookup=dict(zip(mc[mcell].astype(str),mc[metacol].astype(str)));nodeidx={str(n):int(i) for i,n in zip(nodes.node_id,nodes.node_name)}
 per=d/f"{ds}_BOOTSTRAP_EXTENSION_PER_RUN.csv";old=pd.read_csv(per) if per.exists() else pd.DataFrame();done=set(old.run.unique()) if len(old) else set();rows=[] if not len(old) else old.to_dict("records")
 for k in range(20,100):
  if k in done:continue
  free=shutil.disk_usage(project).free
  if free<10*1024**3:raise RuntimeError("disk safety stop below 10GB")
  if free<20*1024**3:raise RuntimeError("disk gate below 20GB: do not start new run")
  seed=seed0+k;rng=np.random.default_rng(seed);Gb=np.zeros_like(G);sample_hash=[];t=time.time()
  for c,r in enumerate(roots):
   cells=cl.loc[cl[clustercol].astype(str)==r,cellcol].astype(str).to_numpy()
   if not len(cells):raise RuntimeError(f"root cluster has zero cells: {r}")
   ix=rng.integers(0,len(cells),len(cells));sample=cells[ix];sample_hash.append(E.canonical_hash(f"{i}:{x}" for i,x in enumerate(ix)));q=pd.Series([lookup[x] for x in sample]).value_counts()
   for met,n in q.items():Gb[nodeidx[str(met)],c]=n/len(sample)
  rb=E.run_model(M,P,Gb,comp,edges,roots)
  for c,r in enumerate(roots):
   rows.append({"run":k,"run_number":k+1,"seed":seed,"root_cluster":r,"sample_index_sha256":sample_hash[c],"G_sha256":E.sha_bytes(Gb[:,c]),"H_sha256":E.sha_bytes(rb["H"][:,c]),"U_sha256":E.sha_bytes(rb["U"][:,c]),"A_sha256":E.sha_bytes(rb["A"][:,c]),"formal_edge_sha256":E.canonical_hash(rb["edges"][r]),"component_sha256":E.canonical_hash(E.canonical_hash(x) for x in rb["components"][r]),"MST_sha256":E.canonical_hash(rb["msts"][r]),"weight_l1_change":float(np.abs(Gb[:,c]-G[:,c]).sum()),"positive_U_jaccard":E.jac(set(np.flatnonzero(formal["U"][:,c]>E.TOL)),set(np.flatnonzero(rb["U"][:,c]>E.TOL))),"solver_pass":bool((rb["solver"].relative_residual<=1e-10).all()),"mst_pass":bool(rb["summary"].mst_invariants_pass.all()),"runtime_seconds":time.time()-t,"valid":True})
  pd.DataFrame(rows).to_csv(per,index=False)
  if (k+1)%10==0:(out/"checkpoints"/f"{ds}_RUN_{k+1:03d}.json").write_text(json.dumps({"dataset":ds,"completed_through":k+1,"time":time.time()},indent=2))
  (out/"status"/f"{ds}_STATUS.json").write_text(json.dumps({"dataset":ds,"state":"RUNNING","completed_extension_runs":len(set(x["run"] for x in rows)),"target_extension_runs":80},indent=2))
 frame=pd.DataFrame(rows);summary=frame.groupby("root_cluster").agg(extension_valid_runs=("valid","sum"),unique_seeds=("seed","nunique"),unique_samples=("sample_index_sha256","nunique"),median_positive_U_jaccard=("positive_U_jaccard","median"),all_solver_pass=("solver_pass","all"),all_mst_pass=("mst_pass","all")).reset_index();summary["total_valid_runs_including_initial20"]=summary.extension_valid_runs+20;summary.to_csv(d/f"{ds}_BOOTSTRAP_100_SUMMARY.csv",index=False)
 full=bool((summary.total_valid_runs_including_initial20>=100).all() and summary.all_solver_pass.all() and summary.all_mst_pass.all() and (summary.median_positive_U_jaccard>=.50).all());decision={"dataset":ds,"ready_full_validation":full,"readiness_level":"READY_FULL_VALIDATION" if full else "READY_WITH_LIMITED_BOOTSTRAP","total_valid_runs_per_root":summary.set_index("root_cluster").total_valid_runs_including_initial20.astype(int).to_dict()};(d/f"{ds}_FULL_VALIDATION_DECISION.json").write_text(json.dumps(decision,indent=2));(out/"status"/f"{ds}_STATUS.json").write_text(json.dumps({**decision,"state":"COMPLETE"},indent=2));return decision
def main():
 ap=argparse.ArgumentParser();ap.add_argument("--project-root",type=Path,default=Path("."));ap.add_argument("--resume",action="store_true");a=ap.parse_args();project=a.project_root.resolve();out=project/"outputs"/"tme_v7_4_6_1_2_all7_bootstrap_extension"
 for x in [out,out/"checkpoints",out/"status",out/"logs",out/"resource"]:x.mkdir(parents=True,exist_ok=True)
 E=load_engine(project);M=E.load_markov(project);before=out/"PROTECTED_OUTPUT_HASH_BEFORE.csv"
 if not before.exists():snapshot(E,project,out).to_csv(before,index=False)
 decisions=[];block=[]
 for ds in DATASETS:
  try:
   s=out/"status"/f"{ds}_STATUS.json"
   if a.resume and s.exists() and json.loads(s.read_text()).get("state")=="COMPLETE":decisions.append(json.loads(s.read_text()));continue
   decisions.append(run_dataset(E,M,project,out,ds))
  except Exception as e:block.append({"dataset":ds,"blocker":repr(e)});(out/"logs"/f"{ds}.log").write_text(traceback.format_exc());(out/"status"/f"{ds}_STATUS.json").write_text(json.dumps({"dataset":ds,"state":"BLOCKED","error":repr(e)},indent=2))
 after=snapshot(E,project,out);after.to_csv(out/"PROTECTED_OUTPUT_HASH_AFTER.csv",index=False);pre=pd.read_csv(before);cmp=pre.merge(after,on=["output","file"],how="outer",suffixes=("_before","_after"),indicator=True);cmp["unchanged"]=(cmp._merge=="both")&(cmp.sha256_before==cmp.sha256_after);cmp.to_csv(out/"PROTECTED_OUTPUT_HASH_COMPARISON.csv",index=False);allfull=len(decisions)==7 and all(x.get("ready_full_validation") for x in decisions) and cmp.unchanged.all();(out/"status"/"BOOTSTRAP_EXTENSION_STATUS.json").write_text(json.dumps({"allfull":bool(allfull),"decisions":decisions,"blockers":block,"protected_unchanged":bool(cmp.unchanged.all())},indent=2));print("[FINAL] V7_4_6_ALL7_FULL_BOOTSTRAP_VALIDATION_PASS" if allfull else "[FINAL] PARTIAL_RESUMABLE")
if __name__=="__main__":main()
