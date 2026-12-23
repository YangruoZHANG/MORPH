#!/usr/bin/env python3
"""Resumable all-six exact-cluster-anchor BASE_ONLY pipeline (no AMCP/annotation)."""
from __future__ import annotations
import argparse, hashlib, importlib.util, json, os, shutil, time
from pathlib import Path
import anndata as ad
import networkx as nx
import numpy as np
import pandas as pd

DATASETS=["GSE193460","GSE245582","xenium_breast","xenium_lung","xenium_melanoma","xenium_pancreatic"]
TOL=1e-12; BOOT=20; ROOT=Path(".")
COMP=["frac_tumor_epithelial","frac_lymphoid","frac_myeloid","frac_endothelial_vascular","frac_stromal_fibroblast","frac_perivascular_smooth_muscle"]

def sha(p):
 h=hashlib.sha256()
 with open(p,"rb") as f:
  for b in iter(lambda:f.read(1<<20),b""):h.update(b)
 return h.hexdigest()
def b(x): return str(x).lower() in {"true","1","yes"}
def load_markov(project):
 p=project/"algorithm"/"CASCAT-MR-CMI-E-Gate_v7.4.5.1_gse_cluster_boundary_markov_refactor"/"cluster_boundary_markov.py"; s=importlib.util.spec_from_file_location("m",p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def paths(project,ds):
 raw=next(x for x in (project/"data").glob(f"*/{ds}.h5ad") if x.parent.name!="metacell_inputs")
 hist=project/"outputs"/"tme_v7_4_3_3_anchor_bridge_all7"/ds
 return raw,project/"data"/"cluster_mappings"/f"{ds}_cell_cluster_mapping.csv",hist/"cell_to_metacell_mapping.csv",project/"data"/"选择的root"/f"selected_roots_{ds.replace('xenium_','')}.csv",hist/"biological_node_domains.csv",hist/"candidate_graph_edges.csv"
def structure(U,edges,roots):
 out=[]; details=[]; msets={}; elig=np.array([b(x) for x in edges.trajectory_edge_eligible])
 for c,r in enumerate(roots):
  ids=set(np.flatnonzero(U[:,c]>TOL)); g=nx.Graph();g.add_nodes_from(ids)
  for z,ok in zip(edges.itertuples(index=False),elig):
   if ok and int(z.source) in ids and int(z.target) in ids:g.add_edge(int(z.source),int(z.target),cost=float(getattr(z,"d_global",1)))
  comps=sorted(nx.connected_components(g),key=lambda x:(min(x),len(x)));ms=set();m=[]
  for ci,n in enumerate(comps):
   t=nx.minimum_spanning_tree(g.subgraph(n),weight="cost") if len(n)>1 else nx.Graph(); mass=float(U[list(n),c].sum());m.append(mass)
   for i,j in t.edges():ms.add((min(i,j),max(i,j)))
   details.append({"root_cluster":r,"component_id":ci,"n_nodes":len(n),"n_edges":g.subgraph(n).number_of_edges(),"U_mass":mass,"n_mst_edges":t.number_of_edges(),"mst_invariant":t.number_of_edges()==max(0,len(n)-1)})
  m=np.array(sorted(m,reverse=True));total=float(U[:,c].sum())
  out.append({"root_cluster":r,"n_nodes":len(ids),"n_edges":g.number_of_edges(),"n_components":len(comps),"singleton_components":sum(len(x)==1 for x in comps),"n_mst_edges":len(ms),"largest_component_mass_fraction":float(m[0]/total) if len(m) and total>TOL else np.nan,"top5_mass_fraction":float(m[:5].sum()/total) if total>TOL else np.nan,"top10_mass_fraction":float(m[:10].sum()/total) if total>TOL else np.nan,"total_U_mass":total,"all_mst_invariants_pass":all(x["mst_invariant"] for x in details if x["root_cluster"]==r)})
  msets[r]=ms
 return pd.DataFrame(out),pd.DataFrame(details),msets
def run(P,G,comp,edges,roots,M):
 C=M.compute_cluster_compatibility(comp,G)[0];z=M.solve_fixed_boundary_response(P,G,roots);U=M.unnormalized_response(z.harmonic,C,G);A,no=M.normalize_root_competition_once(U);S=M.sharpen_once(A,1.5);return z.harmonic,U,A,S,C,structure(U,edges,roots)
def writewide(out,nodes,x,prefix,roots):
 d=nodes[["node_id","node_name"]].copy()
 for i,r in enumerate(roots):d[f"{prefix}_{r}"]=x[:,i]
 d.to_csv(out,index=False)
def process(project,ds,M,out0,out1,status,logs):
 start=time.time();o=out0/ds;o.mkdir(parents=True,exist_ok=True);log=logs/f"{ds}.log"
 def say(x):log.open("a",encoding="utf-8").write(x+"\n")
 try:
  raw,clp,mcp,rp,npth,ep=paths(project,ds); files=[raw,clp,mcp,rp,npth,ep]
  if not all(x.exists() for x in files):raise RuntimeError("missing required formal input")
  a=ad.read_h5ad(raw,backed="r");cl=pd.read_csv(clp);mc=pd.read_csv(mcp);rootsdf=pd.read_csv(rp);nodes=pd.read_csv(npth).sort_values("node_id").reset_index(drop=True);edges=pd.read_csv(ep)
  cellcol=cl.columns[0]; clustercol=cl.columns[1]; mcell="cell_name" if "cell_name" in mc else mc.columns[0]; metacol="metacell_id" if "metacell_id" in mc else mc.columns[1]
  sets=[set(a.obs_names.astype(str)),set(cl[cellcol].astype(str)),set(mc[mcell].astype(str))]; aligned=sets[0]==sets[1]==sets[2] and not cl[cellcol].duplicated().any() and not mc[mcell].duplicated().any()
  inv=pd.DataFrame([{"kind":k,"path":str(x.relative_to(project)),"sha256":sha(x),"size_bytes":x.stat().st_size} for k,x in zip(["h5ad","cluster_mapping","cell_to_metacell","selected_roots","nodes","candidate_edges"],files)]);inv.to_csv(o/f"{ds}_INPUT_FILE_INVENTORY.csv",index=False)
  pd.DataFrame([{"h5ad_cells":len(sets[0]),"cluster_cells":len(sets[1]),"metacell_cells":len(sets[2]),"exact_set_equal":aligned,"nearest_id_fallback":False,"row_index_fallback":False,"fuzzy_matching":False}]).to_csv(o/f"{ds}_CELL_UNIVERSE_ALIGNMENT.csv",index=False)
  if not aligned:raise RuntimeError("BLOCKED_INPUT_ALIGNMENT")
  roots=rootsdf[rootsdf.columns[0]].astype(str).tolist(); lookup=dict(zip(mc[mcell].astype(str),mc[metacol].astype(str))); nodeidx={str(v):i for i,v in enumerate(nodes.node_name)};G=np.zeros((len(nodes),len(roots)))
  ar=[]
  for c,r in enumerate(roots):
   cells=cl.loc[cl[clustercol].astype(str)==r,cellcol].astype(str).tolist()
   if not cells:raise RuntimeError(f"selected root absent: {r}")
   mets=pd.Series([lookup[x] for x in cells]).value_counts(sort=False)
   for met,n in mets.items():
    if met not in nodeidx:raise RuntimeError(f"metacell not in candidate graph: {met}")
    w=float(n/len(cells));G[nodeidx[met],c]=w;ar.append({"root_cluster":r,"anchor_metacell":met,"n_cluster_cells":len(cells),"anchor_cell_count":int(n),"cluster_mass_weight":w})
   if not np.isclose(G[:,c].sum(),1,atol=1e-12,rtol=0):raise RuntimeError("anchor weight sum failure")
  anchors=pd.DataFrame(ar);anchors.to_csv(o/f"{ds}_ROOT_ANCHOR_SETS.csv",index=False);anchors.groupby("root_cluster").agg(n_anchors=("anchor_metacell","count"),cluster_cells=("n_cluster_cells","first"),weight_sum=("cluster_mass_weight","sum")).reset_index().to_csv(o/f"{ds}_ROOT_CLUSTER_SUMMARY.csv",index=False)
  inc=anchors.copy();inc.to_csv(o/f"{ds}_CLUSTER_METACELL_INCIDENCE.csv",index=False);shared=anchors.groupby("anchor_metacell").filter(lambda x:len(x)>1);shared.to_csv(o/f"{ds}_SHARED_ANCHORS.csv",index=False)
  (o/f"{ds}_INPUT_GATE_FINAL_REPORT.md").write_text("# PASS\n\nExact cell-ID alignment; no fallback; all selected cluster roots mapped to all nonzero metacell anchors.\n",encoding="utf-8")
  P=M.transition_from_edges(len(nodes),edges);comp=nodes[COMP].fillna(0).to_numpy(float);H,U,A,S,C,(summ,detail,msets)=run(P,G,comp,edges,roots,M)
  pd.DataFrame({"node_id":nodes.node_id,"node_name":nodes.node_name,**{r:G[:,i] for i,r in enumerate(roots)}}).to_csv(o/f"{ds}_BOUNDARY_MATRIX.csv",index=False);writewide(o/f"{ds}_H_BY_NODE.csv",nodes,H,"H",roots);writewide(o/f"{ds}_U_BY_NODE.csv",nodes,U,"U",roots);writewide(o/f"{ds}_A_RAW_BY_NODE.csv",nodes,A,"A_raw",roots);writewide(o/f"{ds}_A_SHARP_BY_NODE.csv",nodes,S,"A_sharp",roots)
  solver=pd.DataFrame(M.solve_fixed_boundary_response(P,G,roots).solver_audit);solver.to_csv(o/f"{ds}_MARKOV_COMPONENT_SOLVER_AUDIT.csv",index=False);pd.DataFrame([{"max_relative_residual":solver.relative_residual.max(),"significant_negative_U":int((U<-TOL).sum()),"nan_count":int(np.isnan(U).sum()),"inf_count":int(np.isinf(U).sum()),"normalization_max_error":float(np.max(np.abs(A[A.sum(1)>TOL].sum(1)-1))) if (A.sum(1)>TOL).any() else 0.0}]).to_csv(o/f"{ds}_MARKOV_SUMMARY.csv",index=False)
  audit=[]
  for c,r in enumerate(roots):
   for z in edges.itertuples(index=False):
    passed=b(getattr(z,"trajectory_edge_eligible",True)) and U[int(z.source),c]>TOL and U[int(z.target),c]>TOL;audit.append({"root_cluster":r,"source":int(z.source),"target":int(z.target),"passes_BASE_ONLY":passed,"direction_evidence":"not_inferred"})
  pd.DataFrame(audit).to_csv(o/f"{ds}_BASE_ONLY_EDGE_AUDIT.csv",index=False);summ.to_csv(o/f"{ds}_COMPONENT_MST_SUMMARY.csv",index=False);detail.to_csv(o/f"{ds}_COMPONENT_DETAIL.csv",index=False)
  # minimal real bootstrap, each uses cell-within-root resampling and full Markov/structure rebuild
  boot=[]
  for k in range(BOOT):
   rng=np.random.default_rng(2026072600+k);Gb=np.zeros_like(G)
   for c,r in enumerate(roots):
    cells=cl.loc[cl[clustercol].astype(str)==r,cellcol].astype(str).to_numpy();sample=rng.choice(cells,len(cells),replace=True);mets=pd.Series([lookup[x] for x in sample]).value_counts()
    for met,n in mets.items():Gb[nodeidx[met],c]=n/len(sample)
   _,Ub,_,_,_,(sb,_,mb)=run(P,Gb,comp,edges,roots,M)
   for c,r in enumerate(roots):
    baseline=set(np.flatnonzero(U[:,c]>TOL)); current=set(np.flatnonzero(Ub[:,c]>TOL)); jac=len(baseline&current)/max(1,len(baseline|current))
    boot.append({"run":k,"seed":2026072600+k,"root_cluster":r,"weight_l1_change":float(np.abs(Gb[:,c]-G[:,c]).sum()),"U_jaccard":jac,"n_components":int(sb.loc[sb.root_cluster==r,"n_components"].iloc[0]),"valid":True})
  bd=pd.DataFrame(boot);bd.to_csv(out1/f"{ds}_ANCHOR_BOOTSTRAP_PER_RUN.csv",index=False);bd.groupby("root_cluster").agg(completed_runs=("run","count"),median_U_jaccard=("U_jaccard","median"),actual_weight_change=("weight_l1_change",lambda x:bool((x>0).all()))).reset_index().to_csv(out1/f"{ds}_ANCHOR_BOOTSTRAP_SUMMARY.csv",index=False)
  (status/f"{ds}_STATUS.json").write_text(json.dumps({"dataset":ds,"status":"PASS_MINIMUM_REBUILD","elapsed_s":time.time()-start,"roots":roots,"bootstrap_runs":BOOT},indent=2),encoding="utf-8");say("PASS")
 except Exception as e:
  (status/f"{ds}_STATUS.json").write_text(json.dumps({"dataset":ds,"status":"BLOCKED_INPUT_OR_SOLVER","error":repr(e)},indent=2),encoding="utf-8");say(repr(e))
def main():
 ap=argparse.ArgumentParser();ap.add_argument("--project-root",type=Path,default=Path("."));ap.add_argument("--resume",action="store_true");a=ap.parse_args();p=a.project_root.resolve();out0=p/"outputs"/"tme_v7_4_6_0_all6_exact_cluster_anchor_rebuild";out1=p/"outputs"/"tme_v7_4_6_1_all7_minimum_validation";status=out0/"status";logs=out0/"logs"
 for x in [out0,out1,status,logs]:x.mkdir(parents=True,exist_ok=True)
 M=load_markov(p)
 for ds in DATASETS:
  if a.resume and (status/f"{ds}_STATUS.json").exists() and "PASS_MINIMUM_REBUILD" in (status/f"{ds}_STATUS.json").read_text():continue
  process(p,ds,M,out0,out1,status,logs)
 (status/"PIPELINE_STATUS.json").write_text(json.dumps({"datasets":{d:json.loads((status/f"{d}_STATUS.json").read_text()) for d in DATASETS}},indent=2),encoding="utf-8")
 print("[FINAL] V7_4_6_ALL7_PARTIAL_RESUMABLE")
if __name__=="__main__":main()
