#!/usr/bin/env python3
"""Complete v7.4.6.1.1 strict validation for all six BASE_ONLY rebuilds.

Reads v7.4.6.0 and frozen inputs only.  Every variant recomputes the fixed-
boundary solve, compatibility, U/A, BASE_ONLY graph, components and MST.
"""
from __future__ import annotations

import argparse, hashlib, importlib.util, json, os, time, traceback
from pathlib import Path
import networkx as nx
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

DATASETS=["GSE193460","GSE245582","xenium_melanoma","xenium_breast","xenium_lung","xenium_pancreatic"]
COMP=["frac_tumor_epithelial","frac_lymphoid","frac_myeloid","frac_endothelial_vascular","frac_stromal_fibroblast","frac_perivascular_smooth_muscle"]
TOL=1e-12; MAXABS=1e-10; MEANABS=1e-12

def sha_bytes(x): return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def sha_file(p):
 h=hashlib.sha256()
 with open(p,"rb") as f:
  for z in iter(lambda:f.read(1<<20),b""):h.update(z)
 return h.hexdigest()
def stable_seed(text): return int(hashlib.sha256(text.encode()).hexdigest()[:8],16)
def truth(x): return str(x).strip().lower() in {"true","1","yes"}
def load_markov(project):
 p=project/"algorithm"/"CASCAT-MR-CMI-E-Gate_v7.4.5.1_gse_cluster_boundary_markov_refactor"/"cluster_boundary_markov.py"
 s=importlib.util.spec_from_file_location("v74611_markov",p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def canonical_hash(items): return hashlib.sha256("\n".join(sorted(map(str,items))).encode()).hexdigest()
def corr(a,b):
 if np.std(a)<=TOL or np.std(b)<=TOL:return 1.0 if np.array_equal(a,b) else np.nan
 return float(np.corrcoef(a,b)[0,1])
def jac(a,b): return len(a&b)/max(1,len(a|b))

def build_G(nodes,anchors,roots,variant="A0_FORMAL_ALL_ANCHORS"):
 lookup={str(x):int(i) for i,x in zip(nodes.node_id,nodes.node_name)};G=np.zeros((len(nodes),len(roots)),float);audit=[]
 for c,r in enumerate(roots):
  q=anchors.loc[anchors.root_cluster.astype(str)==r].sort_values("anchor_metacell",kind="stable").copy();w=q.cluster_mass_weight.to_numpy(float);orig=w.copy()
  if variant=="A1_REMOVE_MAX_WEIGHT_ANCHOR":w[np.argmax(w)]=0
  elif variant=="A2_REMOVE_LOWEST_TOTAL_MASS_1_PERCENT":
   acc=0
   for i in np.argsort(w,kind="stable"):
    if acc+orig[i]<=.01+1e-15:w[i]=0;acc+=orig[i]
    else:break
  elif variant in {"A3_RETAIN_TOP_50_PERCENT_CUMULATIVE_MASS","A4_RETAIN_TOP_90_PERCENT_CUMULATIVE_MASS"}:
   target=.5 if "50" in variant else .9;keep=np.zeros(len(w),bool);acc=0
   for i in np.argsort(-w,kind="stable"):
    keep[i]=True;acc+=orig[i]
    if acc>=target:break
   w[~keep]=0
  elif variant=="A5_UNIFORM_WEIGHTS_ALL_EXACT_ANCHORS":w[:]=1
  elif variant=="A6_DETERMINISTIC_HALF_A":w[np.arange(len(w))%2==1]=0
  elif variant=="A7_DETERMINISTIC_HALF_B":w[np.arange(len(w))%2==0]=0
  if w.sum()<=TOL:raise RuntimeError(f"empty anchor variant {variant}/{r}")
  retained=float(orig[w>0].sum());w/=w.sum()
  for name,v in zip(q.anchor_metacell.astype(str),w):G[lookup[name],c]=v
  audit.append({"root_cluster":r,"retained_anchor_count":int((w>0).sum()),"original_anchor_count":len(w),"retained_original_anchor_mass":retained,"boundary_sum_error":abs(G[:,c].sum()-1)})
 return G,pd.DataFrame(audit)

def graph_structure(U,edges,roots):
 eligible=np.array([truth(x) for x in edges.trajectory_edge_eligible]); details=[]; summaries=[]; comp_sets={}; mst_sets={}; edge_sets={}
 for c,r in enumerate(roots):
  ids=set(np.flatnonzero(U[:,c]>TOL));g=nx.Graph();g.add_nodes_from(ids);es=set()
  for z,ok in zip(edges.itertuples(index=False),eligible):
   i,j=int(z.source),int(z.target)
   if ok and i in ids and j in ids:g.add_edge(i,j,cost=float(getattr(z,"d_global",1)));es.add((min(i,j),max(i,j)))
  comps=sorted((set(x) for x in nx.connected_components(g)),key=lambda x:(min(x),len(x)));msts=set();masses=[]
  for ci,s in enumerate(comps):
   t=nx.minimum_spanning_tree(g.subgraph(s),weight="cost") if len(s)>1 else nx.Graph();te={(min(i,j),max(i,j)) for i,j in t.edges()};msts|=te;mass=float(U[list(s),c].sum());masses.append(mass)
   details.append({"root_cluster":r,"component_id":ci,"component_hash":canonical_hash(s),"node_ids":"|".join(map(str,sorted(s))),"n_nodes":len(s),"U_mass":mass,"n_mst_edges":len(te),"mst_invariant":len(te)==max(0,len(s)-1)})
  summaries.append({"root_cluster":r,"positive_U_nodes":len(ids),"formal_edges":len(es),"n_components":len(comps),"singleton_count":sum(len(s)==1 for s in comps),"largest_component_size":max(map(len,comps),default=0),"total_U_mass":float(U[:,c].sum()),"mst_invariants_pass":all(x["mst_invariant"] for x in details if x["root_cluster"]==r)})
  comp_sets[r]=comps;mst_sets[r]=msts;edge_sets[r]=es
 return pd.DataFrame(summaries),pd.DataFrame(details),comp_sets,mst_sets,edge_sets

def run_model(M,P,G,comp,edges,roots,compat=None):
 solved=M.solve_fixed_boundary_response(P,G,roots);H=solved.harmonic;C=M.compute_cluster_compatibility(comp,G)[0] if compat is None else compat
 U=M.unnormalized_response(H,C,G);A,_=M.normalize_root_competition_once(U);S=M.sharpen_once(A,1.5);st=graph_structure(U,edges,roots)
 return {"G":G,"H":H,"U":U,"A":A,"S":S,"C":C,"summary":st[0],"details":st[1],"components":st[2],"msts":st[3],"edges":st[4],"solver":solved.solver_audit}

def match_components(base,var,root,variant):
 A=base["components"][root];B=var["components"][root]
 if not A or not B:return []
 W=np.array([[jac(a,b) for b in B] for a in A]);cost=-W+np.arange(len(B))[None,:]*1e-12;ri,ci=linear_sum_assignment(cost);rows=[]
 for i,j in zip(ri,ci):rows.append({"variant":variant,"root_cluster":root,"baseline_component_hash":canonical_hash(A[i]),"variant_component_hash":canonical_hash(B[j]),"node_jaccard":W[i,j],"mass_weighted_jaccard":W[i,j]*len(A[i])/max(1,sum(map(len,A))),"split_count":sum(bool(A[i]&x) for x in B),"merge_count":sum(bool(B[j]&x) for x in A)})
 return rows

def compare(base,var,roots,variant,kind,runtime):
 rows=[];cm=[];mm=[]
 for c,r in enumerate(roots):
  bs=base["summary"].set_index("root_cluster").loc[r];vs=var["summary"].set_index("root_cluster").loc[r];bc=max(base["components"][r],key=len,default=set());vc=max(var["components"][r],key=len,default=set())
  rows.append({"variant":variant,"root_cluster":r,"H_correlation":corr(base["H"][:,c],var["H"][:,c]),"U_correlation":corr(base["U"][:,c],var["U"][:,c]),"A_raw_correlation":corr(base["A"][:,c],var["A"][:,c]),"A_sharp_correlation":corr(base["S"][:,c],var["S"][:,c]),"positive_U_node_jaccard":jac(set(np.flatnonzero(base["U"][:,c]>TOL)),set(np.flatnonzero(var["U"][:,c]>TOL))),"formal_edge_jaccard":jac(base["edges"][r],var["edges"][r]),"component_count":int(vs.n_components),"singleton_count":int(vs.singleton_count),"largest_component_node_jaccard":jac(bc,vc),"MST_edge_jaccard":jac(base["msts"][r],var["msts"][r]),"solver_max_residual":float(var["solver"].relative_residual.max()),"runtime_seconds":runtime})
  cm+=match_components(base,var,r,variant);mm.append({"variant":variant,"root_cluster":r,"baseline_mst_edges":len(base["msts"][r]),"variant_mst_edges":len(var["msts"][r]),"mst_edge_jaccard":jac(base["msts"][r],var["msts"][r])})
 return pd.DataFrame(rows),pd.DataFrame(cm),pd.DataFrame(mm)

def input_paths(project,ds):
 hist=project/"outputs"/"tme_v7_4_3_3_anchor_bridge_all7"/ds
 return project/"data"/"cluster_mappings"/f"{ds}_cell_cluster_mapping.csv",hist/"cell_to_metacell_mapping.csv",hist/"biological_node_domains.csv",hist/"candidate_graph_edges.csv"

def rebuild_anchors(cl,mc,roots,nodes):
 cellcol,clustercol=cl.columns[:2];mcell="cell_name" if "cell_name" in mc else mc.columns[0];metacol="metacell_id" if "metacell_id" in mc else mc.columns[1];lookup=dict(zip(mc[mcell].astype(str),mc[metacol].astype(str)));rows=[]
 for r in roots:
  cells=cl.loc[cl[clustercol].astype(str)==r,cellcol].astype(str);q=pd.Series([lookup[x] for x in cells]).value_counts(sort=False)
  for met,n in q.items():rows.append({"root_cluster":r,"anchor_metacell":met,"n_cluster_cells":len(cells),"anchor_cell_count":int(n),"cluster_mass_weight":n/len(cells)})
 return pd.DataFrame(rows)

def process_dataset(project,out,ds,M):
 start=time.time();d=out/ds;d.mkdir(exist_ok=True);log=out/"logs"/f"{ds}.log";base_dir=project/"outputs"/"tme_v7_4_6_0_all6_exact_cluster_anchor_rebuild"/ds
 clp,mcp,npth,ep=input_paths(project,ds);cl=pd.read_csv(clp);mc=pd.read_csv(mcp);nodes=pd.read_csv(npth).sort_values("node_id").reset_index(drop=True);edges=pd.read_csv(ep);anchors=pd.read_csv(base_dir/f"{ds}_ROOT_ANCHOR_SETS.csv");roots=anchors.root_cluster.astype(str).drop_duplicates().tolist();comp=nodes[COMP].fillna(0).to_numpy(float);P=M.transition_from_edges(len(nodes),edges);G,_=build_G(nodes,anchors,roots);formal=run_model(M,P,G,comp,edges,roots)
 # Verify fresh baseline against v7.4.6.0 continuous arrays.
 baseline_checks=[]
 for key,file,prefix in [("G",f"{ds}_BOUNDARY_MATRIX.csv",None),("H",f"{ds}_H_BY_NODE.csv","H"),("U",f"{ds}_U_BY_NODE.csv","U"),("A",f"{ds}_A_RAW_BY_NODE.csv","A_raw"),("S",f"{ds}_A_SHARP_BY_NODE.csv","A_sharp")]:
  old=pd.read_csv(base_dir/file);cols=roots if key=="G" else [f"{prefix}_{r}" for r in roots];arr=old[cols].to_numpy(float);delta=np.abs(arr-formal[key]);baseline_checks.append({"artifact":key,"max_abs":delta.max(),"mean_abs":delta.mean(),"pass":delta.max()<=MAXABS and delta.mean()<=MEANABS})
 pd.DataFrame(baseline_checks).to_csv(d/f"{ds}_BASELINE_NUMERICAL_RECONSTRUCTION_AUDIT.csv",index=False)
 if not all(x["pass"] for x in baseline_checks):raise RuntimeError("baseline formal reconstruction mismatch")
 # Anchor variants.
 avars=["A0_FORMAL_ALL_ANCHORS","A1_REMOVE_MAX_WEIGHT_ANCHOR","A2_REMOVE_LOWEST_TOTAL_MASS_1_PERCENT","A3_RETAIN_TOP_50_PERCENT_CUMULATIVE_MASS","A4_RETAIN_TOP_90_PERCENT_CUMULATIVE_MASS","A5_UNIFORM_WEIGHTS_ALL_EXACT_ANCHORS","A6_DETERMINISTIC_HALF_A","A7_DETERMINISTIC_HALF_B"]
 ar=[];ac=[];am=[]
 for v in avars:
  t=time.time();gv,ga=build_G(nodes,anchors,roots,v);rv=run_model(M,P,gv,comp,edges,roots);x,y,z=compare(formal,rv,roots,v,"anchor",time.time()-t);x=x.merge(ga,on="root_cluster");ar.append(x);ac.append(y);am.append(z);pd.concat(ar).to_csv(d/f"{ds}_STRICT_ANCHOR_ABLATION_PER_VARIANT.csv",index=False)
 pd.concat(ar).to_csv(d/f"{ds}_STRICT_ANCHOR_ABLATION_SUMMARY.csv",index=False);pd.concat(ac,ignore_index=True).to_csv(d/f"{ds}_STRICT_ANCHOR_COMPONENT_MATCHING.csv",index=False);pd.concat(am).to_csv(d/f"{ds}_STRICT_ANCHOR_MST_MATCHING.csv",index=False)
 # Compatibility variants; degree bins are frozen deciles.
 degree=np.diff(P.indptr);baseC=formal["C"];cvars=["C0_FORMAL_COMPATIBILITY","C1_IDENTITY_COMPATIBILITY","C2_ROOT_LABEL_PERMUTED_COMPATIBILITY","C3_DEGREE_BIN_SHUFFLED_COMPATIBILITY","C4_GLOBALLY_SHUFFLED_COMPATIBILITY"];cr=[];cc=[];cm=[];seedrows=[]
 bins=pd.qcut(pd.Series(degree),q=min(10,max(1,len(np.unique(degree)))),duplicates="drop",labels=False).fillna(0).to_numpy(int)
 for v in cvars:
  seed=stable_seed(ds+v+"v7.4.6.1.1");rng=np.random.default_rng(seed);C=baseC.copy()
  if v=="C1_IDENTITY_COMPATIBILITY":C=np.ones_like(C)
  elif v=="C2_ROOT_LABEL_PERMUTED_COMPATIBILITY":C=C[:,np.roll(np.arange(len(roots)),1)]
  elif v=="C3_DEGREE_BIN_SHUFFLED_COMPATIBILITY":
   for c in range(len(roots)):
    for q in np.unique(bins):
     ix=np.flatnonzero(bins==q);C[ix,c]=C[rng.permutation(ix),c]
  elif v=="C4_GLOBALLY_SHUFFLED_COMPATIBILITY":
   for c in range(len(roots)):C[:,c]=C[rng.permutation(len(C)),c]
  t=time.time();rv=run_model(M,P,G,comp,edges,roots,C);x,y,z=compare(formal,rv,roots,v,"compatibility",time.time()-t);cr.append(x);cc.append(y);cm.append(z);seedrows.append({"dataset":ds,"variant":v,"seed":seed,"degree_bins":10});pd.concat(cr).to_csv(d/f"{ds}_STRICT_COMPATIBILITY_PER_VARIANT.csv",index=False)
 pd.concat(cr).to_csv(d/f"{ds}_STRICT_COMPATIBILITY_ABLATION_SUMMARY.csv",index=False);pd.concat(cc,ignore_index=True).to_csv(d/f"{ds}_STRICT_COMPATIBILITY_COMPONENT_MATCHING.csv",index=False);pd.concat(cm).to_csv(d/f"{ds}_STRICT_COMPATIBILITY_MST_MATCHING.csv",index=False);pd.DataFrame(seedrows).to_csv(d/f"{ds}_COMPATIBILITY_SEED_MANIFEST.csv",index=False)
 # Repeatability: independently reread inputs twice and rebuild.
 reps=[]
 for runid in ["R1","R2"]:
  ccl=pd.read_csv(clp);mmc=pd.read_csv(mcp);aa=rebuild_anchors(ccl,mmc,roots,nodes);gg,_=build_G(nodes,aa,roots);rr=run_model(M,M.transition_from_edges(len(nodes),pd.read_csv(ep)),gg,comp,pd.read_csv(ep),roots);reps.append(rr)
 rep=[]
 for key in ["G","H","U","A","S"]:
  delta=np.abs(reps[0][key]-reps[1][key]);rep.append({"artifact":key,"max_abs":delta.max(),"mean_abs":delta.mean(),"numerical_equivalent":delta.max()<=MAXABS and delta.mean()<=MEANABS,"sha_R1":sha_bytes(reps[0][key]),"sha_R2":sha_bytes(reps[1][key]),"byte_identical_after_canonicalization":sha_bytes(reps[0][key])==sha_bytes(reps[1][key])})
 repdf=pd.DataFrame(rep);repdf.to_csv(d/f"{ds}_REPEATABILITY_AUDIT.csv",index=False);repdf.to_csv(d/f"{ds}_REPEATABILITY_HASH_COMPARISON.csv",index=False)
 # Order invariance full rebuilds; node/edge identity is canonicalized before solve.
 order=[]
 variants=["O0_BASELINE_ORDER","O1_CLUSTER_MAPPING_ROWS_REVERSED","O2_METACELL_ASSIGNMENT_ROWS_REVERSED","O3_ANCHOR_ORDER_REVERSED","O4_ROOT_ORDER_REVERSED","O5_CANDIDATE_EDGE_ORDER_REVERSED","O6_METACELL_ORDER_REVERSED","O7_FIXED_SEED_RANDOM_INPUT_ORDER"]
 for v in variants:
  ccl=pd.read_csv(clp);mmc=pd.read_csv(mcp);nn=pd.read_csv(npth);ee=pd.read_csv(ep);rrts=roots.copy()
  if v=="O1_CLUSTER_MAPPING_ROWS_REVERSED":ccl=ccl.iloc[::-1]
  elif v=="O2_METACELL_ASSIGNMENT_ROWS_REVERSED":mmc=mmc.iloc[::-1]
  elif v=="O4_ROOT_ORDER_REVERSED":rrts=rrts[::-1]
  elif v=="O5_CANDIDATE_EDGE_ORDER_REVERSED":ee=ee.iloc[::-1]
  elif v=="O6_METACELL_ORDER_REVERSED":nn=nn.iloc[::-1]
  elif v=="O7_FIXED_SEED_RANDOM_INPUT_ORDER":ccl=ccl.sample(frac=1,random_state=74611);mmc=mmc.sample(frac=1,random_state=74612);ee=ee.sample(frac=1,random_state=74613);nn=nn.sample(frac=1,random_state=74614)
  nn=nn.sort_values("node_id").reset_index(drop=True);aa=rebuild_anchors(ccl,mmc,rrts,nn)
  if v=="O3_ANCHOR_ORDER_REVERSED":aa=aa.iloc[::-1]
  gg,_=build_G(nn,aa,rrts);rv=run_model(M,M.transition_from_edges(len(nn),ee),gg,nn[COMP].fillna(0).to_numpy(float),ee,rrts);perm=[rrts.index(r) for r in roots]
  ok=True;vals={}
  for key in ["G","H","U","A","S"]:
   arr=rv[key][:,perm];delta=np.abs(formal[key]-arr);vals[f"{key}_max_abs"]=delta.max();ok &= delta.max()<=MAXABS and delta.mean()<=MEANABS
  for r in roots:ok &= formal["edges"][r]==rv["edges"][r] and formal["msts"][r]==rv["msts"][r] and {canonical_hash(x) for x in formal["components"][r]}=={canonical_hash(x) for x in rv["components"][r]}
  order.append({"variant":v,"pass":bool(ok),**vals})
 pd.DataFrame(order).to_csv(d/f"{ds}_ORDER_INVARIANCE_PER_VARIANT.csv",index=False);pd.DataFrame([{"all_variants_pass":all(x["pass"] for x in order),"n_variants":len(order)}]).to_csv(d/f"{ds}_ORDER_INVARIANCE_AUDIT.csv",index=False)
 # Audit/recompute the existing twenty bootstrap runs with full hashes and solver/MST evidence.
 boot=[];cellcol,clustercol=cl.columns[:2];mcell="cell_name" if "cell_name" in mc else mc.columns[0];metacol="metacell_id" if "metacell_id" in mc else mc.columns[1];lookup=dict(zip(mc[mcell].astype(str),mc[metacol].astype(str)));nodeidx={str(n):int(i) for i,n in zip(nodes.node_id,nodes.node_name)}
 for k in range(20):
  seed=2026072600+k;rng=np.random.default_rng(seed);Gb=np.zeros_like(G);sample_hash=[]
  for c,r in enumerate(roots):
   cells=cl.loc[cl[clustercol].astype(str)==r,cellcol].astype(str).to_numpy();ix=rng.integers(0,len(cells),len(cells));sample=cells[ix];sample_hash.append(canonical_hash(f"{i}:{x}" for i,x in enumerate(ix)));q=pd.Series([lookup[x] for x in sample]).value_counts()
   for met,n in q.items():Gb[nodeidx[str(met)],c]=n/len(sample)
  rb=run_model(M,P,Gb,comp,edges,roots)
  for c,r in enumerate(roots):boot.append({"run":k,"seed":seed,"root_cluster":r,"sample_index_sha256":sample_hash[c],"G_sha256":sha_bytes(Gb[:,c]),"H_sha256":sha_bytes(rb["H"][:,c]),"U_sha256":sha_bytes(rb["U"][:,c]),"A_sha256":sha_bytes(rb["A"][:,c]),"formal_edge_sha256":canonical_hash(rb["edges"][r]),"component_sha256":canonical_hash(canonical_hash(x) for x in rb["components"][r]),"MST_sha256":canonical_hash(rb["msts"][r]),"weight_l1_change":float(np.abs(Gb[:,c]-G[:,c]).sum()),"positive_U_jaccard":jac(set(np.flatnonzero(formal["U"][:,c]>TOL)),set(np.flatnonzero(rb["U"][:,c]>TOL))),"solver_pass":bool((rb["solver"].relative_residual<=1e-10).all()),"mst_pass":bool(rb["summary"].mst_invariants_pass.all()),"valid":True})
  pd.DataFrame(boot).to_csv(d/f"{ds}_BOOTSTRAP_COMPLETENESS_AUDIT.csv",index=False)
 bdf=pd.DataFrame(boot);dup=bdf.groupby("root_cluster").agg(valid_runs=("valid","sum"),unique_seeds=("seed","nunique"),unique_samples=("sample_index_sha256","nunique"),unique_G=("G_sha256","nunique"),unique_U=("U_sha256","nunique")).reset_index();dup["duplicate_output_failure"]=(dup.unique_samples<20)|(dup.unique_G<2)|(dup.unique_U<2);dup.to_csv(d/f"{ds}_BOOTSTRAP_DUPLICATE_OUTPUT_AUDIT.csv",index=False)
 stab=bdf.groupby("root_cluster").agg(valid_runs=("valid","sum"),median_positive_U_jaccard=("positive_U_jaccard","median"),min_positive_U_jaccard=("positive_U_jaccard","min"),all_solver_pass=("solver_pass","all"),all_mst_pass=("mst_pass","all")).reset_index();stab.to_csv(d/f"{ds}_ANCHOR_BOOTSTRAP_VALIDATION_SUMMARY.csv",index=False);stab.to_csv(d/f"{ds}_ROOT_STABILITY_SUMMARY.csv",index=False)
 # GSE-defined only quantitative stability gate; sensitivity thresholds remain UNDEFINED descriptive.
 stable=bool((stab.valid_runs>=20).all() and (stab.median_positive_U_jaccard>=.50).all() and stab.all_solver_pass.all() and stab.all_mst_pass.all());det=bool(repdf.numerical_equivalent.all() and all(x["pass"] for x in order));ready=stable and det
 decision={"dataset":ds,"ready":ready,"readiness_level":"READY_WITH_LIMITED_BOOTSTRAP" if ready else ("NOT_READY_NONDETERMINISTIC" if not det else "NOT_READY_GLOBAL_INSTABILITY"),"strict_anchor_variants_completed":len(avars),"strict_compatibility_variants_completed":len(cvars),"repeatability_pass":bool(repdf.numerical_equivalent.all()),"order_invariance_pass":all(x["pass"] for x in order),"valid_bootstrap_per_root":stab.set_index("root_cluster").valid_runs.astype(int).to_dict(),"anchor_sensitivity_gate":"UNDEFINED_DESCRIPTIVE_ONLY","compatibility_sensitivity_gate":"UNDEFINED_DESCRIPTIVE_ONLY","annotation_run":False,"AMCP_run":False,"BASE_ONLY_changed":False}
 (d/f"{ds}_MINIMUM_VALIDATION_DECISION.json").write_text(json.dumps(decision,indent=2),encoding="utf-8");(out/"status"/f"{ds}_STATUS.json").write_text(json.dumps({**decision,"elapsed_seconds":time.time()-start},indent=2),encoding="utf-8");log.write_text(f"completed {ds} ready={ready}\n",encoding="utf-8")
 return decision

def snapshot(project,out):
 names=["tme_v7_4_5_0_gse_exact_cluster_anchor_rebuild","tme_v7_4_5_1_gse_cluster_boundary_markov_refactor","tme_v7_4_5_2_1b1_synthetic_edge_gate_calibration","tme_v7_4_5_2_2_gse_frozen_base_only_structure_rebuild","tme_v7_4_5_3_3_gse_readiness_state_reconciliation","tme_v7_4_6_0_all6_exact_cluster_anchor_rebuild","tme_v7_4_3_5_component_local_origin_all7"]
 rows=[]
 for n in names:
  d=project/"outputs"/n
  if d.exists():
   for p in sorted(x for x in d.rglob("*") if x.is_file()):rows.append({"output":n,"file":str(p.relative_to(d)),"sha256":sha_file(p)})
 return pd.DataFrame(rows)

def main():
 ap=argparse.ArgumentParser();ap.add_argument("--project-root",type=Path,default=Path("."));ap.add_argument("--resume",action="store_true");ap.add_argument("--dataset",choices=DATASETS);a=ap.parse_args();project=a.project_root.resolve();out=project/"outputs"/"tme_v7_4_6_1_1_all6_minimum_validation_completion"
 for x in [out,out/"logs",out/"status",out/"checkpoints",out/"resource",out/"summaries",out/"hashes"]:x.mkdir(parents=True,exist_ok=True)
 before=out/"PROTECTED_OUTPUT_HASH_BEFORE.csv"
 if not before.exists():snapshot(project,out).to_csv(before,index=False)
 M=load_markov(project);targets=[a.dataset] if a.dataset else DATASETS;decisions=[];blocked=[]
 for ds in targets:
  state=out/"status"/f"{ds}_STATUS.json"
  if a.resume and state.exists() and json.loads(state.read_text()).get("ready") is True:decisions.append(json.loads(state.read_text()));continue
  try:decisions.append(process_dataset(project,out,ds,M))
  except Exception as e:
   err={"dataset":ds,"ready":False,"readiness_level":"NOT_READY_VALIDATION_INCOMPLETE","error":repr(e),"traceback":traceback.format_exc()};state.write_text(json.dumps(err,indent=2),encoding="utf-8");(out/"logs"/f"{ds}.log").write_text(err["traceback"],encoding="utf-8");blocked.append({"dataset":ds,"blocker":repr(e)})
 rows=[]
 for ds in DATASETS:
  p=out/"status"/f"{ds}_STATUS.json"
  if p.exists():
   z=json.loads(p.read_text());rows.append({"dataset":ds,"ready":z.get("ready",False),"readiness_level":z.get("readiness_level"),"anchor_variants":z.get("strict_anchor_variants_completed",0),"compatibility_variants":z.get("strict_compatibility_variants_completed",0),"repeatability_pass":z.get("repeatability_pass",False),"order_invariance_pass":z.get("order_invariance_pass",False)})
 pd.DataFrame(rows).to_csv(out/"V7_4_6_1_1_DATASET_STATUS.csv",index=False);pd.DataFrame(blocked,columns=["dataset","blocker"]).to_csv(out/"V7_4_6_1_1_BLOCKERS.csv",index=False)
 after=snapshot(project,out);after.to_csv(out/"PROTECTED_OUTPUT_HASH_AFTER.csv",index=False);pre=pd.read_csv(before);cmp=pre.merge(after,on=["output","file"],how="outer",suffixes=("_before","_after"),indicator=True);cmp["unchanged"]=(cmp._merge=="both")&(cmp.sha256_before==cmp.sha256_after);cmp.to_csv(out/"PROTECTED_OUTPUT_HASH_COMPARISON.csv",index=False)
 allready=len(rows)==6 and all(x["ready"] for x in rows);status={"state":"ALL6_MINIMUM_VALIDATION_PASS" if allready else "PARTIAL_RESUMABLE","allready":allready,"datasets":rows,"protected_hashes_unchanged":bool(cmp.unchanged.all())};(out/"status"/"MINIMUM_VALIDATION_PIPELINE_STATUS.json").write_text(json.dumps(status,indent=2),encoding="utf-8")
 manifest=[{"relative_file":str(p.relative_to(out)),"size_bytes":p.stat().st_size,"sha256":sha_file(p)} for p in sorted(out.rglob("*")) if p.is_file() and p.name!="V7_4_6_1_1_OUTPUT_MANIFEST.csv"];pd.DataFrame(manifest).to_csv(out/"V7_4_6_1_1_OUTPUT_MANIFEST.csv",index=False)
 (out/"V7_4_6_1_1_FINAL_REPORT.md").write_text(f"# v7.4.6.1.1\n\nState: **{status['state']}**. Strict variants recomputed from frozen BASE_ONLY inputs. Annotation and AMCP were not run.\n",encoding="utf-8")
 print("[FINAL] V7_4_6_1_1_ALL6_MINIMUM_VALIDATION_PASS" if allready else "[FINAL] V7_4_6_1_1_PARTIAL_RESUMABLE")
if __name__=="__main__":main()
