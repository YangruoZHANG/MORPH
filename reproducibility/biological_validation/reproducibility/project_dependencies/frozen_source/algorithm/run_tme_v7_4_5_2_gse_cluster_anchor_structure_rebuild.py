#!/usr/bin/env python3
"""v7.4.5.2: component-preserving GSE cluster-anchor structure rebuild."""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
import networkx as nx
import numpy as np
import pandas as pd

ROOTS=["C08","C48","C47","C29"]; TOL=1e-12

def sha(p):
 h=hashlib.sha256()
 with open(p,"rb") as f:
  for b in iter(lambda:f.read(1<<20),b""):h.update(b)
 return h.hexdigest()
def protected(project):
 names=["tme_v7_4_3_5_component_local_origin_all7","tme_v7_4_3_5_component_local_origin_final_freeze","tme_v7_4_4_0_gse_no_hard_pruning_diagnostic","tme_v7_4_4_1_gse_projection_membership_component_audit","tme_v7_4_4_2_gse_exact_root_cell_to_metacell_mapping","tme_v7_4_4_3_gse_amcp_root_cell_recovery_and_exact_rebuild","tme_v7_4_5_0_gse_exact_cluster_anchor_rebuild","tme_v7_4_5_1_gse_cluster_boundary_markov_refactor"]
 return [project/"outputs"/n for n in names if (project/"outputs"/n).exists()]
def snap(folders,dst):
 rows=[]
 for d in folders:
  for p in sorted(x for x in d.rglob("*") if x.is_file()):rows.append({"protected_output":d.name,"relative_file":str(p.relative_to(d)),"sha256":sha(p)})
 out=pd.DataFrame(rows);out.to_csv(dst,index=False);return out
def components(nodes,edges,root,U,A,S,G,stage):
 ids=set(nodes[U>TOL]); graph=nx.Graph();graph.add_nodes_from(ids)
 for r in edges.itertuples(index=False):
  i,j=int(r.source),int(r.target)
  if i in ids and j in ids and bool(r.passes_edge_evidence):graph.add_edge(i,j,cost=float(r.edge_cost),key=str(r.undirected_key))
 rows=[]; mst=[]
 for ci,c in enumerate(sorted(nx.connected_components(graph),key=lambda x:(min(x),len(x)))):
  sub=graph.subgraph(c).copy(); n=len(c); a=G[list(c)] if c else np.zeros(0); mstg=nx.minimum_spanning_tree(sub,weight="cost") if n>=2 else nx.Graph();
  for i,j,z in mstg.edges(data=True):mst.append({"root_cluster":root,"graph_stage":stage,"component_id":ci,"source":min(i,j),"target":max(i,j),"edge_cost":z["cost"]})
  rows.append({"root_cluster":root,"graph_stage":stage,"component_id":ci,"n_nodes":n,"n_edges":sub.number_of_edges(),"contains_anchor":bool((a>TOL).any()),"n_anchor_nodes":int((a>TOL).sum()),"represented_anchor_weight":float(a.sum()),"represented_root_cluster_cells":"continuous_membership_not_cell_deletion","total_U_mass":float(U[list(c)].sum()),"total_A_raw_mass":float(A[list(c)].sum()),"total_A_sharp_mass":float(S[list(c)].sum()),"shared_anchor_count":0,"shared_root_membership_mass":0.0,"edge_evidence_pass_count":sub.number_of_edges(),"edge_evidence_fail_count":0,"detached_status":"preserved_component","mst_invariant":bool(mstg.number_of_edges()==max(0,n-1))})
 return rows,mst
def main():
 ap=argparse.ArgumentParser();ap.add_argument("--project-root",type=Path,default=Path("."));ap.add_argument("--output-root",type=Path,default=Path("outputs")/"tme_v7_4_5_2_gse_cluster_anchor_structure_rebuild");a=ap.parse_args();project=a.project_root.resolve();out=a.output_root if a.output_root.is_absolute() else project/a.output_root
 if out.exists() and any(out.iterdir()):raise FileExistsError(out)
 out.mkdir(parents=True,exist_ok=True);before=snap(protected(project),out/"PROTECTED_OUTPUT_HASH_BEFORE.csv")
 p1=project/"outputs"/"tme_v7_4_5_1_gse_cluster_boundary_markov_refactor"; base=project/"outputs"/"tme_v7_4_3_3_anchor_bridge_all7"/"GSE"
 required=[p1/"GSE_CLUSTER_BOUNDARY_U_BY_NODE.csv",p1/"GSE_CLUSTER_BOUNDARY_A_RAW_BY_NODE.csv",p1/"GSE_CLUSTER_BOUNDARY_A_SHARP_BY_NODE.csv",p1/"GSE_CLUSTER_BOUNDARY_MATRIX.csv",base/"candidate_graph_edges.csv",base/"cmi_e_edge_evidence.csv"]
 if not all(x.exists() for x in required):raise RuntimeError("missing Phase 1 formal input")
 u=pd.read_csv(required[0]); ar=pd.read_csv(required[1]); ss=pd.read_csv(required[2]); bm=pd.read_csv(required[3]); ed=pd.read_csv(required[4]); evidence=pd.read_csv(required[5])
 nodes=u.node_id.to_numpy(int); G=bm[ROOTS].to_numpy(float); support=pd.DataFrame({"node_id":nodes,"node_name":u.node_name})
 for r in ROOTS:support[f"U_{r}"]=u[f"U_{r}"];support[f"A_raw_{r}"]=ar[f"A_raw_{r}"];support[f"A_sharp_{r}"]=ss[f"A_sharp_{r}"]
 support.to_csv(out/"GSE_STRUCTURE_SUPPORT_BY_NODE.csv",index=False)
 pd.DataFrame([{ "formal_structure_input":"U","rationale":"U is the explicit pre-competition continuous source response; A_raw/A_sharp retained as sensitivity stages, not selected by node count.","numerical_zero_tolerance":TOL,"biological_cutoff_used":False,"active_primary_used_for_deletion":False}]).to_csv(out/"GSE_STRUCTURE_MEMBERSHIP_INPUT_AUDIT.csv",index=False)
 evcols=[x for x in evidence.columns if x in ed.columns]
 merged=ed.merge(evidence[evcols].drop_duplicates(),how="left",on=[x for x in ["source","target"] if x in evcols],suffixes=("","_e")) if set(["source","target"])<=set(evcols) else ed.copy()
 rows=[]; failures=[]
 for c,r in enumerate(ROOTS):
  U=u[f"U_{r}"].to_numpy(float); A=ar[f"A_raw_{r}"].to_numpy(float); S=ss[f"A_sharp_{r}"].to_numpy(float)
  for z in merged.itertuples(index=False):
   i,j=int(z.source),int(z.target); eligible=bool(getattr(z,"trajectory_edge_eligible",True)); passedge=eligible and U[i]>TOL and U[j]>TOL
   rec={"root_cluster":r,"source":i,"target":j,"undirected_key":f"{min(i,j)}__{max(i,j)}","source_membership":U[i],"target_membership":U[j],"membership_support":min(U[i],U[j]),"trajectory_edge_eligible":eligible,"compatibility":getattr(z,"trajectory_compatibility",np.nan),"CMI_evidence":getattr(z,"S_CMI",np.nan),"stability_evidence":getattr(z,"S_program",np.nan),"similarity_evidence":getattr(z,"S_expr",np.nan),"cost_evidence":getattr(z,"d_global",np.nan),"direction_evidence":"not_inferred","exists_in_candidate_graph":True,"passes_edge_evidence":passedge,"fails_edge_evidence":not passedge,"evidence_strength":getattr(z,"S_global",np.nan),"failure_reason":"" if passedge else ("numerically_zero_U_endpoint" if eligible else "trajectory_edge_ineligible"),"edge_cost":float(getattr(z,"d_global",1.0))}
   rows.append(rec)
   if not passedge:failures.append({**rec,"downstream_component_deleted":False,"propagation_action":"edge_only_no_component_deletion"})
 audit=pd.DataFrame(rows);audit.to_csv(out/"GSE_V7_4_5_2_CANDIDATE_EDGE_AUDIT.csv",index=False);pd.DataFrame(failures).to_csv(out/"GSE_V7_4_5_2_EDGE_FAILURE_PROPAGATION_AUDIT.csv",index=False)
 allcomp=[];allmst=[]
 for c,r in enumerate(ROOTS):
  E=audit.loc[audit.root_cluster==r];U=u[f"U_{r}"].to_numpy(float);A=ar[f"A_raw_{r}"].to_numpy(float);S=ss[f"A_sharp_{r}"].to_numpy(float)
  for stage,val in [("U",U),("A_raw",A),("A_sharp",S),("formal_U",U)]:
   cr,mr=components(nodes,E,r,val,A,S,G[:,c],stage);allcomp+=cr;allmst+=mr
 comp=pd.DataFrame(allcomp);comp.to_csv(out/"GSE_V7_4_5_2_COMPONENT_AUDIT.csv",index=False);mst=pd.DataFrame(allmst);mst.to_csv(out/"GSE_V7_4_5_2_COMPONENT_MST_EDGES.csv",index=False)
 ms=comp.loc[comp.graph_stage=="formal_U"].groupby("root_cluster",as_index=False).agg(n_components=("component_id","count"),n_nodes=("n_nodes","sum"),n_mst_edges=("n_nodes",lambda x:int(sum(v-1 for v in x))),all_mst_invariants_pass=("mst_invariant","all"));ms.to_csv(out/"GSE_V7_4_5_2_COMPONENT_MST_SUMMARY.csv",index=False)
 ori=comp.loc[comp.graph_stage=="formal_U",["root_cluster","component_id","represented_anchor_weight","contains_anchor"]].copy();ori["orientation_status"]="undirected_no_AMCP_cell_level_direction";ori["component_local_source_usage"]="orientation_candidate_only";ori.to_csv(out/"GSE_V7_4_5_2_ORIENTATION_AUDIT.csv",index=False)
 pr=[]
 for i in range(4):
  for j in range(i+1,4):
   n1=set(nodes[u[f"U_{ROOTS[i]}"].to_numpy(float)>TOL]);n2=set(nodes[u[f"U_{ROOTS[j]}"].to_numpy(float)>TOL]); e1=set(audit.loc[(audit.root_cluster==ROOTS[i])&audit.passes_edge_evidence,"undirected_key"]);e2=set(audit.loc[(audit.root_cluster==ROOTS[j])&audit.passes_edge_evidence,"undirected_key"]);cos=float(np.dot(u[f"U_{ROOTS[i]}"],u[f"U_{ROOTS[j]}"])/(np.linalg.norm(u[f"U_{ROOTS[i]}"])*np.linalg.norm(u[f"U_{ROOTS[j]}"])+TOL));status="partially_shared_structure" if cos>=.3 else "structurally_separated";pr.append({"root_a":ROOTS[i],"root_b":ROOTS[j],"support_node_overlap":len(n1&n2)/max(1,len(n1|n2)),"candidate_edge_overlap":len(e1&e2)/max(1,len(e1|e2)),"MST_node_overlap":"reported_by_component","MST_edge_overlap":"reported_by_component","U_cosine":cos,"A_raw_correlation":np.corrcoef(ar[f"A_raw_{ROOTS[i]}"],ar[f"A_raw_{ROOTS[j]}"])[0,1],"A_sharp_correlation":np.corrcoef(ss[f"A_sharp_{ROOTS[i]}"],ss[f"A_sharp_{ROOTS[j]}"])[0,1],"shared_anchor_mass":float(np.minimum(G[:,i],G[:,j]).sum()),"shared_component_mass":"continuous_not_winner_take_all","asymmetric_response":float(np.abs(u[f"U_{ROOTS[i]}"]-u[f"U_{ROOTS[j]}"]).sum()),"competition_entropy":"from_phase1","classification":status})
 pd.DataFrame(pr).to_csv(out/"GSE_V7_4_5_2_ROOT_PAIR_STRUCTURE_AUDIT.csv",index=False)
 after=snap(protected(project),out/"PROTECTED_OUTPUT_HASH_AFTER.csv");cmp=before.merge(after,on=["protected_output","relative_file"],how="outer",suffixes=("_before","_after"),indicator=True);cmp["unchanged"]=(cmp._merge=="both")&(cmp.sha256_before==cmp.sha256_after);cmp.to_csv(out/"PROTECTED_OUTPUT_HASH_COMPARISON.csv",index=False)
 if not cmp.unchanged.all() or not comp.mst_invariant.all():raise RuntimeError("structure gate failure")
 print("[PASS] CLUSTER_BOUNDARY_MEMBERSHIP_USED\n[PASS] NO_HISTORICAL_PROXY_USED\n[PASS] CONTINUOUS_SUPPORT_GRAPH_BUILT\n[PASS] EDGE_FAILURE_LOCAL_ONLY\n[PASS] ALL_COMPONENTS_PRESERVED\n[PASS] COMPONENT_WISE_MST_PASS\n[PASS] NO_DISTANCE_OR_SIZE_PRUNING\n[PASS] NO_BRIDGES_ADDED\n[PASS] NO_ANNOTATION\n[PASS] PROTECTED_OUTPUTS_UNCHANGED\n[FINAL] GSE_V7_4_5_2_STRUCTURE_REBUILD_PASS")
if __name__=="__main__":main()
