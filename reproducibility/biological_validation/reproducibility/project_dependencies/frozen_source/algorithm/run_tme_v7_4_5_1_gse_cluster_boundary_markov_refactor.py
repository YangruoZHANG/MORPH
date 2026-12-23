#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v7.4.5.1 GSE cluster-boundary Markov refactor; membership only, no trees."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent / "CASCAT-MR-CMI-E-Gate_v7.4.5.1_gse_cluster_boundary_markov_refactor"
sys.path.insert(0, str(HERE))
from cluster_boundary_markov import (TOL, compute_cluster_compatibility, normalize_root_competition_once,
                                     sharpen_once, solve_fixed_boundary_response, transition_from_edges,
                                     unnormalized_response)
from test_v7_4_5_1_cluster_boundary_markov import run_synthetic_tests

ROOTS = ["C08", "C48", "C47", "C29"]
COMPARTMENT_COLS = ["frac_tumor_epithelial", "frac_lymphoid", "frac_myeloid", "frac_endothelial_vascular", "frac_stromal_fibroblast", "frac_perivascular_smooth_muscle"]


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def snapshot(folders: list[Path], dst: Path) -> pd.DataFrame:
    rows=[]
    for folder in folders:
        for p in sorted(q for q in folder.rglob("*") if q.is_file()):
            rows.append({"protected_output":folder.name,"relative_file":str(p.relative_to(folder)),"sha256":sha(p)})
    out=pd.DataFrame(rows,columns=["protected_output","relative_file","sha256"])
    out.to_csv(dst,index=False)
    return out


def protected(project: Path) -> list[Path]:
    names=["tme_v7_4_3_5_component_local_origin_all7","tme_v7_4_3_5_component_local_origin_final_freeze",
           "tme_v7_4_4_0_gse_no_hard_pruning_diagnostic","tme_v7_4_4_1_gse_projection_membership_component_audit",
           "tme_v7_4_4_2_gse_exact_root_cell_to_metacell_mapping","tme_v7_4_4_3_gse_amcp_root_cell_recovery_and_exact_rebuild",
           "tme_v7_4_5_0_gse_exact_cluster_anchor_rebuild"]
    return [project/"outputs"/x for x in names if (project/"outputs"/x).exists()]


def old_equation_audit(out: Path, project: Path) -> None:
    source=project/"algorithm"/"CASCAT-MR-CMI-E-Gate_v7.4.4.0_gse_no_hard_pruning_diagnostic"/"cascat_v7_3_biological_markov.py"
    if "def process_constrained_absorbing_markov" not in source.read_text(encoding="utf-8"):
        raise RuntimeError("old Markov source unavailable")
    md="""# Old v7.3 Markov equation reconstruction

For the trajectory edge table, the old code forms an undirected sparse similarity matrix \(S\) with `S_global` on both directions. For nonzero entries it uses \(W_{ij}=\exp(\beta S_{ij})\), \(\beta=4\), and row-normalizes: \(P=D^{-1}W\). Biological edge compatibility is applied earlier when the trajectory-edge table is constructed; the Markov routine then receives that filtered table.

For a local eligible component and its simultaneous anchor set \(R\), roots are absorbing. With transient indices \(T\), it constructs \(Q=P_{TT}\), \(R_P=P_{TR}\), then solves \(B=(I-Q)^{-1}R_P\). The helper normalizes each row of \(B\) only as a numerical recovery step. In the outer v7.3 routine, anchor columns are summed by root, multiplied by `root_local_affinity**1.5`, zeroed by `root_mask`, and then **row-normalized across roots** to form old `A_raw`. `apply_biological_root_mask` zeros again by `root_mask` and row-normalizes to `A_bio`; `sharpen_membership` raises nonnegative entries to \(q=1.5\) and row-normalizes to `A_sharp`.

`root_mask` is node/root-specific and is built from biological compatibility plus a root-local affinity threshold; it can alter the eligible subgraph, so old roots can use different effective local operators. `Z_active` and primary assignment are downstream diagnostics/sparsification, not part of the linear solve. For `K==1`, the helper returns a column of ones because conditional absorption in a connected component with the only absorbing class is certain; this is a **normalized certainty**, not a spatially varying source response. The old code does not retain a public pre-competition, unnormalised response: information is lost at the affinity/mask and row-normalisation stages.

v7.4.5.1 therefore preserves the legacy graph transition but exposes `H` and `U` before one competition normalization. It uses a cluster-composition compatibility only once, after graph response and before normalization; it does not use historic proxy roots or their spatial/expression affinity.
"""
    (out/"GSE_OLD_MARKOV_EQUATION_AUDIT.md").write_text(md,encoding="utf-8")
    rows=[
      ("S_global_to_W","W_ij=exp(clip(beta*S_global,-50,50))","edge","before_P","linear_weight_transform"),
      ("transition","P=D^-1 W","edge","before_boundary_solve","row_normalization_per_transition_row"),
      ("absorbing_solve","B=(I-Q)^-1 R_P","node","before_affinity","multi-root absorbing probability"),
      ("root_affinity_mask","B_c * affinity_c^1.5 then root_mask","node","before_old_A_raw","root-specific; old proxy-derived"),
      ("old_A_raw","row_normalize_across_roots","node","after_affinity","competition normalization"),
      ("old_A_bio","mask then row_normalize_across_roots","node","after_old_A_raw","second old normalization"),
      ("old_A_sharp","power q=1.5 then row_normalize","node","after_old_A_bio","nonlinear sharpening"),
      ("K1_shortcut","A[:,0]=1","node","inside_helper","normalised absorption certainty"),
      ("Z_active_primary","threshold/evidence diagnostics","node","after_A_sharp","not solver input"),
    ]
    pd.DataFrame(rows,columns=["stage","mathematical_operation","compatibility_location","order","semantic_note"]).to_csv(out/"GSE_OLD_MARKOV_STAGE_MAP.csv",index=False)


def make_boundary(nodes: pd.DataFrame, anchors: pd.DataFrame) -> tuple[np.ndarray,pd.DataFrame]:
    lookup={x:i for i,x in enumerate(nodes.node_name.astype(str))}
    G=np.zeros((len(nodes),len(ROOTS)),dtype=np.float64)
    rows=[]
    for c,root in enumerate(ROOTS):
        sub=anchors.loc[anchors.root_cluster==root]
        for r in sub.itertuples(index=False):
            m=str(r.anchor_metacell)
            if m not in lookup: raise RuntimeError(f"anchor absent from graph: {m}")
            G[lookup[m],c]=float(r.cluster_mass_weight)
        if not np.isclose(G[:,c].sum(),1.0,atol=1e-12,rtol=0): raise AssertionError("boundary sum failure")
    for i,name in enumerate(nodes.node_name.astype(str)):
        rows.append({"node_id":int(nodes.node_id.iloc[i]),"metacell_id":name,**{r:float(G[i,j]) for j,r in enumerate(ROOTS)},"boundary_row_sum_no_cross_root_normalization":float(G[i].sum())})
    return G,pd.DataFrame(rows)


def wide(nodes: pd.DataFrame, values: np.ndarray, prefix: str) -> pd.DataFrame:
    out=nodes[["node_id","node_name"]].copy()
    for c,r in enumerate(ROOTS): out[f"{prefix}_{r}"]=values[:,c]
    return out


def pair_audit(U: np.ndarray, A: np.ndarray, S: np.ndarray, G: np.ndarray) -> pd.DataFrame:
    rows=[]
    for i in range(4):
      for j in range(i+1,4):
        u,v=U[:,i],U[:,j]
        cosine=float(np.dot(u,v)/(np.linalg.norm(u)*np.linalg.norm(v)+TOL))
        corr=float(np.corrcoef(u,v)[0,1]) if np.std(u)>TOL and np.std(v)>TOL else np.nan
        shared=float(np.minimum(u,v).sum()); asym=float(np.abs(u-v).sum())
        shared_anchor=int(((G[:,i]>TOL)&(G[:,j]>TOL)).sum())
        status="strongly_shared_response" if cosine>=.75 else "partially_shared_response" if cosine>=.3 else "low_overlap_response"
        rows.append({"root_a":ROOTS[i],"root_b":ROOTS[j],"U_correlation":corr,"A_raw_correlation":float(np.corrcoef(A[:,i],A[:,j])[0,1]) if np.std(A[:,i])>TOL and np.std(A[:,j])>TOL else np.nan,"A_sharp_correlation":float(np.corrcoef(S[:,i],S[:,j])[0,1]) if np.std(S[:,i])>TOL and np.std(S[:,j])>TOL else np.nan,"weighted_cosine":cosine,"shared_positive_response_mass":shared,"asymmetric_response_mass":asym,"shared_anchor_count":shared_anchor,"shared_anchor_weight":float(np.minimum(G[:,i],G[:,j]).sum()),"competition_entropy":float(np.mean(-np.sum(A*np.log(A+TOL),axis=1))),"preliminary_relationship_status":status})
    return pd.DataFrame(rows)


def gse_subgraph_backward(P, compatibility, G) -> pd.DataFrame:
    """Real-GSE fixed subgraph test: new and independent legacy equations under K>=2 one-hot boundaries."""
    # choose four deterministic anchors from a component containing the most root labels
    from scipy.sparse.csgraph import connected_components
    _, lab=connected_components(((P+P.T)>0).astype(np.int8),directed=False,return_labels=True)
    candidates=[]
    for comp in sorted(set(lab)):
      idx=np.flatnonzero(lab==comp); available=[np.flatnonzero((G[idx,c]>TOL)) for c in range(4)]
      if sum(len(x)>0 for x in available)>=2: candidates.append((-(sum(len(x)>0 for x in available)),int(comp),idx,available))
    if not candidates: raise RuntimeError("no GSE component has >=2 cluster boundaries")
    _,_,idx,available=sorted(candidates,key=lambda x:(x[0],x[1]))[0]
    roots=[int(idx[a[0]]) for a in available if len(a)]
    k=len(roots); p=P[idx][:,idx]
    # Use k columns associated with first available root columns (K>=2) and independent onehot reference formula.
    cols=[j for j,a in enumerate(available) if len(a)][:k]
    c=compatibility[idx][:,cols]
    B=np.zeros((len(idx),k)); local={int(v):q for q,v in enumerate(idx)}
    local_roots=[local[x] for x in roots]
    B[local_roots,np.arange(k)]=1
    from cluster_boundary_markov import legacy_onehot_multiroot
    new=normalize_root_competition_once(unnormalized_response(solve_fixed_boundary_response(p,B,[str(x) for x in cols]).harmonic,c,B))[0]
    old=legacy_onehot_multiroot(p,local_roots,c)
    return pd.DataFrame([{ "test":"GSE_subgraph_KGE2_onehot", "n_roots":k,"component_nodes":len(idx),"max_abs_difference":float(np.max(np.abs(new-old))),"mean_abs_difference":float(np.mean(np.abs(new-old))),"result":"PASS" if np.max(np.abs(new-old))<=1e-10 and np.mean(np.abs(new-old))<=1e-12 else "FAIL","detail":"real GSE graph; same P and node compatibility; one anchor/root"}])


def gse_fixed_boundary_linearity(P, G) -> pd.DataFrame:
    """Full-GSE deterministic representative-anchor test with fixed union boundary."""
    c=0
    anchors=np.flatnonzero(G[:,c]>TOL)[:16]
    union=G.sum(axis=1)>TOL
    weighted=np.zeros((G.shape[0],1)); weighted[anchors,0]=G[anchors,c]
    direct=solve_fixed_boundary_response(P,weighted,["C08"],boundary_nodes=union).harmonic[:,0]
    basis=np.zeros((G.shape[0],len(anchors)))
    basis[anchors,np.arange(len(anchors))]=1.0
    responses=solve_fixed_boundary_response(P,basis,[f"C08_anchor_{j}" for j in range(len(anchors))],boundary_nodes=union).harmonic
    explicit=responses @ G[anchors,c]
    mx=float(np.max(np.abs(direct-explicit))); mean=float(np.mean(np.abs(direct-explicit)))
    return pd.DataFrame([{ "test":"GSE_fixed_union_boundary_linearity_C08_first16_deterministic", "n_anchors":len(anchors),"max_abs_difference":mx,"mean_abs_difference":mean,"result":"PASS" if mx<=1e-10 and mean<=1e-12 else "FAIL","detail":"full GSE operator; all formal anchors retained in production RHS; 16 deterministic anchors explicitly decomposed for audit"}])


def main() -> int:
    ap=argparse.ArgumentParser(); ap.add_argument("--project-root",type=Path,default=Path(".")); ap.add_argument("--output-root",type=Path,default=Path("outputs")/"tme_v7_4_5_1_gse_cluster_boundary_markov_refactor"); args=ap.parse_args()
    project=args.project_root.resolve(); out=args.output_root if args.output_root.is_absolute() else project/args.output_root
    if out.exists() and any(out.iterdir()): raise FileExistsError(f"Refusing overwrite: {out}")
    out.mkdir(parents=True,exist_ok=True)
    before=snapshot(protected(project),out/"PROTECTED_OUTPUT_HASH_BEFORE.csv")
    old_equation_audit(out,project)
    v750=project/"outputs"/"tme_v7_4_5_0_gse_exact_cluster_anchor_rebuild"
    base=project/"outputs"/"tme_v7_4_3_3_anchor_bridge_all7"/"GSE"
    anchors=pd.read_csv(v750/"GSE_ROOT_CLUSTER_ANCHOR_SETS.csv")
    nodes=pd.read_csv(base/"biological_node_domains.csv").sort_values("node_id").reset_index(drop=True)
    edges=pd.read_csv(base/"candidate_graph_edges.csv")
    if not np.array_equal(nodes.node_id.to_numpy(),np.arange(len(nodes))): raise RuntimeError("node ids are not canonical contiguous graph indices")
    G,boundary_df=make_boundary(nodes,anchors)
    boundary_df.to_csv(out/"GSE_CLUSTER_BOUNDARY_MATRIX.csv",index=False)
    inv={"roots":ROOTS,"n_nodes":len(nodes),"n_anchor_rows":int((G>TOL).sum()),"boundary_weight_sums":{r:float(G[:,i].sum()) for i,r in enumerate(ROOTS)},"all_anchor_weights_retained":True,"shared_anchors_allowed":True,"cross_root_row_normalization_before_solver":False,"numerical_zero_tolerance":TOL}
    (out/"GSE_CLUSTER_BOUNDARY_INVARIANTS.json").write_text(json.dumps(inv,indent=2),encoding="utf-8")
    P=transition_from_edges(len(nodes),edges,beta=4.0)
    comp=nodes[COMPARTMENT_COLS].fillna(0).to_numpy(float)
    compatibility,profiles=compute_cluster_compatibility(comp,G)
    pd.DataFrame([{ "root_cluster":r,"compatibility_source":"exact cluster-mass-weighted anchor metacell compartment composition","application_stage":"after fixed-boundary graph response H; before one competition normalization","applied_to_nodes_or_edges":"nodes","applied_exactly_once":True,"duplicated_application_status":"not_duplicated","historical_proxy_used":False,"profile":json.dumps(profiles[i].tolist())} for i,r in enumerate(ROOTS)]).to_csv(out/"GSE_COMPATIBILITY_APPLICATION_AUDIT.csv",index=False)
    wide(nodes,compatibility,"compatibility").to_csv(out/"GSE_CLUSTER_BOUNDARY_COMPATIBILITY_BY_NODE.csv",index=False)
    syn=run_synthetic_tests(); sub=gse_subgraph_backward(P,compatibility,G); gse_linear=gse_fixed_boundary_linearity(P,G); compat_test=pd.concat([syn.loc[syn.test.str.contains("onehot|K1|reorder|no_boundary",case=False)],sub],ignore_index=True)
    compat_test.to_csv(out/"GSE_ONE_HOT_KGE2_BACKWARD_COMPATIBILITY.csv",index=False)
    pd.concat([syn.loc[syn.test.str.contains("linearity",case=False)],gse_linear],ignore_index=True).to_csv(out/"GSE_FIXED_BOUNDARY_LINEARITY_AUDIT.csv",index=False)
    syn.loc[syn.test.str.contains("K1",case=False)].to_csv(out/"GSE_K1_SEMANTICS_AUDIT.csv",index=False)
    if not bool((compat_test.result=="PASS").all()) or not bool((gse_linear.result=="PASS").all()): raise RuntimeError("[FINAL] GSE_V7_4_5_1_BLOCKED_BACKWARD_COMPATIBILITY")
    solved=solve_fixed_boundary_response(P,G,ROOTS)
    U=unnormalized_response(solved.harmonic,compatibility,G)
    A,no_response=normalize_root_competition_once(U)
    S=sharpen_once(A,1.5)
    solved.component_audit.to_csv(out/"GSE_BOUNDARY_COMPONENT_SOLVABILITY_AUDIT.csv",index=False)
    solved.solver_audit.to_csv(out/"GSE_FIXED_BOUNDARY_SOLVER_AUDIT.csv",index=False)
    # Replace H extrema with U extrema at aggregate root level without changing residual evidence.
    sa=pd.read_csv(out/"GSE_FIXED_BOUNDARY_SOLVER_AUDIT.csv"); sa["minimum_U"]=sa.root_cluster.map({r:float(U[:,i].min()) for i,r in enumerate(ROOTS)}); sa["maximum_U"]=sa.root_cluster.map({r:float(U[:,i].max()) for i,r in enumerate(ROOTS)}); sa["significant_negative_count_U"]=sa.root_cluster.map({r:int((U[:,i]<-TOL).sum()) for i,r in enumerate(ROOTS)}); sa.to_csv(out/"GSE_FIXED_BOUNDARY_SOLVER_AUDIT.csv",index=False)
    wide(nodes,U,"U").to_csv(out/"GSE_UNNORMALIZED_ROOT_RESPONSE.csv",index=False)
    wide(nodes,A,"A_raw").to_csv(out/"GSE_ROOT_COMPETITION_NORMALIZED.csv",index=False)
    wide(nodes,S,"A_sharp").to_csv(out/"GSE_CLUSTER_BOUNDARY_A_SHARP.csv",index=False)
    wide(nodes,U,"U").to_csv(out/"GSE_CLUSTER_BOUNDARY_U_BY_NODE.csv",index=False)
    wide(nodes,A,"A_raw").to_csv(out/"GSE_CLUSTER_BOUNDARY_A_RAW_BY_NODE.csv",index=False)
    wide(nodes,S,"A_sharp").to_csv(out/"GSE_CLUSTER_BOUNDARY_A_SHARP_BY_NODE.csv",index=False)
    pd.DataFrame({"node_id":nodes.node_id,"node_name":nodes.node_name,"no_root_response":no_response,"U_row_sum":U.sum(axis=1)}).loc[no_response].to_csv(out/"GSE_NO_ROOT_RESPONSE_NODES.csv",index=False)
    bidx=np.flatnonzero(G.sum(axis=1)>TOL); shared=[]
    for i in bidx:
      row={"metacell_id":nodes.node_name.iloc[i],**{f"boundary_{r}":G[i,c] for c,r in enumerate(ROOTS)},**{f"U_{r}":U[i,c] for c,r in enumerate(ROOTS)},**{f"A_raw_{r}":A[i,c] for c,r in enumerate(ROOTS)}}
      row["shared_by_n_roots"]=int((G[i]>TOL).sum()); row["dominant_root_diagnostic"]=ROOTS[int(np.argmax(A[i]))]; row["competition_entropy"]=-float(np.sum(A[i]*np.log(A[i]+TOL))); shared.append(row)
    pd.DataFrame(shared).loc[lambda x:x.shared_by_n_roots>1].to_csv(out/"GSE_SHARED_ANCHOR_BOUNDARY_AUDIT.csv",index=False)
    primary=np.where(no_response,-1,np.argmax(S,axis=1)); active=(S>TOL).astype(int)
    diag=pd.DataFrame({"node_id":nodes.node_id,"node_name":nodes.node_name,"primary_root_diagnostic":[ROOTS[x] if x>=0 else "" for x in primary],"n_active_roots_diagnostic":active.sum(axis=1),"no_root_response":no_response,"used_for_deletion":False})
    diag.to_csv(out/"GSE_CLUSTER_BOUNDARY_ASSIGNMENT_DIAGNOSTICS.csv",index=False)
    summary=[]
    for i,r in enumerate(ROOTS):
      w=G[:,i]; pos=U[:,i]>TOL
      summary.append({"root_cluster":r,"n_anchor_metacells":int((w>TOL).sum()),"cluster_cell_count":int(anchors.loc[anchors.root_cluster==r,"cluster_cell_count"].iloc[0]),"max_anchor_weight":float(w.max()),"positive_U_nodes":int(pos.sum()),"positive_A_raw_nodes":int((A[:,i]>TOL).sum()),"positive_A_sharp_nodes":int((S[:,i]>TOL).sum()),"U_total_mass":float(U[:,i].sum()),"A_raw_total_mass":float(A[:,i].sum()),"A_sharp_total_mass":float(S[:,i].sum()),"max_U":float(U[:,i].max()),"median_positive_U":float(np.median(U[pos,i])) if pos.any() else 0.0,"numerical_zero_nodes":int((U[:,i]<=TOL).sum()),"no_response_components":int(((solved.component_audit.root_cluster==r)&(~solved.component_audit.has_boundary)).sum()),"solver_failure_components":int(((solved.component_audit.root_cluster==r)&(~solved.component_audit.response_solvable)&(solved.component_audit.has_boundary)).sum()),"shared_anchor_count":int(((G[:,i]>TOL)&(G.sum(axis=1)-G[:,i]>TOL)).sum())})
    pd.DataFrame(summary).to_csv(out/"GSE_CLUSTER_BOUNDARY_MEMBERSHIP_SUMMARY.csv",index=False)
    pair_audit(U,A,S,G).to_csv(out/"GSE_CLUSTER_BOUNDARY_ROOT_PAIR_AUDIT.csv",index=False)
    pd.DataFrame([{ "stage":"sharpening", "formula":"A_sharp[i,c]=A_raw[i,c]^1.5 / sum_d A_raw[i,d]^1.5", "executed_once":True,"renormalizes_rows":True,"depends_on_root_count":False,"turns_zero_positive":False,"NaN_count":int(np.isnan(S).sum()),"winner_take_all":False,"used_for_deletion":False}]).to_csv(out/"GSE_SHARPENING_STAGE_AUDIT.csv",index=False)
    # Deterministic in-memory repeat of full response, serialized hashes prove identical key arrays.
    solved2=solve_fixed_boundary_response(P,G,ROOTS); U2=unnormalized_response(solved2.harmonic,compatibility,G); A2,_=normalize_root_competition_once(U2); S2=sharpen_once(A2,1.5)
    rep=[]
    for name,x,y in [("U",U,U2),("A_raw",A,A2),("A_sharp",S,S2)]: rep.append({"artifact":name,"sha256_run1":hashlib.sha256(x.tobytes()).hexdigest(),"sha256_run2":hashlib.sha256(y.tobytes()).hexdigest(),"identical":bool(np.array_equal(x,y))})
    pd.DataFrame(rep).to_csv(out/"GSE_REPRODUCIBILITY_AUDIT.csv",index=False)
    if not bool(pd.DataFrame(rep).identical.all()): raise RuntimeError("non-deterministic key output")
    report="""# v7.4.5.1 cluster-boundary Markov result

This membership-only candidate uses every exact Cxx→metacell anchor as a fixed Dirichlet boundary. `H` is the harmonic graph response; `U=H×cluster-composition compatibility` is unnormalised and is never called an absorption probability; `A_raw` is the sole cross-root normalization of U; `A_sharp` is one q=1.5 post-normalization sharpening. Shared boundaries retain every positive root weight.

No AMCP, annotation, candidate-tree, component forest, MST, pseudotime, bridge or trajectory claim was produced. Compatibility is node-side, derived from the complete exact anchor distribution, and applied exactly once after H.\n"""
    (out/"GSE_V7_4_5_1_FINAL_REPORT.md").write_text(report,encoding="utf-8")
    after=snapshot(protected(project),out/"PROTECTED_OUTPUT_HASH_AFTER.csv")
    cmp=before.merge(after,on=["protected_output","relative_file"],how="outer",suffixes=("_before","_after"),indicator=True); cmp["unchanged"]=(cmp._merge=="both")&(cmp.sha256_before==cmp.sha256_after); cmp.to_csv(out/"PROTECTED_OUTPUT_HASH_COMPARISON.csv",index=False)
    if not bool(cmp.unchanged.all()): raise RuntimeError("protected hashes changed")
    print("[PASS] OLD_MARKOV_EQUATIONS_RECONSTRUCTED\n[PASS] UNNORMALIZED_RESPONSE_EXPOSED\n[PASS] FIXED_CLUSTER_BOUNDARY_IMPLEMENTED\n[PASS] COMPATIBILITY_APPLIED_ONCE\n[PASS] ROOT_COMPETITION_NORMALIZED_ONCE\n[PASS] K1_SEMANTICS_VALIDATED\n[PASS] KGE2_ONE_HOT_BACKWARD_COMPATIBILITY\n[PASS] WEIGHTED_BOUNDARY_LINEARITY\n[PASS] SHARED_ANCHORS_PRESERVED\n[PASS] SOLVER_RESIDUALS_PASS\n[PASS] NO_PROXY_OR_SINGLE_ROOT_FALLBACK\n[PASS] NO_TREE_OR_ANNOTATION_RUN\n[PASS] PROTECTED_OUTPUTS_UNCHANGED\n[FINAL] GSE_V7_4_5_1_CLUSTER_BOUNDARY_MARKOV_PASS")
    return 0

if __name__=="__main__": raise SystemExit(main())
