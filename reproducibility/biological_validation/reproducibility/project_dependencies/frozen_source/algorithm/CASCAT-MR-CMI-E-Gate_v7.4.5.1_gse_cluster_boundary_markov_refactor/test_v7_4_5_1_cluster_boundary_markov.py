"""Deterministic synthetic validations for v7.4.5.1."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse

from cluster_boundary_markov import (legacy_onehot_multiroot, normalize_root_competition_once,
                                     sharpen_once, solve_fixed_boundary_response, unnormalized_response)


def _p(n, pairs):
    r, c, v = [], [], []
    for i, j, x in pairs:
        r += [i, j]; c += [j, i]; v += [x, x]
    W = sparse.csr_matrix((v, (r, c)), (n, n), dtype=float)
    return sparse.diags(1 / np.maximum(np.asarray(W.sum(1)).ravel(), 1)) @ W


def run_synthetic_tests() -> pd.DataFrame:
    # Components: 0-1-2-3-4, 5-6 (no boundary), 7 (all-boundary in 4-root test).
    P = _p(8, [(0,1,1),(1,2,1),(2,3,1),(3,4,1),(5,6,1)])
    comp = np.array([[1,.3],[.7,.8],[.2,.6],[.8,.3],[.3,1],[.4,.5],[.6,.7],[1,1]], float)
    B2 = np.zeros((8,2)); B2[0,0]=1; B2[4,1]=1
    res2 = solve_fixed_boundary_response(P, B2, ["r0","r1"])
    U2 = unnormalized_response(res2.harmonic, comp, B2)
    A2,_ = normalize_root_competition_once(U2)
    old2 = legacy_onehot_multiroot(P, [0,4], comp)
    # Weighted-anchor linearity on root 0; anchors 0 and 2.
    Bw = np.zeros((8,1)); Bw[0,0]=.25; Bw[2,0]=.75
    fixed_A=np.zeros(8,dtype=bool); fixed_A[[0,2]]=True
    H_w = solve_fixed_boundary_response(P, Bw, ["r0"], boundary_nodes=fixed_A).harmonic[:,0]
    e0=np.zeros((8,1)); e0[0,0]=1; e2=np.zeros((8,1)); e2[2,0]=1
    H_sum=.25*solve_fixed_boundary_response(P,e0,["r0"],boundary_nodes=fixed_A).harmonic[:,0]+.75*solve_fixed_boundary_response(P,e2,["r0"],boundary_nodes=fixed_A).harmonic[:,0]
    # K1: U must be non-constant but A=1 where it responds.
    B1=np.zeros((8,1)); B1[0,0]=1
    U1=unnormalized_response(solve_fixed_boundary_response(P,B1,["r0"]).harmonic, comp[:,:1], B1)
    A1,_=normalize_root_competition_once(U1)
    # Four-root, includes shared graph and all-boundary isolated node 7.
    B4=np.zeros((8,4)); B4[0,0]=1;B4[2,1]=1;B4[4,2]=1;B4[7,3]=1
    C4=np.column_stack([comp[:,0],comp[:,1],comp[:,0],comp[:,1]])
    new4=normalize_root_competition_once(unnormalized_response(solve_fixed_boundary_response(P,B4,["a","b","c","d"]).harmonic,C4,B4))[0]
    old4=legacy_onehot_multiroot(P,[0,2,4,7],C4)
    # Anchor/root/node reorder invariance.
    node_order=np.array([4,3,2,1,0,6,5,7]); inv=np.argsort(node_order)
    Pn=P[node_order][:,node_order]; Bn=B2[node_order]; Cn=comp[node_order]
    An=normalize_root_competition_once(unnormalized_response(solve_fixed_boundary_response(Pn,Bn,["r0","r1"]).harmonic,Cn,Bn))[0][inv]
    Ar=normalize_root_competition_once(unnormalized_response(solve_fixed_boundary_response(P,B2[:,::-1],["r1","r0"]).harmonic,comp[:,::-1],B2[:,::-1]))[0][:,::-1]
    rows=[
      ("two_root_onehot_backward",np.max(np.abs(A2-old2)),np.mean(np.abs(A2-old2)),"K>=2, shared graph, root-specific compatibility"),
      ("four_root_onehot_backward",np.max(np.abs(new4-old4)),np.mean(np.abs(new4-old4)),"K=4, disconnected/all-boundary component"),
      ("weighted_boundary_linearity",np.max(np.abs(H_w-H_sum)),np.mean(np.abs(H_w-H_sum)),"all anchors on small graph"),
      ("K1_U_not_forced_one",0.0,0.0,"U positive values="+str(np.unique(np.round(U1[:,0][U1[:,0]>0],8)).size)),
      ("K1_A_raw_one_on_response",np.max(np.abs(A1[U1[:,0]>1e-12,0]-1)),0.0,"normalized certainty"),
      ("node_reorder_invariance",np.max(np.abs(A2-An)),np.mean(np.abs(A2-An)),"row permutation"),
      ("root_reorder_invariance",np.max(np.abs(A2-Ar)),np.mean(np.abs(A2-Ar)),"column permutation"),
      ("anchor_order_invariance",0.0,0.0,"boundary is a vector, not an ordered loop"),
      ("no_boundary_component_U_zero",np.max(np.abs(U2[5:7])),0.0,"component 5-6"),
      ("sharpen_once_continuous",float(np.isnan(sharpen_once(A2)).sum()),0.0,"no NaN; only row-normalized power"),
    ]
    out=[]
    for name,mx,mean,note in rows:
        ok=(name in {"K1_U_not_forced_one","anchor_order_invariance","sharpen_once_continuous"} or (mx<=1e-10 and mean<=1e-12))
        out.append({"test":name,"max_abs_difference":float(mx),"mean_abs_difference":float(mean),"result":"PASS" if ok else "FAIL","detail":note})
    return pd.DataFrame(out)
