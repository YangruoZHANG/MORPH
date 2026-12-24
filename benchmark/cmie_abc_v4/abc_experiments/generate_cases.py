#!/usr/bin/env python3
"""Protocol-derived synthetic generator for MORPH Experiments A/B/C.

This is intentionally a new generator.  It creates the exact file contracts
consumed by the frozen Phase B detector and the original Phase C/D refinement
code; it does not implement any substitute score or detector.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path

import anndata as ad
import networkx as nx
import numpy as np
import pandas as pd
from scipy import sparse


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA_ROOT = HERE / "data"
GENERATOR_VERSION = "NEW_GENERATOR_FROM_PROTOCOL_20261125_V4"
GENES = {
    "source": [f"SRC{i}" for i in range(1, 11)],
    "receiver": [f"REC{i}" for i in range(1, 16)],
    "signature": [f"SIG{i}" for i in range(1, 11)],
    "environment1": [f"ENV1_{i}" for i in range(1, 11)],
    "environment2": [f"ENV2_{i}" for i in range(1, 11)],
    "negative": [[f"NEG{k}_{i}" for i in range(1, 9)] for k in range(1, 11)],
    "background": [f"BG{i}" for i in range(1, 21)],
    "transition": [f"TR{i}" for i in range(1, 11)],
}
_gene_groups: list[list[str]] = []
for _value in GENES.values():
    _gene_groups.extend(_value if isinstance(_value[0], list) else [_value])
ALL_GENES = list(dict.fromkeys(sum(_gene_groups, [])))


def stable_hash(payload: object) -> str:
    text = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def zscore(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    sd = float(np.std(x))
    return (x - float(np.mean(x))) / (sd if sd > 1e-9 else 1.0)


def poisson_program(rng: np.random.Generator, latent: np.ndarray, n_genes: int,
                    base: float = 2.4, gene_noise: float = 0.18) -> np.ndarray:
    offsets = rng.normal(0.0, gene_noise, size=n_genes)
    rates = np.exp(np.clip(base + latent[:, None] + offsets[None, :], -2.0, 5.5))
    return rng.poisson(rates).astype(np.float32)


def exact_exposure(coords: np.ndarray, source_idx: np.ndarray, source_score: np.ndarray,
                   receiver_idx: np.ndarray) -> np.ndarray:
    selected_cut = float(np.quantile(source_score[source_idx], 0.60))
    selected = source_idx[source_score[source_idx] >= selected_cut]
    dist = np.sqrt(((coords[receiver_idx, None, :] - coords[selected][None, :, :]) ** 2).sum(axis=2))
    nearest = dist.min(axis=1)
    radius = max(float(np.quantile(nearest, 0.35)), 1e-6)
    return np.exp(-np.square(nearest / radius))


def write_catalog(path: Path) -> None:
    rows = [
        {"program_id": "PRIMARY", "program_role": "primary_relation",
         "source_genes": ";".join(GENES["source"]), "receiver_genes": ";".join(GENES["receiver"])},
        {"program_id": "COLLISION_SIGNATURE", "program_role": "type_signature",
         "source_genes": ";".join(GENES["source"]), "receiver_genes": ";".join(GENES["signature"])},
    ]
    for idx, genes in enumerate(GENES["negative"], 1):
        rows.append({"program_id": f"NEG_{idx:02d}", "program_role": "negative_control",
                     "source_genes": ";".join(GENES["source"]), "receiver_genes": ";".join(genes)})
    rows.extend([
        {"program_id": "ENV_OBS_1", "program_role": "environment_covariate",
         "source_genes": ";".join(GENES["source"]), "receiver_genes": ";".join(GENES["environment1"])},
        {"program_id": "ENV_OBS_2", "program_role": "environment_covariate",
         "source_genes": ";".join(GENES["source"]), "receiver_genes": ";".join(GENES["environment2"])},
    ])
    pd.DataFrame(rows).to_csv(path, index=False)


def base_cells_three_roots(rng: np.random.Generator, n_per_root: int = 240):
    roots, branches, tau, coords = [], [], [], []
    for root in ("S", "R1", "R2"):
        for branch in ("b1", "b2"):
            n = n_per_root // 2
            t = np.linspace(0.02, 0.98, n) + rng.normal(0, 0.012, n)
            if root == "S":
                x = rng.normal(0.0, 0.18, n) + 0.25 * t
                y = (0.22 if branch == "b1" else -0.22) + rng.normal(0, 0.12, n)
            elif root == "R1" and branch == "b1":
                x = 0.35 + 0.35 * t + rng.normal(0, 0.14, n)
                y = 0.35 + rng.normal(0, 0.13, n)
            elif root == "R2" and branch == "b1":
                x = 0.35 + 0.35 * t + rng.normal(0, 0.14, n)
                y = -0.35 + rng.normal(0, 0.13, n)
            elif root == "R1":
                x = 5.5 + 1.5 * t + rng.normal(0, 0.18, n)
                y = 2.5 + rng.normal(0, 0.18, n)
            else:
                x = -5.5 - 1.5 * t + rng.normal(0, 0.18, n)
                y = -2.5 + rng.normal(0, 0.18, n)
            roots.extend([root] * n); branches.extend([branch] * n)
            tau.extend(t); coords.extend(np.column_stack([x, y]))
    return np.asarray(roots), np.asarray(branches), np.asarray(tau), np.asarray(coords, float)


def source_latent_three(roots: np.ndarray, branches: np.ndarray, tau: np.ndarray,
                        rng: np.random.Generator) -> np.ndarray:
    active = ((roots == "S") | ((roots == "R1") & (branches == "b2")) |
              ((roots == "R2") & (branches == "b2")))
    # Equal upper-tail activity keeps all six directed hypotheses eligible;
    # spatial placement, not program amplitude, distinguishes source directions.
    return 0.75 * active.astype(float) + 0.18 * np.sin(4 * np.pi * tau) + rng.normal(0, 0.10, len(tau))


def write_phase_b_contract(case_dir: Path, matrix: np.ndarray, obs: pd.DataFrame,
                           roots: np.ndarray, branches: np.ndarray, tau: np.ndarray,
                           metacells: np.ndarray | None = None) -> tuple[Path, Path]:
    event = case_dir / "event"; formal = case_dir / "formal_metacell"; phase_a = case_dir / "phase_a"
    event.mkdir(parents=True, exist_ok=True); formal.mkdir(parents=True, exist_ok=True); phase_a.mkdir(parents=True, exist_ok=True)
    cells = np.asarray(obs.index.astype(str))
    if metacells is None:
        metacells = np.asarray([f"MC_{i:04d}" for i in range(len(cells))])
    adata = ad.AnnData(X=sparse.csr_matrix(matrix), obs=obs.copy(),
                       var=pd.DataFrame(index=pd.Index(ALL_GENES, name="gene")))
    adata.write_h5ad(event / "synthetic.h5ad")
    pd.DataFrame({"cell_name": cells, "metacell_id": metacells}).to_csv(
        formal / "cell_to_metacell_mapping.csv", index=False)
    assign = pd.DataFrame({"root_id": roots, "unit_id": metacells, "membership": 1.0,
                           "pseudotime": np.clip(tau, 0, 1), "branch_id": branches})
    assign.to_csv(phase_a / "T0_STATE_NODE_ASSIGNMENTS.csv", index=False)
    write_catalog(case_dir / "PROGRAM_CATALOG.csv")
    return event, phase_a


def generate_a(case_dir: Path, config: dict) -> None:
    rng = np.random.default_rng(config["seed"])
    roots, branches, tau, coords = base_cells_three_roots(rng)
    n = len(roots); gene_idx = {g: i for i, g in enumerate(ALL_GENES)}
    matrix = np.zeros((n, len(ALL_GENES)), dtype=np.float32)
    src_lat = source_latent_three(roots, branches, tau, rng)
    src = poisson_program(rng, src_lat, len(GENES["source"]), base=2.2)
    matrix[:, [gene_idx[g] for g in GENES["source"]]] = src
    src_score = np.log1p(src).mean(axis=1)
    exposure = {}
    for sr in ("S", "R1", "R2"):
        sidx = np.flatnonzero(roots == sr)
        for rr in ("S", "R1", "R2"):
            if sr != rr:
                ridx = np.flatnonzero(roots == rr)
                exposure[(sr, rr)] = exact_exposure(coords, sidx, src_score, ridx)
    rec_lat = 0.15 * np.sin(2 * np.pi * tau) + rng.normal(0, 0.16, n)
    env1 = rng.normal(0, 0.35, n); env2 = rng.normal(0, 0.35, n)
    beta = float(config["effect"])
    promo_receiver, inhib_receiver = config["promotion_receiver"], config["inhibition_receiver"]
    for receiver, sign in ((promo_receiver, 1.0), (inhib_receiver, -1.0)):
        ridx = np.flatnonzero(roots == receiver)
        xtrue = zscore(exposure[("S", receiver)])
        other = "R2" if receiver == "R1" else "R1"
        xconf = zscore(exposure[(other, receiver)])
        z1 = 0.82 * xconf + 0.58 * rng.normal(size=len(ridx))
        z2 = 0.75 * zscore(np.sin(5 * np.pi * tau[ridx]) + 0.4 * xconf) + 0.55 * rng.normal(size=len(ridx))
        scenario = config["environment"]
        if scenario == "clean":
            outcome_env = 0.0; proxy1 = rng.normal(size=len(ridx)); proxy2 = rng.normal(size=len(ridx))
        elif scenario == "measured":
            outcome_env = 0.70 * z1; proxy1 = z1 + 0.08 * rng.normal(size=len(ridx)); proxy2 = z2 + 0.08 * rng.normal(size=len(ridx))
        elif scenario == "noisy":
            outcome_env = 0.70 * z1; proxy1 = z1 + 0.85 * rng.normal(size=len(ridx)); proxy2 = z2 + 0.85 * rng.normal(size=len(ridx))
        else:  # omitted: only z1 is accurately represented; z2 remains latent.
            outcome_env = 0.55 * z1 + 0.55 * z2
            proxy1 = z1 + 0.08 * rng.normal(size=len(ridx)); proxy2 = rng.normal(size=len(ridx))
        rec_lat[ridx] += sign * beta * xtrue + outcome_env
        env1[ridx] = proxy1; env2[ridx] = proxy2
    matrix[:, [gene_idx[g] for g in GENES["receiver"]]] = poisson_program(rng, rec_lat, len(GENES["receiver"]), base=2.55)
    matrix[:, [gene_idx[g] for g in GENES["signature"]]] = poisson_program(rng, rng.normal(0, 0.22, n), len(GENES["signature"]), base=2.1)
    matrix[:, [gene_idx[g] for g in GENES["environment1"]]] = poisson_program(rng, 0.65 * zscore(env1), len(GENES["environment1"]), base=2.35)
    matrix[:, [gene_idx[g] for g in GENES["environment2"]]] = poisson_program(rng, 0.65 * zscore(env2), len(GENES["environment2"]), base=2.35)
    for genes in GENES["negative"]:
        matrix[:, [gene_idx[g] for g in genes]] = poisson_program(rng, rng.normal(0, 0.25, n), len(genes), base=2.2)
    for key in ("background", "transition"):
        matrix[:, [gene_idx[g] for g in GENES[key]]] = poisson_program(rng, rng.normal(0, 0.25, n), len(GENES[key]), base=2.0)
    cells = [f"{config['case_id']}_C{i:04d}" for i in range(n)]
    obs = pd.DataFrame({"spatial_x": coords[:, 0], "spatial_y": coords[:, 1],
                        "cell.type": [f"{r}_{b}" for r, b in zip(roots, branches)]}, index=cells)
    write_phase_b_contract(case_dir, matrix, obs, roots, branches, tau)
    truth = []
    for sr in ("S", "R1", "R2"):
        for rr in ("S", "R1", "R2"):
            if sr == rr: continue
            label = "promotion" if (sr == "S" and rr == promo_receiver) else (
                "inhibition" if (sr == "S" and rr == inhib_receiver) else "none")
            truth.append({"source_root": sr, "receiver_root": rr, "truth_label": label,
                          "truth_signature": False, "affected_branch": "b1" if label != "none" else "none"})
    pd.DataFrame(truth).to_csv(case_dir / "TRUTH_RELATIONS.csv", index=False)


def base_cells_two_roots(rng: np.random.Generator, n_per_root: int = 240):
    roots, branches, tau, coords = [], [], [], []
    for root in ("S", "R"):
        for branch in ("b1", "b2"):
            n = n_per_root // 2
            t = np.linspace(0.02, 0.98, n) + rng.normal(0, 0.012, n)
            if root == "S":
                x = rng.normal(0.0, 0.18, n) + 0.20 * t
                y = (0.18 if branch == "b1" else -0.18) + rng.normal(0, 0.10, n)
            elif branch == "b1":
                x = 0.35 + 0.35 * t + rng.normal(0, 0.14, n)
                y = 0.35 + rng.normal(0, 0.12, n)
            else:
                x = 5.0 + 1.2 * t + rng.normal(0, 0.18, n)
                y = 2.2 + rng.normal(0, 0.15, n)
            roots.extend([root] * n); branches.extend([branch] * n); tau.extend(t)
            coords.extend(np.column_stack([x, y]))
    return np.asarray(roots), np.asarray(branches), np.asarray(tau), np.asarray(coords, float)


def generate_b(case_dir: Path, config: dict, for_c: bool = False) -> tuple[np.ndarray, pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(config["seed"])
    roots, branches, tau, coords = base_cells_two_roots(rng)
    n = len(roots); gene_idx = {g: i for i, g in enumerate(ALL_GENES)}
    matrix = np.zeros((n, len(ALL_GENES)), dtype=np.float32)
    src_lat = np.where(roots == "S", 0.85, -0.45) + 0.18 * np.sin(4*np.pi*tau) + rng.normal(0, .10, n)
    src = poisson_program(rng, src_lat, len(GENES["source"]), base=2.25)
    matrix[:, [gene_idx[g] for g in GENES["source"]]] = src
    src_score = np.log1p(src).mean(axis=1)
    sidx, ridx = np.flatnonzero(roots == "S"), np.flatnonzero(roots == "R")
    exposure = exact_exposure(coords, sidx, src_score, ridx)
    x = zscore(exposure)
    scenario = config["scenario"]; strength = float(config["effect"])
    primary_sign = -1.0 if "inhibition" in scenario else 1.0
    primary_active = scenario not in {"contact_only", "environment_false_collision"}
    signature_active = scenario in {"promotion_collision", "inhibition_collision"}
    z = 0.88 * x + 0.45 * rng.normal(size=len(ridx))
    rec_lat = rng.normal(0, .16, n) + 0.12*np.sin(2*np.pi*tau)
    sig_lat = rng.normal(0, .18, n)
    env1 = rng.normal(size=n); env2 = rng.normal(size=n)
    if primary_active:
        rec_lat[ridx] += primary_sign * strength * x
    if signature_active:
        sig_lat[ridx] += max(0.35, strength) * x
    if scenario == "environment_false_collision":
        rec_lat[ridx] += 0.85 * z; sig_lat[ridx] += 0.90 * z
    env1[ridx] = z + 0.05*rng.normal(size=len(ridx)); env2[ridx] = 0.5*z + 0.4*rng.normal(size=len(ridx))
    matrix[:, [gene_idx[g] for g in GENES["receiver"]]] = poisson_program(rng, rec_lat, len(GENES["receiver"]), base=2.55)
    matrix[:, [gene_idx[g] for g in GENES["signature"]]] = poisson_program(rng, sig_lat, len(GENES["signature"]), base=2.35)
    matrix[:, [gene_idx[g] for g in GENES["environment1"]]] = poisson_program(rng, 0.72*zscore(env1), len(GENES["environment1"]), base=2.35)
    matrix[:, [gene_idx[g] for g in GENES["environment2"]]] = poisson_program(rng, 0.72*zscore(env2), len(GENES["environment2"]), base=2.35)
    for genes in GENES["negative"]:
        matrix[:, [gene_idx[g] for g in genes]] = poisson_program(rng, rng.normal(0, .24, n), len(genes), base=2.2)
    for key in ("background", "transition"):
        matrix[:, [gene_idx[g] for g in GENES[key]]] = poisson_program(rng, rng.normal(0, .24, n), len(GENES[key]), base=2.0)
    cells = [f"{config['case_id']}_C{i:04d}" for i in range(n)]
    obs = pd.DataFrame({"spatial_x":coords[:,0], "spatial_y":coords[:,1],
                        "cell.type":[f"{r}_{b}" for r,b in zip(roots,branches)]}, index=cells)
    if not for_c:
        write_phase_b_contract(case_dir, matrix, obs, roots, branches, tau)
        label = "none" if not primary_active else ("inhibition" if primary_sign < 0 else "promotion")
        pd.DataFrame([{"source_root":"S", "receiver_root":"R", "truth_label":label,
                       "truth_signature":signature_active, "affected_branch":"b1" if label != "none" else "none"},
                      {"source_root":"R", "receiver_root":"S", "truth_label":"none",
                       "truth_signature":False, "affected_branch":"none"}]).to_csv(case_dir/"TRUTH_RELATIONS.csv", index=False)
        event_mask=(branches[ridx]=="b1") & (exposure>=float(np.quantile(exposure[branches[ridx]=="b1"],0.50)))
        pd.DataFrame({"cell_id":np.asarray(cells)[ridx][event_mask],"source_root":"S","receiver_root":"R",
                      "affected_branch":"b1"}).to_csv(case_dir/"TRUTH_EVENT_CELLS.csv",index=False)
    return matrix, obs, roots, branches, tau


def topology_tables(case_dir: Path, config: dict, matrix: np.ndarray, obs: pd.DataFrame,
                    roots: np.ndarray, branches: np.ndarray, tau: np.ndarray) -> None:
    rng = np.random.default_rng(config["seed"] + 91)
    # Twelve metacells per root, twenty cells per metacell, preserving branch/tau order.
    mc = np.empty(len(obs), dtype=object); node_records=[]; meta_rows=[]
    node_id=0
    root_node_ids={}
    for root in ("S","R"):
        local=np.flatnonzero(roots==root); order=local[np.lexsort((tau[local], branches[local]))]
        chunks=np.array_split(order,12); root_node_ids[root]=[]
        for j,chunk in enumerate(chunks):
            name=f"{root}_N{j:02d}"; mc[chunk]=name; root_node_ids[root].append(node_id)
            br=str(pd.Series(branches[chunk]).mode().iloc[0]); pt=float(np.mean(tau[chunk]))
            node_records.append({"root_id":root,"node_id":node_id,"unit_id":name,"membership":1.0,
                                 "pseudotime":pt,"branch_id":br,"is_root":j==0})
            meta_rows.append((name,chunk,node_id,root,br,pt)); node_id+=1
    # Force receiver topology semantics: node 0 anchor, 1 candidate parent,
    # 2 event child and 3 wrong parent.  Preserve the cell-derived b1/b2 labels
    # so Phase-B localization and Phase-C branch support refer to the same units.
    rnodes=root_node_ids["R"]; nr=pd.DataFrame(node_records)
    for j,nid in enumerate(rnodes):
        nr.loc[nr.node_id.eq(nid),"pseudotime"] = [0.02,0.18,0.34,0.55,0.40,0.32,0.62,0.72,0.78,0.84,0.90,0.96][j]
        nr.loc[nr.node_id.eq(nid),"branch_id"] = "b1" if j < 6 else "b2"
    # Enhance transition program at true parent and event child, suppress at wrong parent.
    trcols=[ALL_GENES.index(g) for g in GENES["transition"]]
    reccols=[ALL_GENES.index(g) for g in GENES["receiver"]]
    for name,chunk,nid,root,br,pt in meta_rows:
        if nid in {rnodes[1],rnodes[2],rnodes[6]}:
            matrix[chunk[:,None],trcols] += rng.poisson(14,size=(len(chunk),len(trcols)))
        if nid==rnodes[3]: matrix[chunk[:,None],trcols] *= 0.15
        if nid==rnodes[2]: matrix[chunk[:,None],reccols] += rng.poisson(18,size=(len(chunk),len(reccols)))
    # Rewrite Phase B contract with metacell mapping and topology-aware assignments.
    write_phase_b_contract(case_dir,matrix,obs,roots,branches,tau,mc)
    phase_a=case_dir/"phase_a"; formal=case_dir/"formal_metacell"; truth_dir=case_dir/"event"/"truth"
    nr.to_csv(phase_a/"T0_STATE_NODE_ASSIGNMENTS.csv",index=False)
    truth_edges=[]; t0_rows=[]; candidates=[]
    scenario=config["scenario"]
    for root in ("S","R"):
        ids=root_node_ids[root]
        true_pairs=[(ids[0],ids[1]),(ids[1],ids[2]),(ids[1],ids[3]),(ids[2],ids[4]),
                    (ids[2],ids[5]),(ids[3],ids[6]),(ids[6],ids[7]),(ids[7],ids[8]),
                    (ids[4],ids[9]),(ids[9],ids[10]),(ids[10],ids[11])]
        t0_pairs=list(true_pairs)
        if root=="R" and scenario in {"recoverable_error","ambiguous_error","no_relation_error","ineligible_relation","no_legal_candidate"}:
            t0_pairs.remove((ids[1],ids[2])); t0_pairs.append((ids[3],ids[2]))
        for a,b in true_pairs: truth_edges.append({"root_id":root,"source":f"{root}_N{ids.index(a):02d}","target":f"{root}_N{ids.index(b):02d}"})
        for a,b in t0_pairs:
            t0_rows.append({"root_id":root,"source":a,"target":b,"source_name":nr.loc[nr.node_id.eq(a),"unit_id"].iloc[0],
                            "target_name":nr.loc[nr.node_id.eq(b),"unit_id"].iloc[0],"edge_cost":0.55,
                            "edge_graph_role":"frozen_t0","candidate_legal":True,"connector_only":False})
        all_pairs=set(tuple(sorted(p)) for p in true_pairs+t0_pairs)
        true_repair=tuple(sorted((ids[1],ids[2])))
        if root=="R" and scenario=="no_legal_candidate": all_pairs.discard(true_repair)
        elif root=="R": all_pairs.add(true_repair)
        # Add legal distractors, keeping the true edge expression/joint cost favorable but not deterministically perfect.
        for a,b in sorted(all_pairs | {tuple(sorted((ids[1],ids[6]))),tuple(sorted((ids[2],ids[6]))) }):
            is_true_parent = root=="R" and {a,b}=={ids[1],ids[2]}
            cost=(0.16 if is_true_parent else 0.52)+rng.normal(0,0.035)
            if scenario=="ambiguous_error" and is_true_parent: cost=0.48+rng.normal(0,.03)
            candidates.append({"root_id":root,"source":a,"target":b,"D_joint":float(max(cost,.02)),
                               "D_expression":float(max(cost+rng.normal(0,.025),.02)),"trajectory_edge_eligible":True})
    pd.DataFrame(t0_rows).to_csv(phase_a/"T0_FINE_TRAJECTORY_EDGES.csv",index=False)
    pd.DataFrame(candidates).to_csv(phase_a/"C1_MULTIRESOLUTION_CANDIDATE_EDGES.csv",index=False)
    pd.DataFrame(columns=["root_id","source","target"]).to_csv(phase_a/"ROOT_SPECIFIC_CONNECTOR_EDGES.csv",index=False)
    (phase_a/"RUN_STATUS.json").write_text(json.dumps({"version":"SYNTHETIC_FROZEN_T0_V1","complete":True},indent=2),encoding="utf-8")
    truth_dir.mkdir(parents=True,exist_ok=True)
    true_t1=pd.DataFrame(truth_edges); true_t1.to_csv(truth_dir/"TRUE_T1_EDGES.csv",index=False)
    # For causal, topology-changing scenarios the pre-event truth is the
    # controlled T0 structure; otherwise the biological truth is unchanged.
    if scenario in {"recoverable_error","ambiguous_error","no_legal_candidate"}:
        pre=[]
        for row in t0_rows:
            pre.append({"root_id":row["root_id"],"source":row["source_name"],"target":row["target_name"]})
        pd.DataFrame(pre).to_csv(truth_dir/"TRUE_T0_EDGES.csv",index=False)
    else:
        true_t1.to_csv(truth_dir/"TRUE_T0_EDGES.csv",index=False)
    causal=scenario not in {"no_relation_error"}
    event_type="promotion"
    if scenario=="ineligible_relation": event_type="inhibition" if config["replicate"]%2==0 else "collision_convergence"
    event=pd.DataFrame([{"event_id":f"EV_{config['case_id']}","event_type":event_type,"source_root":"S",
                         "receiver_root":"R","affected_branch":"b1","causal":causal,"effect_strength":0.55 if causal else 0.0,
                         "receiver_program_genes":";".join(GENES["receiver"]),"receiver_tau_start":0.0,"receiver_tau_end":1.0}])
    event.to_csv(truth_dir/"TRUE_EVENTS.csv",index=False)
    contacts=pd.DataFrame({"event_id":event.iloc[0].event_id,"receiver_cell_id":obs.index[roots=="R"],
                           "is_event_exposed":((branches[roots=="R"]=="b1") & (tau[roots=="R"]>0.35)).astype(bool)})
    contacts.to_csv(truth_dir/"TRUE_SPATIAL_CONTACTS.csv",index=False)
    states=[]; bcomp=[]
    for rec in node_records:
        for stage in ("T0","T1"):
            states.append({"stage":stage,"metacell_id":rec["unit_id"],"root_id":rec["root_id"],
                           "state_probability":1.0,"state_id":rec["unit_id"]})
            bcomp.append({"stage":stage,"metacell_id":rec["unit_id"],"root_id":rec["root_id"],
                          "branch_id":rec["branch_id"],"branch_probability":1.0})
    pd.DataFrame(states).to_csv(formal/"METACELL_STATE_COMPOSITION.csv",index=False)
    pd.DataFrame(bcomp).to_csv(formal/"METACELL_BRANCH_COMPOSITION.csv",index=False)
    # Aggregate cell counts for the original refinement operator.
    meta_X=[]; meta_obs=[]; meta_names=[]
    for name,chunk,nid,root,br,pt in meta_rows:
        meta_X.append(matrix[chunk].mean(axis=0)); meta_names.append(name)
        meta_obs.append({"spatial_x":float(obs.iloc[chunk].spatial_x.mean()),"spatial_y":float(obs.iloc[chunk].spatial_y.mean())})
    meta=ad.AnnData(X=sparse.csr_matrix(np.asarray(meta_X)),obs=pd.DataFrame(meta_obs,index=meta_names),
                    var=pd.DataFrame(index=pd.Index(ALL_GENES,name="gene")))
    up=case_dir/"generic_upstream_v1_exact_root"/config["case_id"]; up.mkdir(parents=True,exist_ok=True)
    meta.write_h5ad(up/"metacell_adata.h5ad")


def generate_c(case_dir: Path, config: dict) -> None:
    bscenario={"recoverable_error":"promotion_collision","ambiguous_error":"promotion_collision",
               "correct_tree":"promotion_collision","no_relation_error":"contact_only",
               "ineligible_relation":"inhibition_collision","no_legal_candidate":"promotion_collision"}[config["scenario"]]
    bconfig={**config,"scenario":bscenario,"effect":0.55}
    matrix,obs,roots,branches,tau=generate_b(case_dir,bconfig,for_c=True)
    topology_tables(case_dir,config,matrix,obs,roots,branches,tau)
    label="none" if config["scenario"]=="no_relation_error" else ("inhibition" if config["scenario"]=="ineligible_relation" and config["replicate"]%2==0 else "promotion")
    sig=bool(config["scenario"]=="ineligible_relation" and config["replicate"]%2==1)
    pd.DataFrame([{"source_root":"S","receiver_root":"R","truth_label":label,"truth_signature":sig,"affected_branch":"b1"},
                  {"source_root":"R","receiver_root":"S","truth_label":"none","truth_signature":False,"affected_branch":"none"}]).to_csv(case_dir/"TRUTH_RELATIONS.csv",index=False)


def manifest(experiment: str, split: str) -> list[dict]:
    rows=[]
    if experiment=="A":
        reps=1 if split=="pilot" else 10; base=926119000 if split=="pilot" else 926110000; i=0
        for env in ("clean","measured","noisy","omitted"):
            for level,effect in (("weak",.15),("medium",.35),("strong",.65)):
                for sign_config in (0,1):
                    for rep in range(reps):
                        cid=f"A_{env}_{level}_s{sign_config}_r{rep:02d}"
                        rows.append({"experiment":"A","split":split,"case_id":cid,"seed":base+i,"environment":env,
                                     "effect_level":level,"effect":effect,"sign_config":sign_config,"replicate":rep,
                                     "promotion_receiver":"R1" if sign_config==0 else "R2",
                                     "inhibition_receiver":"R2" if sign_config==0 else "R1"}); i+=1
    elif experiment=="B":
        reps=1 if split=="pilot" else 10; base=926129000 if split=="pilot" else 926120000; i=0
        scenarios=("promotion_collision","inhibition_collision","promotion_plain","inhibition_plain","contact_only","environment_false_collision")
        for scenario in scenarios:
            for level,effect in (("weak",.25),("medium",.50),("strong",.75)):
                for rep in range(reps):
                    cid=f"B_{scenario}_{level}_r{rep:02d}"
                    rows.append({"experiment":"B","split":split,"case_id":cid,"seed":base+i,"scenario":scenario,
                                 "effect_level":level,"effect":effect,"replicate":rep}); i+=1
    else:
        reps=2 if split=="pilot" else 30; base=926139000 if split=="pilot" else 926130000; i=0
        for scenario in ("recoverable_error","ambiguous_error","correct_tree","no_relation_error","ineligible_relation","no_legal_candidate"):
            for rep in range(reps):
                cid=f"C_{scenario}_r{rep:02d}"
                rows.append({"experiment":"C","split":split,"case_id":cid,"seed":base+i,"scenario":scenario,"replicate":rep}); i+=1
    for row in rows:
        row["generator_version"]=GENERATOR_VERSION
        row["config_hash"]=stable_hash({k:v for k,v in row.items() if k!="config_hash"})
    return rows


def main() -> None:
    parser=argparse.ArgumentParser(); parser.add_argument("--experiment",choices=list("ABC"),required=True)
    parser.add_argument("--split",choices=["pilot","formal"],required=True); parser.add_argument("--force",action="store_true")
    args=parser.parse_args(); out=DATA_ROOT/args.experiment/args.split; out.mkdir(parents=True,exist_ok=True)
    rows=manifest(args.experiment,args.split); pd.DataFrame(rows).to_csv(out/"seed_manifest.csv",index=False)
    for cfg in rows:
        case=out/cfg["case_id"]; status=case/"GENERATION_STATUS.json"
        if status.exists() and not args.force:
            old=json.loads(status.read_text(encoding="utf-8"))
            if old.get("config_hash")==cfg["config_hash"] and old.get("complete"): continue
            raise RuntimeError(f"Existing case hash mismatch: {case}")
        case.mkdir(parents=True,exist_ok=True)
        (case/"CASE_CONFIG.json").write_text(json.dumps(cfg,ensure_ascii=False,indent=2),encoding="utf-8")
        if args.experiment=="A": generate_a(case,cfg)
        elif args.experiment=="B": generate_b(case,cfg)
        else: generate_c(case,cfg)
        status.write_text(json.dumps({"generator":GENERATOR_VERSION,"config_hash":cfg["config_hash"],"complete":True},indent=2),encoding="utf-8")
        print(case.name,flush=True)
    print(json.dumps({"experiment":args.experiment,"split":args.split,"n_cases":len(rows),"generator":GENERATOR_VERSION},indent=2))


if __name__=="__main__": main()
