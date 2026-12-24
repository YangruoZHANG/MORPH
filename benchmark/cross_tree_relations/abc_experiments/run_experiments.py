#!/usr/bin/env python3
"""Resumable wrappers around the frozen MORPH Phase B/C/D algorithms."""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd


HERE=Path(__file__).resolve().parent; ROOT=HERE.parent
DATA=HERE/"data"; RESULTS=HERE/"results"
PHASE_B=ROOT/"CMI_E_reproducible"/"code"
PHASE_SOURCE=ROOT/"phase_source"
ENV={**os.environ,"OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1",
     "NUMEXPR_NUM_THREADS":"1","LOKY_MAX_CPU_COUNT":"1","PYTHONHASHSEED":"0"}


def sha256(path: Path) -> str:
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1<<20),b""): h.update(chunk)
    return h.hexdigest()


def execute(cmd:list[str], log:Path, cwd:Path|None=None) -> None:
    log.parent.mkdir(parents=True,exist_ok=True)
    started=time.time()
    with log.open("a",encoding="utf-8") as fh:
        fh.write("\nCOMMAND: "+subprocess.list2cmdline(cmd)+"\n")
        fh.flush()
        proc=subprocess.run(cmd,cwd=cwd,env=ENV,stdout=fh,stderr=subprocess.STDOUT,text=True)
        fh.write(f"\nEXIT_CODE={proc.returncode} ELAPSED_SECONDS={time.time()-started:.3f}\n")
    if proc.returncode: raise subprocess.CalledProcessError(proc.returncode,cmd)


def complete(path:Path, expected_hash:str) -> bool:
    status=path/"WRAPPER_STATUS.json"
    if not status.exists(): return False
    try: payload=json.loads(status.read_text(encoding="utf-8"))
    except Exception: return False
    return bool(payload.get("complete") and payload.get("config_hash")==expected_hash)


def phase_b_case(case:Path, out:Path, cfg:dict, arm:str, permutations:int) -> None:
    token=hashlib.sha256(json.dumps({"case":cfg["config_hash"],"arm":arm,"permutations":permutations,
                                    "source":sha256(PHASE_B/"run_phase_b_multichannel_detector_v6.py")},sort_keys=True).encode()).hexdigest()
    if complete(out,token): return
    if out.exists() and any(out.iterdir()):
        # Never overwrite partial/failed evidence; retry into a timestamped sibling.
        failed=out.with_name(out.name+f"_retry_{int(time.time())}"); out.rename(failed)
    out.mkdir(parents=True,exist_ok=True)
    seed=str(cfg["seed"]); catalog=case/"PROGRAM_CATALOG.csv"; phase_a=case/"phase_a"
    for label,support in (("scale065","0.65"),("scale080","0.80")):
        cmd=[sys.executable,str(PHASE_B/"run_phase_b_multichannel_detector_v6.py"),
             "--run-dir",str(case),"--phase-a-dir",str(phase_a),"--program-catalog",str(catalog),
             "--dataset",cfg["case_id"],"--output",str(out/label),"--seed",seed,"--permutations",str(permutations),
             "--primary-significance","conjunctive","--collision-environment-trust-min","0.30",
             "--competition-scope","event-local","--primary-contact-support",support,"--q-cutoff","0.15",
             "--effect-cutoff","0.10","--raw-effect-cutoff","0.15","--minimum-oof-gain","-0.10"]
        if arm=="no_env": cmd.append("--disable-environment-programs")
        execute(cmd,out/"logs"/f"{label}.log")
    execute([sys.executable,str(PHASE_B/"run_phase_b_multiscale_consensus_v1.py"),
             "--scale065-dir",str(out/"scale065"),"--scale080-dir",str(out/"scale080"),
             "--output",str(out/"consensus")],out/"logs"/"consensus.log")
    (out/"WRAPPER_STATUS.json").write_text(json.dumps({"complete":True,"config_hash":token,"arm":arm,
        "permutations":permutations,"finished_epoch":time.time()},indent=2),encoding="utf-8")


def local_cost_only(case:Path,out:Path) -> None:
    out.mkdir(parents=True,exist_ok=True); phase=case/"phase_a"
    edges=pd.read_csv(phase/"T0_FINE_TRAJECTORY_EDGES.csv"); nodes=pd.read_csv(phase/"T0_STATE_NODE_ASSIGNMENTS.csv")
    cand=pd.read_csv(phase/"C1_MULTIRESOLUTION_CANDIDATE_EDGES.csv")
    audits=[]; result=edges.copy()
    for root,part in edges.groupby("root_id"):
        if str(root)!="R":
            continue
        n=nodes[nodes.root_id.astype(str).eq(str(root))]; anchor=int(n[n.is_root.astype(bool)].iloc[0].node_id)
        graph=nx.Graph(part[["source","target"]].astype(int).itertuples(index=False,name=None))
        paths=nx.single_source_shortest_path(graph,anchor); parent={v:p[-2] for v,p in paths.items() if len(p)>1}
        tau=dict(zip(n.node_id.astype(int),n.pseudotime.astype(float)))
        local=cand[cand.root_id.astype(str).eq(str(root)) & cand.trajectory_edge_eligible.astype(bool)]
        costs={tuple(sorted((int(r.source),int(r.target)))):float(r.D_joint) for r in local.itertuples()}
        trials=[]
        for child,old in parent.items():
            old_cost=costs.get(tuple(sorted((child,old))),1.0)
            without=graph.copy(); without.remove_edge(old,child); subtree=nx.node_connected_component(without,child)
            for new in graph.nodes:
                key=tuple(sorted((child,new)))
                if new==old or new in subtree or key not in costs or tau.get(new,1)>=tau.get(child,0): continue
                if costs[key]+0.05<old_cost: trials.append((costs[key],child,old,new))
        if trials:
            cost,child,old,new=min(trials)
            trial=graph.copy(); trial.remove_edge(old,child); trial.add_edge(new,child)
            if nx.is_tree(trial):
                mask=result.root_id.astype(str).eq(str(root)) & (((result.source==old)&(result.target==child))|((result.source==child)&(result.target==old)))
                template=result[result.root_id.astype(str).eq(str(root))].iloc[0].copy(); result=result.loc[~mask].copy()
                names=dict(zip(n.node_id.astype(int),n.unit_id.astype(str)))
                template.update({"source":new,"target":child,"source_name":names[new],"target_name":names[child],
                                 "edge_cost":cost,"edge_graph_role":"local_cost_only","candidate_legal":True,"connector_only":False})
                result=pd.concat([result,pd.DataFrame([template])],ignore_index=True)
                audits.append({"root_id":root,"accepted":True,"child":child,"old_parent":old,"new_parent":new,"new_cost":cost})
    result.to_csv(out/"LOCAL_COST_ONLY_EDGES.csv",index=False)
    pd.DataFrame(audits,columns=["root_id","accepted","child","old_parent","new_parent","new_cost"]).to_csv(
        out/"LOCAL_COST_ONLY_AUDIT.csv",index=False)


def c_refinement(case:Path,out:Path,cfg:dict,permutations:int) -> None:
    token=hashlib.sha256(json.dumps({"case":cfg["config_hash"],"permutations":permutations,
        "phase_d":sha256(PHASE_SOURCE/"run_phase_d_inferred_refinement_v3.py"),
        "phase_c":sha256(PHASE_SOURCE/"run_phase_c_oracle_refinement_v6.py")},sort_keys=True).encode()).hexdigest()
    if complete(out,token): return
    if out.exists() and any(out.iterdir()):
        out.rename(out.with_name(out.name+f"_retry_{int(time.time())}"))
    out.mkdir(parents=True,exist_ok=True)
    phase_b_case(case,out/"phase_b_full",cfg,"full",permutations)
    execute([sys.executable,str(PHASE_SOURCE/"run_phase_d_inferred_refinement_v3.py"),"--run-dir",str(case),
             "--dataset",cfg["case_id"],"--phase-a-dir",str(case/"phase_a"),
             "--relation-dir",str(out/"phase_b_full"/"consensus"),"--program-catalog",str(case/"PROGRAM_CATALOG.csv"),
             "--output",str(out/"full_refinement")],out/"logs"/"phase_d_full.log",cwd=PHASE_SOURCE)
    execute([sys.executable,str(PHASE_SOURCE/"run_phase_c_oracle_refinement_v6.py"),"--run-dir",str(case),
             "--dataset",cfg["case_id"],"--phase-a-dir",str(case/"phase_a"),"--output",str(out/"oracle_refinement")],
            out/"logs"/"phase_c_oracle.log",cwd=PHASE_SOURCE)
    local_cost_only(case,out/"local_cost_only")
    (out/"WRAPPER_STATUS.json").write_text(json.dumps({"complete":True,"config_hash":token,
        "permutations":permutations,"finished_epoch":time.time()},indent=2),encoding="utf-8")


def worker(args:tuple[str,str,str,int]) -> dict:
    experiment,split,case_id,permutations=args; case=DATA/experiment/split/case_id; cfg=json.loads((case/"CASE_CONFIG.json").read_text(encoding="utf-8"))
    out=RESULTS/experiment/split/case_id; started=time.time()
    try:
        if experiment=="A":
            for arm in ("full","no_env"): phase_b_case(case,out/arm,cfg,arm,permutations)
        elif experiment=="B":
            for arm in ("full","no_env"): phase_b_case(case,out/arm,cfg,arm,permutations)
        else: c_refinement(case,out,cfg,permutations)
        status={"case_id":case_id,"complete":True,"elapsed_seconds":time.time()-started}
    except Exception as exc:
        out.mkdir(parents=True,exist_ok=True)
        status={"case_id":case_id,"complete":False,"elapsed_seconds":time.time()-started,
                "error_type":type(exc).__name__,"error":str(exc),"traceback":traceback.format_exc()}
    (out/"CASE_RUN_STATUS.json").write_text(json.dumps(status,ensure_ascii=False,indent=2),encoding="utf-8")
    return status


def main()->None:
    p=argparse.ArgumentParser(); p.add_argument("--experiment",choices=list("ABC"),required=True); p.add_argument("--split",choices=["pilot","formal"],required=True)
    p.add_argument("--workers",type=int,default=max(1,min(4,(os.cpu_count() or 2)//2))); p.add_argument("--permutations",type=int)
    args=p.parse_args(); permutations=args.permutations or (39 if args.split=="pilot" else 399)
    manifest=pd.read_csv(DATA/args.experiment/args.split/"seed_manifest.csv"); tasks=[(args.experiment,args.split,str(x),permutations) for x in manifest.case_id]
    run_dir=RESULTS/args.experiment/args.split; run_dir.mkdir(parents=True,exist_ok=True)
    results=[]
    with cf.ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures={pool.submit(worker,t):t[2] for t in tasks}
        for future in cf.as_completed(futures):
            status=future.result(); results.append(status); print(json.dumps(status,ensure_ascii=False),flush=True)
    pd.DataFrame(results).sort_values("case_id").to_csv(run_dir/"batch_status.csv",index=False)
    failures=sum(not bool(x["complete"]) for x in results)
    (run_dir/"BATCH_STATUS.json").write_text(json.dumps({"experiment":args.experiment,"split":args.split,
        "permutations":permutations,"n_cases":len(results),"n_failures":failures,"complete":failures==0},indent=2),encoding="utf-8")
    if failures: raise SystemExit(2)


if __name__=="__main__": main()
