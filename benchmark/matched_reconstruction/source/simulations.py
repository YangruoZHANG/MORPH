"""Locked synthetic inputs and separately stored evaluator truth."""
import importlib.util
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import networkx as nx
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
REPO = OUT.parents[1]
FINAL = REPO / "SUBMISSION_FINAL"
LEGACY = FINAL / "benchmark/Figure5_supplied_root_1000/simulate/make_multiorigin_spatial.py"
B_SETTINGS = {"share_two": (2, "two"), "share_three": (3, "three"),
              "spatial_overlap_only": (2, "spatial"), "expression_similarity_only": (2, "expression")}


def legacy():
    spec = importlib.util.spec_from_file_location("registered_simulator", LEGACY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def locked_roster():
    rows = []
    for j, (regime, cfg) in enumerate(legacy().grid_conditions()):
        for r in range(20):
            seed = 810230000 + 20*j + r
            rows.append(("A", f"A_{regime}_{r:02d}", regime, r, seed, cfg["K"],
                         json.dumps({**cfg, "cells_per_edge":35},sort_keys=True)))
    for j, (regime, (k,mode)) in enumerate(B_SETTINGS.items()):
        for r in range(20):
            seed = 810231000 + 20*j + r
            rows.append(("B", f"B_{regime}_{r:02d}", regime, r, seed, k,
                         json.dumps({"K":k,"mode":mode,"genes":300,"mean_library":400,
                                     "prefix":12,"private":14,"shared":16,"pair_prefix":8,"tail":12},sort_keys=True)))
    return pd.DataFrame(rows,columns=["experiment","case","regime","rep","seed","K","parameters"])


def observed_digest(counts,xy):
    h=hashlib.sha256()
    x=np.asarray(counts,dtype="<i4")
    y=np.asarray(xy,dtype="<f8")
    h.update(np.asarray(x.shape,dtype="<i8").tobytes())
    h.update(x.tobytes())
    h.update(y.tobytes())
    return h.hexdigest()


def generate_a(cfg):
    params=json.loads(cfg.parameters)
    a=legacy().simulate(cfg.case, seed=int(cfg.seed),condition=cfg.regime,**params)
    ids={name:i for i,name in enumerate(a.obs_names.astype(str))}
    pct=a.uns["milestone_percentages"]
    roots=[]
    for name in a.uns["roots"]:
        x=pct.loc[pct.milestone_id.eq(name)].sort_values(["percentage","cell_id"],ascending=[False,True])
        roots.append(ids[str(x.cell_id.iloc[0])])
    g=nx.from_pandas_edgelist(a.uns["milestone_network"],source="from",target="to",
                              edge_attr="length",create_using=nx.DiGraph())
    k=len(roots)
    time=np.full((a.n_obs,k),np.nan)
    branch=np.full((a.n_obs,k),"",dtype="<U32")
    owner=a.obs.origin.astype(int).to_numpy()
    time[np.arange(a.n_obs),owner]=a.uns["timecourse"]
    branch[np.arange(a.n_obs),owner]=a.obs.branch.astype(str)
    graphs=[g.subgraph({s}|nx.descendants(g,s)).copy() for s in a.uns["roots"]]
    milestones={node:r for r,graph in enumerate(graphs) for node in graph}
    return (np.asarray(a.X,dtype=np.int32), np.asarray(a.obsm["spatial"]), np.array(roots),time,branch,graphs,
            [(ids[c],milestones[m],m,float(p)) for c,m,p in pct.itertuples(index=False,name=None)])


def generate_b(cfg):
    rng=np.random.default_rng(int(cfg.seed))
    k,mode=B_SETTINGS[cfg.regime]
    xy=[]; latent=[]; graphs=[]; labels=[]
    angles=np.arange(k)*2*np.pi/k
    start=np.column_stack([np.cos(angles),np.sin(angles)])*11
    spatial_overlap=mode=="spatial"
    expression_overlap=mode=="expression"
    dip=rng.normal(0,1,(k,12))
    center=rng.normal(0,1,12)
    program=rng.normal(0,.65,12)
    expr_centers=dip*(.10 if expression_overlap else 1.85)

    def chain(n,z0,z1,xy0,xy1):
        ids=[]
        for j in range(n):
            t=j/max(n-1,1)
            ids.append(len(xy))
            xy.append(xy0*(1-t)+xy1*t+rng.normal(0,.30,2))
            latent.append(z0*(1-t)+z1*t+rng.normal(0,.15,12))
        return ids

    shared=None
    pair=None
    if mode in ("two","three"):
        shared=chain(16,center,center+program,np.array([-1.,0.]),np.array([1.,3.]))
    if mode=="three":
        pair=chain(8,center-program*.60,center,np.array([-3.,-2.]),np.array([-1.,0.]))
    roots=[]
    for r in range(k):
        g=nx.DiGraph()
        o=np.zeros(2) if spatial_overlap else start[r]
        endpoint=np.array([-1.,0.]) if shared is not None else o+np.array([2.,3.])
        zroot=center+expr_centers[r]
        zjoin=center if shared is not None else zroot+.75*program
        prefix=chain(12,zroot,zjoin,o,endpoint)
        roots.append(prefix[0])
        private=chain(14,zjoin,zroot+program+.55*dip[r],endpoint,o+np.array([-2.,6.]))
        start_tail=(center+program) if shared is not None else zjoin
        end_tail=(zroot+2*program) if not expression_overlap else (center+expr_centers[r]+2*program)
        tail=chain(12,start_tail,end_tail,np.array([1.,3.]) if shared else endpoint,o+np.array([4.,8.]))
        mid=(pair if pair is not None and r<2 else [])+(shared or [])
        paths=[(prefix,"trunk"),([prefix[-1],*private],"private"),
               ([prefix[-1],*mid,*tail],"arm")]
        lab={}
        for path,label in paths:
            g.add_edges_from(zip(path[:-1],path[1:]),length=1.0)
            for q in path:
                lab.setdefault(q,label)
        assert nx.is_arborescence(g)
        graphs.append(g)
        labels.append(lab)
    z=np.vstack(latent)
    loads=rng.normal(0,.65,(12,300))
    raw=np.logaddexp(0,z@loads)+.10
    count=rng.poisson(400*raw/raw.sum(1,keepdims=True)).astype(np.int32)
    time=np.full((len(xy),k),np.nan)
    branch=np.full((len(xy),k),"",dtype="<U16")
    for r,g in enumerate(graphs):
        lens=nx.single_source_shortest_path_length(g,roots[r])
        for q,step in lens.items():
            time[q,r]=step
            branch[q,r]=labels[r][q]
    return count,np.asarray(xy),np.array(roots),time,branch,graphs,[]


def write_case(cfg, folder):
    x,xy,roots,time,branch,graphs,pct=(generate_a(cfg) if cfg.experiment=="A" else generate_b(cfg))
    folder.mkdir(parents=True,exist_ok=True)
    assert x.dtype.kind in "iu" and x.min()>=0
    membership=np.isfinite(time)
    assert len(x)==len(xy)==len(membership) and membership.any(1).all()
    assert len(set(roots))==len(roots)==int(cfg.K)
    if cfg.experiment=="A" or "only" in cfg.regime:
        assert (membership.sum(1)==1).all()
    for r,g in enumerate(graphs):
        assert nx.is_arborescence(g)
        if cfg.experiment=="B":
            assert time[roots[r],r]==0 and len(g)==membership[:,r].sum()
            assert all(time[u,r]<time[v,r] for u,v in g.edges)
    np.savez_compressed(folder/"observed.npz",X=x,xy=xy)
    np.savez_compressed(folder/"truth_membership.npz",time=time,branch=branch,Y=membership)
    (folder/"supplied_roots.json").write_text(json.dumps(roots.tolist()),encoding="utf-8")
    (folder/"truth_topology.json").write_text(json.dumps(
        [[(u,v,d["length"]) for u,v,d in g.edges(data=True)] for g in graphs]),encoding="utf-8")
    if pct:
        pd.DataFrame(pct,columns=["cell","root","milestone","probability"]).to_csv(folder/"truth_milestone_membership.csv",index=False)
    return {"observed_hash":observed_digest(x,xy),"n_obs":len(x),"n_variables":x.shape[1],
            "truth_shared":int((membership.sum(1)>=2).sum())}


def lock():
    path=OUT/"02_SIMULATION_MANIFEST.csv"
    roster=locked_roster()
    assert roster.seed.is_unique and len(roster)==320
    files=[OUT/"00_PROTOCOL_FROZEN.md",OUT/"simulations.py",LEGACY]
    hashes={str(x.relative_to(REPO)).replace("\\","/"):sha(x) for x in files}
    if path.exists():
        pd.testing.assert_frame_equal(pd.read_csv(path),roster)
    else:
        roster.to_csv(path,index=False,mode="x")
    hashes[str(path.relative_to(REPO)).replace("\\","/")]=sha(path)
    stamp=OUT/"PROTOCOL_LOCK.json"
    if stamp.exists():
        assert json.loads(stamp.read_text(encoding="utf-8"))==hashes
    else:
        with stamp.open("x",encoding="utf-8") as stream:
            json.dump(hashes,stream,indent=2)
    return roster


if __name__=="__main__":
    print(lock().groupby(["experiment","regime"]).size())
