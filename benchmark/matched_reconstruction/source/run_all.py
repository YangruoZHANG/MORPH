"""Generate independent cases, fit blind observation adapters, then score."""
import os
for var in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[var]="1"
os.environ["NUMBA_DISABLE_JIT"]="1"
os.environ["MPLBACKEND"]="Agg"

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
from itertools import repeat
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import traceback
import time

import anndata as ad
import networkx as nx
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import linear_sum_assignment
from scipy.sparse.csgraph import dijkstra, connected_components, minimum_spanning_tree
from scipy.stats import spearmanr
from sklearn.metrics import adjusted_rand_score

from simulations import OUT, lock, write_case, sha
RUNS = OUT.parent / "run_outputs"

FROZEN = OUT / "frozen_v70"
AMCP = OUT / "amcp_reference"
for folder in (FROZEN/"experimental", FROZEN/"validation", FROZEN/"experimental/final_tree_method_development", AMCP):
    sys.path.insert(0, str(folder))
from regional_source_ensemble_units_v63_20261025 import make_units, geometry
from count_spatial_agreement_kernel_v70_20261025 import agreement_graph
from cell_resolved_multipath_v14_20261023 import constructors
from branch_program_estimator_v9 import stable_hvg_kmeans
import run_phase_a_case_v1_1 as archive

METHODS=["MORPH","Root-MSF","CellRank-on-DPT","PAGA+DPT","Palantir","stLearn"]
LEGACY_COST="MORPH-legacy-bounded-spatial"
ADAPTER_SEED=202610440


def observations(x,xy,roots,exp):
    n=len(x)
    obs=pd.DataFrame(dict(identity="Unknown",published_cell_type="Unknown",spatial_x=xy[:,0],spatial_y=xy[:,1],
                          cell_name=[f"cell{i}" for i in range(n)],raw_row=np.arange(n),original_model_node_id=np.arange(n)))
    if exp=="A":
        source=pd.DataFrame(dict(count_view="WholeCell",root_id=[f"R{r}" for r in range(len(roots))],core_node_id=roots))
        units,member,agg,mean,_=make_units(obs,source,"ensemble",maximum=9)
        unit_of=member.set_index("core_cell_id").loc[np.arange(n),"unit_node_id"].to_numpy(int)
    else:
        units=obs.copy().assign(node_id=np.arange(n),unit_id=[f"S{i:05d}" for i in range(n)],n_raw_cells=1)
        agg=mean=sparse.eye(n,format="csr")
        unit_of=np.arange(n)
    g,pc=geometry(sparse.csr_matrix(x),obs,units,mean,np.arange(x.shape[1]))
    return units,unit_of,unit_of[np.asarray(roots,int)],(agg@x),pc,g,agreement_graph(g,units)


def support(graph,roots):
    """Same native support calculation as the exact-source 60-case adapter."""
    dist=np.array([dijkstra(graph,directed=False,indices=int(s)) for s in roots])
    near=dist.min(0)
    valid=np.isfinite(near)
    pos=near[valid&(near>0)]
    scale=np.median(pos) if pos.size else 1
    w=np.zeros_like(dist)
    w[:,valid]=np.exp(-(dist[:,valid]-near[valid])/max(scale,1e-8))
    prob=w/np.maximum(w.sum(0),1e-12)
    items=[]
    for r,root in enumerate(roots):
        selected=np.union1d(np.flatnonzero((prob[r]>=.2)&np.isfinite(dist[r])),[root])
        _,components=connected_components(graph[selected][:,selected],directed=False)
        ix=np.searchsorted(selected,root)
        items.append(dict(nodes=selected[components==components[ix]],seeds=np.asarray([root],int)))
    return items,prob.T


def construct(g,item,msf=False):
    ids=item["nodes"]
    root=int(item["seeds"][0])
    if msf:
        mst=minimum_spanning_tree(g[ids][:,ids])
        tau,parents=dijkstra(mst.maximum(mst.T),directed=False,indices=np.searchsorted(ids,root),return_predecessors=True)
    else:
        f=constructors(g,item)
        tau,parents=f["tau"],f["parent_local"]
    free=np.flatnonzero(parents>=0)
    edges=[(int(ids[parents[j]]),int(ids[j])) for j in free]
    tree=nx.Graph()
    tree.add_nodes_from(ids.tolist());tree.add_edges_from(edges)
    return dict(ids=ids,tau=tau,edges=edges,topo_labels=archive.P.topology_branch_labels(tree,root))


def component(mat,iroot):
    _,labels=connected_components(mat,directed=False)
    return np.flatnonzero(labels==labels[iroot])


def native(counts,pc,xy,ids,root,log):
    import scanpy as sc
    import palantir as pl
    n=len(ids)
    a=ad.AnnData(X=sparse.csr_matrix(counts[ids]), obs=pd.DataFrame(index=ids.astype(str)))
    a.obsm["X_pca"]=pc[ids]
    a.obsm["spatial"]=xy[ids]
    iroot=int(np.searchsorted(ids,root))
    results={}
    try:
        if n<17:
            raise ValueError("Support is smaller than the archived 15-component DPT adapter allows")
        dpt=a.copy()
        sc.pp.neighbors(dpt,n_neighbors=min(30,n-1),n_pcs=15,method="gauss",transformer="sklearn",random_state=ADAPTER_SEED)
        sub=component(dpt.obsp["connectivities"],iroot)
        dpt=dpt[sub].copy()
        if len(sub)<17:
            raise ValueError("Native DPT root component cannot support 15 diffusion components")
        dpt.uns["iroot"]=int(np.searchsorted(sub,iroot))
        sc.tl.diffmap(dpt,n_comps=15,random_state=ADAPTER_SEED)
        sc.tl.dpt(dpt,n_dcs=10)
        for method in METHODS[2:4]:
            results[method]=dict(ids=ids[sub],tau=dpt.obs.dpt_pseudotime.to_numpy(float),edges=None,labels=None)
            log(method,"ranking","COMPLETE","")
    except Exception:
        dpt=None
        for method in METHODS[2:4]:
            log(method,"ranking","FAILED",traceback.format_exc())
    if dpt is not None:
        try:
            from cellrank.kernels import PseudotimeKernel, ConnectivityKernel
            from cellrank.estimators import GPCCA
            pk=PseudotimeKernel(dpt,time_key="dpt_pseudotime").compute_transition_matrix(
                threshold_scheme="soft",nu=.5,n_jobs=1,show_progress_bar=False)
            ck=ConnectivityKernel(dpt).compute_transition_matrix()
            est=GPCCA(.8*pk+.2*ck)
            est.compute_schur(n_components=12,method="brandts")
            est.compute_macrostates(n_states=None,n_cells=20)
            est.predict_terminal_states(method="stability",stability_threshold=.96,n_cells=20,allow_overlap=False)
            if est.terminal_states.cat.categories.size:
                memberships=est.terminal_states_memberships
                mat=np.asarray(memberships)
                results[METHODS[2]]["labels"]=dict(zip(ids[sub],mat.argmax(1).astype(str)))
            log(METHODS[2],"native_layer","COMPLETE",f"{est.terminal_states.cat.categories.size} terminal states")
        except Exception:
            log(METHODS[2],"native_layer","FAILED",traceback.format_exc())
        try:
            sc.tl.leiden(dpt,resolution=.7,key_added="native_leiden",random_state=ADAPTER_SEED,
                         flavor="leidenalg",directed=True,n_iterations=-1)
            groups=dpt.obs.native_leiden
            if groups.cat.categories.size>1:
                sc.tl.paga(dpt,groups="native_leiden")
            results[METHODS[3]]["labels"]=dict(zip(ids[sub],groups.astype(str)))
            log(METHODS[3],"native_layer","COMPLETE",f"{groups.cat.categories.size} clusters")
        except Exception:
            log(METHODS[3],"native_layer","FAILED",traceback.format_exc())
    try:
        if n<12:
            raise ValueError("Support is smaller than 10-component Palantir can use")
        dm_input=pd.DataFrame(pc[ids],index=a.obs_names)
        kernel=pl.utils.compute_kernel(dm_input,knn=min(30,n-1),alpha=0,backend="scanpy")
        sub=component(kernel,iroot)
        if len(sub)<12:
            raise ValueError("Native Palantir root component cannot support 10 diffusion components")
        km=pl.utils.diffusion_maps_from_kernel(kernel[sub][:,sub],n_components=10,seed=ADAPTER_SEED)
        km["EigenVectors"].index=a.obs_names[sub]
        dm=pl.utils.determine_multiscale_space(km)
        f=pl.core.run_palantir(dm,early_cell=str(root),num_waypoints=min(500,len(sub)),
                              knn=min(30,len(sub)-1),n_jobs=1,seed=ADAPTER_SEED,use_early_cell_as_start=True)
        p=f.pseudotime.reindex(a.obs_names[sub])
        labels=dict(zip(ids[sub],f.branch_probs.reindex(p.index).idxmax(axis=1))) if f.branch_probs.shape[1] else None
        results["Palantir"]=dict(ids=ids[sub],tau=p.to_numpy(),edges=None,labels=labels)
        log("Palantir","ranking","COMPLETE",f"{f.branch_probs.shape[1]} terminal states")
    except Exception:
        log("Palantir","ranking","FAILED",traceback.format_exc())
    try:
        from frozen_v70.validation.run_paper_p3_native_single_start_benchmark import _stlearn
        if n<6:
            raise ValueError("Support too small for archived stLearn wrapper")
        st=_stlearn(a,str(root))
        st_ids=st.cell_ids.astype(int)
        results["stLearn"]=dict(ids=st_ids,tau=st.pseudotime,edges=None,labels=dict(zip(st_ids,st.branch)))
        log("stLearn","ranking","COMPLETE","archived native spatial wrapper")
    except Exception:
        log("stLearn","ranking","FAILED",traceback.format_exc())
    return results


def blind_reference(x,xy,case,folder):
    from amcp_reference import sequential_causal_potential_msf as ref
    a=ad.AnnData(X=sparse.csr_matrix(np.log1p(x)),obs=pd.DataFrame(index=pd.Index([f"O{i:05d}" for i in range(len(x))])))
    a.var_names=[f"g{i}" for i in range(x.shape[1])]
    a.obsm["spatial"]=xy
    path=folder/"amcp_observed_only.h5ad"
    a.write_h5ad(path,compression="gzip")
    cfg=dict(name=case,h5ad=path,cluster_threshold=1.5,time_columns=())
    d,_=ref.load_cluster_data(cfg)
    assert d.time_prior is None
    consensus,_,_,reliability,_=ref.consensus_source_potential(d)
    parts=ref.candidate_scores(d,consensus)
    pool,_,stable=ref.detect_multiscale_source_basins(d,parts,consensus)
    parts["basin_stability_score"]=stable
    roots,_,_=ref.adaptive_root_number_search(d,pool,parts,reliability,seed=7100)
    centers=np.array([d.centroids[int(v[1:])] for v in roots])
    nearest=np.argmin(np.linalg.norm(centers[:,None,:]-xy[None,:,:],axis=2),axis=1) if len(roots) else []
    unique=list(dict.fromkeys(map(int,nearest)))
    return np.array(unique,int),len(roots),ref.ALGORITHM_VERSION


def project(truth,unit_of,n,folder):
    t=truth["time"];b=truth["branch"]
    time=np.full((n,t.shape[1]),np.nan)
    branch=np.full(time.shape,"",dtype="<U32")
    for raw in pd.Series(np.arange(len(unit_of))).groupby(unit_of):
        u, ii=raw
        ii=ii.to_numpy()
        for r in range(t.shape[1]):
            good=ii[np.isfinite(t[ii,r])]
            if good.size:
                time[u,r]=t[good,r].mean()
                labels=Counter(b[good,r])
                branch[u,r]=min(labels,key=lambda s:(-labels[s],s))
    support=defaultdict(dict)
    fn=folder/"truth_milestone_membership.csv"
    if fn.exists():
        p=pd.read_csv(fn)
        p["unit"]=unit_of[p.cell]
        sizes=np.bincount(unit_of,minlength=n)
        for (u,r,s),v in p.groupby(["unit","root","milestone"]).probability.sum().items():
            value=v/sizes[u]
            if value>=.2:
                support[u,r][s]=float(value)
    return time,branch,support


def rho(pred,true):
    if len(pred)<3 or np.ptp(pred)==0 or np.ptp(true)==0:
        return np.nan
    return float(spearmanr(pred,true).statistic)


def topology(pred,g,r,root,support,truth_time,exp):
    edges=pred.get("edges")
    if edges is None:
        return dict(topology_status="NOT_APPLICABLE_NATIVE_UNITS")
    is_valid=lambda u:np.isfinite(truth_time[u,r])
    invalid=0;cross=0;short=[];projected=set()
    actual=set(g.edges)
    if exp=="A":
        pair=archive.P.pair
        actual={pair(u,v) for u,v in actual}
        undirected=g.to_undirected()
        distances=dict(nx.all_pairs_shortest_path_length(undirected))
        for u,v in edges:
            aa,bb=support.get((u,r),{}),support.get((v,r),{})
            cross+=not (is_valid(u) and is_valid(v))
            options=sorted(((-wp*wq,p,q) for p,wp in aa.items() for q,wq in bb.items() if p!=q))
            projected.update(pair(p,q) for _,p,q in options)
            if options:
                _,p,q=options[0]
                short.append(distances[p][q]>1)
            invalid+=not any(p==q or distances[p][q]==1 for p in aa for q in bb)
    else:
        projected=set(edges)
        distances=dict(nx.all_pairs_shortest_path_length(g.to_undirected()))
        for u,v in edges:
            both=u in g and v in g
            cross+=not both
            if both:
                short.append(distances[u][v]>1)
            invalid+=(u,v) not in actual
    p,rec,f=archive.P.prf(actual,projected)
    dig=nx.DiGraph();dig.add_nodes_from(pred["ids"]);dig.add_edges_from(edges)
    return dict(topology_status="PROJECTED_MILESTONE" if exp=="A" else "EXACT_DIRECTED_STATE",
                edge_precision=p,edge_recall=rec,edge_f1=f,shortcut_rate=np.mean(short) if short else np.nan,
                connectivity=(1+len(nx.descendants(dig,root)))/len(dig) if root in dig else 0.,
                acyclic=float(nx.is_directed_acyclic_graph(dig)),invalid_edge_rate=invalid/len(edges) if edges else np.nan,
                cross_origin_edges=cross,n_edges=len(edges),n_true_edges=len(actual))


def stats(pred,root,r,t,b,main=None):
    ids=np.asarray(pred["ids"],int)
    predv=np.asarray(pred["tau"],float)
    good=np.isfinite(predv)&np.isfinite(t[ids,r])
    primary=good if main is None else good&np.isin(ids,main["ids"][np.isfinite(main["tau"])])
    known=ids[primary]
    d=dict(n_valid=int(np.isfinite(predv).sum()),n_truth_support=int(np.isfinite(t[:,r]).sum()),
           n_truth_evaluable=int(good.sum()),n_common=int(primary.sum()),rho_own=rho(predv[good],t[ids[good],r]),
           rho=rho(predv[primary],t[known,r]),n_input=len(ids),
           source_native_rank=1+int(np.sum(predv< predv[np.flatnonzero(ids==root)[0]])) if root in ids else np.nan)
    if main is not None:
        reference=dict(zip(main["ids"],main["tau"]))
        d["paired_morph_rho"]=rho(np.array([reference[i] for i in known]),t[known,r])
    for label,key in [("labels","branch_ari"),("topo_labels","topology_branch_ari")]:
        labels=pred.get(label) or {}
        universe=[u for u in known if u in labels]
        d[key]=adjusted_rand_score(b[universe,r],[labels[u] for u in universe]) if len(universe)>=2 else np.nan
    return d


def shared_stats(y,p):
    yt=y.sum(1)>=2;yp=p.sum(1)>=2
    hit=int((yt&yp).sum())
    negatives=int((~yt).sum())
    tp=(y&p).sum(0)
    denom=y.sum(0)+p.sum(0)
    return dict(n_states=len(y),true_shared=int(yt.sum()),predicted_shared=int(yp.sum()),true_positive_shared=hit,
                precision=hit/yp.sum() if yp.any() else np.nan,
                recall=hit/yt.sum() if yt.any() else np.nan,
                f1=2*hit/(yt.sum()+yp.sum()) if yt.any() else np.nan,
                membership_micro_f1=2*tp.sum()/denom.sum(),
                membership_macro_f1=np.mean(2*tp/denom),false_sharing_rate=int((yp&~yt).sum())/negatives if negatives else np.nan)


def run_case(cfg, stage):
    folder=RUNS/"cases"/cfg.case
    if stage=="gen":
        if (folder/"INPUT.json").exists():
            return cfg.case
        result=write_case(cfg,folder)
        (folder/"INPUT.json").write_text(json.dumps(result),encoding="utf-8")
        return cfg.case
    prefix="discovery" if stage=="discovery" else stage
    checkpoint=folder/f"{prefix}_DONE"
    if checkpoint.exists():
        return cfg.case
    if not (folder/"INPUT.json").exists():
        run_case(cfg,"gen")
    with np.load(folder/"observed.npz") as raw:
        x,xy=raw["X"],raw["xy"]
    errors=[]
    truth_roots=np.array(json.loads((folder/"supplied_roots.json").read_text()),int) if stage!="discovery" else None
    result={}; pmat=None
    if stage=="discovery":
        try:
            roots,n_clusters,ref_version=blind_reference(x,xy,cfg.case,folder)
            if not len(roots):
                raise ValueError("Reference AMCP returned no distinct observed seed")
            unit,unit_of,unit_roots,count,pc,old,g=observations(x,xy,roots,cfg.experiment)
            items,pmat=support(g,unit_roots)
            result={r:construct(g,item) for r,item in enumerate(items)}
        except Exception:
            errors.append(dict(method="AMCP-reference+v70",root=-1,stage="discovery",status="FAILED",detail=traceback.format_exc()))
    else:
        unit,unit_of,unit_roots,count,pc,old,g=observations(x,xy,truth_roots,cfg.experiment)
        items,pmat=support(g,unit_roots)
        if stage=="core":
            unit.to_csv(folder/"observed_units.csv",index=False)
            np.save(folder/"unit_membership.npy",unit_of)
            sparse.save_npz(folder/"v70_candidates.npz",g)
            old_items,_=support(old,unit_roots)
            for r,item in enumerate(items):
                labels,_=stable_hvg_kmeans(count,item["nodes"].tolist(),complexity_penalty=.10)
                for name,graph,roster,msf in [("MORPH",g,item,False),("Root-MSF",g,item,True),
                                              (LEGACY_COST,old,old_items[r],False)]:
                    try:
                        pred=construct(graph,roster,msf)
                        pred["labels"]=labels if name!=LEGACY_COST else None
                        result[r,name]=pred
                        errors.append(dict(method=name,root=r,stage="ranking",status="COMPLETE",detail=""))
                    except Exception:
                        errors.append(dict(method=name,root=r,stage="ranking",status="FAILED",detail=traceback.format_exc()))
        else:
            for r,item in enumerate(items):
                def log(method,part,status,detail):
                    errors.append(dict(method=method,root=r,stage=part,status=status,detail=detail))
                xy_unit=unit[["spatial_x","spatial_y"]].to_numpy()
                pred=native(count,pc,xy_unit,item["nodes"],unit_roots[r],log)
                for name,fit in pred.items():
                    result[r,name]=fit
    # All prediction objects above are complete before reading evaluator truth.
    pd.DataFrame(errors,columns=["method","root","stage","status","detail"]).to_csv(folder/f"{prefix}_status.csv",index=False)
    if stage=="discovery" and not result:
        checkpoint.write_text("FAILED",encoding="utf-8")
        return cfg.case
    truth=np.load(folder/"truth_membership.npz",allow_pickle=False)
    true_edges=json.loads((folder/"truth_topology.json").read_text())
    graphs=[nx.DiGraph([(u,v) for u,v,_ in edges]) for edges in true_edges]
    t,b,mt=project(truth,unit_of,len(unit),folder)
    if stage=="discovery":
        actual=np.array(json.loads((folder/"supplied_roots.json").read_text()),int)
        d=np.linalg.norm(xy[roots,None,:]-xy[None,actual,:],axis=2)
        ri,cj=linear_sum_assignment(d)
        radius=.15*np.linalg.norm(np.ptp(xy,axis=0))
        hits={int(i):int(j) for i,j in zip(ri,cj) if d[i,j]<=radius}
        recon=[]
        for i,j in hits.items():
            a=result[i]
            recon.append(dict(pred_root=i,true_root=j,raw_pred_seed=int(roots[i]),raw_true_seed=int(actual[j]),
                              root_distance=float(d[i,j]),**stats(a,unit_roots[i],j,t,b)))
        pd.DataFrame(recon).to_csv(folder/"discovery_reconstruction.csv",index=False)
        (folder/"discovery_metrics.json").write_text(json.dumps(dict(status="EXPLORATORY_REFERENCE",version=ref_version,
            n_true=len(actual),n_pred=len(roots),n_pred_clusters=n_clusters,root_count_error=len(roots)-len(actual),
            absolute_root_count_error=abs(len(roots)-len(actual)),match_radius=radius,
            localization_mean=float(d[ri,cj].mean()),precision=len(hits)/len(roots),recall=len(hits)/len(actual),
            roots=roots.tolist(),matches=[[int(i),int(j),float(d[i,j]),bool(d[i,j]<=radius)] for i,j in zip(ri,cj)],
            source_accuracy=(np.mean([hits.get(int(np.argmax(pmat[unit_of[i]])),-1)==int(np.argmax(truth["Y"][i]))
                       if pmat[unit_of[i]].max()>0 else False for i in range(len(x))]) if cfg.experiment=="A" else None),
            hit_reconstruction_rho=archive.P.safe_mean([v["rho"] for v in recon])),allow_nan=True),encoding="utf-8")
    else:
        if stage=="native":
            cores=pd.read_csv(folder/"core_nodes.csv")
            for r in range(len(items)):
                z=cores.loc[cores.root.eq(r)&cores.method.eq("MORPH")]
                if not z.empty:
                    result[r,"MORPH"]=dict(ids=z.node_id.to_numpy(int),tau=z.pseudotime.to_numpy())
        rows=[];nodes=[];edges=[]
        for r in range(len(items)):
            planned=([*METHODS[:2],LEGACY_COST] if stage=="core" else METHODS[2:])
            for name in planned:
                pred=result.get((r,name))
                key=dict(root=r,method=name,n_units=len(unit),root_support_size=len(items[r]["nodes"]))
                if pred is None:
                    rows.append(dict(**key,status="FAILED",n_valid=0,n_common=0,n_truth_evaluable=0))
                    continue
                statsrow=stats(pred,unit_roots[r],r,t,b,result.get((r,"MORPH")) if name not in ["MORPH",LEGACY_COST] else None)
                rows.append(dict(**key,status="COMPLETE",**statsrow,**topology(pred,graphs[r],r,unit_roots[r],mt,t,cfg.experiment)))
                nodes.extend(dict(root=r,method=name,node_id=int(u),pseudotime=float(v),
                                  branch=(pred.get("labels") or {}).get(u),topology_branch=(pred.get("topo_labels") or {}).get(u))
                             for u,v in zip(pred["ids"],pred["tau"]))
                edges.extend(dict(root=r,method=name,source=u,target=v) for u,v in (pred.get("edges") or []))
        pd.DataFrame(rows).to_csv(folder/f"{prefix}_metrics.csv",index=False)
        pd.DataFrame(nodes,columns=["root","method","node_id","pseudotime","branch","topology_branch"]).to_csv(folder/f"{prefix}_nodes.csv",index=False)
        pd.DataFrame(edges,columns=["root","method","source","target"]).to_csv(folder/f"{prefix}_edges.csv",index=False)
        if stage=="core":
            y=np.isfinite(t)
            membership=np.zeros_like(y)
            for r,item in enumerate(items):membership[item["nodes"],r]=True
            np.savez_compressed(folder/"unit_scoring_truth.npz",time=t,branch=b,Y=y,support=membership,probability=pmat)
            if cfg.experiment=="B":
                (folder/"shared_metrics.json").write_text(json.dumps(shared_stats(y,membership)),encoding="utf-8")
    checkpoint.write_text("COMPLETE",encoding="utf-8")
    return cfg.case


def safe_case(cfg,stage):
    folder=RUNS/"cases"/cfg.case
    try:
        folder.mkdir(parents=True,exist_ok=True)
        for marker in ({"native":"core_DONE","discovery":"INPUT.json"}.get(stage),):
            if not marker:
                continue
            stop=time.monotonic()+3600
            while not (folder/marker).exists():
                if (folder/"core_UNHANDLED.log").exists():
                    raise RuntimeError("Required input failed in the core lane")
                if time.monotonic()>=stop:
                    raise TimeoutError(f"{marker} has not arrived")
                time.sleep(2)
        with (folder/f"{stage}_runtime.log").open("a",encoding="utf-8") as stream:
            with redirect_stdout(stream), redirect_stderr(stream):
                return run_case(cfg,stage),"COMPLETE"
    except Exception:
        folder.mkdir(parents=True,exist_ok=True)
        (folder/f"{stage}_UNHANDLED.log").write_text(traceback.format_exc(),encoding="utf-8")
        return cfg.case,"FAILED"


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--stage",choices=["gen","core","native","discovery","all"],default="all")
    parser.add_argument("--workers",type=int,default=6)
    parser.add_argument("--case")
    args=parser.parse_args()
    records=lock()
    if args.case:
        records=records.loc[records.case.eq(args.case)]
        assert len(records)==1
    cases=[SimpleNamespace(**row) for row in records.to_dict("records")]
    for stage in (["gen","core","native","discovery"] if args.stage=="all" else [args.stage]):
        if args.workers==1:
            for cfg in cases: print(stage,*safe_case(cfg,stage),flush=True)
        else:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                for name,status in pool.map(safe_case,cases,repeat(stage)):
                    print(stage,name,status,flush=True)


if __name__=="__main__":
    main()








