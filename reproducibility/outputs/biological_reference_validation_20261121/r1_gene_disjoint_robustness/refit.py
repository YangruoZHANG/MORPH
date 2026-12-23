"""Replay the historical holdout and fit the locked, matched R1 benchmark."""
import os
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "2"
os.environ["NUMBA_DISABLE_JIT"] = "1"
os.environ["NICHEFOREST_COUNT_SPATIAL_AGREEMENT"] = "1"
os.environ["NICHEFOREST_POSITIVE_ITERATION"] = "1"

import argparse
import hashlib
import importlib.metadata as metadata
import json
from pathlib import Path
import sys
import traceback

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from sklearn.preprocessing import StandardScaler

OUT = Path(__file__).resolve().parent
REPO = OUT.parents[2]
FINAL = REPO / "SUBMISSION_FINAL"
FROZEN = FINAL / "outputs/NicheForest_state_forests_v70_FROZEN_20261025"
for name in ("experimental", "validation"):
    sys.path.insert(0, str(FROZEN / "algorithm" / name))
from rebuild_regional_source_ensembles_v63_20261025 import geometry, supports, MARKERS, test
from cell_resolved_multipath_v14_20261023 import constructors

PROTOCOL = OUT / "LOCKED_PROTOCOL.json"
CONFIG = json.loads(PROTOCOL.read_text(encoding="utf-8"))
TARGETS = CONFIG["held_out_genes"]
METHODS = list(CONFIG["methods"])
VIEWS = ["WholeCell", "Nuclear"]
ROOT = 1370
SEED = CONFIG["algorithm_seed"]
THIN = CONFIG["thinning"]["seeds"]
ENSEMBLE = FINAL / "outputs/Count_spatial_agreement_states_v70_20261025/ensemble"
RAW = FINAL / "outputs/NicheForest_current_research_freeze_20261024/data"
CORE = FINAL / "outputs/Marker_disjoint_lineage_state_forests_v59_20261025/EXACT_CORE_CELL_INPUT.csv"
NUC = FINAL / "outputs/Original_nuclear_molecule_audit_v46_20261024/NUCLEAR_Q20_ORIGINAL_CELL_GENE_ORDER.npz"
AREA = REPO / "data/external_prior_knowledge/breast_original_study_reference/xe1_cells.csv.gz"
COMMON = OUT.parent / "cross_method_benchmark/common_state_ids.csv"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inputs():
    assert sha(PROTOCOL) == (OUT / "LOCKED_PROTOCOL.sha256").read_text().strip()
    raw = ad.read_h5ad(RAW / "BREAST_ORIGINAL_COUNTS.h5ad")
    core = pd.read_csv(CORE, dtype={"cell_name": str})
    unit = pd.read_csv(ENSEMBLE / "EXACT_STATE_UNITS.csv")
    mean = sparse.load_npz(ENSEMBLE / "MEAN_STATE_OPERATOR.npz").tocsr()
    published = pd.read_csv(RAW / "PUBLISHED_CELL_METADATA.csv", dtype={"cell_name": str})
    ix = core.raw_row.to_numpy(int)
    assert np.array_equal(published.cell_name.iloc[ix].to_numpy(), core.cell_name.to_numpy())
    area_all = pd.read_csv(AREA, usecols=["cell_id", "nucleus_area"]).set_index("cell_id")
    area = np.asarray(mean @ np.log1p(area_all.loc[core.cell_name.astype(int), "nucleus_area"].to_numpy())).ravel()
    assert np.isfinite(area).all()
    nuclear_all = sparse.load_npz(NUC).tocsr()
    assert nuclear_all.shape == raw.shape
    nuclear = nuclear_all[ix].astype(np.int64)
    genes = pd.Index(raw.var_names)
    withheld = genes.get_indexer(TARGETS)
    prior_names = sorted(set(sum(MARKERS.values(), [])))
    prior = genes.get_indexer(prior_names)
    assert len(prior_names) == 27 and (prior >= 0).all() and (withheld >= 0).all()
    assert not set(prior) & set(withheld)
    retained = np.setdiff1d(np.arange(len(genes)), np.r_[withheld, prior])
    non_target = np.setdiff1d(np.arange(len(genes)), withheld)
    pd.DataFrame({"gene_symbol": genes, "used_for_fit": np.isin(range(len(genes)), retained),
                  "is_held_out": np.isin(range(len(genes)), withheld),
                  "identity_prior": np.isin(range(len(genes)), prior)}).to_csv(OUT/"feature_roster.csv",index=False)

    b = np.flatnonzero(core.identity.eq("B_cell"))
    d = np.maximum(np.asarray(nuclear[:,non_target].sum(1)).ravel(), 1)
    target = np.log1p(nuclear[b][:,withheld].toarray()/d[b,None]*np.median(d))
    bmean = mean[:,b]
    scores = np.asarray(bmean @ StandardScaler().fit_transform(target))
    cov = unit[["node_id", "unit_id", "spatial_x", "spatial_y", "n_raw_cells"]].set_index("node_id")
    cov["non_target_nuclear_depth"] = np.asarray(mean @ np.log1p(d)).ravel()
    cov["nuclear_area"] = area
    cov["state_size"] = np.log1p(cov["n_raw_cells"])
    cov[TARGETS] = scores
    cov["programme"] = scores.mean(1)
    bcells = core.iloc[b].reset_index(drop=True)
    bstates = unit.loc[unit.identity.eq("B_cell")].reset_index(drop=True)
    old_mean = mean[bstates.node_id][:,b]
    ids = np.sort(pd.read_csv(COMMON).state_id.to_numpy(int))
    whole_nodes = pd.read_csv(ENSEMBLE/"WholeCell/R1_B_cell/FULL_STATE_NODES.csv")
    assert len(ids)==439 and np.array_equal(ids, np.sort(whole_nodes.node_id.to_numpy()))
    assert list(whole_nodes.loc[whole_nodes.is_source_state,"node_id"])==[ROOT]
    common = unit.iloc[ids].reset_index(drop=True)
    assert common.node_id.tolist()==ids.tolist()
    one_mean = mean[ids][:,b].tocsr()
    keep = np.unique(one_mean.indices)
    assert np.allclose(np.asarray(one_mean.sum(1)).ravel(),1)
    assert len(keep) == common.n_raw_cells.sum()
    assert common.iloc[int(np.searchsorted(ids, ROOT))].n_raw_cells == 63
    cov.loc[ids].to_csv(OUT/"state_outcomes_covariates.csv")
    files = [CORE, AREA, NUC, COMMON, RAW/"BREAST_ORIGINAL_COUNTS.h5ad", RAW/"PUBLISHED_CELL_METADATA.csv",
             ENSEMBLE/"EXACT_STATE_UNITS.csv", ENSEMBLE/"MEAN_STATE_OPERATOR.npz",
             ENSEMBLE/"ALL_UNIT_LEVEL_FUNCTION_TESTS.csv"]
    files += [ENSEMBLE/view/"R1_B_cell/FULL_STATE_NODES.csv" for view in VIEWS]
    files += [ENSEMBLE/f"HOLDOUT_07_{v}.json" for v in VIEWS]
    files += [Path(sys.modules[name].__file__) for name in (
        "rebuild_regional_source_ensembles_v63_20261025","regional_source_ensemble_units_v63_20261025",
        "source_preserving_state_units_v22_20261024","count_spatial_agreement_kernel_v70_20261025",
        "cell_resolved_multipath_v14_20261023","rebuild_nuclear_supported_cores_v51_20261024",
        "audit_multifamily_nuclear_identity_v54_20261024","root_region_state_forest_v5_20261023")]
    pd.DataFrame([(p.relative_to(REPO).as_posix(),p.stat().st_size,sha(p)) for p in files],
                 columns=["path","bytes","sha256"]).to_csv(OUT/"input_manifest.tsv",sep="\t",index=False)
    print(f"{len(core)} raw-core cells, {len(b)} B-cell core members, {len(bstates)} B-cell states; "
          f"common 439 states have {len(keep)} raw members; {len(retained)} shared inference genes",flush=True)
    return dict(bcells=bcells,bstates=bstates,old_mean=old_mean,common=common,local_obs=bcells.iloc[keep].reset_index(drop=True),
                local_mean=one_mean[:,keep], keep=keep, cov=cov, genes=genes, retained=retained,
                counts={"WholeCell":sparse.csr_matrix(raw.X,dtype=np.int64)[ix[b]], "Nuclear":nuclear[b]})


def replay(data):
    rows=[]; states=[]
    bs=data["bstates"]
    cov=data["cov"].loc[bs.node_id]
    xy=cov[["spatial_x","spatial_y"]].to_numpy()
    for view in VIEWS:
        graph,_=geometry(data["counts"][view],data["bcells"],bs,data["old_mean"],data["retained"])
        regional,_=supports(graph,bs)
        fit=constructors(graph,regional["R1","B_cell"])
        assert bs.node_id.iloc[fit["seeds"]].tolist()==[ROOT]
        observed=test(fit,"tau",cov.programme.to_numpy(),cov[TARGETS].to_numpy(),
                      cov.non_target_nuclear_depth.to_numpy(),cov.nuclear_area.to_numpy(),xy,307,
                      extra_nuisance=cov.state_size.to_numpy())
        old=json.loads((ENSEMBLE/f"HOLDOUT_07_{view}.json").read_text(encoding="utf-8"))
        assert sorted(old["entire_panel_withheld"])==TARGETS
        record=next(r for r in old["tests"] if (r["root_id"],r["identity"],r["method"])==("R1","B_cell","Multipath"))
        replayed_ids=bs.node_id.iloc[fit["nodes"]].to_numpy(int)
        archived_full=pd.read_csv(ENSEMBLE/view/"R1_B_cell/FULL_STATE_NODES.csv").node_id
        rows.append(dict(view=view,archived_full_roster=len(archived_full),archived_holdout_n=record["n_cells"],
                         replay_n=observed["n_cells"],archived_rho=record["partial_rho"],
                         replay_rho=observed["partial_rho"],replayed_loo_sign=observed["LOO_sign_agreement"],
                         overlap_with_439=int(np.isin(replayed_ids,data["common"].node_id).sum()),
                         absolute_error=abs(observed["partial_rho"]-record["partial_rho"]),
                         parity=bool(observed["n_cells"]==record["n_cells"] and abs(observed["partial_rho"]-record["partial_rho"])<1e-10),
                         **{k:observed[k] for k in observed if k.startswith(("p_","n_blocks"))}))
        states.extend(dict(view=view,node_id=int(i),pseudotime=t) for i,t in zip(replayed_ids,fit["tau"]))
    pd.DataFrame(rows).to_csv(OUT/"historical_morph_replay.csv",index=False)
    pd.DataFrame(states).to_csv(OUT/"historical_morph_replay_states.csv",index=False)
    print(pd.DataFrame(rows).to_string(index=False),flush=True)


def root_component(graph, root):
    _, membership=connected_components(graph,directed=False)
    eligible=np.flatnonzero(membership==membership[root])
    if len(eligible)<20:
        raise ValueError(f"Root component has only {len(eligible)} states")
    return eligible


def graph_save(directory,label,g):
    sparse.save_npz(directory/f"{label}.npz",g.tocsr())


def run_group(data,view,trial):
    ids=data["common"].node_id.to_numpy(int)
    directory=OUT/"fits"/view/str(trial)
    directory.mkdir(parents=True,exist_ok=True)
    done=directory/"COMPLETE.json"
    stream_id=VIEWS.index(view)
    if done.exists() and (trial=="full" or json.loads(done.read_text(encoding="utf-8")).get("view_stream")==stream_id):
        return
    columns=data["retained"]
    raw=data["counts"][view][data["keep"]][:,columns].copy()
    original_total=int(raw.sum())
    marker_names=data["genes"][columns]
    assert not set(marker_names)&set(TARGETS)
    if trial!="full":
        rng=np.random.default_rng(np.random.SeedSequence([int(trial),stream_id]))
        raw.data=rng.binomial(raw.data,CONFIG["thinning"]["retention"])
        raw.eliminate_zeros()
    root=int(np.flatnonzero(ids==ROOT).item())
    out=pd.DataFrame(dict(node_id=ids,is_supplied_source=ids==ROOT))
    as_used=hashlib.sha256(raw.indptr.tobytes()+raw.indices.tobytes()+raw.data.tobytes()).hexdigest()
    status=[]
    cohorts=data["common"]

    def log(method,stage,success,detail):
        status.append(dict(method=method,stage=stage,status="COMPLETE" if success else "FAILED",detail=detail))
        print(view,trial,method,stage,status[-1]["status"],detail,flush=True)

    def save_rank(method,eligible,tau):
        indices=np.asarray(eligible,dtype=int)
        tau=np.asarray(tau,dtype=float)
        good=np.isfinite(tau)
        if good.sum()<20 or not good[np.flatnonzero(indices==root).item()]:
            raise ValueError("Too few finite states or non-finite supplied root")
        out[method]=np.nan
        out.loc[indices[good],method]=tau[good]
        log(method,"ranking",True,f"{int(good.sum())}/439 finite; root rank {1+int(np.sum(tau[good]<tau[np.flatnonzero(indices==root).item()]))}")

    graph,features=geometry(raw,data["local_obs"],cohorts,data["local_mean"],np.arange(raw.shape[1]))
    np.save(directory/"shared_pc.npy",features)
    try:
        graph_save(directory,"MORPH_candidates",graph)
        use=root_component(graph,root)
        fit=constructors(graph,dict(nodes=use,seeds=np.array([root])))
        save_rank("MORPH",fit["nodes"],fit["tau"])
        parent=fit["parent_local"]
        free=np.flatnonzero(parent>=0)
        pd.DataFrame({"source":ids[use[parent[free]]],"target":ids[use[free]]}).to_csv(directory/"MORPH_parents.csv",index=False)
    except Exception:
        log("MORPH","ranking",False,traceback.format_exc())

    import scanpy as sc
    counts=data["local_mean"].copy()
    counts.data[:]=1
    a=ad.AnnData(X=(counts@raw).tocsr(),obs=pd.DataFrame(index=ids.astype(str)))
    a.var_names=marker_names
    a.obsm["X_pca"]=features
    dpt=None
    try:
        dpt=a.copy()
        sc.pp.neighbors(dpt,n_neighbors=30,n_pcs=15,method="gauss",transformer="sklearn",random_state=SEED)
        graph_save(directory,"DPT_candidates",dpt.obsp["connectivities"])
        use=root_component(dpt.obsp["connectivities"],root)
        dpt=dpt[use].copy()
        dpt.uns["iroot"]=int(np.flatnonzero(use==root).item())
        sc.tl.diffmap(dpt,n_comps=15,random_state=SEED)
        sc.tl.dpt(dpt,n_dcs=10)
        for name in METHODS[1:3]:
            save_rank(name,use,dpt.obs.dpt_pseudotime.to_numpy())
    except Exception:
        dpt=None
        for name in METHODS[1:3]:
            log(name,"ranking",False,traceback.format_exc())
    if dpt is not None:
        try:
            from cellrank.kernels import PseudotimeKernel, ConnectivityKernel
            from cellrank.estimators import GPCCA
            pk=PseudotimeKernel(dpt,time_key="dpt_pseudotime").compute_transition_matrix(
                threshold_scheme="soft",nu=.5,n_jobs=1,show_progress_bar=False)
            ck=ConnectivityKernel(dpt).compute_transition_matrix()
            kernel=.8*pk+.2*ck
            graph_save(directory,"CellRank_transition_matrix",kernel.transition_matrix)
            est=GPCCA(kernel)
            est.compute_schur(n_components=12,method="brandts")
            est.compute_macrostates(n_states=None,n_cells=20)
            est.predict_terminal_states(method="stability",stability_threshold=.96,n_cells=20,allow_overlap=False)
            est.terminal_states.rename("terminal_state").to_csv(directory/"CellRank_terminals.csv")
            log("CellRank-on-DPT","native_layer",True,f"{len(est.terminal_states.cat.categories)} terminal groups")
        except Exception:
            log("CellRank-on-DPT","native_layer",False,traceback.format_exc())
        try:
            sc.tl.leiden(dpt,resolution=.7,key_added="native_leiden",random_state=SEED,
                         flavor="leidenalg",directed=True,n_iterations=-1)
            ng=len(dpt.obs.native_leiden.cat.categories)
            if ng>1:
                sc.tl.paga(dpt,groups="native_leiden")
                graph_save(directory,"PAGA_abstract",dpt.uns["paga"]["connectivities"])
            else:
                graph_save(directory,"PAGA_abstract",sparse.csr_matrix((1,1)))
            dpt.obs[["native_leiden"]].to_csv(directory/"PAGA_clusters.csv")
            log("PAGA+DPT","native_layer",True,f"{ng} groups")
        except Exception:
            log("PAGA+DPT","native_layer",False,traceback.format_exc())

    try:
        import palantir as pl
        pc=pd.DataFrame(features,index=a.obs_names)
        kernel=pl.utils.compute_kernel(pc,knn=30,alpha=0,backend="scanpy")
        graph_save(directory,"Palantir_candidates",kernel)
        use=root_component(kernel,root)
        result=pl.utils.diffusion_maps_from_kernel(kernel[use][:,use],n_components=10,seed=SEED)
        result["EigenVectors"].index=a.obs_names[use]
        dm=pl.utils.determine_multiscale_space(result)
        result=pl.core.run_palantir(dm,early_cell=str(ROOT),num_waypoints=min(500,len(use)),
                                    knn=30,n_jobs=1,seed=SEED,use_early_cell_as_start=True)
        save_rank("Palantir",use,result.pseudotime.reindex(a.obs_names[use]).to_numpy())
        result.branch_probs.to_csv(directory/"Palantir_fate_probabilities.csv")
        log("Palantir","native_layer",True,f"{len(result.branch_probs.columns)} terminal probabilities")
    except Exception:
        log("Palantir","ranking",False,traceback.format_exc())

    out.reindex(columns=["node_id","is_supplied_source",*METHODS]).to_csv(directory/"state_pseudotime.csv",index=False)
    pd.DataFrame(status).to_csv(directory/"status.csv",index=False)
    checkpoint=dict(view=view,trial=trial,view_stream=stream_id,raw_training_cells=raw.shape[0],training_genes=raw.shape[1],
                    original_total=original_total,retained_total=int(raw.sum()),matrix_sha256=as_used,
                    fixed_algorithm_seed=SEED,protocol_sha256=sha(PROTOCOL))
    (directory/"COMPLETE.json").write_text(json.dumps(checkpoint,indent=2),encoding="utf-8")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--mode",choices=("all","historical","full","thinning"),default="all")
    parser.add_argument("--view",choices=VIEWS)
    args=parser.parse_args()
    pkgs=("anndata","numpy","pandas","scipy","scanpy","cellrank","palantir","igraph","leidenalg","scikit-learn","statsmodels")
    (OUT/"runtime.json").write_text(json.dumps({"python":sys.version,**{p:metadata.version(p) for p in pkgs}},indent=2),encoding="utf-8")
    data=inputs()
    if args.mode in ("historical","all"):
        replay(data)
    if args.mode=="historical":
        return
    trials={"all":["full",*THIN],"full":["full"],"thinning":THIN}[args.mode]
    for trial in trials:
        for view in ([args.view] if args.view else VIEWS):
            run_group(data,view,trial)


if __name__=="__main__":
    main()
