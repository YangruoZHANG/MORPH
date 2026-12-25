"""Aggregate only new datasets, using their paired independent case IDs."""
from pathlib import Path
from types import SimpleNamespace
import json

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from simulations import OUT, lock
from run_all import METHODS, LEGACY_COST, rho
from sklearn.metrics import adjusted_rand_score

RUNS=OUT.parent/"run_outputs"
RESULTS=RUNS/"results"
BASE=["experiment","case","regime","seed","K"]
ROOT_METRICS=["rho","rho_own","branch_ari","topology_branch_ari","edge_precision","edge_recall","edge_f1",
              "shortcut_rate","connectivity","acyclic","invalid_edge_rate","cross_origin_edges"]


def read(path):
    if path.exists() and path.stat().st_size:
        try:
            return pd.read_csv(path)
        except pd.errors.EmptyDataError:
            return pd.DataFrame()
    return pd.DataFrame()


def vector(series):
    return np.asarray(pd.Series(series).dropna(),float)


def descriptive(series):
    x=vector(series)
    if not x.size:
        return dict(n=0)
    q=np.quantile(x,[0,.25,.5,.75,1])
    rng=np.random.default_rng(81000429)
    estimates=x[rng.integers(len(x),size=(5000,len(x)))].mean(1)
    lo,hi=np.quantile(estimates,[.025,.975])
    return dict(n=len(x),mean=x.mean(),sd=x.std(ddof=1) if len(x)>1 else np.nan,
                min=q[0],q25=q[1],median=q[2],q75=q[3],max=q[4],
                ci_low=lo if len(x)>1 else np.nan,ci_high=hi if len(x)>1 else np.nan)


def weighted(frame,col):
    w=frame.n_common
    finite=frame[col].notna()&w.gt(0)
    return np.average(frame[col][finite],weights=w[finite]) if finite.any() else np.nan


def aggregate(roster):
    all_roots=[];all_cases=[];audit=[];sharing=[];discovery=[];discovery_roots=[];observed=[];logs=[];native_match=[]
    for c in roster.itertuples(index=False):
        d=RUNS/"cases"/c.case
        ident={k:getattr(c,k) for k in BASE}
        info=json.loads((d/"INPUT.json").read_text()) if (d/"INPUT.json").exists() else {}
        observed.append(dict(**ident,**info,generated=bool(info)))
        fitrows=pd.concat([read(d/f"{s}_metrics.csv") for s in ["core","native"]],ignore_index=True)
        all_nodes=pd.concat([read(d/f"{s}_nodes.csv") for s in ["core","native"]],ignore_index=True)
        st=pd.concat([read(d/f"{s}_status.csv") for s in ["core","native","discovery"]],ignore_index=True)
        for stage in ["core","native","discovery"]:
            incomplete=d/f"{stage}_UNHANDLED.log"
            if incomplete.exists():
                st=pd.concat([st,pd.DataFrame([dict(stage=stage,method="all",root=-1,status="FAILED",
                                            detail=incomplete.read_text(encoding="utf-8"))])],ignore_index=True)
        logs.extend(st.assign(**ident).to_dict("records"))
        seeds=json.loads((d/"supplied_roots.json").read_text()) if (d/"supplied_roots.json").exists() else []
        member=np.load(d/"unit_membership.npy") if (d/"unit_membership.npy").exists() else []
        units=int(len(set(member))) if len(member) else None
        truth_path=d/"unit_scoring_truth.npz"
        if not all_nodes.empty and truth_path.exists():
            with np.load(truth_path) as saved:
                tt,bb=saved["time"],saved["branch"]
            finite=all_nodes.loc[np.isfinite(all_nodes.pseudotime)]
            for r in range(c.K):
                local=finite.loc[finite.root.eq(r)].set_index("node_id")
                m=local.loc[local.method.eq("MORPH")]
                for comparator in [*METHODS[2:],LEGACY_COST]:
                    o=local.loc[local.method.eq(comparator)]
                    ids=m.index.intersection(o.index).to_numpy(dtype=int)
                    ids=ids[np.isfinite(tt[ids,r])]
                    mm=m.loc[ids]; oo=o.loc[ids]
                    which=fitrows.method.eq(comparator)&fitrows.root.eq(r)
                    if comparator==LEGACY_COST:
                        fitrows.loc[which,"rho"]=rho(oo.pseudotime.to_numpy(),tt[ids,r])
                        fitrows.loc[which,"paired_morph_rho"]=rho(mm.pseudotime.to_numpy(),tt[ids,r])
                        fitrows.loc[which,"n_common"]=len(ids)
                        use=mm.topology_branch.notna()&oo.topology_branch.notna()
                        if use.sum()>=2:
                            fid=ids[use.to_numpy(dtype=bool)]
                            fitrows.loc[which,"topology_branch_ari"]=adjusted_rand_score(bb[fid,r],oo.topology_branch[use])
                            fitrows.loc[which,"paired_morph_topology_branch_ari"]=adjusted_rand_score(bb[fid,r],mm.topology_branch[use])
                        continue
                    use=mm.branch.notna()&oo.branch.notna()
                    if use.sum()<2:
                        native_match.append(dict(**ident,root=r,comparator=comparator,n_evaluable=int(use.sum()),status="NOT_EVALUABLE"))
                        continue
                    fid=ids[use.to_numpy(dtype=bool)]
                    native_match.append(dict(**ident,root=r,comparator=comparator,n_evaluable=len(fid),status="COMPLETE",
                        morph_programme_ari=adjusted_rand_score(bb[fid,r],mm.branch[use]),
                        morph_topology_ari=adjusted_rand_score(bb[fid,r],mm.topology_branch[use]),
                        native_label_ari=adjusted_rand_score(bb[fid,r],oo.branch[use])))
        for method in [*METHODS,LEGACY_COST]:
            sub=fitrows.loc[fitrows.method.eq(method)].set_index("root").reindex(np.arange(c.K)) if not fitrows.empty else pd.DataFrame(index=np.arange(c.K))
            for field in ["status","n_valid","n_common","n_truth_evaluable","n_truth_support","root_support_size",
                          "paired_morph_rho",*ROOT_METRICS]:
                if field not in sub:
                    sub[field]=np.nan
            sub["status"]=sub.status.fillna("NOT_RUN")
            sub["method"]=method
            sub["n_units"]=units
            sub["coverage_root_all_units"]=sub.n_valid/units if units else np.nan
            sub["coverage_truth_root"]=sub.n_truth_evaluable/sub.n_truth_support
            terminal=all_nodes.loc[all_nodes.method.eq(method)&np.isfinite(all_nodes.pseudotime)] if not all_nodes.empty else pd.DataFrame()
            coverage=terminal.node_id.nunique()/units if units and not terminal.empty else (0 if units else np.nan)
            any_good=sub.status.eq("COMPLETE")
            is_complete=any_good.all()
            result=dict(**ident,method=method,status="COMPLETE" if is_complete else "PARTIAL" if any_good.any()
                        else ("FAILED" if sub.status.eq("FAILED").any() else "NOT_RUN"),
                        n_units=units,n_roots_fit=int(any_good.sum()),n_roots_scored=int(sub.rho.notna().sum()),
                        n_state_root_pairs=int(sub.n_common.sum()),coverage=coverage)
            for field in ROOT_METRICS:
                result[field]=sub[field].mean()
            result.update(rho_state_weighted=weighted(sub,"rho"),morph_on_paired_mask=sub.paired_morph_rho.mean(),
                          truth_root_coverage=sub.coverage_truth_root.mean())
            all_cases.append(result)
            all_roots.extend(sub.rename_axis("root").reset_index().assign(**ident).to_dict("records"))
            audit.append(dict(**ident,method=method,n_input_raw=info.get("n_obs"),
                              n_input_state_units=units,supplied_raw_root_ids=";".join(map(str,seeds)),
                              supplied_root_unit_ids=";".join(str(member[i]) for i in seeds) if len(member) else "",
                              input_hash=info.get("observed_hash"),candidate_graph=("v70_matched" if method in METHODS[:2] else
                              "legacy_bounded_spatial" if method==LEGACY_COST else "native_after_equal_support_selection"),
                              geometry_inputs="counts+coordinates; true branch/time/membership excluded",
                              root_status=result["status"]))
        if c.experiment=="B":
            path=d/"shared_metrics.json"
            m=json.loads(path.read_text()) if path.exists() else {}
            sharing.append(dict(**ident,method="MORPH",status="COMPLETE" if m else "NOT_RUN",**m))
            for name in METHODS[1:]:
                reason="Support supplied by MORPH, no independent estimate" if name=="Root-MSF" else "No native root-membership prediction for this task"
                sharing.append(dict(**ident,method=name,status="NOT_APPLICABLE",reason=reason))
        f=d/"discovery_metrics.json"
        disc=json.loads(f.read_text()) if f.exists() else dict(
            status="FAILED" if (d/"discovery_DONE").exists() else "NOT_RUN")
        discovery.append(dict(**ident,method="AMCP-reference+v70",**disc))
        discovery.append(dict(**ident,method="Canonical AMCP+v70",status="NOT_RUN",
                              reason="Exact version underlying approved manuscript AMCP results not authenticated"))
        rd=read(d/"discovery_reconstruction.csv")
        if not rd.empty:
            discovery_roots.extend(rd.assign(**ident,method="AMCP-reference+v70").to_dict("records"))
    RESULTS.mkdir(exist_ok=True)
    new=pd.DataFrame(observed)
    assert new.loc[new.generated,"observed_hash"].is_unique
    new.to_csv(OUT/"generated_input_manifest.csv",index=False)
    pd.DataFrame(audit).to_csv(OUT/"03_BASELINE_INPUT_AUDIT.csv",index=False)
    pd.DataFrame(logs).to_csv(RESULTS/"stage_status_and_failures.csv",index=False)
    pd.DataFrame(native_match).to_csv(RESULTS/"native_branch_paired.csv",index=False)
    root=pd.DataFrame(all_roots)
    root.to_csv(RESULTS/"all_root_metrics.csv",index=False)
    root.reindex(columns=BASE+["method","root","status","topology_status",*ROOT_METRICS[4:],"n_edges","n_true_edges"]).to_csv(
        RESULTS/"topology_metrics.csv",index=False)
    root.reindex(columns=BASE+["method","root","status","n_valid","root_support_size","n_units","n_truth_support",
                              "n_truth_evaluable","n_common","coverage_root_all_units","coverage_truth_root"]).to_csv(
        RESULTS/"coverage_metrics.csv",index=False)
    case=pd.DataFrame(all_cases)
    case.to_csv(RESULTS/"all_runs_all_methods.csv",index=False)
    shared=pd.DataFrame(sharing)
    shared.to_csv(RESULTS/"shared_state_recovery.csv",index=False)
    rd=pd.DataFrame(discovery)
    rd.to_csv(RESULTS/"root_discovery_metrics.csv",index=False)
    pd.DataFrame(discovery_roots).to_csv(RESULTS/"discovered_root_reconstruction.csv",index=False)
    ablation=case.loc[case.method.isin([*METHODS[:2],LEGACY_COST])].copy()
    ablation=ablation.assign(variant=ablation.method.replace(
        {"MORPH":"full","Root-MSF":"without_multipath_matched_MSF",LEGACY_COST:"legacy_bounded_kernel"}))
    missing=[dict(**c,method="MORPH",variant=variant,status="NOT_APPLICABLE",
                  reason="No validated frozen matched ablation interface") for c in roster[BASE].to_dict("records")
             for variant in ["pure_expression_no_spatial_weight","without_soft_regional_sharing"]]
    pd.concat([ablation,pd.DataFrame(missing)],ignore_index=True).to_csv(RESULTS/"ablation_metrics.csv",index=False)
    return root,case,shared,rd


def pairs(root,case):
    cols=BASE+["root"]
    left=root.loc[root.method.eq("MORPH"),cols+["rho","rho_own","branch_ari","topology_branch_ari","edge_f1"]]
    records=[]
    for method in [*METHODS[1:],LEGACY_COST]:
        other=root.loc[root.method.eq(method)]
        paired=left.merge(other,on=cols,suffixes=("_M",""),validate="one_to_one")
        mat=[]
        for (exp,c),local in paired.groupby(["experiment","case"],sort=False):
            for score in ["rho","branch_ari","topology_branch_ari","edge_f1"]:
                if score!="rho" and method not in ["Root-MSF",LEGACY_COST]:
                    continue
                m=local[score+"_M"]
                if score=="rho" and method!= "Root-MSF":
                    m=local.paired_morph_rho
                if score=="topology_branch_ari" and method==LEGACY_COST:
                    m=local.paired_morph_topology_branch_ari
                b=local[score]
                common=m.notna()&b.notna()
                rows=local.loc[common]
                for weighted_pt in ([False,True] if score=="rho" else [False]):
                    mm=m[common];bb=b[common]
                    if weighted_pt and common.any():
                        mm=np.average(mm,weights=rows.n_common);bb=np.average(bb,weights=rows.n_common)
                    else:
                        mm=mm.mean();bb=bb.mean()
                    key={x:local[x].iloc[0] for x in BASE}
                    mat.append(dict(**key,method="MORPH",comparator=method,
                                    metric=score if not weighted_pt else "rho_state_weighted",
                                    n_paired_roots=int(common.sum()),morph=mm,baseline=bb,delta=mm-bb))
        records.extend(mat)
    raw=pd.DataFrame(records)
    raw.to_csv(RESULTS/"paired_method_differences.csv",index=False)
    rows=[]
    for (exp,method,metric),g in raw.groupby(["experiment","comparator","metric"]):
        for regime,group in [("ALL",g),*g.groupby("regime")]:
            d=vector(group.delta)
            s=descriptive(d)
            primary=exp=="A" and method=="Root-MSF" and metric=="rho" and regime=="ALL"
            p=np.nan
            if len(d)>1 and metric=="rho" and exp=="A" and not primary:
                rng=np.random.default_rng(81000991)
                random=(rng.choice([-1,1],size=(9999,len(d)))@d)/len(d)
                p=(1+np.sum(np.abs(random)>=abs(d.mean())-1e-14))/10000
            rows.append(dict(experiment=exp,regime=regime,comparator=method,metric=metric,n_planned=len(group),
                primary=primary,p_exploratory=p,wins=int((d>1e-12).sum()),ties=int((np.abs(d)<=1e-12).sum()),
                losses=int((d< -1e-12).sum()),**s))
    paired=pd.DataFrame(rows)
    f=paired.p_exploratory.notna()
    paired.loc[f,"p_holm"]=multipletests(paired.loc[f,"p_exploratory"],method="holm")[1]
    paired.to_csv(RESULTS/"paired_method_summary.csv",index=False)
    return paired


def summarize(case,shared,rd):
    metrics=[*ROOT_METRICS,"coverage","truth_root_coverage","rho_state_weighted"]
    reg=[]
    for (exp,method),g in case.groupby(["experiment","method"]):
        for scope,c in [("ALL",g),*g.groupby("regime"),*((f"K={k}",v) for k,v in g.groupby("K"))]:
            for metric in metrics:
                reg.append(dict(experiment=exp,method=method,stratum=scope,metric=metric,
                                n_planned=len(c),**descriptive(c[metric])))
    pd.DataFrame(reg).to_csv(RESULTS/"results_by_regime.csv",index=False)
    out=[]
    for regime,g in shared.query("method=='MORPH'").groupby("regime"):
        for metric in ["f1","precision","recall","false_sharing_rate","membership_micro_f1","membership_macro_f1"]:
            out.append(dict(regime=regime,metric=metric,**descriptive(g.get(metric,[]))))
    pd.DataFrame(out).to_csv(RESULTS/"shared_state_summary.csv",index=False)
    dr=[]
    for (exp,regime),g in rd.query("status=='EXPLORATORY_REFERENCE'").groupby(["experiment","regime"]):
        for metric in ["absolute_root_count_error","localization_mean","precision","recall","source_accuracy","hit_reconstruction_rho"]:
            dr.append(dict(experiment=exp,regime=regime,metric=metric,**descriptive(g.get(metric,[]))))
    pd.DataFrame(dr).to_csv(RESULTS/"reference_root_discovery_summary.csv",index=False)


def failure_examples(root,case,shared,paired):
    m=root.query("method=='MORPH'")
    choices=[
        ("negative_signed_pseudotime",m.loc[m.rho<0]),
        ("cross_origin_endpoint",m.loc[m.cross_origin_edges>0]),
        ("spatial_shortcut",m.loc[m.shortcut_rate>0]),
        ("branch_ari_below_.1",m.loc[m.branch_ari<.1]),
        ("missed_sharing",shared.query("method=='MORPH'").loc[shared.true_shared>shared.true_positive_shared]),
        ("spurious_sharing",shared.query("method=='MORPH' and false_sharing_rate>0")),
        ("first_paired_order_improvement",paired.query("experiment=='A' and comparator=='Root-MSF' and metric=='rho' and delta>0")),
        ("first_true_positive_sharing",shared.query("method=='MORPH' and true_positive_shared>0")),
    ]
    picks=[]
    for label,g in choices:
        root_id=g.sort_values(["case","root"] if "root" in g else ["case"]).iloc[0] if len(g) else None
        picks.append(dict(failure_type=label,n_matching_rows=len(g),status="COMPLETE" if len(g) else "NO_CASE",
                          case=root_id.case if len(g) else None,
                          root=root_id.get("root",0) if len(g) else np.nan))
    pd.DataFrame(picks).to_csv(RESULTS/"prespecified_failure_examples.csv",index=False)


if __name__=="__main__":
    roster=lock()
    root,case,shared,rd=aggregate(roster)
    paired=pairs(root,case)
    summarize(case,shared,rd)
    failure_examples(root,case,shared,pd.read_csv(RESULTS/"paired_method_differences.csv"))
    print(paired.query("primary").to_string(index=False))

