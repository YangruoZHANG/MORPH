#!/usr/bin/env python3
"""Score all cases, retain abstentions, bootstrap CIs, and draw locked figures."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import spearmanr
from sklearn.metrics import adjusted_rand_score


HERE=Path(__file__).resolve().parent; DATA=HERE/"data"; RESULTS=HERE/"results"
BOOTSTRAP_SEED=926199001; N_BOOTSTRAP=5000


def as_bool(x)->bool: return str(x).strip().lower() in {"true","1","yes"}


def ci(values:np.ndarray,rng:np.random.Generator)->tuple[float,float,float,int]:
    x=np.asarray(values,dtype=float); x=x[np.isfinite(x)]; n=len(x)
    if not n: return np.nan,np.nan,np.nan,0
    draws=x[rng.integers(0,n,size=(N_BOOTSTRAP,n))].mean(axis=1)
    return float(x.mean()),float(np.quantile(draws,.025)),float(np.quantile(draws,.975)),n


def summarize_groups(frame:pd.DataFrame,groups:list[str],metrics:list[str])->pd.DataFrame:
    rng=np.random.default_rng(BOOTSTRAP_SEED); rows=[]
    for keys,part in frame.groupby(groups,dropna=False):
        if not isinstance(keys,tuple): keys=(keys,)
        base=dict(zip(groups,keys))
        for metric in metrics:
            mean,lo,hi,n=ci(part[metric].to_numpy(float),rng)
            rows.append({**base,"metric":metric,"mean":mean,"ci_low":lo,"ci_high":hi,"n":n})
    return pd.DataFrame(rows)


def paired(frame:pd.DataFrame,index:list[str],pair_col:str,left:str,right:str,metrics:list[str],groups:list[str])->pd.DataFrame:
    rng=np.random.default_rng(BOOTSTRAP_SEED+1); rows=[]
    for keys,part in frame.groupby(groups,dropna=False):
        if not isinstance(keys,tuple): keys=(keys,)
        base=dict(zip(groups,keys))
        for metric in metrics:
            wide=part.pivot_table(index=index,columns=pair_col,values=metric,aggfunc="first")
            if left not in wide or right not in wide: continue
            diff=(wide[left]-wide[right]).dropna().to_numpy(float); mean,lo,hi,n=ci(diff,rng)
            rows.append({**base,"comparison":f"{left}-{right}","metric":metric,"mean_difference":mean,
                         "ci_low":lo,"ci_high":hi,"n_pairs":n})
    return pd.DataFrame(rows)


def evidence(case:Path,out:Path,arm:str)->pd.DataFrame:
    return pd.read_csv(out/arm/"consensus"/"PHASE_B_CMI_E_EVIDENCE.csv")


def score_a(split:str)->tuple[pd.DataFrame,pd.DataFrame,pd.DataFrame]:
    rows=[]; manifest=pd.read_csv(DATA/"A"/split/"seed_manifest.csv")
    for cfg in manifest.itertuples(index=False):
        case=DATA/"A"/split/cfg.case_id; truth=pd.read_csv(case/"TRUTH_RELATIONS.csv")
        for arm in ("full","no_env"):
            pred=evidence(case,RESULTS/"A"/split/cfg.case_id,arm)
            m=truth.merge(pred,on=["source_root","receiver_root"],how="left",suffixes=("_truth",""))
            called=m.is_called.map(as_bool); sign=np.sign(m.raw_monotone_statistic.fillna(0).to_numpy())
            label=m.truth_label.to_numpy(); true_pos=label!="none"; sign_ok=((label=="promotion")&(sign>0))|((label=="inhibition")&(sign<0))
            tp=int(np.sum(called&true_pos&sign_ok)); fp=int(np.sum(called&((~true_pos)|(~sign_ok)))); fn=int(np.sum(true_pos&(~(called&sign_ok))))
            precision=tp/(tp+fp) if tp+fp else np.nan; recall=tp/(tp+fn) if tp+fn else np.nan
            f1=2*precision*recall/(precision+recall) if np.isfinite(precision) and precision+recall else (0.0 if np.isfinite(precision) else np.nan)
            wrong=int(np.sum(called&true_pos&(~sign_ok))); called_true=int(np.sum(called&true_pos))
            rows.append({"case_id":cfg.case_id,"arm":arm,"environment":cfg.environment,"effect_level":cfg.effect_level,
                         "sign_config":cfg.sign_config,"seed":cfg.seed,"promotion_recall":float(np.any(called&(label=="promotion")&(sign>0))),
                         "inhibition_recall":float(np.any(called&(label=="inhibition")&(sign<0))),"precision":precision,"recall":recall,
                         "F1":f1,"FPR":float(np.sum(called&(label=="none"))/max(np.sum(label=="none"),1)),
                         "wrong_sign_rate":wrong/called_true if called_true else np.nan,"n_calls":int(called.sum()),"tp":tp,"fp":fp,"fn":fn})
    per=pd.DataFrame(rows); metrics=["promotion_recall","inhibition_recall","precision","F1","FPR","wrong_sign_rate"]
    summary=summarize_groups(per,["environment","effect_level","arm"],metrics)
    intervals=paired(per,["case_id"],"arm","full","no_env",metrics,["environment","effect_level"])
    return per,summary,intervals


def tokens(x)->set[str]:
    if pd.isna(x): return set()
    return {v for v in str(x).split(";") if v and v!="nan"}


def b_row(cfg,method:str,truth:pd.Series,pred:pd.Series,event_truth:set[str])->dict:
    called=as_bool(pred.get("is_called",False)); raw=float(pred.get("raw_monotone_statistic",0)); sign_ok=(truth.truth_label=="promotion" and raw>0) or (truth.truth_label=="inhibition" and raw<0)
    truth_primary=truth.truth_label!="none"; primary_correct=bool(called and truth_primary and sign_ok)
    collision=bool(called and str(pred.get("event_type"))=="collision_convergence")
    localized=tokens(pred.get("localized_support_cell_ids",np.nan)); inter=len(localized&event_truth)
    return {"case_id":cfg.case_id,"scenario":cfg.scenario,"effect_level":cfg.effect_level,"seed":cfg.seed,"method":method,
            "truth_primary":float(truth_primary),"truth_signature":float(bool(truth.truth_signature)),"primary_called":float(called),
            "primary_correct":float(primary_correct),"primary_recall":float(primary_correct) if truth_primary else np.nan,
            "primary_precision":float(primary_correct) if called else np.nan,"collision_called":float(collision),
            "collision_recall":float(collision) if bool(truth.truth_signature) else np.nan,
            "conditional_signature_recall":float(collision) if bool(truth.truth_signature) and primary_correct else np.nan,
            "collision_precision":float(bool(truth.truth_signature)) if collision else np.nan,
            "collision_FPR":float(collision) if not bool(truth.truth_signature) else np.nan,
            "branch_accuracy":float(str(pred.get("affected_branch"))==str(truth.affected_branch)) if called and truth_primary else np.nan,
            "event_cell_precision":inter/len(localized) if localized else np.nan,
            "event_cell_recall":inter/len(event_truth) if event_truth else np.nan,
            "event_cell_F1":(2*inter/(len(localized)+len(event_truth))) if localized and event_truth else np.nan}


def score_b(split:str)->tuple[pd.DataFrame,pd.DataFrame,pd.DataFrame]:
    rows=[]; manifest=pd.read_csv(DATA/"B"/split/"seed_manifest.csv")
    for cfg in manifest.itertuples(index=False):
        case=DATA/"B"/split/cfg.case_id; truth=pd.read_csv(case/"TRUTH_RELATIONS.csv"); target=truth[(truth.source_root=="S")&(truth.receiver_root=="R")].iloc[0]
        event_truth=set(pd.read_csv(case/"TRUTH_EVENT_CELLS.csv").cell_id.astype(str))
        for arm in ("full","no_env"):
            e=evidence(case,RESULTS/"B"/split/cfg.case_id,arm); p=e[(e.source_root=="S")&(e.receiver_root=="R")].iloc[0]
            rows.append(b_row(cfg,arm,target,p,event_truth))
            if arm=="full":
                primary=p.copy(); primary["event_type"]="inhibition" if float(p.raw_monotone_statistic)<0 else "promotion"
                rows.append(b_row(cfg,"primary_only",target,primary,event_truth))
                spatial=p.copy(); spatial["is_called"]=True; spatial["event_type"]="promotion"; spatial["affected_branch"]="b1"; spatial["localized_support_cell_ids"]=""
                rows.append(b_row(cfg,"spatial_proximity",target,spatial,event_truth))
    per=pd.DataFrame(rows); metrics=["primary_recall","primary_precision","collision_recall","conditional_signature_recall","collision_precision","collision_FPR","branch_accuracy","event_cell_precision","event_cell_recall","event_cell_F1"]
    summary=summarize_groups(per,["scenario","effect_level","method"],metrics)
    intervals=paired(per,["case_id"],"method","full","no_env",metrics,["scenario","effect_level"])
    return per,summary,intervals


def edge_set(frame:pd.DataFrame)->set[tuple[str,str,str]]:
    sc="source_name" if "source_name" in frame else "source"; tc="target_name" if "target_name" in frame else "target"
    return {(str(r.root_id),*sorted((str(getattr(r,sc)),str(getattr(r,tc))))) for r in frame.itertuples(index=False)}


def prf(truth:set,pred:set)->tuple[float,float,float]:
    n=len(truth&pred); p=n/len(pred) if pred else (1.0 if not truth else 0.0); r=n/len(truth) if truth else 1.0
    return p,r,2*p*r/(p+r) if p+r else 0.0


def topology_detail(edges:pd.DataFrame,nodes:pd.DataFrame,truth_edges:pd.DataFrame)->tuple[float,float,bool,bool]:
    aris=[]; rhos=[]; connected=True; acyclic=True
    for root,npart in nodes.groupby("root_id"):
        anchor=int(npart[npart.is_root.astype(bool)].iloc[0].node_id); names=dict(zip(npart.node_id.astype(int),npart.unit_id.astype(str)))
        pred_part=edges[edges.root_id.astype(str).eq(str(root))]; gp=nx.Graph(pred_part[["source","target"]].astype(int).itertuples(index=False,name=None))
        tpart=truth_edges[truth_edges.root_id.astype(str).eq(str(root))]; inv={v:k for k,v in names.items()}; gt=nx.Graph((inv[str(a)],inv[str(b)]) for a,b in tpart[["source","target"]].itertuples(index=False,name=None))
        connected &= gp.number_of_nodes()==len(npart) and nx.is_connected(gp); acyclic &= nx.is_tree(gp)
        if not (anchor in gp and anchor in gt): continue
        def labels(g):
            out={anchor:"root"}
            for node in g.nodes:
                if node==anchor: continue
                path=nx.shortest_path(g,anchor,node); out[node]=str(path[1])
            return out
        lp,lt=labels(gp),labels(gt); common=sorted(set(lp)&set(lt)); aris.append(adjusted_rand_score([lt[x] for x in common],[lp[x] for x in common]))
        dp=nx.single_source_shortest_path_length(gp,anchor); dt=nx.single_source_shortest_path_length(gt,anchor); common=sorted(set(dp)&set(dt))
        rho=spearmanr([dt[x] for x in common],[dp[x] for x in common]).statistic; rhos.append(float(rho) if np.isfinite(rho) else 0.0)
    return float(np.mean(aris)),float(np.mean(rhos)),bool(connected),bool(acyclic)


def score_c(split:str)->tuple[pd.DataFrame,pd.DataFrame,pd.DataFrame]:
    rows=[]; manifest=pd.read_csv(DATA/"C"/split/"seed_manifest.csv")
    for cfg in manifest.itertuples(index=False):
        case=DATA/"C"/split/cfg.case_id; out=RESULTS/"C"/split/cfg.case_id; nodes=pd.read_csv(case/"phase_a/T0_STATE_NODE_ASSIGNMENTS.csv")
        baseline=pd.read_csv(case/"phase_a/T0_FINE_TRAJECTORY_EDGES.csv"); truth_df=pd.read_csv(case/"event/truth/TRUE_T1_EDGES.csv"); truth=edge_set(truth_df); base=edge_set(baseline)
        local=pd.read_csv(out/"local_cost_only/LOCAL_COST_ONLY_EDGES.csv"); full=pd.read_csv(out/"full_refinement/M5_T1_FULL_INFERRED_RELATION_REFINED.csv")
        oracle_all=pd.read_csv(out/"oracle_refinement/PHASE_C_REFINED_EDGE_SENSITIVITY.csv"); oracle=oracle_all[np.isclose(oracle_all.gamma.astype(float),.35)].copy()
        methods={"baseline":baseline,"local_cost_only":local,"full_morph":full,"oracle_relation":oracle}
        should_correct=cfg.scenario in {"recoverable_error","ambiguous_error"}; should_abstain=cfg.scenario in {"correct_tree","no_relation_error","ineligible_relation","no_legal_candidate"}
        for method,frame in methods.items():
            pred=edge_set(frame); ep,er,ef=prf(truth,pred); ari,rho,connected,acyclic=topology_detail(frame,nodes,truth_df)
            added=pred-base; removed=base-pred; correct_added=len(added&(truth-base)); correct_removed=len(removed&(base-truth)); correct_swap=bool(correct_added and correct_removed)
            rows.append({"case_id":cfg.case_id,"scenario":cfg.scenario,"seed":cfg.seed,"method":method,"edge_precision":ep,"edge_recall":er,"edge_F1":ef,
                         "branch_ARI":ari,"pseudotime_spearman":rho,"correction_recall":float(correct_swap) if should_correct else np.nan,
                         "swap_precision":(min(correct_added,correct_removed)/max(len(added),len(removed))) if added or removed else np.nan,
                         "false_modification_rate":float(bool(added or removed)) if should_abstain else np.nan,"n_added":len(added),"n_removed":len(removed),
                         "candidate_legal":float(frame.candidate_legal.map(as_bool).all()) if "candidate_legal" in frame else 1.0,
                         "connected":float(connected),"acyclic":float(acyclic),"structural_integrity":float(connected and acyclic)})
    per=pd.DataFrame(rows); metrics=["edge_F1","branch_ARI","pseudotime_spearman","correction_recall","swap_precision","false_modification_rate","structural_integrity"]
    summary=summarize_groups(per,["scenario","method"],metrics)
    rng=np.random.default_rng(BOOTSTRAP_SEED+2); intervals=[]
    for scenario,part in per.groupby("scenario"):
        for method in ("local_cost_only","full_morph","oracle_relation"):
            for metric in metrics:
                w=part.pivot(index="case_id",columns="method",values=metric)
                if method not in w or "baseline" not in w: continue
                mean,lo,hi,n=ci((w[method]-w["baseline"]).dropna().to_numpy(float),rng)
                intervals.append({"scenario":scenario,"comparison":f"{method}-baseline","metric":metric,"mean_difference":mean,"ci_low":lo,"ci_high":hi,"n_pairs":n})
    return per,summary,pd.DataFrame(intervals)


def plots(experiment:str,summary:pd.DataFrame,out:Path)->None:
    out.mkdir(parents=True,exist_ok=True); sns.set_theme(style="whitegrid",context="talk")
    if experiment=="A": x,hue,metrics="environment","arm",["promotion_recall","inhibition_recall","F1","FPR","wrong_sign_rate"]
    elif experiment=="B": x,hue,metrics="scenario","method",["primary_recall","collision_recall","collision_FPR","branch_accuracy"]
    else: x,hue,metrics="scenario","method",["edge_F1","branch_ARI","pseudotime_spearman","correction_recall","false_modification_rate"]
    fig,axes=plt.subplots(len(metrics),1,figsize=(14,4.2*len(metrics)),constrained_layout=True)
    for ax,metric in zip(np.atleast_1d(axes),metrics):
        part=summary[summary.metric.eq(metric)].copy(); sns.barplot(data=part,x=x,y="mean",hue=hue,errorbar=None,ax=ax)
        ax.set_title(metric); ax.set_ylim(-.05,1.05); ax.tick_params(axis="x",rotation=25); ax.legend(loc="best",fontsize=9)
    fig.savefig(out/f"experiment_{experiment}_metrics.png",dpi=220); plt.close(fig)


def main()->None:
    p=argparse.ArgumentParser(); p.add_argument("--experiment",choices=list("ABC"),required=True); p.add_argument("--split",choices=["pilot","formal"],required=True); args=p.parse_args()
    if args.experiment=="A": per,summary,intervals=score_a(args.split)
    elif args.experiment=="B": per,summary,intervals=score_b(args.split)
    else: per,summary,intervals=score_c(args.split)
    out=RESULTS/args.experiment/args.split/"summary"; out.mkdir(parents=True,exist_ok=True)
    per.to_csv(out/"per_case_metrics.csv",index=False); summary.to_csv(out/"summary_metrics.csv",index=False); intervals.to_csv(out/"paired_intervals.csv",index=False)
    plots(args.experiment,summary,out/"figures")
    (out/"SUMMARY_STATUS.json").write_text(json.dumps({"experiment":args.experiment,"split":args.split,"n_cases":int(per.case_id.nunique()),
        "bootstrap_replicates":N_BOOTSTRAP,"bootstrap_seed":BOOTSTRAP_SEED,"complete":True},indent=2),encoding="utf-8")
    print(summary.to_string(index=False))


if __name__=="__main__": main()
