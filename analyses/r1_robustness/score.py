"""Common-denominator partial rank inference and molecule-thinning comparisons."""
from refit import OUT, VIEWS, METHODS, THIN, TARGETS, CONFIG, PROTOCOL, sha

import json
from itertools import combinations
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import rankdata, spearmanr
from statsmodels.stats.multitest import multipletests


COVARIATES = ["non_target_nuclear_depth", "nuclear_area", "state_size", "spatial_x", "spatial_y"]
SCALES = CONFIG["inference"]["blocks_um"]


def residuals(values, covariates):
    ranked = rankdata(values, axis=0)
    design = rankdata(covariates, axis=0)
    design = (design - design.mean(0))/np.maximum(design.std(0),1)
    design = np.column_stack([np.ones(len(design)),design])
    r = ranked-design@np.linalg.lstsq(design,ranked,rcond=None)[0]
    z = np.linalg.norm(r,axis=0)
    # A constant or fully residualized column has undefined correlation.
    return np.divide(r,z,out=np.full(r.shape,np.nan),where=z>1e-8)


def bounds(draws):
    valid = draws[np.isfinite(draws)]
    if len(valid)<.95*len(draws):
        return np.nan,np.nan,len(valid)
    return *np.quantile(valid,[.025,.975]),len(valid)


def correct(frame, mask, planned):
    there=frame.index[mask]
    vals=frame.loc[there,"p"].to_numpy()
    p=np.nan_to_num(vals,nan=1)
    q=multipletests(np.r_[p,np.ones(max(0,planned-len(p)))],method="fdr_by")[1][:len(p)]
    frame.loc[there,"q_BY"]=np.where(np.isfinite(vals),q,np.nan)


def block_calculations(joined, methods, responses, scale):
    coords=joined.loc[:,["spatial_x","spatial_y"]].to_numpy()
    loc=np.floor(coords/scale).astype(int)
    _,block=np.unique(loc,axis=0,return_inverse=True)
    k=int(block.max())+1
    values=joined[methods+responses].to_numpy()
    cov=joined[COVARIATES].to_numpy()
    m=len(methods)
    z=residuals(values,cov)
    r=z[:,:m].T@z[:,m:]
    p=np.full(r.shape,np.nan)
    draws=np.full((1999,*r.shape),np.nan)
    if k>=12:
        signs=np.random.default_rng(202615200+scale).choice([-1,1],size=(9999,k))
        products=(z[:,:m,None]*z[:,None,m:]).reshape(len(z),-1)
        sums=np.zeros((k,products.shape[1]))
        np.add.at(sums,block,products)
        p=((1+(np.abs(signs@sums)>=np.abs(sums.sum(0))-1e-14).sum(0))/10000).reshape(r.shape)
        p[np.isnan(r)]=np.nan
        memberships=[np.flatnonzero(block==i) for i in range(k)]
        rng=np.random.default_rng(202625200+scale)
        for i, sample in enumerate(rng.integers(k,size=(len(draws),k))):
            ix=np.concatenate([memberships[j] for j in sample])
            boot=residuals(values[ix],cov[ix])
            draws[i]=boot[:,:m].T@boot[:,m:]
    return r,p,draws,k


def read_order(view,trial):
    return pd.read_csv(OUT/"fits"/view/str(trial)/"state_pseudotime.csv").set_index("node_id")[METHODS]


def associations(cov):
    table=[]; delta=[]; coverage=[]; per_state=[]
    y=cov.copy()
    for gene in TARGETS:
        y[f"drop_{gene}"]=y[[g for g in TARGETS if g!=gene]].mean(axis=1)
        y[f"gene_{gene}"]=y[gene]
    responses=["programme",*[f"gene_{g}" for g in TARGETS],*[f"drop_{g}" for g in TARGETS]]
    for view in VIEWS:
        order=read_order(view,"full")
        present=order.notna().sum()
        failed=present[present<20].index.tolist()
        joint=order.notna().all(axis=1)
        complete=not failed and joint.sum()>=20
        for method in METHODS:
            coverage.append(dict(view=view,method=method,covered=int(present[method]),offered=439,
                                 common_n=int(joint.sum()),comparison_status="COMPLETE" if complete else "INCOMPLETE"))
        annotated=order.join(y[COVARIATES+responses]).assign(view=view,in_all_four=joint)
        for scale in SCALES:
            annotated[f"block_{scale}"]=(np.floor(annotated.spatial_x/scale).astype(int).astype(str)+"_"+
                                             np.floor(annotated.spatial_y/scale).astype(int).astype(str))
        per_state.append(annotated.reset_index())
        if complete:
            groups=[(annotated.loc[joint],METHODS,"joint_four_method")]
        else:
            groups=[(annotated.loc[order[method].notna()],[method],"own_method_incomplete_comparison")
                    for method in METHODS if present[method]>=20]
        for joined, methods, scope in groups:
            for scale in SCALES:
                rho,p,draws,k=block_calculations(joined,methods,responses,scale)
                for j, method in enumerate(methods):
                    for s, response in enumerate(responses):
                        lo,hi,n=bounds(draws[:,j,s])
                        table.append(dict(view=view,method=method,response=response,n_states=len(joined),scope=scope,
                                          scale_um=scale,n_blocks=k,rho=rho[j,s],p=p[j,s],
                                          ci_low=lo,ci_high=hi,valid_bootstrap=n,
                                          same_sign_as_full_programme=(np.sign(rho[j,s])==np.sign(rho[j,0]))))
                if complete:
                    for j, competitor in enumerate(methods[1:],start=1):
                        for s,response in enumerate(responses):
                            lo,hi,n=bounds(draws[:,0,s]-draws[:,j,s])
                            delta.append(dict(view=view,competitor=competitor,response=response,scale_um=scale,
                                              n_states=len(joined),n_blocks=k,delta_rho=rho[0,s]-rho[j,s],
                                              ci_low=lo,ci_high=hi,valid_bootstrap=n))
    pd.concat(per_state,ignore_index=True).to_csv(OUT/"unthinned_state_results.csv",index=False)
    pd.DataFrame(coverage).to_csv(OUT/"refit_coverage.csv",index=False)
    metrics=pd.DataFrame(table)
    if metrics.empty:
        raise RuntimeError("No estimable method fits")
    primary=metrics.response.eq("programme")
    correct(metrics,primary,24)
    correct(metrics,~primary,288)
    contrasts=pd.DataFrame(delta)
    metrics.loc[primary].to_csv(OUT/"four_method_partial_spearman.csv",index=False)
    metrics.loc[~primary].to_csv(OUT/"per_gene_and_leave_one_out.csv",index=False)
    contrasts.to_csv(OUT/"paired_method_differences.csv",index=False)
    print(metrics.loc[primary].to_string(index=False),flush=True)


def edge_set(path):
    if not path.exists():
        return None
    g=sparse.load_npz(path).tocsr()
    g.eliminate_zeros()
    upper=sparse.triu(g.maximum(g.T),k=1,format="coo")
    return set(zip(upper.row,upper.col))


def jaccard(a,b):
    return len(a & b)/len(a | b) if a|b else np.nan


def rank_stability(full,thin,cov,method,ids):
    if len(ids)<20:
        return np.nan,np.nan
    x=full.loc[ids,method].to_numpy()
    y=thin.loc[ids,method].to_numpy()
    res=residuals(np.column_stack([x,y]),cov.loc[ids,COVARIATES].to_numpy())
    return spearmanr(x,y).statistic,float(res[:,0]@res[:,1])


def thinning(cov):
    rows=[]; status=[]; seeded_states=[]
    graph_names=dict(zip(METHODS,["MORPH_candidates","DPT_candidates","DPT_candidates","Palantir_candidates"]))
    for view in VIEWS:
        full=read_order(view,"full")
        full_dir=OUT/"fits"/view/"full"
        full_edges={m:edge_set(full_dir/f"{graph_names[m]}.npz") for m in METHODS}
        for trial in ["full",*THIN]:
            directory=OUT/"fits"/view/str(trial)
            if not(directory/"COMPLETE.json").exists():
                status.append(pd.DataFrame([dict(view=view,trial=trial,method=m,stage="ranking",status="FAILED",
                                                 detail="Fit did not produce checkpoint") for m in METHODS]))
                continue
            status.append(pd.read_csv(directory/"status.csv").assign(view=view,trial=trial))
            if trial=="full":
                continue
            thin=read_order(view,trial)
            joint_idx=full.index[full.notna().all(axis=1)&thin.notna().all(axis=1)]
            info=json.loads((directory/"COMPLETE.json").read_text(encoding="utf-8"))
            seeded_states.append(thin.reset_index().assign(view=view,seed=trial,in_joint_intersection=thin.index.isin(joint_idx)))
            for method in METHODS:
                x=set(full[method].dropna().index)
                y=set(thin[method].dropna().index)
                ix=sorted(x&y)
                raw,partial=rank_stability(full,thin,cov,method,ix)
                common,common_partial=rank_stability(full,thin,cov,method,joint_idx)
                a,b=full_edges[method],edge_set(directory/f"{graph_names[method]}.npz")
                ga,lo,edge_j=(len(b-a),len(a-b),jaccard(a,b)) if a is not None and b is not None else (np.nan,)*3
                rows.append(dict(view=view,seed=trial,method=method,fit_usable=len(y)>=20,rank_comparable=len(ix)>=20,
                                 n_full=len(x),n_thinned=len(y),offered=439,coverage=len(y)/439,
                                 own_intersection=len(ix),joint_intersection=len(joint_idx),coverage_jaccard=jaccard(x,y),
                                 rho_own=raw,partial_rho_own=partial,rho_joint=common,partial_rho_joint=common_partial,
                                 edges_full=len(a) if a is not None else np.nan,edges_thinned=len(b) if b is not None else np.nan,
                                 gained_edges=ga,lost_edges=lo,edge_jaccard=edge_j,
                                 realized_retention=info["retained_total"]/info["original_total"]))
    detail=pd.DataFrame(rows)
    detail.to_csv(OUT/"thinning_each_seed.csv",index=False)
    pd.concat(status,ignore_index=True).to_csv(OUT/"fit_status.csv",index=False)
    if detail.empty:
        return
    pd.concat(seeded_states,ignore_index=True).to_csv(OUT/"thinned_state_results.csv",index=False)
    summaries=[]; paired=[]
    keys=["rho_own","rho_joint","partial_rho_own","partial_rho_joint","coverage","coverage_jaccard","edge_jaccard"]
    for view,v in detail.groupby("view"):
        for key in keys:
            mat=v.pivot(index="seed",columns="method",values=key).reindex(THIN)
            for method in METHODS:
                s=mat[method].dropna().to_numpy()
                rng=np.random.default_rng(202635200)
                q=np.quantile(s[rng.integers(len(s),size=(1999,len(s)))].mean(1),[.025,.975]) if len(s)>=2 else [np.nan,np.nan]
                summaries.append(dict(view=view,method=method,metric=key,expected=len(THIN),valid=len(s),
                                      mean=s.mean() if len(s) else np.nan,min=min(s,default=np.nan),
                                      max=max(s,default=np.nan),ci_low=q[0],ci_high=q[1]))
            for method in METHODS[1:]:
                s=(mat["MORPH"]-mat[method]).dropna().to_numpy()
                rng=np.random.default_rng(202635200)
                q=np.quantile(s[rng.integers(len(s),size=(1999,len(s)))].mean(1),[.025,.975]) if len(s)>=2 else [np.nan,np.nan]
                paired.append(dict(view=view,competitor=method,metric=key,expected=len(THIN),paired_seeds=len(s),
                                   mean_delta=s.mean() if len(s) else np.nan,ci_low=q[0],ci_high=q[1]))
    pd.DataFrame(summaries).to_csv(OUT/"thinning_summary.csv",index=False)
    pd.DataFrame(paired).to_csv(OUT/"thinning_paired_differences.csv",index=False)


if __name__=="__main__":
    assert sha(PROTOCOL)==(OUT/"LOCKED_PROTOCOL.sha256").read_text().strip()
    cov=pd.read_csv(OUT/"state_outcomes_covariates.csv").set_index("node_id")
    associations(cov)
    thinning(cov)
