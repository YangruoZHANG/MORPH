"""Controlled calibration and read-only provenance of two v70 contact candidates."""
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
import hashlib
from pathlib import Path

import anndata as ad
import networkx as nx
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.spatial import cKDTree
from scipy.stats import rankdata
from statsmodels.stats.multitest import multipletests

OUT=Path(__file__).resolve().parent
REPO=OUT.parents[1]
FINAL=REPO/"SUBMISSION_FINAL"
PACK=FINAL/"modules/MAIN_CrossTree_Contact_Reproducible"
FROZEN=FINAL/"outputs/Count_spatial_agreement_states_v70_20261025/ensemble"
NUC=FINAL/"outputs/Original_nuclear_molecule_audit_v46_20261024/NUCLEAR_Q20_ORIGINAL_CELL_GENE_ORDER.npz"
HIST=REPO/"NicheForest_v7_8_0_relation_aware_FROZEN_reproduction_bundle/outputs"
SCHEMES=["clean","measured_environment","noisy_environment","omitted_component"]
PROGRAMS={"E1":("SECRETORY_B",1),"E2":("T_CYTOTOXIC",-1)}


def design(c,n):
    z=rankdata(c,axis=0)
    z=(z-z.mean(0))/np.maximum(z.std(0),1)
    return np.column_stack([np.ones(n),z])


def effect(x,y,c,block,signs,ci_seed=None):
    xy=np.column_stack([x,y])
    def residual(ix):
        z=rankdata(xy[ix],axis=0)
        d=design(c[ix],len(ix))
        r=z-d@np.linalg.lstsq(d,z,rcond=None)[0]
        norm=np.linalg.norm(r,axis=0)
        if np.min(norm)<1e-9:
            return None
        return r/norm
    k=int(block.max())+1
    result=dict(n=len(xy),n_blocks=k,r=np.nan,p=np.nan,ci_low=np.nan,ci_high=np.nan,bootstrap_valid=0)
    if k<12:
        return result
    z=residual(np.arange(len(xy)))
    if z is None:
        return result
    score=np.bincount(block,weights=z[:,0]*z[:,1])
    r=score.sum()
    result.update(r=r,p=(1+(np.abs(signs@score)>=abs(r)-1e-14).sum())/(len(signs)+1))
    if ci_seed is not None:
        groups=[np.flatnonzero(block==j) for j in range(k)]
        rng=np.random.default_rng(ci_seed)
        values=[]
        for draw in rng.integers(k,size=(1999,k)):
            rr=residual(np.concatenate([groups[i] for i in draw]))
            if rr is not None:
                values.append(rr[:,0]@rr[:,1])
        result["bootstrap_valid"]=len(values)
        if len(values)>=1900:
            result["ci_low"],result["ci_high"]=np.quantile(values,[.025,.975])
    return result


def bh(p):
    p=np.asarray(p,float)
    return np.where(np.isfinite(p),multipletests(np.where(np.isfinite(p),p,1.),method="fdr_bh")[1],np.nan)


def simulate():
    rows=[]; params=[]
    beta=np.array([.45,-.45,.65,-.65,0,0,0,0])
    coords=(np.indices((6,6)).reshape(2,-1).T+.5)/6
    block=np.repeat(np.arange(36),10)
    for j,scenario in enumerate(SCHEMES):
        for rep in range(120):
            seed=811240000+j*120+rep
            params.append((scenario,rep,seed))
            rng=np.random.default_rng(seed)
            xy=coords[block]+rng.uniform(-.06,.06,(len(block),2))
            env=(rng.normal(0,1,36)[block]+.8*np.sin(3*np.pi*xy[:,0])-.6*xy[:,1])
            omitted=rng.normal(0,1,36)[block]+.4*rng.normal(size=len(block))
            e=env+.95*rng.normal(size=len(block)) if j==2 else env
            signs=rng.choice([-1,1],size=(3999,36))
            support=np.column_stack([xy,e])
            for edge,b in enumerate(beta):
                polarity=1 if edge%2==0 else -1
                env_loading=0 if j==0 else 1.15
                hidden_loading=.85 if j==3 else 0
                x=env_loading*env+hidden_loading*omitted+rng.normal(size=len(block))
                y=b*x+polarity*(env_loading*env+hidden_loading*omitted)
                y=y+rng.normal(0,.65,36)[block]+rng.normal(size=len(block))
                for mode,c in [("unadjusted",np.empty((len(block),0))),("adjusted",support)]:
                    rows.append(dict(scenario=scenario,rep=rep,seed=seed,edge_id=edge,true_beta=b,mode=mode,
                                     source_root=f"R{edge//2}",receiver_root=f"R{(edge//2+1) % 4}",
                                     programme=f"programme_{edge%2}",**effect(x,y,c,block,signs)))
    pd.DataFrame(params,columns=["scenario","rep","seed"]).to_csv(OUT/"simulation_seed_manifest.csv",index=False)
    d=pd.DataFrame(rows)
    assert len(d)==7680
    d["q"]=d.groupby(["scenario","rep","mode"]).p.transform(bh)
    assert np.isfinite(d.q).all()
    d["called"]=d.q<=.05
    d["correct_sign"]=np.sign(d.r)==np.sign(d.true_beta)
    d.to_csv(OUT/"simulation_all_relation_tests.csv",index=False)
    out=[]
    for key,g in d.groupby(["scenario","rep","mode"]):
        nonzero=g.true_beta.ne(0);null=~nonzero
        out.append(dict(zip(["scenario","rep","mode"],key),fpr=g.loc[null,"called"].mean(),
                        tpr=g.loc[nonzero,"called"].mean(),
                        signed_tpr=(g.called&g.correct_sign)[nonzero].mean(),
                        positive_tpr=(g.called&g.correct_sign)[g.true_beta.gt(0)].mean(),
                        negative_tpr=(g.called&g.correct_sign)[g.true_beta.lt(0)].mean(),
                        wrong_sign=(g.called&~g.correct_sign)[nonzero].mean()))
    detail=pd.DataFrame(out)
    detail.to_csv(OUT/"simulation_per_case.csv",index=False)
    out=[]
    for scenario,g in detail.groupby("scenario"):
        for metric in ["fpr","tpr","signed_tpr","positive_tpr","negative_tpr","wrong_sign"]:
            w=g.pivot(index="rep",columns="mode",values=metric)
            assert len(w)==120
            a=w.unadjusted.to_numpy();b=w.adjusted.to_numpy();delta=b-a
            ix=np.random.default_rng(811249900).integers(len(w),size=(5000,len(w)))
            low,high=np.quantile(delta[ix].mean(1),[.025,.975])
            out.append(dict(scenario=scenario,metric=metric,n_cases=len(w),unadjusted=a.mean(),adjusted=b.mean(),
                            adjusted_minus_unadjusted=delta.mean(),delta_ci_low=low,delta_ci_high=high,
                            test_opportunities=len(w)*(2 if metric in ["positive_tpr","negative_tpr"] else 4)))
    pd.DataFrame(out).to_csv(OUT/"simulation_paired_summary.csv",index=False)


def dense(x,i,gidx):
    return x[i,:][:,gidx].toarray()


def branch(root,identity,node,principal,aux):
    geom=FROZEN/"WholeCell"/f"{root}_{identity}"
    nd=pd.read_csv(geom/"FULL_STATE_NODES.csv").set_index("node_id")
    ed=pd.read_csv(geom/"FULL_STATE_EDGES.csv")
    g=nx.from_pandas_edgelist(ed,"source","target",create_using=nx.DiGraph())
    g.add_nodes_from(nd.index)
    assert nx.is_directed_acyclic_graph(g) and g.in_degree(node)<=1
    routes=[nx.shortest_path(g,r,node) for r in nd.index[nd.is_source_state] if nx.has_path(g,r,node)]
    assert len(routes)==1
    path=routes[0]
    first=next(((u,v) for u,v in zip(path,path[1:]) if g.out_degree(u)>1),None)
    incident=lambda frame:frame.loc[frame.root_id.eq(root)&frame.identity.eq(identity)&
                                    (frame.source.eq(node)|frame.target.eq(node))]
    p=incident(principal);a=incident(aux)
    return dict(unit_id=nd.loc[node,"unit_id"],pseudotime=nd.loc[node,"pseudotime"],source_state=path[0],
                parent_state=path[-2] if len(path)>1 else None,first_split_branch=f"{first[0]}->{first[1]}" if first else "trunk",
                root_to_endpoint=";".join(map(str,path)),downstream_states=len(nx.descendants(g,node)),
                shown_principal_edges=";".join(f"{x.source}->{x.target}" for x in p.itertuples()),
                shown_contact_support_edges=";".join(f"{x.source}->{x.target}" for x in a.itertuples()))


def real():
    displayed=pd.read_csv(PACK/"results/displayed_contacts.csv")
    all_contacts=pd.read_csv(PACK/"results/all_contact_candidates.csv")
    x=ad.read_h5ad(PACK/"inputs/raw_counts.h5ad")
    counts=sparse.csr_matrix(x.X)
    nuc=sparse.load_npz(NUC).tocsr()
    assert nuc.shape==counts.shape
    genes=pd.Index(x.var_names)
    obs=pd.read_csv(PACK/"inputs/cells.csv").sort_values("raw_row")
    assert np.array_equal(obs.raw_row,np.arange(len(obs))) and len(obs)==len(x)
    assert np.array_equal(x.obs_names.astype(str).str.replace("CELL_","",regex=False),obs.cell_name.astype(str))
    xy=obs[["spatial_x","spatial_y"]].to_numpy()
    membership=pd.read_csv(PACK/"inputs/cell_to_state.csv")
    assert membership.raw_row.is_unique
    byrow=membership.set_index("raw_row")
    pc=pd.read_csv(PACK/"reference/fixed_principal_edges.csv")
    ac=pd.read_csv(PACK/"reference/fixed_contact_location_auxiliary_edges.csv")
    catalog=pd.read_csv(FROZEN/"LOCKED_MECHANISM_AND_REMAINDER_PANEL_CATALOG.csv").set_index("name")
    depth=np.maximum(counts.sum(1).A1,1)
    median=np.median(depth)
    tissue=cKDTree(xy)
    cats=pd.Categorical(obs.identity.fillna("Unknown"))
    categories=cats.categories
    records=[];endpoints=[];allstates=[]

    for e in displayed.itertuples():
        event=e.event
        prog,expected=PROGRAMS[event]
        target_genes=catalog.loc[prog,"nonidentity_score_genes"].split(";")
        ids=genes.get_indexer(target_genes)
        lig,rec=genes.get_indexer([e.ligand,e.receptor])
        assert (ids>=0).all() and min(lig,rec)>=0 and not set(ids)&{lig,rec}
        loc={}
        for side,root,identity,rawrow in [("source",e.source_root,e.source_identity,e.source_raw_row),
                                         ("receiver",e.target_root,e.target_identity,e.target_raw_row)]:
            node=int(byrow.at[rawrow,"unit_node_id"])
            end=branch(root,identity,node,pc,ac)
            endpoints.append(dict(event=event,side=side,root=root,identity=identity,raw_row=rawrow,
                                  cell_name=obs.cell_name.iloc[rawrow],state_id=node,**end))
            cohort=pd.read_csv(PACK/f"inputs/cohorts/{root}_{identity}.csv").set_index("node_id")
            rows=membership.loc[membership.unit_node_id.isin(cohort.index),["raw_row","unit_node_id"]]
            loc[side]=(cohort,rows.raw_row.to_numpy(int),rows.unit_node_id.to_numpy(int))
        target,tr,state=loc["receiver"]
        _,sr,_=loc["source"]
        ligand=np.log1p(dense(counts,sr,[lig]).ravel()/depth[sr]*median)
        receptor=np.log1p(dense(counts,tr,[rec]).ravel()/depth[tr]*median)
        source_tree=cKDTree(xy[sr])
        pairs=source_tree.sparse_distance_matrix(cKDTree(xy[tr]),60,output_type="coo_matrix")
        weight=np.exp(-.5*(pairs.data/30)**2)
        exposure=receptor*np.bincount(pairs.col,weights=weight*ligand[pairs.row],minlength=len(tr))
        density=np.bincount(pairs.col,weights=weight,minlength=len(tr))
        molecular=dense(nuc,tr,ids)
        nd=np.maximum(nuc[tr].sum(1).A1-molecular.sum(1),1)
        z=np.log1p(molecular/nd[:,None]*np.median(nd))
        z=(z-z.mean(0))/np.maximum(z.std(0),1e-12)
        nb=tissue.query_ball_point(xy[tr],100)
        mix=np.asarray([np.bincount(cats.codes[i],minlength=len(categories))/len(i) for i in nb])
        v=pd.DataFrame(dict(node_id=state,exposure=exposure,source_density=density,receptor=receptor,
                            programme=z.mean(1),nuclear_depth=np.log1p(nd)))
        for i,k in enumerate(categories):
            v[f"fraction_{k}"]=mix[:,i]
        for i,gene in enumerate(target_genes):
            v[f"z_{gene}"]=z[:,i]
        unit=v.groupby("node_id").mean().join(target[["spatial_x","spatial_y","n_raw_cells","pseudotime"]],validate="one_to_one")
        assert len(unit)==len(target) and v.groupby("node_id").size().eq(unit.n_raw_cells).all()
        cols=["spatial_x","spatial_y","nuclear_depth","n_raw_cells","source_density","receptor"]
        cols += [c for c in unit if c.startswith("fraction_")]
        for scale in [250,500,750]:
            _,b=np.unique(np.floor(unit[["spatial_x","spatial_y"]].to_numpy()/scale).astype(int),axis=0,return_inverse=True)
            signs=np.random.default_rng(811249100+scale).choice([-1,1],size=(3999,int(b.max())+1))
            unit[f"block_{scale}"]=b
            for mode,c in [("unadjusted",np.empty((len(unit),0))),("adjusted",unit[cols].to_numpy())]:
                detail=effect(unit.exposure.to_numpy(),unit.programme.to_numpy(),c,b,signs,811249200+scale)
                records.append(dict(event=event,programme=prog,programme_genes=";".join(target_genes),
                                    expected_sign=expected,scale_um=scale,mode=mode,n_exposed_states=int(unit.exposure.gt(0).sum()),
                                    n_receiver_cells=len(tr),n_source_cells=len(sr),**detail))
        allstates.append(unit.reset_index().assign(event=event))
    pd.DataFrame(endpoints).to_csv(OUT/"main_displayed_contact_branches.csv",index=False)
    events=displayed.merge(all_contacts.groupby("event").size().rename("n_descriptive_contact_pairs"),on="event")
    events["formal_r"]=np.nan
    events["formal_q"]=np.nan
    events.to_csv(OUT/"main_displayed_contact_evidence.csv",index=False)
    t=pd.DataFrame(records)
    t["q_across_all_scales"]=t.groupby("mode").p.transform(bh)
    mask=t.scale_um.eq(500)
    t.loc[mask,"q_primary_500"]=t.loc[mask].groupby("mode").p.transform(bh)
    t["sign_agrees_with_hypothesis"]=np.sign(t.r)==t.expected_sign
    t.to_csv(OUT/"main_exploratory_association_tests.csv",index=False)
    pd.concat(allstates,ignore_index=True).to_csv(OUT/"main_receiver_state_inputs.csv",index=False)


def historical():
    a=HIST/"v7_8_0_latent_relation_guided_coupled_reconstruction_freeze_audit/SUPPORTED_RELATION_EDGES_WITH_PROVENANCE.csv"
    b=HIST/"v7_6_1_signed_spatial_functional_relation_reconstruction/ALL7_SIGNED_FUNCTIONAL_RELATIONS.csv"
    x=pd.read_csv(a)
    y=pd.read_csv(b).rename(columns={"receiver_target_program":"receiver_program"})
    for c in ["source_root","receiver_root"]:
        x[c]=x[c].astype(str);y[c]=y[c].astype(str)
    cols=["dataset","source_root","receiver_root","receiver_program","best_source_ligand","best_target_receptor"]
    qcols=["relation_family_q_all7","sign_concordance_q_all7","best_lr_raw_p","best_lr_within_family_bonferroni_p"]
    audit=x.merge(y[cols+qcols],on=cols,how="left",validate="one_to_one")
    audit["beta_is_not_correlation"]=True
    audit.to_csv(OUT/"historical_v780_supported_relations.csv",index=False)
    files=[a,b,NUC,PACK/"inputs/raw_counts.h5ad",PACK/"inputs/cell_to_state.csv",PACK/"inputs/cells.csv",
           PACK/"results/displayed_contacts.csv",PACK/"results/all_contact_candidates.csv",
           PACK/"reference/fixed_principal_edges.csv",PACK/"reference/fixed_contact_location_auxiliary_edges.csv",
           FROZEN/"LOCKED_MECHANISM_AND_REMAINDER_PANEL_CATALOG.csv"]
    for root,identity in sorted({(r[k+"_root"],r[k+"_identity"]) for _,r in pd.read_csv(files[6]).iterrows() for k in ["source","target"]}):
        files.extend([PACK/f"inputs/cohorts/{root}_{identity}.csv",
                      FROZEN/f"WholeCell/{root}_{identity}/FULL_STATE_NODES.csv",
                      FROZEN/f"WholeCell/{root}_{identity}/FULL_STATE_EDGES.csv"])
    for p in files:
        assert p.is_file()
    pd.DataFrame([(p.relative_to(REPO).as_posix(),p.stat().st_size,hashlib.sha256(p.read_bytes()).hexdigest())
                  for p in files],columns=["repo_path","bytes","sha256"]).to_csv(OUT/"source_sha256.csv",index=False)


if __name__=="__main__":
    import sys
    if "simulation" in sys.argv or len(sys.argv)==1:
        simulate()
    if "real" in sys.argv or len(sys.argv)==1:
        real()
    if "historical" in sys.argv or len(sys.argv)==1:
        historical()
