"""Check locked design, source parity, restart outputs and scoring identities."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata

from refit import METHODS, OUT, PROTOCOL, REPO, ROOT, SEED, TARGETS, THIN, VIEWS, sha
from score import COVARIATES, SCALES, edge_set, read_order


def main():
    assert sha(PROTOCOL)==(OUT/"LOCKED_PROTOCOL.sha256").read_text().strip()
    for r in pd.read_csv(OUT/"input_manifest.tsv",sep="\t").itertuples():
        path=REPO/Path(r.path)
        assert path.stat().st_size==r.bytes and sha(path)==r.sha256,r.path
    archive=pd.read_csv(OUT/"historical_morph_replay.csv")
    assert archive.parity.all() and archive.replay_n.tolist()==[438,412]
    assert np.allclose(archive.replay_rho,[.4437137877517679,.5665143313348421],atol=1e-10,rtol=0)
    genes=pd.read_csv(OUT/"feature_roster.csv")
    assert sorted(genes.loc[genes.is_held_out,"gene_symbol"])==TARGETS
    assert genes.used_for_fit.sum()==280
    assert not (genes.used_for_fit & (genes.is_held_out|genes.identity_prior)).any()
    cov=pd.read_csv(OUT/"state_outcomes_covariates.csv").set_index("node_id")
    assert cov.index.is_unique and len(cov)==439 and ROOT in cov.index
    assert not cov[COVARIATES+TARGETS].isna().any().any()
    assert np.allclose(cov.programme,cov[TARGETS].mean(1))
    primary=pd.read_csv(OUT/"four_method_partial_spearman.csv")
    genes=pd.read_csv(OUT/"per_gene_and_leave_one_out.csv")
    assert len(primary)==24 and len(genes)==288
    roots=[]
    edge_audit=[]
    for view in VIEWS:
        for trial in ["full",*THIN]:
            path=OUT/"fits"/view/str(trial)
            manifest=json.loads((path/"COMPLETE.json").read_text())
            assert manifest["protocol_sha256"]==sha(PROTOCOL)
            assert manifest["fixed_algorithm_seed"]==SEED
            assert manifest["training_genes"]==280
            if trial!="full":
                assert manifest["view_stream"]==VIEWS.index(view)
            order=read_order(view,trial)
            assert order.index.equals(cov.index) and order.loc[ROOT].notna().all()
            assert order[METHODS[1]].equals(order[METHODS[2]])
            assert order.loc[ROOT,METHODS[:3]].eq(order[METHODS[:3]].min()).all()
            dpt_edges=edge_set(path/"DPT_candidates.npz")
            palantir_edges=edge_set(path/"Palantir_candidates.npz")
            edge_audit.append(dict(view=view,trial=trial,DPT_edges=len(dpt_edges),Palantir_edges=len(palantir_edges),
                                   differing_undirected_edges=len(dpt_edges^palantir_edges)))
            for method in METHODS:
                roots.append(dict(view=view,trial=trial,method=method,supplied_start=ROOT,
                                  native_min_node=order[method].idxmin(),source_pseudotime=order.at[ROOT,method],
                                  source_rank=1+int(order[method].lt(order.at[ROOT,method]).sum())))
        order=read_order(view,"full").dropna()
        z=rankdata(cov.loc[order.index,COVARIATES].to_numpy(),axis=0)
        z=np.column_stack([np.ones(len(z)),z])
        a=rankdata(order.to_numpy(),axis=0)
        b=rankdata(cov.loc[order.index,"programme"])
        res_pr=a-z@np.linalg.lstsq(z,a,rcond=None)[0]
        res_y=b-z@np.linalg.lstsq(z,b,rcond=None)[0]
        base=pd.concat([pd.Series(res_y,name="programme"),pd.DataFrame(res_pr,columns=METHODS)],axis=1)
        expected=base.corr().loc["programme",METHODS].to_numpy()
        for scale in SCALES:
            d=primary.query("view==@view and scale_um==@scale").set_index("method").loc[METHODS]
            assert (d.n_states==len(order)).all() and (d.valid_bootstrap==1999).all()
            assert np.allclose(d.rho,expected,atol=1e-12)
            assert (d.q_BY>=d.p).all()
    detail=pd.read_csv(OUT/"thinning_each_seed.csv")
    assert len(detail)==2*4*8
    assert detail.fit_usable.all() and detail.rank_comparable.all()
    assert (detail.edges_full+detail.gained_edges-detail.lost_edges).eq(detail.edges_thinned).all()
    shared=detail.loc[detail.method.isin(METHODS[1:3])].drop(columns="method")
    assert not shared.loc[:,["view","seed"]].empty
    assert shared.groupby(["view","seed"]).nunique().le(1).all().all()
    pd.DataFrame(roots).to_csv(OUT/"root_orientation_audit.csv",index=False)
    pd.DataFrame(edge_audit).to_csv(OUT/"native_graph_support_audit.csv",index=False)
    print("Verified sources, historical parity, 18 refit jobs, 24 full-program tests, 288 gene/LOO tests, native alias equality and 64 thinning summaries.")


if __name__=="__main__":
    main()
