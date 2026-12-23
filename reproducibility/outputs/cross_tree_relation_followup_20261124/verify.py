"""Check locked inputs and assemble the candidate-level evidence table."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
REPO = OUT.parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    for item in json.loads((OUT/"PROTOCOL_LOCK.json").read_text(encoding="utf-8-sig")):
        assert sha(OUT/Path(item["Path"]).name)==item["Hash"].lower()
    for item in pd.read_csv(OUT/"source_sha256.csv").itertuples():
        assert sha(REPO/item.repo_path)==item.sha256
    s=pd.read_csv(OUT/"simulation_all_relation_tests.csv")
    assert len(s)==7680 and s.seed.nunique()==480
    same=s.pivot(index=["scenario","seed","edge_id"],columns="mode",values="true_beta")
    assert same.adjusted.equals(same.unadjusted)
    assert s.groupby(["seed","mode"]).size().eq(8).all()
    assert s.groupby(["seed","mode"]).true_beta.apply(lambda x:(x==0).sum()).eq(4).all()
    assert s.q.ge(s.p).all()
    d=pd.read_csv(OUT/"main_displayed_contact_evidence.csv")
    assert d.event.tolist()==["E1","E2"] and not d.formal_call.any()
    assert d.formal_r.isna().all() and d.formal_q.isna().all()
    e=pd.read_csv(OUT/"main_displayed_contact_branches.csv")
    assert len(e)==4 and e.shown_contact_support_edges.notna().all()
    t=pd.read_csv(OUT/"main_exploratory_association_tests.csv")
    assert len(t)==12 and t.bootstrap_valid.between(1900,1999).all()
    assert t.loc[t.event.eq("E1"),"bootstrap_valid"].eq(1999).all()
    t500=t.loc[t.scale_um.eq(500)]
    for mode in ("adjusted","unadjusted"):
        b=t500.loc[t500["mode"].eq(mode)].drop(columns=["scale_um","mode","q_across_all_scales"])
        b=b.rename(columns={c:f"{mode}_{c}" for c in b if c!="event"})
        d=d.merge(b,on="event",validate="one_to_one")
    for side in ("source","receiver"):
        a=e.loc[e.side.eq(side),["event","unit_id","source_state","first_split_branch","root_to_endpoint","shown_contact_support_edges"]]
        a=a.rename(columns={c:f"{side}_{c}" for c in a if c!="event"})
        d=d.merge(a,on="event",validate="one_to_one")
    st=pd.read_csv(OUT/"main_receiver_state_inputs.csv")
    exposed=st.loc[st.exposure.gt(0)].groupby("event").block_500.nunique().rename("n_exposed_blocks_500")
    d=d.merge(exposed,on="event",validate="one_to_one")
    assert d.adjusted_n_exposed_states.tolist()==[422,4]
    assert d.n_exposed_blocks_500.tolist()==[112,4]
    assert d.adjusted_q_primary_500.gt(.05).all()
    d.to_csv(OUT/"main_candidate_dossier.csv",index=False)
    h=pd.read_csv(OUT/"historical_v780_supported_relations.csv")
    assert len(h)==2 and h.relation_family_q_all7.notna().all()
    print("Verified frozen source hashes, 480 independent synthetic replicates, 7,680 relation tests, two real candidate paths and two exact archived q-value joins.")


if __name__=="__main__":
    main()
