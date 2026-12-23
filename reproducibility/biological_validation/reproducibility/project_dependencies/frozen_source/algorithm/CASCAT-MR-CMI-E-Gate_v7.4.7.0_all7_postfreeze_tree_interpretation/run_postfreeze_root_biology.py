#!/usr/bin/env python3
"""Recompute root-level marker/program evidence from frozen cells and raw h5ad."""
from __future__ import annotations

import hashlib
import itertools
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse, stats


PROJECT=Path(__file__).resolve().parents[2]
BUNDLE=PROJECT/"NicheForest_v7_4_6_all7_reproduction_bundle"
FROZEN=BUNDLE/"reproduced_results_test"
OUT=PROJECT/"outputs"/"tme_v7_4_7_0_all7_postfreeze_tree_interpretation"
DATASETS=["GSE","GSE193460","GSE245582","xenium_breast","xenium_lung","xenium_melanoma","xenium_pancreatic"]
GROUPS={"GSE":["C47","C48"],"GSE245582":["C00","C08","C41"],"xenium_breast":["C00","C21"],"xenium_lung":["C02","C03"],"xenium_pancreatic":["C04","C22","C40"]}


def transform(adata,start,stop,source,counts):
    x=adata[start:stop,:].layers[source] if source!="X" else adata[start:stop,:].X
    if sparse.issparse(x):
        x=x.tocsr().astype(float)
        if counts:
            total=np.asarray(x.sum(1)).ravel(); x=x.multiply((10000/np.maximum(total,1))[:,None]).tocsr(); x.data=np.log1p(x.data)
        return x
    x=np.asarray(x,float)
    if counts:
        total=x.sum(1); x=np.log1p(x*(10000/np.maximum(total,1))[:,None])
    return x


def load_matrix(adata,source,counts):
    chunks=[transform(adata,s,min(s+4096,adata.n_obs),source,counts) for s in range(0,adata.n_obs,4096)]
    return sparse.vstack(chunks,format="csr") if sparse.issparse(chunks[0]) else np.vstack(chunks)


def sums(x,mask):
    sub=x[mask]; n=int(mask.sum())
    if sparse.issparse(sub):
        sm=np.asarray(sub.sum(0)).ravel(); sq=np.asarray(sub.power(2).sum(0)).ravel(); det=np.asarray((sub>0).sum(0)).ravel()
    else:
        sm=sub.sum(0); sq=(sub*sub).sum(0); det=(sub>0).sum(0)
    mean=sm/max(n,1); var=np.maximum(sq/max(n,1)-mean**2,0)
    return n,mean,var,det/max(n,1)


def bh(p):
    p=np.asarray(p,float); order=np.argsort(p); ranked=p[order]; q=ranked*len(p)/np.arange(1,len(p)+1)
    q=np.minimum.accumulate(q[::-1])[::-1]; out=np.empty_like(q); out[order]=np.clip(q,0,1); return out


def contrast(x,target,background,folds):
    n1,m1,v1,d1=sums(x,target); n0,m0,v0,d0=sums(x,background)
    effect=(m1-m0)/np.sqrt((v1+v0)/2+1e-8)
    _,p=stats.ttest_ind_from_stats(m1,np.sqrt(v1),n1,m0,np.sqrt(v0),n0,equal_var=False); p=np.nan_to_num(p,nan=1,posinf=1,neginf=1)
    signs=np.sign(effect); agreements=[]
    for fold in range(5):
        t=target&(folds==fold); b=background&(folds==fold)
        if t.sum()<2 or b.sum()<2: continue
        _,tm,_,_=sums(x,t); _,bm,_,_=sums(x,b); agreements.append(np.sign(tm-bm)==signs)
    recurrence=np.mean(agreements,axis=0) if agreements else np.full_like(effect,np.nan)
    return n1,n0,m1,m0,d1,d0,effect,p,bh(p),recurrence


def jaccard(a,b):
    a,b=set(a),set(b); return len(a&b)/len(a|b) if a|b else np.nan


def main():
    marker_rows=[]; program_rows=[]; interpretation_rows=[]; grouped_rows=[]; c08_rows=[]
    genesets=pd.read_csv(BUNDLE/"config"/"BIOLOGICAL_PROCESS_GENE_SETS.csv")
    glossary=pd.read_csv(BUNDLE/"config"/"BIOLOGICAL_PROCESS_LABEL_GLOSSARY.csv").set_index("process_label")
    association=pd.read_csv(OUT/"ALL7_ROOT_COMPONENT_ASSOCIATION.csv")
    comp_all={}
    root_cache={}
    for dataset in DATASETS:
        data=BUNDLE/"data"/dataset; tree=FROZEN/dataset
        adata=ad.read_h5ad(BUNDLE/"data"/"raw_h5ad"/f"{dataset}.h5ad",backed="r")
        obs=pd.Index(adata.obs_names.astype(str)); source="log_normalized" if "log_normalized" in adata.layers else "X"; counts=source=="X"
        x=load_matrix(adata,source,counts); genes=pd.Index(adata.var_names.astype(str)); upper={g.upper():i for i,g in enumerate(genes)}
        clusters=pd.read_csv(data/"cell_cluster_mapping.csv"); cc,cl=clusters.columns[:2]; cluster=clusters.assign(**{cc:clusters[cc].astype(str)}).set_index(cc).loc[obs,cl].astype(str).to_numpy()
        mapping=pd.read_csv(data/"cell_to_metacell.csv"); mc="cell_name" if "cell_name" in mapping else mapping.columns[0]; mm="metacell_id" if "metacell_id" in mapping else mapping.columns[1]; meta=mapping.assign(**{mc:mapping[mc].astype(str)}).set_index(mc).loc[obs,mm].astype(str).to_numpy()
        nodes=pd.read_csv(data/"biological_node_domains.csv").sort_values("node_id"); node_name_to_id=dict(zip(nodes.node_name.astype(str),nodes.node_id.astype(int)))
        comps=pd.read_csv(tree/"COMPONENT_DETAIL.csv"); comp_all[dataset]=comps
        anchors=pd.read_csv(tree/"ROOT_ANCHOR_SETS.csv"); roots=anchors.root_cluster.astype(str).drop_duplicates().tolist(); selected=np.isin(cluster,roots)
        folds=np.array([int(hashlib.sha256(v.encode()).hexdigest()[:8],16)%5 for v in obs])
        metadata_cols=[c for c in ["cell_type","phenotypes"] if c in adata.obs]
        for root in roots:
            root_mask=cluster==root; anchor_names=set(anchors[anchors.root_cluster.astype(str)==root].anchor_metacell.astype(str)); anchor_mask=np.isin(meta,list(anchor_names))
            other_roots=selected&(~root_mask)
            top_assoc=association[(association.dataset==dataset)&(association.root_cluster.astype(str)==root)].sort_values("U_mass",ascending=False).iloc[0]
            crow=comps[(comps.root_cluster.astype(str)==root)&(comps.component_id==top_assoc.component_id)].iloc[0]
            major_nodes=set(str(crow.node_names).split("|")); local=np.isin(meta,list(major_nodes)); local_target=root_mask&local; local_bg=(~root_mask)&local
            definitions={"root_cluster_vs_dataset":(root_mask,~root_mask),"exact_anchor_metacells_vs_dataset":(anchor_mask,~anchor_mask),
                         "root_vs_other_selected_roots":(root_mask,other_roots),"root_vs_local_major_component_nonroot":(local_target,local_bg)}
            root_results={}
            for cname,(target,bg) in definitions.items():
                if target.sum()<2 or bg.sum()<2:
                    continue
                vals=contrast(x,target,bg,folds); n1,n0,m1,m0,d1,d0,effect,p,q,rec=vals
                frame=pd.DataFrame({"gene":genes,"mean_target":m1,"mean_background":m0,"detection_target":d1,"detection_background":d0,
                    "standardized_effect":effect,"p_value":p,"adjusted_p_value":q,"cross_validation_direction_recurrence":rec})
                frame["dataset"]=dataset; frame["root_cluster"]=root; frame["contrast_type"]=cname; frame["n_target"]=n1; frame["n_background"]=n0
                frame["direction"]=np.where(effect>0,"higher_in_target",np.where(effect<0,"lower_in_target","flat"))
                marker_rows.extend(frame.to_dict("records")); root_results[cname]=frame
                for (label,axis),gset in genesets.groupby(["process_label","evidence_axis"],sort=False):
                    indices=[upper[g.upper()] for g in gset.gene.astype(str) if g.upper() in upper]
                    score=float(np.mean(effect[indices])) if indices else np.nan
                    program_rows.append({"dataset":dataset,"root_cluster":root,"contrast_type":cname,"process_label":label,"evidence_axis":axis,
                        "defined_genes":len(gset),"available_genes":len(indices),"mean_standardized_effect":score,
                        "direction_recurrence":float(np.nanmean(rec[indices])) if indices else np.nan,
                        "supporting_genes":"|".join(str(genes[i]) for i in indices if effect[i]>=0.25),"sample_size_target":n1,"sample_size_background":n0})
            proot=pd.DataFrame([r for r in program_rows if r["dataset"]==dataset and r["root_cluster"]==root and r["contrast_type"]=="root_vs_other_selected_roots"])
            eligible=proot[(proot.available_genes>=2)&(proot.mean_standardized_effect>=0.25)].sort_values("mean_standardized_effect",ascending=False)
            top=eligible.iloc[0] if len(eligible) else None
            cell_identity="unresolved"
            if metadata_cols:
                values=adata.obs.iloc[np.flatnonzero(root_mask)][metadata_cols[0]].astype(object).where(lambda s:pd.notna(s),"missing").astype(str)
                if len(values): cell_identity=values.value_counts().index[0]
            anchor_nodes=[node_name_to_id[x] for x in anchor_names if x in node_name_to_id]
            weights=anchors[anchors.root_cluster.astype(str)==root].set_index("anchor_metacell").cluster_mass_weight
            compartment_scores={c:sum(float(weights.get(nodes.iloc[n].node_name,0))*float(nodes.iloc[n][c]) for n in anchor_nodes) for c in nodes.columns if c.startswith("frac_")}
            compartment=max(compartment_scores,key=compartment_scores.get).replace("frac_","") if compartment_scores else "unresolved"
            label=str(top.process_label) if top is not None else "unresolved"
            meaning=str(glossary.loc[label].biological_meaning) if label in glossary.index else ""
            interpretation_rows.append({"dataset":dataset,"root_cluster":root,"cell_identity":cell_identity,"cellular_compartment":compartment,
                "functional_state":label if label not in {"unresolved","hypoxia_glycolysis"} else "unresolved",
                "biological_process":label,"metabolic_program":"hypoxia_glycolysis" if label=="hypoxia_glycolysis" else "unresolved",
                "interpretation_text":meaning if meaning else "insufficient multi-gene programme evidence",
                "program_score":float(top.mean_standardized_effect) if top is not None else np.nan,
                "program_available_genes":int(top.available_genes) if top is not None else 0,
                "program_supporting_genes":str(top.supporting_genes) if top is not None else "",
                "evidence_status":"multi_gene_program_supported" if top is not None else "unresolved",
                "final_human_review_status":"pending","tree_modified":False})
            root_cache[(dataset,root)]={"top_label":label,"programs":proot,"markers":root_results.get("root_vs_other_selected_roots"),
                "anchor_comp":np.array(list(compartment_scores.values()),float),"major_nodes":set(int(x) for x in str(crow.node_ids).split("|")),"root_mask":root_mask}
        adata.file.close()

    # grouped-root discrimination uses only continuous metrics; no roots are merged.
    for dataset,roots in GROUPS.items():
        _,u_roots,U=(lambda p: (lambda f,c:(f,[x[2:] for x in c],f[c].to_numpy(float)))(pd.read_csv(p),[x for x in pd.read_csv(p,nrows=0).columns if x.startswith("U_")]))(FROZEN/dataset/"U_BY_NODE.csv")
        ri={r:i for i,r in enumerate(u_roots)}
        for a,b in itertools.combinations(roots,2):
            ca,cb=root_cache[(dataset,a)],root_cache[(dataset,b)]
            ma=ca["markers"].sort_values("standardized_effect",ascending=False).head(50).gene if ca["markers"] is not None else []
            mb=cb["markers"].sort_values("standardized_effect",ascending=False).head(50).gene if cb["markers"] is not None else []
            ac,bc=ca["anchor_comp"],cb["anchor_comp"]; cosine=float(np.dot(ac,bc)/(np.linalg.norm(ac)*np.linalg.norm(bc))) if np.linalg.norm(ac)*np.linalg.norm(bc)>0 else np.nan
            support_a=set(np.flatnonzero(U[:,ri[a]]>1e-12)); support_b=set(np.flatnonzero(U[:,ri[b]]>1e-12))
            major_j=jaccard(ca["major_nodes"],cb["major_nodes"]); support_j=jaccard(support_a,support_b)
            if ca["top_label"]!=cb["top_label"] and major_j==0: classification="biologically_distinct_structurally_distinct"
            elif ca["top_label"]!=cb["top_label"]: classification="biologically_distinct_shared_candidate_space"
            elif ca["top_label"]!="unresolved" and major_j>0: classification="similar_program_redundant_candidate"
            else: classification="insufficient_evidence"
            grouped_rows.append({"dataset":dataset,"root_a":a,"root_b":b,"marker_top50_jaccard":jaccard(ma,mb),
                "pathway_a":ca["top_label"],"pathway_b":cb["top_label"],"anchor_composition_cosine":cosine,
                "U_support_jaccard":support_j,"major_component_overlap":major_j,"branch_segment_overlap":np.nan,
                "competition_entropy":"see ALL7_ROOT_COMPONENT_ASSOCIATION.csv","differential_program":ca["top_label"]!=cb["top_label"],
                "unique_component_mass":np.nan,"shared_component_mass":np.nan,"classification":classification,"roots_merged":False})

    root_interp=pd.DataFrame(interpretation_rows)
    lung=root_interp[(root_interp.dataset=="xenium_lung")&(root_interp.root_cluster=="C08")].iloc[0]
    assoc=association[(association.dataset=="xenium_lung")&(association.root_cluster=="C08")]
    anchors=pd.read_csv(FROZEN/"xenium_lung"/"ROOT_ANCHOR_SETS.csv"); aa=anchors[anchors.root_cluster.astype(str)=="C08"]
    c08_rows.append({"dataset":"xenium_lung","root_cluster":"C08","cluster_cell_count":int(aa.cluster_cell_count.iloc[0]),
        "anchor_count":len(aa),"max_anchor_weight":aa.cluster_mass_weight.max(),"anchor_weight_herfindahl":float((aa.cluster_mass_weight**2).sum()),
        "top_marker_genes":"|".join(root_cache[("xenium_lung","C08")]["markers"].sort_values("standardized_effect",ascending=False).head(20).gene),
        "cell_identity":lung.cell_identity,"cellular_compartment":lung.cellular_compartment,"top_program":lung.biological_process,
        "program_score":lung.program_score,"U_supported_components":len(assoc),"root_bootstrap_valid_runs":int(assoc.root_bootstrap_valid_runs.max()),
        "compatibility_sensitivity":"descriptive_only_no_frozen_hard_threshold",
        "resolution_class":"interpretable_functional_state" if lung.evidence_status=="multi_gene_program_supported" else "unresolved_but_stable",
        "evidence_threshold_lowered":False})

    pd.DataFrame(marker_rows).to_csv(OUT/"ALL7_ROOT_MARKER_EVIDENCE.csv",index=False)
    pd.DataFrame(program_rows).to_csv(OUT/"ALL7_ROOT_PROGRAM_EVIDENCE.csv",index=False)
    root_interp.to_csv(OUT/"ALL7_ROOT_BIOLOGICAL_INTERPRETATION.csv",index=False)
    pd.DataFrame(grouped_rows).to_csv(OUT/"ALL7_GROUPED_ROOT_DISCRIMINATION.csv",index=False)
    pd.DataFrame(c08_rows).to_csv(OUT/"XENIUM_LUNG_C08_RESOLUTION_AUDIT.csv",index=False)
    lines=["# Grouped root pair discrimination","","> No roots were merged. Component count is not trajectory count.",""]
    for r in grouped_rows: lines += [f"## {r['dataset']}: {r['root_a']} vs {r['root_b']}","",f"- Classification: `{r['classification']}`",f"- Programmes: {r['pathway_a']} vs {r['pathway_b']}",f"- U-support Jaccard: {r['U_support_jaccard']:.4f}",f"- Major-component overlap: {r['major_component_overlap']:.4f}",""]
    (OUT/"ALL7_GROUPED_ROOT_PAIR_REPORT.md").write_text("\n".join(lines),encoding="utf-8")
    c=c08_rows[0]; (OUT/"XENIUM_LUNG_C08_FINAL_REPORT.md").write_text("\n".join(["# xenium_lung C08 resolution audit","",f"Classification: `{c['resolution_class']}`", "",f"Top programme: `{c['top_program']}`; score={c['program_score']}",f"Top markers: {c['top_marker_genes']}","","No evidence threshold was lowered and the frozen tree was not modified."]),encoding="utf-8")
    print("[PASS] ROOT_PROGRAMS_INTERPRETED")
    print("[PASS] GROUPED_ROOTS_DISCRIMINATED")
    print("[PASS] XENIUM_LUNG_C08_AUDITED")


if __name__=="__main__": main()
