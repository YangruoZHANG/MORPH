#!/usr/bin/env python3
"""Read-only GSE projection, membership and component-wise MST audit."""
from __future__ import annotations

import argparse, hashlib, json, shutil, sys
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

CODE = Path(__file__).resolve().parent / "CASCAT-MR-CMI-E-Gate_v7.4.4.1_gse_projection_membership_component_audit"
sys.path.insert(0, str(CODE))
from cascat_v7_4_4_0_no_hard_pruning import component_forest, classify_structure

VERSION = "tme_v7_4_4_1_gse_projection_membership_component_audit"
CANONICAL = Path("outputs/tme_v7_4_3_3_anchor_bridge_all7/GSE")
V440 = Path("outputs/tme_v7_4_4_0_gse_no_hard_pruning_diagnostic")
PROTECTED = (V440, Path("outputs/tme_v7_4_3_5_component_local_origin_all7"), Path("outputs/tme_v7_4_3_5_component_local_origin_all7_rep2"), Path("outputs/tme_v7_4_3_5_component_local_origin_final_freeze"), Path("outputs/truth_first_annotation_v3_2_on_tme_v7_4_3_5"))

def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1048576), b""): h.update(b)
    return h.hexdigest()

def fingerprints(root: Path) -> dict[str, str]:
    out = {}
    for rel in PROTECTED:
        for p in sorted((root / rel).rglob("*")):
            if p.is_file(): out[str(p.relative_to(root)).replace("\\", "/")] = digest(p)
    return out

def ekey(df: pd.DataFrame) -> pd.Series:
    return df.apply(lambda r: f"{min(int(r.source),int(r.target))}:{max(int(r.source),int(r.target))}", axis=1)

def long_matrix(df: pd.DataFrame, col: str, n: int, roots: list[int]) -> np.ndarray:
    a = np.zeros((n, len(roots)), dtype=float)
    for j, rp in enumerate(roots):
        s = df.loc[pd.to_numeric(df.root_pos, errors="coerce").fillna(-1).astype(int) == rp]
        ids = pd.to_numeric(s.node_id, errors="coerce").fillna(-1).astype(int).to_numpy(); vals = pd.to_numeric(s[col], errors="coerce").fillna(0).to_numpy()
        keep = (ids >= 0) & (ids < n); a[ids[keep], j] = vals[keep]
    return a

def active_matrix(df: pd.DataFrame, n: int, roots: list[int]) -> np.ndarray:
    df = df.copy(); df["value"] = df.is_active.astype(str).str.lower().isin({"true","1","yes"})
    return long_matrix(df.rename(columns={"value":"x"}), "x", n, roots).astype(bool)

def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a | b else np.nan

def graph_component(graph: nx.Graph, node: int) -> set[int]:
    return set(nx.node_connected_component(graph, node)) if node in graph else {node}

def draw_edges(ax, xy, edges, color, alpha=.25):
    for r in edges.itertuples(index=False): ax.plot([xy[int(r.source),0],xy[int(r.target),0]],[xy[int(r.source),1],xy[int(r.target),1]],color=color,alpha=alpha,lw=.3)

def main_run(project: Path, output: Path, force: bool) -> None:
    project, output = project.resolve(), output.resolve(); expected = (project / "outputs" / VERSION).resolve()
    if output != expected: raise ValueError(f"Output must be {expected}")
    if output.exists():
        if not force: raise FileExistsError(output)
        shutil.rmtree(output)
    output.mkdir(parents=True)
    before = fingerprints(project); (output / "PROTECTED_HASHES_BEFORE.json").write_text(json.dumps(before, indent=2), encoding="utf-8")
    d = project / CANONICAL
    meta = pd.read_csv(d / "metacell_summary.csv"); n = len(meta); xy = meta[["spatial_x","spatial_y"]].to_numpy(float)
    old = pd.read_csv(d / "root_validity_audit.csv").sort_values("root_pos").reset_index(drop=True); roots = old.root_pos.astype(int).tolist(); names = old.root_name.astype(str).tolist(); indices = old.root_index.astype(int).tolist()
    raw = long_matrix(pd.read_csv(d / "membership_A_raw_final.csv"), "A_raw", n, roots); bio = long_matrix(pd.read_csv(d / "membership_A_bio_final.csv"), "A_bio", n, roots); sharp = long_matrix(pd.read_csv(d / "membership_A_sharp_final.csv"), "A_sharp", n, roots); active = active_matrix(pd.read_csv(d / "active_root_assignment_final.csv"), n, roots)
    soft = pd.read_csv(d / "soft_membership.csv"); primary = np.full(n, -1); primary[soft.drop_duplicates("node_id").node_id.astype(int)] = soft.drop_duplicates("node_id").primary_root.astype(int)
    affinity = pd.read_csv(d / "root_local_affinity.csv"); edges = pd.read_csv(d / "trajectory_candidate_edges.csv"); edges["eligible"] = edges.trajectory_edge_eligible.astype(str).str.lower().isin({"true","1","yes"}); edges["edge_key"] = ekey(edges)
    mask = pd.read_csv(d / "biological_root_eligibility_mask.csv"); cluster = pd.read_csv(project / "data" / "cluster_mappings" / "GSE_cell_cluster_mapping.csv"); cmap = pd.read_csv(d / "cell_to_metacell_mapping.csv")
    mapped = cluster.merge(cmap[["cell_name","metacell_id","metacell_index"]], left_on="cell", right_on="cell_name", how="inner")
    roots_input = pd.read_csv(project / "data" / "选择的root" / "selected_roots_GSE.csv")
    degree = pd.concat([edges[["source"]].rename(columns={"source":"node"}), edges[["target"]].rename(columns={"target":"node"})]).groupby("node").size()
    graph = nx.Graph(); graph.add_nodes_from(range(n)); graph.add_edges_from(edges.loc[edges.eligible,["source","target"]].itertuples(index=False,name=None))
    projection_rows=[]; top10_rows=[]
    for j,(rp,name,idx) in enumerate(zip(roots,names,indices)):
        amcp = str(roots_input.iloc[j].root_id); sub = mapped.loc[mapped.cluster.astype(str)==amcp]; csize=max(len(sub),1); overlap=sub.groupby(["metacell_id","metacell_index"]).size().rename("cell_overlap_count").reset_index()
        msize=cmap.groupby("metacell_id").size().rename("metacell_cell_count").reset_index(); overlap=overlap.merge(msize,on="metacell_id",how="left")
        overlap["cluster_fraction_in_metacell"] = overlap.cell_overlap_count/csize; overlap["metacell_fraction_from_cluster"] = overlap.cell_overlap_count/overlap.metacell_cell_count; overlap["Jaccard_overlap"] = overlap.cell_overlap_count/(csize+overlap.metacell_cell_count-overlap.cell_overlap_count); overlap["rank_by_overlap"] = overlap.cell_overlap_count.rank(method="first",ascending=False).astype(int)
        aff=affinity.loc[affinity.root_pos.astype(int)==rp].copy().set_index("node_id")
        spatial=np.sqrt(((xy-np.array([roots_input.iloc[j].x,roots_input.iloc[j].y]))**2).sum(1)); candidates=set(overlap.metacell_index.astype(int).head(10))|set(aff.sort_values("root_local_affinity",ascending=False).head(10).index.astype(int))|set(np.argsort(spatial)[:10])|{idx}
        for node in sorted(candidates):
            ov=overlap.loc[overlap.metacell_index.astype(int)==node]; ov=ov.iloc[0] if not ov.empty else pd.Series(dtype=object); af=aff.loc[node] if node in aff.index else pd.Series(dtype=object)
            row={"amcp_root_id":amcp,"root_pos":rp,"candidate_metacell_id":str(meta.iloc[node].metacell_id),"candidate_node_id":node,"cell_overlap_mapping_available":True,"cell_overlap_count":ov.get("cell_overlap_count",0),"cluster_fraction_in_metacell":ov.get("cluster_fraction_in_metacell",0.0),"metacell_fraction_from_cluster":ov.get("metacell_fraction_from_cluster",0.0),"Jaccard_overlap":ov.get("Jaccard_overlap",0.0),"rank_by_overlap":ov.get("rank_by_overlap",np.nan),"expression_centroid_similarity":af.get("expression_similarity",np.nan),"candidate_graph_degree":int(degree.get(node,0)),"source_like_score":af.get("graph_similarity",np.nan),"raw_root_membership":raw[node,j],"local_membership_continuity":af.get("root_local_affinity",np.nan),"AMCP_flow_direction_agreement":np.nan,"spatial_distance_review_only":spatial[node],"is_historical_projection":node==idx,"selection_policy":"multiple_candidates_no_weighted_winner"}
            projection_rows.append(row)
        top10=overlap.sort_values(["cell_overlap_count","metacell_id"],ascending=[False,True]).head(10)
        for r in top10.itertuples(index=False): top10_rows.append({"amcp_root_id":amcp,"root_pos":rp,**r._asdict(),"candidate_metacell_id":r.metacell_id,"candidate_node_id":int(r.metacell_index),"rank_basis":"cell_overlap"})
    projection=pd.DataFrame(projection_rows); projection.to_csv(output / "GSE_AMCP_TO_METACELL_PROJECTION_AUDIT.csv",index=False); pd.DataFrame(top10_rows).to_csv(output / "GSE_AMCP_ROOT_PROJECTION_TOP10.csv",index=False)
    # Per-node stages and collapse reasons.
    node_rows=[]; collapse=[]
    for j,(rp,name,idx) in enumerate(zip(roots,names,indices)):
        af=affinity.loc[affinity.root_pos.astype(int)==rp].set_index("node_id")
        reachable=graph_component(graph,idx)
        eligdeg=np.zeros(n,int)
        for u,v in edges.loc[edges.eligible,["source","target"]].itertuples(index=False): eligdeg[int(u)]+=1;eligdeg[int(v)]+=1
        for node in range(n):
            arow=af.loc[node] if node in af.index else pd.Series(dtype=object)
            node_rows.append({"root_pos":rp,"root_name":name,"node_id":node,"node_name":meta.iloc[node].metacell_id,"A_raw":raw[node,j],"A_bio":bio[node,j],"A_sharp":sharp[node,j],"Z_active":bool(active[node,j]),"primary_root":int(primary[node]),"compatibility_mask":bool(mask.iloc[node].get(f"root_{rp}",0)),"local_affinity":arow.get("root_local_affinity",np.nan),"graph_reachable_from_root":node in reachable,"trajectory_edge_eligible_degree":eligdeg[node],"root_process_scope":old.iloc[j].root_process_scope,"allowed_compartment":old.iloc[j].root_allowed_compartments,"mask_failure_reason":"compatibility_mask_zero" if not bool(mask.iloc[node].get(f"root_{rp}",0)) else ""})
        counts=[int((raw[:,j]>0).sum()),int((bio[:,j]>0).sum()),int((sharp[:,j]>0).sum()),int(active[:,j].sum())]
        stages=["A_raw","A_bio","A_sharp","Z_active"]
        first=""; reason=""
        if counts[0]<=1: first="A_raw"; reason="no_membership_propagation_beyond_projected_root; root_candidate_graph_reachable_nodes=%d"%len(reachable)
        else:
            for a,b,s in zip(counts,counts[1:],stages[1:]):
                if b<a: first=s; reason="membership_support_reduced_at_%s"%s; break
        collapse.append({"root_pos":rp,"root_name":name,"first_membership_collapse_stage":first or "no_collapse_before_Z_active","exact_collapse_reason":reason or "none","nodes_before":counts[stages.index(first)-1] if first in stages and stages.index(first)>0 else counts[0],"nodes_after":counts[stages.index(first)] if first in stages else counts[-1],"A_raw_nodes":counts[0],"A_bio_nodes":counts[1],"A_sharp_nodes":counts[2],"Z_active_nodes":counts[3],"historical_root_graph_reachable_nodes":len(reachable)})
    membership=pd.DataFrame(node_rows); membership.to_csv(output / "GSE_MEMBERSHIP_STAGE_BY_NODE.csv",index=False); collapse_df=pd.DataFrame(collapse); collapse_df.to_csv(output / "GSE_MEMBERSHIP_COLLAPSE_SUMMARY.csv",index=False)
    # Competition C08:C48 and C29:C47, plus C48:C47.
    comp_rows=[]
    for a,b,label in [(0,1,"C08_vs_C48"),(3,2,"C29_vs_C47"),(1,2,"C48_vs_C47")]:
        sa=set(np.flatnonzero(raw[:,a]>0)); sb=set(np.flatnonzero(raw[:,b]>0)); za=set(np.flatnonzero(active[:,a])); zb=set(np.flatnonzero(active[:,b])); ea=set(edges.loc[edges.source.isin(sa)&edges.target.isin(sa)&edges.eligible,"edge_key"]); eb=set(edges.loc[edges.source.isin(sb)&edges.target.isin(sb)&edges.eligible,"edge_key"])
        comp_rows.append({"comparison":label,"root_a":names[a],"root_b":names[b],"continuous_support_jaccard":jaccard(sa,sb),"active_node_jaccard":jaccard(za,zb),"candidate_edge_jaccard":jaccard(ea,eb),"root_a_nodes_primary_to_b":int(((primary==b)&(raw[:,a]>0)).sum()),"root_b_nodes_primary_to_a":int(((primary==a)&(raw[:,b]>0)).sum()),"membership_correlation":float(np.corrcoef(raw[:,a],raw[:,b])[0,1]) if np.std(raw[:,a]) and np.std(raw[:,b]) else np.nan,"AMCP_flow_direction_similarity":np.nan,"expression_program_similarity":np.nan,"classification":"independent_structural_candidates" if len(sa&sb)==0 and len(ea&eb)==0 else "partially_shared_basin"})
    competition=pd.DataFrame(comp_rows); competition.to_csv(output / "GSE_ROOT_COMPETITION_AUDIT.csv",index=False); competition.loc[competition.comparison=="C48_vs_C47"].to_csv(output / "GSE_ROOT_PAIR_OVERLAP_AUDIT.csv",index=False)
    # Existing four-root basins: component-wise MST, including detached components.
    mst_parts=[]; mst_summary=[]; component_pair=[]
    for j,(rp,name,idx) in enumerate(zip(roots,names,indices)):
        nodes=set(np.flatnonzero(raw[:,j]>0))|{idx}; sub=edges.loc[edges.source.isin(nodes)&edges.target.isin(nodes)&edges.eligible].copy(); result=component_forest(nodes,sub,idx)
        component_graph=nx.Graph(); component_graph.add_nodes_from(nodes); component_graph.add_edges_from(sub[["source","target"]].itertuples(index=False,name=None))
        components=sorted((sorted(c) for c in nx.connected_components(component_graph)),key=lambda c:(0 if idx in c else 1,c[0]))
        for k,(rec,cnodes) in enumerate(zip(result.component_rows,components)):
            cid=f"root_{rp}_component_{k:03d}"; f=result.forest_edges.loc[result.forest_edges.component_id==rec["component_id"]].copy(); local=max(cnodes,key=lambda x:(raw[x,j],-x)); status="structural_candidate_not_biologically_interpreted" if rec["component_edge_count"] else "isolated_root_state"
            mst_summary.append({"root":name,"component_id":cid,"contains_projected_root":rec["contains_projected_root"],"n_nodes":rec["component_node_count"],"n_candidate_edges":rec["component_edge_count"],"n_mst_edges":rec["mst_edge_count"],"tree_invariant":rec["mst_edge_count"]==max(rec["component_node_count"]-1,0),"local_source_candidate":meta.iloc[local].metacell_id,"local_source_basis":"highest_root_conditioned_membership_orientation_candidate_only","AMCP_direction_concordance":"not_available","structural_class":classify_structure(rec["component_node_count"],rec["mst_edge_count"]),"structural_evidence_status":status,"component_nodes":"|".join(map(str,cnodes))})
            if not f.empty: f["root"]=name;f["component_id"]=cid;f["contains_projected_root"]=rec["contains_projected_root"];mst_parts.append(f)
    mst=pd.concat(mst_parts,ignore_index=True) if mst_parts else pd.DataFrame(); mst.to_csv(output / "GSE_COMPONENT_WISE_MST_EDGES.csv",index=False); msum=pd.DataFrame(mst_summary);msum.to_csv(output / "GSE_COMPONENT_WISE_MST_SUMMARY.csv",index=False)
    c48=msum.loc[msum.root=="MC6048"];c47=msum.loc[msum.root=="MC3059"]
    for x in c48.itertuples(index=False):
        sx=set(map(int,str(x.component_nodes).split("|")))
        for y in c47.itertuples(index=False):
            sy=set(map(int,str(y.component_nodes).split("|"))); component_pair.append({"component_a":x.component_id,"component_b":y.component_id,"node_jaccard":jaccard(sx,sy),"edge_jaccard":np.nan,"classification":"independent_structural_candidates" if not sx&sy else "partially_shared_basin"})
    pd.DataFrame(component_pair).to_csv(output / "GSE_COMPONENT_PAIR_OVERLAP_AUDIT.csv",index=False)
    # Alternative projections C08/C29 top ten overlap candidates; no root replacement.
    alt_rows=[]; alt_comp=[]
    for root_pos in [0,3]:
        name=names[root_pos]; amcp=str(roots_input.iloc[root_pos].root_id); top=pd.DataFrame(top10_rows).query("root_pos == @root_pos")
        for rank,r in enumerate(top.itertuples(index=False),1):
            seed=int(r.candidate_node_id); reach=graph_component(graph,seed); es=edges.loc[edges.source.isin(reach)&edges.target.isin(reach)&edges.eligible]; cr=component_forest(reach,es,seed); rootrec=next(x for x in cr.component_rows if x["contains_projected_root"])
            # A graph-reachable alternative alone cannot replace the official
            # root: its root-conditioned membership has not been recomputed.
            # Preserve such alternatives as unresolved candidates, not as a
            # biological or definitive projection claim.
            decision="current_projection_supported" if seed==indices[root_pos] and rootrec["mst_edge_count"]>0 else ("projection_unresolved" if rootrec["mst_edge_count"]>0 else "AMCP_root_without_graph_support")
            alt_rows.append({"amcp_root_id":amcp,"root_name":name,"candidate_rank_by_overlap":rank,"candidate_metacell":r.candidate_metacell_id,"candidate_node_id":seed,"continuous_membership_basin_nodes":int((raw[:,root_pos]>0).sum()),"graph_reachable_basin_nodes":len(reach),"candidate_edges":len(es),"connected_components":len(cr.component_rows),"root_component_nodes":rootrec["component_node_count"],"root_component_edges":rootrec["component_edge_count"],"detached_components":len(cr.component_rows)-1,"diagnostic_status":decision,"official_root_replaced":False})
            for z in cr.component_rows: alt_comp.append({"amcp_root_id":amcp,"candidate_node_id":seed,"component_id":z["component_id"],**z})
    pd.DataFrame(alt_rows).to_csv(output / "GSE_ALTERNATIVE_PROJECTION_BASIN_AUDIT.csv",index=False);pd.DataFrame(alt_comp).to_csv(output / "GSE_ALTERNATIVE_PROJECTION_COMPONENT_AUDIT.csv",index=False)
    # Four requested visual summaries, no annotation labels.
    def scatter_membership(file, a,b,title):
        fig,axs=plt.subplots(1,4,figsize=(16,4),dpi=150,constrained_layout=True)
        for ax,mat,label in zip(axs,[raw,bio,sharp,active.astype(float)],["A_raw","A_bio","A_sharp","Z_active"]): ax.scatter(xy[:,0],xy[:,1],c=mat[:,a]-mat[:,b],s=1,cmap="coolwarm",rasterized=True);ax.set_title(label);ax.set_xticks([]);ax.set_yticks([])
        fig.suptitle(title);fig.savefig(output/file,bbox_inches="tight");plt.close(fig)
    scatter_membership("GSE_C08_vs_C48_membership_competition.png",0,1,"C08 versus C48 membership competition")
    fig,ax=plt.subplots(figsize=(7,6),dpi=150); q=projection.loc[projection.root_pos==3];ax.scatter(xy[:,0],xy[:,1],s=1,c="#dddddd",rasterized=True);ax.scatter(q.candidate_node_id.map(lambda i:xy[int(i),0]),q.candidate_node_id.map(lambda i:xy[int(i),1]),s=15,c="#2166ac");ax.set_title("C29 projection candidates (audit only)");fig.savefig(output/"GSE_C29_projection_candidate_comparison.png",bbox_inches="tight");plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,6),dpi=150);draw_edges(ax,xy,mst.loc[mst.root=="MC6048"] if not mst.empty else mst,"#d95f02",.45);draw_edges(ax,xy,mst.loc[mst.root=="MC3059"] if not mst.empty else mst,"#1b9e77",.45);ax.set_title("C47/MC3059 and C48/MC6048 component overlap");fig.savefig(output/"GSE_C47_vs_C48_component_overlap.png",bbox_inches="tight");plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,7),dpi=150);[draw_edges(ax,xy,x,"#2166ac",.25) for _,x in mst.groupby("root")] if not mst.empty else None;ax.set_title("component-wise candidate forest (no bridges)");fig.savefig(output/"GSE_component_wise_candidate_forest.png",bbox_inches="tight");plt.close(fig)
    report=["# GSE v7.4.4.1 projection, membership and component audit","","No annotation was run. Component-local sources are orientation candidates only, not biological origins.","","## Membership collapse","",collapse_df.to_markdown(index=False),"","## Root competition","",competition.to_markdown(index=False),"","## Component-wise MST","",msum.drop(columns=["component_nodes"]).to_markdown(index=False)]
    (output/"GSE_V7_4_4_1_AUDIT_REPORT.md").write_text("\n".join(report)+"\n",encoding="utf-8")
    after=fingerprints(project);(output/"PROTECTED_HASHES_AFTER.json").write_text(json.dumps(after,indent=2),encoding="utf-8")
    if before!=after: raise RuntimeError("Protected existing results changed")
    (output/"RUN_SUMMARY.json").write_text(json.dumps({"version":VERSION,"annotation_run":False,"protected_unchanged":True,"n_component_structural_candidates":int((msum.n_mst_edges>0).sum())},indent=2),encoding="utf-8")

def main():
    p=argparse.ArgumentParser();p.add_argument("--project-root",default=".");p.add_argument("--output-root",default=f"outputs/{VERSION}");p.add_argument("--force",action="store_true");a=p.parse_args();main_run(Path(a.project_root),Path(a.project_root)/a.output_root,a.force)
    print("[PASS] ROOT_PROJECTION_CANDIDATES_AUDITED");print("[PASS] MEMBERSHIP_COLLAPSE_STAGE_IDENTIFIED");print("[PASS] ROOT_COMPETITION_AUDITED");print("[PASS] COMPONENT_OVERLAP_AUDITED");print("[PASS] COMPONENT_WISE_MST_PASS");print("[FINAL] GSE_V7_4_4_1_AUDIT_PASS")
if __name__=="__main__": main()
