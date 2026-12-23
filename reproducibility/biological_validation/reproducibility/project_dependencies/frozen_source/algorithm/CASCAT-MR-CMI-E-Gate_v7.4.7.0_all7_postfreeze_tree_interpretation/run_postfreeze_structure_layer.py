#!/usr/bin/env python3
"""Build deterministic post-freeze structure metadata without changing the forest."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd


PROJECT = Path(__file__).resolve().parents[2]
BUNDLE = PROJECT / "NicheForest_v7_4_6_all7_reproduction_bundle"
FROZEN = BUNDLE / "reproduced_results_test"
OUT = PROJECT / "outputs" / "tme_v7_4_7_0_all7_postfreeze_tree_interpretation"
DATASETS = ["GSE", "GSE193460", "GSE245582", "xenium_breast", "xenium_lung", "xenium_melanoma", "xenium_pancreatic"]
TOL = 1e-12


def sh(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def roots_and_matrix(path: Path, prefix: str):
    frame = pd.read_csv(path)
    cols = [c for c in frame if c.startswith(prefix + "_")]
    return frame, [c[len(prefix)+1:] for c in cols], frame[cols].to_numpy(float)


def segment_tree(graph: nx.Graph):
    if graph.number_of_nodes() == 1:
        node = next(iter(graph.nodes))
        return [[node]]
    terminals = sorted(node for node, degree in graph.degree if degree != 2)
    visited = set(); segments = []
    for start in terminals:
        for neighbor in sorted(graph.neighbors(start)):
            edge = tuple(sorted((start, neighbor)))
            if edge in visited:
                continue
            path = [start, neighbor]; visited.add(edge); previous, current = start, neighbor
            while graph.degree(current) == 2:
                following = sorted(node for node in graph.neighbors(current) if node != previous)[0]
                next_edge = tuple(sorted((current, following)))
                if next_edge in visited:
                    break
                path.append(following); visited.add(next_edge); previous, current = current, following
            reverse = list(reversed(path))
            segments.append(path if tuple(path) <= tuple(reverse) else reverse)
    return sorted(segments, key=lambda x: (x[0], x[-1], len(x), tuple(x)))


def node_type(graph: nx.Graph, node: int) -> str:
    degree = graph.degree(node)
    if degree == 0: return "singleton"
    if degree == 1: return "tip"
    if degree == 2: return "internal_linear"
    return "junction"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    assoc_rows=[]; tier_rows=[]; rank_rows=[]; coverage_rows=[]
    segment_rows=[]; junction_rows=[]; tip_rows=[]; branch_summary=[]; coordinate_rows=[]
    orientation_rows=[]; orientation_summary=[]; conflict_rows=[]; major_rows=[]; branch_interp=[]; tip_interp=[]; junction_interp=[]
    readiness_rows=[]; trace_rows=[]; root_summary_rows=[]
    interpretation_all = pd.read_csv(BUNDLE / "interpretation_results_all7" / "reports" / "ALL7_COMPONENT_INTERPRETATIONS.csv").fillna("")
    bootstrap = pd.read_csv(BUNDLE / "reference_results" / "ALL7_BOOTSTRAP_COMPLETENESS.csv")
    stability = pd.read_csv(BUNDLE / "reference_results" / "ALL7_STABILITY_CLASSIFICATION.csv")

    for dataset in DATASETS:
        tree = FROZEN / dataset; data = BUNDLE / "data" / dataset
        comp = pd.read_csv(tree / "COMPONENT_DETAIL.csv")
        mst = pd.read_csv(tree / "COMPONENT_MST_EDGES.csv")
        anchors = pd.read_csv(tree / "ROOT_ANCHOR_SETS.csv")
        nodes = pd.read_csv(data / "biological_node_domains.csv").sort_values("node_id").reset_index(drop=True)
        _, roots, H = roots_and_matrix(tree / "H_BY_NODE.csv", "H")
        _, roots_u, U = roots_and_matrix(tree / "U_BY_NODE.csv", "U")
        _, roots_a, A = roots_and_matrix(tree / "A_RAW_BY_NODE.csv", "A_raw")
        _, roots_s, S = roots_and_matrix(tree / "A_SHARP_BY_NODE.csv", "A_sharp")
        if roots != roots_u or roots != roots_a or roots != roots_s:
            raise RuntimeError(f"root column mismatch: {dataset}")
        root_index={r:i for i,r in enumerate(roots)}; name_to_node=dict(zip(nodes.node_name.astype(str),nodes.node_id.astype(int)))
        interpretation = interpretation_all[interpretation_all.dataset==dataset].copy()
        interp_map={(str(r.root_cluster),int(r.component_id)):r for r in interpretation.itertuples(index=False)}
        topgenes=pd.read_csv(BUNDLE/"interpretation_results_all7"/dataset/"COMPONENT_TOP_GENES.csv")
        topgene_map={(str(k[0]),int(k[1])):"|".join(g.sort_values("rank").head(10).gene.astype(str)) for k,g in topgenes.groupby(["root_cluster","component_id"])}
        anchor_maps={}
        for root,g in anchors.groupby("root_cluster",sort=False):
            anchor_maps[str(root)]={name_to_node[str(r.anchor_metacell)]:float(r.cluster_mass_weight) for r in g.itertuples(index=False)}
        dataset_segments={}

        for root in roots:
            ri=root_index[root]; root_comp=comp[comp.root_cluster.astype(str)==root].copy()
            total_u=float(root_comp.U_mass.sum())
            root_assoc=[]
            for row in root_comp.itertuples(index=False):
                ids=np.array([int(x) for x in str(row.node_ids).split("|") if x],int)
                am=anchor_maps.get(root,{})
                comp_anchor={n:w for n,w in am.items() if n in set(ids)}
                masses=U[ids,:].sum(axis=0); shared=np.flatnonzero(masses>TOL)
                denom=A[ids,:].sum(axis=1); entropy=[]
                for values in A[ids,:]:
                    p=values[values>TOL]
                    entropy.append(float(-np.sum(p*np.log(p))) if len(p) else 0.0)
                dominance=float(np.mean(np.argmax(U[ids,:],axis=1)==ri)) if len(ids) else np.nan
                ar_mass=float(A[ids,ri].sum()); as_mass=float(S[ids,ri].sum())
                ar_total=float(A[:,ri].sum()); as_total=float(S[:,ri].sum())
                valid_runs=int(bootstrap[(bootstrap.dataset==dataset)&(bootstrap.root_cluster.astype(str)==root)].valid_runs.iloc[0])
                rec={"dataset":dataset,"root_cluster":root,"component_id":int(row.component_id),"component_hash":row.component_hash,
                     "n_nodes":int(row.n_nodes),"n_edges":int(row.n_edges),"n_mst_edges":int(row.n_mst_edges),
                     "contains_exact_anchor":bool(comp_anchor),"n_exact_anchors":len(comp_anchor),"exact_anchor_weight":sum(comp_anchor.values()),
                     "root_cluster_cells_represented":int(round(sum(comp_anchor.values())*anchors[anchors.root_cluster.astype(str)==root].cluster_cell_count.iloc[0])) if comp_anchor else 0,
                     "U_mass":float(row.U_mass),"U_mass_fraction_within_root":float(row.U_mass/total_u) if total_u else 0,
                     "A_raw_mass":ar_mass,"A_raw_mass_fraction":ar_mass/ar_total if ar_total else 0,
                     "A_sharp_mass":as_mass,"A_sharp_mass_fraction":as_mass/as_total if as_total else 0,
                     "mean_U":float(U[ids,ri].mean()),"max_U":float(U[ids,ri].max()),"root_dominance_fraction":dominance,
                     "root_competition_entropy":float(np.mean(entropy)),"shared_root_count":len(shared),
                     "shared_root_U_mass":float(masses.sum()-masses[ri]),"bootstrap_component_recurrence":np.nan,
                     "mass_weighted_component_jaccard":np.nan,"MST_edge_recurrence":np.nan,
                     "anchor_ablation_stability":"descriptive_only_no_frozen_hard_threshold",
                     "compatibility_ablation_stability":"descriptive_only_no_frozen_hard_threshold",
                     "orientation_coverage":0.0,"direction_conflict_fraction":0.0,
                     "root_bootstrap_valid_runs":valid_runs,"component_recurrence_status":"not_available_in_frozen_release"}
                assoc_rows.append(rec); root_assoc.append(rec)
            ordered=pd.DataFrame(root_assoc).sort_values(["U_mass","component_id"],ascending=[False,True]).reset_index(drop=True)
            ordered["mass_rank"]=np.arange(1,len(ordered)+1); ordered["cumulative_U_mass_fraction"]=ordered.U_mass_fraction_within_root.cumsum()
            for r in ordered.itertuples(index=False):
                if r.cumulative_U_mass_fraction<=0.70: tier="TIER_A_STABLE_MAJOR_CANDIDATE"
                elif r.cumulative_U_mass_fraction<=0.90: tier="TIER_B_STABLE_SECONDARY_CANDIDATE"
                elif r.cumulative_U_mass_fraction<=0.95: tier="TIER_C_REPRODUCIBLE_FRAGMENT"
                else: tier="TIER_E_UNRESOLVED"
                tier_rows.append({"dataset":dataset,"root_cluster":root,"component_id":r.component_id,"component_hash":r.component_hash,
                                  "interpretation_tier":tier,"tier_basis":"continuous_U_mass_rank_plus_root_level_reproducibility; component recurrence unavailable",
                                  "tree_affected":False,"component_recurrence_available":False})
                rank_rows.append({"dataset":dataset,"root_cluster":root,"component_id":r.component_id,"component_hash":r.component_hash,
                                  "mass_rank":r.mass_rank,"U_mass":r.U_mass,"U_mass_fraction":r.U_mass_fraction_within_root,
                                  "cumulative_U_mass_fraction":r.cumulative_U_mass_fraction,"root_stability_class":stability[stability.dataset==dataset].classification.iloc[0]})
            counts={}
            for threshold in [0.70,0.80,0.90,0.95]:
                counts[threshold]=int(np.searchsorted(ordered.cumulative_U_mass_fraction.to_numpy(),threshold,side="left")+1)
                coverage_rows.append({"dataset":dataset,"root_cluster":root,"coverage_target":threshold,
                                      "n_components_required":counts[threshold],"total_components":len(ordered),"threshold_is_descriptive":True})
            root_summary_rows.append({"dataset":dataset,"root_cluster":root,"largest_component_mass_fraction":ordered.U_mass_fraction_within_root.iloc[0],
                "top5_mass_fraction":ordered.head(5).U_mass_fraction_within_root.sum(),"top10_mass_fraction":ordered.head(10).U_mass_fraction_within_root.sum(),
                "top20_mass_fraction":ordered.head(20).U_mass_fraction_within_root.sum(),"n_for_70pct":counts[.70],"n_for_80pct":counts[.80],
                "n_for_90pct":counts[.90],"n_for_95pct":counts[.95]})

        tier_map={(r["root_cluster"],int(r["component_id"])):r["interpretation_tier"] for r in tier_rows if r["dataset"]==dataset}
        assoc_map={(r["root_cluster"],int(r["component_id"])):r for r in assoc_rows if r["dataset"]==dataset}
        coord_lookup={}
        for crow in comp.itertuples(index=False):
            root=str(crow.root_cluster); cid=int(crow.component_id); ri=root_index[root]
            ids=[int(x) for x in str(crow.node_ids).split("|") if x]
            g=nx.Graph(); g.add_nodes_from(ids)
            sub=mst[(mst.root_cluster.astype(str)==root)&(mst.component_id.astype(int)==cid)]
            for edge in sub.itertuples(index=False): g.add_edge(int(edge.source),int(edge.target),cost=float(edge.edge_cost))
            anchors_in={n:w for n,w in anchor_maps.get(root,{}).items() if n in set(ids)}
            min_dist={n:np.nan for n in ids}; weighted_dist={n:np.nan for n in ids}
            if anchors_in:
                distances={a:nx.single_source_dijkstra_path_length(g,a,weight="cost") for a in anchors_in}
                norm=sum(anchors_in.values())
                for n in ids:
                    min_dist[n]=min(distances[a][n] for a in anchors_in)
                    weighted_dist[n]=sum((w/norm)*distances[a][n] for a,w in anchors_in.items())
            coord_lookup[(root,cid)]={"min":min_dist,"weighted":weighted_dist}
            for n in ids:
                for ctype,value,meaning,directional in [
                    ("minimum_anchor_distance",min_dist[n],"structural depth only",False),
                    ("anchor_weighted_distance",weighted_dist[n],"root-distribution-relative structural distance",False),
                    ("H_gradient",H[n,ri],"response gradient",False),("U_gradient",U[n,ri],"compatibility-adjusted response gradient",False)]:
                    coordinate_rows.append({"dataset":dataset,"root_cluster":root,"component_id":cid,"node_id":n,"node_name":nodes.iloc[n].node_name,
                        "coordinate_type":ctype,"coordinate_value":value,"interpretation":meaning,"whether_directional":directional,
                        "whether_pseudotime":False,"limitations":"structural/response coordinate; not biological time"})
            segments=segment_tree(g); dataset_segments[(root,cid)]=[]
            for sid,path in enumerate(segments):
                seq="|".join(map(str,path)); seg_hash=sh(f"{dataset}|{root}|{cid}|{seq}")
                length=sum(float(g[a][b]["cost"]) for a,b in zip(path[:-1],path[1:]))
                start_type=node_type(g,path[0]); end_type=node_type(g,path[-1]); weight=sum(anchors_in.get(n,0) for n in path)
                interp=interp_map.get((root,cid)); bio_status=interp.interpretation_status if interp else "unresolved"
                rec={"dataset":dataset,"root_cluster":root,"component_id":cid,"segment_id":sid,"canonical_segment_hash":seg_hash,
                    "start_node":path[0],"end_node":path[-1],"node_sequence":seq,"n_nodes":len(path),"path_length":length,
                    "start_type":start_type,"end_type":end_type,"contains_anchor":weight>0,"anchor_weight":weight,
                    "U_mass":float(U[path,ri].sum()),"bootstrap_recurrence":np.nan,"edge_recurrence":np.nan,
                    "orientation_status":"not_applicable_singleton" if len(path)==1 else "undirected_no_evidence",
                    "biological_interpretation_status":bio_status}
                segment_rows.append(rec); dataset_segments[(root,cid)].append(rec)
            for node in ids:
                nt=node_type(g,node)
                base={"dataset":dataset,"root_cluster":root,"component_id":cid,"node_id":node,"node_name":nodes.iloc[node].node_name,"degree":g.degree(node)}
                if nt=="junction": junction_rows.append(base)
                if nt=="tip": tip_rows.append(base)
            branch_summary.append({"dataset":dataset,"root_cluster":root,"component_id":cid,"n_segments":len(segments),
                                   "n_tips":sum(g.degree(n)==1 for n in ids),"n_junctions":sum(g.degree(n)>=3 for n in ids),
                                   "singleton":len(ids)==1,"mst_edges_unchanged":True})
            for edge in sub.itertuples(index=False):
                orientation_rows.append({"dataset":dataset,"root_cluster":root,"component_id":cid,"source":int(edge.source),"target":int(edge.target),
                    "evidence_available":False,"inferred_direction":"","evidence_strength":np.nan,"bootstrap_direction_agreement":np.nan,
                    "structural_distance_concordance":np.nan,"H_gradient_concordance":np.nan,"U_gradient_concordance":np.nan,
                    "conflict_status":"none","missing_status":"no_frozen_direction_evidence","orientation_status":"undirected_no_evidence",
                    "edge_retained":True})
            orientation_summary.append({"dataset":dataset,"root_cluster":root,"component_id":cid,"n_mst_edges":len(sub),
                "oriented_high_confidence":0,"oriented_partial_support":0,"undirected_no_evidence":len(sub),
                "undirected_conflicting_evidence":0,"orientation_coverage":0.0 if len(sub) else np.nan,
                "status":"not_applicable_singleton" if len(sub)==0 else "undirected_no_evidence"})

            tier=tier_map[(root,cid)]; ar=assoc_map[(root,cid)]; interp=interp_map.get((root,cid)); label=interp.candidate_process_chinese if interp else "未解析"
            supported=bool(interp and str(interp.interpretation_status).startswith("candidate"))
            confidence="moderate" if tier.startswith("TIER_A") and supported else ("low" if supported else "unresolved")
            if tier.startswith(("TIER_A","TIER_B")):
                mrow={"dataset":dataset,"root_cluster":root,"component_id":cid,"component_hash":crow.component_hash,
                    "dominant_root":root,"root_anchor_mass":ar["exact_anchor_weight"],"major_cell_identity":interp.composition_evidence if interp else "",
                    "functional_program":label,"top_markers":topgene_map.get((root,cid),""),"top_pathways":label,
                    "branch_count":len(segments),"tip_programs":label,"junction_programs":label,
                    "orientation_coverage":0.0,"bootstrap_recurrence":np.nan,"uncertainty":"component-level recurrence unavailable; final label pending review",
                    "shared_root_status":"shared" if ar["shared_root_count"]>1 else "root_dominant","confidence":confidence}
                major_rows.append(mrow)
            for seg in dataset_segments[(root,cid)]:
                branch_interp.append({**{k:seg[k] for k in ["dataset","root_cluster","component_id","segment_id","canonical_segment_hash"]},
                    "biological_program":label,"confidence":confidence,"orientation_status":seg["orientation_status"],
                    "interpretation":"inherits component-level candidate; branch-specific dynamics not testable without segment recurrence"})
            for rec in [x for x in tip_rows if x["dataset"]==dataset and x["root_cluster"]==root and x["component_id"]==cid]:
                tip_interp.append({**rec,"biological_program":label,"confidence":confidence,"interpretation_status":"component_inherited_pending_tip_specific_evidence"})
            for rec in [x for x in junction_rows if x["dataset"]==dataset and x["root_cluster"]==root and x["component_id"]==cid]:
                junction_interp.append({**rec,"biological_program":label,"confidence":confidence,"interpretation_status":"component_inherited_pending_junction_specific_evidence"})
            if tier.startswith(("TIER_A","TIER_B")):
                if ar["shared_root_count"]>1: ready="shared_multiroot_structural_candidate"
                elif not supported: ready="stable_component_but_biology_unresolved"
                else: ready="stable_undirected_structural_candidate"
            elif tier.startswith("TIER_E"): ready="fragmented_tail_only"
            else: ready="unstable_not_reportable"
            readiness_rows.append({"dataset":dataset,"root_cluster":root,"component_id":cid,"component_hash":crow.component_hash,
                "stable_structure_exists":tier.startswith(("TIER_A","TIER_B")),"root_association_clear":ar["root_dominance_fraction"],
                "branch_segmentation_stable":"not_established_component_recurrence_missing","orientation_supported":False,
                "biological_program_coherent":supported,"tip_states_interpretable":False,"root_redundancy":ar["shared_root_count"]>1,
                "shared_structure":ar["shared_root_count"]>1,"trajectory_candidate_status":ready,
                "independent_trajectory_count_generated":False})
            trace_rows.append({"dataset":dataset,"AMCP_root_cluster":root,
                "exact_anchor_set":f"{tree/'ROOT_ANCHOR_SETS.csv'}#{root}","H_U":f"{tree/'H_BY_NODE.csv'}|{tree/'U_BY_NODE.csv'}",
                "formal_component":crow.component_hash,"MST":f"{tree/'COMPONENT_MST_EDGES.csv'}#{root}:{cid}",
                "branch_segments":"|".join(x["canonical_segment_hash"] for x in dataset_segments[(root,cid)]),
                "marker_evidence":f"{BUNDLE/'interpretation_results_all7'/dataset/'COMPONENT_TOP_GENES.csv'}#{root}:{cid}",
                "pathway_evidence":f"{BUNDLE/'interpretation_results_all7'/dataset/'COMPONENT_PROGRAM_EVIDENCE.csv'}#{root}:{cid}",
                "interpretation":label,"confidence":confidence,"trajectory_candidate_status":ready})

    outputs={
      "ALL7_ROOT_COMPONENT_ASSOCIATION.csv":assoc_rows,"ALL7_COMPONENT_INTERPRETATION_TIERS.csv":tier_rows,
      "ALL7_COMPONENT_MASS_STABILITY_RANKING.csv":rank_rows,"ALL7_COMPONENT_COVERAGE_CURVES.csv":coverage_rows,
      "ALL7_BRANCH_SEGMENTS.csv":segment_rows,"ALL7_BRANCH_JUNCTIONS.csv":junction_rows,"ALL7_BRANCH_TIPS.csv":tip_rows,
      "ALL7_COMPONENT_BRANCH_SUMMARY.csv":branch_summary,"ALL7_ROOT_RELATIVE_STRUCTURAL_COORDINATES.csv":coordinate_rows,
      "ALL7_MST_EDGE_ORIENTATION_AUDIT.csv":orientation_rows,"ALL7_COMPONENT_ORIENTATION_SUMMARY.csv":orientation_summary,
      "ALL7_ORIENTATION_CONFLICTS.csv":conflict_rows,"ALL7_MAJOR_COMPONENT_INTERPRETATION.csv":major_rows,
      "ALL7_BRANCH_INTERPRETATION.csv":branch_interp,"ALL7_TIP_STATE_INTERPRETATION.csv":tip_interp,
      "ALL7_JUNCTION_STATE_INTERPRETATION.csv":junction_interp,"ALL7_TRAJECTORY_CANDIDATE_READINESS.csv":readiness_rows,
      "ALL7_METHOD_TO_BIOLOGY_TRACEABILITY.csv":trace_rows,"ALL7_MAJOR_STRUCTURE_SUMMARY.csv":root_summary_rows}
    for name,rows in outputs.items():
        pd.DataFrame(rows).to_csv(OUT/name,index=False)
    status={"datasets":len(DATASETS),"components":len(assoc_rows),"segments":len(segment_rows),"mst_edges":len(orientation_rows),
            "component_recurrence_available":False,"direction_evidence_available":False,"frozen_tree_mutated":False,
            "status":"POSTFREEZE_STRUCTURE_LAYER_PASS_WITH_UNRESOLVED_STABILITY_AND_ORIENTATION"}
    (OUT/"POSTFREEZE_STRUCTURE_LAYER_STATUS.json").write_text(json.dumps(status,indent=2),encoding="utf-8")
    print("[PASS] ROOT_COMPONENT_ASSOCIATIONS_BUILT")
    print("[PASS] COMPONENT_TIERS_COMPLETED")
    print("[PASS] BRANCH_SEGMENTS_EXTRACTED")
    print("[PASS] ORIENTATION_AUDITED")


if __name__ == "__main__": main()
