#!/usr/bin/env python3
"""Figure 2 redesign using the exact frozen coordinates and trees of Figure 1.

Candidate = complete MST of each selected component; representative = the
root-to-requested-tip subtree displayed in Figure 1. Cross-root contacts are
geometric candidates only, not inferred promotion or inhibition calls.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch
import networkx as nx
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

import preview_angular_all_roots_dualspace_breast as base


OUT = base.PROJECT / "outputs" / "Figure2_redesign_xenium_breast"
PANELS = OUT / "panels"
RELATION = base.PROJECT / "outputs" / "v7_8_1_exact_mapping_generic_relation_layer_FROZEN"
CANDIDATE_RELATION = base.PROJECT / "outputs" / "NicheForest_paper_frozen_candidate" / "P6_frozen_breast"
EVENT_WINDOWS = (base.PROJECT / "outputs" / "NicheForest_current_frozen_complete_package_20260812"
                 / "source_data" / "breast_candidate_relations" / "BREAST_CANDIDATE_RELATION_EVENT_WINDOWS.csv")
ROOTS = base.ROOTS
COLORS = base.LINE
INK = "#17212b"
MUTED = "#596777"
LIGHT = "#d4dbe1"
BG = "#e6eaee"


def style():
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
        "pdf.fonttype": 42, "svg.fonttype": "none", "savefig.facecolor": "white",
    })


def load():
    paths, node_color, pts = base.load_formal_paths()
    cells = base.load_cells()
    pos = cells.groupby("node_id", sort=True).agg(x=("spatial_1", "mean"), y=("spatial_2", "mean"))
    emb = pd.read_csv(base.EMBED / "xenium_breast_metacells_selected_umap.csv").set_index("node_id")
    pos = pos.join(emb[["umap_1", "umap_2"]], validate="one_to_one")
    if pos.isna().any().any() or len(pos) != 5405:
        raise ValueError("Figure 1 metacell coordinates do not align")
    u = pd.read_csv(base.TREE / "U_BY_NODE.csv").set_index("node_id")
    u = u.loc[pos.index, [f"U_{r}" for r in ROOTS]].to_numpy(float)
    if not np.isfinite(u).all() or (u < 0).any():
        raise ValueError("Invalid root-affinity matrix")
    cells = cells.merge(node_color[["node_id", "root", "pt_display"]],
                        on="node_id", how="left", validate="many_to_one")
    cell_colors = base.cell_rgba(cells)
    mst = pd.read_csv(base.TREE / "COMPONENT_MST_EDGES.csv")
    candidates = {}
    for r in ROOTS:
        p = paths[r]
        cand = mst.loc[(mst.root_cluster == r) & (mst.component_id == p["component"])
                       & (mst.component_hash == p["lookup"][next(iter(p["lookup"]))].component_hash)]
        if len(cand) < len(p["graph"].edges):
            raise ValueError(f"Candidate graph missing for {r}")
        candidates[r] = cand
    relations = pd.read_csv(RELATION / "FINAL_SUPPORTED_RELATION_EDGES.csv")
    relations = relations.loc[relations.dataset.eq("xenium_breast")].copy()
    priors = pd.read_csv(RELATION / "FINAL_OPERATIONAL_BRANCH_PRIORS.csv")
    priors = priors.loc[priors.dataset.eq("xenium_breast")].copy()
    a0 = pd.read_csv(RELATION / "A0_TRAJECTORY_EDGES_READONLY.csv")
    a0 = a0.loc[a0.dataset.eq("xenium_breast")].copy()
    expected = {("C00", "C13"), ("C00", "C21"), ("C21", "C13")}
    actual = set(zip(relations.source_root, relations.receiver_root))
    if (actual != expected or not relations.relation_type.eq("promotion_like").all()
            or not relations.generic_relation_pass.all()
            or not relations.network_status.eq("supported_independent").all()):
        raise ValueError("Frozen breast relation set differs from expected release")
    if set(zip(priors.source_root, priors.receiver_root)) != expected:
        raise ValueError("Relation and branch-prior tables do not align")
    candidate_relations = pd.read_csv(CANDIDATE_RELATION / "P6_RELATION_ABSTENTION_AUDIT.csv")
    event_windows = pd.read_csv(EVENT_WINDOWS)
    if (len(candidate_relations) != 6 or candidate_relations.event_type.value_counts().to_dict()
            != {"promotion": 4, "inhibition": 2}
            or candidate_relations.is_called.astype(str).str.lower().isin(["true","1"]).any()):
        raise ValueError("Prior candidate relation audit differs from the frozen P6 result")
    if set(zip(candidate_relations.source_root,candidate_relations.receiver_root)) != set(zip(event_windows.source_root,event_windows.receiver_root)):
        raise ValueError("Candidate audit and event windows do not align")
    return dict(paths=paths, cells=cells, cell_colors=cell_colors,
                pos=pos, pts=pts, u=u, candidates=candidates,
                relations=relations, priors=priors, a0=a0,
                candidate_relations=candidate_relations,event_windows=event_windows)


def xy(data, space):
    p = data["pos"]
    return p[["umap_1", "umap_2"]].to_numpy() if space == "umap" else p[["x", "y"]].to_numpy()


def limits(ax, data, space, local=None):
    if local is None:
        if space == "umap":
            ax.set_xlim(.1, 9.85); ax.set_ylim(6.55, 16.45)
        else:
            ax.set_xlim(0, 7600); ax.set_ylim(5550, 0)
    else:
        v = xy(data, space)[list(local)]
        lo = v.min(0); hi = v.max(0); pad = np.maximum((hi-lo)*.16, .3 if space == "umap" else 150)
        ax.set_xlim(lo[0]-pad[0], hi[0]+pad[0])
        ax.set_ylim(hi[1]+pad[1], lo[1]-pad[1]) if space == "spatial" else ax.set_ylim(lo[1]-pad[1], hi[1]+pad[1])
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(False)


def bg(ax, data, space, root=None, alpha=.30, raw=False):
    if raw:
        c = data["cells"]
        ax.scatter(c["umap_1" if space == "umap" else "spatial_1"],
                   c["umap_2" if space == "umap" else "spatial_2"], s=.58,
                   color="#bdc7d0", alpha=.38, linewidth=0, rasterized=True, zorder=0)
    else:
        co = xy(data, space)
        ax.scatter(co[:,0], co[:,1], s=1.6, color=BG, alpha=.65,
                   linewidth=0, rasterized=True, zorder=0)
    if root:
        ids = np.array(sorted(data["paths"][root]["graph"].nodes), int)
        co = xy(data, space)[ids]
        ax.scatter(co[:,0], co[:,1], s=5, color=COLORS[root], alpha=alpha,
                   linewidth=0, rasterized=True, zorder=1)
    limits(ax, data, space)


def edges(ax, data, space, frame, color, lw, alpha, z=2):
    if isinstance(frame, nx.Graph):
        pair = np.asarray(list(frame.edges), int)
    else:
        pair = frame[["source", "target"]].to_numpy(int)
    if len(pair):
        ax.add_collection(LineCollection(xy(data,space)[pair], color=color,
                                         lw=lw, alpha=alpha, zorder=z, capstyle="round"))


def rootmark(ax, data, space, root):
    p=data["paths"][root]; q=xy(data,space)[p["hub"]]
    ax.scatter(*q, s=52, marker="*", facecolor="white", edgecolor=INK, lw=1.1, zorder=7)


def formal_edges(ax, data, space, roots=ROOTS, arrow_limit=4):
    xcol,ycol=("umap_1","umap_2") if space=="umap" else ("x","y")
    base.draw_edges(ax,data["paths"],data["pos"],xcol,ycol,
                    roots_to_draw=roots,arrow_limit=arrow_limit)


def title(ax, text):
    ax.set_title(text, loc="left", fontsize=10, fontweight="bold", color=INK, pad=6)


def panel(data, group, idx, draw, title_text, space="umap", root=None, figsize=(4.8,3.8)):
    fig, ax=plt.subplots(figsize=figsize, dpi=200, facecolor="white")
    fig.subplots_adjust(left=.03,right=.97,bottom=.06,top=.88)
    draw(ax)
    title(ax,title_text)
    path=PANELS/f"{group}{idx}.png"
    fig.savefig(path,dpi=220)
    plt.close(fig)
    return path


def main():
    style(); OUT.mkdir(parents=True,exist_ok=True); PANELS.mkdir(exist_ok=True)
    d=load()
    made={}
    # A: the full selected-component MST, not the old P6 edge cloud.
    for j,r in enumerate(ROOTS,1):
        def draw(ax,r=r):
            bg(ax,d,"umap",r,alpha=.42)
            edges(ax,d,"umap",d["candidates"][r],COLORS[r],.54,.53)
            rootmark(ax,d,"umap",r)
        made[f"A{j}"]=panel(d,"A",j,draw,f"({j})  {base.ROOT_LABELS[r]} · candidate component")

    # B: relative affinity from the same frozen U matrix as Figure 1.
    u=d["u"]; total=u.sum(1); covered=total>0
    share=np.divide(u,total[:,None],out=np.zeros_like(u),where=total[:,None]>0)
    lead=share.argmax(1); second=np.sort(share,axis=1)[:,-2]
    ent=-(share*np.log(np.maximum(share,1e-15))).sum(1)/np.log(3)
    co=xy(d,"umap")
    def b1(ax):
        bg(ax,d,"umap")
        for k,r in enumerate(ROOTS):
            ii=covered&(lead==k)
            ax.scatter(co[ii,0],co[ii,1],s=2.6,color=COLORS[r],alpha=.80,lw=0,rasterized=True)
        ax.legend([Line2D([],[],marker="o",ls="",color=COLORS[r]) for r in ROOTS],
                  [base.ROOT_LABELS[r] for r in ROOTS],loc="upper right",frameon=False,fontsize=6)
    made["B1"]=panel(d,"B",1,b1,"(1)  Primary root affinity")
    def b2(ax):
        bg(ax,d,"umap")
        for mask,color in [(covered&(second<.20),"#6d8dab"),(covered&(second>=.20),"#d29142")]:
            ax.scatter(co[mask,0],co[mask,1],s=2.6,color=color,alpha=.78,lw=0,rasterized=True)
        ax.legend([Line2D([],[],marker="o",ls="",color=c) for c in ["#6d8dab","#d29142"]],
                  ["root-skewed","shared affinity"],loc="upper right",frameon=False,fontsize=6)
    made["B2"]=panel(d,"B",2,b2,"(2)  Shared versus root-skewed")
    def b3(ax):
        bg(ax,d,"umap")
        sc=ax.scatter(co[covered,0],co[covered,1],s=2.7,c=ent[covered],cmap="magma_r",
                      vmin=0,vmax=1,alpha=.86,lw=0,rasterized=True)
        cb=plt.colorbar(sc,ax=ax,fraction=.035,pad=.01,shrink=.75)
        cb.set_label("normalized entropy",fontsize=6);cb.ax.tick_params(labelsize=6)
    made["B3"]=panel(d,"B",3,b3,"(3)  Root-affinity ambiguity")

    # C: candidate structure and root-conditioned pseudotime in both spaces.
    for j,space,kind in [(1,"umap","graph"),(2,"spatial","graph"),(3,"umap","time"),(4,"spatial","time")]:
        def draw(ax,space=space,kind=kind):
            bg(ax,d,space,raw=space=="spatial")
            if kind=="graph":
                formal_edges(ax,d,space,arrow_limit=3)
            else:
                c=d["cells"]
                cx="umap_1" if space=="umap" else "spatial_1"
                cy="umap_2" if space=="umap" else "spatial_2"
                ax.scatter(c[cx],c[cy],s=.72 if space=="spatial" else 1.1,
                           c=d["cell_colors"],lw=0,rasterized=True,zorder=2)
                for r in ROOTS:rootmark(ax,d,space,r)
        name=("UMAP" if space=="umap" else "Tissue")+(" representative graph" if kind=="graph" else " pseudotime (dark → light)")
        made[f"C{j}"]=panel(d,"C",j,draw,f"({j})  {name}")

    # D preserves the original candidate-relation question. The P6 event
    # evidence is never promoted to a formal relation call. Latest Figure 1
    # coordinates/representative trajectories are spatial context only.
    old_to_new={"R0":"C13","R1":"C00","R2":"C21"}
    event_colors={"promotion":"#218a78","inhibition":"#bf4a58","collision":"#7751a8"}
    event_rows=[]
    co=xy(d,"spatial")
    windows={(r.source_root,r.receiver_root):r for r in d["event_windows"].itertuples()}
    for number,row in enumerate(d["candidate_relations"].itertuples(),1):
        window=windows[row.source_root,row.receiver_root]
        ids=np.array([int(value[2:]) for value in str(window.localized_support_unit_ids).split(";")
                      if value.startswith("MC")],dtype=int)
        if not len(ids) or ids.max()>=len(co):
            raise ValueError(f"Candidate E{number} has no aligned support metacells")
        middle=np.median(co[ids],axis=0)
        medoid=int(ids[np.argmin(np.linalg.norm(co[ids]-middle,axis=1))])
        event_rows.append(dict(number=number,source=row.source_root,receiver=row.receiver_root,
                               kind=row.event_type,ids=ids,medoid=medoid,
                               support=float(window.localized_branch_support_fraction)))
    if [(e["source"],e["receiver"],e["kind"]) for e in event_rows[:2]] != [
            ("R0","R1","promotion"),("R0","R2","inhibition")]:
        raise ValueError("Original E1/E2 candidate definitions changed")

    def d1(ax):
        bg(ax,d,"spatial",raw=True)
        for r in ROOTS:
            edges(ax,d,"spatial",d["paths"][r]["graph"],COLORS[r],.9,.77)
            rootmark(ax,d,"spatial",r)
        offsets={1:(90,-85),2:(-215,145),3:(140,-90),4:(-145,-115),
                 5:(100,-80),6:(110,105)}
        for event in event_rows:
            color=event_colors[event["kind"]]
            x,y=co[event["medoid"]]
            sx,sy=co[d["paths"][old_to_new[event["source"]]]["hub"]]
            ax.plot([sx,x],[sy,y],ls=(0,(4,3)),lw=.9,color=color,alpha=.48,zorder=4)
            ax.scatter(x,y,s=50,facecolor="white",edgecolor=color,lw=1.4,zorder=7)
            dx,dy=offsets[event["number"]]
            ax.plot([x,x+dx*.76],[y,y+dy*.76],color=color,lw=.6,alpha=.8,zorder=7)
            ax.text(x+dx,y+dy,f"E{event['number']}",color=color,fontsize=7.6,
                    fontweight="bold",ha="center",zorder=8,
                    bbox=dict(facecolor="white",edgecolor="none",alpha=.90,pad=.4))
        handles=[Line2D([],[],color=event_colors[t],ls="--",lw=1.5,label=label)
                 for t,label in [("promotion","promotion-like candidate"),
                                 ("inhibition","inhibition-like candidate")]]
        ax.legend(handles=handles,loc="lower right",frameon=True,facecolor="white",
                  edgecolor="none",fontsize=6.2,title="Tested, not called",
                  title_fontsize=6.5)
    made["D1"]=panel(d,"D",1,d1,"(1)  Six cross-tree candidate events in tissue")

    for n,event in [(2,event_rows[0]),(3,event_rows[1])]:
        def draw(ax,event=event):
            mid=co[event["medoid"]]
            radius=930 if event["number"]==1 else 620
            center=mid if event["number"]==1 else np.array([mid[0],900.0])
            cell=d["cells"]
            keep=(cell.spatial_1.between(center[0]-radius,center[0]+radius)
                  & cell.spatial_2.between(center[1]-radius,center[1]+radius)).to_numpy()
            ax.scatter(cell.loc[keep,"spatial_1"],cell.loc[keep,"spatial_2"],
                       s=.9,c=d["cell_colors"][keep],lw=0,rasterized=True,zorder=0)
            for root_label in [event["source"],event["receiver"]]:
                root=old_to_new[root_label]
                edges(ax,d,"spatial",d["paths"][root]["graph"],COLORS[root],1.05,.87)
            inside=np.linalg.norm(co[event["ids"]]-center,axis=1)<radius*1.10
            supports=co[event["ids"][inside]]
            ax.scatter(supports[:,0],supports[:,1],s=14,facecolor="none",
                       edgecolor=event_colors[event["kind"]],lw=.85,zorder=6)
            ax.scatter(mid[0],mid[1],s=90,marker="*",facecolor=event_colors[event["kind"]],
                       edgecolor="white",lw=.8,zorder=8)
            ax.set_xlim(center[0]-radius,center[0]+radius)
            ax.set_ylim(center[1]+radius,center[1]-radius)
            ax.set_aspect("equal");ax.set_xticks([]);ax.set_yticks([])
            for spine in ax.spines.values():spine.set_visible(False)
            ax.text(.02,.98,"candidate only · formal call: no",transform=ax.transAxes,
                    ha="left",va="top",fontsize=7,color=INK,
                    bbox=dict(facecolor="white",edgecolor="none",alpha=.92,pad=2))
            ax.text(.02,.03,"outlined metacells: event-local support",transform=ax.transAxes,
                    ha="left",va="bottom",fontsize=6.2,color=event_colors[event["kind"]],
                    bbox=dict(facecolor="white",edgecolor="none",alpha=.92,pad=1))
        title_text=(f"({n})  E{event['number']} · {event['kind']}-like candidate "
                    f"({event['source']} → {event['receiver']})")
        made[f"D{n}"]=panel(d,"D",n,draw,title_text)

    # E: direct before/after comparison, same frozen graph in both spaces.
    for j,space,kind in [(1,"umap","candidate"),(2,"umap","final"),(3,"spatial","candidate"),(4,"spatial","final")]:
        def draw(ax,space=space,kind=kind):
            bg(ax,d,space,raw=space=="spatial")
            for r in ROOTS:
                frame=d["candidates"][r] if kind=="candidate" else d["paths"][r]["graph"]
                if kind=="candidate":
                    edges(ax,d,space,frame,COLORS[r],.50,.27)
                    rootmark(ax,d,space,r)
            if kind=="final": formal_edges(ax,d,space,arrow_limit=3)
        made[f"E{j}"]=panel(d,"E",j,draw,f"({j})  {space.upper() if space=='umap' else 'Tissue'} · {kind}")

    # An aligned, title-free five-row plate; every small panel is also saved.
    fig=plt.figure(figsize=(16,20.8),facecolor="white")
    gs=fig.add_gridspec(5,12,left=.025,right=.98,top=.987,bottom=.025,
                        height_ratios=[1,1,1.03,1.03,1.02],hspace=.35,wspace=.11)
    sections=[("A","Root-specific candidate components",3),
              ("B","Root affinity and ambiguity",3),
              ("C","Representative topology and pseudotime",4),
              ("D","Candidate cross-tree relation hypotheses",3),
              ("E","Candidate versus representative trajectories",4)]
    for row,(letter,heading,count) in enumerate(sections):
        for j in range(1,count+1):
            span=12//count; ax=fig.add_subplot(gs[row,(j-1)*span:j*span]);ax.axis("off")
            ax.imshow(plt.imread(made[f"{letter}{j}"]),interpolation="lanczos")
        top=gs[row,0].get_position(fig).y1
        fig.text(.025,min(.999,top+.008),f"{letter}  {heading}",ha="left",va="bottom",
                 fontsize=14,fontweight="bold",color=INK)
    fig.text(.025,.012,"Figure 1 coordinates and representative paths provide spatial context. D retains the prior six tested relation hypotheses (4 promotion-like, 2 inhibition-like); none was formally called in that candidate analysis. Dashed links indicate hypotheses, not physical tracks or molecular causation.",
             fontsize=7.2,color=MUTED)
    stem=OUT/"Figure2_redesigned_xenium_breast"
    fig.savefig(stem.with_suffix(".png"),dpi=220)
    fig.savefig(stem.with_suffix(".pdf"))
    fig.savefig(stem.with_suffix(".svg"))
    plt.close(fig)
    source=d["candidate_relations"][["source_root","receiver_root","event_type",
                                      "affected_branch","is_called","refinement_eligible",
                                      "primary_channel_q"]].copy()
    source.insert(0,"event_id",[f"E{i}" for i in range(1,len(source)+1)])
    source["localized_support_fraction"]=[e["support"] for e in event_rows]
    source.to_csv(OUT/"Figure2_D_relation_source_data.csv",index=False)
    (OUT/"provenance.json").write_text(json.dumps({
        "figure1_embedding":str(base.EMBED),"figure1_selected_tree_audit":str(base.AUDIT_PATH),
        "candidate_definition":"full MST of selected component",
        "representative_definition":"Figure 1 root-to-requested-tip subtree",
        "D_relation_scope":"Prior tested candidate hypotheses, shown against Figure 1 spatial coordinates as context only; not the current formal supported-relation layer",
        "D_events":source.to_dict("records"),
        "D_support_marker_definition":"medoid metacell among event-localized support units; not a physical interaction location",
        "root_affinity":"U_BY_NODE; normalized across three roots for display; exploratory, not P6 soft membership",
        "warning":"All six prior breast candidates failed formal relation gates; do not cite D as detected promotion or inhibition"},indent=2),encoding="utf-8")
    print(stem.with_suffix(".png"))


if __name__=="__main__": main()
