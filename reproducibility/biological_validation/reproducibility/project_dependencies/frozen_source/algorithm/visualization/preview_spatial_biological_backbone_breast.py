#!/usr/bin/env python3
"""Evidence-conscious spatial backbone preview for xenium breast C13.

The background uses actual cell coordinates. The displayed angular backbone
uses robust anchors from successive segments of one frozen formal path; it is
for display and is not a newly inferred route.
"""

from __future__ import annotations

import json

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch
import networkx as nx
import numpy as np
import pandas as pd

import preview_angular_all_roots_dualspace_breast as base
import preview_stream_paga_biology_breast as bio


ROOT = "C13"
OUT = base.OUTPUT / "spatial_biological_backbone"
PROGRAMS = [
    ("Luminal identity", ("FOXA1", "GATA3", "MLPH", "AGR3"), "#6655A4"),
    ("Cycling program", ("MKI67", "TOP2A", "CENPF"), "#D87B39"),
    ("CLDN4/CEACAM6-rich", ("CLDN4", "CEACAM6", "KLF5"), "#C5466B"),
    ("Basal-like identity", ("KRT5", "KRT14", "KRT15"), "#238F8D"),
]
NEUTRAL = "#B7BEC7"
INK = "#171B22"


def program_calls(nodes, cache):
    genes = {g:i for i,g in enumerate(cache["genes"].astype(str))}
    ordered = np.asarray(sorted(nodes),int)
    matrix = cache["expression"][ordered]
    scores=[]
    availability=[]
    for name,markers,_ in PROGRAMS:
        present=[g for g in markers if g in genes]
        if len(present)<2:
            raise ValueError(f"Too few measured markers for {name}: {present}")
        x=matrix[:,[genes[g] for g in present]]
        median=np.median(x,axis=0)
        iqr=np.quantile(x,.75,axis=0)-np.quantile(x,.25,axis=0)
        scores.append(np.mean(np.clip((x-median)/(iqr+.1),-3,3),axis=1))
        availability.append((name,"|".join(present)))
    scores=np.column_stack(scores)
    top=np.argmax(scores,axis=1)
    rank=np.sort(scores,axis=1)
    assigned=(rank[:,-1]>.25)&((rank[:,-1]-rank[:,-2])>.15)
    label=np.where(assigned,top,4)
    result=pd.DataFrame({"node_id":ordered,"display_class":label,
                         "top_score":rank[:,-1],"score_margin":rank[:,-1]-rank[:,-2]})
    for k,(name,_,_) in enumerate(PROGRAMS):
        result[f"score_{k}"]=scores[:,k]
        result[f"positive_{k}"]=scores[:,k]>.25
    return result,availability


def main():
    mpl.use("Agg")
    mpl.rcParams.update({"font.family":"sans-serif",
                         "font.sans-serif":["Arial","DejaVu Sans"],
                         "pdf.fonttype":42,"svg.fonttype":"none"})
    OUT.mkdir(parents=True,exist_ok=True)
    paths,_,pt=base.load_formal_paths()
    path=paths[ROOT]
    component_nodes=set(pt.loc[pt.root.eq(ROOT),"node_id"].astype(int))
    raw=base.load_cells()
    cells=raw.loc[raw.node_id.isin(component_nodes)].copy()
    cache=np.load(bio.EXPR,allow_pickle=True)
    calls,availability=program_calls(component_nodes,cache)
    cells=cells.merge(calls[["node_id","display_class"]],on="node_id",
                      how="left",validate="many_to_one")
    if cells.display_class.isna().any():raise ValueError("Unclassified component cells")
    cells["display_class"]=cells.display_class.astype(int)
    coords=cells.groupby("node_id")[["spatial_1","spatial_2"]].mean()
    # Compare representative formal routes; terminal 2 stays closer to the
    # tissue-populated region than the disconnected terminal 1 projection.
    terminal=path["terminals"][1]
    route=nx.shortest_path(path["graph"],path["hub"],terminal)
    source=coords.loc[route].to_numpy(float)
    # Robust anchors from successive segments preserve the path's overall
    # tissue corridor but remove short projection loops and crossings.
    inner=np.arange(1,len(source)-1)
    chunks=[c for c in np.array_split(inner,5) if len(c)]
    backbone=np.vstack([source[0],*[np.median(source[c],axis=0) for c in chunks],source[-1]])
    # Use the original tissue orientation; no coordinate warp or interpolation.
    fig,ax=plt.subplots(figsize=(9.0,6.6),facecolor="white")
    fig.subplots_adjust(left=.035,right=.985,top=.905,bottom=.095)
    for k in [4,0,1,2,3]:
        g=cells.loc[cells.display_class.eq(k)]
        color=NEUTRAL if k==4 else PROGRAMS[k][2]
        ax.scatter(g.spatial_1,g.spatial_2,s=2.1 if k==4 else 3.0,
                   color=color,alpha=.25 if k==4 else .70,
                   linewidths=0,rasterized=True,zorder=1 if k==4 else 2)
    # White casing keeps the black line legible over tens of thousands of cells.
    ax.plot(backbone[:,0],backbone[:,1],color="white",lw=5.9,
            solid_joinstyle="round",solid_capstyle="round",zorder=5)
    ax.plot(backbone[:,0],backbone[:,1],color=INK,lw=2.9,
            solid_joinstyle="round",solid_capstyle="round",zorder=6)
    lengths=np.linalg.norm(np.diff(backbone,axis=0),axis=1)
    cum=np.r_[0,np.cumsum(lengths)]
    # Arrows indicate display root-to-tip order, not a claim about every
    # individual edge direction on this simplified polyline.
    for fraction in (.22,.49,.77):
        target=fraction*cum[-1]
        seg=min(np.searchsorted(cum,target,side="right")-1,len(lengths)-1)
        a,b=backbone[seg],backbone[seg+1]
        if lengths[seg]<1e-6:continue
        start=a+.25*(b-a);end=a+.80*(b-a)
        ax.add_patch(FancyArrowPatch(start,end,arrowstyle="-|>",
                                     mutation_scale=12,lw=1.8,
                                     facecolor=INK,edgecolor=INK,zorder=7))
    ax.scatter(*backbone[0],marker="*",s=240,c=INK,edgecolors="white",lw=.9,zorder=9)
    ax.scatter(*backbone[-1],s=90,facecolors="white",edgecolors=INK,lw=1.9,zorder=9)
    ax.annotate("ROOT",backbone[0],xytext=(9,9),textcoords="offset points",
                fontsize=9.2,fontweight="bold",color=INK,zorder=10)
    # Compact inset legend, no on-cloud text labels.
    handles=[Line2D([],[],ls="",marker="o",markersize=6.0,
                    markerfacecolor=c,markeredgecolor="none",label=name)
             for name,_,c in PROGRAMS]
    handles.append(Line2D([],[],ls="",marker="o",markersize=6.0,
                          markerfacecolor=NEUTRAL,markeredgecolor="none",
                          label="Unresolved"))
    leg=ax.legend(handles=handles,title="Dominant marker program",
                  loc="upper right",bbox_to_anchor=(.995,.995),
                  frameon=True,facecolor="white",edgecolor="#D9DEE3",
                  framealpha=.96,fontsize=8.0,title_fontsize=8.4,
                  handletextpad=.35,labelspacing=.32,borderpad=.65)
    leg._legend_box.align="left"
    xy=cells[["spatial_1","spatial_2"]].to_numpy(float)
    lo=np.quantile(xy,.002,axis=0);hi=np.quantile(xy,.998,axis=0)
    lo=np.minimum(lo,backbone.min(axis=0));hi=np.maximum(hi,backbone.max(axis=0))
    padding=.06*(hi-lo)
    ax.set_xlim(lo[0]-padding[0],hi[0]+padding[0])
    ax.set_ylim(lo[1]-padding[1],hi[1]+padding[1])
    ax.set_aspect("equal",adjustable="box")
    ax.set_xticks([]);ax.set_yticks([])
    for spine in ax.spines.values():spine.set_visible(False)
    fig.text(.035,.97,"R0 · C13  |  spatial trajectory and marker states",
             va="top",fontsize=14.5,fontweight="bold",color=INK)
    fig.text(.035,.022,"One representative formal route, simplified for display; star = root, open circle = selected tip. Colors are exploratory programs, not verified cell types.",
             fontsize=7.2,color="#586574")
    stem=OUT/"xenium_breast_C13_spatial_biological_backbone"
    fig.savefig(stem.with_suffix(".png"),dpi=300)
    fig.savefig(stem.with_suffix(".pdf"))
    fig.savefig(stem.with_suffix(".svg"))
    plt.close(fig)
    summary=cells.display_class.value_counts().rename_axis("display_class").reset_index(name="n_cells")
    summary["label"]=summary.display_class.map({i:p[0] for i,p in enumerate(PROGRAMS)}|{4:"Unresolved"})
    summary["fraction"]=summary.n_cells/len(cells)
    summary.to_csv(OUT/"label_counts.csv",index=False)
    calls.to_csv(OUT/"node_program_scores.csv",index=False)
    (OUT/"figure_methods.json").write_text(json.dumps({
        "conclusion":"selected C13 root-to-tip spatial route crosses heterogeneous epithelial marker states",
        "evidence":"frozen formal route plus raw tissue coordinates and node-aggregated marker expression",
        "archetype":"image plate + quant",
        "selected_terminal_index":1,
        "route_nodes":len(route),"display_vertices":len(backbone),
        "display_backbone":"root, median XY of five successive route segments, tip",
        "color_rule":"highest robust marker score >0.25 and margin >0.15; otherwise unresolved",
        "multilabel_audit":"all independent marker-program scores and positivity flags are retained in node_program_scores.csv; a single dominant score is used only for point color",
        "marker_coverage":availability,
        "review_risks":["display backbone is simplified","colors are marker programs, not validated cell types",
                        "one route does not summarize all root branches","arrowheads mark route order, not formal direction of every edge"]
    },indent=2),encoding="utf-8")
    print(summary.to_string(index=False));print("route nodes",len(route),"display vertices",len(backbone))


if __name__=="__main__":main()
