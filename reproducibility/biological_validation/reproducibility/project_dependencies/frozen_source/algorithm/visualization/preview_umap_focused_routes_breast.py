#!/usr/bin/env python3
"""Focused, unwarped spatial views of selected frozen formal routes."""

from __future__ import annotations
import json
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
import matplotlib.patheffects as pe
import networkx as nx
import numpy as np
import pandas as pd

import preview_angular_all_roots_dualspace_breast as base
import preview_stream_paga_biology_breast as bio
import preview_root_subway_breast as subway

OUT=base.OUTPUT/"spatial_focused_real_geometry"
# Terminal numbers refer to the order in the frozen representative-route audit.
FOCUS={"C13":0,"C00":0,"C21":1}
SHOW_STATES={"C13":(0,2),"C00":(0,),"C21":(0,2)}
INK="#18212b"

def draw(root,path,full_graph,raw,positions,calls):
    terminal=path["terminals"][FOCUS[root]]
    route=nx.shortest_path(path["graph"],path["hub"],terminal)
    route_set=set(route)
    # Show only cells from route nodes and their immediate formal neighbours.
    nearby=set(route)
    for n in route:
        nearby.update(full_graph.neighbors(n))
    cells=raw.loc[raw.node_id.isin(nearby)].copy()
    cells=cells.merge(calls[["node_id","program_class"]],on="node_id",
                      how="left",validate="many_to_one")
    route_xy=positions.loc[route,["spatial_1","spatial_2"]].to_numpy(float)
    center=route_xy.mean(axis=0)
    _,_,vh=np.linalg.svd(route_xy-center,full_matrices=False)
    basis=vh.T
    if ((route_xy[-1]-route_xy[0])@basis[:,0])<0:basis[:,0]*=-1
    # Pure rigid rotation and translation: every graph edge and cell retains
    # its original UMAP length, bends, and relative location.
    lines=(route_xy-center)@basis
    points=(cells[["spatial_1","spatial_2"]].to_numpy(float)-center)@basis
    cells["x"],cells["y"]=points[:,0],points[:,1]
    fig,ax=plt.subplots(figsize=(8.7,6.5),facecolor="white")
    fig.subplots_adjust(left=.045,right=.97,top=.88,bottom=.14)
    for klass in [3,0,1,2]:
        grp=cells.loc[cells.program_class.eq(klass)]
        if grp.empty:continue
        color=bio.MIXED if klass==3 else bio.PROGRAMS[root][klass][3]
        ax.scatter(grp.x,grp.y,s=2 if klass==3 else 3.3,
                   c=color,alpha=.17 if klass==3 else .67,
                   linewidths=0,rasterized=True,zorder=1 if klass==3 else 2)
    directed=[]
    for i,(u,v) in enumerate(nx.utils.pairwise(route)):
        a,b=lines[i],lines[i+1]
        row=path["lookup"][base.key(u,v)]
        inferred=(row.direction_status=="exact_anchor_outward"
                  and int(row.oriented_source)==u)
        ax.plot([a[0],b[0]],[a[1],b[1]],c=INK,
                lw=2.35 if inferred else 1.65,
                alpha=.96 if inferred else .58,zorder=5,
                solid_capstyle="round")
        if inferred and np.linalg.norm(b-a)>0.25:directed.append((a,b))
    for a,b in directed[::max(1,len(directed)//8)]:
        aa=a+.27*(b-a);bb=a+.83*(b-a)
        ax.add_patch(FancyArrowPatch(aa,bb,arrowstyle="-|>",mutation_scale=11,
                                     lw=1.25,facecolor=INK,edgecolor=INK,zorder=7))
    ax.scatter(*lines[0],marker="*",s=250,c=INK,edgecolors="white",lw=.9,zorder=9)
    ax.scatter(*lines[-1],s=82,facecolors="white",edgecolors=INK,lw=1.8,zorder=9)
    ax.annotate("ROOT",lines[0],xytext=(8,9),textcoords="offset points",
                color=INK,fontsize=10,fontweight="bold",zorder=10,
                path_effects=[pe.withStroke(linewidth=3.5,foreground="white")])
    ax.annotate("TIP",lines[-1],xytext=(9,0),textcoords="offset points",
                color=INK,fontsize=9,fontweight="bold",va="center",zorder=10,
                path_effects=[pe.withStroke(linewidth=3.5,foreground="white")])
    for klass in SHOW_STATES[root]:
        grp=cells.loc[cells.program_class.eq(klass)]
        if len(grp)<40:continue
        # Place direct labels at robust centers of the actual corresponding
        # marker-positive cells; no state label is assigned to a route tip.
        cx,cy=grp[["x","y"]].median().to_numpy(float)
        name=bio.PROGRAMS[root][klass][0]
        ax.annotate(name,(cx,cy),xytext=(0,15),textcoords="offset points",
                    ha="center",va="bottom",fontsize=8.1,fontweight="bold",
                    color=INK,zorder=11,
                    path_effects=[pe.withStroke(linewidth=3.7,foreground="white")])
    ax.set_aspect("equal",adjustable="box")
    xy=np.vstack([points,lines]);mn=xy.min(axis=0);mx=xy.max(axis=0)
    pad=np.maximum((mx-mn)*.11,.4)
    ax.set_xlim(mn[0]-pad[0],mx[0]+pad[0])
    ax.set_ylim(mn[1]-pad[1],mx[1]+pad[1])
    ax.set_xticks([]);ax.set_yticks([])
    for s in ax.spines.values():s.set_visible(False)
    fig.text(.045,.96,f"{base.ROOT_LABELS[root]}  |  focused trajectory in tissue",
             va="top",fontsize=15,fontweight="bold",color=INK)
    fig.text(.045,.916,"One frozen route and nearby cells; original tissue geometry rotated only",
             va="top",fontsize=8.5,color="#5c6876")
    fig.text(.045,.06,"Black = frozen formal path; arrows = inferred direction; open circle = route tip.",
             fontsize=7.8,color="#5c6876")
    fig.text(.045,.034,"Cell colors = exploratory marker programs; grey = unresolved. This route is illustrative, not the whole component.",
             fontsize=7.3,color="#5c6876")
    stem=OUT/f"xenium_breast_{root}_focused_real_spatial"
    fig.savefig(stem.with_suffix(".png"),dpi=260)
    fig.savefig(stem.with_suffix(".pdf"))
    fig.savefig(stem.with_suffix(".svg"))
    plt.close(fig)
    print(root,"route nodes",len(route),"nearby cells",len(cells),"terminal",terminal)

def main():
    mpl.use("Agg")
    mpl.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Arial","DejaVu Sans"],
                         "pdf.fonttype":42,"svg.fonttype":"none"})
    OUT.mkdir(parents=True,exist_ok=True)
    paths,_,all_pt=base.load_formal_paths()
    raw=base.load_cells()
    positions=raw.groupby("node_id").agg(spatial_1=("spatial_1","mean"),
                                          spatial_2=("spatial_2","mean"))
    formal=pd.read_csv(base.DIRECTION/"DIRECTED_COMPONENT_MST_EDGES.csv")
    cache=np.load(bio.EXPR,allow_pickle=True)
    genes={g:i for i,g in enumerate(cache["genes"].astype(str))}
    for root,path in paths.items():
        full=subway.full_component_graph(root,path,formal)
        pt=all_pt.loc[all_pt.root.eq(root)]
        calls=bio.call_programs(root,pt.node_id,cache["expression"],genes)
        draw(root,path,full,raw,positions,calls)
    (OUT/"figure_methods.json").write_text(json.dumps({
        "geometry":"original frozen-node and raw-cell tissue coordinates, rigidly rotated and translated only",
        "route_selection":"C13 terminal 1 (CLDN4-rich region), C00 terminal 1 (longest spatial extent), C21 terminal 2 (cytotoxic-enriched region)",
        "cells":"formal route nodes and their immediate component-tree neighbours",
        "warning":"a focused path does not summarize all component branches; marker labels are exploratory"
    },indent=2),encoding="utf-8")

if __name__=="__main__":main()
