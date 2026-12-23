#!/usr/bin/env python3
"""UMAP-guided elastic display of the frozen breast trajectories.

The graph is unchanged. Node and cell coordinates are a disclosed blend of
their original UMAP positions and a root-oriented, branch-separated layout.
This is a visualization transform, never an inference coordinate system.
"""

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


OUT = base.OUTPUT / "umap_guided_elastic"
INK = "#171e27"


def transform(root, path, full_graph, raw, positions):
    graph = path["graph"]
    subway_xy = subway.subway_layout(path)
    owner, hops = subway.nearest_display_owner(full_graph, graph.nodes)
    nodes = np.array(sorted(graph.nodes), dtype=int)
    original = positions.loc[nodes, ["umap_1", "umap_2"]].to_numpy(float)
    center = np.median(original,axis=0)
    _,_,basis = np.linalg.svd(original-center,full_matrices=False)
    basis=basis.T
    rotated=(original-center)@basis
    depths=np.array([subway_xy[int(n)][0] for n in nodes])
    if np.corrcoef(rotated[:,0],depths)[0,1]<0:
        basis[:,0]*=-1
        rotated[:,0]*=-1
    lo=np.quantile(rotated,.02,axis=0)
    hi=np.quantile(rotated,.98,axis=0)
    span=np.maximum(hi-lo,1e-6)
    norm_nodes=(rotated-lo)/span
    norm_nodes[:,1]=(norm_nodes[:,1]-.5)*4.5
    node_xy = {}
    for i, node in enumerate(nodes):
        depth, lane = subway_xy[int(node)]
        node_xy[int(node)] = np.array([.64*depth+.36*norm_nodes[i,0],
                                       .55*norm_nodes[i,1]+.45*lane])
    root_shift = node_xy[path["hub"]][0]
    for node in node_xy:
        node_xy[node][0] -= root_shift

    cells = raw.loc[raw.node_id.isin(full_graph.nodes)].copy()
    cells["owner"] = cells.node_id.map(owner)
    cells["hops"] = cells.node_id.map(hops)
    # Nearby formal nodes keep actual cell-cloud morphology. Distant projected
    # cells are removed because they would be moved misleadingly far in UMAP.
    cells = cells.loc[cells.hops.le(2)].copy()
    cell_original = cells[["umap_1", "umap_2"]].to_numpy(float)
    cell_norm = ((cell_original-center)@basis-lo)/span
    cell_norm[:,1] = (cell_norm[:,1]-.5)*4.5
    own_xy = np.asarray([node_xy[int(n)] for n in cells.owner], float)
    own_original=positions.loc[cells.owner,["umap_1","umap_2"]].to_numpy(float)
    own_norm=((own_original-center)@basis-lo)/span
    own_norm[:,1] = (own_norm[:,1]-.5)*4.5
    local = cell_norm-own_norm
    # Cap extreme nearest-path assignments while leaving the central 99% of
    # real local UMAP offsets unchanged.
    local[:,0] = np.clip(local[:,0], -.12, .12)
    local[:,1] = np.clip(local[:,1], -.55, .55)
    xy = own_xy + .68*local
    cells["x"], cells["y"] = xy[:,0], xy[:,1]
    return node_xy, cells


def plot_one(root, path, full_graph, raw, positions, calls):
    node_xy, cells = transform(root,path,full_graph,raw,positions)
    cells = cells.merge(calls[["node_id", "program_class"]], on="node_id",
                        how="left", validate="many_to_one")
    fig, ax = plt.subplots(figsize=(8.2,7.1), facecolor="white")
    fig.subplots_adjust(left=.05,right=.97,top=.88,bottom=.13)
    for klass in [3,0,1,2]:
        group = cells.loc[cells.program_class.eq(klass)]
        if group.empty: continue
        color = bio.MIXED if klass == 3 else bio.PROGRAMS[root][klass][3]
        ax.scatter(group.x,group.y,s=2.2 if klass==3 else 3.3,
                   c=color,alpha=.15 if klass==3 else .58,linewidths=0,
                   rasterized=True,zorder=1 if klass==3 else 2)
    directed=[]
    for u,v in nx.bfs_edges(path["graph"],path["hub"]):
        a,b=node_xy[u],node_xy[v]
        row=path["lookup"][base.key(u,v)]
        inferred=row.direction_status=="exact_anchor_outward"
        ax.plot([a[0],b[0]],[a[1],b[1]],c=INK,lw=2.1 if inferred else 1.5,
                alpha=.95 if inferred else .62,solid_capstyle="round",zorder=5)
        if inferred and int(row.oriented_source)==u and np.linalg.norm(b-a)>.045:
            directed.append((a,b))
    for a,b in directed[::max(1,len(directed)//11)]:
        start=a+.25*(b-a);end=a+.85*(b-a)
        ax.add_patch(FancyArrowPatch(start,end,arrowstyle="-|>",mutation_scale=10,
                                     linewidth=1.2,facecolor=INK,edgecolor=INK,zorder=6))
    rx,ry=node_xy[path["hub"]]
    ax.scatter(rx,ry,marker="*",s=225,c=INK,edgecolors="white",linewidths=.8,zorder=9)
    ax.annotate("ROOT",(rx,ry),xytext=(8,10),textcoords="offset points",
                fontsize=10,fontweight="bold",color=INK,
                path_effects=[pe.withStroke(linewidth=3,foreground="white")])
    for n in path["terminals"]:
        x,y=node_xy[n]
        ax.scatter(x,y,s=46,facecolors="white",edgecolors=INK,linewidths=1.4,zorder=9)
    ax.set_aspect("auto")
    xmin,xmax=np.quantile(cells.x,[.001,.999]);ymin,ymax=np.quantile(cells.y,[.001,.999])
    xx=np.array([p[0] for p in node_xy.values()]); yy=np.array([p[1] for p in node_xy.values()])
    xmin=min(xmin,xx.min());xmax=max(xmax,xx.max())
    ymin=min(ymin,yy.min());ymax=max(ymax,yy.max())
    ax.set_xlim(xmin-.12,xmax+.12);ax.set_ylim(ymin-.35,ymax+.5)
    ax.set_xticks([]);ax.set_yticks([])
    for spine in ax.spines.values():spine.set_visible(False)
    fig.text(.05,.96,f"{base.ROOT_LABELS[root]}  |  UMAP-guided trajectory",
             fontsize=15,fontweight="bold",color=INK,va="top")
    fig.text(.05,.92,"Rotated UMAP shape with root-oriented branch separation",
             fontsize=8.3,color="#586675",va="top")
    fig.text(.05,.065,"Marker-program colors; grey = unresolved. Black = frozen formal paths; filled arrows = inferred direction.",
             fontsize=7.6,color="#586675")
    fig.text(.05,.038,"Display coordinates are warped UMAP, not measured distance or pseudotime.",
             fontsize=7.1,color="#586675")
    stem=OUT/f"xenium_breast_{root}_umap_guided_elastic"
    fig.savefig(stem.with_suffix(".png"),dpi=260)
    fig.savefig(stem.with_suffix(".pdf"))
    fig.savefig(stem.with_suffix(".svg"))
    plt.close(fig)
    print(root,"cells",len(cells),"display nodes",len(node_xy),"bounds",(xmin,xmax,ymin,ymax))


def main():
    mpl.use("Agg")
    mpl.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Arial","DejaVu Sans"],
                         "pdf.fonttype":42,"svg.fonttype":"none"})
    OUT.mkdir(parents=True,exist_ok=True)
    paths,_,all_pt=base.load_formal_paths()
    raw=base.load_cells()
    positions=pd.read_csv(base.EMBED/f"{base.DATASET}_metacells_selected_umap.csv").set_index("node_id")
    formal=pd.read_csv(base.DIRECTION/"DIRECTED_COMPONENT_MST_EDGES.csv")
    cache=np.load(bio.EXPR,allow_pickle=True)
    genes={g:i for i,g in enumerate(cache["genes"].astype(str))}
    for root,path in paths.items():
        full=subway.full_component_graph(root,path,formal)
        pt=all_pt.loc[all_pt.root.eq(root)]
        calls=bio.call_programs(root,pt.node_id,cache["expression"],genes)
        plot_one(root,path,full,raw,positions,calls)
    (OUT/"figure_methods.json").write_text(json.dumps({
        "source":"frozen formal graph and original UMAP coordinates",
        "display":"original UMAP rotated by PCA; horizontal 64% graph depth plus 36% UMAP major axis; vertical 55% UMAP minor axis plus 45% branch separation",
        "cells":"original local UMAP offsets around nearest displayed path node; only full-tree nodes within two hops",
        "interpretation":"display transform only, not new trajectories, distances, pseudotime, or fate claims"
    },indent=2),encoding="utf-8")


if __name__=="__main__":main()
