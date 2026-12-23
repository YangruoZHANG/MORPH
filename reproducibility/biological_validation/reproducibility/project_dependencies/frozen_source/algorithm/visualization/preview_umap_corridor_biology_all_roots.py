#!/usr/bin/env python3
"""Three root-specific UMAP views of frozen branches and related cells.

This script uses original UMAP coordinates. It selects cells by both formal
tree proximity and UMAP proximity to the displayed branches. The low-dimensional
lines are visualization of formal edges, not trajectories inferred in UMAP.
"""

from __future__ import annotations

import json

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import networkx as nx
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

import preview_angular_all_roots_dualspace_breast as base
import preview_spatial_corridor_biology_all_roots as spatial
import preview_stream_paga_biology_breast as bio


OUT = base.OUTPUT / "umap_corridor_biology_all_roots"
RADIUS = {"C13": .42, "C00": .42, "C21": .42}
SIMPLIFY_TOLERANCE = {"C13": .10, "C00": .17, "C21": .27}
HOPS = 2


def nearby_nodes(full, route, hops):
    selected=set(route.nodes)
    frontier=set(selected)
    for _ in range(hops):
        frontier=set().union(*(set(full.neighbors(n)) for n in frontier)) - selected
        selected.update(frontier)
    return selected


def plot_root(root,path,full,raw,positions,cache,pseudotime):
    graph=spatial.selected_tree(path,root)
    chains=spatial.structural_chains(graph,path["hub"])
    display=[spatial.display_line(chain,positions,SIMPLIFY_TOLERANCE[root],
                                  ("umap_1","umap_2")) for chain in chains]
    lines=[item[0] for item in display]
    line_nodes=[item[1] for item in display]
    corridor=spatial.sampled_corridor(lines,spacing=.035)
    related=nearby_nodes(full,graph,HOPS)
    candidates=raw.loc[raw.node_id.isin(related)].copy()
    distance,_=cKDTree(corridor).query(candidates[["umap_1","umap_2"]].to_numpy(float))
    cells=candidates.loc[distance<=RADIUS[root]].copy()
    if len(cells)<500:
        raise ValueError(f"{root}: only {len(cells)} related UMAP cells")
    calls,coverage=spatial.classify_nodes(root,full.nodes,cache)
    cells=cells.merge(calls[["node_id","color_class"]],on="node_id",
                      how="left",validate="many_to_one")
    if cells.color_class.isna().any():
        raise ValueError(f"{root}: a related cell has no marker call")
    cells.color_class=cells.color_class.astype(int)
    extent=np.vstack([cells[["umap_1","umap_2"]].to_numpy(float),*lines])
    low=extent.min(axis=0);high=extent.max(axis=0)
    pad=np.maximum((high-low)*.055,.16)
    width,height=high-low+2*pad
    fig_width=8.5
    fig_height=float(np.clip(fig_width*height/width+1.0,5.0,8.3))
    fig,ax=plt.subplots(figsize=(fig_width,fig_height),facecolor="white")
    fig.subplots_adjust(left=.045,right=.975,top=.9,bottom=.105)
    unknown=len(spatial.PROGRAMS[root])
    counts=cells.color_class.value_counts().to_dict()
    for klass in [unknown,*range(unknown)]:
        subset=cells.loc[cells.color_class.eq(klass)]
        if subset.empty:continue
        color=spatial.UNKNOWN if klass==unknown else spatial.PROGRAMS[root][klass][2]
        ax.scatter(subset.umap_1,subset.umap_2,
                   s=3.1 if klass==unknown else 4.0,
                   c=color,alpha=.27 if klass==unknown else .78,
                   linewidths=0,rasterized=True,zorder=1 if klass==unknown else 2)
    for line in lines:
        ax.plot(line[:,0],line[:,1],c="white",lw=4.4,
                solid_capstyle="round",solid_joinstyle="round",zorder=5)
        ax.plot(line[:,0],line[:,1],c=spatial.INK,lw=2.1,
                solid_capstyle="round",solid_joinstyle="round",zorder=6)
    arrow_counts=spatial.add_segment_arrows(ax,lines,line_nodes,pseudotime)
    if arrow_counts["pseudotime"]+arrow_counts["tie_root_to_tip"] != sum(len(x)-1 for x in lines):
        raise AssertionError(f"{root}: a displayed UMAP segment is missing an arrow")
    hub=positions.loc[path["hub"],["umap_1","umap_2"]].to_numpy(float)
    ax.scatter(*hub,marker="*",s=175,c=spatial.INK,edgecolors="white",lw=.7,zorder=10)
    for idx in spatial.TERMINALS[root]:
        node=path["terminals"][idx]
        xy=positions.loc[node,["umap_1","umap_2"]].to_numpy(float)
        ax.scatter(*xy,s=52,facecolors="white",edgecolors=spatial.INK,lw=1.5,zorder=10)
    handles=[]
    for klass,(label,_,color) in enumerate(spatial.PROGRAMS[root]):
        if counts.get(klass,0)==0:continue
        handles.append(Line2D([],[],ls="",marker="o",markersize=6,
                              markerfacecolor=color,markeredgecolor="none",label=label))
    if counts.get(unknown,0):
        handles.append(Line2D([],[],ls="",marker="o",markersize=6,
                              markerfacecolor=spatial.UNKNOWN,markeredgecolor="none",
                              label="Unresolved"))
    legend=ax.legend(handles=handles,title="Related cell marker program",
                     loc="upper right",bbox_to_anchor=(.995,.995),
                     frameon=True,facecolor="white",edgecolor="#D9DFE4",
                     framealpha=.97,fontsize=7.1,title_fontsize=7.7,
                     labelspacing=.25,handletextpad=.35,borderpad=.5)
    legend._legend_box.align="left"
    ax.set_xlim(low[0]-pad[0],high[0]+pad[0])
    ax.set_ylim(low[1]-pad[1],high[1]+pad[1])
    ax.set_aspect("equal",adjustable="box")
    ax.set_xticks([]);ax.set_yticks([])
    for spine in ax.spines.values():spine.set_visible(False)
    fig.text(.045,.965,f"{base.ROOT_LABELS[root]}  |  local UMAP trajectory",
             va="top",fontsize=13.5,fontweight="bold",color=spatial.INK)
    fig.text(.045,.032,"Frozen graph in original UMAP; only graph- and UMAP-nearby cells. "
             "Arrows: increasing pseudotime; ties: root-to-tip display order.",
             fontsize=6.65,color="#5A6876")
    stem=OUT/f"xenium_breast_{root}_local_umap_biology"
    fig.savefig(stem.with_suffix(".png"),dpi=300)
    fig.savefig(stem.with_suffix(".pdf"))
    fig.savefig(stem.with_suffix(".svg"))
    plt.close(fig)
    labels={i:p[0] for i,p in enumerate(spatial.PROGRAMS[root])}|{unknown:"Unresolved"}
    pd.DataFrame([{"root":root,"class":klass,"label":labels[klass],
                   "n_cells":n,"fraction":n/len(cells)}
                  for klass,n in sorted(counts.items())]).to_csv(
                      OUT/f"{root}_local_umap_label_counts.csv",index=False)
    print(root,"related cells",len(cells),"route nodes",graph.number_of_nodes(),
          "display segments",sum(len(x)-1 for x in lines),"arrows",arrow_counts)
    return {"root":root,"related_cells":len(cells),"route_nodes":graph.number_of_nodes(),
            "display_segments":sum(len(x)-1 for x in lines),"arrows":arrow_counts,
            "rdp_tolerance_umap":SIMPLIFY_TOLERANCE[root],
            "umap_radius":RADIUS[root],"formal_tree_hops":HOPS,
            "selected_terminal_indices":spatial.TERMINALS[root],
            "marker_coverage":coverage}


def main():
    mpl.use("Agg")
    mpl.rcParams.update({"font.family":"sans-serif",
                         "font.sans-serif":["Arial","DejaVu Sans"],
                         "pdf.fonttype":42,"svg.fonttype":"none"})
    OUT.mkdir(parents=True,exist_ok=True)
    paths,_,_=base.load_formal_paths()
    raw=base.load_cells()
    positions=pd.read_csv(base.EMBED/f"{base.DATASET}_metacells_selected_umap.csv").set_index("node_id")
    edges=pd.read_csv(base.DIRECTION/"DIRECTED_COMPONENT_MST_EDGES.csv")
    all_pt=pd.read_csv(base.DIRECTION/"NODE_PSEUDOTIME_BY_ROOT_COMPONENT.csv")
    cache=np.load(bio.EXPR,allow_pickle=True)
    records=[]
    for root,path in paths.items():
        full=spatial.component_graph(root,path,edges)
        pt=(all_pt.loc[all_pt.root_cluster.eq(root)&
                       all_pt.component_id.eq(path["component"]),
                       ["node_id","constrained_pseudotime"]]
            .set_index("node_id").constrained_pseudotime)
        if not set(path["graph"].nodes).issubset(pt.index):
            raise ValueError(f"{root}: missing selected node pseudotime")
        records.append(plot_root(root,path,full,raw,positions,cache,pt))
    (OUT/"figure_methods.json").write_text(json.dumps({
        "claim":"root-specific formal paths in original UMAP with related local marker-program cells",
        "source":"frozen formal tree, original UMAP metacell and cell coordinates, node-aggregated expression",
        "geometry":"original UMAP with mild median filtering and RDP simplification of displayed chains; no coordinate warping",
        "cell_selection":"within two edges of selected routes in formal component tree and within 0.42 UMAP units of displayed polylines",
        "arrows":"all displayed segments; increasing constrained pseudotime, exact ties root-to-tip as display convention",
        "caveat":"UMAP edges are projected formal graph connections, not UMAP-inferred trajectories; marker calls are exploratory",
        "roots":records,
    },indent=2),encoding="utf-8")


if __name__=="__main__":main()
