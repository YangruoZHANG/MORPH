#!/usr/bin/env python3
"""Python-only publication exports for complete, unpruned post-freeze forests."""
from __future__ import annotations
import hashlib
from pathlib import Path
import anndata as ad
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

plt.rcParams['font.family']='sans-serif'
plt.rcParams['font.sans-serif']=['Arial','DejaVu Sans','Liberation Sans']
plt.rcParams['svg.fonttype']='none'
plt.rcParams['pdf.fonttype']=42
plt.rcParams['font.size']=7
plt.rcParams['axes.spines.right']=False; plt.rcParams['axes.spines.top']=False

PROJECT=Path(__file__).resolve().parents[2]
BUNDLE=PROJECT/"NicheForest_v7_4_6_all7_reproduction_bundle"
TREE=BUNDLE/"reproduced_results_test"
OUT=PROJECT/"outputs"/"tme_v7_4_7_0_all7_postfreeze_tree_interpretation"
FIG=OUT/"figures"
DATASETS=["GSE","GSE193460","GSE245582","xenium_breast","xenium_lung","xenium_melanoma","xenium_pancreatic"]
ROOT_COLORS=["#0F4D92","#B64342","#42949E","#9A4D8E","#E28E2C"]
TIER_COLORS={"TIER_A_STABLE_MAJOR_CANDIDATE":"#0F4D92","TIER_B_STABLE_SECONDARY_CANDIDATE":"#42949E",
             "TIER_C_REPRODUCIBLE_FRAGMENT":"#B4C0E4","TIER_D_UNSTABLE_FRAGMENTED_TAIL":"#E9A6A1","TIER_E_UNRESOLVED":"#B8B8B8"}

def save(fig,base):
    base.parent.mkdir(parents=True,exist_ok=True); fig.tight_layout(pad=1)
    for ext in ["svg","pdf","png"]: fig.savefig(base.with_suffix("."+ext),dpi=300,bbox_inches="tight")
    plt.close(fig)

def main():
    tiers=pd.read_csv(OUT/"ALL7_COMPONENT_INTERPRETATION_TIERS.csv")
    interp=pd.read_csv(BUNDLE/"interpretation_results_all7"/"reports"/"ALL7_COMPONENT_INTERPRETATIONS.csv").fillna("")
    manifest=[]
    for dataset in DATASETS:
        data=BUNDLE/"data"/dataset; tree=TREE/dataset; fdir=FIG/dataset
        nodes=pd.read_csv(data/"biological_node_domains.csv").sort_values("node_id")
        mapping=pd.read_csv(data/"cell_to_metacell.csv"); mc="cell_name" if "cell_name" in mapping else mapping.columns[0]; mm="metacell_id" if "metacell_id" in mapping else mapping.columns[1]
        adata=ad.read_h5ad(BUNDLE/"data"/"raw_h5ad"/f"{dataset}.h5ad",backed="r"); obs=pd.Index(adata.obs_names.astype(str)); spatial=np.asarray(adata.obsm["spatial"],float)[:,:2]
        meta=mapping.assign(**{mc:mapping[mc].astype(str)}).set_index(mc).loc[obs,mm].astype(str).to_numpy()
        centers=pd.DataFrame({"meta":meta,"x":spatial[:,0],"y":spatial[:,1]}).groupby("meta")[["x","y"]].mean()
        coords=np.full((len(nodes),2),np.nan); name_to_id=dict(zip(nodes.node_name.astype(str),nodes.node_id.astype(int)))
        for name,row in centers.iterrows():
            if str(name) in name_to_id: coords[name_to_id[str(name)]]=row.to_numpy()
        comp=pd.read_csv(tree/"COMPONENT_DETAIL.csv"); mst=pd.read_csv(tree/"COMPONENT_MST_EDGES.csv"); u=pd.read_csv(tree/"U_BY_NODE.csv")
        roots=[c[2:] for c in u if c.startswith("U_")]; U=u[[f"U_{r}" for r in roots]].to_numpy(float); ri={r:i for i,r in enumerate(roots)}
        tier={(str(r.root_cluster),int(r.component_id)):r.interpretation_tier for r in tiers[tiers.dataset==dataset].itertuples(index=False)}
        # Use the stable ASCII process code in figures so vector exports remain
        # portable on systems without a CJK font.  The Chinese interpretation
        # is retained in the source CSV and reports.
        bio={(str(r.root_cluster),int(r.component_id)):r.candidate_process_code for r in interp[interp.dataset==dataset].itertuples(index=False)}
        programmes=sorted(set(bio.values())); cmap=plt.get_cmap("tab20"); pcolor={p:cmap(i%20) for i,p in enumerate(programmes)}
        rootcolor={r:ROOT_COLORS[i%len(ROOT_COLORS)] for i,r in enumerate(roots)}
        records=[]; points=[]
        for c in comp.itertuples(index=False):
            root=str(c.root_cluster); cid=int(c.component_id); ids=[int(x) for x in str(c.node_ids).split("|") if x]
            sub=mst[(mst.root_cluster.astype(str)==root)&(mst.component_id.astype(int)==cid)]
            for e in sub.itertuples(index=False):
                if np.isfinite(coords[int(e.source)]).all() and np.isfinite(coords[int(e.target)]).all(): records.append((root,cid,coords[int(e.source)],coords[int(e.target)]))
            for n in ids:
                if np.isfinite(coords[n]).all(): points.append((root,cid,n,coords[n,0],coords[n,1],U[n,ri[root]]))
        p=pd.DataFrame(points,columns=["root","component_id","node","x","y","U"])
        anchors=pd.read_csv(tree/"ROOT_ANCHOR_SETS.csv"); anchor_nodes={name_to_id[str(x)] for x in anchors.anchor_metacell if str(x) in name_to_id}

        def draw(stem,mode):
            fig,ax=plt.subplots(figsize=(7.2,6.2)); ax.set_aspect("equal"); ax.set_xticks([]);ax.set_yticks([])
            if mode=="spatial":
                step=max(1,len(spatial)//25000); ax.scatter(spatial[::step,0],spatial[::step,1],s=.15,c="#D8D8D8",alpha=.25,rasterized=True)
            segs=[]; colors=[]
            for root,cid,a,b in records:
                segs.append([a,b])
                if mode=="tier": colors.append(TIER_COLORS[tier[(root,cid)]])
                elif mode=="bio": colors.append(pcolor[bio.get((root,cid),"unresolved")])
                elif mode=="orientation": colors.append("#767676")
                elif mode in {"root","spatial"}: colors.append(rootcolor[root])
                else: colors.append("#9AA7B2")
            ax.add_collection(LineCollection(segs,colors=colors,linewidths=.22,alpha=.55,rasterized=True))
            if mode=="tier": pc=[TIER_COLORS[tier[(r.root,int(r.component_id))]] for r in p.itertuples(index=False)]
            elif mode=="bio": pc=[pcolor[bio.get((r.root,int(r.component_id)),"unresolved")] for r in p.itertuples(index=False)]
            elif mode=="orientation": pc="#767676"
            elif mode in {"root","spatial"}: pc=[rootcolor[r] for r in p.root]
            elif mode=="full": pc=p.U
            else: pc="#3775BA"
            ax.scatter(p.x,p.y,s=1.1,c=pc,cmap="viridis" if mode=="full" else None,alpha=.75,linewidths=0,rasterized=True)
            if mode=="full":
                aa=p[p.node.isin(anchor_nodes)]; ax.scatter(aa.x,aa.y,s=8,facecolors="none",edgecolors="#B64342",linewidths=.45,label="exact weighted anchor")
            title={"full":"Full frozen forest · U intensity + anchors","root":"Root-specific structures (all components)","tier":"Descriptive mass tiers (no pruning)",
                   "orientation":"Orientation audit: no frozen direction evidence","bio":"Candidate biological programmes","spatial":"Spatial overlay of complete frozen forest"}[mode]
            ax.set_title(f"{dataset} | {title}",fontsize=9,fontweight="bold")
            ax.text(.005,.005,"All components retained · component ≠ trajectory · structural coordinates ≠ pseudotime",transform=ax.transAxes,fontsize=6,color="#4D4D4D")
            if mode in {"root","spatial"}: ax.legend(handles=[Line2D([0],[0],color=rootcolor[r],lw=2,label=r) for r in roots],loc="upper right",fontsize=6,ncol=min(3,len(roots)))
            elif mode=="tier": ax.legend(handles=[Line2D([0],[0],color=c,lw=2,label=k.replace("TIER_","") ) for k,c in TIER_COLORS.items() if k in set(tier.values())],loc="upper right",fontsize=5)
            elif mode=="orientation": ax.legend(handles=[Line2D([0],[0],color="#767676",lw=2,label="undirected_no_evidence")],loc="upper right",fontsize=6)
            elif mode=="bio":
                top=pd.Series(list(bio.values())).value_counts().head(8).index; ax.legend(handles=[Line2D([0],[0],color=pcolor[x],lw=2,label=x) for x in top],loc="upper right",fontsize=5)
            save(fig,fdir/stem)
            for ext in ["svg","pdf","png"]: manifest.append({"dataset":dataset,"figure":stem,"format":ext,"relative_file":str((fdir/f'{stem}.{ext}').relative_to(OUT)),"complete_unpruned":True,"component_is_trajectory":False})
        draw(f"{dataset}_FULL_FOREST","full"); draw(f"{dataset}_ROOT_COMPONENTS","root"); draw(f"{dataset}_STABILITY_OVERLAY","tier")
        draw(f"{dataset}_ORIENTATION_OVERLAY","orientation"); draw(f"{dataset}_BIOLOGICAL_PROGRAM_OVERLAY","bio"); draw(f"{dataset}_SPATIAL_TREE_OVERLAY","spatial")
        adata.file.close()
    pd.DataFrame(manifest).to_csv(OUT/"POSTFREEZE_FIGURE_MANIFEST.csv",index=False)
    print("[PASS] POSTFREEZE_FIGURES_EXPORTED")

if __name__=="__main__":main()
