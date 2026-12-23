#!/usr/bin/env python3
"""Assemble the reviewed breast clustering and trajectory panels into Figure 1.

The source data panels are cropped only to remove their former titles/footnotes.
No plot contents, labels, colours, or trajectories are redrawn or repositioned.
Group/secondary headings and the shared B pseudotime bars are new vector text.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image

import preview_angular_all_roots_dualspace_breast as base


PROJECT = Path(__file__).resolve().parents[2]
OUT = PROJECT / "outputs" / "Figure1_ABCD_breast_assembled"
SRC_A = PROJECT / "outputs" / "figure1_A_cluster_redesign_xenium_breast" / "figure1_A_three_cluster_panels_redesign.png"
SRC_B = base.OUTPUT / "xenium_breast_all_roots_spatial_umap_angular.png"
SRC_C = base.OUTPUT / "spatial_corridor_biology_all_roots"
SRC_D = base.OUTPUT / "umap_corridor_biology_all_roots"

W, H = 16.0, 21.45  # large-format assembly; final journal scaling needs checking
MARGIN, GAP = .42, .23
COL_W = (W - 2*MARGIN - 2*GAP)/3
INK = "#18212B"
SUB = "#52616D"


def box_from_top(left, top, width, height):
    return [left/W, (H-top-height)/H, width/W, height/H]


def put_heading(fig, letter, title, top):
    fig.text(MARGIN/W, 1-top/H, letter, ha="left", va="top",
             fontsize=18.0, fontweight="bold", color=INK)
    fig.text((MARGIN+.34)/W, 1-top/H, title, ha="left", va="top",
             fontsize=18.0, fontweight="bold", color=INK)


def put_subheading(fig, x, title, top):
    fig.text(x/W, 1-top/H, title, ha="left", va="top",
             fontsize=13.8, fontweight="bold", color=INK)


def place_crop(fig, path, crop, x, top, max_width, max_height):
    with Image.open(path) as im:
        if im.mode not in ("RGB", "RGBA"):
            im=im.convert("RGB")
        region=im.crop(crop)
        array=region.copy()
    ratio=array.width/array.height
    width=min(max_width,max_height*ratio)
    height=width/ratio
    x=x+(max_width-width)/2
    ax=fig.add_axes(box_from_top(x,top,width,height))
    ax.imshow(array,interpolation="none")
    ax.set_axis_off()
    return {"source":str(path.relative_to(PROJECT)),"crop_pixels":list(crop),
            "left_in":round(x,3),"top_in":round(top,3),
            "width_in":round(width,3),"height_in":round(height,3)}


def draw_b_gradients(fig, top):
    strip_w=4.45
    gap=(W-2*MARGIN-3*strip_w)/2
    for index,root in enumerate(base.ROOTS):
        x=MARGIN+index*(strip_w+gap)
        fig.text(x/W,1-top/H,base.ROOT_LABELS[root],ha="left",va="top",
                 fontsize=8.5,fontweight="bold",color=base.LINE[root])
        ax=fig.add_axes(box_from_top(x,top+.19,strip_w,.14))
        ax.imshow([list(range(256))],cmap=LinearSegmentedColormap.from_list(
            root,base.STOPS[root]),aspect="auto",extent=(0,1,0,1))
        ax.set_xlim(0,1)
        ax.set_xticks([0,1],["early","late"],fontsize=7)
        ax.set_yticks([])
        ax.tick_params(axis="x",length=0,pad=1)
        for spine in ax.spines.values():spine.set_visible(False)


def main():
    mpl.use("Agg")
    mpl.rcParams.update({"font.family":"sans-serif",
                         "font.sans-serif":["Arial","DejaVu Sans"],
                         "pdf.fonttype":42,"svg.fonttype":"none"})
    OUT.mkdir(parents=True,exist_ok=True)
    fig=plt.figure(figsize=(W,H),facecolor="white")
    placements={"A":[],"B":[],"C":[],"D":[]}
    xs=[MARGIN+i*(COL_W+GAP) for i in range(3)]

    # A: three original cluster panels; old group and lowercase panel headings removed.
    put_heading(fig,"A","Graph-constrained metacell states",.24)
    for x,title in zip(xs,["(1) Spatial distribution",
                           "(2) Expression-space UMAP",
                           "(3) Cell-type composition by cluster"]):
        put_subheading(fig,x,title,.69)
    a_crops=[(72,335,1588,1420),(1650,335,3090,1420),(2840,335,4645,1420)]
    for x,crop in zip(xs,a_crops):
        placements["A"].append(place_crop(fig,SRC_A,crop,x,.98,COL_W,3.55))

    # B: two broad overview panels, equal width. Shared root gradients below.
    put_heading(fig,"B","Root-conditioned trajectory reconstruction",4.75)
    b_w=(W-2*MARGIN-GAP)/2
    bx=[MARGIN,MARGIN+b_w+GAP]
    for x,title in zip(bx,["(1) Original tissue section",
                            "(2) Trajectory-aware UMAP"]):
        put_subheading(fig,x,title,5.20)
    b_crops=[(68,205,2105,1690),(2280,205,4140,1690)]
    for x,crop in zip(bx,b_crops):
        placements["B"].append(place_crop(fig,SRC_B,crop,x,5.51,b_w,4.48))
    draw_b_gradients(fig,10.06)

    # C: three original-tissue local views, retaining the source legends.
    put_heading(fig,"C","Root-specific trajectories in tissue space",10.58)
    for x,root in zip(xs,base.ROOTS):
        put_subheading(fig,x,f"({base.ROOTS.index(root)+1}) {base.ROOT_LABELS[root]}",11.03)
    c_crops={"C13":(65,145,2775,1930),"C00":(65,145,2775,1710),
             "C21":(65,145,2775,2180)}
    for x,root in zip(xs,base.ROOTS):
        path=SRC_C/f"xenium_breast_{root}_local_spatial_biology.png"
        placements["C"].append(place_crop(fig,path,c_crops[root],x,11.34,COL_W,4.18))

    # D: matching root-specific UMAP views; no overall title or extra claim panel.
    put_heading(fig,"D","Root-specific trajectories in expression space",15.78)
    for x,root in zip(xs,base.ROOTS):
        put_subheading(fig,x,f"({base.ROOTS.index(root)+1}) {base.ROOT_LABELS[root]}",16.23)
    d_crops={"C13":(60,135,2500,1480),"C00":(60,135,2500,2310),
             "C21":(60,135,2500,2310)}
    for x,root in zip(xs,base.ROOTS):
        path=SRC_D/f"xenium_breast_{root}_local_umap_biology.png"
        placements["D"].append(place_crop(fig,path,d_crops[root],x,16.54,COL_W,4.65))

    for top in [4.60,10.43,15.63]:
        ax=fig.add_axes(box_from_top(MARGIN,top,W-2*MARGIN,.008))
        ax.axhline(0,c="#E5E9ED",lw=.8)
        ax.set_axis_off()

    stem=OUT/"Figure1_ABCD_xenium_breast"
    fig.savefig(stem.with_suffix(".png"),dpi=300,facecolor="white")
    fig.savefig(stem.with_suffix(".pdf"),facecolor="white")
    fig.savefig(stem.with_suffix(".svg"),facecolor="white")
    plt.close(fig)
    (OUT/"assembly_manifest.json").write_text(json.dumps({
        "figure":"Figure 1 A-D assembly; no figure-level title",
        "canvas_inches":[W,H],"headings":"Arial 18 pt; subheadings Arial 13.8 pt",
        "panels":placements,
        "B_metric":"none; two equal-width summary panels avoid an unsupported advantage claim",
        "integrity":"source panels cropped to remove former titles and footnotes only; no changes to data layer",
        "caveats":["bitmap source panels embedded in vector PDF/SVG",
                   "check all text after final journal-specific downscaling",
                   "local arrow conventions and exploratory marker labels require figure legend"],
    },indent=2),encoding="utf-8")
    print(stem)


if __name__=="__main__":main()
