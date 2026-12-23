"""Layout-only Figure 1 preview with public-method spatial projections in D.

Retain the approved A-C pixels exactly. Draw D directly from cached real
inference source tables, without changing roots, endpoints or path geometry.
"""
from pathlib import Path
import json, hashlib
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/Figure1_external_spatial_D_preview_20261021'
SOURCE=ROOT/'outputs/Figures_1_4_editable_PPTX/Figure1_Spatially resolved reconstruction of root-conditioned trajectories.png'
PUBLIC=ROOT/'outputs/breast_external_trajectory_comparison_20261021/epithelial'
W,H,DPI=1920,2652,120
INK='#18212b';MUTED='#596773'
COLORS=['#6655A4','#D87B39','#C5466B','#238F8D','#B7BEC7']
LABELS=['Luminal identity','Cycling program','CLDN4/CEACAM6-rich','Basal-like identity','Unresolved']

def rdp(x,tol):
    if len(x)<3:return [0,len(x)-1]
    d=x[-1]-x[0]
    if np.dot(d,d)<1e-10: dist=np.linalg.norm(x[1:-1]-x[0],axis=1)
    else:
        t=np.clip((x[1:-1]-x[0])@d/np.dot(d,d),0,1)
        dist=np.linalg.norm(x[1:-1]-(x[0]+t[:,None]*d),axis=1)
    j=int(np.argmax(dist))+1
    if dist[j-1]<=tol:return [0,len(x)-1]
    return rdp(x[:j+1],tol)[:-1]+[j+k for k in rdp(x[j:],tol)]

def box(x,y,w,h):return [x/W,1-(y+h)/H,w/W,h/H]

def label(fig,x,y,text,size=13,bold=False,color=INK):
    fig.text(x/W,1-y/H,text,ha='left',va='top',fontsize=size,
             fontweight='bold' if bold else 'normal',color=color)

def prepare(method):
    safe=method.replace('+','_')
    cells=pd.read_csv(PUBLIC/f'{safe}_cells.csv',dtype={'cell_id':str})
    edges=pd.read_csv(PUBLIC/f'{safe}_path_edges.csv')
    bg=pd.read_csv(PUBLIC/f'{safe}_corridor_background.csv.gz')
    info=json.loads((PUBLIC/f'{safe}_display.json').read_text(encoding='utf-8'))
    paths=[]
    for _,e in edges.groupby('path_id',sort=True):
        e=e.sort_values('order');ids=[int(e.iloc[0].u)]+e.v.astype(int).tolist()
        xy=cells.iloc[ids][['spatial_1','spatial_2']].to_numpy(float)
        keep=rdp(xy,115)
        paths.append((xy[keep],cells.iloc[np.asarray(ids)[keep]].pseudotime.to_numpy(float)))
    root=cells[cells.cell_id.eq(str(info['root_cell']))][['spatial_1','spatial_2']].iloc[0].to_numpy(float)
    return bg,paths,root,info

def draw(fig,rect,data,xlim,ylim):
    bg,paths,root,_=data
    ax=fig.add_axes(box(*rect))
    for k,color in enumerate(COLORS):
        c=bg[bg.marker_class.eq(k)]
        ax.scatter(c.x,c.y,s=.8,c=color,alpha=.58 if k<4 else .24,
                   edgecolors='none',rasterized=True)
    for xy,tau in paths:
        ax.plot(xy[:,0],xy[:,1],c='white',lw=2.35,zorder=4)
        ax.plot(xy[:,0],xy[:,1],c=INK,lw=1.15,zorder=5)
        for j,(u,v) in enumerate(zip(xy[:-1],xy[1:])):
            start,end=(v,u) if tau[j+1]<tau[j]-1e-9 else (u,v)
            ax.add_patch(FancyArrowPatch(start+.37*(end-start),start+.67*(end-start),
                         arrowstyle='-|>',mutation_scale=7.2,lw=.9,color=INK,zorder=6))
        ax.scatter(*xy[-1],s=19,facecolor='white',edgecolor=INK,lw=.85,zorder=7)
    ax.scatter(*root,marker='*',s=63,c=INK,edgecolor='white',lw=.55,zorder=8)
    # Match the approved Fig1C panels: tissue y increases upward there.
    # This changes only display orientation, never coordinates or inference.
    ax.set_xlim(*xlim);ax.set_ylim(*ylim);ax.set_aspect('equal');ax.axis('off')
    return ax

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    mpl.rcParams.update({'font.family':'Arial','font.size':8,'pdf.fonttype':42,'svg.fonttype':'none'})
    methods=['CellRank','PAGA+DPT','Palantir']
    data=[prepare(m) for m in methods]
    allxy=np.vstack([d[0][['x','y']].to_numpy(float) for d in data]+[p[0] for d in data for p in d[1]])
    low=allxy.min(axis=0);high=allxy.max(axis=0);pad=.055*(high-low)
    xlim=(low[0]-pad[0],high[0]+pad[0]);ylim=(low[1]-pad[1],high[1]+pad[1])
    fig=plt.figure(figsize=(W/DPI,H/DPI),facecolor='white')
    with Image.open(SOURCE) as im:abc=np.asarray(im.convert('RGB').crop((0,0,W,1900)))
    ax=fig.add_axes(box(0,0,W,1900));ax.imshow(abc,interpolation='none');ax.axis('off')
    label(fig,39,1942,'D',size=19,bold=True)
    label(fig,91,1944,'Public-method trajectories in tissue space',size=17.3,bold=True)
    label(fig,50,1986,'Exploratory epithelial-cohort comparison with C(1); PAGA and Palantir use the CellRank-derived initial state.',size=8.6,color=MUTED)
    xs=[50,665,1280]
    for i,(x,m,d) in enumerate(zip(xs,methods,data),1):
        label(fig,x,2022,f'({i}) {m}',size=13,bold=True)
        draw(fig,(x,2110,590,405),d,xlim,ylim)
    # A shared compact legend applies only to D, not to the unchanged C panels.
    handles=[Line2D([],[],marker='o',ls='',color=c,label=t,markersize=4) for c,t in zip(COLORS,LABELS)]
    la=fig.add_axes(box(50,2057,1820,42));la.axis('off')
    la.legend(handles=handles,loc='center right',ncol=5,frameon=False,
              fontsize=8.1,handletextpad=.4,columnspacing=1.25)
    label(fig,50,2544,'Star: inferred initial representative; circles: displayed endpoints. Arrows follow increasing method pseudotime; ties use rooted-path order.',size=7.8,color=MUTED)
    label(fig,50,2570,'Public methods: 1,800 raw cells; NicheForest: frozen metacell analysis. Path projections are descriptive, not a matched accuracy benchmark.',size=7.8,color=MUTED)
    stem=OUT/'Figure1_ABCD_external_spatial_D_preview'
    for ext in ['png','pdf','svg']:fig.savefig(stem.with_suffix('.'+ext),dpi=DPI,facecolor='white')
    # Larger PNG for inspection, retaining the source resolution limitation of A-C.
    fig.savefig(OUT/'Figure1_external_D_high_resolution.png',dpi=240,facecolor='white')
    plt.close(fig)
    detail={'purpose':'Layout preview only; no superiority conclusion','backend':'Python/matplotlib',
            'archetype':'asymmetric mixed-modality figure','figure_level_title':False,
            'A_C':'approved raster preserved, crop only below C',
            'A_C_crop_pixels':[0,0,W,1900],'source_sha256':hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
            'D_methods':methods,'D_cohort':'epithelial; compare to C1, not C2/C3',
            'common_D_xlim':xlim,'common_D_ylim':ylim,'D_roots_and_paths_changed':False,
            'D_orientation':'tissue y increases upward, matched to approved Fig1C',
            'D_palette_reference':'complete epithelial cohort, raw-cell program calls from cached comparison',
            'C_D_annotations_not_identical':'C retained original root-conditioned metacell labels; D uses cohort-wide raw-cell labels',
            'exports':'A-C embedded raster; D vector paths and text with rasterized scatter',
            'native_results':[d[3] for d in data]}
    (OUT/'preview_manifest.json').write_text(json.dumps(detail,indent=2,ensure_ascii=False),encoding='utf-8')
    print(stem)

if __name__=='__main__':main()
