"""Prepare real Fig. 2 panels and a layout manifest for an editable PPTX."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from PIL import Image, ImageChops
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

PROJECT = Path(__file__).resolve().parents[2]
OUT = PROJECT / 'outputs' / 'Figure2_editable_PPTX'
BUILD = OUT / '_build'
ASSETS = BUILD / 'assets'
SOURCE = PROJECT / 'outputs' / 'Figure2_redesign_xenium_breast'
EMBED = PROJECT / 'outputs' / 'v7_8_1_frozen_A0_trajectory_aware_embedding' / 'xenium_breast'
SOFT = PROJECT / 'outputs' / 'v7_8_1_frozen_visualization_adapter_final_embedding' / 'trees_v6_cmi_e' / 'xenium_breast_metacell'


def trim_image(im):
    diff = ImageChops.difference(im.convert('RGB'), Image.new('RGB', im.size, 'white'))
    box = diff.point(lambda v: 255 if v > 18 else 0).getbbox()
    if box:
        x0,y0,x1,y1=box
        return im.crop((max(0,x0-12),max(0,y0-12),min(im.width,x1+12),min(im.height,y1+12)))
    return im


def main():
    ASSETS.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family':'Arial', 'font.size':9, 'svg.fonttype':'none', 'pdf.fonttype':42})
    assets={}
    for group,count in [('A',3),('C',4),('D',3),('E',4)]:
        for j in range(1,count+1):
            key=f'{group}{j}'
            source=SOURCE/'panels'/f'{key}.png'
            im=Image.open(source).convert('RGB')
            crop=(0,round(im.height*.14),im.width,round(im.height*.97))
            im=trim_image(im.crop(crop))
            dest=ASSETS/f'{key}.png'; im.save(dest)
            assets[key]={'path':str(dest),'source':str(source),'sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'crop':crop,'size':im.size}

    # Preserve the original membership diagnostics and classification rules.
    # Join by stable node_id and node_name, never by row position.
    coords=pd.read_csv(EMBED/'xenium_breast_metacells_selected_umap.csv')
    diag=pd.read_csv(SOFT/'multi_root_membership_diagnostics.csv')
    d=coords.merge(diag,on=['node_id','node_name'],how='left',validate='one_to_one')
    assert len(d)==5405 and d.primary_root.notna().all()
    soft=pd.read_csv(SOFT/'soft_membership.csv')
    wide=soft.pivot(index='node_id',columns='root_pos',values='A_ik').reindex(d.node_id)
    assert wide.shape==(5405,3)
    totals=wide.sum(axis=1).to_numpy()
    supported=totals>1e-12
    assert np.allclose(totals[supported],1,atol=1e-6)
    d['membership_supported']=supported
    assert np.array_equal(wide.to_numpy().argmax(axis=1),d.primary_root.to_numpy())
    d['status']=0
    d.loc[(d.shared_score>=.70)|(d.membership_margin<=.20),'status']=1
    d.loc[d.n_significant_roots>=2,'status']=2
    d.loc[(d.n_significant_roots>=2)&(d.root_entropy_norm>=.70),'status']=3
    raw=pd.read_csv(EMBED/'raw_cell_dense_coordinates.csv.gz',usecols=['umap_1','umap_2'])
    root_colors=['#c62838','#1656c0','#087a48']
    status_colors=['#B8C2CC','#D9A441','#9A6BB5','#8C3B2E']
    cmap=LinearSegmentedColormap.from_list('entropy',['#fffdf2','#f2d78c','#d78b3d','#814016'])
    for j in range(1,4):
        fig,ax=plt.subplots(figsize=(4.8,3.15),dpi=250)
        fig.subplots_adjust(left=.01,right=.98 if j<3 else .87,bottom=.02,top=.98)
        ax.scatter(raw.umap_1,raw.umap_2,s=.08,c='#dfe4e8',alpha=.5,lw=0,rasterized=True)
        if j<3:
            col='primary_root' if j==1 else 'status'
            colors=root_colors if j==1 else status_colors
            for k,color in enumerate(colors):
                sub=d[(d[col]==k)&d.membership_supported]
                ax.scatter(sub.umap_1,sub.umap_2,s=3.3,c=color,lw=.10,edgecolors='white',alpha=.86,rasterized=True)
        else:
            valid=d[d.membership_supported]
            sc=ax.scatter(valid.umap_1,valid.umap_2,s=3.3,c=valid.root_entropy_norm,cmap=cmap,vmin=0,vmax=1,lw=0,alpha=.95,rasterized=True)
            cb=fig.colorbar(sc,ax=ax,fraction=.035,pad=.025,shrink=.72)
            cb.set_ticks([0,.5,1]);cb.ax.tick_params(labelsize=8,length=2)
            cb.outline.set_linewidth(.5)
        ax.set_xlim(.1,9.85);ax.set_ylim(6.55,16.45);ax.set_aspect('equal');ax.axis('off')
        dest=ASSETS/f'B{j}.png'
        fig.savefig(dest,dpi=250);plt.close(fig)
        im=trim_image(Image.open(dest).convert('RGB'));im.save(dest)
        assets[f'B{j}']={'path':str(dest),'source':str(SOFT/'multi_root_membership_diagnostics.csv'),'coordinates':str(EMBED/'xenium_breast_metacells_selected_umap.csv'),'size':im.size}
    d.to_csv(BUILD/'B_membership_in_Figure1_UMAP.csv',index=False)

    W,H=1600,2210
    elements=[]
    def text(name,value,x,y,w,h,size=18,bold=False,color='#17212b'):
        elements.append(dict(kind='text',name=name,text=value,x=x,y=y,w=w,h=h,size=size,bold=bold,color=color))
    def panel(key,title,x,y,w,h):
        text(key+' title',title,x,y,w,30,18,True)
        iw,ih=assets[key]['size']; scale=min(w/iw,(h-34)/ih)
        elements.append(dict(kind='image',name=key+' real data panel',key=key,x=x+(w-iw*scale)/2,y=y+34,w=iw*scale,h=ih*scale))
    def section(letter,heading,y):
        text(letter+' letter',letter,32,y,32,36,28,True)
        text(letter+' heading',heading,76,y+2,1475,34,24,True)
    left,gap=48,38
    w3=(1504-2*gap)/3
    w4=(1504-3*gap)/4
    section('A','Root-specific candidate trajectories',18)
    for j,label in enumerate(['R0: C13','R1: C00','R2: C21'],1):
        panel(f'A{j}',f'({j})  {label}',left+(j-1)*(w3+gap),67,w3,303)
    section('B','Soft root assignment',397)
    for j,title in enumerate(['Primary root assignment','Root-specific / shared support','Membership entropy / ambiguity'],1):
        panel(f'B{j}',f'({j})  {title}',left+(j-1)*(w3+gap),446,w3,300)
    # Separate native legend labels and swatches are added in PowerPoint.
    for j,(color,label) in enumerate(zip(root_colors,['R0: C13','R1: C00','R2: C21'])):
        elements.append(dict(kind='swatch',name='B1 legend swatch '+label,x=370,y=492+j*21,w=9,h=9,color=color))
        text('B1 legend '+label,label,385,488+j*21,110,20,13)
    elements.append(dict(kind='swatch',name='B1 unsupported swatch',x=370,y=555,w=9,h=9,color='#dfe4e8'))
    text('B1 unsupported legend','unsupported',385,551,110,20,13)
    for j,(color,label) in enumerate(zip(status_colors,['root-specific','soft boundary','multi-root shared','high-entropy shared'])):
        elements.append(dict(kind='swatch',name='B2 legend swatch '+label,x=833,y=492+j*21,w=9,h=9,color=color))
        text('B2 legend '+label,label,848,488+j*21,200,20,13)
    elements.append(dict(kind='swatch',name='B2 unsupported swatch',x=833,y=576,w=9,h=9,color='#dfe4e8'))
    text('B2 unsupported legend','unsupported',848,572,200,20,13)
    section('C','Primary trajectory and pseudotime',785)
    for j,title in enumerate(['UMAP representative graph','Tissue representative graph','UMAP pseudotime','Tissue pseudotime'],1):
        panel(f'C{j}',f'({j})  {title}',left+(j-1)*(w4+gap),834,w4,292)
    section('D','Cross-tree collision, promotion and inhibition candidates',1160)
    panel('D1','(1)  Candidate events in tissue',48,1209,940,569)
    panel('D2','(2)  E1: promotion-like candidate (R0 to R1)',1030,1209,522,275)
    panel('D3','(3)  E2: inhibition-like candidate (R0 to R2)',1030,1510,522,275)
    text('D candidate qualification','Dashed links: tested relation hypotheses. These six candidates did not pass formal calling gates.',48,1791,1504,25,14,color='#596777')
    section('E','Candidate and final representative trajectories',1840)
    for j,title in enumerate(['UMAP candidate','UMAP representative','Tissue candidate','Tissue representative'],1):
        panel(f'E{j}',f'({j})  {title}',left+(j-1)*(w4+gap),1889,w4,287)
    manifest=dict(width=W,height=H,assets=assets,elements=elements,
                  evidence='Real data panels. Latest Figure 1 UMAP coordinates and representative paths. B uses the original soft membership diagnostics, not normalized root affinity.',
                  D_scope='Prior six tested candidate relation events, not formal supported causal interactions.',
                  editability='Each panel is an independent original-data image. Titles, section labels and B categorical legends are native PowerPoint objects. Fine points, trajectories and existing in-plot labels remain embedded in each panel image.')
    (BUILD/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Prepared',len(assets),'real panels; membership join:',len(d),'nodes')
    print(BUILD/'manifest.json')


if __name__=='__main__':main()
