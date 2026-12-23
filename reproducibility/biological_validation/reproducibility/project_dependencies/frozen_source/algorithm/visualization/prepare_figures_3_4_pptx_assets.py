"""Prepare independent true figure panels and editable external text."""
from __future__ import annotations
from pathlib import Path
import json
from types import SimpleNamespace
import matplotlib as mpl
import matplotlib.pyplot as plt
from PIL import Image
import plot_figure3_redesign as f3

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/Figures_1_4_editable_PPTX'
BUILD=OUT/'_build'
W,H=1600,2210


def fig3_manifest():
    dest=BUILD/'figure3_assets';dest.mkdir(parents=True,exist_ok=True)
    args=SimpleNamespace(data_root=ROOT/'outputs/NicheForest_current_frozen_complete_package_20260812',
        benchmark_root=ROOT/'outputs/manuscript_revision_20260920/expanded_benchmark_1000')
    f3.setup();d=f3.load(args)
    p=f3.Plate();p.h=12.16;actual_h=10.75;p.fig.set_size_inches(p.w,actual_h)
    labels=[]
    def capture(x,y,value,size=6.3,weight='normal',color=f3.INK,**kw):
        labels.append(dict(x=x,y=y,text=value,size=size,bold=weight=='bold',color=color))
    p.text=capture
    f3.draw_maps(p,d);f3.draw_topology(p,d);f3.draw_overall(p,d)
    f3.draw_conditions(p,d);f3.draw_tradeoff(p,d);f3.draw_history(p,d)
    regions={
        'A1':(.10,.27,3.28,1.08),'A2':(3.75,.27,3.29,1.08),
        'A3':(.10,1.38,3.50,1.04),'A4':(3.75,1.38,3.29,1.04),
        'A5':(.10,2.50,6.91,1.77),
        'B1':(.10,4.86,6.91,2.34),'B2':(.10,7.20,3.35,2.45),
        'B3':(3.75,7.20,3.26,2.45),
        'C1':(.10,10.22,2.17,1.80),'C2':(2.28,10.22,2.83,1.76),
        'C3':(5.30,10.22,1.71,1.76)}
    scale=min(W/p.w,H/actual_h);dx=(W-p.w*scale)/2;dy=(H-actual_h*scale)/2
    sy=actual_h/p.h
    elements=[];assets={}
    for key,(x,y,w,h) in regions.items():
        box=mpl.transforms.Bbox.from_bounds(x,(p.h-y-h)*sy,w,h*sy)
        path=dest/f'{key}.png';p.fig.savefig(path,dpi=500,bbox_inches=box)
        assets[key]=dict(path=str(path),source='Approved Figure 3 frozen-data plotting functions',region=[x,y,w,h])
        elements.append(dict(kind='image',name=f'Figure 3 {key} data panel',key=key,
            x=dx+x*scale,y=dy+y*sy*scale,w=w*scale,h=h*sy*scale))
    plt.close(p.fig)
    for i,t in enumerate(labels):
        px=dx+t['x']*scale;py=dy+t['y']*sy*scale
        size=t['size']*scale/72
        if t['size']==10:size=28
        elif t['size']==8.7:size=24
        elif t['size']==7.1:size=18
        width=W-px-28
        if t['x'] in [.42,2.12,3.82,5.52] and t['y'] in [5.16,6.23,6.82]:width=1.42*scale
        if t['text'] in ['A','B','C']:width=38
        elements.append(dict(kind='text',name=f'Figure 3 text {i+1}',text=t['text'],
            x=px,y=py,w=width,h=size*1.4,size=size,bold=t['bold'],color=t['color']))
    return dict(width=W,height=H,elements=elements,assets=assets,
        evidence='Approved redesigned Figure 3. 630 synthetic nodes, original 9 truth and 12 predicted edges, 1000 real paired frozen benchmark runs, seven historical datasets.',
        editability='Eleven separate data panel images. External headings, panel titles, captions, means, deltas and topology group labels are native PowerPoint text.',
        source_manifest=str(ROOT/'outputs/Figure3_redesign/reproduction_manifest.json'))


def fig4_manifest():
    originals=BUILD/'figure4_originals';dest=BUILD/'figure4_assets';dest.mkdir(parents=True,exist_ok=True)
    extract=json.loads((originals/'extraction.json').read_text())
    assets={};elements=[]
    def text(name,value,x,y,w,size=18,bold=False,h=None):
        elements.append(dict(kind='text',name='Figure 4 '+name,text=value,x=x,y=y,w=w,
            h=h or size*1.5,size=size,bold=bold,color='#17212b'))
    def section(letter,title,x,y,w,subtitle=None,wrap=False):
        text(letter+' letter',letter,x,y,34,28,True)
        text(letter+' heading',title,x+40,y+2,w-40,24,True,h=64 if wrap else 36)
        if subtitle:text(letter+' subtitle',subtitle,x+40,y+42,w-40,14)
    def image_block(key,source,crop,x,y,w,h):
        with Image.open(source) as im:
            region=im.convert('RGB').crop(crop)
            path=dest/f'{key}.png';region.save(path)
        assets[key]=dict(path=str(path),source=str(source),crop=list(crop),size=region.size)
        elements.append(dict(kind='image',name=f'Figure 4 {key} original panel',key=key,x=x,y=y,w=w,h=h))

    section('A','Nested biological architecture: roots → branches → ordered steps',34,18,650,wrap=True)
    section('B','Branch functional identity across 43 independent primary programs',724,18,842,wrap=True)
    for key,x,w in [('A',34,650),('B',724,842)]:
        src=originals/f'{key}.png'
        with Image.open(src) as im:iw,ih=im.size
        image_block(key,src,(0,0,iw,ih),x,100,w,w*ih/iw)

    section('C','Pseudotime-anchored Poincaré-style biological program map',48,420,1504)
    src=originals/'C.png';cx,cy,cw=160,475,1280
    with Image.open(src) as im:iw,ih=im.size
    factor=cw/iw
    records=[('C1',(0,65,2072,1463),0,10,'(1) Multi-tree branch identity in biological-program space'),
             ('C2',(2072,65,4145,1463),2072,10,'(2) Ordered progression across the three roots'),
             ('C3',(0,1635,2072,2926),0,1560,'(3) Dominant independent biological-program modules'),
             ('C4',(2072,1635,4145,2926),2072,1560,'(4) Complexity-matched global tree on the same biological map')]
    for key,box,tx,ty,title in records:
        x0,y0,x1,y1=box
        image_block(key,src,box,cx+x0*factor,cy+y0*factor,(x1-x0)*factor,(y1-y0)*factor)
        text(key+' title',title,cx+tx*factor+22,cy+ty*factor,700 if tx else 620,18,True)

    section('D','Spatial step-niche atlas',48,1425,930,
        'Ordered programs occupy distinct tissue subregions')
    section('E','Circos functional map',1040,1425,512,
        'Branch-specific and shared enriched modules')
    src=originals/'D.png';dx,dy,dw=48,1505,930
    with Image.open(src) as im:iw,ih=im.size
    factor=dw/iw
    records=[('D1',(0,40,1412,930),0,-42,'(1) R0-b0 spatial step niche'),
             ('D2',(1412,40,2825,930),1412,-42,'(2) R1-b1 spatial step niche'),
             ('D3',(0,1040,1412,1860),0,940,'(3) R1-b2 spatial step niche'),
             ('D4',(1412,1040,2825,1860),1412,940,'(4) R2-b1 spatial step niche')]
    for key,box,tx,ty,title in records:
        x0,y0,x1,y1=box
        image_block(key,src,box,dx+x0*factor,dy+y0*factor,(x1-x0)*factor,(y1-y0)*factor)
        text(key+' title',title,dx+tx*factor,dy+ty*factor,465,18,True)
    src=originals/'E.png'
    with Image.open(src) as im:iw,ih=im.size
    image_block('E',src,(0,0,iw,ih),1040,1505,512,512*ih/iw)
    return dict(width=W,height=H,elements=elements,assets=assets,
        evidence='Approved reference Figure 4. Original five image blocks extracted directly from the supplied PDF; C and D divided into four original subpanels each. Data and internal labels unchanged.',
        editability='Eleven independent original image panels; section letters, section headings, panel titles and external subtitles are native PowerPoint text. Internal scientific marks and in-plot labels remain in their source images.',
        source_manifest=str(originals/'extraction.json'),source_pdf_sha256=extract['source_sha256'],
        scientific_scope='Pseudotime-anchored Poincare-style display, not a claim of hyperbolic inference or causality.')


def main():
    BUILD.mkdir(parents=True,exist_ok=True)
    for n,fn in [(3,fig3_manifest),(4,fig4_manifest)]:
        manifest=fn()
        (BUILD/f'figure{n}_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
        print(f'Figure {n}: {len(manifest["assets"])} separate real panels',flush=True)


if __name__=='__main__':main()
