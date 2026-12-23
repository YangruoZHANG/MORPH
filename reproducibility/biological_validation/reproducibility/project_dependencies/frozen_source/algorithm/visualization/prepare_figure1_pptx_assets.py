"""Extract the real Figure 1 panels as separate PowerPoint image assets."""
from pathlib import Path
import json
import hashlib
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs'/'Figures_1_2_editable_PPTX'
BUILD=OUT/'_build'
ASSETS=BUILD/'figure1_assets'


def main():
    ASSETS.mkdir(parents=True,exist_ok=True)
    source=json.loads((ROOT/'outputs'/'Figure1_ABCD_breast_assembled'/'assembly_manifest.json').read_text(encoding='utf-8'))
    elements=[]; assets={}
    y_offset=(2210-2145)/2
    def text(name,value,x,y,w,size=18,bold=False,color='#17212b'):
        elements.append(dict(kind='text',name=name,text=value,x=x,y=y+y_offset,w=w,h=36 if size>=24 else 28,size=size,bold=bold,color=color))
    sections=[('A','Graph-constrained metacell states',24,69),
              ('B','Root-conditioned trajectory reconstruction',475,520),
              ('C','Root-specific trajectories in tissue space',1058,1103),
              ('D','Root-specific trajectories in expression space',1578,1623)]
    titles={
        'A':['(1) Spatial distribution','(2) Expression-space UMAP','(3) Cell-type composition by cluster'],
        'B':['(1) Original tissue section','(2) Trajectory-aware UMAP'],
        'C':['(1) R0: C13','(2) R1: C00','(3) R2: C21'],
        'D':['(1) R0: C13','(2) R1: C00','(3) R2: C21']}
    for group,heading,y,sub_y in sections:
        text(group+' letter',group,32,y,32,28,True)
        text(group+' heading',heading,76,y+2,1475,24,True)
        sx=[42,813.5] if group=='B' else [42,555,1068]
        sw=740 if group=='B' else 490
        for i,(record,label) in enumerate(zip(source['panels'][group],titles[group]),1):
            key=f'{group}{i}'
            text(key+' title',label,sx[i-1],sub_y,sw,18,True)
            src=ROOT/record['source'];crop=list(record['crop_pixels'])
            # The original UMAP crop included stray fragments from the adjacent
            # heatmap labels. Restrict it to its own plotting panel.
            if key=='A2':crop[2]=2800
            with Image.open(src) as im:
                region=im.convert('RGB').crop(crop)
                dest=ASSETS/f'{key}.png';region.save(dest)
                size=region.size
            assets[key]=dict(path=str(dest),source=str(src),crop=crop,size=size,
                             sha256=hashlib.sha256(src.read_bytes()).hexdigest())
            x=record['left_in']*100;y=record['top_in']*100+y_offset
            w=record['width_in']*100;h=record['height_in']*100
            if key=='A2':
                h=355;w=h*size[0]/size[1];x=555+(490-w)/2
            elements.append(dict(kind='image',name='Figure 1 '+key+' real data panel',key=key,x=x,y=y,w=w,h=h))
    # Use the exact Figure 1 root colour ramps, with native editable captions.
    stops=[('#7b001a','#efa5ae'),('#07357c','#a8c7fa'),('#064a2d','#a5d8b6')]
    colors=['#c62838','#1656c0','#087a48']
    labels=['R0: C13','R1: C00','R2: C21']
    def rgb(s):return np.array([int(s[k:k+2],16) for k in (1,3,5)])
    for i,((a,b),color,label) in enumerate(zip(stops,colors,labels)):
        x=42+i*(445+90.5)
        values=np.linspace(rgb(a),rgb(b),768).astype('uint8')
        im=Image.fromarray(np.repeat(values[None,:,:],20,axis=0))
        key=f'pseudotime_ramp_{i}';dest=ASSETS/f'{key}.png';im.save(dest)
        assets[key]=dict(path=str(dest),source='Exact root-specific Figure 1 pseudotime colour ramp',size=im.size)
        text(key+' label',label,x,1002,445,14,True,color)
        elements.append(dict(kind='image',name=key,key=key,x=x,y=1028+y_offset,w=445,h=14))
        text(key+' early','early',x,1043,90,11)
        text(key+' late','late',x+415,1043,40,11)
    manifest=dict(width=1600,height=2210,assets=assets,elements=elements,
        evidence='Reviewed Figure 1 source panels, original data, no regenerated scientific content.',
        editability='Eleven independent plot images and three colour ramps. All section headings, panel headings and colour-ramp captions are native text objects.')
    (BUILD/'figure1_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Figure 1: 11 real panels and 3 colour ramps prepared')


if __name__=='__main__':main()
