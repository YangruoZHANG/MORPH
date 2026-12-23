"""Full Figure 1 preview. A and native methods preserved; B/C explicitly exploratory.

Spatial panels share full measured-section bounds. No coordinate rescaling,
root movement, fabricated cells, or adoption of failed enrichment claims.
"""
import sys,json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'algorithm/visualization'))
import draw_continuity_revision_v20_20261024 as C
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.spatial import cKDTree
F=C.F
OUT=ROOT/'outputs/Figure1_full_tissue_preview_20261024'

def fixed_tissue(ax,d):
 F.clean(ax,d['spatial'],pad=.015)
 lo=d['spatial'].min(0);hi=d['spatial'].max(0)
 x=lo[0]+.04*(hi[0]-lo[0]);y=hi[1]-.025*(hi[1]-lo[1])
 ax.plot([x,x+1000],[y,y],lw=1.3,c=F.INK,zorder=20)
 ax.text(x+500,y-65,'1 mm',fontsize=4.8,ha='center',va='bottom',color=F.INK,zorder=21)

def gray_tissue(ax,d,alpha=.23):
 xy=d['spatial'][::3]
 ax.scatter(xy[:,0],xy[:,1],s=.14,c='#CCD4D9',alpha=alpha,lw=0,rasterized=True,zorder=0)

def path_draw(ax,xy,paths,color,lw=.65):
 from matplotlib.collections import LineCollection
 from matplotlib.patches import FancyArrowPatch
 edges=np.array(sorted({(a,b) for path in paths for a,b in zip(path[:-1],path[1:])}),int)
 seg=xy[edges]
 ax.add_collection(LineCollection(seg,colors='white',linewidths=lw+1.1,zorder=4))
 ax.add_collection(LineCollection(seg,colors=color,linewidths=lw,zorder=5))
 for path in paths:
  pts=xy[path];cum=np.r_[0,np.cumsum(np.linalg.norm(np.diff(pts,axis=0),axis=1))]
  for t in np.linspace(0,cum[-1],9)[1:-1]:
   k=min(max(np.searchsorted(cum,t)-1,0),len(path)-2);a,b=pts[k:k+2]
   ax.add_patch(FancyArrowPatch(a+.15*(b-a),a+.85*(b-a),arrowstyle='-|>',mutation_scale=4.8,lw=.5,color=color,zorder=6))
 return edges

def main():
 OUT.mkdir(parents=True,exist_ok=True);(OUT/'panels').mkdir(exist_ok=True)
 F.setup();d=F.load();classes=F.marker_classes(d);runs={};pathrows=[];hashes={}
 for rid,identity in F.CASES:
  nf=C.OUT/f'{rid}_NODES.csv';ef=C.OUT/f'{rid}_EDGES.csv'
  n=pd.read_csv(nf);e=pd.read_csv(ef);routes=C.choose(n,e,d['model_xy'],max_paths=3)
  runs[rid]=(identity,n,e,routes)
  for p in [nf,ef]:hashes[str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest()
  for k,path in enumerate(routes):
   pathrows.extend(dict(root_id=rid,identity=identity,path_id=k,order=j,node_id=int(node),cell_name=d['obs'].cell_name.iloc[node]) for j,node in enumerate(path))
 fig=plt.figure(figsize=(9.6,13.0))
 def heading(y,letter,text):
  fig.text(.025,y,letter,fontsize=13,weight='bold',color=F.INK,va='top')
  fig.text(.054,y,text,fontsize=10.5,weight='bold',color=F.INK,va='top')
 def axes(rect,title):
  ax=fig.add_axes(rect)
  fig.text(rect[0]+.002,rect[1]+rect[3]+.007,title,fontsize=7.3,weight='bold',va='bottom',color=F.INK)
  return ax
 heading(.98,'A','Fixed graph partitions and original-study cell identities')
 for j,title in enumerate(['(1) Tissue graph partitions','(2) Actual-cell expression UMAP','(3) Published identity composition']):
  ax=axes([.025+j*.325,.766,.305,.175],title)
  ax.imshow(plt.imread(F.OUT/f'panels/Figure1_A{j+1}.png'));ax.axis('off')
 heading(.735,'B','Spatial reconstruction preview and expression-space projection')
 b1=axes([.025,.505,.46,.193],'(1) Selected routes on the complete original tissue section')
 gray_tissue(b1,d,.45)
 b2=axes([.515,.505,.46,.193],'(2) The same selected cells and edges in UMAP')
 b2.scatter(d['umap'][::3,0],d['umap'][::3,1],s=.12,c='#D2D9DE',alpha=.35,lw=0,rasterized=True)
 for rid,(identity,n,e,paths) in runs.items():
  own=np.flatnonzero(d['obs'].identity.to_numpy()==identity)
  b1.scatter(d['model_xy'][own[::2],0],d['model_xy'][own[::2],1],s=.15,c=F.ROOTCOL[rid],alpha=.24,lw=0,rasterized=True,zorder=1)
  path_draw(b1,d['model_xy'],paths,F.ROOTCOL[rid],.85)
  path_draw(b2,d['model_umap'],paths,F.ROOTCOL[rid],.45)
  root=d['roots'].loc[rid,['x','y']].to_numpy(float)
  b1.scatter(*root,marker='*',s=48,c=F.ROOTCOL[rid],edgecolor='white',lw=.4,zorder=12)
  b1.annotate(rid,root,xytext=(4,3),textcoords='offset points',fontsize=5.5,color=F.ROOTCOL[rid],weight='bold',zorder=13)
  src=sorted({p[0] for p in paths})
  b2.scatter(d['model_umap'][src,0],d['model_umap'][src,1],s=9,facecolor='white',edgecolor=F.ROOTCOL[rid],lw=.6,zorder=10)
 fixed_tissue(b1,d);F.clean(b2,d['umap'],spatial=False,pad=.015)
 handles=[Line2D([],[],color=F.ROOTCOL[r],lw=1.5,label=f'{r}: '+{'Stromal':'stromal','B_cell':'B cells','Malignant_epithelial':'malignant epithelial'}[i]) for r,i in F.CASES]
 fig.legend(handles=handles,loc='center',bbox_to_anchor=(.5,.489),ncol=3,fontsize=6.5,frameon=False)
 heading(.465,'C','Root-specific routes in the complete original tissue section')
 for j,(rid,(identity,n,e,paths)) in enumerate(runs.items()):
  rect=[.025+j*.325,.265,.305,.145]
  title=f'({j+1}) {rid}: '+{'Stromal':'stromal cells','B_cell':'B cells','Malignant_epithelial':'malignant epithelial cells'}[identity]
  ax=axes(rect,title)
  gray_tissue(ax,d,.18)
  ids=np.array(sorted({u for p in paths for u in p}),int)
  own=np.flatnonzero(d['obs'].identity.to_numpy()==identity)
  distance=cKDTree(d['model_xy'][ids]).query(d['model_xy'][own])[0]
  near=own[distance<=240];alpha=.85*np.exp(-.5*(distance[distance<=240]/95)**2)
  observed=[]
  for label,color in F.COLORS.items():
   mask=classes.display_class.to_numpy()[near]==label
   if mask.any():
    observed.append(label);xy=d['model_xy'][near[mask]]
    ax.scatter(xy[:,0],xy[:,1],s=.65,c=color,alpha=alpha[mask],lw=0,rasterized=True,zorder=2)
  path_draw(ax,d['model_xy'],paths,F.INK,.65)
  root=d['roots'].loc[rid,['x','y']].to_numpy(float)
  ax.scatter(*root,marker='*',s=36,c=F.INK,edgecolor='white',lw=.4,zorder=12)
  for p in paths:ax.scatter(*d['model_xy'][p[-1]],s=9,facecolor='white',edgecolor=F.INK,lw=.55,zorder=10)
  fixed_tissue(ax,d)
  hs=[Line2D([],[],marker='o',ls='',ms=2.7,c=F.COLORS[c],label=F.LABELS[c]) for c in observed]
  fig.legend(handles=hs,loc='upper right',bbox_to_anchor=(rect[0]+rect[2],.447),fontsize=4.2,frameon=False,labelspacing=.15,handletextpad=.3)
 heading(.235,'D','Existing methods projected to the same original tissue coordinates')
 method_legend={}
 for j,(method,title) in enumerate([('CellRank_DPT','CellRank (DPT kernel)'),('PAGA_DPT','PAGA+DPT'),('Palantir','Palantir')]):
  ax=axes([.025+j*.325,.048,.305,.127],f'({j+1}) {title}')
  gray_tissue(ax,d,.18);F.draw_native(ax,d,classes,method)
  old=ax.get_legend();hs=old.legend_handles;labs=[t.get_text() for t in old.get_texts()];old.remove()
  method_legend.update(zip(labs,hs))
  fixed_tissue(ax,d)
 fig.legend(list(method_legend.values()),list(method_legend),loc='center',bbox_to_anchor=(.50,.211),ncol=5,fontsize=4.4,frameon=False,labelspacing=.3,handletextpad=.2,columnspacing=.8)
 fig.text(.027,.032,'Preview status: B/C use the exploratory spatial refit, not the frozen molecular forest. Its biological validation remains insufficient; previous enrichment statistics do not apply.',fontsize=5.5,color='#667784')
 fig.text(.027,.019,'B1, C and D share the same full-section extent and 1-mm scale. Stars: unchanged spatial anchors; circles: display endpoints (B2: source cells). Arrows are inferred order, not proven lineage.',fontsize=5.3,color='#667784')
 for ext in ['png','pdf','svg']:fig.savefig(OUT/f'Figure1_full_tissue_preview.{ext}',dpi=400,facecolor='white')
 plt.close(fig)
 pd.DataFrame(pathrows).to_csv(OUT/'BC_EXACT_SAME_DISPLAY_PATHS.csv',index=False)
 (OUT/'FIGURE_CONTRACT_AND_SOURCES.json').write_text(json.dumps({'claim':'Full Figure 1 exploratory spatial-path preview: assess actual tissue coverage without crop-based apparent elongation. No new biological claim.','archetype':'asymmetric mixed-modality figure','backend':'Python matplotlib','panels':{'A':'Unchanged existing graph partition/actual-cell UMAP/identity composition assets','B':'Existing unadopted spatial refit: three exact selected paths per region; B1 original tissue, B2 same exact edges in existing UMAP','C':'Exactly B paths in full-section coordinates, identity-restricted marker background','D':'Existing native comparison source paths; unchanged methods and inputs'},'scope':'Three identity-specific examples, not all twenty forests','source_sha256':hashes,'status':'Preview only; spatial refit did not pass previous program-validation gates; frozen enrichment cannot be transferred. Not an accepted final Figure1.','roots_moved':False,'spatial_axes':'Identical original full-section bounds in B1, C1-C3, D1-D3; calibrated 1000um bars','exports':['PNG','PDF','SVG']},indent=2))
 print(OUT/'Figure1_full_tissue_preview.png',flush=True)

if __name__=='__main__':main()
