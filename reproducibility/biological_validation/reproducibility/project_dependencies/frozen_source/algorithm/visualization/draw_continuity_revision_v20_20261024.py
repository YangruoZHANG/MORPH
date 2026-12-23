"""Truthful path comparison: complete frozen state edges vs local refit."""
import os,sys,json,argparse
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'algorithm/visualization'))
import draw_research_freeze_20261024 as F
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch
from scipy.spatial import cKDTree
OUT=ROOT/'outputs/Trajectory_continuity_revision_20261024'

def choose(n,e,xy,max_paths=5):
 n=n.set_index('node_id');parent=dict(zip(e.target.astype(int),e.source.astype(int)));children=set(e.source)
 paths={};leaves=sorted([i for i in n.index if i not in children and i in parent])
 for tip in leaves:
  path=[tip]
  while path[-1] in parent:path.append(parent[path[-1]])
  paths[tip]=path[::-1]
 tau=n.pseudotime.to_dict();depth={i:len(p) for i,p in paths.items()}
 # Every terminal path is eligible. The display heuristic balances new
 # path nodes and terminal spatial spread, and never reads marker programs.
 chosen=[];used=set();sectors=[];source=np.array([xy[p[0]] for p in paths.values()]);center=np.median(source,axis=0)
 for _ in range(max_paths):
  best=None;score=-np.inf
  for tip,path in paths.items():
   if tip in chosen:continue
   shared=len(set(path)&used);fresh=len(path)-shared
   sep=min(np.linalg.norm(xy[tip]-xy[x]) for x in chosen) if chosen else 0
   branch=2 if shared>=3 else 0
   value=fresh+branch+min(sep/100,18)+3*tau[tip]
   if value>score:best,score=tip,value
  if best is None:break
  chosen.append(best);used.update(paths[best])
 return [paths[i] for i in chosen]

def draw(ax,d,classes,n,e,rid,identity,spatial=False):
 xy=d['model_xy'];routes=choose(n,e,xy);selected_edges=np.array(sorted({(u,v) for p in routes for u,v in zip(p[:-1],p[1:])}),int).reshape(-1,2)
 ids=np.array(sorted({v for p in routes for v in p}),int);length=np.linalg.norm(xy[selected_edges[:,0]]-xy[selected_edges[:,1]],axis=1);long=length>150
 # Background follows actual path cells, not the empty interiors of long
 # state-association edges. Gaussian fading avoids hard circular cut-outs.
 own=np.flatnonzero(d['obs'].identity.to_numpy()==identity);distance=cKDTree(xy[ids]).query(xy[own])[0]
 nearby=own[distance<=240];weight=np.exp(-.5*(distance[distance<=240]/95)**2)
 for label in F.COLORS:
  keep=classes.display_class.to_numpy()[nearby]==label
  if keep.any():ax.scatter(xy[nearby[keep],0],xy[nearby[keep],1],s=1.8,c=F.COLORS[label],alpha=.8*weight[keep],lw=0,rasterized=True,zorder=2)
 for mask,ls,alpha in [(~long,'solid',1),(long,(0,(4,3)),.7)]:
  if mask.any():
   seg=xy[selected_edges[mask]];ax.add_collection(LineCollection(seg,colors='white',linewidths=2.6,zorder=3));ax.add_collection(LineCollection(seg,colors=F.INK,linewidths=.85,linestyles=ls,alpha=alpha,zorder=4))
 for path in routes:
  points=xy[path];seglen=np.linalg.norm(np.diff(points,axis=0),axis=1);cum=np.r_[0,np.cumsum(seglen)];targets=np.linspace(0,cum[-1],8)[1:-1]
  for target in targets:
   j=min(np.searchsorted(cum,target,side='right')-1,len(path)-2);a,b=points[j:j+2]
   ax.add_patch(FancyArrowPatch(a+.40*(b-a),a+.67*(b-a),arrowstyle='-|>',mutation_scale=6,lw=.7,color=F.INK,zorder=5))
  ax.scatter(*points[-1],s=18,facecolor='white',edgecolor=F.INK,lw=.8,zorder=6)
 root=d['roots'].loc[rid,['x','y']].to_numpy(float);ax.scatter(*root,s=85,marker='*',color=F.INK,edgecolor='white',lw=.6,zorder=8)
 for start in sorted({p[0] for p in routes}):ax.plot([root[0],xy[start,0]],[root[1],xy[start,1]],c='#929EA7',lw=.5,ls=':',zorder=3)
 limits=np.vstack([xy[nearby],root]);F.clean(ax,limits)
 bottom,top=ax.get_ylim();ax.set_ylim(bottom,top-.16*(bottom-top))
 handles=[Line2D([],[],marker='o',ls='',ms=3,c=F.COLORS[c],label=F.LABELS[c]) for c in F.COLORS if c in set(classes.display_class.iloc[nearby])]
 if long.any():handles.append(Line2D([],[],c=F.INK,lw=.8,ls='--',label='Nonlocal state edge (>150 um)'))
 ax.legend(handles=handles,loc='upper right',fontsize=5.7,frameon=True,facecolor='white',framealpha=.96,edgecolor='#E3E7EC')
 tau=n.set_index('node_id').pseudotime
 return routes,{'root_id':rid,'identity':identity,'n_display_nodes':len(ids),'n_display_edges':len(selected_edges),'n_display_nonlocal_edges':int(long.sum()),
  'longest_path_nodes':max(map(len,routes)),'maximum_display_order':float(tau.loc[ids].max()),'minimum_display_order':float(tau.loc[ids].min()),
  'x_span_um':float(np.ptp(xy[ids,0])),'y_span_um':float(np.ptp(xy[ids,1])),'n_background_real_cells':len(nearby)}

def main():
 p=argparse.ArgumentParser();p.add_argument('--hybrid-cap',type=int,choices=[300,600,1200]);args=p.parse_args()
 F.setup();d=F.load();classes=F.marker_classes(d)
 prefix=OUT/'hybrid_v21' if args.hybrid_cap else OUT
 suffix=f'_cap{args.hybrid_cap}' if args.hybrid_cap else ''
 nodes=pd.concat([pd.read_csv(prefix/(rid+suffix+'_NODES.csv')) for rid,identity in F.CASES],ignore_index=True)
 edges=pd.concat([pd.read_csv(prefix/(rid+suffix+'_EDGES.csv')) for rid,identity in F.CASES],ignore_index=True)
 records=[];paths=[];fig,axes=plt.subplots(2,3,figsize=(15.6,10.2));newfig,newaxes=plt.subplots(1,3,figsize=(15.6,5.1))
 for j,(rid,identity) in enumerate(F.CASES):
  for row,(nn,ee,name) in enumerate([(d['nodes'],d['edges'],'Frozen full state forest'),(nodes,edges,'Spatially constrained refit (development)')]):
   n=nn.loc[nn.root_id.eq(rid)&nn.identity.eq(identity)];e=ee.loc[ee.root_id.eq(rid)&ee.identity.eq(identity)]
   routes,audit=draw(axes[row,j],d,classes,n,e,rid,identity,row==1);audit['model']=name;records.append(audit)
   fig.text(.025+j*.327,.965-row*.465,f'{chr(65+row)}({j+1}) {rid} · {identity.replace("_"," ")}\n{name}',fontsize=10,weight='bold',va='top')
   for pid,route in enumerate(routes):paths.extend({'model':name,'root_id':rid,'identity':identity,'path_id':pid,'order':k,'node_id':v,'cell_name':d['obs'].cell_name.iloc[v]} for k,v in enumerate(route))
   if row==1:
    draw(newaxes[j],d,classes,n,e,rid,identity,True);newfig.text(.025+j*.327,.965,f'({j+1}) {rid} · {identity.replace("_"," ")}',fontsize=12,weight='bold',va='top')
    solo,ax=plt.subplots(figsize=(6.5,5.6));draw(ax,d,classes,n,e,rid,identity,True);solo.subplots_adjust(left=.02,right=.98,bottom=.02,top=.98)
    for ext in ['png','pdf','svg']:solo.savefig(prefix/f'{rid}{suffix}_continuous_candidate.{ext}',dpi=400,bbox_inches='tight',pad_inches=.08)
    plt.close(solo)
 fig.subplots_adjust(left=.02,right=.99,top=.94,bottom=.055,wspace=.12,hspace=.22)
 fig.text(.025,.018,'Fixed anchors and measured cell positions. Dashed: nonlocal molecular-state association. Solid: local inferred edge. No lineage or migration claim.',fontsize=8,color='#60717D')
 newfig.subplots_adjust(left=.02,right=.99,top=.90,bottom=.07,wspace=.12)
 foot=f'Development candidate: refitted graph and order. Frozen program statistics do not apply. Dashed state edges >150 um; distance ceiling {args.hybrid_cap} um.' if args.hybrid_cap else 'Development candidate: graph and order refitted together. Frozen program statistics do not apply. All plotted edges connect measured same-identity cells within 150 um.'
 newfig.text(.025,.02,foot,fontsize=8,color='#60717D')
 for f,stem in [(fig,'FULL_vs_SPATIAL_PATH_COMPARISON'),(newfig,'THREE_ROOT_CONTINUOUS_CANDIDATE')]:
  for ext in ['png','pdf','svg']:f.savefig(prefix/(stem+suffix+'.'+ext),dpi=350,facecolor='white')
  plt.close(f)
 pd.DataFrame(records).to_csv(prefix/('DISPLAY_PATH_AUDIT'+suffix+'.csv'),index=False);pd.DataFrame(paths).to_csv(prefix/('DISPLAY_ACTUAL_PATHS'+suffix+'.csv'),index=False)
 print(pd.DataFrame(records).to_string(index=False),flush=True)

if __name__=='__main__':main()
