"""Moderately pruned display of exact frozen paths, without a model refit.

Contract: preview an intermediate amount of trajectory structure, not an
exhaustive graph or a claim of longer biological development. Three root
identity examples, three/four actual source-to-endpoint paths each. Preserve
measured cells, exact parent edges and anchor points. Spatial plotting budget
is a disclosed display rule, not a model/biology selection criterion.
"""
import os,sys,json,hashlib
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
OUT=ROOT/'outputs/Moderate_pruning_preview_20261024'

def crossing_count(edges,xy):
 count=0
 for j,(u,v) in enumerate(edges):
  a,b=xy[[u,v]]
  for s,t in edges[:j]:
   if len({u,v,s,t})<4:continue
   c,d=xy[[s,t]]
   def cross(p,q,r):
    v,w=q-p,r-p
    return v[0]*w[1]-v[1]*w[0]
   if cross(a,b,c)*cross(a,b,d)<0 and cross(c,d,a)*cross(c,d,b)<0:count+=1
 return count

def select(d,rid,identity,extended=False):
 n=d['nodes'].loc[d['nodes'].root_id.eq(rid)&d['nodes'].identity.eq(identity)].set_index('node_id')
 e=d['edges'].loc[d['edges'].root_id.eq(rid)&d['edges'].identity.eq(identity)]
 parent=dict(zip(e.target.astype(int),e.source.astype(int)));xy=d['model_xy'];root=d['roots'].loc[rid,['x','y']].to_numpy(float)
 budget=10000 if extended else 7000;reach=4300 if extended else 3500;maxnodes=18 if extended else 14
 candidates=[]
 for tip in n.index:
  path=[int(tip)]
  while path[-1] in parent:path.append(parent[path[-1]])
  path=path[::-1]
  if not 6<=len(path)<=maxnodes:continue
  edge=list(zip(path[:-1],path[1:]));length=np.linalg.norm(np.diff(xy[path],axis=0),axis=1)
  if length.sum()>budget or np.linalg.norm(xy[path]-root,axis=1).max()>reach:continue
  candidates.append({'path':path,'edges':edge,'walk':float(length.sum()),'tau':float(n.loc[tip,'pseudotime']),'crossings':crossing_count(edge,xy)})
 if not candidates:raise RuntimeError('No paths satisfy display budget; do not invent a route')
 chosen=[];used=set();usededges=set();selected=[]
 for _ in range(4 if extended else 3):
  best=None;score=-np.inf
  for item in candidates:
   path=item['path'];new=set(path)-used
   if len(new)<3:continue
   ed=set(item['edges']);extra=ed-usededges
   joint_cross=crossing_count(list(extra)+list(usededges),xy)-crossing_count(list(usededges),xy)
   sep=min(np.linalg.norm(xy[path[-1]]-xy[p[-1]]) for p in selected) if selected else 0
   shared=len(set(path)&used)
   # More trunk/branch information, fewer repeated nodes and intersections.
   value=1.8*len(new)+3*item['tau']+min(sep/500,3)+min(shared,4)*.7-item['walk']/1800-3.5*joint_cross
   if value>score:best=item;score=value
  if best is None:break
  selected.append(best['path']);chosen.append(best);used.update(best['path']);usededges.update(best['edges'])
 return selected,n,{'eligible_paths':len(candidates),'display_path_budget':len(selected),'maximum_path_walk_um':budget,'maximum_radius_from_anchor_um':reach,'maximum_path_nodes':maxnodes}

def draw(ax,d,classes,rid,identity,paths,legend=True):
 xy=d['model_xy'];ed=np.array(sorted({(a,b) for p in paths for a,b in zip(p[:-1],p[1:])}),int);ids=np.array(sorted({i for p in paths for i in p}),int)
 own=np.flatnonzero(d['obs'].identity.to_numpy()==identity);distance=cKDTree(xy[ids]).query(xy[own])[0];near=own[distance<220];alpha=.84*np.exp(-.5*(distance[distance<220]/90)**2)
 for label in F.COLORS:
  keep=classes.display_class.to_numpy()[near]==label
  if keep.any():ax.scatter(xy[near[keep],0],xy[near[keep],1],s=2.0,c=F.COLORS[label],alpha=alpha[keep],lw=0,rasterized=True,zorder=1)
 length=np.linalg.norm(xy[ed[:,1]]-xy[ed[:,0]],axis=1);nonlocal_edge=length>150
 for mask,style in [(~nonlocal_edge,'solid'),(nonlocal_edge,(0,(4.5,2.0)))]:
  if not mask.any():continue
  seg=xy[ed[mask]];ax.add_collection(LineCollection(seg,colors='white',linewidths=2.8,zorder=3));ax.add_collection(LineCollection(seg,colors=F.INK,linewidths=1.15,linestyles=style,zorder=4))
 for u,v in ed:
  a,b=xy[[u,v]]
  ax.add_patch(FancyArrowPatch(a+.42*(b-a),a+.61*(b-a),arrowstyle='-|>',mutation_scale=7.2,lw=.8,color=F.INK,zorder=5))
 root=d['roots'].loc[rid,['x','y']].to_numpy(float);ax.scatter(*root,marker='*',s=100,c=F.INK,edgecolor='white',lw=.7,zorder=9)
 for p in paths:
  ax.scatter(*xy[p[-1]],s=20,facecolor='white',edgecolor=F.INK,lw=.85,zorder=7)
  ax.plot([root[0],xy[p[0],0]],[root[1],xy[p[0],1]],color='#94A1AB',ls=':',lw=.6,zorder=2)
 F.clean(ax,np.vstack([xy[near],root]),pad=.045)
 # Reserve headroom rather than cover cells with the legend.
 bottom,top=ax.get_ylim();ax.set_ylim(bottom,top-.23*(bottom-top))
 if legend:
  present=set(classes.display_class.iloc[near]);handles=[Line2D([],[],marker='o',ls='',c=F.COLORS[c],ms=3.3,label=F.LABELS[c]) for c in F.COLORS if c in present]
  ax.legend(handles=handles,loc='upper right',fontsize=6.4,frameon=True,edgecolor='#DEE4EA',facecolor='white',framealpha=.97,handletextpad=.35,labelspacing=.35)
 return ids,ed,near

def main():
 OUT.mkdir(exist_ok=True,parents=True);F.setup();d=F.load();classes=F.marker_classes(d);records=[];pathrows=[]
 protected=['forest/FINAL_DIRECTED_EDGES.csv','forest/FINAL_NODE_ASSIGNMENTS.csv','data/CANONICAL_SPATIAL_ANCHORS.csv'];hashes={p:hashlib.sha256((F.OUT/p).read_bytes()).hexdigest() for p in protected}
 for extended in [False,True]:
  variant='extended' if extended else 'moderate';fig,axes=plt.subplots(1,3,figsize=(15.6,5.6));solo_files=[]
  for j,(rid,identity) in enumerate(F.CASES):
   routes,n,meta=select(d,rid,identity,extended);ids,ed,near=draw(axes[j],d,classes,rid,identity,routes)
   title=f'({j+1}) {rid} · '+{'Stromal':'Stromal cells','B_cell':'B cells','Malignant_epithelial':'Malignant epithelial cells'}[identity]
   fig.text(.025+j*.327,.967,title,fontsize=11,weight='bold',va='top',color=F.INK)
   solo,ax=plt.subplots(figsize=(6.2,5.3));draw(ax,d,classes,rid,identity,routes);solo.subplots_adjust(left=.015,right=.985,bottom=.015,top=.985)
   for ext in ['png','pdf','svg']:solo.savefig(OUT/f'{rid}_{variant}.{ext}',dpi=400,bbox_inches='tight',pad_inches=.05)
   plt.close(solo)
   for k,path in enumerate(routes):
    for order,node in enumerate(path):pathrows.append({'variant':variant,'root_id':rid,'identity':identity,'path_id':k,'order':order,'node_id':node,'cell_name':d['obs'].cell_name.iloc[node]})
   records.append({'variant':variant,'root_id':rid,'identity':identity,**meta,'display_nodes':len(ids),'display_edges':len(ed),'background_real_cells':len(near),'x_span_um':np.ptp(d['model_xy'][ids,0]),'y_span_um':np.ptp(d['model_xy'][ids,1]),'display_order_max':float(n.loc[ids,'pseudotime'].max()),'model':'unchanged frozen molecular forest'})
   original=set(map(tuple,d['edges'].loc[d['edges'].root_id.eq(rid)&d['edges'].identity.eq(identity),['source','target']].to_numpy(int)))
   assert all(tuple(edge) in original for edge in ed)
   assert all(bool(n.loc[path[0],'is_source_cell']) for path in routes)
  fig.subplots_adjust(left=.02,right=.99,top=.92,bottom=.09,wspace=.12)
  fig.text(.025,.023,'Same frozen result; display pruning only. Stars: unchanged spatial anchors. Open circles: display endpoints, not inferred terminal fates. Dashed: nonlocal state associations.',fontsize=7.2,color='#667784')
  for ext in ['png','pdf','svg']:fig.savefig(OUT/f'Three_roots_{variant}.{ext}',dpi=350,facecolor='white')
  plt.close(fig)
 pd.DataFrame(records).to_csv(OUT/'DISPLAY_AUDIT.csv',index=False);pd.DataFrame(pathrows).to_csv(OUT/'EXACT_DISPLAY_PATHS.csv',index=False)
 assert hashes=={p:hashlib.sha256((F.OUT/p).read_bytes()).hexdigest() for p in protected}
 (OUT/'DISPLAY_PROTOCOL.json').write_text(json.dumps({'conclusion':'Intermediate-complexity preview of selected state relations, not a full biological trajectory or a new model.','backend':'Python matplotlib','selection':'All source-to-node frozen paths of6..14 nodes, cumulative physical length<=7000um, all path cells within3500um of anchor. Greedy3 paths balancing added nodes, spatial terminal spread, existing trunk reuse and crossings. Extended comparison6..18 nodes,10000um,4300um,4paths. Marker genes not used for path selection.','background':'Only measured same-identity cells near selected path nodes, Gaussian-faded at90um and truncated220um. No fake cells in long-edge gaps.','input_model':'Existing frozen molecular forest; not rejected spatial/hybrid refits.','scope':'Three existing identity-specific examples; not a replacement for all20 forests. Endpoints can be internal nodes; do not imply terminal fates. Global marker statistics do not become subset significance.','coordinate_changes':False,'new_edges_added':False,'protected_source_hashes':hashes,'exports':'PNG PDF SVG and exact cell-ID paths'},indent=2))
 print(pd.DataFrame(records).to_string(index=False),flush=True)

if __name__=='__main__':main()
