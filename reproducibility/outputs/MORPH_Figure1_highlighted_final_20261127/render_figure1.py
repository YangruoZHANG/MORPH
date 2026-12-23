"""Visual-only Figure1 revision; cached scores, exact archived edges, unchanged A/B."""
from pathlib import Path
import sys,json,hashlib,shutil,gc
import numpy as np,pandas as pd
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb,LinearSegmentedColormap,Normalize
from matplotlib.collections import LineCollection
from matplotlib.patches import FancyArrowPatch
from matplotlib.lines import Line2D
from PIL import Image
O=Path(__file__).resolve().parent;R=O.parents[1];OLD=R/'outputs/MORPH_biological_figure_candidates_20261127/source_data';BASE=R/'outputs/Count_spatial_agreement_states_v70_20261025/ensemble';B=R/'SUBMISSION_FINAL/outputs/Figure1_heatmap_boxplot_B_20261029'
INK='#28343D';ROOTS=['R0','R1','R2'];METHODS=['MORPH','CellRank_DPT','PAGA_DPT','Palantir'];TITLE={'MORPH':'MORPH','CellRank_DPT':'CellRank-on-DPT','PAGA_DPT':'PAGA+DPT','Palantir':'Palantir'};TARGET={'R0':'ECM remodelling','R1':'B-cell secretory','R2':'Lipid-related'}
plt.rcParams.update({'font.family':'Arial','font.size':10,'pdf.fonttype':42,'svg.fonttype':'none'})
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def copy(p,q):q.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,q)
def prepare():
 for folder in ['figures','previews','source_data','retained_AB']: (O/folder).mkdir(exist_ok=True)
 files=[OLD/'ALL_OBSERVED_CELLS_PROGRAMMES_AND_MEMBERSHIP.csv',OLD/'STATE_COORDINATES.csv',OLD/'PROGRAMME_DEFINITIONS.csv',OLD/'ORIGINAL_PATH_NODES.csv',B/'Figure1_heatmap_boxplot_B.png']
 for p in files[:4]:copy(p,O/'source_data'/p.name)
 copy(files[4],O/'retained_AB/ORIGINAL_Figure1.png');im=Image.open(files[4]);crop=(0,0,im.width,round(im.height*1168/2222.222222));im.crop(crop).save(O/'retained_AB/UNCHANGED_AB_crop.png');(O/'retained_AB/AB_CROP.json').write_text(json.dumps(dict(source=str(files[4]),crop_pixels=crop,source_sha256=sha(files[4]),operation='exact pixel crop; no repainting or score modification')))
 for root in ROOTS:
  for name in ['STATUS.json','PROTOCOL.json']:
   p=BASE/f'native_methods/{root}/{name}';copy(p,O/f'source_data/native/{root}/{name}');files.append(p)
  for method in METHODS[1:]:
   for name in [f'{method}_PATH_EDGES.csv',f'{method}_NODES.csv']:
    p=BASE/f'native_methods/{root}/{name}';copy(p,O/f'source_data/native/{root}/{name}');files.append(p)
  p=B/f'SOURCE_DATA_{root}_observed_states.csv';copy(p,O/'source_data'/p.name);files.append(p)
 (O/'source_data/INPUT_HASHES.json').write_text(json.dumps({str(p):sha(p) for p in files},indent=2));print('PREPARED cached inputs and pixel-identical AB crop',flush=True)
def load():
 S=O/'source_data';d=pd.read_csv(S/'ALL_OBSERVED_CELLS_PROGRAMMES_AND_MEMBERSHIP.csv');units=pd.read_csv(S/'STATE_COORDINATES.csv').set_index('node_id');defs=pd.read_csv(S/'PROGRAMME_DEFINITIONS.csv');names=list(dict.fromkeys(defs.programme))+['Low / unresolved'];col=defs.groupby('programme').colour.first().to_dict();col[names[-1]]='#D4DADE';paths=pd.read_csv(S/'ORIGINAL_PATH_NODES.csv');xy=d[['spatial_x','spatial_y']].to_numpy();routes={};audit=[];status={}
 def mask_for(edges):
  if len(edges)==0:return np.zeros(len(d),bool)
  seg=units.loc[edges.to_numpy().ravel(),['spatial_x','spatial_y']].to_numpy().reshape(-1,2,2);samples=np.concatenate([np.linspace(a,b,max(2,int(np.linalg.norm(b-a)/35))) for a,b in seg]);return cKDTree(samples).query(xy)[0]<=150
 for method in METHODS:
  for root in ROOTS:
   if method=='MORPH':
    q=paths[paths.root_id.eq(root)];es=[];ends=[];starts=[]
    for _,g in q.groupby('path_id'):
     ids=g.sort_values('order').unit_node_id.to_numpy(int);es.extend(zip(ids[:-1],ids[1:]));starts.append(int(ids[0]));ends.append(int(ids[-1]))
    edges=pd.DataFrame(es,columns=['source','target']);rootnode=starts[0];mask=d[root+'_near150'].to_numpy(bool);state='archived representative paths'
   else:
    table=pd.read_csv(S/f'native/{root}/{method}_PATH_EDGES.csv');edges=table[['source','target']].copy();ends=[int(g.sort_values('order').target.iloc[-1]) for _,g in table.groupby('path_id')];entry=next(r for r in json.loads((S/f'native/{root}/STATUS.json').read_text()) if r['method']==method);rootnode=int(units.index[units.unit_id.eq(entry['seed_cell'])][0]);mask=mask_for(edges);state='no terminal called' if not len(edges) else entry['status'];status[method,root]=entry
   edges.to_csv(S/f'{method}_{root}_ALL_ORIGINAL_PATH_EDGES.csv',index=False);routes[method,root]=dict(edges=edges,root=rootnode,ends=ends,mask=mask,state=state);audit.append(dict(method=method,root=root,edge_rows=len(edges),unique_directed_edges=len(edges.drop_duplicates()),n_paths=len(ends),root_state=rootnode,local_cells=int(mask.sum()),status=state,all_edge_rows_preserved=True))
 pd.DataFrame(audit).to_csv(O/'PATH_COMPLETENESS_AUDIT.csv',index=False)
 fair={root:np.logical_or.reduce([routes[m,root]['mask'] for m in METHODS]) for root in ROOTS}
 # Identical row IDs and identical panel-specific RGBA for all four methods.
 fairdata=[]
 for root in ROOTS:
  ix=np.flatnonzero(fair[root]);colour=[]
  for label in d.programme_class.iloc[ix]:
   rgb=np.array(to_rgb(col[label]));target=label==TARGET[root];rgb=rgb if target else .62+.38*rgb;colour.append((*rgb,.88 if target else .45))
  z=pd.DataFrame(colour,columns=['r','g','b','a']);z.insert(0,'raw_row',ix);z['root']=root;fairdata.append(z)
 pd.concat(fairdata).to_csv(S/'FAIR_COMMON_BACKGROUND_ROWS_AND_RGBA.csv',index=False)
 bounds=(xy.min(0)-np.array([150,150]),xy.max(0)+np.array([150,150]));return d,units,defs,names,col,xy,routes,fair,bounds
def decorate(ax,bounds):
 lo,hi=bounds;ax.set_xlim(lo[0],hi[0]);ax.set_ylim(lo[1],hi[1]);ax.set_aspect('equal');ax.axis('off')
 # Below the data axes, not on top of trajectory/cell coordinates.
 f=1000/(hi[0]-lo[0]);ax.plot([.025,.025+f],[-.045,-.045],transform=ax.transAxes,clip_on=False,c=INK,lw=1.6);ax.text(.025+f/2,-.025,'1 mm',transform=ax.transAxes,ha='center',va='bottom',fontsize=8)
def background(ax,D,masks,emphasis):
 d,units,defs,names,col,xy,routes,fair,bounds=D;mask=np.logical_or.reduce(list(masks.values()));ix=np.flatnonzero(mask)
 for name in names:
  own=ix[d.programme_class.iloc[ix].eq(name).to_numpy()];rgb=np.array(to_rgb(col[name]));target=name in emphasis
  if target:
   # D highlights only where that root's path neighbourhood exists.
   on=np.logical_or.reduce([masks[r] for r in masks if TARGET[r]==name]);strong=own[on[own]];soft=own[~on[own]]
  else:strong=np.array([],int);soft=own
  ax.scatter(*xy[soft].T,s=.6,c=[.62+.38*rgb],alpha=.45,lw=0,rasterized=True,zorder=1)
  ax.scatter(*xy[strong].T,s=1.0,c=[rgb],alpha=.88,lw=0,rasterized=True,zorder=2)
 return ix
def lines(ax,D,method,root):
 d,u,defs,names,col,xy,routes,fair,bounds=D;g=routes[method,root];edges=g['edges'];seg=u.loc[edges.to_numpy().ravel(),['spatial_x','spatial_y']].to_numpy().reshape(-1,2,2)
 if len(seg):
  ax.add_collection(LineCollection(seg,colors=INK,linewidths=.75,zorder=5))
  for a,b in seg:
   if np.linalg.norm(b-a)>1e-8:ax.add_patch(FancyArrowPatch(a+.44*(b-a),a+.64*(b-a),arrowstyle='-|>',mutation_scale=5.5,color=INK,lw=.45,zorder=6))
 point=u.loc[g['root'],['spatial_x','spatial_y']].to_numpy(float);ax.scatter(*point,marker='*',s=70,c=INK,ec='white',lw=.55,zorder=8)
 for end in g['ends']:ax.scatter(*u.loc[end,['spatial_x','spatial_y']].to_numpy(float),s=18,fc='white',ec=INK,lw=.8,zorder=7)
def legend(fig,D,y=.04):
 d,u,defs,names,col,xy,routes,fair,bounds=D;handles=[Line2D([],[],marker='o',ls='',ms=5,c=col[n],label=n.replace('remodelling','remodeling')) for n in names];handles+=[Line2D([],[],marker='*',ls='',ms=8,c=INK,label='Supplied source state'),Line2D([],[],marker='o',ls='',ms=5,mfc='white',mec=INK,label='Path endpoint')];fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,y),ncol=5,frameon=False,fontsize=9,columnspacing=1.2,handletextpad=.4,labelspacing=.5)
def row(fig,rect,D,kind,head=True):
 x,y,w,h=rect
 if head:fig.text(x+.025*w,y+.93*h,('C  MORPH trajectories and local programme context' if kind=='C' else 'D  Expression-based methods projected into tissue'),fontsize=18,weight='bold',color=INK)
 for j in range(3):
  ax=fig.add_axes([x+(.025+j*.325)*w,y+.14*h,.30*w,.68*h]);decorate(ax,D[-1])
  if kind=='C':
   root=ROOTS[j];background(ax,D,{root:D[6]['MORPH',root]['mask']},[TARGET[root]]);lines(ax,D,'MORPH',root);title=root+' | '+{'R0':'Stromal','R1':'B-cell','R2':'Malignant epithelial'}[root]
  else:
   method=METHODS[j+1];background(ax,D,{r:D[6][method,r]['mask'] for r in ROOTS},list(TARGET.values()))
   for root in ROOTS:lines(ax,D,method,root)
   title=TITLE[method]
   missing=[r for r in ROOTS if not len(D[6][method,r]['edges'])]
   if missing:title+=' · '+', '.join(missing)+': no terminal'
  ax.set_title(title,fontsize=13,pad=8,loc='left')
def save(fig,name):
 for ext in ['pdf','svg','png']:fig.savefig(O/'figures'/f'{name}.{ext}',dpi=600 if ext=='png' else 300,facecolor='white')
 plt.close(fig)
 with Image.open(O/'figures'/f'{name}.png') as im:im.thumbnail((1800,1600));im.save(O/'previews'/f'{name}.png')
 gc.collect();print('EXPORTED',name,flush=True)
def main():
 if not (O/'retained_AB/UNCHANGED_AB_crop.png').exists():prepare()
 D=load();contract=dict(backend='Python',purpose='Return to accepted highlighted programme context, dark exact-edge routes;no inference',AB='pixel crop of accepted heatmap/boxplot Figure1;source retained unchanged',geometry='All archived path edge rows; no smoothing, no field integration, no connection removal',stages='No S0-S3 spatial badges;independent stage score panel from archived table',background='150um path-specific neighbourhoods;FAIR uses fixed cohort-wise union acrossall4 methods and identical RGBA',scale='same world-coordinate limits for all maps;1mm scale outside data axes',export='PDF/SVG+600dpiPNG;sourceAB400dpi bitmap retained, not falsely improved by resampling')
 (O/'FIGURE_CONTRACT.json').write_text(json.dumps(contract,indent=2));
 for kind in ['C','D']:
  fig=plt.figure(figsize=(12,4.7));row(fig,(0,.14,1,.86),D,kind);legend(fig,D,.01);save(fig,'Figure1_'+kind)
  for j in range(3):
   fig=plt.figure(figsize=(4.4,3.9));ax=fig.add_axes([.07,.16,.88,.76]);decorate(ax,D[-1])
   if kind=='C':r=ROOTS[j];background(ax,D,{r:D[6]['MORPH',r]['mask']},[TARGET[r]]);lines(ax,D,'MORPH',r);name='Figure1_C_'+r;title=r+' | '+TARGET[r]
   else:
    m=METHODS[j+1];background(ax,D,{r:D[6][m,r]['mask'] for r in ROOTS},list(TARGET.values()))
    for r in ROOTS:lines(ax,D,m,r)
    name='Figure1_D_'+m;title=TITLE[m]
    empty=[r for r in ROOTS if len(D[6][m,r]['edges'])==0]
    if empty:ax.text(.02,.96,', '.join(empty)+': no terminal called',transform=ax.transAxes,fontsize=8,va='top')
   ax.set_title(title,fontsize=12,loc='left');save(fig,name)
 # Preserve the exact A/B bitmap crop; content is never regenerated.
 ab=Image.open(O/'retained_AB/UNCHANGED_AB_crop.png');width=12;abheight=width*ab.height/ab.width;height=abheight+8.3;fig=plt.figure(figsize=(width,height));ax=fig.add_axes([0,1-abheight/height,1,abheight/height]);ax.imshow(ab,interpolation='none',aspect='auto');ax.axis('off');row(fig,(0,4.55/height,1,3.75/height),D,'C');row(fig,(0,.75/height,1,3.75/height),D,'D');legend(fig,D,.006);save(fig,'Figure1_complete_AB_unchanged')
 # Complete tissue continuous maps, no inset, same programme scores as the selected preview.
 fig=plt.figure(figsize=(12,4.6));d,u,defs,names,col,xy,routes,fair,bounds=D
 for j,r in enumerate(ROOTS):
  ax=fig.add_axes([.025+j*.325,.22,.30,.65]);decorate(ax,bounds);v=d[TARGET[r]].to_numpy();low,high=np.quantile(v,[.02,.98]);cmap=LinearSegmentedColormap.from_list(r,['#F0F0ED',col[TARGET[r]]]);p=ax.scatter(*xy.T,c=v,cmap=cmap,vmin=low,vmax=high,s=.8,lw=0,rasterized=True);ax.set_title(r+' | '+TARGET[r],fontsize=12,loc='left');ca=fig.add_axes([.04+j*.325,.095,.27,.025]);cb=fig.colorbar(p,cax=ca,orientation='horizontal');cb.set_label('Programme score (gene z-score mean)',fontsize=8);cb.ax.tick_params(labelsize=8)
 save(fig,'Supporting_S1_full_tissue_programme_expression')
 fig,axs=plt.subplots(1,3,figsize=(12,3.4),layout='constrained')
 for ax,r in zip(axs,ROOTS):
  q=pd.read_csv(O/f'source_data/SOURCE_DATA_{r}_observed_states.csv');values=[q.loc[q.quartile.eq(k),'display_program'].to_numpy() for k in range(4)];bp=ax.boxplot(values,tick_labels=['S0','S1','S2','S3'],patch_artist=True,showfliers=True,flierprops=dict(markersize=1,alpha=.3))
  for b in bp['boxes']:b.set(facecolor=col[TARGET[r]],alpha=.5)
  ax.set_title(r+' | frozen-stage expression',fontsize=12);ax.set_ylabel('Archived programme score');ax.set_xlabel('Frozen pseudotime quartile');ax.spines[['top','right']].set_visible(False)
 save(fig,'Supporting_S2_frozen_stage_expression')
 fig=plt.figure(figsize=(12,12.5))
 for i,m in enumerate(METHODS):
  for j,r in enumerate(ROOTS):
   ax=fig.add_axes([.04+j*.325,.12+(3-i)*.215,.295,.175]);decorate(ax,bounds);background(ax,D,{r:fair[r]},[TARGET[r]]);lines(ax,D,m,r);ax.set_title(TITLE[m]+' | '+r,fontsize=11,loc='left')
   if not len(routes[m,r]['edges']):ax.text(.03,.5,'No terminal called',transform=ax.transAxes,fontsize=10)
 legend(fig,D,.015);save(fig,'Supporting_S3_identical_background_fair_comparison');print('ALL FIGURES COMPLETE',flush=True)
if __name__=='__main__':main()
