"""Display-only pruning of the existing, NOT adopted, spatial candidate.

Do not transplant molecular-forest enrichment statistics onto this candidate.
No refitting, moved roots, new cells or new edges in this plotting script.
"""
import sys, json, hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'algorithm/visualization'))
import draw_continuity_revision_v20_20261024 as C
import pandas as pd
import matplotlib.pyplot as plt
OUT=ROOT/'outputs/Moderate_pruning_preview_20261024'

def main():
 OUT.mkdir(parents=True,exist_ok=True)
 C.F.setup();d=C.F.load();classes=C.F.marker_classes(d)
 original_choose=C.choose
 C.choose=lambda n,e,xy:original_choose(n,e,xy,max_paths=3)
 fig,axes=plt.subplots(1,3,figsize=(15.6,5.6))
 audits=[];rows=[];hashes={}
 for j,(rid,identity) in enumerate(C.F.CASES):
  nf=C.OUT/f'{rid}_NODES.csv';ef=C.OUT/f'{rid}_EDGES.csv'
  for source in [nf,ef]:hashes[str(source)]=hashlib.sha256(source.read_bytes()).hexdigest()
  n=pd.read_csv(nf);e=pd.read_csv(ef)
  routes,audit=C.draw(axes[j],d,classes,n,e,rid,identity,True)
  handles,labels=axes[j].get_legend_handles_labels()
  # C.draw passes explicit handles, so get them from the Legend itself.
  oldlegend=axes[j].get_legend()
  handles=oldlegend.legend_handles;labels=[t.get_text() for t in oldlegend.get_texts()]
  oldlegend.remove()
  fig.legend(handles,labels,loc='upper right',bbox_to_anchor=(.325+j*.327,.90),fontsize=6.3,frameon=True,edgecolor='#E3E7EC',facecolor='white')
  audits.append(audit)
  original_edges=set(map(tuple,e[['source','target']].to_numpy(int)))
  for k,path in enumerate(routes):
   assert all((u,v) in original_edges for u,v in zip(path[:-1],path[1:]))
   for order,node in enumerate(path):rows.append(dict(root_id=rid,identity=identity,path_id=k,order=order,node_id=node,cell_name=d['obs'].cell_name.iloc[node]))
  title={'Stromal':'Stromal cells','B_cell':'B cells','Malignant_epithelial':'Malignant epithelial cells'}[identity]
  fig.text(.025+j*.327,.965,f'({j+1}) {rid} · {title}',fontsize=11,weight='bold',color=C.F.INK,va='top')
  solo,ax=plt.subplots(figsize=(6.5,5.6));C.draw(ax,d,classes,n,e,rid,identity,True)
  ax.get_legend().remove()
  solo.legend(handles,labels,loc='upper right',bbox_to_anchor=(.98,.99),fontsize=7,frameon=True,edgecolor='#E3E7EC')
  solo.subplots_adjust(left=.02,right=.98,bottom=.02,top=.80)
  for ext in ['png','pdf','svg']:solo.savefig(OUT/f'{rid}_spatial_three_branches.{ext}',dpi=400,bbox_inches='tight',pad_inches=.06)
  plt.close(solo)
 fig.subplots_adjust(left=.02,right=.99,top=.77,bottom=.10,wspace=.12)
 fig.text(.025,.038,'Spatial candidate · three selected branches per root · unchanged measured coordinates and spatial anchors · nearby measured cells only',fontsize=7.6,color='#60717D')
 fig.text(.025,.014,'Visualization preview, not an adopted final model. Existing enrichment statistics do not validate these refitted paths; arrows are inferred ordering, not proven lineage.',fontsize=7.1,color='#60717D')
 for ext in ['png','pdf','svg']:fig.savefig(OUT/f'Three_roots_spatial_pruned_preview.{ext}',dpi=350,facecolor='white')
 plt.close(fig)
 pd.DataFrame(audits).to_csv(OUT/'SPATIAL_PREVIEW_AUDIT.csv',index=False)
 pd.DataFrame(rows).to_csv(OUT/'SPATIAL_PREVIEW_EXACT_PATHS.csv',index=False)
 (OUT/'SPATIAL_PREVIEW_PROTOCOL.json').write_text(json.dumps({'status':'unadopted spatial model candidate; visual preview only','model_refitted_in_this_script':False,'branches_per_root':3,'path_selection':'Existing v20 longest/new-node/spatial-spread heuristic; no marker-based path selection','source_sha256':hashes,'roots_moved':False,'edge_geometry':'Exact original-cell positions and existing candidate directed edges','enrichment':'Frozen molecular-forest enrichment MUST NOT be applied to this refit; prior local candidate held-out program gates not passed'},indent=2))
 print(pd.DataFrame(audits).to_string(index=False),flush=True)

if __name__=='__main__':main()
