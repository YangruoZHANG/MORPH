"""Explore neutral expression UMAP layouts and audit root display overlap."""
from pathlib import Path
import os, sys, json

ROOT=Path(__file__).resolve().parents[2]
os.environ['NUMBA_CACHE_DIR']=str(ROOT/'tmp/current_frozen_numba_cache')
sys.modules['tensorflow']=None
import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.manifold import trustworthiness
import umap
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

OUT=ROOT/'outputs/Current_frozen_figures_corrected_20261021/embedding_exploration_20261022'
OUT.mkdir(parents=True,exist_ok=True)
P6=ROOT/'outputs/NicheForest_paper_frozen_candidate/P6_frozen_breast'
adata=ad.read_h5ad(ROOT/'outputs/tme_v7_4_3_3_anchor_bridge_all7/xenium_breast/metacell_adata.h5ad')
x=adata.X.toarray() if sp.issparse(adata.X) else np.asarray(adata.X)
x=x.astype(float);x=np.log1p(x/np.maximum(x.sum(1,keepdims=True),1)*1e4)
x=np.clip((x-x.mean(0))/np.maximum(x.std(0),.1),-10,10)
pcs=PCA(n_components=30,random_state=42).fit_transform(x)
nodes=pd.read_csv(P6/'phase_a/T0_STATE_NODE_ASSIGNMENTS.csv')
edges=pd.read_csv(ROOT/'outputs/Current_frozen_figures_corrected_20261021/source_data/local_display_edges.csv')
roots={'R0':1011,'R1':241,'R2':2015};colors={'R0':'#c9465c','R1':'#357db0','R2':'#28916e'}
sets={r:set(g.node_id.astype(int)) for r,g in nodes.groupby('root_id')}
owners={int(n):[r for r in sets if int(n) in sets[r]] for n in sorted(set.union(*sets.values()))}
unique={r:np.array([n for n,rr in owners.items() if rr==[r]],int) for r in roots}
shared=np.array([n for n,rr in owners.items() if len(rr)>1],int)
ids=np.array([n for r in roots for n in unique[r]],int)
labels=np.array([r for r in roots for n in unique[r]])
red=labels=='R0'
def cross_rate(z):
    nn=NearestNeighbors(n_neighbors=16).fit(z[ids]).kneighbors(return_distance=False)[:,:15]
    return float(np.mean(labels[nn[red]]!='R0'))

sample=np.random.default_rng(42).choice(len(adata),1200,replace=False)
hd_knn=NearestNeighbors(n_neighbors=16).fit(pcs).kneighbors(return_distance=False)[:,:15]
configs=[('current',15,.15),('compact',10,.05),('balanced',30,.15),('open',50,.05),('broad',75,.15),('very_broad',100,.2)]
rows=[];emb={};fig,axes=plt.subplots(2,3,figsize=(15,8.5),facecolor='white')
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],
                     'pdf.fonttype':42,'svg.fonttype':'none','font.size':9})
for ax,(label,nn,md) in zip(axes.flat,configs):
    print('fitting',label,nn,md,flush=True)
    xy=umap.UMAP(n_neighbors=nn,min_dist=md,random_state=42,n_jobs=1).fit_transform(pcs)
    emb[label]=xy
    ld_knn=NearestNeighbors(n_neighbors=16).fit(xy).kneighbors(return_distance=False)[:,:15]
    overlap=float(np.mean([len(set(a).intersection(b))/15 for a,b in zip(hd_knn,ld_knn)]))
    tw=float(trustworthiness(pcs[sample],xy[sample],n_neighbors=15))
    redcross=cross_rate(xy)
    rows.append(dict(candidate=label,n_neighbors=nn,min_dist=md,trustworthiness_15=tw,
                     expression_knn15_overlap=overlap,red_to_other_cross15=redcross))
    ax.scatter(xy[:,0],xy[:,1],s=.65,c='#dce2e6',alpha=.28,lw=0,rasterized=True)
    if len(shared):ax.scatter(xy[shared,0],xy[shared,1],s=5,c='#9a8aab',alpha=.75,lw=0,rasterized=True)
    for r in roots:
        pts=xy[unique[r]];ax.scatter(pts[:,0],pts[:,1],s=7,c=colors[r],alpha=.8,lw=0,rasterized=True)
        ee=edges[edges.root_id.eq(r)][['source','target']].to_numpy(int)
        ax.add_collection(LineCollection(xy[ee],colors=colors[r],linewidths=.65,alpha=.6,zorder=4))
        ax.scatter(*xy[roots[r]],marker='*',s=80,c=colors[r],edgecolor='white',linewidth=.8,zorder=5)
    ax.set_title(f'{label}  |  nn={nn}, min_dist={md}\ntrust={tw:.3f}  expression kNN={overlap:.3f}  red cross={redcross:.3f}',
                 loc='left',fontsize=10)
    ax.set_aspect('equal',adjustable='datalim');ax.set_xticks([]);ax.set_yticks([])
    for spine in ax.spines.values():spine.set_visible(False)
fig.text(.03,.025,'P6 fixed tree and roots; UMAP fits use expression only. Red cross = fraction of 15 trajectory-nearest nodes with a non-red exclusive root label (lower is more separated).',fontsize=8,color='#56616c')
fig.subplots_adjust(left=.025,right=.99,top=.95,bottom=.065,wspace=.07,hspace=.18)
for ext in ['png','pdf','svg']:fig.savefig(OUT/f'P6_expression_umap_separation_comparison.{ext}',dpi=230)
plt.close(fig)
scores=pd.DataFrame(rows);scores.to_csv(OUT/'P6_expression_umap_separation_scores.csv',index=False)
for label,xy in emb.items():
    if label=='current':continue
    pd.DataFrame(dict(node_id=np.arange(len(adata)),umap_1=xy[:,0],umap_2=xy[:,1])).to_csv(OUT/f'{label}_coordinates.csv',index=False)
(OUT/'audit_context.json').write_text(json.dumps(dict(n_metacells=len(adata),n_unique_tree_nodes=len(owners),
     exclusive_counts={r:len(unique[r]) for r in roots},shared_nodes=len(shared),
     high_dimensional_red_to_other_cross15=cross_rate(pcs),
     selection_status='exploratory; no manuscript coordinates changed'),indent=2),encoding='utf-8')
print(scores.to_string(index=False),flush=True)
print((OUT/'audit_context.json').read_text(encoding='utf-8'),flush=True)
