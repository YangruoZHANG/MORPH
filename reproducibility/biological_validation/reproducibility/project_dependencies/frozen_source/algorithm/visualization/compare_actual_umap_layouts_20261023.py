"""Whole-background layout comparisons, with identical current tree and roots."""
from pathlib import Path
import os,sys,json,hashlib
ROOT=Path(__file__).resolve().parents[2]
os.environ['NUMBA_CACHE_DIR']=str(ROOT/'tmp/current_frozen_numba_cache')
os.environ['OMP_NUM_THREADS']='2'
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
from matplotlib.lines import Line2D

OUT=ROOT/'outputs/UMAP_actual_layout_comparison_20261023'
P6=ROOT/'outputs/NicheForest_paper_frozen_candidate/P6_frozen_breast'
PREV=ROOT/'outputs/Current_frozen_figures_corrected_20261021'
COL={'R0':'#c9465c','R1':'#357db0','R2':'#28916e'}
ANCHORS={'R0':1011,'R1':241,'R2':2015}

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],'font.size':9,'pdf.fonttype':42,'svg.fonttype':'none'})
    a=ad.read_h5ad(ROOT/'outputs/tme_v7_4_3_3_anchor_bridge_all7/xenium_breast/metacell_adata.h5ad')
    x=a.X.toarray() if sp.issparse(a.X) else np.asarray(a.X)
    x=np.log1p(x.astype(float)/np.maximum(x.sum(1,keepdims=True),1)*1e4)
    pcs=PCA(n_components=30,random_state=42).fit_transform(np.clip((x-x.mean(0))/np.maximum(x.std(0),.1),-10,10))
    old=pd.read_csv(ROOT/'outputs/v7_8_1_frozen_A0_trajectory_aware_embedding/xenium_breast/xenium_breast_metacells_selected_umap.csv').set_index('node_id').reindex(range(len(a)))
    assert np.array_equal(old.node_name.to_numpy(),a.obs_names.to_numpy())
    layouts=[('A  Previous coordinates + current tree',old[['umap_1','umap_2']].to_numpy(),'legacy; raw-cell PCA; axes 2/3; old-tree selection'),
             ('B  Current 2D layout',pd.read_csv(PREV/'source_data/expression_only_umap.csv')[['umap_1','umap_2']].to_numpy(),'metacell PCA30; nn15; min_dist .15')]
    for label,key in [('C  Compact 2D layout','compact'),('D  Open 2D layout','open')]:
        z=pd.read_csv(PREV/f'embedding_exploration_20261022/{key}_coordinates.csv')[['umap_1','umap_2']].to_numpy()
        layouts.append((label,z,'metacell PCA30; '+('nn10; min_dist .05' if key=='compact' else 'nn50; min_dist .05')))
    cache=OUT/'new_3d_coordinates.csv'
    if cache.exists():z3=pd.read_csv(cache).iloc[:,1:].to_numpy()
    else:
        print('Fit true 3D UMAP',flush=True)
        z3=umap.UMAP(n_components=3,n_neighbors=50,min_dist=.05,random_state=42,n_jobs=1).fit_transform(pcs)
        pd.DataFrame({'node_id':range(len(a)),**{f'axis{i+1}':z3[:,i] for i in range(3)}}).to_csv(cache,index=False)
    for letter,ij in zip('EFG',[(0,1),(0,2),(1,2)]):
        layouts.append((f'{letter}  New 3D UMAP: axes {ij[0]+1}/{ij[1]+1}',z3[:,ij],'same fitted 3D embedding; different axis pair'))
    cache=OUT/'new_cosine_coordinates.csv'
    if cache.exists():zc=pd.read_csv(cache)[['umap_1','umap_2']].to_numpy()
    else:
        print('Fit cosine UMAP',flush=True)
        zc=umap.UMAP(n_components=2,n_neighbors=30,min_dist=.1,metric='cosine',random_state=17,n_jobs=1).fit_transform(pcs)
        pd.DataFrame({'node_id':range(len(a)),'umap_1':zc[:,0],'umap_2':zc[:,1]}).to_csv(cache,index=False)
    layouts.append(('H  Cosine-neighborhood 2D',zc,'metacell PCA30; cosine; nn30; min_dist .10'))
    nodes=pd.read_csv(P6/'phase_a/T0_STATE_NODE_ASSIGNMENTS.csv')
    edges=pd.read_csv(ROOT/'outputs/Publication_alignment_20261023/source_data/local_display_edges.csv')
    owners=np.zeros((len(a),3),bool)
    for j,r in enumerate(COL):owners[nodes.loc[nodes.root_id.eq(r),'node_id'].astype(int),j]=True
    shared=owners.sum(1)>1
    ids=np.flatnonzero(owners.sum(1)==1);labels=owners[ids].argmax(1)
    sample=np.random.default_rng(42).choice(len(a),1200,replace=False)
    hd=NearestNeighbors(n_neighbors=16).fit(pcs).kneighbors(return_distance=False)[:,:15]
    fig,axs=plt.subplots(2,4,figsize=(19,10),facecolor='white')
    rows=[]
    for i,(title,z,description) in enumerate(layouts):
        assert np.isfinite(z).all() and z.shape==(5405,2)
        ld=NearestNeighbors(n_neighbors=16).fit(z).kneighbors(return_distance=False)[:,:15]
        recall=float(np.mean([len(set(p)&set(q))/15 for p,q in zip(hd,ld)]))
        tw=float(trustworthiness(pcs[sample],z[sample],n_neighbors=15))
        nn=NearestNeighbors(n_neighbors=16).fit(z[ids]).kneighbors(return_distance=False)[:,:15]
        red=labels==0
        cross=float(np.mean(labels[nn[red]]!=0))
        row={'panel':title,'description':description,'trustworthiness_15':tw,'expression_knn15_recall':recall,'R0_other_cross15':cross,'coordinate_sha256':hashlib.sha256(np.ascontiguousarray(z).tobytes()).hexdigest()}
        rows.append(row)
        ax=axs.flat[i]
        ax.scatter(*z.T,s=2.0,c='#c4cdd4',alpha=.55,lw=0,rasterized=True)
        ax.scatter(*z[shared].T,s=7,c='#a28bb4',alpha=.7,lw=0,rasterized=True)
        for j,(r,c) in enumerate(COL.items()):
            sel=owners[:,j]&~shared
            ax.scatter(*z[sel].T,s=8,c=c,alpha=.8,lw=0,rasterized=True)
            seg=z[edges.loc[edges.root_id.eq(r),['source','target']].to_numpy(int)]
            ax.add_collection(LineCollection(seg,colors='white',linewidths=1.8,zorder=4))
            ax.add_collection(LineCollection(seg,colors=c,linewidths=.9,alpha=.88,zorder=5))
            ax.scatter(*z[ANCHORS[r]],marker='*',s=100,c=c,edgecolor='white',lw=.7,zorder=6)
        ax.set_title(title+'\n'+description,loc='left',fontsize=9.6,pad=12)
        ax.text(.01,-.035,f'Expression trust={tw:.3f}   kNN recall={recall:.3f}\nR0 cross-root neighbors={cross:.3f}',transform=ax.transAxes,fontsize=8,color='#56616c')
        ax.set_aspect('equal',adjustable='datalim');ax.set_xticks([]);ax.set_yticks([])
        for spine in ax.spines.values():spine.set_visible(False)
        pd.DataFrame({'node_id':range(len(a)),'unit_id':a.obs_names,'umap_1':z[:,0],'umap_2':z[:,1]}).to_csv(OUT/f'panel_{chr(65+i)}_coordinates.csv',index=False)
        print(title,tw,recall,cross,flush=True)
    fig.legend(handles=[Line2D([],[],ls='',marker='o',color=c,label=r) for r,c in COL.items()]+[Line2D([],[],ls='',marker='o',color='#a28bb4',label='Shared nodes')],loc='lower center',ncol=4,frameon=False)
    fig.text(.02,.014,'All panels: same 5,405 metacells, same 883 retained nodes, exact roots and current display paths. No root-conditioned coordinate offsets. Gray = outside retained trees.',fontsize=8)
    fig.subplots_adjust(left=.015,right=.99,top=.94,bottom=.075,wspace=.12,hspace=.28)
    for ext in ['png','pdf']:fig.savefig(OUT/f'UMAP_layout_comparison.{ext}',dpi=230)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(OUT/'LAYOUT_AUDIT.csv',index=False)
    (OUT/'PROVENANCE.json').write_text(json.dumps({'same_nodes':5405,'tree_nodes':883,'roots':ANCHORS,'tree_modified':False,'legacy_selection_uses_old_tree':True,'new_fits_use_tree_or_root_labels':False,'dimensions_are_coordinates_not_moved_edges':True},indent=2))

if __name__=='__main__':main()
