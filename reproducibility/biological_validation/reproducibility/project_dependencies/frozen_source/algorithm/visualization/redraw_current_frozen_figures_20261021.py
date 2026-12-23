"""Rebuild breast figures solely from the current P6 frozen result."""
from pathlib import Path
import json, hashlib, shutil, sys, os
_cache=Path(__file__).resolve().parents[2]/'tmp/current_frozen_numba_cache'
_cache.mkdir(parents=True,exist_ok=True)
os.environ['NUMBA_CACHE_DIR']=str(_cache)
import numpy as np
import pandas as pd
import anndata as ad
import scipy.sparse as sp
from scipy.spatial import cKDTree
import networkx as nx
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch
from sklearn.decomposition import PCA
# This task uses classical UMAP only; skip the unrelated TensorFlow extension.
sys.modules['tensorflow']=None
import umap

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/Current_frozen_figures_corrected_20261021'
BUILD=OUT/'_build'; PAN=OUT/'panels'; SRC=OUT/'source_data'
P6=ROOT/'outputs/NicheForest_paper_frozen_candidate/P6_frozen_breast'
P8=ROOT/'outputs/NicheForest_paper_frozen_candidate/P8_breast_biological_validation'
sys.path.insert(0,str(Path(__file__).parent))
import assemble_figure2_current_results_same_style_v2 as legacy
from preview_figure1_A_clusters_breast import show_cluster_map, draw_composition, ROOT_CLUSTERS
from make_v7_4_6_current_clusters_legacy_three_panel import (
    get_cluster_colors, COMPARTMENT_ORDER, COMPARTMENT_LABELS)
COL={'R0':'#c9465c','R1':'#357db0','R2':'#28916e'}
LABEL={'R0':'R0: C13','R1':'R1: C00','R2':'R2: C21'}
ANCHORS={'R0':1011,'R1':241,'R2':2015}
INK='#202b36'; MUTED='#657581'
CELL_COL={'T_cell':'#5485b8','NK_cell':'#2e9c95','B_cell':'#986ab4','Myeloid':'#da9953',
 'Tumor_Epithelial':'#cd697c','Epithelial':'#cd697c','Fibroblast':'#9aaa58',
 'Endothelial':'#6eabbc','Pericyte_SMC':'#a68b71','Other':'#bcc5cb',
 'Stem_Progenitor':'#bcc5cb','Immune_Other':'#b486a7','Neutrophil':'#d9ad78'}
CELL_LABEL={'T_cell':'T-cell annotation','NK_cell':'NK-cell annotation','B_cell':'B-cell annotation',
 'Myeloid':'Myeloid annotation','Tumor_Epithelial':'Tumor / epithelial','Epithelial':'Epithelial',
 'Other':'Other / unresolved','Fibroblast':'Fibroblast','Endothelial':'Endothelial',
 'Pericyte_SMC':'Perivascular / SMC','Immune_Other':'Other immune'}

def setup():
    for p in [OUT,BUILD,PAN,SRC]:p.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],
      'font.size':8,'axes.titlesize':9,'pdf.fonttype':42,'svg.fonttype':'none',
      'axes.spines.right':False,'axes.spines.top':False,'savefig.facecolor':'white'})

def load():
    a=ad.read_h5ad(ROOT/'outputs/tme_v7_4_3_3_anchor_bridge_all7/xenium_breast/metacell_adata.h5ad')
    raw=ad.read_h5ad(P6/'relation_input/event/synthetic.h5ad',backed='r')
    nodes=pd.read_csv(P6/'phase_a/T0_STATE_NODE_ASSIGNMENTS.csv')
    edges=pd.read_csv(P6/'phase_d/M6_TFINAL_PRUNED.csv')
    before=pd.read_csv(P6/'phase_a/T0_FINE_TRAJECTORY_EDGES.csv')
    keys=lambda e:set(map(tuple,e[['root_id','source','target']].astype(str).to_numpy()))
    assert keys(edges)==keys(before) and len(edges)==974 and nodes.unit_id.nunique()==883
    roots=nodes[nodes.is_root.astype(str).str.lower().eq('true')].set_index('root_id').node_id.astype(int).to_dict()
    assert roots==ANCHORS,roots
    assert np.array_equal(a.obs_names.to_numpy(),np.array([f'MC{i:04d}' for i in range(len(a))]))
    embed=SRC/'expression_only_umap.csv'
    if embed.exists():xy=pd.read_csv(embed)[['umap_1','umap_2']].to_numpy()
    else:
        x=a.X.toarray() if sp.issparse(a.X) else np.asarray(a.X)
        x=x.astype(float);x=np.log1p(x/np.maximum(x.sum(1,keepdims=True),1)*1e4)
        x=(x-x.mean(0))/np.maximum(x.std(0),.1)
        pcs=PCA(n_components=30,random_state=42).fit_transform(np.clip(x,-10,10))
        xy=umap.UMAP(n_neighbors=25,min_dist=.35,random_state=42,n_jobs=1).fit_transform(pcs)
        pd.DataFrame({'node_id':np.arange(len(a)),'unit_id':a.obs_names,'umap_1':xy[:,0],'umap_2':xy[:,1]}).to_csv(embed,index=False)
    mapping=pd.read_csv(ROOT/'NicheForest_v7_4_6_all7_reproduction_bundle/data/xenium_breast/cell_to_metacell.csv')
    mapping['key']=mapping.cell_name.astype(str).str.replace('CELL_','',regex=False)
    lookup=mapping.set_index('key').metacell_index
    rawkeys=pd.Index(raw.obs_names.astype(str).str.replace('CELL_','',regex=False))
    cellnodes=lookup.reindex(rawkeys).to_numpy()
    assert len(cellnodes)==167780 and np.isfinite(cellnodes).all()
    cellnodes=cellnodes.astype(int)
    rawxy=np.asarray(raw.obsm['spatial']);labels=raw.obs.cell_type_coarse.astype(str).to_numpy()
    cluster=pd.read_csv(ROOT/'NicheForest_v7_4_6_all7_reproduction_bundle/data/xenium_breast/cell_cluster_mapping.csv')
    cluster['cell']=cluster.cell.astype(str)
    clusters=cluster.set_index('cell').cluster.reindex(rawkeys).to_numpy()
    assert not pd.isna(clusters).any()
    formal_compartments=mapping.set_index('key').cell_inferred_compartment.reindex(rawkeys).fillna('unknown').astype(str).to_numpy()
    assert len(formal_compartments)==len(clusters)
    soft=pd.read_csv(P6/'phase_a/P6_FROZEN_SOFT_MEMBERSHIP.csv').set_index('unit_id').reindex(a.obs_names).fillna(0)
    data=dict(adata=a,p6=P6,nodes=nodes,final_nodes=nodes,t0=before,tfinal=edges,
      state_edges=pd.read_csv(P6/'phase_a/T0_STATE_BACKBONE_EDGES.csv'),umap=xy,
      spatial=np.asarray(a.obsm['spatial']),raw_spatial=rawxy,raw_nodes=cellnodes,
      raw_labels=labels,clusters=clusters,formal_compartments=formal_compartments,
      soft=soft,audit=pd.read_csv(P6/'P6_RELATION_ABSTENTION_AUDIT.csv'))
    data['display_skeleton'],skprov=legacy.representative_skeleton(data)
    data['display_tree'],prov=legacy.medium_density_tree(data)
    skprov.to_csv(SRC/'state_supported_path_provenance.csv',index=False)
    prov.to_csv(SRC/'medium_density_path_provenance.csv',index=False)
    data['candidate']=legacy.load_candidate(P6/'phase_a/C1_MULTIRESOLUTION_CANDIDATE_EDGES.csv',
      {r:set(t.node_id.astype(int)) for r,t in nodes.groupby('root_id')})
    for k in ['nodes','tfinal','display_tree','display_skeleton','state_edges','audit']:
        data[k].to_csv(SRC/f'P6_{k}.csv',index=False)
    # Distal anchors retain each frozen branch, without changing the tree.
    selected=[];tiprows=[]
    for r,part in nodes.groupby('root_id'):
        ee=edges[edges.root_id.eq(r)];g=nx.Graph();g.add_edges_from(ee[['source','target']].to_numpy(int))
        wanted=set(map(tuple,data['display_skeleton'].query('root_id==@r')[['source','target']].to_numpy(int)))
        chosen=set(tuple(sorted(e)) for e in wanted)
        for b,p in part.groupby('branch_id'):
            tip=int(p.sort_values(['pseudotime','node_id']).iloc[-1].node_id)
            path=nx.shortest_path(g,roots[r],tip)
            chosen.update(tuple(sorted(e)) for e in zip(path[:-1],path[1:]))
            tiprows.append(dict(root_id=r,branch_id=b,tip=tip,tau=float(p.pseudotime.max())))
        keep=[tuple(sorted((int(e.source),int(e.target)))) in chosen for e in ee.itertuples()]
        selected.append(ee.loc[keep])
    data['local_edges']=pd.concat(selected);data['tips']=pd.DataFrame(tiprows)
    data['local_edges'].to_csv(SRC/'local_display_edges.csv',index=False)
    pd.DataFrame([dict(root_id=r,unit_id=f'MC{n:04d}',node_id=n,
      spatial_x=data['spatial'][n,0],spatial_y=data['spatial'][n,1],
      umap_1=xy[n,0],umap_2=xy[n,1]) for r,n in roots.items()]).to_csv(SRC/'LOCKED_ROOT_COORDINATES.csv',index=False)
    data['raw_umap']=xy[cellnodes]
    # Jitter for raw-cell display only; all cell identities and metacell centers remain fixed.
    rng=np.random.default_rng(42);sc=np.ptp(xy,axis=0)*.003
    data['raw_umap']=data['raw_umap']+rng.normal(size=(len(cellnodes),2))*sc
    return data

def clean(ax,space='spatial',points=None):
    ax.set_xticks([]);ax.set_yticks([])
    for s in ax.spines.values():s.set_visible(False)
    ax.set_aspect('equal',adjustable='box')
    if points is not None and len(points):
        lo=np.min(points,axis=0);hi=np.max(points,axis=0);pad=np.maximum((hi-lo)*.06,1e-3)
        ax.set_xlim(lo[0]-pad[0],hi[0]+pad[0]);ax.set_ylim(lo[1]-pad[1],hi[1]+pad[1])
    # Keep the approved original tissue orientation in every spatial panel.

def roots_on(ax,d,space,r=None):
    for rr,n in ANCHORS.items():
        if r and rr!=r:continue
        p=d[space][n];ax.scatter(*p,s=115,marker='*',c=COL[rr],edgecolor='white',lw=.9,zorder=12)

def draw_edges(ax,d,space,frame,color=None,lw=.8,alpha=.8,arrows=False):
    for r,part in frame.groupby('root_id'):
        color0=color or COL[r];coords=d[space]
        seg=coords[part[['source','target']].to_numpy(int)]
        if color=='#202b36':
            ax.add_collection(LineCollection(seg,colors='white',linewidths=lw+1.9,alpha=.9,zorder=4))
        ax.add_collection(LineCollection(seg,colors=color0,linewidths=lw,alpha=alpha,zorder=5))
        if arrows:
            tau=d['nodes'].query('root_id==@r').set_index('node_id').pseudotime.to_dict()
            g=nx.Graph();g.add_edges_from(d['tfinal'].query('root_id==@r')[['source','target']].to_numpy(int))
            depth=nx.single_source_shortest_path_length(g,ANCHORS[r])
            for row in part.itertuples():
                u,v=int(row.source),int(row.target)
                if (tau.get(u,0),depth[u])>(tau.get(v,0),depth[v]):u,v=v,u
                p,q=coords[u],coords[v];vec=q-p
                if np.linalg.norm(vec)<np.linalg.norm(np.ptp(coords,axis=0))*.002:continue
                ax.add_patch(FancyArrowPatch(p+vec*.43,p+vec*.66,arrowstyle='-|>',
                  mutation_scale=7.5,lw=lw*.75,color=color0,shrinkA=0,shrinkB=0,zorder=6))

def overview(ax,d,space,pseudotime=False,edges=True):
    co=d['raw_spatial'] if space=='spatial' else d['umap']
    ax.scatter(co[:,0],co[:,1],s=.32 if space=='spatial' else 1.0,c='#dce2e6',alpha=.42,lw=0,rasterized=True)
    for r,part in d['nodes'].groupby('root_id'):
        if space=='spatial':
            p=part.sort_values(['membership','node_id']).drop_duplicates('node_id').set_index('node_id')
            keep=np.isin(d['raw_nodes'],p.index);xy=d['raw_spatial'][keep]
            vals=p.pseudotime.reindex(d['raw_nodes'][keep]).to_numpy();size=.65
        else:xy=d['umap'][part.node_id.to_numpy(int)];vals=part.pseudotime.to_numpy();size=3.2
        cmap=LinearSegmentedColormap.from_list(r,[COL[r],'#edf1f5'])
        ax.scatter(xy[:,0],xy[:,1],s=size,c=vals if pseudotime else COL[r],cmap=cmap if pseudotime else None,
          vmin=0 if pseudotime else None,vmax=1 if pseudotime else None,alpha=.85,lw=0,rasterized=True,zorder=2)
    if edges:draw_edges(ax,d,space,d['local_edges'],lw=1.0,alpha=.9,arrows=True)
    roots_on(ax,d,space);clean(ax,space,co)

def nearby_mask(d,r,space):
    nd=d['nodes'].query('root_id==@r').node_id.to_numpy(int)
    fr=d['local_edges'].query('root_id==@r');xy=d[space]
    co=d['raw_spatial'] if space=='spatial' else d['raw_umap']
    support=[]
    rad=130. if space=='spatial' else np.linalg.norm(np.ptp(xy,axis=0))*.035
    for e in fr.itertuples():
        p,q=xy[int(e.source)],xy[int(e.target)]
        count=max(2,int(np.linalg.norm(q-p)/(rad*.5)))
        support.extend(np.linspace(p,q,count))
    dist=cKDTree(np.array(support)).query(co)[0]
    # Context is centered on actual retained nodes, rather than filling long
    # cross-tissue segments with artificial-looking strips of background cells.
    if space=='spatial':
        centers=np.unique(fr[['source','target']].to_numpy(int))
        near_nodes=cKDTree(xy[centers]).query(co)[0]<=210
        return near_nodes & (dist<=rad*1.6)
    return np.isin(d['raw_nodes'],nd)&(dist<=rad)

def local(ax,d,r,space):
    keep=nearby_mask(d,r,space);co=(d['raw_spatial'] if space=='spatial' else d['raw_umap'])[keep]
    labels=d['raw_labels'][keep].copy()
    labels[labels=='Epithelial']='Tumor_Epithelial'
    labels[np.isin(labels,['Stem_Progenitor','Other','Adipocyte'])]='Other'
    counts=pd.Series(labels).value_counts();major=[k for k in counts.index if k in CELL_COL and counts[k]>=max(12,len(labels)*.02)]
    labels[~np.isin(labels,major)]='Other'
    for label in sorted(set(labels),key=lambda x:x!='Other'):
        p=co[labels==label];ax.scatter(p[:,0],p[:,1],s=.8 if space=='spatial' else 1.35,c=CELL_COL.get(label,'#bcc5cb'),alpha=.62,
          lw=0,rasterized=True,zorder=1 if label=='Other' else 2)
    frame=d['local_edges'].query('root_id==@r');draw_edges(ax,d,space,frame,color=INK,lw=1.15,alpha=.98,arrows=True)
    roots_on(ax,d,space,r)
    tips=d['tips'].query('root_id==@r')
    for t in tips.itertuples():
        p=d[space][t.tip];ax.scatter(*p,s=26,facecolor='white',edgecolor=INK,lw=1.1,zorder=10)
        ax.annotate(t.branch_id.replace('_','-'),p,xytext=(4,5),textcoords='offset points',fontsize=6,color=INK,zorder=13,
           bbox=dict(facecolor='white',alpha=.8,edgecolor='none',pad=.4))
    ids=np.unique(frame[['source','target']].to_numpy(int));clean(ax,space,np.vstack([co,d[space][ids]]))
    handles=[Line2D([],[],ls='',marker='o',ms=4,color=CELL_COL.get(label,'#bcc5cb'),label=CELL_LABEL.get(label,label))
       for label in sorted(set(labels),key=lambda x:x=='Other')]
    y0,y1=sorted(ax.get_ylim());extra=(y1-y0)*.23
    ax.set_ylim((y1,y0-extra) if space=='spatial' else (y0,y1+extra))
    leg=ax.legend(handles=handles,loc='upper right',fontsize=5.7,frameon=True,facecolor='white',framealpha=1,
      edgecolor='#e4e8eb',title='Nearby cell annotations',title_fontsize=6.2,handletextpad=.25,borderpad=.4)
    leg.set_zorder(30)
    root_nodes=set(d['nodes'].query('root_id==@r').node_id.astype(int))
    pd.DataFrame({'cell_node_id':d['raw_nodes'][keep],'annotation':labels,
      'belongs_to_root_tree':np.isin(d['raw_nodes'][keep],list(root_nodes))}).to_csv(SRC/f'{r}_{space}_background.csv',index=False)

def panel(name,fn,size=(5.0,3.7)):
    fig,ax=plt.subplots(figsize=size,facecolor='white');fig.subplots_adjust(left=.015,right=.985,bottom=.025,top=.98)
    fn(ax)
    for ext in ['png','pdf','svg']:fig.savefig(PAN/f'{name}.{ext}',dpi=300)
    plt.close(fig);return str(PAN/f'{name}.png')

def plate(n):return dict(width=1600,height=2210,elements=[],assets={},figure=n)
def text(m,name,t,x,y,w,h=36,size=22,bold=False,color=INK):
    m['elements'].append(dict(kind='text',name=name,text=t,x=x,y=y,w=w,h=h,size=size,bold=bold,color=color))
def add(m,key,path,title,x,y,w,h):
    m['assets'][key]=dict(path=path)
    m['elements'].append(dict(kind='image',name=key,key=key,x=x,y=y+40,w=w,h=h-40))
    text(m,key+' title',title,x,y,w,36,18,True)
def section(m,letter,title,y):
    text(m,letter,letter,32,y,35,45,28,True);text(m,letter+' heading',title,76,y,1485,48,25,True)

def cluster_colors(d):
    names=sorted(set(d['clusters']),key=lambda c:int(c[1:]));colors=get_cluster_colors(len(names))
    return names,{n:colors[i] for i,n in enumerate(names)}

def make1(d):
    m=plate(1);names,pal=cluster_colors(d)
    def ca(ax,space):
        co=d['raw_spatial'] if space=='spatial' else d['raw_umap']
        top=pd.Series(d['clusters']).value_counts().head(10).index.tolist()
        chosen=sorted(set(top)|ROOT_CLUSTERS,key=lambda c:int(c[1:]))
        indices=pd.Series(d['clusters']).map({n:i for i,n in enumerate(names)}).to_numpy(int)
        show_cluster_map(ax,co,indices,names,[pal[n] for n in names],chosen,spatial=space=='spatial')
    formal=pd.Series(d['formal_compartments']).map(lambda v:COMPARTMENT_LABELS.get(v,'Unknown'))
    counts=pd.crosstab(formal,pd.Series(d['clusters'])).reindex(index=COMPARTMENT_ORDER,columns=names,fill_value=0)
    composition=counts.div(counts.sum(axis=0),axis=1)
    summary=pd.DataFrame({'cluster':names,'n_cells':counts.sum(axis=0).to_numpy(int),
        'dominant_formal_compartment':composition.idxmax(axis=0).to_numpy(),
        'purity':composition.max(axis=0).to_numpy(float)}).set_index('cluster')
    approved=pd.read_csv(ROOT/'outputs/figure1_A_cluster_redesign_xenium_breast/composition_ordered.csv',index_col=0)
    assert np.allclose(composition.reindex(index=approved.index,columns=approved.columns).to_numpy(),approved.to_numpy(),atol=1e-10)
    ordered=sorted(names,key=lambda c:(COMPARTMENT_ORDER.index(summary.loc[c,'dominant_formal_compartment']),-summary.loc[c,'purity'],int(c[1:])))
    composition[ordered].to_csv(SRC/'Fig1_A3_formal_compartment_composition.csv')
    summary.loc[ordered].to_csv(SRC/'Fig1_A3_formal_compartment_summary.csv')
    def composition_panel():
        fig=plt.figure(figsize=(5.3,3.7),facecolor='white')
        draw_composition(fig,(.255,.11,.615,.82),composition,summary,names,[pal[n] for n in names])
        heat=fig.axes[1]
        short={'Perivascular / smooth muscle':'Perivascular / SMC',
               'Endothelial / vascular':'Endothelial / vascular',
               'Stromal / fibroblast':'Stromal / fibroblast'}
        heat.set_yticklabels([short.get(c,c) for c in COMPARTMENT_ORDER],fontsize=6.4)
        heat.tick_params(axis='y',pad=2)
        heat.tick_params(axis='x',labelsize=4.8)
        for ext in ['png','pdf','svg']:fig.savefig(PAN/f'Fig1_A3.{ext}',dpi=300)
        plt.close(fig)
        return str(PAN/'Fig1_A3.png')
    section(m,'A','Graph-constrained metacell states',22)
    for i,(fn,title) in enumerate([(lambda ax:ca(ax,'spatial'),'Spatial distribution'),(lambda ax:ca(ax,'umap'),'Expression-space UMAP')]):
        key=f'A{i+1}';p=panel('Fig1_'+key,fn);add(m,key,p,f'({i+1})  {title}',42+i*518,82,494,370)
    add(m,'A3',composition_panel(),'(3)  Cell-type composition by cluster',1078,82,494,370)
    section(m,'B','Root-conditioned trajectory reconstruction',478)
    for i,space in enumerate(['spatial','umap']):
        def overview_panel(ax,s=space):
            overview(ax,d,s,True)
            if s=='umap':
                pts=d['umap'][d['nodes'].node_id.unique().astype(int)]
                lo=pts.min(axis=0);hi=pts.max(axis=0);pad=np.maximum((hi-lo)*.1,.1)
                ax.set_xlim(lo[0]-pad[0],hi[0]+pad[0]);ax.set_ylim(lo[1]-pad[1],hi[1]+pad[1])
        key=f'B{i+1}';p=panel('Fig1_'+key,overview_panel,size=(6.8,4.5))
        add(m,key,p,f'({i+1})  '+('Original tissue section' if space=='spatial' else 'Expression-space UMAP'),42+i*778,536,738,510)
    text(m,'B legend','R0: C13   /   R1: C00   /   R2: C21     Dark to light: increasing root-conditioned pseudotime',45,1043,1500,30,16)
    for row,space,letter,y in [(0,'spatial','C',1098),(1,'umap','D',1645)]:
        section(m,letter,'Root-specific trajectories in '+('tissue space' if space=='spatial' else 'expression space'),y)
        for i,r in enumerate(ANCHORS):
            key=f'{letter}{i+1}';p=panel('Fig1_'+key,lambda ax,r=r,s=space:local(ax,d,r,s),size=(5.1,4.2))
            add(m,key,p,f'({i+1})  {LABEL[r]}',42+i*518,y+55,494,465)
    text(m,'footnote','Stars: fixed P6 roots. Circles: selected branch endpoints. Black arrows: increasing pseudotime; ties use rooted-tree order.',42,2180,1510,24,13)
    return m

def make2(d):
    m=plate(2);soft=d['soft'][list(ANCHORS)].to_numpy(float);covered=soft.max(1)>0
    probs=soft/np.maximum(soft.sum(1,keepdims=True),1e-12);entropy=-(probs*np.log(np.clip(probs,1e-12,1))).sum(1)/np.log(3)
    def background(ax,space):
        co=d['raw_spatial'] if space=='spatial' else d['umap'];ax.scatter(co[:,0],co[:,1],c='#dfe5e9',s=.3 if space=='spatial' else 1,alpha=.5,lw=0,rasterized=True)
        clean(ax,space,co)
    def candidate(ax,r=None,space='umap'):
        background(ax,space)
        for rr in ANCHORS:
            if r and rr!=r:continue
            fr=d['candidate'][rr].copy();fr['root_id']=rr
            draw_edges(ax,d,space,fr,lw=.4,alpha=.21)
        roots_on(ax,d,space,r)
    def b(ax,kind):
        background(ax,'umap');xy=d['umap'][covered]
        if kind==0:
            cc=np.array([COL[r] for r in ANCHORS])[soft.argmax(1)[covered]]
            ax.scatter(xy[:,0],xy[:,1],c=cc,s=7,lw=0,alpha=.8,rasterized=True)
            ax.legend(handles=[Line2D([],[],ls='',marker='o',ms=4,color=COL[r],label=LABEL[r]) for r in ANCHORS],loc='upper right',fontsize=6,frameon=False)
        elif kind==1:
            shared=(soft>=.2).sum(1)>=2;cc=np.where(shared[covered],'#a078ba','#80a7bd')
            ax.scatter(xy[:,0],xy[:,1],c=cc,s=7,lw=0,alpha=.8,rasterized=True)
            ax.legend(handles=[Line2D([],[],ls='',marker='o',ms=4,color=c,label=l) for c,l in [('#80a7bd','One root >= 0.20'),('#a078ba','Multiple roots >= 0.20')]],loc='upper right',fontsize=6,frameon=False)
        else:
            sc=ax.scatter(xy[:,0],xy[:,1],c=entropy[covered],cmap='YlOrBr',vmin=0,vmax=1,s=7,lw=0,rasterized=True)
            plt.colorbar(sc,ax=ax,fraction=.03,pad=.02,label='Normalized entropy')
    sections=[('A','Root-specific candidate trajectories',18),('B','Soft root assignment',390),('C','Primary trajectory and pseudotime',772),('D','Cross-tree promotion and inhibition candidates',1150),('E','Candidate and retained representative trajectories',1830)]
    for l,t,y in sections:section(m,l,t,y)
    for i,r in enumerate(ANCHORS):add(m,f'A{i+1}',panel(f'Fig2_A{i+1}',lambda ax,r=r:candidate(ax,r)),f'({i+1})  {LABEL[r]}',42+i*518,78,494,292)
    for i,title in enumerate(['Primary root assignment','Root-specific / shared support','Membership entropy']):
        add(m,f'B{i+1}',panel(f'Fig2_B{i+1}',lambda ax,i=i:b(ax,i)),f'({i+1})  {title}',42+i*518,446,494,290)
    for i,(s,p) in enumerate([('umap',False),('spatial',False),('umap',True),('spatial',True)]):
        add(m,f'C{i+1}',panel(f'Fig2_C{i+1}',lambda ax,s=s,p=p:overview(ax,d,s,p,not p)),f'({i+1})  '+('UMAP' if s=='umap' else 'Tissue')+(' pseudotime' if p else ' retained graph'),42+i*389,828,365,280)
    windows=pd.read_csv(ROOT/'outputs/NicheForest_current_frozen_complete_package_20260812/source_data/breast_candidate_relations/BREAST_CANDIDATE_RELATION_EVENT_WINDOWS.csv')
    events=[]
    for i,row in enumerate(d['audit'].itertuples(),1):
        w=windows[(windows.source_root.eq(row.source_root))&(windows.receiver_root.eq(row.receiver_root))].iloc[0]
        ids=np.array([int(v[2:]) for v in w.localized_support_unit_ids.split(';') if v.startswith('MC')])
        center=np.median(d['spatial'][ids],axis=0);medoid=ids[np.argmin(np.linalg.norm(d['spatial'][ids]-center,axis=1))]
        events.append(dict(number=i,source=row.source_root,receiver=row.receiver_root,kind=row.event_type,ids=ids,center=d['spatial'][medoid]))
    def eventmap(ax,event=None):
        overview(ax,d,'spatial',False,True)
        ee=events if event is None else [event]
        for e in ee:
            color='#279c8c' if e['kind']=='promotion' else '#cb5a70';p=e['center']
            a=d['spatial'][ANCHORS[e['source']]]
            ax.plot([a[0],p[0]],[a[1],p[1]],ls=(0,(4,3)),lw=.9,c=color,alpha=.7,zorder=6)
            ax.scatter(*p,s=70,facecolor='white',edgecolor=color,lw=1.5,zorder=8)
            ax.annotate(f'E{e["number"]}',p,xytext=(7,7),textcoords='offset points',fontsize=8,color=color,fontweight='bold',zorder=9,bbox=dict(facecolor='white',edgecolor='none',alpha=.9,pad=.7))
        if event:
            p=event['center'];radius=1100
            ax.set_xlim(p[0]-radius,p[0]+radius);ax.set_ylim(p[1]+radius,p[1]-radius)
            xy=d['spatial'][event['ids']];ax.scatter(xy[:,0],xy[:,1],s=11,facecolor='none',edgecolor='#279c8c' if event['kind']=='promotion' else '#cb5a70',lw=.6,zorder=7)
        else:
            ax.legend(handles=[Line2D([],[],ls='--',c=c,label=l) for c,l in [('#279c8c','Promotion-like candidate'),('#cb5a70','Inhibition-like candidate')]],loc='lower right',fontsize=6,frameon=True,facecolor='white',title='Tested, not called',title_fontsize=6)
    add(m,'D1',panel('Fig2_D1',lambda ax:eventmap(ax),size=(7,4.5)),'(1)  Candidate events in tissue',42,1208,900,530)
    for i,e in enumerate(events[:2]):
        add(m,f'D{i+2}',panel(f'Fig2_D{i+2}',lambda ax,e=e:eventmap(ax,e),size=(4.7,2.7)),f'({i+2})  E{e["number"]}: {e["kind"]}-like ({e["source"]} to {e["receiver"]})',980,1208+i*282,578,265)
    text(m,'D qualification','Six tested candidates, zero formal calls. Dashed links locate hypotheses, not established biological interactions.',42,1774,1510,30,15)
    for i,(space,kind) in enumerate([('umap','candidate'),('umap','retained'),('spatial','candidate'),('spatial','retained')]):
        fn=(lambda ax,s=space:candidate(ax,space=s)) if kind=='candidate' else (lambda ax,s=space:overview(ax,d,s,False,True))
        add(m,f'E{i+1}',panel(f'Fig2_E{i+1}',fn),f'({i+1})  '+('UMAP' if space=='umap' else 'Tissue')+' '+kind,42+i*389,1886,365,286)
    text(m,'footnote','P6 frozen result: Tfinal = T0. All panels use identical roots, coordinates and retained topology.',42,2182,1510,24,13)
    return m

def assemble(m,stem):
    fig=plt.figure(figsize=(16,22.1),facecolor='white')
    for e in m['elements']:
        if e['kind']=='image':
            ax=fig.add_axes([e['x']/1600,1-(e['y']+e['h'])/2210,e['w']/1600,e['h']/2210]);ax.axis('off')
            ax.imshow(plt.imread(m['assets'][e['key']]['path']),interpolation='lanczos')
        elif e['kind']=='text':
            import textwrap
            wrapped='\n'.join(textwrap.fill(line,width=max(5,int(e['w']/(e['size']*.55))),break_long_words=False) for line in e['text'].split('\n'))
            fig.text(e['x']/1600,1-e['y']/2210,wrapped,ha='left',va='top',fontsize=e['size']*.72,color=e.get('color',INK),fontweight='bold' if e.get('bold') else 'normal')
    for ext in ['png','pdf']:fig.savefig(OUT/f'{stem}.{ext}',dpi=180)
    plt.close(fig)
    (BUILD/f'{stem}.json').write_text(json.dumps(m,ensure_ascii=False,indent=2),encoding='utf-8')

def full_audit(d):
    fig,axes=plt.subplots(1,2,figsize=(12,5),facecolor='white')
    for ax,space,title in zip(axes,['spatial','umap'],['Original tissue coordinates','Expression-only UMAP']):
        overview(ax,d,space,False,False)
        draw_edges(ax,d,space,d['tfinal'],lw=.38,alpha=.56)
        roots_on(ax,d,space)
        ax.set_title(title,loc='left',fontweight='bold')
    fig.text(.04,.025,'Complete frozen Tfinal = T0: all 974 retained edges; fixed roots MC1011 / MC0241 / MC2015.',fontsize=8,color=MUTED)
    fig.subplots_adjust(left=.03,right=.98,top=.93,bottom=.09,wspace=.13)
    for ext in ['png','pdf','svg']:fig.savefig(OUT/f'FigureS_complete_974_edge_audit.{ext}',dpi=260)
    plt.close(fig)

def main():
    setup();d=load();print('P6 data locked and loaded',flush=True)
    m1=make1(d);assemble(m1,'Figure1_current_frozen_corrected');print('Figure 1 completed',flush=True)
    m2=make2(d);assemble(m2,'Figure2_current_frozen_corrected');print('Figure 2 completed',flush=True)
    full_audit(d)
    manifests=[m1,m2]
    for number in [3,4]:
        source=ROOT/f'outputs/Figures_1_4_editable_PPTX/_build/figure{number}_manifest.json'
        m=json.loads(source.read_text(encoding='utf-8'));m['figure']=number
        assemble(m,f'Figure{number}_current_frozen_verified');manifests.append(m)
    sourcepaths=[P6/'phase_a/T0_STATE_NODE_ASSIGNMENTS.csv',P6/'phase_a/T0_FINE_TRAJECTORY_EDGES.csv',P6/'phase_d/M6_TFINAL_PRUNED.csv',P6/'phase_a/P6_FROZEN_SOFT_MEMBERSHIP.csv',P6/'P6_RELATION_ABSTENTION_AUDIT.csv']
    audit=dict(roots=ANCHORS,unique_metacells=883,fine_edges=974,branches=int(d['nodes'].branch_id.nunique()),
      displayed_local_edges=len(d['local_edges']),displayed_overview_edges=len(d['local_edges']),
      graph_unchanged=True,root_selection_rerun=False,old_A0_graphs_used=False,
      embedding='Expression-only PCA30 and audited UMAP selection in source_data/umap_display_selection.json; raw cells inherit centers with fixed display jitter',
      relation_calls=0,Tfinal_equals_T0=True,
      source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sourcepaths})
    (OUT/'RESULT_PROVENANCE.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    (BUILD/'all_figures.json').write_text(json.dumps(manifests,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Completed verified figure bundle',OUT,flush=True)

if __name__=='__main__':main()
