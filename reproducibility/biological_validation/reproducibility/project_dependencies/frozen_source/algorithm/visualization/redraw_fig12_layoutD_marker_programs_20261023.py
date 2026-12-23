"""Display revision only: layout D and root-conditioned marker-program clouds."""
from pathlib import Path
import os,json,hashlib,shutil
os.environ['NUMBA_DISABLE_JIT']='1'
import numpy as np
import pandas as pd
import scipy.sparse as sp
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch
import anndata as ad
import redraw_current_frozen_figures_20261021 as base
import redraw_aligned_figures_20261023 as aligned
import assemble_unified_candidate_20261023 as matched
from redraw_fig1_organic_context_20261023 import distances

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/Fig12_layoutD_marker_programs_20261023'
PROGRAMS={
 'IL7R/CCR7-rich':(('IL7R','CCR7','LTB'),'#4869A8'),
 'CCL5/GZMA-rich':(('CCL5','GZMA','CD69'),'#D5843C'),
 'CD8/NKG7-rich':(('CD8A','NKG7','PRF1'),'#188B9A'),
 'Checkpoint-associated':(('TIGIT','LAG3','HAVCR2','PDCD1'),'#8861B8'),
 'Cycling program':(('MKI67','TOP2A','CENPF'),'#C95777'),
 'CLDN4/CEACAM6-rich':(('CLDN4','CEACAM6','KLF5'),'#BD5263'),
 'Luminal-associated':(('FOXA1','GATA3','MLPH','AGR3'),'#A18D55'),
 'Myeloid-associated':(('LST1','TYROBP','FCER1G','CD68'),'#52916F'),
 'Unresolved':((),'#B7BEC7')}
COMMON=list(PROGRAMS)[:5]
ROOT_PROGRAMS={'R0':COMMON+['CLDN4/CEACAM6-rich','Luminal-associated'],
               'R1':COMMON,'R2':COMMON+['Myeloid-associated']}

def program_calls(d):
    a=d['adata'];x=a.X.toarray() if sp.issparse(a.X) else np.asarray(a.X)
    x=np.log1p(x.astype(float)/np.maximum(x.sum(1,keepdims=True),1)*1e4)
    calls={};coverage=[]
    for r,names in ROOT_PROGRAMS.items():
        ids=np.sort(d['nodes'].loc[d['nodes'].root_id.eq(r),'node_id'].unique().astype(int))
        scores=[]
        for name in names:
            measured=[g for g in PROGRAMS[name][0] if g in a.var_names]
            assert len(measured)>=2
            z=x[np.ix_(ids,a.var_names.get_indexer(measured))]
            med=np.median(z,axis=0);iqr=np.quantile(z,.75,axis=0)-np.quantile(z,.25,axis=0)
            scores.append(np.mean(np.clip((z-med)/(iqr+.1),-3,3),axis=1))
            coverage.append({'root_id':r,'program':name,'measured_markers':';'.join(measured),'n_markers':len(measured)})
        scores=np.column_stack(scores);rank=np.sort(scores,axis=1)
        win=scores.argmax(1);conf=(rank[:,-1]>.25)&((rank[:,-1]-rank[:,-2])>.15)
        lab=np.where(conf,np.asarray(names)[win],'Unresolved')
        arr=np.full(len(a),'Outside tree',dtype=object);arr[ids]=lab;calls[r]=arr
        frame=pd.DataFrame({'root_id':r,'node_id':ids,'marker_program':lab,'top_score':rank[:,-1],'margin':rank[:,-1]-rank[:,-2]})
        for j,name in enumerate(names):frame[name]=scores[:,j]
        frame.to_csv(base.SRC/f'{r}_marker_program_calls.csv',index=False)
    pd.DataFrame(coverage).to_csv(base.SRC/'MARKER_COVERAGE.csv',index=False)
    return calls

def legend(ax,used):
    handles=[Line2D([],[],ls='',marker='o',ms=3.4,color=PROGRAMS[n][1],label=n) for n in PROGRAMS if n in used]
    ax.legend(handles=handles,title='Root-conditioned marker program',loc='upper right',fontsize=5.6,title_fontsize=5.8,
              frameon=True,facecolor='white',framealpha=.98,edgecolor='#e4e8eb',borderpad=.4,labelspacing=.30,handletextpad=.3).set_zorder(30)

def cloud(ax,d,calls,segments,name):
    raw=d['raw_spatial'];nraw=len(raw)
    # Every colored cell must belong to that root's actual retained/input set.
    nearest=np.full(nraw,np.inf);owner=np.full(nraw,'',dtype=object)
    allnear=np.full(nraw,np.inf)
    for r,seg in segments.items():
        seg=np.asarray(seg).reshape(-1,2,2)
        if not len(seg):
            p=d['spatial'][base.ANCHORS[r]];seg=np.asarray([[p,p]])
        dd=distances(raw,seg);allnear=np.minimum(allnear,dd)
        eligible=(calls[r][d['raw_nodes']]!='Outside tree')&(dd<=310)
        take=eligible&(dd<nearest)
        owner[take]=r;nearest[take]=dd[take]
    # A faint spatial corridor gives context without coloring unrelated tissue.
    gray=(allnear<220)&(owner=='')
    ax.scatter(*raw[gray].T,s=.45,c='#D9DEE3',alpha=.16,lw=0,rasterized=True,zorder=1)
    out=[];used=set()
    for r in segments:
        mask=owner==r;labs=calls[r][d['raw_nodes']]
        for lab in PROGRAMS:
            show=mask&(labs==lab)
            if not show.any():continue
            used.add(lab)
            ax.scatter(*raw[show].T,s=2.2 if lab!='Unresolved' else 1.0,c=PROGRAMS[lab][1],
                       alpha=.82 if lab!='Unresolved' else .30,lw=0,rasterized=True,zorder=3 if lab!='Unresolved' else 2)
        rows=np.flatnonzero(mask)
        out.extend({'cell_name':d['cell_names'][j],'root_id':r,'metacell_node':int(d['raw_nodes'][j]),
                    'marker_program':labs[j],'path_distance_um':nearest[j]} for j in rows)
    pd.DataFrame(out).to_csv(base.SRC/f'{name}_colored_cells.csv',index=False)
    # Keep coordinates and branch extent; do not draw disks or relocate cells.
    segpoints=np.vstack([np.asarray(s).reshape(-1,2) for s in segments.values() if len(s)])
    points=np.vstack([raw[(owner!='')|gray],segpoints,d['spatial'][[base.ANCHORS[r] for r in segments]]])
    base.clean(ax,'spatial',points)
    lo,hi=sorted(ax.get_ylim());ax.set_ylim(lo,hi+(hi-lo)*.24)
    legend(ax,used)
    return len(out)

def main():
    base.OUT=OUT;base.BUILD=OUT/'_build';base.PAN=OUT/'panels';base.SRC=OUT/'source_data';base.setup()
    coords=ROOT/'outputs/UMAP_actual_layout_comparison_20261023/panel_D_coordinates.csv'
    shutil.copy2(coords,base.SRC/'expression_only_umap.csv')
    source_hash=hashlib.sha256((base.P6/'phase_d/M6_TFINAL_PRUNED.csv').read_bytes()).hexdigest()
    d=base.load()
    cells=pd.read_csv(matched.BIO/'RAW_CELLS_WITH_PUBLISHED_ANNOTATIONS.csv',dtype={'cell_name':str})
    raw=ad.read_h5ad(base.P6/'relation_input/event/synthetic.h5ad',backed='r')
    names=pd.Index(raw.obs_names.astype(str).str.replace('CELL_','',regex=False))
    lookup=cells.set_index('cell_name').reindex(names)
    assert lookup.published_cell_type.notna().all()
    assert np.allclose(lookup[['spatial_x','spatial_y']].to_numpy(),d['raw_spatial'])
    d['cell_names']=names.to_numpy()
    audit=pd.read_csv(matched.BIO/'FINE_EDGE_STATE_CONSTRAINT_AUDIT.csv')
    d['fallback']={(r.root_id,min(int(r.source),int(r.target)),max(int(r.source),int(r.target))) for r in audit[audit.connector_only.astype(bool)].itertuples()}
    calls=program_calls(d)
    base.draw_edges=aligned.draw_edges
    base.panel=aligned.panel
    def local(ax,data,r,space):
        if space!='spatial':return
        frame=data['local_edges'].loc[data['local_edges'].root_id.eq(r)]
        count=cloud(ax,data,calls,{r:data['spatial'][frame[['source','target']].to_numpy(int)]},r)
        aligned.draw_edges(ax,data,'spatial',frame,color=base.INK,lw=1.2,alpha=.98,arrows=True)
        ax.scatter(*data['spatial'][base.ANCHORS[r]],s=95,marker='*',c=base.INK,edgecolor='white',lw=.7,zorder=12)
        for row in data['tips'].loc[data['tips'].root_id.eq(r)].itertuples():
            ax.scatter(*data['spatial'][row.tip],s=22,facecolor='white',edgecolor=base.INK,lw=.9,zorder=12)
        print(r,'colored related cells',count,flush=True)
    base.local=local
    m1=base.make1(d)
    # Replace the three expression-space D placeholders by the native methods.
    for i,method in enumerate(matched.METHODS):
        def external(ax,method=method):
            seg={r:d['spatial'][matched.get_result(r,method)[0][['source','target']].to_numpy(int)] for r in base.ANCHORS}
            count=cloud(ax,d,calls,seg,method)
            for r,s in seg.items():
                ax.add_collection(LineCollection(s,colors='white',linewidths=2.8,zorder=4))
                ax.add_collection(LineCollection(s,colors=base.INK,linewidths=1.15,zorder=5))
                for p,q in s:
                    ax.add_patch(FancyArrowPatch(p+.43*(q-p),p+.66*(q-p),arrowstyle='-|>',mutation_scale=6.8,lw=.9,color=base.INK,zorder=6))
                p=d['spatial'][base.ANCHORS[r]]
                ax.scatter(*p,s=82,marker='*',c=base.COL[r],edgecolor='white',lw=.65,zorder=12)
                ax.annotate(r,p,xytext=(5,5),textcoords='offset points',fontsize=6,color=base.COL[r],weight='bold',zorder=13)
            print(method,'colored related cells',count,flush=True)
        m1['assets'][f'D{i+1}']['path']=base.panel(f'Fig1_D{i+1}_marker',external,size=(5.1,4.2))
        for e in m1['elements']:
            if e['name']==f'D{i+1} title':e['text']=f'({i+1})  {matched.TITLES[method]}'
    for e in m1['elements']:
        if e['name']=='D heading':e['text']='Matched trajectory methods in tissue space'
        if e['name']=='footnote':e['text']='C/D colors: exploratory root-conditioned marker programs, not cell-type calls. Gray: outside-tree context. Orange dashed: connectivity only. D arrows: native path order.'
    base.assemble(m1,'Figure1_layoutD_marker_programs')
    print('Figure1 done',flush=True)
    m2=base.make2(d);base.assemble(m2,'Figure2_layoutD')
    print('Figure2 done',flush=True)
    (base.BUILD/'all_figures.json').write_text(json.dumps([m1,m2],ensure_ascii=False,indent=2),encoding='utf-8')
    fig,axs=plt.subplots(2,3,figsize=(15,9),facecolor='white')
    for row,letter in enumerate('CD'):
        for i in range(3):
            ax=axs[row,i];ax.imshow(plt.imread(m1['assets'][f'{letter}{i+1}']['path']));ax.axis('off')
            title=base.LABEL[list(base.ANCHORS)[i]] if letter=='C' else matched.TITLES[matched.METHODS[i]]
            ax.set_title(f'{letter}({i+1})  {title}',loc='left',fontsize=12,weight='bold')
    fig.subplots_adjust(left=.01,right=.99,bottom=.01,top=.96,wspace=.035,hspace=.07)
    fig.savefig(OUT/'Figure1_CD_marker_preview.png',dpi=220);plt.close(fig)
    assert hashlib.sha256((base.P6/'phase_d/M6_TFINAL_PRUNED.csv').read_bytes()).hexdigest()==source_hash
    contract={'conclusion':'Same root-conditioned trees shown consistently in a more readable expression layout and root-program tissue context',
        'archetype':'asymmetric mixed-modality figure','backend':'python','exports':['PNG','PDF','SVG panels','CSV calls and colored-cell provenance'],
        'layout':'D from eight-layout comparison; expression PCA30; UMAP nn50 min_dist0.05 seed42',
        'coordinate_sha256':hashlib.sha256(coords.read_bytes()).hexdigest(),'tree_sha256':source_hash,'tree_changed':False,'roots':base.ANCHORS,
        'classification':'Within each root, gene median/IQR standardized log-normalized metacell expression; clipped z[-3,3]; mean measured marker z; winner >0.25 and margin>0.15 else Unresolved',
        'raw_cell_coloring':'Inherit program from the cell mapped metacell, separately for each root. Colored cells belong to the actual retained root tree and lie within 310um of a displayed path. Shared cells assigned nearest path in D.',
        'R0_panels':'Immune-state panels plus epithelial-associated panels for mixed components; not an epithelial lineage claim',
        'R2_panels':'Immune-state panels plus measured myeloid-associated markers',
        'comparison':'All methods use same root-specific node sets and anchors; no new fitting; no autonomous CellRank root finding',
        'enrichment_changed':False,'display_revision_only':True}
    (OUT/'DISPLAY_PROVENANCE.json').write_text(json.dumps(contract,ensure_ascii=False,indent=2),encoding='utf-8')
    print(OUT,flush=True)

if __name__=='__main__':main()
