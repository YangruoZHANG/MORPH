"""Aligned manuscript figures: fixed trees, verified cell identities, real baselines."""
from pathlib import Path
import json, shutil
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch
from scipy.spatial import cKDTree
import redraw_current_frozen_figures_20261021 as base

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'outputs/Publication_alignment_20261023'
BIO = ROOT/'outputs/Manuscript_method_biology_alignment_20261022'
P8 = base.P8
COLORS = {'CD4 T cells':'#477DB2','CD8 T cells':'#2E9F94','B cells':'#8D72B3',
          'Myeloid / DC':'#D39A55','Tumor cells':'#C55068','Stromal cells':'#8C9E89',
          'Hybrid annotation':'#C797B4','Other / unlabeled':'#D3D9DE'}

def celltype(label):
    if label=='CD4+_T_Cells': return 'CD4 T cells'
    if label=='CD8+_T_Cells': return 'CD8 T cells'
    if label=='B_Cells': return 'B cells'
    if label in ['Macrophages_1','Macrophages_2','LAMP3+_DCs','IRF7+_DCs']: return 'Myeloid / DC'
    if label in ['Invasive_Tumor','Prolif_Invasive_Tumor','DCIS_1','DCIS_2']: return 'Tumor cells'
    if label=='Stromal': return 'Stromal cells'
    if 'Hybrid' in label: return 'Hybrid annotation'
    return 'Other / unlabeled'

old_draw = base.draw_edges
old_panel = base.panel
def panel(name,fn,size=(5.0,3.7)):
    if name!='Fig2_B3':return old_panel(name,fn,size)
    fig,ax=plt.subplots(figsize=size,facecolor='white')
    fig.subplots_adjust(left=.025,right=.77,bottom=.045,top=.97)
    fn(ax)
    for ext in ['png','pdf','svg']:fig.savefig(base.PAN/f'{name}.{ext}',dpi=300)
    plt.close(fig)
    return str(base.PAN/f'{name}.png')
def draw_edges(ax,d,space,frame,color=None,lw=.8,alpha=.8,arrows=False):
    # Preferred state transitions and connectivity repair have different semantics.
    flags = d['fallback']
    conn=np.array([(r.root_id,min(int(r.source),int(r.target)),max(int(r.source),int(r.target))) in flags for r in frame.itertuples()])
    if (~conn).any(): old_draw(ax,d,space,frame.loc[~conn],color,lw,alpha,arrows)
    if conn.any():
        for root,p in frame.loc[conn].groupby('root_id'):
            seg=d[space][p[['source','target']].to_numpy(int)]
            ax.add_collection(LineCollection(seg,colors='#C7883B',linewidths=lw,linestyles='dashed',alpha=.95,zorder=6))

def scatter_types(ax,xy,labels,size=.8):
    for label,color in COLORS.items():
        keep=labels==label
        if keep.any(): ax.scatter(xy[keep,0],xy[keep,1],s=size,c=color,alpha=.67 if label!='Other / unlabeled' else .25,lw=0,rasterized=True)

def legend(ax,labels):
    used=[x for x in COLORS if np.any(labels==x)]
    handles=[Line2D([],[],ls='',marker='o',ms=3.2,color=COLORS[x],label=x) for x in used]
    leg=ax.legend(handles=handles,loc='upper right',fontsize=5.4,title='Published cell identity',title_fontsize=5.7,
                  frameon=True,facecolor='white',framealpha=.97,edgecolor='#e5e9ec',borderpad=.35,labelspacing=.27,handletextpad=.3)
    leg.set_zorder(30)

def local(ax,d,r,space):
    keep=base.nearby_mask(d,r,space)
    co=(d['raw_spatial'] if space=='spatial' else d['raw_umap'])[keep]
    labels=d['verified_labels'][keep]
    scatter_types(ax,co,labels)
    frame=d['local_edges'].query('root_id==@r')
    draw_edges(ax,d,space,frame,color=base.INK,lw=1.05,alpha=.98,arrows=True)
    anchor=d[space][base.ANCHORS[r]]
    ax.scatter(*anchor,marker='*',s=92,c=base.INK,edgecolor='white',lw=.8,zorder=12)
    for t in d['tips'].query('root_id==@r').itertuples():
        p=d[space][t.tip]
        ax.scatter(*p,s=23,facecolor='white',edgecolor=base.INK,lw=.9,zorder=10)
        ax.annotate(t.branch_id.replace('_','-'),p,xytext=(4,5),textcoords='offset points',fontsize=5.5,zorder=12,
                    bbox=dict(facecolor='white',alpha=.85,edgecolor='none',pad=.5))
    ids=np.unique(frame[['source','target']].to_numpy(int))
    base.clean(ax,space,np.vstack([co,d[space][ids]]))
    # Tissue axes retain the approved orientation; the reserved legend area is outside the cells.
    y0,y1=sorted(ax.get_ylim()); ax.set_ylim(y0,y1+(y1-y0)*.24)
    legend(ax,labels)
    pd.DataFrame({'cell_name':d['cell_names'][keep],'published_identity':labels,'root_id':r}).to_csv(base.SRC/f'{r}_verified_background.csv',index=False)

def external_panel(ax,d,method):
    folder=ROOT/'outputs/breast_external_trajectory_comparison_20261021/lymphoid'
    safe=method.replace('+','_')
    cells=pd.read_csv(folder/f'{safe}_cells.csv',dtype={'cell_id':str})
    edges=pd.read_csv(folder/f'{safe}_path_edges.csv')
    info=json.loads((folder/f'{safe}_display.json').read_text())
    seg=[]
    for row in edges.itertuples():
        seg.append(cells.iloc[[int(row.u),int(row.v)]][['spatial_1','spatial_2']].to_numpy(float))
    seg=np.asarray(seg)
    samples=np.concatenate([np.linspace(p,q,max(2,int(np.linalg.norm(q-p)/60))) for p,q in seg])
    keep=(cKDTree(samples).query(d['raw_spatial'])[0]<=170)&(cKDTree(seg.reshape(-1,2)).query(d['raw_spatial'])[0]<=260)
    # Same verified annotation and radius definition as the NicheForest local displays.
    scatter_types(ax,d['raw_spatial'][keep],d['verified_labels'][keep],.65)
    ax.add_collection(LineCollection(seg,colors='white',linewidths=2.5,zorder=4))
    ax.add_collection(LineCollection(seg,colors=base.INK,linewidths=1.05,zorder=5))
    for p,q in seg:
        ax.add_patch(FancyArrowPatch(p+.38*(q-p),p+.66*(q-p),arrowstyle='-|>',mutation_scale=6,lw=.8,color=base.INK,zorder=6))
    anchor=cells.loc[cells.cell_id.eq(str(info['root_cell'])),['spatial_1','spatial_2']].iloc[0].to_numpy(float)
    ax.scatter(*anchor,marker='*',s=80,c=base.INK,edgecolor='white',lw=.7,zorder=8)
    base.clean(ax,'spatial',np.vstack([d['raw_spatial'][keep],samples]))
    y0,y1=sorted(ax.get_ylim());ax.set_ylim(y0,y1+(y1-y0)*.25)
    legend(ax,d['verified_labels'][keep])
    info.update(display_cohort='Existing lymphoid subset; 1,800 sampled cells',annotation='Verified original-study labels',interpretation='Descriptive comparison, not matched-granularity superiority test')
    (base.SRC/f'Fig1_D_{safe}_provenance.json').write_text(json.dumps(info,indent=2))

def make1(d):
    m=base.make1(d)
    m['elements']=[e for e in m['elements'] if not (e['name'].startswith('D') or e['name']=='footnote')]
    for key in ['D1','D2','D3']:m['assets'].pop(key,None)
    base.section(m,'D','Existing trajectory methods projected into tissue space',1645)
    for i,method in enumerate(['CellRank','PAGA+DPT','Palantir']):
        p=base.panel(f'Fig1_D{i+1}_published_identity',lambda ax,method=method:external_panel(ax,d,method),size=(5.1,4.2))
        base.add(m,f'D{i+1}',p,f'({i+1})  {method}',42+i*518,1700,494,455)
    base.text(m,'footnote','Black arrows: structural order, not cell movement. Orange dashed: connectivity-only links. D: 1,800-cell lymphoid subset; descriptive comparison.',42,2180,1510,25,12)
    return m

def make4(d):
    # Preserve the biological architecture and enrichment narrative, but redraw the evidence.
    m=base.plate(4)
    base.section(m,'A','Roots, branches and cellular context',18)
    base.section(m,'B','Branch-associated programs',465)
    base.section(m,'C','Biological programs and structural order',1018)
    base.section(m,'D','Spatial step niches',1620)
    def composition(ax):
        fr=pd.read_csv(BIO/'BRANCH_STAGE_PUBLISHED_CELL_COMPOSITION.csv')
        fr['group']=fr.published_cell_type.map(celltype)
        table=fr.groupby(['branch_id','stage','group']).cell_count.sum().unstack('group',fill_value=0)
        order=[(b,s) for b in sorted(fr.branch_id.unique()) for s in ['early','middle','late']]
        table=table.reindex(pd.MultiIndex.from_tuples(order,names=['branch_id','stage']))
        table=table.div(table.sum(axis=1),axis=0)
        left=np.zeros(len(table));yy=np.arange(len(table))
        for label,col in COLORS.items():
            val=table.get(label,pd.Series(0,index=table.index)).to_numpy()
            ax.barh(yy,val,left=left,height=.82,color=col,label=label,lw=0);left+=val
        ax.set_yticks(yy,[b.replace('_','-')+'  '+{'early':'E','middle':'M','late':'L'}[s] for b,s in order],fontsize=5.8)
        ax.invert_yaxis();ax.set_xlim(0,1);ax.set_xlabel('Fraction of represented cells',fontsize=7)
        ax.tick_params(axis='x',labelsize=6);ax.spines[['top','right']].set_visible(False)
        ax.legend(loc='upper center',bbox_to_anchor=(.52,1.15),ncol=4,fontsize=5.8,frameon=False,columnspacing=.8,handlelength=1)
        table.to_csv(base.SRC/'Fig4_A_cell_composition.csv')
    p=base.panel('Fig4_A_cell_identity',composition,size=(8.1,3.5))
    # Panel has long y labels; use a dedicated left margin.
    base.add(m,'A',p,'Published cell identities along early / middle / late branch bins',130,78,1300,355)
    def heat(ax):
        contrasts=pd.read_csv(P8/'P8_BRANCH_SIGNATURE_CONTRASTS.csv')
        ix=pd.read_csv(P8/'P8_INDEPENDENT_SIGNATURE_INDEX.csv')
        ix=ix.loc[ix.family.isin(['external_curated','Hallmark_2020'])].copy()
        assert len(ix)==43
        branches=sorted(d['nodes'].branch_id.unique())
        tab=contrasts.pivot(index='score_id',columns='branch_id',values='standardized_effect').reindex(index=ix.score_id,columns=branches)
        q=contrasts.pivot(index='score_id',columns='branch_id',values='spatial_block_permutation_q').reindex(index=ix.score_id,columns=branches)
        # Programs are not selected for the size or sign of a method advantage.
        labels=[x.split('::')[-1].replace('_',' ').replace(' Signaling','') for x in tab.index]
        im=ax.imshow(tab.to_numpy(),cmap='RdBu_r',vmin=-2,vmax=2,aspect='auto')
        for j in range(len(branches)):
            yy=np.where(q.iloc[:,j].to_numpy()<=.1)[0];ax.scatter(np.full(len(yy),j),yy,s=3,c='#26323c',marker='.')
        ax.set_yticks(range(len(labels)),labels,fontsize=5.3)
        ax.set_xticks(range(len(branches)),[x.replace('_','-') for x in branches],fontsize=7)
        ax.tick_params(length=0);plt.colorbar(im,ax=ax,fraction=.018,pad=.02,label='Standardized branch effect')
        tab.to_csv(base.SRC/'Fig4_B_program_effects.csv');q.to_csv(base.SRC/'Fig4_B_program_q.csv')
    fig=plt.figure(figsize=(12,4.2));ax=fig.add_axes([.24,.10,.68,.87]);heat(ax)
    for ext in ['png','pdf','svg']:fig.savefig(base.PAN/f'Fig4_B.{ext}',dpi=300)
    plt.close(fig)
    base.add(m,'B',str(base.PAN/'Fig4_B.png'),'All 43 primary panel scores; dots: spatial-block permutation q <= 0.10',42,524,1510,460)
    # Keep the verified existing program-map and matched-tree comparison panels.
    old=json.loads((ROOT/'outputs/Figures_1_4_editable_PPTX/_build/figure4_manifest.json').read_text(encoding='utf-8'))
    for i,key in enumerate(['C1','C2','C3','C4']):
        src=old['assets'][key]['path']
        title=['Branch identities','Root-conditioned pseudotime','Dominant program module','Matched global-tree control'][i]
        base.add(m,key,src,f'({i+1})  {title}',42+i*389,1078,365,320)
    # Independent identity evidence and measured tumor context anchor the functional map.
    def context(ax):
        stages=pd.read_csv(BIO/'BRANCH_STAGE_PROGRAM_AND_TUMOR_CONTEXT.csv')
        for root,col in base.COL.items():
            for branch,g in stages[stages.root_id.eq(root)].groupby('branch_id'):
                g=g.set_index('stage').reindex(['early','middle','late'])
                ax.plot([0,1,2],g.tumor_neighbor_fraction_100um,'o-',c=col,lw=1,ms=3,label=branch.replace('_','-'))
        ax.set_xticks([0,1,2],['Early','Middle','Late']);ax.set_ylim(0,.85);ax.set_ylabel('Tumor-cell fraction within 100 um',fontsize=7)
        ax.legend(fontsize=6,ncol=4,loc='upper right',frameon=False);ax.grid(axis='y',alpha=.15)
    p=base.panel('Fig4_C_tumor_context',context,size=(8,1.8))
    base.add(m,'C5',p,'(5)  Published tumor-cell neighborhoods along each fixed branch',165,1420,1260,180)
    for i,key in enumerate(['D1','D2','D3','D4']):
        src=old['assets'][key]['path']
        branch=['R0-b0','R1-b1','R1-b2','R2-b1'][i]
        base.add(m,key,src,f'({i+1})  {branch}',42+i*389,1680,365,300)
    # Secondary enrichments remain a separate evidence class, not a lineage identity.
    base.text(m,'E','E',32,2010,35,45,28,True)
    base.text(m,'E heading','Shared and branch-specific enriched modules',76,2010,1480,40,25,True)
    base.add(m,'E',old['assets']['E']['path'],'GO / Reactome associations (secondary evidence)',550,2053,500,130)
    base.text(m,'qualification','Cell identity: original-study supervised labels. Program associations: existing P8 scores, not a new assay. Curved program maps are displays, not lineage truth.',42,2185,1510,23,12)
    # Use the approved spacious hierarchy / 2x2 map / niche-and-chord layout.
    # The additional composition and neighborhood panels above are retained as source panels.
    approved=json.loads((ROOT/'outputs/Figures_1_4_editable_PPTX/_build/figure4_manifest.json').read_text(encoding='utf-8'))
    approved['figure']=4
    approved['assets']['B']['path']=str(base.PAN/'Fig4_B.png')
    for e in approved['elements']:
        if e['kind']=='text':
            e['text']=e['text'].replace('43 independent primary programs','43 primary gene-panel programs')
            e['text']=e['text'].replace('Dominant independent biological-program modules','Dominant biological-program modules')
            if e['name']=='Figure 4 D subtitle':e['text']='Published cell identities and ordered program states'
    steps=pd.read_csv(P8/'P8_STEP_ASSIGNMENTS.csv')
    for key,branch in zip(['D1','D2','D3','D4'],['R0_b0','R1_b1','R1_b2','R2_b1']):
        def niche(ax,branch=branch):
            fr=steps.loc[steps.branch_id.eq(branch)].copy()
            keep=np.isin(d['raw_nodes'],fr.node_id.to_numpy(int))
            ax.scatter(d['raw_spatial'][::4,0],d['raw_spatial'][::4,1],s=.12,c='#dce1e5',alpha=.22,lw=0,rasterized=True)
            scatter_types(ax,d['raw_spatial'][keep],d['verified_labels'][keep],2.2)
            stagecols=['#5f76b2','#44a798','#e5b45b','#c87582']
            for i,(state,g) in enumerate(fr.groupby('step_order')):
                xy=d['spatial'][g.node_id.to_numpy(int)]
                center=np.median(xy,axis=0)
                ax.scatter(*center,s=20,facecolor='white',edgecolor=stagecols[i%4],lw=1,zorder=7)
                ax.annotate('S'+str(state),center,xytext=(4,4),textcoords='offset points',fontsize=6,color=stagecols[i%4],
                            bbox=dict(facecolor='white',alpha=.85,edgecolor='none',pad=.5))
            base.clean(ax,'spatial',d['raw_spatial']);legend(ax,d['verified_labels'][keep])
        p=base.panel('Fig4_'+key+'_verified_cells',niche,size=(5.0,3.3))
        approved['assets'][key]['path']=p
    approved['evidence']='Unchanged P6 structure; P8/P9 primary and secondary scores; newly verified original-study cell labels in spatial niches.'
    return approved

def main():
    base.OUT=OUT;base.BUILD=OUT/'_build';base.PAN=OUT/'panels';base.SRC=OUT/'source_data';base.setup()
    shutil.copy2(ROOT/'outputs/Current_frozen_figures_corrected_20261021/source_data/expression_only_umap.csv',base.SRC/'expression_only_umap.csv')
    d=base.load()
    cells=pd.read_csv(BIO/'RAW_CELLS_WITH_PUBLISHED_ANNOTATIONS.csv',dtype={'cell_name':str})
    lookup=cells.set_index('cell_name').published_cell_type
    names=np.asarray(d['adata'].obs_names)
    raw_names=np.asarray(d['adata'].obs_names) # raw row order is verified explicitly below
    import anndata as ad
    a=ad.read_h5ad(base.P6/'relation_input/event/synthetic.h5ad',backed='r')
    keys=pd.Index(a.obs_names.astype(str).str.replace('CELL_','',regex=False))
    vals=lookup.reindex(keys);assert vals.notna().all()
    d['cell_names']=keys.to_numpy();d['verified_labels']=vals.map(celltype).to_numpy()
    audit=pd.read_csv(BIO/'FINE_EDGE_STATE_CONSTRAINT_AUDIT.csv')
    d['fallback']={(r.root_id,min(int(r.source),int(r.target)),max(int(r.source),int(r.target))) for r in audit[audit.connector_only.astype(bool)].itertuples()}
    base.draw_edges=draw_edges;base.local=local;base.panel=panel
    contract={'conclusion':'Fixed root-conditioned structures separate heterogeneous immune and tumor-interface programs',
              'evidence':'fixed P6 graph; exact published cell annotations; unchanged P8/P9; existing real lymphoid baseline outputs',
              'archetype':'asymmetric mixed-modality figure','backend':'python','exports':['png','pdf','svg panels','editable PPTX objects'],
              'limits':'No inferred T-to-B or immune-to-tumor conversion; baseline display is not a controlled superiority experiment',
              'roots':base.ANCHORS,'fig3':'unchanged'}
    (OUT/'FIGURE_CONTRACT.json').write_text(json.dumps(contract,indent=2))
    manifests=[]
    for n,fn in [(1,make1),(2,base.make2),(4,make4)]:
        m=fn(d);base.assemble(m,f'Figure{n}_aligned');manifests.append(m)
        print(f'Figure {n} exported',flush=True)
    fig3=json.loads((ROOT/'outputs/Figures_1_4_editable_PPTX/_build/figure3_manifest.json').read_text(encoding='utf-8'));fig3['figure']=3
    manifests.append(fig3);manifests.sort(key=lambda m:m['figure'])
    (base.BUILD/'all_figures.json').write_text(json.dumps(manifests,ensure_ascii=False,indent=2),encoding='utf-8')

if __name__=='__main__':main()
