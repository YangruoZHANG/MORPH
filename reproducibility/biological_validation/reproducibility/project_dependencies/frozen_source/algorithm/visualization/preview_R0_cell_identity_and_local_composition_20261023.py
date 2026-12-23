"""Separate observed cell identity from metacell marker states in an R0 preview."""
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import redraw_current_frozen_figures_20261021 as base
import redraw_aligned_figures_20261023 as aligned
from redraw_fig1_organic_context_20261023 import distances

ROOT=Path(__file__).resolve().parents[2]
OLD=ROOT/'outputs/Fig12_layoutD_marker_programs_20261023'
OUT=ROOT/'outputs/R0_identity_local_composition_preview_20261023'
BIO=ROOT/'outputs/Manuscript_method_biology_alignment_20261022'

def main():
    base.OUT=OUT;base.BUILD=OUT/'_build';base.PAN=OUT/'panels';base.SRC=OUT/'source_data';base.setup()
    cells=pd.read_csv(BIO/'RAW_CELLS_WITH_PUBLISHED_ANNOTATIONS.csv',dtype={'cell_name':str})
    cells['identity']=cells.published_cell_type.map(aligned.celltype)
    shown=pd.read_csv(OLD/'source_data/R0_colored_cells.csv',dtype={'cell_name':str})
    # Exact same displayed tree-member cells as the preceding marker preview.
    shown=shown[['cell_name','root_id','metacell_node','path_distance_um']].merge(
        cells,on='cell_name',how='left',validate='one_to_one')
    assert shown.identity.notna().all() and len(shown)==1310
    features=pd.read_csv(BIO/'ALL_METACELL_MARKER_PROGRAMS.csv')
    xy=features[['spatial_x','spatial_y']].to_numpy(float)
    edges=pd.read_csv(OLD/'source_data/local_display_edges.csv').query("root_id=='R0'")
    nodes=pd.read_csv(base.P6/'phase_a/T0_STATE_NODE_ASSIGNMENTS.csv')
    final=pd.read_csv(base.P6/'phase_d/M6_TFINAL_PRUNED.csv')
    audit=pd.read_csv(BIO/'FINE_EDGE_STATE_CONSTRAINT_AUDIT.csv')
    fallback={(r.root_id,min(int(r.source),int(r.target)),max(int(r.source),int(r.target))) for r in audit[audit.connector_only.astype(bool)].itertuples()}
    d={'spatial':xy,'nodes':nodes,'tfinal':final,'fallback':fallback}
    seg=xy[edges[['source','target']].to_numpy(int)]
    rawxy=cells[['spatial_x','spatial_y']].to_numpy(float)
    gray=(distances(rawxy,seg)<180)&~cells.cell_name.isin(shown.cell_name).to_numpy()
    co=shown[['spatial_x','spatial_y']].to_numpy(float)
    root_nodes=nodes.query("root_id=='R0'")
    display_ids=set(edges[['source','target']].to_numpy(int).ravel())
    reps=[('A','Root',base.ANCHORS['R0'])]
    for letter,(branch,p) in zip('BC',root_nodes.groupby('branch_id')):
        p=p.loc[p.node_id.isin(display_ids)].copy()
        target=p.pseudotime.min()+.7*(p.pseudotime.max()-p.pseudotime.min())
        p['n_local']=[int((np.linalg.norm(co-xy[int(n)],axis=1)<=200).sum()) for n in p.node_id]
        eligible=p.loc[p.n_local.ge(15)]
        if len(eligible):p=eligible
        node=int(p.iloc[np.argmin(abs(p.pseudotime.to_numpy()-target))].node_id)
        reps.append((letter,branch.replace('R0_',''),node))
    fig=plt.figure(figsize=(10,8.3),facecolor='white')
    ax=fig.add_axes([.025,.235,.95,.75])
    ax.scatter(*rawxy[gray].T,s=.45,c='#D9DEE3',alpha=.15,lw=0,rasterized=True)
    for label,color in aligned.COLORS.items():
        keep=shown.identity.eq(label).to_numpy()
        if not keep.any():continue
        ax.scatter(*co[keep].T,s=4.4 if label!='Other / unlabeled' else 2.5,c=color,
                   alpha=.80 if label!='Other / unlabeled' else .35,lw=0,rasterized=True,zorder=3 if label!='Other / unlabeled' else 2)
    aligned.draw_edges(ax,d,'spatial',edges,color=base.INK,lw=1.55,alpha=.98,arrows=True)
    ax.scatter(*xy[base.ANCHORS['R0']],s=145,marker='*',c=base.INK,edgecolor='white',lw=.9,zorder=12)
    for branch,p in root_nodes.groupby('branch_id'):
        node=int(p.sort_values(['pseudotime','node_id']).iloc[-1].node_id)
        ax.scatter(*xy[node],s=32,facecolor='white',edgecolor=base.INK,lw=1,zorder=12)
    base.clean(ax,'spatial',np.vstack([rawxy[gray],co,seg.reshape(-1,2)]))
    lo,hi=sorted(ax.get_ylim());ax.set_ylim(lo,hi+(hi-lo)*.26)
    handles=[Line2D([],[],ls='',marker='o',ms=4,color=c,label=n) for n,c in aligned.COLORS.items() if shown.identity.eq(n).any()]
    ax.legend(handles=handles,title='Observed cell identity',loc='upper right',fontsize=7,title_fontsize=8,
              frameon=False,labelspacing=.35,handletextpad=.35).set_zorder(30)
    sources=[]
    for i,(letter,branch,node) in enumerate(reps):
        point=xy[node]
        ax.annotate(letter,point,xytext=(10,10),textcoords='offset points',fontsize=10,weight='bold',
                    color=base.INK,zorder=15,bbox=dict(facecolor='white',edgecolor='none',alpha=.9,pad=1))
        within=np.linalg.norm(co-point,axis=1)<=200
        local=shown.loc[within]
        count=local.identity.value_counts().reindex(aligned.COLORS,fill_value=0)
        assert len(local)>0
        frac=count/len(local)
        dom=frac.idxmax();share=float(frac.max())
        bar=fig.add_axes([.035+i*.325,.085,.285,.105]);bar.set_xlim(0,1);bar.set_ylim(0,1);bar.axis('off')
        bar.text(0,.96,f'{letter}  {branch}  (n={len(local)})',fontsize=9,weight='bold',va='top',color=base.INK)
        start=0
        for label,color in aligned.COLORS.items():
            v=float(frac[label])
            if v:bar.barh(.48,v,left=start,height=.22,color=color,edgecolor='white',linewidth=.35)
            start+=v
            sources.append({'position':letter,'branch':branch,'node_id':node,'radius_um':200,'n_local_tree_cells':len(local),
                            'cell_identity':label,'count':int(count[label]),'fraction':v})
        subtitle=f'Largest: {dom} {share:.0%}'
        if share<.5:subtitle+='; mixed'
        bar.text(0,.12,subtitle,fontsize=8,color=base.MUTED,va='top')
        print(letter,branch,node,'n=',len(local),subtitle,flush=True)
    fig.text(.035,.035,'Bars: observed identities of displayed tree-member cells within 200 um of A/B/C. Each cell retains its own annotation.',fontsize=8,color=base.MUTED)
    fig.text(.035,.015,'Black arrows: structural pseudotime order. Orange dashed: connectivity only. Composition changes do not establish cell-type conversion.',fontsize=8,color=base.MUTED)
    for ext in ['png','pdf','svg']:fig.savefig(OUT/f'R0_identity_and_local_composition.{ext}',dpi=300)
    plt.close(fig)
    shown.to_csv(base.SRC/'DISPLAYED_CELLS_WITH_OBSERVED_IDENTITY.csv',index=False)
    pd.DataFrame(sources).to_csv(base.SRC/'LOCAL_COMPOSITION.csv',index=False)
    shown.identity.value_counts().rename_axis('identity').reset_index(name='count').to_csv(base.SRC/'WHOLE_DISPLAYED_COMPOSITION.csv',index=False)
    record={'conclusion':'Observed cell identities and local composition reveal mixtures without assigning a metacell program to every cell',
            'archetype':'image plate plus local quantitative composition','backend':'python',
            'palette':aligned.COLORS,'palette_changed':False,'tree_changed':False,'cell_coordinates_changed':False,
            'n_displayed_tree_cells':len(shown),'selection':'Same 1310 actual tree cells as previous R0 panel; outside-tree context gray',
            'identity_source':'Published per-cell annotation; grouped categories identical to earlier identity panels',
            'regions':'Fixed 200um neighborhoods at root and closest-to-70%-pseudotime displayed node with >=15 local displayed cells in each branch; selection uses counts, not identity outcomes',
            'aggregation':'Unweighted raw-cell fractions, full denominator including hybrid and unlabeled cells',
            'tree_sha256':hashlib.sha256((base.P6/'phase_d/M6_TFINAL_PRUNED.csv').read_bytes()).hexdigest(),
            'status':'Preview only; no full-figure or PPTX replacement'}
    (OUT/'DISPLAY_PROVENANCE.json').write_text(json.dumps(record,indent=2),encoding='utf-8')

if __name__=='__main__':main()
