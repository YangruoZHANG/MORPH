"""Reduce display categories, preserving all underlying marker classifications."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import redraw_current_frozen_figures_20261021 as base
import redraw_aligned_figures_20261023 as aligned
from redraw_fig1_organic_context_20261023 import distances

ROOT=Path(__file__).resolve().parents[2]
OLD=ROOT/'outputs/Fig12_layoutD_marker_programs_20261023'
OUT=ROOT/'outputs/Figure1_R0_restrained_colors_20261023'

def main():
    base.OUT=OUT;base.BUILD=OUT/'_build';base.PAN=OUT/'panels';base.SRC=OUT/'source_data';base.setup()
    raw=pd.read_csv(ROOT/'outputs/Manuscript_method_biology_alignment_20261022/RAW_CELLS_WITH_PUBLISHED_ANNOTATIONS.csv',dtype={'cell_name':str}).set_index('cell_name')
    shown=pd.read_csv(OLD/'source_data/R0_colored_cells.csv',dtype={'cell_name':str})
    top=shown.loc[shown.marker_program.ne('Unresolved'),'marker_program'].value_counts().head(3).index.tolist()
    assert set(top)=={'Luminal-associated','Checkpoint-associated','CCL5/GZMA-rich'}
    palette={'Luminal-associated':'#8A9B68','Checkpoint-associated':'#8877A7','CCL5/GZMA-rich':'#CFA16A'}
    shown['display_category']=shown.marker_program.where(shown.marker_program.isin(top),'Other programs / unresolved')
    shown.to_csv(base.SRC/'R0_original_labels_and_display_categories.csv',index=False)
    features=pd.read_csv(ROOT/'outputs/Manuscript_method_biology_alignment_20261022/ALL_METACELL_MARKER_PROGRAMS.csv')
    xy=features[['spatial_x','spatial_y']].to_numpy(float)
    edges=pd.read_csv(OLD/'source_data/local_display_edges.csv').query("root_id=='R0'")
    nodes=pd.read_csv(base.P6/'phase_a/T0_STATE_NODE_ASSIGNMENTS.csv')
    final=pd.read_csv(base.P6/'phase_d/M6_TFINAL_PRUNED.csv')
    audit=pd.read_csv(ROOT/'outputs/Manuscript_method_biology_alignment_20261022/FINE_EDGE_STATE_CONSTRAINT_AUDIT.csv')
    fallback={(r.root_id,min(int(r.source),int(r.target)),max(int(r.source),int(r.target))) for r in audit[audit.connector_only.astype(bool)].itertuples()}
    d={'spatial':xy,'nodes':nodes,'tfinal':final,'fallback':fallback}
    seg=xy[edges[['source','target']].to_numpy(int)]
    rawxy=raw[['spatial_x','spatial_y']].to_numpy(float)
    gray=distances(rawxy,seg)<180
    co=raw.loc[shown.cell_name,['spatial_x','spatial_y']].to_numpy(float)
    def draw(ax):
        ax.scatter(*rawxy[gray].T,s=.36,c='#DFE3E7',alpha=.13,lw=0,rasterized=True)
        other=shown.display_category.eq('Other programs / unresolved').to_numpy()
        ax.scatter(*co[other].T,s=1.15,c='#BCC5CB',alpha=.35,lw=0,rasterized=True)
        for name,color in palette.items():
            keep=shown.display_category.eq(name).to_numpy()
            ax.scatter(*co[keep].T,s=2.6,c=color,alpha=.76,lw=0,rasterized=True,zorder=3)
        aligned.draw_edges(ax,d,'spatial',edges,color=base.INK,lw=1.16,alpha=.98,arrows=True)
        ax.scatter(*xy[base.ANCHORS['R0']],s=100,marker='*',c=base.INK,edgecolor='white',lw=.8,zorder=12)
        for b,p in nodes.query("root_id=='R0'").groupby('branch_id'):
            tip=int(p.sort_values(['pseudotime','node_id']).iloc[-1].node_id)
            ax.scatter(*xy[tip],s=22,facecolor='white',edgecolor=base.INK,lw=.9,zorder=12)
        base.clean(ax,'spatial',np.vstack([rawxy[gray],co,seg.reshape(-1,2)]))
        lo,hi=sorted(ax.get_ylim());ax.set_ylim(lo,hi+(hi-lo)*.20)
        handles=[Line2D([],[],ls='',marker='o',ms=3.3,color=c,label=n) for n,c in palette.items()]
        handles.append(Line2D([],[],ls='',marker='o',ms=3.3,color='#BCC5CB',label='Other programs / unresolved'))
        ax.legend(handles=handles,title='Major marker programs',loc='upper right',fontsize=5.7,title_fontsize=6,
                  frameon=False,handletextpad=.35,labelspacing=.38).set_zorder(30)
    path=base.panel('R0_restrained_palette',draw,size=(5.1,4.2))
    manifest=json.loads((OLD/'_build/all_figures.json').read_text(encoding='utf-8'))[0]
    manifest['assets']['C1']['path']=path
    base.assemble(manifest,'Figure1_R0_restrained_palette')
    record={'scope':'Fig1 C1 only','classification_changed':False,'tree_changed':False,
            'rule':'Three most abundant resolved marker programs among the previously displayed R0 cells remain colored; all others are gray',
            'shown_categories':palette,'display_counts':shown.display_category.value_counts().to_dict(),
            'warning':'Major means abundant in the displayed cells, not statistically enriched or lineage-validated'}
    (OUT/'DISPLAY_CHANGE.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
    print(record,flush=True)

if __name__=='__main__':main()
