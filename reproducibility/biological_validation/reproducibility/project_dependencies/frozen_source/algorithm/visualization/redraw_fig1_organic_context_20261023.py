"""Display-only revision: actual cells around complete paths, without node disks."""
from pathlib import Path
import os
os.environ['NUMBA_DISABLE_JIT'] = '1'
import json, hashlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import FancyArrowPatch
import redraw_current_frozen_figures_20261021 as base
import redraw_aligned_figures_20261023 as aligned
import assemble_unified_candidate_20261023 as matched

ROOT = Path(__file__).resolve().parents[2]
OLD = ROOT/'outputs/Unified_result_candidate_20261023_v2'
OUT = ROOT/'outputs/Figure1_natural_context_20261023'

def distances(points, segments):
    best = np.full(len(points), np.inf)
    for p, q in segments:
        v = q-p
        t = np.clip((points-p)@v/max(v@v, 1e-10), 0, 1)
        best = np.minimum(best, np.linalg.norm(points-p-t[:, None]*v, axis=1))
    return best

def cloud(ax, raw, labels, segments, anchor_points, name):
    # Same physical bandwidth for every method. No node-centred clipping.
    seg = np.asarray(segments).reshape(-1, 2, 2)
    if not len(seg):
        seg = np.asarray([[p,p] for p in anchor_points])
    dist = distances(raw, seg)
    fade = np.exp(-.5*(dist/110.)**2)
    keep = fade >= .025
    for label, color in aligned.COLORS.items():
        use = keep & (labels == label)
        if not use.any(): continue
        rgba = np.tile(plt.matplotlib.colors.to_rgba(color), (use.sum(), 1))
        rgba[:, 3] = fade[use]*(.77 if label != 'Other / unlabeled' else .28)
        ax.scatter(*raw[use].T, s=.72, c=rgba, linewidths=0, rasterized=True)
    pd.DataFrame({'raw_row':np.flatnonzero(keep), 'cell_identity':labels[keep],
                  'distance_to_display_path_um':dist[keep], 'display_opacity_weight':fade[keep]}).to_csv(base.SRC/f'{name}_background.csv', index=False)
    points = np.vstack([raw[keep], seg.reshape(-1,2), anchor_points])
    base.clean(ax, 'spatial', points)
    lo, hi = sorted(ax.get_ylim())
    ax.set_ylim(lo, hi+(hi-lo)*.22)
    aligned.legend(ax, labels[keep])

def main():
    base.OUT=OUT; base.BUILD=OUT/'_build';base.PAN=OUT/'panels';base.SRC=OUT/'source_data';base.setup()
    cells=pd.read_csv(matched.BIO/'RAW_CELLS_WITH_PUBLISHED_ANNOTATIONS.csv')
    raw=cells[['spatial_x','spatial_y']].to_numpy(float)
    labels=cells.published_cell_type.map(aligned.celltype).to_numpy()
    features=pd.read_csv(matched.BIO/'ALL_METACELL_MARKER_PROGRAMS.csv')
    xy=features[['spatial_x','spatial_y']].to_numpy(float)
    src=ROOT/'outputs/Publication_alignment_20261023/source_data'
    edges=pd.read_csv(src/'local_display_edges.csv')
    nodes=pd.read_csv(base.P6/'phase_a/T0_STATE_NODE_ASSIGNMENTS.csv')
    audit=pd.read_csv(matched.BIO/'FINE_EDGE_STATE_CONSTRAINT_AUDIT.csv')
    fallback={(r.root_id,min(int(r.source),int(r.target)),max(int(r.source),int(r.target))) for r in audit[audit.connector_only.astype(bool)].itertuples()}
    d={'spatial':xy,'nodes':nodes,'tfinal':pd.read_csv(base.P6/'phase_d/M6_TFINAL_PRUNED.csv'),'fallback':fallback}
    manifest=json.loads((OLD/'_build/all_figures.json').read_text(encoding='utf-8'))[0]
    for i,r in enumerate(base.ANCHORS):
        frame=edges.loc[edges.root_id.eq(r)]
        def draw_c(ax, r=r, frame=frame):
            cloud(ax,raw,labels,xy[frame[['source','target']].to_numpy(int)],xy[[base.ANCHORS[r]]],r)
            aligned.draw_edges(ax,d,'spatial',frame,color=base.INK,lw=1.18,alpha=.98,arrows=True)
            ax.scatter(*xy[base.ANCHORS[r]],marker='*',s=95,c=base.INK,edgecolor='white',lw=.7,zorder=12)
            part=nodes.loc[nodes.root_id.eq(r)]
            for b,p in part.groupby('branch_id'):
                tip=int(p.sort_values(['pseudotime','node_id']).iloc[-1].node_id)
                ax.scatter(*xy[tip],s=22,facecolor='white',edgecolor=base.INK,lw=.9,zorder=11)
        manifest['assets'][f'C{i+1}']['path']=base.panel(f'Fig1_C{i+1}_natural',draw_c,size=(5.1,4.2))
    for i,method in enumerate(matched.METHODS):
        def draw_d(ax, method=method):
            chunks=[matched.get_result(r,method)[0][['source','target']].to_numpy(int) for r in base.ANCHORS]
            inds=np.concatenate(chunks)
            seg=xy[inds]
            anchors=xy[list(base.ANCHORS.values())]
            # Include isolated anchors only as cell context, not as invented paths.
            isolated=[xy[base.ANCHORS[r]] for r,chunk in zip(base.ANCHORS,chunks) if not len(chunk)]
            support=list(seg)+[[p,p] for p in isolated]
            cloud(ax,raw,labels,support,anchors,method)
            ax.add_collection(LineCollection(seg,colors='white',linewidths=2.8,zorder=4))
            ax.add_collection(LineCollection(seg,colors=base.INK,linewidths=1.18,zorder=5))
            for p,q in seg:
                ax.add_patch(FancyArrowPatch(p+.43*(q-p),p+.66*(q-p),arrowstyle='-|>',mutation_scale=7,lw=.85,color=base.INK,zorder=6))
            for r,n in base.ANCHORS.items():
                ax.scatter(*xy[n],s=82,marker='*',c=base.COL[r],edgecolor='white',lw=.65,zorder=12)
                ax.annotate(r,xy[n],xytext=(5,5),textcoords='offset points',fontsize=6,color=base.COL[r],weight='bold',zorder=13)
        manifest['assets'][f'D{i+1}']['path']=base.panel(f'Fig1_D{i+1}_natural',draw_d,size=(5.1,4.2))
    base.assemble(manifest,'Figure1_natural_context')
    # Larger C/D-only preview for checking the requested visual treatment.
    fig,axs=plt.subplots(2,3,figsize=(15,9),facecolor='white')
    for row,letter in enumerate('CD'):
        for col in range(3):
            ax=axs[row,col];ax.imshow(plt.imread(manifest['assets'][f'{letter}{col+1}']['path']));ax.axis('off')
            title=base.LABEL[list(base.ANCHORS)[col]] if letter=='C' else matched.TITLES[matched.METHODS[col]]
            ax.set_title(f'{letter}({col+1})  {title}',loc='left',fontsize=12,weight='bold')
    fig.subplots_adjust(left=.01,right=.99,bottom=.01,top=.96,wspace=.035,hspace=.07)
    fig.savefig(OUT/'Figure1_CD_preview.png',dpi=220);plt.close(fig)
    protocol={'change':'display background only; no node-centred disk intersection',
              'bandwidth_um':110,'opacity':'exp(-0.5*(distance_to_complete_path/110)^2)',
              'opacity_cutoff':.025,'coordinates':'unmodified actual raw cells',
              'cell_annotation':'verified published cell identity',
              'root_nodes':base.ANCHORS,'tree_changed':False,'A_B_changed':False,
              'original_tree_sha256':hashlib.sha256((base.P6/'phase_d/M6_TFINAL_PRUNED.csv').read_bytes()).hexdigest()}
    (OUT/'DISPLAY_ONLY_PROVENANCE.json').write_text(json.dumps(protocol,indent=2))
    print(OUT,flush=True)

if __name__=='__main__': main()
