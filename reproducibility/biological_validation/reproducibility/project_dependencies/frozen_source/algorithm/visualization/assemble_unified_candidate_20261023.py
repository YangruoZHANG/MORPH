"""Update Figure1D using matched metacell baselines without changing P6."""
from pathlib import Path
import json,copy,shutil
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch
from scipy.spatial import cKDTree
import redraw_current_frozen_figures_20261021 as base
from redraw_aligned_figures_20261023 import celltype,COLORS,scatter_types,legend

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/Unified_result_candidate_20261023_v2'
OLD=ROOT/'outputs/Publication_alignment_20261023'
BIO=ROOT/'outputs/Manuscript_method_biology_alignment_20261022'
PUBLIC=ROOT/'outputs/Matched_metacell_baselines_20261023'
SEED=202610230
METHODS=['CellRank_DPT','PAGA_DPT','Palantir']
TITLES={'CellRank_DPT':'CellRank (DPT kernel)','PAGA_DPT':'PAGA+DPT','Palantir':'Palantir'}

def get_result(root,method):
    folder=PUBLIC/str(SEED)/root
    if root=='R2' and method=='CellRank_DPT':folder=PUBLIC/'numerical_boundary_recovery'/str(SEED)/root
    edges=pd.read_csv(folder/f'{method}_path_edges.csv')
    status=json.loads((folder/f'{method}_status.json').read_text())
    return edges,status

def draw(ax,method,raw,xy,labels,anchors,root=None,show_legend=True):
    allsamples=[];alledges=[];statuses=[]
    for r in ([root] if root else ['R0','R1','R2']):
        edges,status=get_result(r,method);statuses.append(status)
        ee=edges[['source','target']].to_numpy(int)
        if len(ee):
            seg=xy[ee];alledges.extend(seg)
            for p,q in seg:allsamples.extend(np.linspace(p,q,max(2,int(np.linalg.norm(q-p)/65))))
        else:allsamples.append(xy[anchors[r]])
    samples=np.asarray(allsamples)
    centers=np.asarray([p for seg in alledges for p in seg]+[xy[anchors[r]] for r in ([root] if root else ['R0','R1','R2'])])
    keep=(cKDTree(samples).query(raw)[0]<=170)&(cKDTree(centers).query(raw)[0]<=210)
    scatter_types(ax,raw[keep],labels[keep],.9)
    seg=np.asarray(alledges)
    if len(seg):
        ax.add_collection(LineCollection(seg,colors='white',linewidths=2.5,zorder=4))
        ax.add_collection(LineCollection(seg,colors=base.INK,linewidths=1.1,zorder=5))
        for p,q in seg:
            ax.add_patch(FancyArrowPatch(p+.43*(q-p),p+.65*(q-p),arrowstyle='-|>',mutation_scale=6,lw=.8,color=base.INK,zorder=6))
    for r in ([root] if root else ['R0','R1','R2']):
        p=xy[anchors[r]];ax.scatter(*p,s=75,marker='*',c=base.COL[r],edgecolor='white',lw=.6,zorder=9)
        ax.annotate(r,p,xytext=(5,5),textcoords='offset points',fontsize=6.2,color=base.COL[r],weight='bold',zorder=10)
    base.clean(ax,'spatial',np.vstack([samples,raw[keep]]))
    y0,y1=sorted(ax.get_ylim());ax.set_ylim(y0,y1+(y1-y0)*.25)
    if show_legend:legend(ax,labels[keep])
    if root=='R2':
        phrase={'CellRank_DPT':'No terminal at stability >= 0.96','PAGA_DPT':'One PAGA group; no branch path','Palantir':'No native terminal selected'}[method]
        ax.text(.02,.02,phrase,transform=ax.transAxes,fontsize=6.1,color='#657581',va='bottom',
                bbox=dict(facecolor='white',alpha=.95,edgecolor='none',pad=1))
    return statuses

def main():
    for p in [OUT,OUT/'panels',OUT/'_build',OUT/'source_data']:p.mkdir(exist_ok=True,parents=True)
    base.OUT=OUT;base.BUILD=OUT/'_build';base.PAN=OUT/'panels';base.SRC=OUT/'source_data';base.setup()
    allfigs=json.loads((OLD/'_build/all_figures.json').read_text(encoding='utf-8'))
    m=copy.deepcopy(allfigs[0])
    rawcells=pd.read_csv(BIO/'RAW_CELLS_WITH_PUBLISHED_ANNOTATIONS.csv')
    raw=rawcells[['spatial_x','spatial_y']].to_numpy(float);labels=rawcells.published_cell_type.map(celltype).to_numpy()
    feature=pd.read_csv(BIO/'ALL_METACELL_MARKER_PROGRAMS.csv')
    xy=feature[['spatial_x','spatial_y']].to_numpy(float);anchors=base.ANCHORS
    manifest=[]
    for i,method in enumerate(METHODS):
        file=base.panel(f'Fig1_D{i+1}_matched',lambda ax,method=method:manifest.extend(draw(ax,method,raw,xy,labels,anchors)),size=(5.1,4.2))
        m['assets'][f'D{i+1}']['path']=file
        for e in m['elements']:
            if e['name']==f'D{i+1} title':e['text']=f'({i+1})  '+TITLES[method]
    for e in m['elements']:
        if e['name']=='D heading':e['text']='Matched metacell and root comparison in tissue space'
        if e['name']=='footnote':e['text']='D: identical P6 metacells and supplied roots. Native paths projected to tissue; path arrows are display order, not cell movement. Orange dashed: connectivity only.'
    allfigs[0]=m
    for fig in allfigs:
        if fig['figure']!=3:base.assemble(fig,f'Figure{fig["figure"]}_unified')
    (OUT/'_build/all_figures.json').write_text(json.dumps(allfigs,ensure_ascii=False,indent=2),encoding='utf-8')
    pd.DataFrame(manifest).to_csv(OUT/'source_data/FIG1_D_MATCHED_PROVENANCE.csv',index=False)
    fig,axes=plt.subplots(3,3,figsize=(10,10),facecolor='white')
    for i,r in enumerate(['R0','R1','R2']):
        for j,method in enumerate(METHODS):
            ax=axes[i,j];draw(ax,method,raw,xy,labels,anchors,root=r,show_legend=False)
            ax.set_title(f'{r}  |  {TITLES[method]}',fontsize=9,loc='left',weight='bold')
    handles=[Line2D([],[],ls='',marker='o',ms=4,color=c,label=k) for k,c in COLORS.items()]
    fig.legend(handles=handles,ncol=4,loc='lower center',bbox_to_anchor=(.5,.025),fontsize=7,frameon=False)
    fig.text(.025,.012,'All supplied anchors and metacell sets match P6. Seed fixed before fitting. Empty path output is retained, not imputed.',fontsize=7,color='#657581')
    fig.subplots_adjust(left=.025,right=.98,top=.97,bottom=.10,wspace=.12,hspace=.18)
    for ext in ['png','pdf','svg']:fig.savefig(OUT/f'FigureS_matched_methods_all_roots.{ext}',dpi=300)
    plt.close(fig)
    # Retain the complete feature-split outcomes without shrinking their denominator.
    audit=ROOT/'outputs/Controlled_construction_audit_20261023'
    df=pd.read_csv(audit/'PAIRED_CONSTRUCTION_DIFFERENCES.csv')
    fig,axes=plt.subplots(1,2,figsize=(7.4,2.9))
    for r,c in [('R1','#357db0'),('R2','#28916e')]:
        part=df.loc[df.root_id.eq(r)]
        axes[0].scatter(part.seed.astype(str).str[-1],part.heldout_gene_cv_R2_mean,c=c,s=25,label=r)
    ablation=pd.read_csv(audit/'shared_branch_ablation/PAIRED_FINE_EDGE_EFFECTS.csv')
    axes[0].scatter(ablation.seed.astype(str).str[-1],ablation.heldout_gene_cv_R2_mean,
                    c='#414d56',s=22,marker='x',label='Shared-label MSF')
    axes[0].axhline(0,c='#8996a0',ls='--',lw=.8);axes[0].set_xlabel('Prespecified gene split');axes[0].set_ylabel('Held-out prediction R2 difference\n(state-constrained minus MSF)');axes[0].legend(frameon=False)
    retention=pd.read_csv(audit/'SUPPORT_RETENTION_AUDIT.csv')
    for r,c in base.COL.items():
        p=retention.loc[retention.root_id.eq(r)];axes[1].plot(range(5),p.retained_n/p.required_n,'o-',ms=4,lw=1,c=c,label=r)
    axes[1].set_xticks(range(5),range(5));axes[1].set_ylim(.93,1.005);axes[1].set_ylabel('Fraction of fixed P6 support retained');axes[1].set_xlabel('Prespecified gene split');axes[1].legend(frameon=False)
    fig.text(.04,.01,'6 comparable root-splits / 15 attempts; nine failed exact-support retention. Conditional feature validation, not biological replication.',fontsize=6.8)
    fig.tight_layout(rect=[0,.06,1,1])
    for ext in ['png','pdf','svg']:fig.savefig(OUT/f'FigureS_conditional_gene_holdout.{ext}',dpi=300)
    plt.close(fig)
    print('Unified Figure1D and all-root matched comparison exported',flush=True)

if __name__=='__main__':main()
