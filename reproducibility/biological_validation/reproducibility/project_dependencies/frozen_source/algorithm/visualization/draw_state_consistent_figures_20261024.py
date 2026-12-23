"""Final observed-cell plots. Geometry never enters path selection."""
import os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
os.environ.setdefault('NICHEFOREST_RELEASE',str(ROOT/'outputs/NicheForest_checked_local_state_20261024'))
from draw_research_freeze_20261024 import *
import draw_research_figures24_20261024 as G
BASE=ROOT/'outputs/NicheForest_current_research_freeze_20261024'

def paths(d,rid,identity,max_paths=3,**unused):
    n=d['nodes'].loc[d['nodes'].root_id.eq(rid)&d['nodes'].identity.eq(identity)].set_index('node_id')
    e=d['edges'].loc[d['edges'].root_id.eq(rid)&d['edges'].identity.eq(identity)]
    p=dict(zip(e.target.astype(int),e.source.astype(int)))
    # Most occupied source component first. Within it select a distal path by
    # observed order, then cover the most still-undisplayed actual tree edges.
    # No x/y distance, curvature, desired length, marker label or separation.
    source={};routes={};children=set(e.source.astype(int))
    for v in n.index:
        chain=[];u=int(v)
        while u not in source and u in p: chain.append(u);u=p[u]
        s=source.get(u,u);source[u]=s
        for w in chain:source[w]=s
    mass=pd.Series(source).value_counts().to_dict()
    leaves=[int(v) for v in n.index if v not in children and v in p]
    for tip in leaves:
        route=[tip]
        while route[-1] in p:route.append(p[route[-1]])
        routes[tip]=route[::-1]
    used=set();selected=[]
    for j in range(max_paths):
        if not routes:break
        if j==0:
            tip=max(routes,key=lambda v:(mass[source[v]],n.loc[v,'pseudotime'],-v))
        else:
            tip=max(routes,key=lambda v:(len(set(zip(routes[v][:-1],routes[v][1:]))-used),mass[source[v]],n.loc[v,'pseudotime'],-v))
        route=routes.pop(tip);selected.append(route);used.update(zip(route[:-1],route[1:]))
    return selected

def scale_bar(ax,d):
    xlo,xhi=ax.get_xlim();ylo,yhi=ax.get_ylim()
    x=xlo+.055*(xhi-xlo);y=ylo+.06*(yhi-ylo)
    ax.plot([x,x+1000],[y,y],c=INK,lw=1.2,zorder=20)
    ax.text(x+500,y-.018*(yhi-ylo),'1 mm',ha='center',va='bottom',fontsize=5,color=INK)

def state_panel(ax,d,classes,rid,identity,routes=None,legend=True,full_extent=True):
    if routes is None:routes=paths(d,rid,identity)
    ed=segments(routes);coords=d['model_xy']
    eligible=np.flatnonzero(d['obs'].identity.to_numpy()==identity)
    keep=eligible[corridor_mask(coords[eligible],coords[ed],200)]
    context=np.flatnonzero(corridor_mask(d['spatial'],coords[ed],200))
    ax.scatter(d['spatial'][context,0],d['spatial'][context,1],s=.3,c='#E1E5E8',alpha=.35,lw=0,rasterized=True)
    present=[]
    for c in COLORS:
        selected=keep[classes.display_class.to_numpy()[keep]==c]
        if len(selected):
            present.append(c);ax.scatter(coords[selected,0],coords[selected,1],s=.8,c=COLORS[c],alpha=.8,lw=0,rasterized=True,zorder=2)
    draw_segments(ax,coords,ed,lw=.65)
    root=d['roots'].loc[rid,['x','y']].to_numpy(float)
    ax.scatter(*root,marker='*',s=53,c=INK,edgecolor='white',lw=.5,zorder=10)
    for route in routes:
        ax.scatter(*coords[route[-1]],s=9,facecolor='white',edgecolor=INK,lw=.6,zorder=10)
        ax.scatter(*coords[route[0]],s=6,facecolor='none',edgecolor=ROOTCOL[rid],lw=.5,zorder=9)
        ax.plot([root[0],coords[route[0],0]],[root[1],coords[route[0],1]],ls=':',c='#9AA5AE',lw=.45,zorder=3)
    clean(ax,d['spatial'] if full_extent else np.vstack([coords[keep],root]))
    if full_extent:scale_bar(ax,d)
    if legend:
        ax.legend(handles=[Line2D([],[],marker='o',ls='',ms=3,c=COLORS[c],label=LABELS[c]) for c in present],loc='upper right',fontsize=5.1,frameon=True,facecolor='white',edgecolor='#E2E6EB',framealpha=.96,borderpad=.3,labelspacing=.25,handletextpad=.3)
    return ed,keep

def actual_overview(ax,d,space='spatial'):
    xy=d[space];model=d['model_xy'] if space=='spatial' else d['model_umap']
    ax.scatter(xy[::2,0],xy[::2,1],s=.16,c='#DDE2E6',alpha=.35,lw=0,rasterized=True)
    for rid,identity in CASES:
        n=d['nodes'].loc[d['nodes'].root_id.eq(rid)&d['nodes'].identity.eq(identity)]
        ids=n.node_id.to_numpy(int)
        ax.scatter(model[ids,0],model[ids,1],s=.2,c=ROOTCOL[rid],alpha=.38,lw=0,rasterized=True)
        draw_segments(ax,model,segments(paths(d,rid,identity)),ROOTCOL[rid],.7)
        if space=='spatial':
            root=d['roots'].loc[rid,['x','y']].to_numpy(float);ax.scatter(*root,marker='*',s=47,c=ROOTCOL[rid],edgecolor='white',lw=.4,zorder=10)
        else:
            sources=n.loc[n.is_source_cell.astype(str).str.lower().eq('true'),'node_id'].to_numpy(int)
            ax.scatter(model[sources,0],model[sources,1],s=4,facecolor='none',edgecolor=ROOTCOL[rid],lw=.4,zorder=9)
    clean(ax,xy,space=='spatial')
    if space=='spatial':scale_bar(ax,d)
    ax.legend(handles=[Line2D([],[],color=ROOTCOL[r],lw=1,label=r+' '+t.replace('_',' ')) for r,t in CASES],loc='upper right',fontsize=5.7)

def native_panel(ax,d,classes,method):
    # Preserve all paths from actual native runs. No new terminal selection.
    observed=set();audit=[]
    for rid,identity in CASES:
        e,folder=native_edges(rid,method);ed=e[['source','target']].to_numpy(int)
        eligible=np.flatnonzero(d['obs'].identity.to_numpy()==identity)
        keep=eligible[corridor_mask(d['model_xy'][eligible],d['model_xy'][ed],200)] if len(ed) else np.array([],int)
        for c in COLORS:
            sel=keep[classes.display_class.to_numpy()[keep]==c]
            if len(sel):
                observed.add(c);ax.scatter(d['model_xy'][sel,0],d['model_xy'][sel,1],s=.4,c=COLORS[c],alpha=.66,lw=0,rasterized=True)
        if len(ed):
            forward=e.delta_tau.to_numpy()>0
            draw_segments(ax,d['model_xy'],ed[forward],lw=.6)
            draw_segments(ax,d['model_xy'],ed[~forward],color='#8F9BA5',lw=.6,arrows=False)
        root=d['roots'].loc[rid,['x','y']].to_numpy(float)
        ax.scatter(*root,marker='*',s=40,c=ROOTCOL[rid],edgecolor='white',lw=.4,zorder=10)
        ax.annotate(rid,root,xytext=(3,4),textcoords='offset points',fontsize=5.4,color=ROOTCOL[rid])
        audit.append({'root_id':rid,'method':method,'n_display_edges':len(ed),'n_nonincreasing_native_time_edges':int((e.delta_tau<=0).sum()) if len(e) else 0,'native_input_folder':str(folder)})
    clean(ax,d['spatial']);scale_bar(ax,d)
    # Identity-specific marker palette is identical across C and D.
    ax.legend(handles=[Line2D([],[],marker='o',ls='',ms=2.5,c=COLORS[c],label=LABELS[c]) for c in COLORS if c in observed],loc='upper right',fontsize=4.5,frameon=True,facecolor='white',edgecolor='#E2E6EB',framealpha=.96,borderpad=.2,labelspacing=.2,handletextpad=.25)
    return audit

def figure1(d,classes):
    assets={};source=[];stats=[];nativeaudit=[]
    for j in range(1,4):
        key=f'A{j}';assets[key]=str(OUT/f'panels/Figure1_{key}.png')
        for ext in ['png','pdf','svg']:
            f=BASE/f'panels/Figure1_{key}.{ext}'
            if f.exists():shutil.copy2(f,OUT/'panels'/f.name)
    for j,space in enumerate(['spatial','umap'],1):assets[f'B{j}']=panel_image(f'Figure1_B{j}',lambda ax,s=space:actual_overview(ax,d,s),size=(6.5,4.5))
    for j,(rid,identity) in enumerate(CASES,1):
        routes=paths(d,rid,identity)
        assets[f'C{j}']=panel_image(f'Figure1_C{j}',lambda ax,r=rid,t=identity,p=routes:state_panel(ax,d,classes,r,t,p),size=(5.8,4.5))
        for k,p in enumerate(routes):
            source.extend({'root_id':rid,'identity':identity,'path_id':k,'order':q,'node_id':v,'cell_name':d['obs'].cell_name.iloc[v]} for q,v in enumerate(p))
            ed=segments([p]);length=np.linalg.norm(d['model_xy'][ed[:,1]]-d['model_xy'][ed[:,0]],axis=1)
            stats.append({'root_id':rid,'identity':identity,'path_id':k,'n_actual_edges':len(ed),'projected_total_length_um':float(length.sum()),'projected_endpoint_distance_um':float(np.linalg.norm(d['model_xy'][p[-1]]-d['model_xy'][p[0]])),'largest_expression_edge_projection_um':float(length.max())})
    pd.DataFrame(source).to_csv(OUT/'data/FIG1_REPRESENTATIVE_ACTUAL_PATHS.csv',index=False)
    pd.DataFrame(stats).to_csv(OUT/'evidence/REPRESENTATIVE_PATH_GEOMETRY.csv',index=False)
    (OUT/'evidence/DISPLAY_PATH_PROTOCOL.json').write_text(json.dumps({'selection':'At most3 true source-to-leaf paths. First: largest source component then highest observed order. Next: largest number of uncovered actual edges, then source-component mass/order/cell-ID. No physical geometry or marker class enters selection.','coordinates':'Actual measured cells only. Straight parent edges. No spline, extra waypoint, displaced source, invented cell or post-hoc curvature.','background':'Actual same-identity cells within200um of displayed state edges, classified by the unchanged display-only marker protocol. Gray cells are context. A near-line cell is not asserted to be an inferred ancestor.','spatial_extent':'Identical full-section limits in B1/C/D. Scale bar1000um.','semantics':'State-tree projection into tissue, not continuous physical migration. Canonical regional star and observed source circles are different objects. Dotted reference lines are not inferred edges.','native_time':'Native nonincreasing-time path steps are gray without a direction arrow. Native methods receive identical supplied-root samples; full-data C is not a matched accuracy comparison.'},indent=2))
    for j,m in enumerate(['CellRank_DPT','PAGA_DPT','Palantir'],1):
        assets[f'D{j}']=panel_image(f'Figure1_D{j}',lambda ax,m=m:nativeaudit.extend(native_panel(ax,d,classes,m)),size=(5.8,4.5))
    pd.DataFrame(nativeaudit).to_csv(OUT/'evidence/NATIVE_DISPLAY_AUDIT.csv',index=False)
    rows=[('A','Fixed graph partitions and cell identities',.982,[(f'A{j+1}',t,(.025+j*.323,.765,.305,.175)) for j,t in enumerate(['(1) Tissue graph partitions','(2) Actual-cell expression UMAP','(3) Cell identity composition'])]),
          ('B','Root-conditioned cell-state forests',.73,[('B1','(1) Original tissue coordinates',(.025,.478,.462,.211)),('B2','(2) Same observed paths in expression space',(.515,.478,.46,.211))]),
          ('C','Tissue projections with identity-specific marker states',.447,[(f'C{j+1}',t,(.025+j*.323,.244,.305,.165)) for j,t in enumerate(['(1) R0: resident stromal cells','(2) R1: B cells','(3) R2: malignant epithelial cells'])]),
          ('D','Native-method trajectories in original tissue coordinates',.215,[(f'D{j+1}',t,(.025+j*.323,.035,.305,.143)) for j,t in enumerate(['(1) CellRank (DPT kernel)','(2) PAGA+DPT','(3) Palantir'])])]
    G.plate(1,assets,rows,'Stars: unchanged regional anchors. Lines: observed-cell state edges, not migration. Native methods use common supplied-root subsamples; see matched control.')
    print(pd.DataFrame(stats).to_string(index=False),flush=True)

def figure2(d):
    # Reuse only unchanged support/membership panels. Replace the parent-rule
    # and failed physical-radius panels with actual new evidence.
    assets={f'{r}{j}':str(BASE/f'panels/Figure2_{r}{j}.png') for r in ['A','B'] for j in [1,2,3]}
    for k,v in list(assets.items()):
        target=OUT/'panels'/Path(v).name;shutil.copy2(v,target);assets[k]=str(target)
    a=pd.read_csv(OUT/'forest/STATE_CONSISTENCY_AUDIT.csv')
    def changes(ax):
        a['label']=a.root_id+' '+a.identity.str.replace('_',' ')
        ax.barh(range(len(a)),a.changed_actual_parent_edges/a.n_edges,color=[ROOTCOL[r] for r in a.root_id],height=.65)
        ax.set_yticks(range(len(a)),a.label,fontsize=5.8);ax.invert_yaxis();ax.set_xlim(0,1);ax.set_xlabel('Actual reselected parent edges / all edges');ax.grid(axis='x',alpha=.15)
    assets['C1']=panel_image('Figure2_C1',changes,size=(6,5))
    def molecular(ax):
        a=pd.read_csv(OUT/'evidence/molecule_holdout/PAIRED_EFFECT_SUMMARY.csv')
        ax.barh(range(len(a)),a.program_log_score_gain_per_molecule,color=[ROOTCOL[r] for r in a.root_id],height=.45)
        ax.set_yticks(range(len(a)),a.root_id+' '+a.identity.str.replace('_',' '),fontsize=6)
        ax.set_xlabel('Held-out program log-score gain / molecule')
        ax.grid(axis='x',alpha=.15)
    # Column names are validated against saved source data at generation time.
    assets['C2']=panel_image('Figure2_C2',molecular,size=(5.3,4.3))
    assets['D1']=str(BASE/'panels/Figure2_D1.png')
    def confirmation(ax):
        dec=json.loads((OUT/'evidence/state_parent_independent_confirmation/DECISION.json').read_text())
        mean=dec['mean_state_edge_F1_gain'];lo,hi=dec['paired_stratified_bootstrap95CI']
        ax.errorbar(mean,0,xerr=[[mean-lo],[hi-mean]],fmt='o',color=INK,capsize=4)
        ax.axvline(0,c='#8497AA',ls='--',lw=.8);ax.set_yticks([0],['60 independent synthetic datasets'],fontsize=6);ax.set_ylim(-.6,.6);ax.set_xlabel('State-edge F1 difference');ax.grid(axis='x',alpha=.15)
    assets['D2']=panel_image('Figure2_D2',confirmation,size=(5.5,2.8))
    rows=[('A','Regional support in one actual-cell expression space',.982,[(f'A{j+1}',f'({j+1}) {r}: fixed source region',(.025+j*.323,.77,.305,.165)) for j,r in enumerate(ROOTCOL)]),
          ('B','Soft regional assignment and shared support',.737,[(f'B{j+1}',t,(.025+j*.323,.52,.305,.17)) for j,t in enumerate(['(1) Primary region','(2) Shared support','(3) Membership entropy'])]),
          ('C','State-consistent reconstruction changes actual parent edges',.486,[('C1','(1) All 20 conditional forests',(.025,.255,.475,.186)),('C2','(2) Paired held-out molecular prediction',(.535,.255,.44,.186))]),
          ('D','Independent evidence and cross-tree hypothesis testing',.219,[('D1','(1) No accepted ligand-receptor updates',(.025,.035,.54,.142)),('D2','(2) Independent state-edge confirmation',(.59,.035,.385,.142))])]
    G.plate(2,assets,rows,'C2: three technical molecule splits from one biological section; spatial-block FDR q=0.0001. D2: paired bootstrap 95% CI. Context hypotheses remain uncalled.')

def main():
    setup();d=load();c=marker_classes(d)
    figure1(d,c)
    figure2(d)
    G.draw_local=state_panel
    original_plate=G.plate
    def biological_plate(number,assets,rows,foot):
        rows=[(letter,heading.replace('Local tissue context','Tissue projection'),y,items) for letter,heading,y,items in rows]
        return original_plate(number,assets,rows,'Global program tests use identical order with entire panels withheld. B: ordinary PCA of decile profiles. D: state-tree projections, not migration or path-specific enrichment.')
    G.plate=biological_plate
    G.figure4(d,c)

if __name__=='__main__':main()
