"""Exploratory public-method reconstruction on matched breast lineage cohorts.

No NicheForest root, pseudotime, membership, or graph enters public inference.
CellRank is not a tree method: transition paths below are explicitly a display
adapter. Targeted-panel CytoTRACE is exploratory, not a ground-truth reference.
"""
from __future__ import annotations
import os
os.environ.setdefault('NUMBA_DISABLE_JIT', '1')
os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('MKL_NUM_THREADS', '4')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
from pathlib import Path
import sys, json, traceback, importlib.metadata as metadata, faulthandler
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import dijkstra, connected_components
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
import anndata as ad
import scanpy as sc
import networkx as nx
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'outputs/breast_external_trajectory_comparison_20261021'
sys.path.insert(0, str(ROOT/'algorithm/visualization'))
import preview_angular_all_roots_dualspace_breast as base
import preview_spatial_corridor_biology_all_roots as local
SEED = 20261021
INK = '#18212b'

def save_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str), encoding='utf-8')

def classify(a, key, reference=None):
    """Common normalization within the complete cohort, not per method/path."""
    x = a.X.toarray() if sparse.issparse(a.X) else np.asarray(a.X)
    ref = a if reference is None else reference
    train=ref.X.toarray() if sparse.issparse(ref.X) else np.asarray(ref.X)
    scores=[]
    for name, genes, color in local.PROGRAMS[key]:
        ids=[a.var_names.get_loc(g) for g in genes if g in a.var_names]
        v=x[:,ids]; med=np.median(train[:,ids],axis=0)
        scale=np.quantile(train[:,ids],.75,axis=0)-np.quantile(train[:,ids],.25,axis=0)+.1
        scores.append(np.clip((v-med)/scale,-3,3).mean(axis=1))
    scores=np.column_stack(scores); ordered=np.sort(scores,axis=1)
    calls=np.where((ordered[:,-1]>.25)&(ordered[:,-1]-ordered[:,-2]>.15),
                   scores.argmax(axis=1),len(scores[0]))
    return scores,calls

def paths_to_targets(graph, root, targets):
    dist, pred=dijkstra(graph, directed=True, indices=root, return_predecessors=True)
    paths=[]
    for target in targets:
        if not np.isfinite(dist[target]): continue
        route=[int(target)]
        while route[-1]!=root:
            prev=int(pred[route[-1]])
            if prev<0: break
            route.append(prev)
        if route[-1]==root: paths.append(route[::-1])
    return paths

def weighted_graph(a, transition=None):
    if transition is None:
        g=a.obsp['distances'].tocsr().copy()
        g=g.maximum(g.T);g.data=np.maximum(g.data,1e-6)
    else:
        g=transition.tocsr().copy()
        g.setdiag(0);g.eliminate_zeros()
        # Product-probability path adapter, not a native CellRank tree.
        g.data=-np.log(np.clip(g.data,1e-12,1-1e-12))
    return g

def external_fit(a, folder):
    stack_file=(folder/'runtime_stack.log').open('w',encoding='utf-8')
    faulthandler.dump_traceback_later(60,repeat=True,file=stack_file)
    print('  importing CellRank',flush=True)
    from cellrank.kernels import CytoTRACEKernel, ConnectivityKernel
    from cellrank.estimators import GPCCA
    print('  PCA',flush=True)
    sc.pp.pca(a,n_comps=30,random_state=SEED)
    print('  neighbors',flush=True)
    # Native Scanpy Gaussian connectivities avoid the installed UMAP/Numba
    # import-cache stall. The same graph is used for every public method.
    sc.pp.neighbors(a,n_neighbors=30,n_pcs=30,random_state=SEED,transformer='sklearn',method='gauss')
    # Original detection counts stay in X (log1p preserves zeros), imputation
    # supplies expression for gene-correlate scores as in the official workflow.
    c=a.obsp['connectivities'].tocsr();c=c+sparse.eye(a.n_obs)
    c=sparse.diags(1/np.asarray(c.sum(axis=1)).ravel())@c
    a.layers['imputed']=c@a.X
    print('  native CytoTRACE',flush=True)
    kernel=CytoTRACEKernel(a).compute_cytotrace(layer='imputed')
    print('  transition kernel',flush=True)
    kernel.compute_transition_matrix(threshold_scheme='soft',nu=.5,n_jobs=1,show_progress_bar=False)
    ck=ConnectivityKernel(a).compute_transition_matrix()
    combined=.8*kernel+.2*ck
    sparse.save_npz(folder/'cellrank_transition_matrix.npz',combined.transition_matrix)
    print('  GPCCA Schur',flush=True)
    estimator=GPCCA(combined)
    estimator.compute_schur(n_components=12,method='brandts')
    print('  GPCCA macrostates',flush=True)
    estimator.compute_macrostates(n_states=[3,8],n_cells=15)
    estimator.predict_initial_states(n_states=1,n_cells=15)
    initial=estimator.initial_states.notna().to_numpy()
    # Native initial macrostate -> highest membership representative; no marker
    # or NicheForest anchor used to choose this root.
    probs=np.asarray(estimator.initial_states_probabilities)
    root=int(np.flatnonzero(initial)[np.argmax(probs[initial])])
    estimator.predict_terminal_states(method='stability',stability_threshold=.96,n_cells=15,allow_overlap=False)
    terminal=estimator.terminal_states
    terminal_names=list(terminal.cat.categories)
    targets=[]
    memberships=np.asarray(estimator.macrostates_memberships)
    for name in terminal_names:
        ids=np.flatnonzero((terminal==name).to_numpy())
        if len(ids): targets.append(int(ids[np.argmax(memberships[ids].max(axis=1))]))
    native=dict(root_cell=str(a.obs_names[root]),initial_macrostate=str(estimator.initial_states.iloc[root]),
                root_selection='GPCCA native initial macrostate, maximum initial-state membership',
                terminal_states=terminal_names,terminal_indices=targets,n_macrostates=memberships.shape[1],
                n_initial_states=1,number_of_initial_states='native default of one per prespecified broad lineage cohort',
                terminal_rule='native stability >= 0.96; no minimum count forced',
                macrostate_selection='native GPCCA minChi over [3,4,5,6,7,8]')
    save_json(folder/'cellrank_native_states.json',native)
    a.obs['cr_initial']=estimator.initial_states.astype(str).to_numpy()
    a.obs['cr_terminal']=terminal.astype(str).to_numpy()
    a.obs['cr_initial_probability']=probs
    a.obs['cr_macrostate']=estimator.macrostates.astype(str).to_numpy()
    routes=paths_to_targets(weighted_graph(a,combined.transition_matrix),root,targets)
    result={'CellRank':dict(paths=routes,root=root,time=a.obs.ct_pseudotime.to_numpy(float),
                            adapter='minimum negative-log transition-probability paths to native terminal states')}
    # PAGA and DPT do not independently discover a root. This pipeline explicitly
    # uses the CellRank initial state and does not advertise autonomous PAGA roots.
    print('  PAGA+DPT',flush=True)
    sc.tl.leiden(a,resolution=.7,key_added='public_leiden',random_state=SEED)
    sc.tl.paga(a,groups='public_leiden')
    sc.tl.diffmap(a,n_comps=15,random_state=SEED)
    a.uns['iroot']=root
    sc.tl.dpt(a,n_dcs=10)
    paga=a.uns['paga']['connectivities_tree'].tocoo()
    pg=nx.Graph()
    pg.add_nodes_from(range(a.obs.public_leiden.cat.categories.size))
    for u,v,w in zip(paga.row,paga.col,paga.data): pg.add_edge(int(u),int(v),weight=1/max(float(w),1e-8))
    group=a.obs.public_leiden.cat.codes.to_numpy()
    centroids=[];representatives=[]
    for g in range(pg.number_of_nodes()):
        ids=np.flatnonzero(group==g); center=a.obsm['X_pca'][ids].mean(axis=0)
        representatives.append(int(ids[np.argmin(np.linalg.norm(a.obsm['X_pca'][ids]-center,axis=1))]))
        centroids.append(np.asarray(a.obsm['spatial'])[ids].mean(axis=0))
    rg=int(group[root]); leaves=[g for g in pg if pg.degree[g]==1 and g!=rg and nx.has_path(pg,rg,g)]
    proutes=[]
    for leaf in leaves:
        groups=nx.shortest_path(pg,rg,leaf,weight='weight')
        reps=[root]+[representatives[g] for g in groups[1:]]
        # Full-resolution realization constrained to the ordered PAGA groups.
        route=[]
        for aa,bb in nx.utils.pairwise(reps):
            allowed=(group==group[aa])|(group==group[bb])
            graph=weighted_graph(a).tolil(); graph[~allowed,:]=0; graph[:,~allowed]=0
            sub=paths_to_targets(graph.tocsr(),aa,[bb])
            if sub: route.extend(sub[0] if not route else sub[0][1:])
        if route: proutes.append(route)
    sparse.save_npz(folder/'paga_connectivities.npz',a.uns['paga']['connectivities'])
    result['PAGA+DPT']=dict(paths=proutes,root=root,time=a.obs.dpt_pseudotime.to_numpy(float),
                            adapter='PAGA maximum-spanning cluster tree realized on within/adjacent-cluster kNN paths; CellRank-derived root')
    try:
        print('  Palantir',flush=True)
        import palantir
        palantir.utils.run_diffusion_maps(a,n_components=10,knn=30)
        palantir.utils.determine_multiscale_space(a)
        fit=palantir.core.run_palantir(a,early_cell=str(a.obs_names[root]),num_waypoints=500,knn=30,n_jobs=1,seed=SEED)
        bp=fit.branch_probs
        pt=fit.pseudotime.reindex(a.obs_names).to_numpy(float)
        ends=[a.obs_names.get_loc(str(t)) for t in bp.columns]
        result['Palantir']=dict(paths=paths_to_targets(weighted_graph(a),root,ends),root=root,time=pt,
                                adapter='expression-kNN shortest paths to native Palantir terminals; CellRank-derived root')
        bp.to_csv(folder/'palantir_fate_probabilities.csv')
    except Exception:
        (folder/'palantir_failure.txt').write_text(traceback.format_exc(),encoding='utf-8')
    a.write_h5ad(folder/'public_inference.h5ad',compression='gzip')
    faulthandler.cancel_dump_traceback_later()
    stack_file.close()
    return result

def plot_and_export(a,key,method,result,raw,folder):
    coords=np.asarray(a.obsm['spatial']); routes=result['paths']; root=result['root']
    scores,calls=classify(a,key,reference=raw)
    points=pd.DataFrame({'cell_id':a.obs_names,'node_id':a.obs.node_id.to_numpy(),
                         'spatial_1':coords[:,0],'spatial_2':coords[:,1],
                         'pseudotime':result['time'],'marker_class':calls})
    for i in range(scores.shape[1]):points[f'marker_score_{i}']=scores[:,i]
    safe=method.replace('+','_')
    points.to_csv(folder/f'{safe}_cells.csv',index=False)
    edges=[];lines=[];line_times=[]
    for j,route in enumerate(routes):
        line=coords[route]
        # Preserve spatial turns, root and endpoint. No spline or invented nodes.
        keep=local.rdp(line,115 if key=='C13' else 135)
        lines.append(line[keep])
        line_times.append(np.asarray(result['time'])[np.asarray(route)[keep]])
        for order,(u,v) in enumerate(nx.utils.pairwise(route)):
            edges.append(dict(path_id=j,order=order,u=u,v=v,cell_u=str(a.obs_names[u]),cell_v=str(a.obs_names[v]),
                              node_u=int(a.obs.node_id.iloc[u]),node_v=int(a.obs.node_id.iloc[v]),
                              spatial_length=float(np.linalg.norm(coords[u]-coords[v])),
                              delta_pseudotime=float(result['time'][v]-result['time'][u])))
    pd.DataFrame(edges).to_csv(folder/f'{safe}_path_edges.csv',index=False)
    # Background uses exactly the same full-cohort marker normalization as points.
    # Full raw-cell background is classified directly, rather than inheriting an
    # external model's label or filtering on NicheForest membership.
    rawcoords=np.asarray(raw.obsm['spatial'])
    x=raw.X.toarray() if sparse.issparse(raw.X) else np.asarray(raw.X)
    train=x
    bgscore=[]
    for _,genes,_ in local.PROGRAMS[key]:
        ix=[a.var_names.get_loc(g) for g in genes if g in a.var_names]
        med=np.median(train[:,ix],axis=0);scale=np.quantile(train[:,ix],.75,axis=0)-np.quantile(train[:,ix],.25,axis=0)+.1
        bgscore.append(np.clip((x[:,ix]-med)/scale,-3,3).mean(axis=1))
    bgscore=np.column_stack(bgscore);rank=np.sort(bgscore,axis=1)
    bgcall=np.where((rank[:,-1]>.25)&(rank[:,-1]-rank[:,-2]>.15),bgscore.argmax(axis=1),bgscore.shape[1])
    if lines:
        dist,_=cKDTree(local.sampled_corridor(lines)).query(rawcoords)
        mask=dist<=300
    else: mask=np.ones(raw.n_obs,dtype=bool)
    bg=pd.DataFrame({'cell_id':raw.obs_names[mask],'x':rawcoords[mask,0],'y':rawcoords[mask,1],'marker_class':bgcall[mask]})
    bg.to_csv(folder/f'{safe}_corridor_background.csv.gz',index=False,compression='gzip')
    palette=[x[2] for x in local.PROGRAMS[key]]+['#b7bec7'];labels=[x[0] for x in local.PROGRAMS[key]]+['Unresolved']
    fig,ax=plt.subplots(figsize=(8.3,6.3));fig.subplots_adjust(left=.025,right=.985,bottom=.08,top=.9)
    for k in range(len(palette)):
        b=bg[bg.marker_class==k]
        if len(b):ax.scatter(b.x,b.y,s=1.8,c=palette[k],alpha=.55 if k<len(palette)-1 else .25,linewidths=0,rasterized=True)
    for line,tau in zip(lines,line_times):
        ax.plot(line[:,0],line[:,1],c='white',lw=3.2,zorder=4)
        ax.plot(line[:,0],line[:,1],c=INK,lw=1.6,zorder=5)
        for j,(u,v) in enumerate(nx.utils.pairwise(line)):
            start,end=(v,u) if tau[j+1]<tau[j]-1e-9 else (u,v)
            ax.add_patch(FancyArrowPatch(start+.38*(end-start),start+.68*(end-start),arrowstyle='-|>',mutation_scale=8,lw=1.2,color=INK,zorder=6))
        ax.scatter(*line[-1],s=30,facecolor='white',edgecolor=INK,lw=1.2,zorder=7)
    ax.scatter(*coords[root],marker='*',s=120,c=INK,edgecolor='white',lw=.7,zorder=8)
    # Match the approved Fig1C tissue orientation (y increases upward).
    ax.set_aspect('equal');ax.axis('off')
    ax.set_title(f'{method} | {"Epithelial" if key=="C13" else "Lymphoid"} cohort',loc='left',fontsize=12,fontweight='bold',pad=15)
    present=sorted(bg.marker_class.unique())
    ax.legend(handles=[Line2D([],[],marker='o',ls='',color=palette[k],label=labels[k],markersize=4) for k in present],loc='upper right',fontsize=7,frameon=True,title='Nearby marker programs',title_fontsize=7)
    root_source='frozen NicheForest anchor' if method.startswith('NicheForest') else 'CellRank-derived root'
    fig.text(.025,.035,f'Star: {root_source}; circles: displayed endpoints. Exploratory targeted-panel analysis.',fontsize=7,color='#586675')
    fig.text(.025,.015,'Arrows: increasing method pseudotime; ties use rooted-path order. Lines are projection adapters.',fontsize=7,color='#586675')
    if not routes: ax.text(.5,.5,'No reachable native terminal path',transform=ax.transAxes,ha='center')
    for ext in ['png','pdf','svg']:fig.savefig(folder/f'{safe}_spatial.{ext}',dpi=220)
    plt.close(fig)
    unique={(int(e['u']),int(e['v'])) for e in edges}
    lengths=[np.linalg.norm(coords[u]-coords[v]) for u,v in unique]
    summary=dict(method=method,cohort=key,n_inference_cells=a.n_obs,n_display_paths=len(routes),n_path_edges=len(unique),
                 root_cell=str(a.obs_names[root]),root_metacell=int(a.obs.node_id.iloc[root]),
                 root_program=labels[int(calls[root])],n_corridor_raw_cells=int(mask.sum()),
                 median_spatial_edge_length=float(np.median(lengths)) if lengths else None,
                 path_marker_change_fraction=float(np.mean([calls[u]!=calls[v] for u,v in unique])) if unique else None,
                 adapter=result['adapter'],interpretation='diagnostic, not lineage accuracy')
    save_json(folder/f'{safe}_display.json',summary)
    return summary

def main():
    OUT.mkdir(exist_ok=True,parents=True)
    mpl.rcParams.update({'font.family':'Arial','font.size':8,'pdf.fonttype':42,'svg.fonttype':'none'})
    save_json(OUT/'environment.json',{k:metadata.version(k) for k in ['cellrank','scanpy','palantir','numpy','scipy','anndata','pygpcca']})
    print('Loading original raw breast data',flush=True)
    raw=ad.read_h5ad(base.PROJECT/'NicheForest_v7_4_6_all7_reproduction_bundle/data/raw_h5ad/xenium_breast.h5ad')
    mapping=pd.read_csv(base.FORMAL_DATA/'cell_to_metacell.csv')
    domains=pd.read_csv(base.FORMAL_DATA/'biological_node_domains.csv')
    mapping.cell_name=mapping.cell_name.astype(str)
    meta=mapping.set_index('cell_name').reindex(raw.obs_names.astype(str))
    names=domains.set_index('node_name')
    raw.obs['node_id']=meta.metacell_id.map(names.node_id).to_numpy(int)
    raw.obs['compartment']=meta.metacell_id.map(names.major_compartment).to_numpy(str)
    totals=np.asarray(raw.X.sum(axis=1)).ravel()
    raw.obs['raw_library_size']=totals
    raw.X=(sparse.diags(1e4/np.maximum(totals,1))@raw.X).tocsr().astype(np.float32)
    raw.X.data=np.log1p(raw.X.data)
    summaries=[]
    for name,key,comp in [('epithelial','C13','tumor_epithelial'),('lymphoid','C00','lymphoid')]:
        folder=OUT/name;folder.mkdir(exist_ok=True)
        cohort=raw[raw.obs.compartment==comp].copy()
        rng=np.random.default_rng(SEED);ids=np.sort(rng.choice(cohort.n_obs,min(1800,cohort.n_obs),replace=False))
        a=cohort[ids].copy()
        audit=dict(cohort=name,n_raw_cells=cohort.n_obs,n_sampled=a.n_obs,n_genes=a.n_vars,seed=SEED,
                   sampling='fixed uniform sample without replacement within broad compartment; not NicheForest root membership',
                   targeted_panel=True,velocity_available=False,ground_truth_lineage_available=False,
                   neighbor_graph='Scanpy native Gaussian connectivities, sklearn exact kNN; k=30, PCA=30')
        detected=np.asarray((a.X>0).sum(axis=1)).ravel();depth=a.obs.raw_library_size.to_numpy()
        audit['detected_genes_quantiles']=np.quantile(detected,[0,.25,.5,.75,1]).tolist()
        save_json(folder/'input_audit.json',audit)
        a.write_h5ad(folder/'input_sample.h5ad',compression='gzip')
        print(name,a.shape,'starting native CellRank',flush=True)
        try:
            fit=external_fit(a,folder)
            audit['ct_vs_detected_genes_rho']=float(spearmanr(a.obs.ct_pseudotime,detected).statistic)
            audit['ct_vs_raw_library_size_rho']=float(spearmanr(a.obs.ct_pseudotime,np.asarray(depth).ravel()).statistic)
            save_json(folder/'input_audit.json',audit)
            for method,result in fit.items():
                print(name,method,'paths',len(result['paths']),flush=True)
                summaries.append(plot_and_export(a,key,method,result,cohort,folder))
        except Exception:
            (folder/'RUN_FAILURE.txt').write_text(traceback.format_exc(),encoding='utf-8')
            print(traceback.format_exc(),flush=True)
    pd.DataFrame(summaries).to_csv(OUT/'public_method_diagnostics.csv',index=False)
    print('DONE',len(summaries),'method-cohort outputs',flush=True)

if __name__=='__main__':main()
