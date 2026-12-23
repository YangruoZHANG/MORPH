"""Matched metacell, root and support comparisons with native public methods.

The primary comparison supplies the same roots to every method. CellRank uses
a documented DPT pseudotime kernel (no velocity is available). It is not
presented as an autonomous root-discovery result. Existing native CytoTRACE
root-finding results remain a separately labeled exploratory analysis.
"""
from __future__ import annotations
import os
os.environ['NUMBA_DISABLE_JIT']='1'
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[key]='2'
from pathlib import Path
import sys,json,traceback,hashlib,argparse,time
import numpy as np
import pandas as pd
import anndata as ad
import networkx as nx
from scipy import sparse
from scipy.sparse.csgraph import dijkstra,connected_components
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[2]
P6=ROOT/'outputs/NicheForest_paper_frozen_candidate/P6_frozen_breast'
OUT=ROOT/'outputs/Matched_metacell_baselines_20261023'
BIO=ROOT/'outputs/Manuscript_method_biology_alignment_20261022'
SEEDS=[202610230,202610231,202610232]
PROTOCOL={
 'comparison':'Conditional on identical P6 supplied roots and root-specific metacell support; no raw-cell subsampling',
 'n_root_supports':{'R0':202,'R1':724,'R2':51},'n_unique_metacells':883,
 'same_root_anchors':{'R0':'MC1011','R1':'MC0241','R2':'MC2015'},
 'features':'313 measured genes, common log1p and standardized PCA20 fit on all 5405 original metacells with seed20260809 as in P6 geometry',
 'spatial_input':'Not supplied to external inference; preserved for projection and descriptive audits',
 'neighbors':'Native Gaussian expression connectivity, exact sklearn kNN, k=30 (or n-1)',
 'methods':['CellRank (DPT PseudotimeKernel)','PAGA+DPT','Palantir'],
 'CellRank':'0.8 soft DPT PseudotimeKernel + 0.2 ConnectivityKernel; GPCCA Schur12; macrostates minChi[3,8]; terminal stability>=0.96, no forced minimum terminal count',
 'PAGA':'Leiden resolution0.7 and native PAGA connectivities_tree; expression-neighbor paths constrained to adjacent PAGA groups',
 'Palantir':'Native diffusion maps; early_cell fixed to the supplied root with use_early_cell_as_start=True; up to500 waypoints; native terminal selection',
 'repeats':SEEDS,'primary_display_seed':SEEDS[0],
 'no_selection':'Display seed chosen before fit, not by plot appearance or scores; failures remain visible in status table',
 'evaluations':['exact input/root identity','inference completion','method-specific pseudotime stability','path spatial geometry','program/identity descriptions'],
 'biological_accuracy':'No lineage ground truth; spatial length and marker transitions are descriptive, not biological accuracy metrics',
 'root_discovery':'Not evaluated here. Existing independently inferred CellRank CytoTRACE roots are a separate task and must not be relabeled as supplied-root results',
 'plotting':'Original native path nodes and coordinates retained; no spline or synthetic displacement',
 'primary_object_unchanged':'No external method output changes P6, membership, enrichment, or chosen root',
}

def write_json(p,obj):p.write_text(json.dumps(obj,indent=2,default=str),encoding='utf-8')
def paths(graph,anchor,targets):
    distance,previous=dijkstra(graph,directed=True,indices=anchor,return_predecessors=True)
    out=[]
    for target in targets:
        if target==anchor or not np.isfinite(distance[target]):continue
        route=[int(target)]
        for _ in range(graph.shape[0]):
            if route[-1]==anchor:break
            prev=int(previous[route[-1]])
            if prev<0:break
            route.append(prev)
        if route[-1]==anchor:out.append(route[::-1])
    return out

def graph(a,transition=None):
    if transition is None:
        g=a.obsp['distances'].tocsr().copy().maximum(a.obsp['distances'].T);g.data=np.maximum(g.data,1e-6)
    else:
        g=transition.tocsr().copy();g.setdiag(0);g.eliminate_zeros();g.data=-np.log(np.clip(g.data,1e-12,1-1e-12))
    return g

def export(a,root_id,method,tau,routes,dest,seed,extra):
    cells=pd.DataFrame({'unit_id':a.obs_names,'node_id':a.obs.node_id.to_numpy(int),'pseudotime':tau,
                        'spatial_x':a.obsm['spatial'][:,0],'spatial_y':a.obsm['spatial'][:,1]})
    cells.to_csv(dest/f'{method}_nodes.csv',index=False)
    rows=[]
    for pathid,route in enumerate(routes):
        for order,(u,v) in enumerate(zip(route[:-1],route[1:])):
            rows.append({'path_id':pathid,'order':order,'source':int(a.obs.node_id.iloc[u]),'target':int(a.obs.node_id.iloc[v]),
                         'unit_source':a.obs_names[u],'unit_target':a.obs_names[v],
                         'spatial_length_um':float(np.linalg.norm(a.obsm['spatial'][u]-a.obsm['spatial'][v])),
                         'delta_pseudotime':float(tau[v]-tau[u])})
    edges=pd.DataFrame(rows,columns=['path_id','order','source','target','unit_source','unit_target','spatial_length_um','delta_pseudotime'])
    edges.to_csv(dest/f'{method}_path_edges.csv',index=False)
    rootidx=int(a.uns['iroot'])
    # Pseudotime and path adapters may differ; neither root nor direction is silently moved.
    status={'root_id':root_id,'method':method,'seed':seed,'n_metacells':a.n_obs,'n_paths':len(routes),'n_display_edges':len(edges),
            'root_unit_id':str(a.obs_names[rootidx]),'root_tau':float(tau[rootidx]),'root_is_minimum_tau':bool(tau[rootidx]<=np.nanmin(tau)+1e-8),
            'all_finite_tau':bool(np.isfinite(tau).all()),'status':'completed',
            'median_path_edge_um':float(edges.spatial_length_um.median()) if len(edges) else None,
            'fraction_path_steps_decreasing_tau':float((edges.delta_pseudotime<-1e-8).mean()) if len(edges) else None,
            **extra}
    write_json(dest/f'{method}_status.json',status)
    return status

def fit(a,r,seed,dest):
    print('Import Scanpy',r,seed,flush=True)
    import scanpy as sc
    import cellrank as cr
    import palantir
    from cellrank.kernels import PseudotimeKernel,ConnectivityKernel
    from cellrank.estimators import GPCCA
    print('Neighbors',r,seed,flush=True)
    sc.pp.neighbors(a,n_neighbors=min(30,a.n_obs-1),n_pcs=20,random_state=seed,transformer='sklearn',method='gauss')
    if connected_components(a.obsp['connectivities'],directed=False)[0]!=1:raise ValueError('Expression graph is disconnected; no artificial bridge added')
    root=int(a.uns['iroot']);statuses=[]
    print('DPT',r,seed,flush=True)
    sc.tl.diffmap(a,n_comps=min(15,a.n_obs-2),random_state=seed)
    sc.tl.dpt(a,n_dcs=min(10,a.n_obs-3))
    pt=a.obs.dpt_pseudotime.to_numpy(float)
    # Every algorithm gets the same nodes, root and expression features.
    try:
        print('CellRank',r,seed,flush=True)
        pk=PseudotimeKernel(a,time_key='dpt_pseudotime').compute_transition_matrix(threshold_scheme='soft',nu=.5,n_jobs=1,show_progress_bar=False)
        ck=ConnectivityKernel(a).compute_transition_matrix()
        kernel=.8*pk+.2*ck
        sparse.save_npz(dest/'CellRank_transition_matrix.npz',kernel.transition_matrix)
        est=GPCCA(kernel);est.compute_schur(n_components=min(12,a.n_obs-2),method='brandts')
        est.compute_macrostates(n_states=[3,min(8,a.n_obs//5)],n_cells=min(15,max(2,a.n_obs//10)))
        est.predict_terminal_states(method='stability',stability_threshold=.96,n_cells=min(15,max(2,a.n_obs//10)),allow_overlap=False)
        targets=[]
        for terminal in est.terminal_states.cat.categories:
            ids=np.flatnonzero(est.terminal_states.eq(terminal).to_numpy())
            if len(ids):targets.append(int(ids[np.argmax(np.asarray(est.macrostates_memberships)[ids].max(axis=1))]))
        routes=paths(graph(a,kernel.transition_matrix),root,targets)
        statuses.append(export(a,r,'CellRank_DPT',pt,routes,dest,seed,{'kernel':'PseudotimeKernel based on supplied-root DPT','n_terminal_states':len(targets),'n_macrostates':est.macrostates_memberships.shape[1]}))
    except Exception as exc:
        (dest/'CellRank_FAILURE.txt').write_text(traceback.format_exc())
        statuses.append({'root_id':r,'seed':seed,'method':'CellRank_DPT','status':'failed','reason':str(exc)})
    try:
        print('PAGA',r,seed,flush=True)
        sc.tl.leiden(a,resolution=.7,key_added='matched_leiden',random_state=seed)
        groups=a.obs.matched_leiden.cat.codes.to_numpy();n_groups=a.obs.matched_leiden.cat.categories.size
        if n_groups<2:routes=[]
        else:
            sc.tl.paga(a,groups='matched_leiden')
            conn=a.uns['paga']['connectivities_tree'].tocoo();pg=nx.Graph();pg.add_nodes_from(range(n_groups))
            for u,v,w in zip(conn.row,conn.col,conn.data):pg.add_edge(int(u),int(v),weight=1/max(float(w),1e-8))
            reps=[]
            for group in range(n_groups):
                ids=np.flatnonzero(groups==group);center=a.obsm['X_pca'][ids].mean(0)
                reps.append(int(ids[np.argmin(np.linalg.norm(a.obsm['X_pca'][ids]-center,axis=1))]))
            root_group=int(groups[root]);routes=[]
            for leaf in pg:
                if pg.degree(leaf)!=1 or leaf==root_group or not nx.has_path(pg,root_group,leaf):continue
                grouppath=nx.shortest_path(pg,root_group,leaf,weight='weight');representatives=[root]+[reps[g] for g in grouppath[1:]]
                route=[]
                for u,v in zip(representatives[:-1],representatives[1:]):
                    allowed=(groups==groups[u])|(groups==groups[v]);gg=graph(a).tolil();gg[~allowed,:]=0;gg[:,~allowed]=0
                    section=paths(gg.tocsr(),u,[v])
                    if not section:raise ValueError('PAGA neighbor realization missing, no invented connection')
                    route.extend(section[0] if not route else section[0][1:])
                if route:routes.append(route)
            sparse.save_npz(dest/'PAGA_connectivities.npz',a.uns['paga']['connectivities'])
        statuses.append(export(a,r,'PAGA_DPT',pt,routes,dest,seed,{'n_PAGA_groups':n_groups,'adapter':'native PAGA tree realized on adjacent-cluster expression-neighbor paths'}))
    except Exception as exc:
        (dest/'PAGA_FAILURE.txt').write_text(traceback.format_exc())
        statuses.append({'root_id':r,'seed':seed,'method':'PAGA_DPT','status':'failed','reason':str(exc)})
    try:
        print('Palantir',r,seed,flush=True)
        palantir.utils.run_diffusion_maps(a,n_components=min(10,a.n_obs-3),knn=min(30,a.n_obs-1),seed=seed)
        palantir.utils.determine_multiscale_space(a)
        result=palantir.core.run_palantir(a,early_cell=str(a.obs_names[root]),num_waypoints=min(500,a.n_obs),knn=min(30,a.n_obs-1),
                                         n_jobs=1,seed=seed,use_early_cell_as_start=True)
        tau=result.pseudotime.reindex(a.obs_names).to_numpy(float)
        targets=[a.obs_names.get_loc(str(x)) for x in result.branch_probs.columns]
        routes=paths(graph(a),root,targets)
        result.branch_probs.to_csv(dest/'Palantir_fate_probabilities.csv')
        statuses.append(export(a,r,'Palantir',tau,routes,dest,seed,{'n_terminal_states':len(targets),'use_early_cell_as_start':True}))
    except Exception as exc:
        (dest/'Palantir_FAILURE.txt').write_text(traceback.format_exc())
        statuses.append({'root_id':r,'seed':seed,'method':'Palantir','status':'failed','reason':str(exc)})
    a.write_h5ad(dest/'INFERENCE_INPUT_AND_NATIVE_RESULTS.h5ad',compression='gzip')
    write_json(dest/'STATUS.json',statuses)
    return statuses

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--root',choices=['R0','R1','R2']);parser.add_argument('--seed',type=int);args=parser.parse_args()
    OUT.mkdir(exist_ok=True,parents=True)
    p=OUT/'PROSPECTIVE_MATCHED_PROTOCOL.json'
    if p.exists():assert json.loads(p.read_text())==PROTOCOL
    else:write_json(p,PROTOCOL)
    full=ad.read_h5ad(ROOT/'outputs/tme_v7_4_3_3_anchor_bridge_all7/xenium_breast/metacell_adata.h5ad')
    x=full.X.toarray() if sparse.issparse(full.X) else np.asarray(full.X)
    pcs=StandardScaler().fit_transform(PCA(n_components=20,random_state=20260809).fit_transform(StandardScaler().fit_transform(np.log1p(np.maximum(x,0)))))
    nodes=pd.read_csv(P6/'phase_a/T0_STATE_NODE_ASSIGNMENTS.csv');statuses=[]
    for seed in ([args.seed] if args.seed else SEEDS):
        for r in ([args.root] if args.root else ['R0','R1','R2']):
            local=nodes.loc[nodes.root_id.eq(r)].sort_values('node_id');ids=local.node_id.to_numpy(int)
            rootunit=local.loc[local.is_root.astype(str).str.lower().eq('true'),'unit_id'].iloc[0]
            a=full[ids].copy();a.obs['node_id']=ids;a.X=np.log1p(np.maximum(x[ids],0));a.obsm['X_pca']=pcs[ids]
            a.uns['iroot']=int(a.obs_names.get_loc(rootunit))
            dest=OUT/str(seed)/r;dest.mkdir(exist_ok=True,parents=True)
            identity=pd.DataFrame({'unit_id':a.obs_names,'node_id':ids,'is_root':a.obs_names==rootunit})
            identity.to_csv(dest/'EXACT_INPUT_AND_ROOT.csv',index=False)
            if (dest/'STATUS.json').exists():statuses.extend(json.loads((dest/'STATUS.json').read_text()));continue
            try:statuses.extend(fit(a,r,seed,dest))
            except Exception as exc:
                (dest/'INPUT_FAILURE.txt').write_text(traceback.format_exc())
                statuses.append({'root_id':r,'seed':seed,'method':'all','status':'failed','reason':str(exc)})
            pd.DataFrame(statuses).to_csv(OUT/'MATCHED_METHOD_STATUS.csv',index=False)
    pd.DataFrame(statuses).to_csv(OUT/'MATCHED_METHOD_STATUS.csv',index=False)
    print('Finished matched metacell experiment',flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=2):main()
