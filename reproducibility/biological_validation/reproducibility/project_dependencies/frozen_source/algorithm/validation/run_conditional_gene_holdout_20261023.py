"""Prospectively specified, conditional gene-holdout construction audit.

Roots, metacells and memberships are supplied inputs inherited from P6. This
does not remove upstream feature use and is not an independent biological assay.
No old decision is overwritten and no new algorithm is selected on test scores.
"""
from __future__ import annotations
import os
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[key]='2'
from pathlib import Path
import hashlib, json, sys
import numpy as np
import pandas as pd
import anndata as ad
import networkx as nx
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import adjusted_rand_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from run_paper_p6_breast_phase_a_no_truth import load_module

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/Controlled_construction_audit_20261023'
P6=ROOT/'outputs/NicheForest_paper_frozen_candidate/P6_frozen_breast'
METHOD=ROOT/'outputs/tme_v7_4_3_3_anchor_bridge_all7/xenium_breast'
BIO=ROOT/'outputs/Manuscript_method_biology_alignment_20261022'
SEEDS=[202610230,202610231,202610232,202610233,202610234]
PROTOCOL={
 'purpose':'Conditional held-out-gene audit of construction, not retrospective replacement of P4/P9',
 'universe':'Exactly 883 unique P6 retained metacells; fixed root-specific node sets, anchors and supplied membership weights',
 'training_genes':'70% of measured genes, uniform random split for each of five fixed seeds',
 'heldout_genes':'Remaining 30%; excluded from new PCA, candidate geometry, branch estimation and tree-edge weighting',
 'comparators':['State-constrained fine constructor','Root-MSF with matched branch count via largest-edge cuts'],
 'candidate_graph':'Rebuilt from training genes and spatial coordinates on the common 883-node universe; identical candidate legality and memberships for both constructions',
 'legacy_edges':'Not reused as extra candidate evidence because they depend on all panel genes',
 'branch_estimator':'Original stable-HVG k-means; complexity penalty 0.25; no parameter search',
 'primary_endpoint':'Held-out-gene prediction R2 using a fixed ridge model of branch-specific quadratic pseudotime, four spatial-block CV folds',
 'secondary_endpoints':['heldout edge roughness','spatial edge length','rooted order correlation across splits','branch ARI across splits'],
 'groups':'4x4 spatial quantile blocks, GroupKFold(4)',
 'prediction_ridge_alpha':10.0,
 'program_selection':'No post hoc choice of favorable pathways for the primary endpoint',
 'promotion_rule':'No automatic promotion. A successor requires identical support, candidate-legal rooted trees, reproducibility, and improvements that do not contradict heldout evidence. Original failed gates remain in force.',
 'dependence_boundary':'Original metacells, roots and memberships were obtained using all genes; this isolates conditional construction only, not end-to-end gene-independent validation.',
 'replication_boundary':'Five feature splits of one section are not five biological replicates',
}

def save(frame,path):frame.to_csv(path,index=False)
def parts_from_tree(g,k,root):
    cut=g.copy()
    ordered=sorted(g.edges(data=True),key=lambda e:(-e[2]['weight'],min(e[:2]),max(e[:2])))
    for u,v,_ in ordered[:max(0,k-1)]:cut.remove_edge(u,v)
    pieces=sorted(nx.connected_components(cut),key=lambda s:(root not in s,min(s)))
    return {node:f'b{j}' for j,s in enumerate(pieces) for node in s}

def evaluate(root_id,method,node_frame,edge_frame,counts,heldout,coords,seed):
    local=node_frame.loc[node_frame.root_id.eq(root_id)].sort_values('node_id')
    ids=local.node_id.to_numpy(int);position={n:i for i,n in enumerate(ids)}
    fr=edge_frame.loc[edge_frame.root_id.eq(root_id)]
    g=nx.Graph();g.add_nodes_from(ids);g.add_edges_from(fr[['source','target']].to_numpy(int))
    if not nx.is_tree(g):raise AssertionError((root_id,method,'not tree'))
    tau=local.pseudotime.to_numpy(float)
    labels=pd.Categorical(local.branch_id).codes
    xx=np.column_stack([coords[ids,0],coords[ids,1]])
    bx=pd.qcut(pd.Series(xx[:,0]).rank(method='first'),4,labels=False).to_numpy()
    by=pd.qcut(pd.Series(xx[:,1]).rank(method='first'),4,labels=False).to_numpy()
    blocks=bx*4+by
    design=[]
    for b in np.unique(labels):
        mask=(labels==b).astype(float)
        design.extend([mask,mask*tau,mask*tau*tau])
    design=np.column_stack(design)
    y=np.log1p(np.maximum(counts[ids][:,heldout],0))
    pred=np.empty_like(y)
    for train,test in GroupKFold(n_splits=4).split(design,groups=blocks):
        scaler=StandardScaler().fit(y[train])
        model=Ridge(alpha=10.0).fit(design[train],scaler.transform(y[train]))
        pred[test]=scaler.inverse_transform(model.predict(design[test]))
    sst=((y-y.mean(0))**2).sum(0);valid=sst>1e-10
    r2=1-((y-pred)**2).sum(0)[valid]/sst[valid]
    z=StandardScaler().fit_transform(y)
    ee=fr[['source','target']].to_numpy(int)
    ii=np.array([position[int(u)] for u in ee[:,0]]);jj=np.array([position[int(v)] for v in ee[:,1]])
    rough=((z[ii]-z[jj])**2).mean()
    length=np.linalg.norm(coords[ee[:,0]]-coords[ee[:,1]],axis=1)
    return {'seed':seed,'root_id':root_id,'method':method,'n_nodes':len(ids),'n_branches':len(np.unique(labels)),
            'n_heldout_variable_genes':int(valid.sum()),'heldout_gene_cv_R2_mean':float(r2.mean()),
            'heldout_gene_cv_R2_median':float(np.median(r2)),'heldout_edge_roughness':float(rough),
            'spatial_edge_median_um':float(np.median(length)),'spatial_edge_p95_um':float(np.quantile(length,.95)),
            'candidate_legal':bool(fr.candidate_legal.all()),'rooted_tree':True}

def main():
    OUT.mkdir(exist_ok=True,parents=True)
    protocol_path=OUT/'PROSPECTIVE_CONDITIONAL_PROTOCOL.json'
    if protocol_path.exists():assert json.loads(protocol_path.read_text())==PROTOCOL
    else:protocol_path.write_text(json.dumps(PROTOCOL,indent=2))
    print('Protocol fixed before evaluation:',hashlib.sha256(protocol_path.read_bytes()).hexdigest(),flush=True)
    full=ad.read_h5ad(METHOD/'metacell_adata.h5ad')
    oldnodes=pd.read_csv(P6/'phase_a/T0_STATE_NODE_ASSIGNMENTS.csv')
    universe=sorted(oldnodes.node_id.unique().astype(int))
    meta=full[universe].copy();counts=meta.X.toarray() if hasattr(meta.X,'toarray') else np.asarray(meta.X)
    lookup={old:new for new,old in enumerate(universe)}
    soft=pd.read_csv(P6/'phase_a/P6_FROZEN_SOFT_MEMBERSHIP.csv').set_index('unit_id').reindex(meta.obs_names)
    membership=soft[['R0','R1','R2']].to_numpy(float)
    supports={r:{lookup[int(n)] for n in g.node_id} for r,g in oldnodes.groupby('root_id')}
    roots=[{'root_id':r,'root_pos':i,'root_index':lookup[int(oldnodes.loc[oldnodes.root_id.eq(r)&oldnodes.is_root.astype(str).str.lower().eq('true'),'node_id'].iloc[0])]} for i,r in enumerate(['R0','R1','R2'])]
    model=load_module(ROOT/'algorithm/experimental/final_tree_method_development/diagnose_phase_a_hierarchical_v10.py','conditional_holdout_model')
    coords=np.asarray(meta.obsm['spatial'])
    results=[];outputs={};support_audits=[]
    for seed in SEEDS:
        dest=OUT/str(seed);dest.mkdir(exist_ok=True)
        rng=np.random.default_rng(seed);train=np.sort(rng.choice(meta.n_vars,int(.7*meta.n_vars),replace=False))
        test=np.setdiff1d(np.arange(meta.n_vars),train)
        save(pd.DataFrame({'gene':meta.var_names,'role':np.where(np.isin(np.arange(meta.n_vars),train),'construction','heldout')}),dest/'GENE_SPLIT.csv')
        a=meta[:,train].copy()
        print('Building train-only graph',seed,flush=True)
        geo=model.V2.P.V1.prepare_geometry(a)
        candidates,_,audit=model.V2.P.new_candidates(a,geo)
        cache={r:model.BRANCH.stable_hvg_kmeans(counts[:,train],sorted(supports[r])) for r in supports}
        result=model.construct_variant(a,candidates,candidates.iloc[:0].copy(),membership,roots,supports,cache,
                                      (audit['bridge_expression_guard_q95'],audit['bridge_spatial_guard_q975']),
                                      'hierarchical_branch_program_state_fine')
        for key in ['nodes','edges','backbone','branch_models']:
            save(result[key],dest/f'StateConstrained_{key}.csv')
        comparable=[]
        for r in supports:
            kept=result['nodes'].loc[result['nodes'].root_id.eq(r),'node_id'].nunique()
            support_audits.append({'seed':seed,'root_id':r,'required_n':len(supports[r]),'retained_n':kept,
                                   'same_support':kept==len(supports[r]),'comparison_executed':False})
            if kept==len(supports[r]):comparable.append(r)
        save(pd.DataFrame(support_audits),OUT/'SUPPORT_RETENTION_AUDIT.csv')
        # A failed fixed-support criterion is an outcome, not an excuse to
        # silently shrink the cohort or change the protocol. Keep it in the denominator.
        # Same eligible candidate pool, same root memberships and same nodes.
        baseline_nodes=[];baseline_edges=[]
        pool=model.topology_candidate(candidates.loc[candidates.trajectory_edge_eligible.astype(bool)],candidates.iloc[:0].copy())
        for root in roots:
            r=root['root_id'];pos=root['root_pos'];anchor=root['root_index']
            if r not in comparable:continue
            root_pool,accepted,_,_=model.guarded_root_connectors(
                candidates,pool,sorted(supports[r]),anchor,membership[:,pos],
                audit['bridge_expression_guard_q95'],audit['bridge_spatial_guard_q975'])
            assert set(accepted)==supports[r]
            g=model.V2.P.V1.graph_for_support(root_pool,supports[r],membership[:,pos])
            # Audit exact edge-cost equality with the selected state-constrained graph.
            for row in result['edges'].loc[result['edges'].root_id.eq(r)].itertuples():
                u,v=int(row.source),int(row.target)
                assert g.has_edge(u,v) and abs(g[u][v]['weight']-float(row.edge_cost))<1e-10
            if not nx.is_connected(g):raise AssertionError('Baseline candidate support is disconnected')
            tree=nx.minimum_spanning_tree(g,weight='weight')
            tau,comp=model.V2.P.V1.rooted_tau(tree,anchor,membership[:,pos])
            k=len(set(result['nodes'].loc[result['nodes'].root_id.eq(r),'branch_id']))
            branches=parts_from_tree(tree,k,anchor)
            for n in sorted(tree):baseline_nodes.append({'root_id':r,'node_id':n,'unit_id':str(meta.obs_names[n]),'pseudotime':tau[n],'branch_id':f'{r}_{branches[n]}','is_root':n==anchor})
            for u,v,e in tree.edges(data=True):baseline_edges.append({'root_id':r,'source':u,'target':v,'edge_cost':e['weight'],'candidate_legal':True})
        bn=pd.DataFrame(baseline_nodes);be=pd.DataFrame(baseline_edges)
        save(bn,dest/'RootMSF_nodes.csv');save(be,dest/'RootMSF_edges.csv')
        for name,nn,ee in [('StateConstrained',result['nodes'],result['edges']),('RootMSF_matched_k',bn,be)]:
            for r in comparable:results.append(evaluate(r,name,nn,ee,counts,test,coords,seed))
            outputs[(seed,name)]=nn
        for row in support_audits:
            if row['seed']==seed and row['root_id'] in comparable:row['comparison_executed']=True
        save(pd.DataFrame(support_audits),OUT/'SUPPORT_RETENTION_AUDIT.csv')
        save(pd.DataFrame(results),OUT/'HELDOUT_CONSTRUCTION_METRICS.csv')
        print('Finished',seed,flush=True)
    stability=[]
    for i,seed in enumerate(SEEDS):
        for other in SEEDS[i+1:]:
            for method in ['StateConstrained','RootMSF_matched_k']:
                for r in supports:
                    aa=outputs[(seed,method)].query('root_id==@r').set_index('unit_id').sort_index()
                    bb=outputs[(other,method)].query('root_id==@r').set_index('unit_id').reindex(aa.index)
                    if len(aa)<2 or bb.pseudotime.isna().any():continue
                    stability.append({'seed_a':seed,'seed_b':other,'method':method,'root_id':r,
                                      'branch_ARI':float(adjusted_rand_score(aa.branch_id,bb.branch_id)),
                                      'pseudotime_rank_rho':float(spearmanr(aa.pseudotime,bb.pseudotime).statistic)})
    save(pd.DataFrame(stability),OUT/'FEATURE_SPLIT_STABILITY.csv')
    df=pd.DataFrame(results)
    nn=df.query("method=='StateConstrained'").set_index(['seed','root_id'])
    bb=df.query("method=='RootMSF_matched_k'").set_index(['seed','root_id'])
    delta=nn[['heldout_gene_cv_R2_mean','heldout_edge_roughness','spatial_edge_median_um']]-bb[['heldout_gene_cv_R2_mean','heldout_edge_roughness','spatial_edge_median_um']]
    delta.to_csv(OUT/'PAIRED_CONSTRUCTION_DIFFERENCES.csv')
    summary={'complete':True,'n_feature_splits':5,'n_roots':3,'n_comparisons':len(delta),
             'fixed_support_failures':int((~pd.DataFrame(support_audits).same_support).sum()),
             'total_attempted_root_splits':15,
             'mean_R2_delta':float(delta.heldout_gene_cv_R2_mean.mean()),'n_positive_R2':int((delta.heldout_gene_cv_R2_mean>0).sum()),
             'mean_roughness_delta':float(delta.heldout_edge_roughness.mean()),
             'original_P6_modified':False,'successor_promoted':False,
             'interpretation':'Conditional construction evidence; no biological ancestry truth and no old gate override'}
    (OUT/'RESULT_SUMMARY.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=2):main()
