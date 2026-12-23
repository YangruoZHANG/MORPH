"""Gene-heldout, source-ablated T0 -> T1 parent replacement diagnostic.

Discovery event selection used the existing section; leave-gene-out outcomes
are therefore development sensitivities, not untouched confirmation. Requires
positive absolute spatial-CV R2 before testing any discovered relation.
"""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[key]='2'
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
import networkx as nx
import anndata as ad
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import Ridge
from scipy import sparse
from rebuild_local_multiroot_forest_20261023 import ROOT
from root_region_state_forest_v5_20261023 import root_graphs

SRC=ROOT/'outputs/Count_aware_state_forest_v6_20261023'
CTX=ROOT/'outputs/External_field_coupling_v7_20261023'
OUT=ROOT/'outputs/Coupled_parent_replacement_v8_20261023'
PROTOCOL={
 'status':'Development sensitivity; not an independently confirmed biological interaction',
 'eligibility':'v7 predictive gate AND context spatial-CV R2 > 0. Negative absolute-R2 improvements do not qualify.',
 'immutable':'v6 panel-excluded graph, supported nodes, original root-region seeds and canonical locations',
 'order':'Orient every eligible edge by increasing T0 multisource distance. T0 shortest-path forest is recoverable at coupling=0.',
 'model':'For each withheld response gene, fit intrinsic-only and intrinsic+source-field ridge models on the remaining panel genes, with spatial-block out-of-fold predictions.',
 'residual_transition':'c1(u,v)=c0(u,v)+0.2*median(c0)*((r1(v)-r1(u))/sd(r0))^2+0.02*median(c0)*I(edge not in T0); r1=y_train-OOF_full_prediction. Source-ablated comparator substitutes r0=y_train-OOF_intrinsic_prediction.',
 'optimization':'Multisource shortest paths on the fixed T0-ordered DAG. Keep all nodes and the same seed set; edge replacement, not pruning.',
 'evaluation':'Withheld response-gene squared edge jumps, averaged per node to reduce degree/hub confounding. Compare T1 with both T0 and the identical response-informed source-ablated refinement.',
 'controls':'25 fixed within-spatial-quantile-block permutations of the source exposure; refit out-of-fold models and rebuild complete T1 in each null case.',
 'acceptance':'Need >=70% genes with lower heldout jump versus T0 and source-ablated reconstruction; pooled spatial-block bootstrap 95% lower CI above zero for both contrasts; candidate legality, forest, same nodes/seeds and genuine added+removed edges.',
 'selection_boundary':'The event was discovered with the full panel on this section. These are sensitivity/ablation results, not a fully nested post-selection p value or independent confirmation.',
 'safety':'No event or T1 is forced; no original release artifacts are overwritten',
 'seed':202610277}


def predict(features,y,groups):
    out=np.zeros(len(y))
    for train,test in GroupKFold(4).split(features,groups=groups):
        sx=StandardScaler().fit(features[train]);sy=StandardScaler().fit(y[train,None])
        m=Ridge(alpha=10).fit(sx.transform(features[train]),sy.transform(y[train,None]).ravel())
        out[test]=sy.inverse_transform(m.predict(sx.transform(features[test]))[:,None]).ravel()
    return out


def refine(graph,nodes,seeds,depth,t0_edges,residual,scale):
    # Monotone DAG ordering prevents topology changes from inventing reversed time.
    ids=sorted(nodes,key=lambda i:(depth[i],int(i)))
    median=np.median([e['weight'] for _,_,e in graph.edges(data=True)])
    predecessors={v:[] for v in ids}
    for u,v,data in graph.edges(data=True):
        if depth[u]>depth[v]:u,v=v,u
        if depth[u]==depth[v]:continue
        cost=data['weight']+.2*median*((residual[v]-residual[u])/max(scale,1e-8))**2
        cost+=.02*median*(tuple(sorted((u,v))) not in t0_edges)
        predecessors[v].append((u,float(cost)))
    distance={v:0. for v in seeds};parent={};edgecost={}
    for v in ids:
        if v in seeds:continue
        options=[(distance[u]+c,u,c) for u,c in predecessors[v] if u in distance]
        assert options,('node lost',v)
        d,u,c=min(options);distance[v]=d;parent[v]=u;edgecost[u,v]=c
    tree=nx.DiGraph();tree.add_nodes_from(ids)
    tree.add_edges_from((u,v,{'weight':edgecost[u,v]}) for v,u in parent.items())
    assert nx.is_forest(tree.to_undirected()) and nx.is_directed_acyclic_graph(tree)
    assert {v for v in tree if tree.in_degree(v)==0}==set(seeds)
    assert all(graph.has_edge(u,v) for u,v in tree.edges)
    return tree,distance


def node_jump(tree,values,ids):
    total={i:0. for i in ids};degree={i:0 for i in ids}
    for u,v in tree.edges:
        value=(values[u]-values[v])**2
        total[u]+=value;total[v]+=value;degree[u]+=1;degree[v]+=1
    return np.array([total[i]/degree[i] if degree[i] else np.nan for i in ids])


def ci_by_spatial_blocks(values,xy):
    _,group=np.unique(np.floor(xy/500).astype(int),axis=0,return_inverse=True)
    block=[values[group==b] for b in np.unique(group)]
    rng=np.random.default_rng(202610277);means=[]
    for _ in range(2000):
        selected=rng.integers(0,len(block),len(block))
        means.append(float(np.nanmean(np.concatenate([block[j] for j in selected]))))
    return np.nanquantile(means,[.025,.975]).tolist()


def main():
    OUT.mkdir(exist_ok=True,parents=True);pp=OUT/'PROTOCOL.json'
    if pp.exists():assert json.loads(pp.read_text())==PROTOCOL
    else:pp.write_text(json.dumps(PROTOCOL,indent=2))
    print('protocol',hashlib.sha256(pp.read_bytes()).hexdigest(),flush=True)
    tests=pd.read_csv(CTX/'ALL_CONTEXT_TESTS.csv')
    tests['positive_absolute_prediction']=tests.context_CV_R2.gt(0)
    tests['eligible_for_reconstruction']=tests.candidate_relation&tests.positive_absolute_prediction
    tests.to_csv(OUT/'STRICTER_PREDICTIVE_GATE.csv',index=False)
    selected=tests.loc[tests.eligible_for_reconstruction]
    data=ad.read_h5ad(ROOT/'outputs/Local_multiroot_revision_v3_20261023/LOCAL_COUNTS.h5ad');counts=data.X.toarray()
    obs=pd.read_csv(ROOT/'outputs/Local_multiroot_revision_v3_20261023/LOCAL_UNITS.csv').set_index('node_id')
    xy=obs[['spatial_x','spatial_y']].to_numpy();roots=pd.read_csv(ROOT/'outputs/Root_region_state_forest_v5_20261023/CANONICAL_ROOTS.csv')
    cat=pd.read_csv(SRC/'PROGRAM_CATALOG.csv');prediction=pd.read_csv(CTX/'PRIMARY_OUT_OF_FOLD_PREDICTIONS.csv')
    log=np.log1p(counts/np.maximum(counts.sum(1,keepdims=True),1)*1e4);z=np.zeros(log.shape)
    for ident in obs.identity.unique():
        ii=np.flatnonzero(obs.identity.to_numpy()==ident);z[ii]=StandardScaler().fit_transform(log[ii])
    metrics=[];decisions=[];null_rows=[]
    for event_id,event in enumerate(selected.itertuples()):
        folder=OUT/f'event_{event_id:02d}';folder.mkdir(exist_ok=True)
        index=int(cat.index[cat.gene_set.eq(event.program)&cat.family.eq('external_curated')][0])
        record=cat.loc[index];target=[data.var_names.get_loc(g) for g in record.panel_genes.split(';') if g in data.var_names]
        candidates=pd.read_csv(SRC/'leave_panel_out'/f'program_{index:02d}'/'CANDIDATES.csv')
        g=nx.from_pandas_edgelist(candidates,'source','target',edge_attr='weight');g.add_nodes_from(range(len(obs)))
        forests,_=root_graphs(g,obs,roots,150);original=forests[event.root_id,event.identity]
        ids=np.array(original['nodes']);depth=original['distance'];seeds=original['seeds'];graph=g.subgraph(ids).copy()
        t0=original['tree'];t0_edges={tuple(sorted(e)) for e in t0.edges}
        tau=np.array([depth[i] for i in ids]);tau/=max(tau) or 1
        ix=np.setdiff1d(np.arange(data.n_vars),target)
        pc=PCA(5,random_state=42).fit_transform(StandardScaler().fit_transform(log[:,ix]))
        coords=xy[ids];bx=pd.qcut(pd.Series(coords[:,0]).rank(method='first'),4,labels=False).to_numpy()
        by=pd.qcut(pd.Series(coords[:,1]).rank(method='first'),4,labels=False).to_numpy();groups=bx*4+by
        centers=np.array([(x,y) for x in np.linspace(0,5500,3) for y in np.linspace(0,5500,3)])
        rbf=np.exp(-((coords[:,None,:]-centers)**2).sum(2)/(2*1200**2))
        # Add the original T-cell source-population density as a precomputed
        # exposure-independent nuisance from raw annotations.
        from scipy.spatial import cKDTree
        cells=pd.read_csv(ROOT/'outputs/Manuscript_method_biology_alignment_20261022/RAW_CELLS_WITH_PUBLISHED_ANNOTATIONS.csv')
        dd=cKDTree(coords).sparse_distance_matrix(cKDTree(cells[['spatial_x','spatial_y']].to_numpy()),200,output_type='coo_matrix')
        ww=sparse.csr_matrix((np.exp(-.5*(dd.data/100)**2),(dd.row,dd.col)),shape=dd.shape)
        tmask=cells.published_cell_type.isin(['CD4+_T_Cells','CD8+_T_Cells']).to_numpy()
        density=np.asarray(ww@tmask).ravel()/np.maximum(np.asarray(ww.sum(1)).ravel(),1)
        base=np.column_stack([pc[ids],tau,tau*tau,np.log1p(obs.loc[ids,'n_cells']),np.log1p(counts[ids].sum(1)),coords,rbf,density])
        pred=prediction.loc[prediction.program.eq(event.program)&prediction.root_id.eq(event.root_id)&prediction.identity.eq(event.identity)&prediction.source_field.eq(event.source_field)].set_index('node_id')
        exposure=pred.loc[ids,'exposure'].to_numpy()
        alt=np.column_stack([base,exposure,exposure*tau,exposure*tau*tau])
        all_diffs=[];all_no_source=[];gene_pass=[]
        for heldout in target:
            fitgenes=[i for i in target if i!=heldout];y=z[ids][:,fitgenes].mean(1)
            p0=predict(base,y,groups);p1=predict(alt,y,groups)
            r0=y-p0;r1=y-p1;scale=np.std(r0)
            no_source,_=refine(graph,ids,seeds,depth,t0_edges,dict(zip(ids,r0)),scale)
            t1,d1=refine(graph,ids,seeds,depth,t0_edges,dict(zip(ids,r1)),scale)
            values=dict(zip(ids,z[ids,heldout]))
            j0=node_jump(t0,values,ids);j1=node_jump(t1,values,ids);jn=node_jump(no_source,values,ids)
            diff=j0-j1;extra=jn-j1;all_diffs.append(diff);all_no_source.append(extra)
            e1={tuple(sorted(e)) for e in t1.edges};en={tuple(sorted(e)) for e in no_source.edges}
            row={'event_id':event_id,'withheld_gene':data.var_names[heldout],'n_nodes':len(ids),'n_seeds':len(seeds),
                 'T0_jump':float(np.nanmean(j0)),'T1_jump':float(np.nanmean(j1)),'source_ablated_jump':float(np.nanmean(jn)),
                 'gain_vs_T0':float(np.nanmean(diff)),'gain_vs_source_ablated':float(np.nanmean(extra)),
                 'added_edges':len(e1-t0_edges),'removed_edges':len(t0_edges-e1),'source_specific_changed_edges':len(e1^en)}
            metrics.append(row);gene_pass.append(row['gain_vs_T0']>0 and row['gain_vs_source_ablated']>0)
            pd.DataFrame([{'source':u,'target':v,'weight':e['weight']} for u,v,e in t1.edges(data=True)]).to_csv(folder/f'WITHHELD_{data.var_names[heldout]}_T1_EDGES.csv',index=False)
            print(row,flush=True)
        pooled0=np.nanmean(all_diffs,axis=0);pooledn=np.nanmean(all_no_source,axis=0)
        ci0=ci_by_spatial_blocks(pooled0,coords);cin=ci_by_spatial_blocks(pooledn,coords)
        accepted=np.mean(gene_pass)>=.7 and ci0[0]>0 and cin[0]>0
        # Full-panel fit is serialized as a candidate only, even if sensitivities
        # pass: discovery and heldout-gene sensitivities reuse this section.
        y=z[ids][:,target].mean(1);p0=predict(base,y,groups);p1=predict(alt,y,groups)
        r0=y-p0;r1=y-p1;scale=np.std(r0)
        full,d1=refine(graph,ids,seeds,depth,t0_edges,dict(zip(ids,r1)),scale)
        source_ablated,_=refine(graph,ids,seeds,depth,t0_edges,dict(zip(ids,r0)),scale)
        for label,tree in [('T0',t0),('T1_CANDIDATE',full),('SOURCE_ABLATED',source_ablated)]:
            pd.DataFrame([{'source':u,'target':v,'weight':e['weight']} for u,v,e in tree.edges(data=True)]).to_csv(folder/f'{label}_EDGES.csv',index=False)
        nodes=obs.loc[ids].copy();nodes['tau0']=tau;nodes['tau1_candidate']=[d1[i]/(max(d1.values()) or 1) for i in ids]
        nodes['is_region_seed']=[i in seeds for i in ids];nodes.to_csv(folder/'FIXED_NODES.csv',index_label='node_id')
        null_gains=[]
        for k in range(25):
            rng=np.random.default_rng(202610277+k);permutation=np.arange(len(ids))
            for block in np.unique(groups):
                ii=np.flatnonzero(groups==block);permutation[ii]=rng.permutation(ii)
            ee=exposure[permutation];alt0=np.column_stack([base,ee,ee*tau,ee*tau*tau])
            pp=predict(alt0,y,groups);rr=y-pp
            null_tree,_=refine(graph,ids,seeds,depth,t0_edges,dict(zip(ids,rr)),scale)
            # Same full-panel diagnostic for observed and permuted fields,
            # never substituted for the response-gene-out acceptance gate.
            values=dict(zip(ids,y));observed_jump=node_jump(full,values,ids)
            null_jump=node_jump(null_tree,values,ids)
            null_rows.append({'event_id':event_id,'permutation':k,'observed_minus_null_jump':float(np.nanmean(observed_jump-null_jump)),
                              'null_changed_edges':len({tuple(sorted(e)) for e in null_tree.edges}^t0_edges)})
        decisions.append({'event_id':event_id,'root_id':event.root_id,'identity':event.identity,'program':event.program,'source_field':event.source_field,
                          'gene_sensitivity_pass_fraction':float(np.mean(gene_pass)),'gain_T0_CI95':ci0,'gain_source_ablation_CI95':cin,
                          'development_acceptance_gate':bool(accepted),'promoted':False,
                          'reason':'Needs unseen confirmation and biological interpretation; failed sensitivities imply T1 must not replace T0' if not accepted else 'Development sensitivity pass only; independent confirmation still required'})
    pd.DataFrame(metrics).to_csv(OUT/'ALL_GENE_HELDOUT_REWIRING_TESTS.csv',index=False)
    pd.DataFrame(null_rows).to_csv(OUT/'SOURCE_PERMUTATION_CONTROLS.csv',index=False)
    (OUT/'DECISIONS.json').write_text(json.dumps(decisions,indent=2))
    (OUT/'STATUS.json').write_text(json.dumps({'promoted':False,'n_eligible_events':len(selected),
      'n_development_gates_passed':sum(r['development_acceptance_gate'] for r in decisions),'protected_artifacts_modified':False},indent=2))
    print(json.dumps(decisions,indent=2),flush=True)


if __name__=='__main__':main()
