"""Incremental source-only edge updates with local intervention support.

Corrects the v8 confound: adding the whole response residual changed many
edges even in the source-ablated model. Here only the difference between the
two transition losses enters the cost, and updates outside contact are banned.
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
from scipy.spatial import cKDTree
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from test_coupled_parent_replacement_20261023 import predict,node_jump,ci_by_spatial_blocks
from root_region_state_forest_v5_20261023 import root_graphs
from rebuild_local_multiroot_forest_20261023 import ROOT

OUT=ROOT/'outputs/Incremental_local_rewiring_v9_20261023'
SRC=ROOT/'outputs/Count_aware_state_forest_v6_20261023'
CTX=ROOT/'outputs/External_field_coupling_v7_20261023'
PROTOCOL={
 'status':'New development objective; no automatic result promotion',
 'motivation':'v8 total-residual penalty confounds external-field effects with response-only graph fitting; remove that confound explicitly',
 'event_gate':'v7 candidate AND absolute context spatial-CV R2 > 0, then independently gate each gene-heldout fit on nonnegative prediction and >=3 positive CV folds',
 'loss':'c1=c0*(1+gamma*clip(((r_full[v]-r_full[u])^2-(r_intrinsic[v]-r_intrinsic[u])^2)/var(r_intrinsic),-1,1))+0.02*median(c0)*I(new_edge)',
 'coupling':'gamma=clip(OOF_R2_gain,0,0.2) if OOF_full_R2>0 and >=3/4 positive folds, otherwise zero. No tuning on heldout response-gene outcomes.',
 'contact':'Receiver contact nodes = top quartile of strictly positive measured exposure; >=20 units required; root seed units never reparented',
 'optimization':'T0-distance-ordered candidate DAG; only contact nodes may select a new parent, other nodes retain original parent; same nodes and region seed set. Zero coupling exactly recovers T0.',
 'evaluation':'Leave one response gene out; same degree-balanced edge-jump metric as v8; positive improvement in >=70% measured genes and spatial-block-bootstrap lower CI>0. No acceptance when no real edge replacements occur.',
 'controls':'25 fixed within-spatial-quantile-block source-field permutations; re-fit predictive models and contact support in every null replicate',
 'boundary':'Event discovery reused the breast section. This is development robustness, not independent causal or lineage confirmation.',
 'protected':'No old result, figure, PPTX, manuscript, root finder, scorer or Fig3 modification',
 'seed':202610278}


def incremental(graph,original,r0,r1,ids,exposure,gamma):
    depth=original['distance'];seeds=original['seeds'];t0=original['tree']
    parent0={v:u for u,v in t0.edges};edge0={tuple(sorted(e)) for e in t0.edges}
    positive=exposure[exposure>0]
    contact=set(ids[exposure>=np.quantile(positive,.75)]) if len(positive) else set()
    if len(contact)<20:gamma=0
    if gamma<=0:return t0.copy(),depth.copy(),0,len(contact)
    order=sorted(ids,key=lambda i:(depth[i],int(i)));incoming={i:[] for i in ids}
    median=np.median([e['weight'] for _,_,e in graph.edges(data=True)]);scale=max(np.var(r0),1e-8)
    zero=dict(zip(ids,r0));full=dict(zip(ids,r1))
    for u,v,e in graph.edges(data=True):
        if depth[u]>depth[v]:u,v=v,u
        if depth[u]==depth[v]:continue
        if v not in contact and parent0.get(v)!=u:continue
        delta=((full[v]-full[u])**2-(zero[v]-zero[u])**2)/scale
        weight=e['weight']*(1+gamma*np.clip(delta,-1,1))
        weight+=.02*median*(tuple(sorted((u,v))) not in edge0)
        incoming[v].append((u,float(weight)))
    distances={v:0. for v in seeds};parents={};costs={}
    for v in order:
        if v in seeds:continue
        options=[(distances[u]+c,u,c) for u,c in incoming[v] if u in distances]
        assert options
        d,u,c=min(options);distances[v]=d;parents[v]=u;costs[u,v]=c
    tree=nx.DiGraph();tree.add_nodes_from(ids)
    tree.add_edges_from((u,v,{'weight':costs[u,v]}) for v,u in parents.items())
    assert nx.is_forest(tree.to_undirected()) and nx.is_directed_acyclic_graph(tree)
    assert {v for v in tree if tree.in_degree(v)==0}==set(seeds)
    assert all(graph.has_edge(u,v) for u,v in tree.edges)
    assert all(v in contact for v,u in parents.items() if parent0.get(v)!=u)
    changed=sum(parent0.get(v)!=u for v,u in parents.items())
    return tree,distances,int(changed),len(contact)


def fit_effect(base,exposure,tau,y,groups):
    alt=np.column_stack([base,exposure,exposure*tau,exposure*tau*tau])
    p0=predict(base,y,groups);p1=predict(alt,y,groups)
    error=(y-p0)**2-(y-p1)**2;sst=max(np.mean((y-y.mean())**2),1e-8)
    gain=error.mean()/sst;r2=1-np.mean((y-p1)**2)/sst
    positive=0
    for _,test in GroupKFold(4).split(base,groups=groups):positive+=error[test].mean()>0
    gamma=float(np.clip(gain,0,.2)) if r2>0 and positive>=3 else 0.
    return y-p0,y-p1,gamma,float(gain),float(r2)


def main():
    OUT.mkdir(exist_ok=True,parents=True);pp=OUT/'PROTOCOL.json'
    if pp.exists():assert json.loads(pp.read_text())==PROTOCOL
    else:pp.write_text(json.dumps(PROTOCOL,indent=2))
    print('protocol',hashlib.sha256(pp.read_bytes()).hexdigest(),flush=True)
    tests=pd.read_csv(CTX/'ALL_CONTEXT_TESTS.csv')
    selected=tests.loc[tests.candidate_relation&tests.context_CV_R2.gt(0)]
    data=ad.read_h5ad(ROOT/'outputs/Local_multiroot_revision_v3_20261023/LOCAL_COUNTS.h5ad');counts=data.X.toarray()
    obs=pd.read_csv(ROOT/'outputs/Local_multiroot_revision_v3_20261023/LOCAL_UNITS.csv').set_index('node_id');xy=obs[['spatial_x','spatial_y']].to_numpy()
    roots=pd.read_csv(ROOT/'outputs/Root_region_state_forest_v5_20261023/CANONICAL_ROOTS.csv')
    cat=pd.read_csv(SRC/'PROGRAM_CATALOG.csv');predictions=pd.read_csv(CTX/'PRIMARY_OUT_OF_FOLD_PREDICTIONS.csv')
    log=np.log1p(counts/np.maximum(counts.sum(1,keepdims=True),1)*1e4);z=np.zeros(log.shape)
    for identity in obs.identity.unique():
        ii=np.flatnonzero(obs.identity.to_numpy()==identity);z[ii]=StandardScaler().fit_transform(log[ii])
    cells=pd.read_csv(ROOT/'outputs/Manuscript_method_biology_alignment_20261022/RAW_CELLS_WITH_PUBLISHED_ANNOTATIONS.csv')
    rows=[];nulls=[];decisions=[]
    for event_id,event in enumerate(selected.itertuples()):
        folder=OUT/f'event_{event_id:02d}';folder.mkdir(exist_ok=True)
        index=int(cat.index[cat.family.eq('external_curated')&cat.gene_set.eq(event.program)][0]);record=cat.loc[index]
        target=[data.var_names.get_loc(g) for g in record.panel_genes.split(';') if g in data.var_names]
        cc=pd.read_csv(SRC/'leave_panel_out'/f'program_{index:02d}'/'CANDIDATES.csv')
        g=nx.from_pandas_edgelist(cc,'source','target',edge_attr='weight');g.add_nodes_from(range(len(obs)))
        forests,_=root_graphs(g,obs,roots,150);original=forests[event.root_id,event.identity]
        ids=np.array(original['nodes']);graph=g.subgraph(ids).copy();coords=xy[ids]
        tau=np.array([original['distance'][i] for i in ids]);tau/=max(tau) or 1
        train=np.setdiff1d(np.arange(data.n_vars),target)
        pc=PCA(5,random_state=42).fit_transform(StandardScaler().fit_transform(log[:,train]))
        bx=pd.qcut(pd.Series(coords[:,0]).rank(method='first'),4,labels=False).to_numpy()
        by=pd.qcut(pd.Series(coords[:,1]).rank(method='first'),4,labels=False).to_numpy();groups=bx*4+by
        centers=np.array([(x,y) for x in np.linspace(0,5500,3) for y in np.linspace(0,5500,3)])
        rbf=np.exp(-((coords[:,None,:]-centers)**2).sum(2)/(2*1200**2))
        dd=cKDTree(coords).sparse_distance_matrix(cKDTree(cells[['spatial_x','spatial_y']].to_numpy()),200,output_type='coo_matrix')
        ww=sparse.csr_matrix((np.exp(-.5*(dd.data/100)**2),(dd.row,dd.col)),shape=dd.shape)
        tmask=cells.published_cell_type.isin(['CD4+_T_Cells','CD8+_T_Cells']).to_numpy()
        density=np.asarray(ww@tmask).ravel()/np.maximum(np.asarray(ww.sum(1)).ravel(),1)
        base=np.column_stack([pc[ids],tau,tau*tau,np.log1p(obs.loc[ids,'n_cells']),np.log1p(counts[ids].sum(1)),coords,rbf,density])
        ppred=predictions.loc[predictions.program.eq(event.program)&predictions.root_id.eq(event.root_id)&predictions.identity.eq(event.identity)&predictions.source_field.eq(event.source_field)].set_index('node_id')
        exposure=ppred.loc[ids,'exposure'].to_numpy();diffs=[];passes=[]
        for withheld in target:
            yy=z[ids][:,[i for i in target if i!=withheld]].mean(1)
            r0,r1,gamma,gain,r2=fit_effect(base,exposure,tau,yy,groups)
            tree,distance,changed,ncontact=incremental(graph,original,r0,r1,ids,exposure,gamma)
            # The exact no-source ablation is T0 because the transition-loss
            # difference is zero. Assert this rather than changing an objective.
            ablation,_,na,_=incremental(graph,original,r0,r0,ids,exposure,0)
            assert set(ablation.edges)==set(original['tree'].edges) and na==0
            value=dict(zip(ids,z[ids,withheld]));jump0=node_jump(original['tree'],value,ids);jump1=node_jump(tree,value,ids)
            diff=jump0-jump1;diffs.append(diff);passes.append(np.nanmean(diff)>0 and changed>0)
            row={'event_id':event_id,'withheld_gene':data.var_names[withheld],'coupling_gamma':gamma,
                 'training_panel_CV_gain':gain,'training_panel_context_R2':r2,'contact_nodes':ncontact,
                 'replaced_parents':changed,'heldout_jump_gain':float(np.nanmean(diff))}
            rows.append(row);print(row,flush=True)
            pd.DataFrame([{'source':u,'target':v,'weight':e['weight']} for u,v,e in tree.edges(data=True)]).to_csv(folder/f'WITHHELD_{data.var_names[withheld]}_T1.csv',index=False)
        pooled=np.nanmean(diffs,axis=0);ci=ci_by_spatial_blocks(pooled,coords)
        yy=z[ids][:,target].mean(1);r0,r1,gamma,gain,r2=fit_effect(base,exposure,tau,yy,groups)
        tree,distance,changed,ncontact=incremental(graph,original,r0,r1,ids,exposure,gamma)
        for label,tt in [('T0',original['tree']),('T1_CANDIDATE',tree)]:
            pd.DataFrame([{'source':u,'target':v,'weight':e['weight']} for u,v,e in tt.edges(data=True)]).to_csv(folder/f'{label}_EDGES.csv',index=False)
        nodes=obs.loc[ids].copy();nodes['tau0']=tau;nodes['tau1_candidate']=[distance[i]/(max(distance.values()) or 1) for i in ids]
        nodes['is_region_seed']=[i in original['seeds'] for i in ids];nodes.to_csv(folder/'FIXED_NODES.csv',index_label='node_id')
        for k in range(25):
            rng=np.random.default_rng(202610278+k);perm=np.arange(len(ids))
            for block in np.unique(groups):
                ii=np.flatnonzero(groups==block);perm[ii]=rng.permutation(ii)
            ee=exposure[perm];a,b,gg,_,_=fit_effect(base,ee,tau,yy,groups)
            nulltree,_,nc,_=incremental(graph,original,a,b,ids,ee,gg)
            nulls.append({'event_id':event_id,'permutation':k,'null_gamma':gg,'null_replaced_parents':nc})
        accepted=bool(np.mean(passes)>=.7 and ci[0]>0 and changed>0)
        decisions.append({'event_id':event_id,'root_id':event.root_id,'identity':event.identity,'program':event.program,
                          'source_field':event.source_field,'full_panel_replaced_parents':changed,
                          'positive_gene_fraction':float(np.mean(passes)),'heldout_jump_gain_CI95':ci,
                          'development_gate_pass':accepted,'promoted':False})
    pd.DataFrame(rows).to_csv(OUT/'ALL_GENE_HELDOUT_TESTS.csv',index=False)
    pd.DataFrame(nulls).to_csv(OUT/'SOURCE_PERMUTATION_CONTROLS.csv',index=False)
    (OUT/'DECISIONS.json').write_text(json.dumps(decisions,indent=2))
    (OUT/'STATUS.json').write_text(json.dumps({'promoted':False,'n_events':len(decisions),
      'n_development_gate_passes':sum(r['development_gate_pass'] for r in decisions),'protected_artifacts_modified':False},indent=2))
    print(json.dumps(decisions,indent=2),flush=True)


if __name__=='__main__':main()
