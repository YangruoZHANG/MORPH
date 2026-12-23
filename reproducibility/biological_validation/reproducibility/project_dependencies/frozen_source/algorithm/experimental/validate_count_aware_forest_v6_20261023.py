"""Count-aware revision with leave-entire-panel-out construction validation.

All primary panel tests are retained, including negative results. Full-data
construction and validation-specific constructions are distinctly serialized.
No manuscript artifact is promoted by this script.
"""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[key]='2'
from pathlib import Path
import json
import hashlib
import numpy as np
import pandas as pd
import networkx as nx
import anndata as ad
from scipy.spatial.distance import pdist,squareform
from scipy.stats import rankdata,spearmanr
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from root_region_state_forest_v5_20261023 import root_graphs,partial_ranks,bh,sparse_aggregate
from rebuild_local_multiroot_forest_20261023 import ROOT

OUT=ROOT/'outputs/Count_aware_state_forest_v6_20261023'
SRC=ROOT/'outputs/Local_multiroot_revision_v3_20261023'
OLD=ROOT/'outputs/Root_region_state_forest_v5_20261023'
SEEDS=[202610270,202610271,202610272,202610273,202610274]
PROTOCOL={
 'status':'Exploratory count-aware successor; original failed tests remain unchanged',
 'motivation':'Separate instability from low-count noise, arbitrary 50-gene feature restriction and model-defined spatial source states',
 'fixed_inputs':'Same 1009 identity-pure local units, original fixed spatial roots and 150um multi-source region definitions as v5',
 'identity':'Published CD4/CD8 annotations are explicit inputs, not an independently recovered result',
 'features':'Analytical negative-binomial Pearson residuals of measured counts, theta=100, clipped to sqrt(n); library total and gene frequencies computed on training genes only; PCA15',
 'graph':'Within-identity mutual-30NN, self-scaled expression distance + 0.1*d/(d+350); no physical distance cap and no forced bridges',
 'ordering':'Region-seeded shortest paths on the state graph, then rooted shortest-path forest. Compare multisource-MST path ordering on exactly the same graph and supports.',
 'validation':'All original 43 primary panels; for each panel rebuild residuals, PCA, graph, membership and forests after excluding EVERY measured gene in that panel, not only old non-HVG genes. No graph shared across heldout panels.',
 'validation_scores':'Mean within-identity gene z(logCP10K) over all measured panel genes; partial rank controlling log cell count, log panel depth, x/y; 999 spatial-block residual permutations; BH jointly over every valid root/identity/panel test in the new method, separately report matched MST results; effect>=0.3 and >=0.8 leave-one-gene-out sign agreement',
 'stability':'Five 80% cell subsamples within units, fixed original root seed definitions; compare support Jaccard and order rank correlation to full-data fit for both methods',
 'seed_radius_sensitivity':[100,150,200],
 'reporting':'Full-data and leave-panel-out slopes both reported; do not apply heldout p values to full-data plot slopes; no interpretation of physical movement or cell-type conversion',
 'freezing_boundary':'A valid fine forest and selected significant programs do not prove progenitor identity, stable branch topology or causality. No automatic promotion.',
 'protected':'AMCP, formal scoring, Fig3, P6/P8/P9, current manuscript and deck stay unchanged',
 'seeds':SEEDS}


def graph(counts,xy,identities,genes):
    x=counts[:,genes]
    depth=np.maximum(x.sum(1),1)
    frequency=x.sum(0)/max(x.sum(),1)
    mu=depth[:,None]*frequency[None,:]
    residual=(x-mu)/np.sqrt(np.maximum(mu+mu*mu/100,1e-8))
    residual=np.clip(residual,-np.sqrt(len(x)),np.sqrt(len(x)))
    pc=PCA(min(15,len(genes),len(x)-1),random_state=42).fit_transform(residual)
    ex=squareform(pdist(pc));same=identities[:,None]==identities[None,:]
    admissible=ex.copy();admissible[~same]=np.inf
    nn=np.argsort(admissible,axis=1)[:,1:31]
    mask=np.zeros(ex.shape,bool);mask[np.arange(len(x))[:,None],nn]=True
    a,b=np.where(np.triu(mask&mask.T&same,1))
    sigma=np.maximum(np.take_along_axis(admissible,nn[:,-1:],axis=1).ravel(),1e-8)
    sp=np.linalg.norm(xy[a]-xy[b],axis=1)
    edges=pd.DataFrame({'source':a,'target':b,'weight':ex[a,b]/np.sqrt(sigma[a]*sigma[b])+.1*sp/(sp+350)})
    g=nx.from_pandas_edgelist(edges,'source','target',edge_attr='weight');g.add_nodes_from(range(len(x)))
    return g,edges


def matched_mst(g,result):
    ids=result['nodes'];local=g.subgraph(ids)
    tree=nx.minimum_spanning_tree(local)
    d,paths=nx.multi_source_dijkstra(tree,sorted(result['seeds']),weight='weight')
    # Components without a supported source never entered result['nodes'].
    assert set(d)==set(ids)
    directed=nx.DiGraph();directed.add_nodes_from(ids)
    for v,path in paths.items():
        if len(path)>1:directed.add_edge(path[-2],v,**g[path[-2]][v])
    return {**result,'distance':d,'tree':directed}


def evaluate(key,result,score,z,indices,obs,counts,seed):
    ids=np.array(result['nodes']);tau=np.array([result['distance'][i] for i in ids])
    xy=obs.loc[ids,['spatial_x','spatial_y']].to_numpy()
    cov=np.column_stack([np.log1p(obs.loc[ids,'n_cells']),np.log1p(counts[ids].sum(1)),xy])
    cov=rankdata(cov,axis=0);cov=(cov-cov.mean(0))/np.maximum(cov.std(0),1)
    design=np.column_stack([np.ones(len(ids)),cov])
    a,b,rho=partial_ranks(tau,score[ids],design)
    blocks=(xy[:,0]>np.median(xy[:,0])).astype(int)*2+(xy[:,1]>np.median(xy[:,1])).astype(int)
    rng=np.random.default_rng(seed);null=[]
    for _ in range(999):
        permutation=np.arange(len(ids))
        for block in np.unique(blocks):
            ix=np.flatnonzero(blocks==block);permutation[ix]=rng.permutation(ix)
        trial=a[permutation];trial-=design@np.linalg.lstsq(design,trial,rcond=None)[0]
        null.append(trial@b/max(np.linalg.norm(trial)*np.linalg.norm(b),1e-12))
    p=(1+np.sum(np.abs(null)>=abs(rho)))/1000
    loo=[]
    for ix in indices:
        other=[j for j in indices if j!=ix]
        loo.append(np.sign(partial_ranks(tau,z[ids][:,other].mean(1),design)[2])==np.sign(rho))
    return {'root_id':key[0],'identity':key[1],'n_nodes':len(ids),'partial_rho':float(rho),'spatial_permutation_p':p,
            'leave_one_gene_sign_agreement':float(np.mean(loo))}


def save_forests(results,g,dest,obs):
    dest.mkdir(exist_ok=True,parents=True)
    for key,result in results.items():
        label=key[0]+'_'+key[1].replace('+','').replace('_Cells','')
        for method,item in [('State_SPT',result),('Matched_Root_MSF',matched_mst(g,result))]:
            ids=item['nodes'];nodes=obs.loc[ids].copy()
            d=np.array([item['distance'][i] for i in ids]);nodes['pseudotime']=d/(max(d) or 1)
            nodes['is_region_seed']=[i in item['seeds'] for i in ids]
            nodes.to_csv(dest/f'{label}_{method}_NODES.csv',index_label='node_id')
            er=[]
            for u,v,e in item['tree'].edges(data=True):
                er.append({'source':u,'target':v,'weight':e['weight'],
                 'spatial_um':float(np.linalg.norm(obs.loc[u,['spatial_x','spatial_y']].to_numpy()-obs.loc[v,['spatial_x','spatial_y']].to_numpy())),
                 'semantics':'same-identity state adjacency, not cell migration'})
            pd.DataFrame(er,columns=['source','target','weight','spatial_um','semantics']).to_csv(dest/f'{label}_{method}_EDGES.csv',index=False)


def main():
    OUT.mkdir(exist_ok=True,parents=True);pp=OUT/'PROTOCOL.json'
    if pp.exists():assert json.loads(pp.read_text())==PROTOCOL
    else:pp.write_text(json.dumps(PROTOCOL,indent=2))
    print('Protocol',hashlib.sha256(pp.read_bytes()).hexdigest(),flush=True)
    data=ad.read_h5ad(SRC/'LOCAL_COUNTS.h5ad');counts=data.X.toarray()
    obs=pd.read_csv(SRC/'LOCAL_UNITS.csv').set_index('node_id')
    roots=pd.read_csv(OLD/'CANONICAL_ROOTS.csv');identity=obs.identity.to_numpy();xy=obs[['spatial_x','spatial_y']].to_numpy()
    g,edges=graph(counts,xy,identity,np.arange(data.n_vars))
    edges.to_csv(OUT/'FULL_DATA_CANDIDATES.csv',index=False)
    original,seed_audit=root_graphs(g,obs,roots,150);seed_audit.to_csv(OUT/'ROOT_REGION_SEEDS.csv',index=False)
    save_forests(original,g,OUT/'full_data',obs)
    cat=pd.read_csv(OLD/'PROGRAM_CATALOG.csv');cat.to_csv(OUT/'PROGRAM_CATALOG.csv',index=False)
    log=np.log1p(counts/np.maximum(counts.sum(1,keepdims=True),1)*1e4);z=np.zeros(log.shape)
    for ident in obs.identity.unique():
        ids=np.flatnonzero(identity==ident);z[ids]=StandardScaler().fit_transform(log[ids])
    tests=[];manifests=[];full=[]
    for index,row in enumerate(cat.itertuples()):
        name=row.family+'::'+row.gene_set
        target=[data.var_names.get_loc(gene) for gene in row.panel_genes.split(';') if gene in data.var_names]
        train=np.setdiff1d(np.arange(data.n_vars),target);assert len(target)>=3
        for j in target:manifests.append({'program':name,'withheld_gene':data.var_names[j]})
        fit,ce=graph(counts,xy,identity,train);forests,audit=root_graphs(fit,obs,roots,150)
        dest=OUT/'leave_panel_out'/f'program_{index:02d}';dest.mkdir(exist_ok=True,parents=True)
        ce.to_csv(dest/'CANDIDATES.csv',index=False)
        audit.to_csv(dest/'SEED_AUDIT.csv',index=False)
        save_forests(forests,fit,dest,obs)
        score=z[:,target].mean(1)
        for key,result in forests.items():
            if len(result['nodes'])<20:continue
            for method,item in [('State_SPT',result),('Matched_Root_MSF',matched_mst(fit,result))]:
                test=evaluate(key,item,score,z,target,obs,counts,202610270+index)
                test.update({'program':name,'method':method,'n_withheld_genes':len(target),'program_index':index})
                tests.append(test)
        for key,result in original.items():
            if len(result['nodes'])>=20:
                # Descriptive full-data slope only. Its p value is not reported.
                ids=np.array(result['nodes']);tau=np.array([result['distance'][i] for i in ids])
                full.append({'program':name,'root_id':key[0],'identity':key[1],
                             'full_data_unadjusted_rho':spearmanr(tau,score[ids]).statistic})
        print('panel',index,name,'tests',len(tests),flush=True)
    result=pd.DataFrame(tests);result['q_all_tests']=np.nan
    for method in result.method.unique():
        mask=result.method.eq(method);result.loc[mask,'q_all_tests']=bh(result.loc[mask,'spatial_permutation_p'])
    result['qualified']=result.q_all_tests.le(.1)&result.partial_rho.abs().ge(.3)&result.leave_one_gene_sign_agreement.ge(.8)
    result.to_csv(OUT/'ALL_LEAVE_PANEL_OUT_TRENDS.csv',index=False)
    pd.DataFrame(manifests).to_csv(OUT/'WITHHELD_GENE_MANIFEST.csv',index=False)
    pd.DataFrame(full).to_csv(OUT/'FULL_DATA_DESCRIPTIVE_TRENDS.csv',index=False)
    raw=ad.read_h5ad(ROOT/'outputs/NicheForest_paper_frozen_candidate/P6_frozen_breast/relation_input/event/synthetic.h5ad')
    mapping=pd.read_csv(SRC/'CELL_TO_LOCAL_UNIT.csv',dtype={'cell_name':str})
    rawids=pd.Index(raw.obs_names.astype(str).str.replace('CELL_','',regex=False)).get_indexer(mapping.cell_name)
    assert (rawids>=0).all();stability=[]
    for seed in SEEDS:
        rng=np.random.default_rng(seed);keep=[]
        for _,group in mapping.groupby('node_id'):
            keep.extend(rng.choice(group.index,max(1,int(.8*len(group))),replace=False))
        keep=np.array(keep);aggregate=sparse_aggregate(raw,rawids[keep],mapping.loc[keep,'node_id'].to_numpy(),len(obs))
        trial,_=graph(aggregate,xy,identity,np.arange(data.n_vars));forests,_=root_graphs(trial,obs,roots,150)
        for key,orig in original.items():
            other=forests.get(key)
            for method in ['State_SPT','Matched_Root_MSF']:
                a=orig if method=='State_SPT' else matched_mst(g,orig)
                b=other if method=='State_SPT' or other is None else matched_mst(trial,other)
                common=sorted(set(a['nodes'])&set(b['nodes'])) if b else []
                union=set(a['nodes'])|set(b['nodes']) if b else set(a['nodes'])
                rho=spearmanr([a['distance'][i] for i in common],[b['distance'][i] for i in common]).statistic if len(common)>=20 else np.nan
                stability.append({'seed':seed,'root_id':key[0],'identity':key[1],'method':method,
                  'support_jaccard':len(common)/len(union),'pseudotime_spearman':rho})
        print('cell bootstrap',seed,flush=True)
    pd.DataFrame(stability).to_csv(OUT/'CELL_SUBSAMPLE_STABILITY.csv',index=False)
    sensitivity=[]
    for radius in [100,200]:
        forests,audit=root_graphs(g,obs,roots,radius);audit.to_csv(OUT/f'ROOT_SEEDS_{radius}.csv',index=False)
        for key,orig in original.items():
            other=forests.get(key);common=sorted(set(orig['nodes'])&set(other['nodes'])) if other else []
            union=set(orig['nodes'])|set(other['nodes']) if other else set(orig['nodes'])
            sensitivity.append({'radius_um':radius,'root_id':key[0],'identity':key[1],'abstained':other is None,
               'support_jaccard':len(common)/len(union),
               'pseudotime_spearman':spearmanr([orig['distance'][i] for i in common],[other['distance'][i] for i in common]).statistic if len(common)>=20 else np.nan})
    pd.DataFrame(sensitivity).to_csv(OUT/'SEED_RADIUS_SENSITIVITY.csv',index=False)
    (OUT/'STATUS.json').write_text(json.dumps({'promoted':False,'n_panels':len(cat),'n_tests':len(result),
      'n_qualified_SPT':int((result.method.eq('State_SPT')&result.qualified).sum()),
      'n_qualified_MSF':int((result.method.eq('Matched_Root_MSF')&result.qualified).sum()),
      'protected_artifacts_modified':False,'interpretation':'Development evidence, not independent biological replication or causal lineage proof'},indent=2))
    print(result.groupby('method').qualified.sum().to_string(),flush=True)


if __name__=='__main__':main()
