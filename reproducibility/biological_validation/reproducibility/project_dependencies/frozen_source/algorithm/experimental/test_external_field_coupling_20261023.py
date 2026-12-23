"""Cross-fitted external-field tests on current root-region state forests.

Tests predictive coupling, not causal cell-cell interactions. The recipient
panel is excluded from the graph and intrinsic covariates. Measured ligands
and source-state fields come from disjoint cells; own-unit T donor entries are
removed. Null/insufficient relations are retained as explicit abstentions.
"""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[key]='2'
from pathlib import Path
import sys,json,hashlib
import numpy as np
import pandas as pd
import networkx as nx
import anndata as ad
from scipy import sparse
from scipy.spatial import cKDTree
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from root_region_state_forest_v5_20261023 import root_graphs,bh
from rebuild_local_multiroot_forest_20261023 import ROOT

SRC=ROOT/'outputs/Count_aware_state_forest_v6_20261023'
LOCAL=ROOT/'outputs/Local_multiroot_revision_v3_20261023'
OUT=ROOT/'outputs/External_field_coupling_v7_20261023'
PROGRAMS=['T_CELL_CORE','NAIVE_MEMORY_T','CYTOTOXIC_EFFECTOR','CHECKPOINT_EXHAUSTION','TREG_LIKE','PROLIFERATION','STRESS_RESPONSE']
PROTOCOL={
 'status':'Prospective development test of context-informed forest refinement, not a causal claim or final release',
 'fixed_roots':'Canonical C13/C00/C21 input locations and v6 region seeds; never choose a root to obtain a desired cell lineage',
 'recipient':'Same observed CD4/CD8 local units and saved v6 leave-entire-panel-out forests',
 'responses':PROGRAMS,
 'external_fields':'Tumor-cell CD274, CLDN4/CEACAM6-rich state, MKI67/TOP2A-positive state; stromal CXCL12; myeloid CD80/CD86 and CD274; CCL5-positive T donors in exclusive >=0.7 root membership cores. These are measured source markers, not assumed causal regulators.',
 'self_exposure':'For root-core T fields exclude every raw cell assigned to the receiver local unit; exclude the receiver root as a putative source',
 'source_weights':'Recompute exclusive T-core weights separately on each recipient-panel-excluded graph, so recipient panel cannot determine donor root membership',
 'spatial_fields':'Gaussian weighted fraction of all nearby cells within 100/200/300um; gaussian sigma=radius/2; source-population density included as nuisance',
 'nuisance':'Recipient-panel-excluded intrinsic PCA5; tau0 linear/quadratic; log cells and total measured counts; spatial x/y, 3x3 RBF centers with 1200um bandwidth; source population fraction',
 'models':'Ridge(alpha=10), training-fold standardization. Alternative adds exposure and exposure*tau0, exposure*tau0^2.',
 'validation':'4-fold GroupKFold on 4x4 spatial quantile blocks; report pooled R2 gain and number of positive heldout folds. No cell or gene is imputed into absent components.',
 'inference':'9999 whole-500um-block sign flips of out-of-fold squared-error improvements; minimum 12 blocks; BH across all primary 200um tests, p=1 for non-positive mean gain',
 'candidate_gate':'Primary out-of-fold R2 gain>=0.01, >=3/4 positive folds, q<=0.1; gain positive also at 100 and 300um. This is an exploratory predictive gate, not proof of cell-cell causality.',
 'refinement_contract':'Only passing events may reweight existing recipient candidate edges; keep the same units/seeds and permit actual edge replacement. T1 accepted only after leave-response-gene-out edge-quality validation and bootstrap/null controls. This script does not yet accept T1.',
 'safety':'Never force nonzero relations, T1 != T0, inter-root separation, or a cancer-related process.',
 'protected':'No AMCP, formal scoring, Fig3, original P6/P8/P9, figures, deck or manuscript overwrite',
 'seed':202610276}


def fit_predict(features,y,groups):
    pred=np.zeros(len(y));fold=np.zeros(len(y),int)
    for k,(train,test) in enumerate(GroupKFold(4).split(features,groups=groups)):
        sc=StandardScaler().fit(features[train]);sy=StandardScaler().fit(y[train,None])
        model=Ridge(alpha=10).fit(sc.transform(features[train]),sy.transform(y[train,None]).ravel())
        pred[test]=sy.inverse_transform(model.predict(sc.transform(features[test]))[:,None]).ravel();fold[test]=k
    return pred,fold


def source_fields(raw,cells,obs,mapping,weights,radius,distances):
    # The distance sparsity pattern is computed once for the largest radius.
    keep=distances.data<=radius
    w=sparse.csr_matrix((np.exp(-.5*(distances.data[keep]/(radius/2))**2),
        (distances.row[keep],distances.col[keep])),shape=distances.shape)
    denom=np.maximum(np.asarray(w.sum(1)).ravel(),1)
    owner=np.full(raw.n_obs,-1,int)
    raw_position=pd.Index(raw.obs_names.astype(str).str.replace('CELL_','',regex=False)).get_indexer(mapping.cell_name)
    assert (raw_position>=0).all();owner[raw_position]=mapping.node_id.to_numpy(int)
    x=sparse.csc_matrix(raw.X)
    def gene(g):return x[:,raw.var_names.get_loc(g)].toarray().ravel()
    published=cells.published_cell_type
    tumor=published.isin(['Invasive_Tumor','Prolif_Invasive_Tumor','DCIS_1','DCIS_2']).to_numpy()
    stroma=published.eq('Stromal').to_numpy()
    myeloid=published.isin(['Macrophages_1','Macrophages_2','IRF7+_DCs','LAMP3+_DCs']).to_numpy()
    tcells=published.isin(['CD4+_T_Cells','CD8+_T_Cells']).to_numpy()
    source={
      'Tumor_CD274':('Tumor',tumor*(gene('CD274')>0)),
      'Tumor_CLDN4_CEACAM6':('Tumor',tumor*((gene('CLDN4')+gene('CEACAM6'))>0)),
      'Tumor_Cycling':('Tumor',tumor*((gene('MKI67')+gene('TOP2A'))>0)),
      'Stromal_CXCL12':('Stromal',stroma*(gene('CXCL12')>0)),
      'Myeloid_CD80_CD86':('Myeloid',myeloid*((gene('CD80')+gene('CD86'))>0)),
      'Myeloid_CD274':('Myeloid',myeloid*(gene('CD274')>0))}
    nuisance={name:np.asarray(w@mask).ravel()/denom for name,mask in [('Tumor',tumor),('Stromal',stroma),('Myeloid',myeloid),('T_cells',tcells)]}
    # Remove own-unit donors before applying root membership.
    wc=w.tocoo();other=owner[wc.col]!=wc.row
    wt=sparse.csr_matrix((wc.data[other],(wc.row[other],wc.col[other])),shape=w.shape)
    ccl5=(gene('CCL5')>0).astype(float)
    core_sizes=[]
    for rid,unit_weights in weights.items():
        cellweights=np.zeros(raw.n_obs);valid=owner>=0
        cellweights[valid]=unit_weights[owner[valid]]
        source[rid+'_T_CCL5']=('T_cells',cellweights*ccl5)
        core_sizes.append({'root_id':rid,'n_exclusive_core_cells':int((cellweights>0).sum()),'n_CCL5_positive_core_cells':int(((cellweights>0)&(ccl5>0)).sum())})
    fields={}
    for name,(population,values) in source.items():
        mat=wt if name.endswith('_T_CCL5') else w
        fields[name]=(population,np.asarray(mat@values).ravel()/denom)
    return fields,nuisance,core_sizes


def main():
    OUT.mkdir(exist_ok=True,parents=True);path=OUT/'PROTOCOL.json'
    if path.exists():assert json.loads(path.read_text())==PROTOCOL
    else:path.write_text(json.dumps(PROTOCOL,indent=2))
    print('protocol',hashlib.sha256(path.read_bytes()).hexdigest(),flush=True)
    raw=ad.read_h5ad(ROOT/'outputs/NicheForest_paper_frozen_candidate/P6_frozen_breast/relation_input/event/synthetic.h5ad')
    cells=pd.read_csv(ROOT/'outputs/Manuscript_method_biology_alignment_20261022/RAW_CELLS_WITH_PUBLISHED_ANNOTATIONS.csv',dtype={'cell_name':str})
    assert np.array_equal(raw.obs_names.astype(str).str.replace('CELL_','',regex=False),cells.cell_name)
    local=ad.read_h5ad(LOCAL/'LOCAL_COUNTS.h5ad');counts=local.X.toarray()
    obs=pd.read_csv(LOCAL/'LOCAL_UNITS.csv').set_index('node_id');xy=obs[['spatial_x','spatial_y']].to_numpy()
    mapping=pd.read_csv(LOCAL/'CELL_TO_LOCAL_UNIT.csv',dtype={'cell_name':str})
    roots=pd.read_csv(ROOT/'outputs/Root_region_state_forest_v5_20261023/CANONICAL_ROOTS.csv')
    distances=cKDTree(xy).sparse_distance_matrix(cKDTree(cells[['spatial_x','spatial_y']].to_numpy()),300,output_type='coo_matrix')
    log=np.log1p(counts/np.maximum(counts.sum(1,keepdims=True),1)*1e4);z=np.zeros(log.shape)
    for identity in obs.identity.unique():
        ii=np.flatnonzero(obs.identity.to_numpy()==identity);z[ii]=StandardScaler().fit_transform(log[ii])
    cat=pd.read_csv(SRC/'PROGRAM_CATALOG.csv');catalog=cat.loc[cat.family.eq('external_curated')&cat.gene_set.isin(PROGRAMS)]
    rows=[];core_audits=[];predictions=[]
    for program in catalog.itertuples():
        index=int(cat.index[cat.gene_set.eq(program.gene_set)&cat.family.eq(program.family)][0])
        target=[local.var_names.get_loc(g) for g in program.panel_genes.split(';') if g in local.var_names]
        train=np.setdiff1d(np.arange(local.n_vars),target)
        pc=PCA(5,random_state=42).fit_transform(StandardScaler().fit_transform(log[:,train]))
        frame=pd.read_csv(SRC/'leave_panel_out'/f'program_{index:02d}'/'CANDIDATES.csv')
        graph=nx.from_pandas_edgelist(frame,'source','target',edge_attr='weight');graph.add_nodes_from(range(len(obs)))
        forests,_=root_graphs(graph,obs,roots,150)
        membership=np.zeros((len(obs),3))
        for (rid,identity),result in forests.items():
            for node,p in result['membership'].items():membership[node,int(rid[-1])]=p
        weights={}
        for j in range(3):
            core=(membership[:,j]>=.7)&(np.max(np.delete(membership,j,axis=1),axis=1)<.2)
            weights[f'R{j}']=np.where(core,membership[:,j],0)
        score=z[:,target].mean(1)
        for radius in [100,200,300]:
            fields,nuisance,core_sizes=source_fields(raw,cells,obs,mapping,weights,radius,distances)
            for record in core_sizes:core_audits.append({'program':program.gene_set,'radius_um':radius,**record})
            for (rid,identity),result in forests.items():
                ids=np.array(result['nodes']);n=len(ids)
                if n<40:continue
                tau=np.array([result['distance'][i] for i in ids]);tau/=max(tau) or 1
                coords=xy[ids];y=score[ids]
                bx=pd.qcut(pd.Series(coords[:,0]).rank(method='first'),4,labels=False).to_numpy()
                by=pd.qcut(pd.Series(coords[:,1]).rank(method='first'),4,labels=False).to_numpy();groups=bx*4+by
                centers=np.array([(x,y) for x in np.linspace(0,5500,3) for y in np.linspace(0,5500,3)])
                rbf=np.exp(-((coords[:,None,:]-centers)**2).sum(2)/(2*1200**2))
                intrinsic=np.column_stack([pc[ids],tau,tau*tau,np.log1p(obs.loc[ids,'n_cells']),np.log1p(counts[ids].sum(1)),coords,rbf])
                for name,(population,field) in fields.items():
                    if name.startswith(rid+'_'):continue
                    exposure=field[ids]
                    if np.std(exposure)<1e-8:continue
                    base=np.column_stack([intrinsic,nuisance[population][ids]])
                    alternative=np.column_stack([base,exposure,exposure*tau,exposure*tau*tau])
                    p0,fold=fit_predict(base,y,groups);p1,_=fit_predict(alternative,y,groups)
                    diff=(y-p0)**2-(y-p1)**2;denom=np.mean((y-y.mean())**2)
                    gain=float(diff.mean()/max(denom,1e-8))
                    fold_gains=[float(diff[fold==k].mean()/max(denom,1e-8)) for k in range(4)]
                    blocks=np.floor(coords/500).astype(int);_,bid=np.unique(blocks,axis=0,return_inverse=True)
                    sums=np.bincount(bid,weights=diff);pv=1.
                    if gain>0 and len(sums)>=12:
                        signs=np.random.default_rng(202610276+index).choice([-1,1],size=(9999,len(sums)))
                        pv=float((1+(np.abs(signs@sums)>=abs(sums.sum())).sum())/10000)
                    row={'program':program.gene_set,'root_id':rid,'identity':identity,'source_field':name,'source_population':population,
                         'radius_um':radius,'n_nodes':n,'base_CV_R2':float(1-np.mean((y-p0)**2)/max(denom,1e-8)),
                         'context_CV_R2':float(1-np.mean((y-p1)**2)/max(denom,1e-8)),
                         'CV_R2_gain':gain,'positive_folds':int(np.sum(np.array(fold_gains)>0)),
                         'block_signflip_p':pv,'n_spatial_blocks':len(sums)}
                    rows.append(row)
                    if radius==200:
                        predictions.extend([{'program':program.gene_set,'root_id':rid,'identity':identity,'source_field':name,
                                             'node_id':int(i),'response':float(y[k]),'base_prediction':float(p0[k]),
                                             'context_prediction':float(p1[k]),'exposure':float(exposure[k]),'fold':int(fold[k])} for k,i in enumerate(ids)])
            print('completed',program.gene_set,radius,flush=True)
    result=pd.DataFrame(rows);result['primary_q']=np.nan;primary=result.radius_um.eq(200)
    result.loc[primary,'primary_q']=bh(result.loc[primary,'block_signflip_p'])
    result['candidate_relation']=False
    for key,group in result.groupby(['program','root_id','identity','source_field']):
        row=group.loc[group.radius_um.eq(200)]
        if len(row)!=1:continue
        accepted=(len(group)==3 and (group.CV_R2_gain>0).all() and row.CV_R2_gain.iloc[0]>=.01
                  and row.positive_folds.iloc[0]>=3 and row.primary_q.iloc[0]<=.1)
        result.loc[row.index,'candidate_relation']=accepted
    result.to_csv(OUT/'ALL_CONTEXT_TESTS.csv',index=False)
    pd.DataFrame(predictions).to_csv(OUT/'PRIMARY_OUT_OF_FOLD_PREDICTIONS.csv',index=False)
    pd.DataFrame(core_audits).to_csv(OUT/'ROOT_CORE_DONOR_AUDIT.csv',index=False)
    status={'promoted':False,'n_primary_tests':int(primary.sum()),'n_passing_predictive_candidates':int(result.candidate_relation.sum()),
            'T1_accepted':False,'protected_artifacts_modified':False,'interpretation':'Predictive spatial context associations; no causal relation call and no forced rewiring'}
    (OUT/'STATUS.json').write_text(json.dumps(status,indent=2))
    print(json.dumps(status,indent=2),flush=True)
    print(result.loc[result.candidate_relation].to_string(index=False),flush=True)


if __name__=='__main__':main()
