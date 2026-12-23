"""Identity-local construction prototype; not a replacement for NicheForest P6."""
from pathlib import Path
import os,json,hashlib
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[key]='2'
import numpy as np
import pandas as pd
import anndata as ad
import networkx as nx
from scipy import sparse
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist,squareform
from scipy.stats import rankdata,spearmanr
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/Identity_local_tree_prototype_20261023'
ACROSS=os.environ.get('NICHEFOREST_LOCAL_AGGREGATION')=='across_parent_root_region'
if ACROSS:OUT=ROOT/'outputs/Identity_local_tree_prototype_v2_20261023'
P6=ROOT/'outputs/NicheForest_paper_frozen_candidate/P6_frozen_breast'
P8=ROOT/'outputs/NicheForest_paper_frozen_candidate/P8_breast_biological_validation'
BIO=ROOT/'outputs/Manuscript_method_biology_alignment_20261022'
ANCHORS={'R0':1011,'R1':241,'R2':2015}
PROTOCOL={'status':'Experimental scaffold, not the final NicheForest constructor',
 'reason':'Test whether identity-homogeneous spatially local aggregates remove mixed-metacell connections',
 'input':'Existing raw breast cells and original P6 parent-root support sets only',
 'identity':'For each root use its original anchor metacell majority among published CD4/CD8 T labels; exclude hybrid/unlabelled cells',
 'units':'Split original parent metacell by observed CD4/CD8 identity and fixed 150um spatial grid; >=3 cells, except explicit original-anchor-derived unit',
 'anchor':'Nearest observed cell of selected T identity within original exact root metacell; map to its local grid unit. Not a new autonomous root discovery.',
 'training_genes':'Union of original P8 construction-gene manifest; heldout panels exclude all these genes',
 'candidate':'Union of 15 expression-nearest and 8 spatial-nearest local units, with physical edge cap',
 'radii_um':[200,350,500],'primary_radius_um':350,
 'edge_cost':'0.65 normalized expression PCA distance + 0.35 normalized spatial distance + 0.2 negative log supplied parent-root membership',
 'construction':'Minimum spanning tree of root connected component; no edges inserted between disconnected components',
 'abstention':'Components <20 nodes do not receive pathway-pseudotime tests; anchor units with <3 cells flagged',
 'evaluation':'Recomputed 43 measured primary panels from identity-pure local pseudobulk; root-component trends, not inherited old branches; 999 spatial-block permutations and pooled BH',
 'evidence_boundary':'Identity and locality are imposed by construction, not independent validation; supplied roots/supports/annotations remain upstream all-gene dependent',
 'promotion':'No automatic promotion and no overwriting P6, P8/P9, figures, paper-ready status',
 'seed':202610236}
if ACROSS:
    PROTOCOL.update({'units':'Aggregate same published T identity across original parent metacells within fixed 150um grid; >=3 cells; preserve full raw-cell to parent provenance',
      'anchor':'Keep original P6 root coordinate and root-cluster provenance. Re-estimate root expression using selected-identity cells from its supplied support set within 150um of that fixed coordinate; exclusive root-region unit; require >=3 cells.',
      'root_finding_changed':False,'root_expression_profile_changed':True,
      'membership':'Mean original parent-root membership across the raw cells composing each new local unit',
      'revision_reason':'Per-parent spatial splitting produced many singletons because original parents aggregate spatially dispersed cells; avoid requiring a new local unit to remain within one old parent'})

def bh(p):
    p=np.asarray(p);order=np.argsort(p);q=np.empty(len(p));q[order]=np.minimum.accumulate((p[order]*len(p)/np.arange(1,len(p)+1))[::-1])[::-1];return np.minimum(q,1)

def main():
    OUT.mkdir(exist_ok=True,parents=True);pp=OUT/'PROTOCOL.json'
    if pp.exists():assert json.loads(pp.read_text())==PROTOCOL
    else:pp.write_text(json.dumps(PROTOCOL,indent=2))
    print('Prototype protocol SHA256',hashlib.sha256(pp.read_bytes()).hexdigest(),flush=True)
    raw=ad.read_h5ad(P6/'relation_input/event/synthetic.h5ad')
    cells=pd.read_csv(BIO/'RAW_CELLS_WITH_PUBLISHED_ANNOTATIONS.csv',dtype={'cell_name':str})
    assert np.array_equal(raw.obs_names.astype(str).str.replace('CELL_','',regex=False),cells.cell_name)
    nodes=pd.read_csv(P6/'phase_a/T0_STATE_NODE_ASSIGNMENTS.csv')
    meta=pd.read_csv(BIO/'ALL_METACELL_MARKER_PROGRAMS.csv').set_index('node_id')
    soft=pd.read_csv(P6/'phase_a/P6_FROZEN_SOFT_MEMBERSHIP.csv').set_index('unit_id')
    construction=set(pd.read_csv(P8/'P8_CONSTRUCTION_GENE_MANIFEST.csv').gene)
    train=np.array([i for i,g in enumerate(raw.var_names) if g in construction])
    cat=pd.read_csv(P8/'P8_INDEPENDENT_VS_POSTHOC_EVIDENCE.csv')
    cat=cat.loc[cat.family.isin(['external_curated','Hallmark_2020'])&cat.n_independent_genes.ge(3)]
    programs={row.family+'::'+row.gene_set:[raw.var_names.get_loc(g) for g in row.independent_genes.split(';') if g in raw.var_names] for row in cat.itertuples()}
    assert all(not (set(ix)&set(train)) for ix in programs.values())
    pd.DataFrame({'gene':raw.var_names,'construction':np.isin(range(raw.n_vars),train)}).to_csv(OUT/'GENE_ROLES.csv',index=False)
    x=raw.X.tocsr() if sparse.issparse(raw.X) else sparse.csr_matrix(raw.X)
    audits=[];tests=[];members={};anchor_rows=[]
    for r,anchor in ANCHORS.items():
        dest=OUT/r;dest.mkdir(exist_ok=True)
        anchorcells=cells.loc[cells.metacell_index.eq(anchor)&cells.published_cell_type.isin(['CD4+_T_Cells','CD8+_T_Cells'])]
        selected_type=anchorcells.published_cell_type.value_counts().idxmax()
        original_point=meta.loc[anchor,['spatial_x','spatial_y']].to_numpy(float)
        aa=anchorcells.loc[anchorcells.published_cell_type.eq(selected_type)]
        anchor_cell=aa.index[np.argmin(np.linalg.norm(aa[['spatial_x','spatial_y']].to_numpy()-original_point,axis=1))]
        parents=set(nodes.loc[nodes.root_id.eq(r),'node_id'])
        sel=cells.loc[cells.metacell_index.isin(parents)&cells.published_cell_type.eq(selected_type)].copy()
        sel['grid_x']=np.floor(sel.spatial_x/150).astype(int);sel['grid_y']=np.floor(sel.spatial_y/150).astype(int)
        if ACROSS:
            nearroot=np.linalg.norm(sel[['spatial_x','spatial_y']].to_numpy()-original_point,axis=1)<=150
            assert nearroot.sum()>=3,(r,'insufficient original-coordinate root-region cells')
            sel['local_unit']=-1
            sel.loc[nearroot,'local_unit']=0
            sel.loc[~nearroot,'local_unit']=sel.loc[~nearroot].groupby(['grid_x','grid_y'],sort=True).ngroup()+1
            root_unit=0
            anchor_cell=sel.loc[nearroot].index[np.argmin(np.linalg.norm(sel.loc[nearroot,['spatial_x','spatial_y']].to_numpy()-original_point,axis=1))]
        else:
            sel['local_unit']=sel.groupby(['metacell_index','grid_x','grid_y'],sort=True).ngroup()
            root_unit=int(sel.loc[anchor_cell,'local_unit'])
        sizes=sel.local_unit.value_counts();valid=set(sizes.loc[sizes.ge(3)].index)|{root_unit}
        sel=sel.loc[sel.local_unit.isin(valid)].copy();keys=sorted(valid);remap={n:i for i,n in enumerate(keys)}
        sel['node_id']=sel.local_unit.map(remap);rootnode=remap[root_unit];n=len(keys)
        mapping=sparse.csr_matrix((np.ones(len(sel)),(sel.node_id,np.arange(len(sel)))),shape=(n,len(sel)))
        counts=(mapping@x[sel.index.to_numpy()]).toarray()
        obs=sel.groupby('node_id').agg(parent_metacell=('metacell_index','first'),n_cells=('cell_name','size'),spatial_x=('spatial_x','mean'),spatial_y=('spatial_y','mean')).reindex(range(n))
        obs['parent_metacells']=sel.groupby('node_id').metacell_index.apply(lambda s:';'.join(map(str,sorted(set(s)))))
        if ACROSS:
            obs.loc[rootnode,['spatial_x','spatial_y']]=original_point
        obs['selected_type']=selected_type;obs['is_root']=obs.index==rootnode
        log=np.log1p(counts/np.maximum(counts.sum(1,keepdims=True),1)*1e4)
        pcs=PCA(n_components=min(15,n-1,len(train)),random_state=202610236).fit_transform(StandardScaler().fit_transform(log[:,train]))
        expr=squareform(pdist(pcs));space=squareform(pdist(obs[['spatial_x','spatial_y']]))
        exscale=np.median(expr[np.triu_indices(n,1)]);spscale=max(np.median(space[np.triu_indices(n,1)]),1)
        if ACROSS:
            sel['parent_root_membership']=soft[r].reindex([f'MC{int(v):04d}' for v in sel.metacell_index]).to_numpy()
            probs=sel.groupby('node_id').parent_root_membership.mean().reindex(range(n)).to_numpy()
        else:probs=soft[r].reindex([f'MC{int(v):04d}' for v in obs.parent_metacell]).to_numpy()
        pairs=set()
        for i in range(n):
            for j in np.argsort(expr[i])[1:16]:pairs.add(tuple(sorted((i,int(j)))))
            for j in np.argsort(space[i])[1:9]:pairs.add(tuple(sorted((i,int(j)))))
        z=(log-log.mean(0))/np.maximum(log.std(0),1e-8)
        scores=np.column_stack([z[:,ix].mean(1) for ix in programs.values()])
        obs.to_csv(dest/'LOCAL_UNITS.csv',index_label='node_id');sel[['cell_name','metacell_index','node_id','published_cell_type','spatial_x','spatial_y']].to_csv(dest/'CELL_TO_LOCAL_UNIT.csv',index=False)
        ad.AnnData(sparse.csr_matrix(counts),obs=obs.astype({'parent_metacell':str}),var=pd.DataFrame(index=raw.var_names)).write_h5ad(dest/'LOCAL_T_CELL_COUNTS.h5ad')
        anchor_rows.append({'root_id':r,'original_root_metacell':anchor,'original_x':original_point[0],'original_y':original_point[1],
            'selected_type':selected_type,'anchor_cell':cells.loc[anchor_cell,'cell_name'],'local_root_node':rootnode,
            'local_root_n_cells':int(obs.loc[rootnode,'n_cells']),'new_x':obs.loc[rootnode,'spatial_x'],'new_y':obs.loc[rootnode,'spatial_y']})
        for radius in PROTOCOL['radii_um']:
            g=nx.Graph();g.add_nodes_from(range(n))
            for u,v in sorted(pairs):
                if space[u,v]>radius:continue
                weight=.65*expr[u,v]/max(exscale,1e-8)+.35*space[u,v]/spscale+.2*(-np.log(max(probs[u]*probs[v],1e-12)))
                g.add_edge(u,v,weight=float(weight),spatial_um=float(space[u,v]))
            comp=nx.node_connected_component(g,rootnode);members[r,radius]=comp
            tree=nx.minimum_spanning_tree(g.subgraph(comp));depth=nx.single_source_dijkstra_path_length(tree,rootnode,weight='weight')
            tau={u:t/max(depth.values(),default=1) if max(depth.values(),default=0)>0 else 0 for u,t in depth.items()}
            ee=[]
            for u,v,data in tree.edges(data=True):
                if depth[u]>depth[v]:u,v=v,u
                ee.append({'source':u,'target':v,'weight':data['weight'],'spatial_um':data['spatial_um']})
            pd.DataFrame(ee,columns=['source','target','weight','spatial_um']).to_csv(dest/f'RADIUS_{radius}_EDGES.csv',index=False)
            order=obs.loc[sorted(comp)].copy();order['pseudotime']=[tau[u] for u in order.index]
            order.to_csv(dest/f'RADIUS_{radius}_NODES.csv',index_label='node_id')
            audit={'root_id':r,'selected_type':selected_type,'radius_um':radius,'n_eligible_local_units':n,'n_root_component':len(comp),
                'n_eligible_cells':len(sel),'n_root_component_cells':int(order.n_cells.sum()),'n_components':nx.number_connected_components(g),
                'root_n_cells':int(obs.loc[rootnode,'n_cells']),'testable':len(comp)>=20,'n_edges':len(ee)}
            audits.append(audit);print(audit,flush=True)
            if len(comp)<20:continue
            ids=np.asarray(sorted(comp));tt=rankdata(np.array([tau[u] for u in ids]));tt=(tt-tt.mean())/max(tt.std(),1e-8)
            ss=rankdata(scores[ids],axis=0);ss=(ss-ss.mean(0))/np.maximum(ss.std(0),1e-8)
            rho=tt@ss/len(tt)
            coords=obs.loc[ids,['spatial_x','spatial_y']].to_numpy()
            blocks=(coords[:,0]>np.median(coords[:,0])).astype(int)*2+(coords[:,1]>np.median(coords[:,1])).astype(int)
            rng=np.random.default_rng(202610236+radius+rootnode);perms=np.empty((999,len(ids)))
            for k in range(999):
                idx=np.arange(len(ids))
                for b in np.unique(blocks):
                    ix=np.flatnonzero(blocks==b);idx[ix]=rng.permutation(ix)
                perms[k]=tt[idx]
            null=perms@ss/len(ids);pv=(1+(abs(null)>=abs(rho)).sum(0))/1000
            for j,program in enumerate(programs):tests.append({'root_id':r,'radius_um':radius,'selected_type':selected_type,'n_nodes':len(ids),'score_id':program,'spearman_rho':rho[j],'spatial_permutation_p':pv[j]})
    audits=pd.DataFrame(audits);audits.to_csv(OUT/'ALL_CONSTRUCTION_OUTCOMES.csv',index=False)
    pd.DataFrame(anchor_rows).to_csv(OUT/'ROOT_MAPPING_AUDIT.csv',index=False)
    rows=[]
    for r in ANCHORS:
        primary=members[r,350]
        for radius in [200,500]:
            comp=members[r,radius];rows.append({'root_id':r,'radius_um':radius,'root_component_jaccard_to_350':len(primary&comp)/len(primary|comp)})
    pd.DataFrame(rows).to_csv(OUT/'RADIUS_SENSITIVITY.csv',index=False)
    result=pd.DataFrame(tests)
    if len(result):result['q_all_variants']=bh(result.spatial_permutation_p)
    result.to_csv(OUT/'RECOMPUTED_PROGRAM_TRENDS.csv',index=False)
    (OUT/'STATUS.json').write_text(json.dumps({'promoted_to_main':False,'P6_P8_modified':False,'n_variants':9,'n_testable_components':int(audits.testable.sum()),'n_program_tests':len(result)},indent=2))

if __name__=='__main__':main()
