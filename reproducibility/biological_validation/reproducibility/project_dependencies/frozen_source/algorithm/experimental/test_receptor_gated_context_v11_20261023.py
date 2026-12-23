"""Recipient-cell-resolved LR context audit on the selected multipath model.

Test a statistical interaction beyond ligand/receptor main effects. No causal
claim and no nonzero T1 effect is required. Sources are disjoint cell types.
"""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='2'
import json,hashlib
import numpy as np
import pandas as pd
import networkx as nx
import anndata as ad
from scipy import sparse
from scipy.spatial import cKDTree
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from test_external_field_coupling_20261023 import fit_predict,bh,ROOT
from compare_multpath_ordering_v10_20261023 import hitting_tree
from root_region_state_forest_v5_20261023 import root_graphs

OUT=ROOT/'outputs/Receptor_gated_context_v11_20261023'
LOCAL=ROOT/'outputs/Local_multiroot_revision_v3_20261023'
V6=ROOT/'outputs/Count_aware_state_forest_v6_20261023'
PAIRS=[('Tumor','CD274','PDCD1'),('Myeloid','CD274','PDCD1'),
       ('Myeloid','PDCD1LG2','PDCD1'),('Myeloid','CD80','CTLA4'),
       ('Myeloid','CD86','CTLA4'),('Stromal','CXCL12','CXCR4')]
PROGRAMS=['T_CELL_CORE','NAIVE_MEMORY_T','CYTOTOXIC_EFFECTOR','CHECKPOINT_EXHAUSTION','TREG_LIKE','PROLIFERATION','STRESS_RESPONSE']
PROTOCOL={
 'status':'Prospective exploratory context model. No automatic biological or final release claim.',
 'pairs':PAIRS,'responses':PROGRAMS,
 'pair_semantics':'Canonical measured ligand/receptor candidates. No CCL5 interaction is called because CCR5 is absent from measured panel.',
 'spatial_measurement':'For each real recipient T cell compute Gaussian fractions of all neighbors within 30/60/100 um, sigma=radius/2, then average over the actual cells in each local unit. Source cells are tumor, myeloid or stromal, never recipient T cells. Receptor is mean binary expression among recipient cells.',
 'response_exclusion':'Skip any response panel containing the tested ligand OR receptor. Intrinsic graph excludes the entire response panel. Intrinsic PC features additionally exclude ligand/receptor.',
 'T0_T1_order':'v6 source support and seeds, selected alpha=.97 hitting potential, independently reconstructed order. No legacy event, hub or root index.',
 'base':'Intrinsic PC5, tau/tau^2, depth, n_cells, x/y, spatial RBF, source population fraction, ligand-positive source fraction, recipient receptor fraction, and their individual interactions with tau',
 'alternative':'Base plus ligand-fraction x receptor-fraction, and product x tau / tau^2. Same Ridge alpha10 and training-fold standardization in both.',
 'evaluation':'4-fold spatial GroupKFold, pooled out-of-fold R2, 9999 whole-500um-block sign flips of error differences with >=12 blocks. BH over all primary60um tests. Context absR2>0, gain>=.01, >=3/4 folds positive, q<=.1 and positive gain at both sensitivity radii.',
 'consequence':'Only passing associations can advance to new heldout-gene reconstruction validation. Otherwise retain zero accepted context update. Never substitute association for cancer-induced lineage conversion.',
 'protected':'No root finding, old releases, formal Fig3 score or manuscript/deck overwrite.'}

def run():
 OUT.mkdir(exist_ok=True,parents=True);pp=OUT/'PROTOCOL.json'
 if pp.exists():assert json.loads(pp.read_text())==json.loads(json.dumps(PROTOCOL))
 else:pp.write_text(json.dumps(PROTOCOL,indent=2))
 print('protocol',hashlib.sha256(pp.read_bytes()).hexdigest(),flush=True)
 raw=ad.read_h5ad(ROOT/'outputs/NicheForest_paper_frozen_candidate/P6_frozen_breast/relation_input/event/synthetic.h5ad')
 cells=pd.read_csv(ROOT/'outputs/Manuscript_method_biology_alignment_20261022/RAW_CELLS_WITH_PUBLISHED_ANNOTATIONS.csv',dtype={'cell_name':str})
 assert np.array_equal(raw.obs_names.astype(str).str.replace('CELL_','',regex=False),cells.cell_name)
 obs=pd.read_csv(LOCAL/'LOCAL_UNITS.csv').set_index('node_id');xy=obs[['spatial_x','spatial_y']].to_numpy()
 mapping=pd.read_csv(LOCAL/'CELL_TO_LOCAL_UNIT.csv',dtype={'cell_name':str})
 rawids=pd.Index(cells.cell_name).get_indexer(mapping.cell_name);assert (rawids>=0).all()
 aggregation=sparse.csr_matrix((np.ones(len(mapping)),(mapping.node_id.to_numpy(),np.arange(len(mapping)))),shape=(len(obs),len(mapping)))
 aggregation=sparse.diags(1/np.asarray(aggregation.sum(1)).ravel())@aggregation
 x=sparse.csc_matrix(raw.X)
 genes={g:(x[:,raw.var_names.get_loc(g)].toarray().ravel()>0).astype(float) for g in {g for _,l,r in PAIRS for g in [l,r]}}
 populations={
 'Tumor':cells.published_cell_type.isin(['Invasive_Tumor','Prolif_Invasive_Tumor','DCIS_1','DCIS_2']).to_numpy(),
 'Myeloid':cells.published_cell_type.isin(['Macrophages_1','Macrophages_2','IRF7+_DCs','LAMP3+_DCs']).to_numpy(),
 'Stromal':cells.published_cell_type.eq('Stromal').to_numpy()}
 dist=cKDTree(cells.loc[rawids,['spatial_x','spatial_y']].to_numpy()).sparse_distance_matrix(cKDTree(cells[['spatial_x','spatial_y']].to_numpy()),100,output_type='coo_matrix')
 fields={};field_audit=[]
 for radius in [30,60,100]:
  keep=dist.data<=radius
  w=sparse.csr_matrix((np.exp(-.5*(dist.data[keep]/(radius/2))**2),(dist.row[keep],dist.col[keep])),shape=dist.shape)
  denom=np.maximum(np.asarray(w.sum(1)).ravel(),1)
  a=aggregation@sparse.diags(1/denom)@w
  for population,l,r in PAIRS:
   ligand=np.asarray(a@(populations[population]*genes[l])).ravel()
   density=np.asarray(a@populations[population]).ravel()
   receptor=np.asarray(aggregation@genes[r][rawids]).ravel()
   fields[radius,population,l,r]=(ligand,density,receptor)
   field_audit.append({'radius_um':radius,'source':population,'ligand':l,'receptor':r,
      'source_positive_cells':int((populations[population]*genes[l]).sum()),'receptor_positive_recipient_cells':int(genes[r][rawids].sum()),'units_with_both':int(((ligand>0)&(receptor>0)).sum())})
 pd.DataFrame(field_audit).to_csv(OUT/'MEASUREMENT_COVERAGE.csv',index=False)
 local=ad.read_h5ad(LOCAL/'LOCAL_COUNTS.h5ad');counts=local.X.toarray()
 log=np.log1p(counts/np.maximum(counts.sum(1,keepdims=True),1)*1e4);z=np.zeros(log.shape)
 for identity in obs.identity.unique():
  ids=np.flatnonzero(obs.identity.to_numpy()==identity);z[ids]=StandardScaler().fit_transform(log[ids])
 roots=pd.read_csv(ROOT/'outputs/Root_region_state_forest_v5_20261023/CANONICAL_ROOTS.csv')
 catalog=pd.read_csv(V6/'PROGRAM_CATALOG.csv');rows=[];skips=[]
 for index,program in catalog.iterrows():
  if program.family!='external_curated' or program.gene_set not in PROGRAMS:continue
  panel=set(program.panel_genes.split(';'));target=[local.var_names.get_loc(g) for g in panel if g in local.var_names]
  ef=pd.read_csv(V6/'leave_panel_out'/f'program_{index:02d}'/'CANDIDATES.csv')
  g=nx.from_pandas_edgelist(ef,'source','target',edge_attr='weight');g.add_nodes_from(range(len(obs)))
  fits,_=root_graphs(g,obs,roots,150);fits={k:hitting_tree(g,v,.97) for k,v in fits.items()}
  for population,l,r in PAIRS:
   if l in panel or r in panel:
    skips.append({'program':program.gene_set,'source':population,'ligand':l,'receptor':r,'reason':'Response overlaps tested ligand/receptor'});continue
   train=[j for j,name in enumerate(local.var_names) if name not in panel|{l,r}]
   pc=PCA(5,random_state=42).fit_transform(StandardScaler().fit_transform(log[:,train]))
   for radius in [30,60,100]:
    ll,dd,rr=fields[radius,population,l,r]
    for (rid,identity),item in fits.items():
     ids=np.array(item['nodes']);coords=xy[ids];n=len(ids)
     if n<40:continue
     tau=np.array([item['distance'][i] for i in ids]);tau/=max(tau) or 1
     y=z[ids][:,target].mean(1);lig=ll[ids];rec=rr[ids];pair=lig*rec
     if np.std(pair)<1e-8:continue
     centers=np.array([(x,y) for x in np.linspace(0,5500,3) for y in np.linspace(0,5500,3)])
     rbf=np.exp(-((coords[:,None,:]-centers)**2).sum(2)/(2*1200**2))
     base=np.column_stack([pc[ids],tau,tau*tau,np.log1p(counts[ids].sum(1)),np.log1p(obs.loc[ids,'n_cells']),coords,rbf,dd[ids],lig,rec,lig*tau,rec*tau])
     alt=np.column_stack([base,pair,pair*tau,pair*tau*tau])
     bx=pd.qcut(pd.Series(coords[:,0]).rank(method='first'),4,labels=False).to_numpy()
     by=pd.qcut(pd.Series(coords[:,1]).rank(method='first'),4,labels=False).to_numpy()
     p0,fold=fit_predict(base,y,bx*4+by);p1,_=fit_predict(alt,y,bx*4+by)
     error=(y-p0)**2-(y-p1)**2;variance=max(np.var(y),1e-8);gain=error.mean()/variance
     _,blocks=np.unique(np.floor(coords/500).astype(int),axis=0,return_inverse=True)
     sums=np.bincount(blocks,weights=error);pv=1.
     if gain>0 and len(sums)>=12:
      signs=np.random.default_rng(202610330+index).choice([-1,1],size=(9999,len(sums)))
      pv=(1+(np.abs(signs@sums)>=abs(sums.sum())).sum())/10000
     rows.append({'program':program.gene_set,'root_id':rid,'identity':identity,'source':population,'ligand':l,'receptor':r,'radius_um':radius,'n_nodes':n,
       'base_R2':1-np.mean((y-p0)**2)/variance,'context_R2':1-np.mean((y-p1)**2)/variance,'R2_gain':gain,
       'positive_folds':int(sum(error[fold==k].mean()>0 for k in range(4))),'spatial_blocks':len(sums),'block_signflip_p':pv})
  print('LR context',program.gene_set,flush=True)
 result=pd.DataFrame(rows);primary=result.radius_um.eq(60);result['q_primary']=np.nan
 result.loc[primary,'q_primary']=bh(result.loc[primary,'block_signflip_p']);result['eligible']=False
 keys=['program','root_id','identity','source','ligand','receptor']
 for _,group in result.groupby(keys):
  p=group.loc[group.radius_um.eq(60)]
  if len(p)!=1:continue
  row=p.iloc[0]
  result.loc[p.index,'eligible']=bool(len(group)==3 and group.R2_gain.gt(0).all() and row.context_R2>0 and row.R2_gain>=.01 and row.positive_folds>=3 and row.q_primary<=.1)
 result.to_csv(OUT/'ALL_RECEPTOR_GATED_TESTS.csv',index=False);pd.DataFrame(skips).to_csv(OUT/'EXCLUDED_OVERLAPPING_RESPONSES.csv',index=False)
 status={'n_primary_tests':int(primary.sum()),'n_eligible':int(result.eligible.sum()),'causal_calls':0,'T1_context_adopted':False,'formal_release_modified':False}
 (OUT/'STATUS.json').write_text(json.dumps(status,indent=2));print(status,flush=True)
 print(result.loc[result.eligible].to_string(index=False),flush=True)

if __name__=='__main__':run()
