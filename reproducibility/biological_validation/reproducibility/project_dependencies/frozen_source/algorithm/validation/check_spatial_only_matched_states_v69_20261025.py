"""Challenge molecular-state evidence with a matched pure-spatial null.

Use ALL ten previously eligible mechanism/remainder panels, every forest and
both count views. Whole target panels and identity priors are excluded from
molecular inference. Both models are re-solved on EXACTLY the same surviving
source-connected nodes and exact sources. Spatial support losses are reported;
no interpolation, bridge, selected good-looking trajectory or new gene set.
"""
import os,sys,json
from pathlib import Path
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='2'
ROOT=Path(__file__).resolve().parents[2]
for p in ['algorithm/validation','algorithm/experimental']:sys.path.insert(0,str(ROOT/p))
import numpy as np
import pandas as pd
import anndata as ad
from scipy import sparse
from scipy.stats import spearmanr
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from rebuild_regional_source_ensembles_v63_20261025 import BASE,CORE,OUT,geometry,supports,fit,MARKERS,test,bh
from improve_trajectory_continuity_v20_20261024 import fit_cohort
from validate_regional_ensemble_catalog_v64_20261025 import applicability
DEST=ROOT/'outputs/Matched_spatial_only_state_control_v69_20261025'
if os.environ.get('NICHEFOREST_COUNT_SPATIAL_AGREEMENT')=='1':
 DEST=ROOT/'outputs/Count_spatial_agreement_spatial_control_v70_20261025'

def physical_candidates(units):
 xy=units[['spatial_x','spatial_y']].to_numpy();u=[];v=[];scales=np.ones(len(units))
 for identity in units.identity.unique():
  ids=np.flatnonzero(units.identity.eq(identity));k=min(30,len(ids)-1)
  if k<1:continue
  distances,neighbors=NearestNeighbors(n_neighbors=k+1).fit(xy[ids]).kneighbors(xy[ids])
  for row,node in enumerate(ids):
   good=neighbors[row]!=row;nn=neighbors[row][good][:k];dd=distances[row][good][:k];scales[node]=max(float(dd[-1]),1e-8);u.extend(np.repeat(node,len(nn)));v.extend(ids[nn])
 directed=sparse.csr_matrix((np.ones(len(u)),(u,v)),shape=(len(units),len(units)));coo=directed.multiply(directed.T).tocoo();keep=coo.row<coo.col;u=coo.row[keep];v=coo.col[keep];distance=np.linalg.norm(xy[u]-xy[v],axis=1);cost=distance/np.sqrt(scales[u]*scales[v])+.1*distance/(distance+350);return sparse.csr_matrix((np.r_[cost,cost],(np.r_[u,v],np.r_[v,u])),shape=directed.shape)

def exact_matched_fits(molecular,physical,units,full):
 # Pruning one graph can remove a bridge used by the other graph. Alternate
 # source-reachability pruning until the shared induced node set is a fixed
 # point in BOTH graphs. Never compare only superficially matched populations.
 ids=full['nodes'].copy();rounds=0
 while True:
  rounds+=1;frame=units.iloc[ids].copy();frame['is_source_cell']=np.isin(ids,full['seeds']);spatial=fit_cohort(physical,units,frame);frame=units.iloc[spatial['nodes']].copy();frame['is_source_cell']=np.isin(spatial['nodes'],full['seeds']);model=fit_cohort(molecular,units,frame)
  if np.array_equal(model['nodes'],spatial['nodes']):
   np.testing.assert_array_equal(np.sort(model['seeds']),np.sort(spatial['seeds']));return model,spatial,rounds
  if len(model['nodes'])>=len(ids):raise AssertionError('Common reachable-core iteration did not shrink or converge.')
  ids=model['nodes']

def main():
 DEST.mkdir(parents=True,exist_ok=True);protocol={'scope':'All10existing eligible mechanism/nonidentity-remainder panels, not favorable-program selection. Spatial-only geometry as a negative/alternative explanatory control.','spatial_graph':'Within-identity reciprocal30physicalNN, self-scaled physical distance plus same bounded0.1*d/(d+350). No molecular feature, spatial edge cap or tuned coefficient. Same source boundary and.97potential solver.','strict_matching':'For each held-panel molecular support, first retain its induced spatial-graph source-reachable states, then refit BOTH molecular and spatial models on that identical subset. Assert identical fitted node/source IDs; report every lost node. Identity and stage priors equal.','functional_response':'Same original nuclear count programs, entire parent panel excluded before molecular normalization/geometry, all27identity-prior genes excluded. Same depth/area/unit-mass/x/y controls and spatial block tests.','inference':'Exploratory same-section explanation control; neither spatial covariance nor higher gene-state association proves ancestry. Whole and nuclear feature views are not independent biological replicates.'};(DEST/'PROTOCOL.json').write_text(json.dumps(protocol,indent=2));raw=ad.read_h5ad(BASE/'data/BREAST_ORIGINAL_COUNTS.h5ad');genes=pd.Index(raw.var_names);obs=pd.read_csv(CORE/'EXACT_CORE_CELL_INPUT.csv');src=OUT/'ensemble';units=pd.read_csv(src/'EXACT_STATE_UNITS.csv');mean=sparse.load_npz(src/'MEAN_STATE_OPERATOR.npz');rows=obs.raw_row.to_numpy(int);nuc=sparse.load_npz(ROOT/'outputs/Original_nuclear_molecule_audit_v46_20261024/NUCLEAR_Q20_ORIGINAL_CELL_GENE_ORDER.npz')[rows];views={'WholeCell':sparse.csr_matrix(raw.X)[rows],'Nuclear':nuc};physical=physical_candidates(units);sparse.save_npz(DEST/'EXACT_PURE_SPATIAL_CANDIDATES.npz',physical);prior=genes.get_indexer(sorted(set(sum(MARKERS.values(),[]))));retained=np.setdiff1d(np.arange(raw.n_vars),prior);cat=pd.read_csv(src/'LOCKED_MECHANISM_AND_REMAINDER_PANEL_CATALOG.csv');cells=pd.read_csv(BASE/'data/PUBLISHED_CELL_METADATA.csv',dtype={'cell_name':str});meta=pd.read_csv(ROOT/'data/external_prior_knowledge/breast_original_study_reference/xe1_cells.csv.gz').set_index('cell_id');area=mean@np.log1p(meta.loc[cells.iloc[rows].cell_name.astype(int)].nucleus_area.to_numpy());xy=units[['spatial_x','spatial_y']].to_numpy();records=[]
 for index,panel in cat.loc[cat.eligible].iterrows():
  target=genes.get_indexer(panel.nonidentity_score_genes.split(';'));held=genes.get_indexer(panel.entire_withheld_panel.split(';'));train=np.setdiff1d(retained,held);dep=np.maximum(np.asarray(nuc[:,np.setdiff1d(np.arange(raw.n_vars),held)].sum(1)).ravel(),1);value=np.log1p(nuc[:,target].toarray()/dep[:,None]*np.median(dep));z=np.zeros_like(value)
  for identity in obs.identity.unique():
   ids=np.flatnonzero(obs.identity.eq(identity));z[ids]=StandardScaler().fit_transform(value[ids])
  z=np.asarray(mean@z);score=z.mean(1);depth=np.asarray(mean@np.log1p(dep)).ravel()
  for view,x in views.items():
   file=DEST/f'PANEL_{index:02d}_{view}.json'
   if file.exists():records.extend(json.loads(file.read_text())['tests']);continue
   molecular,_=geometry(x,obs,units,mean,train);items,_=supports(molecular,units);tests=[]
   for key,item in items.items():
    full=fit(molecular,units,key,item);f,spatial,matching_rounds=exact_matched_fits(molecular,physical,units,full);ids=f['nodes']
    for name,model in [('Matched_Molecular',f),('Matched_SpatialOnly',spatial)]:
     rec=test(model,'tau',score,z,depth,area,xy,800+int(index),extra_nuisance=np.log1p(units.n_raw_cells.to_numpy()));rec.update({'panel':panel['name'],'root_id':key[0],'identity':key[1],'count_view':view,'method':name,'n_original_molecular_support_units':len(full['nodes']),'n_exactly_matched_units':len(ids),'fraction_original_support_retained':len(ids)/len(full['nodes']),'common_source_connected_core_iterations':matching_rounds,'identity_applicable':applicability(panel['name'],key[1]),'exact_same_node_and_source_IDs':True});tests.append(rec)
   file.write_text(json.dumps({'entire_target_parent_panel_withheld':panel.entire_withheld_panel.split(';'),'tests':tests},indent=2));records.extend(tests);print(view,panel['name'],'exact matched spatial control complete',flush=True)
 a=pd.DataFrame(records)
 for scale in [250,500,750]:a[f'q_family_{scale}']=bh(a[f'p_{scale}'].to_numpy())
 a.to_csv(DEST/'EVERY_MATCHED_CONTROL_TEST.csv',index=False);keys=['panel','root_id','identity','count_view'];comparison=a.loc[a.method.eq('Matched_Molecular')].merge(a.loc[a.method.eq('Matched_SpatialOnly')],on=keys,suffixes=('_molecular','_spatial'));comparison['absolute_rho_gain_over_spatial']=comparison.partial_rho_molecular.abs()-comparison.partial_rho_spatial.abs();comparison.to_csv(DEST/'ALL_MOLECULAR_VS_SPATIAL_EFFECTS.csv',index=False);print(comparison.loc[comparison.identity_applicable_molecular,['root_id','identity','panel','count_view','partial_rho_molecular','partial_rho_spatial','absolute_rho_gain_over_spatial']].to_string(index=False))

if __name__=='__main__':main()
