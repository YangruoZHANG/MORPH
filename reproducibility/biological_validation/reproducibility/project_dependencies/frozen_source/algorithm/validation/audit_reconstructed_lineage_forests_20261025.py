"""Actual parent/source/coordinate audit; never select a tree by appearance."""
import sys,json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import spearmanr
ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'outputs/NicheForest_current_research_freeze_20261024'

def main():
 oldobs=pd.read_csv(BASE/'data/MODEL_CELL_INPUT.csv');oldnodes=pd.read_csv(BASE/'forest/FINAL_NODE_ASSIGNMENTS.csv');oldedges=pd.read_csv(BASE/'forest/FINAL_DIRECTED_EDGES.csv');protected=ROOT/'data/选择的root/selected_roots_breast.csv';rootsha=hashlib.sha256(protected.read_bytes()).hexdigest();assert rootsha=='baba3838c27d42a392707c95f1dc7a4e4491a4af914ef1abc5db27efba9f7fc2'
 for relative in sys.argv[1:]:
  core=(ROOT/relative).resolve();assert ROOT in core.parents;rows=[];source_rows=[]
  for view in ['WholeCell','Nuclear']:
   graph=sparse.load_npz(core/view/'FULL_CANDIDATE_COSTS.npz')
   for file in sorted((core/view).glob('*/FULL_NODE_ASSIGNMENTS.csv')):
    rid,identity=file.parent.name.split('_',1);frame=pd.read_csv(file);edges=pd.read_csv(file.parent/'FULL_DIRECTED_EDGES.csv');n=len(frame);ids=frame.node_id.to_numpy(int);rawids=frame.original_model_node_id.to_numpy(int);lookup=frame.set_index('node_id');original_lookup=frame.set_index('original_model_node_id');u=edges.source_core_node_id.to_numpy(int);v=edges.target_core_node_id.to_numpy(int);assert edges.target_core_node_id.is_unique
    assert (lookup.loc[u].pseudotime.to_numpy()<lookup.loc[v].pseudotime.to_numpy()).all();assert (np.asarray(graph[v,u]).ravel()>0).all();assert (lookup.loc[u].identity.to_numpy()==lookup.loc[v].identity.to_numpy()).all()
    error=float(np.max(np.abs(frame[['spatial_x','spatial_y']].to_numpy()-oldobs.iloc[rawids][['spatial_x','spatial_y']].to_numpy())));assert error<=1e-10
    sources=set(ids)-set(v);declared=set(frame.loc[frame.is_regional_source,'node_id'].astype(int));assert sources==declared
    if identity=='Malignant_epithelial':
     stage=lookup.published_cell_type.map({'DCIS_1':0,'DCIS_2':0,'Invasive_Tumor':1,'Prolif_Invasive_Tumor':1});assert (stage.loc[u].to_numpy()<=stage.loc[v].to_numpy()).all()
    old=oldedges.loc[oldedges.root_id.eq(rid)&oldedges.identity.eq(identity)].set_index('target').source;new=edges.set_index('target_original_model_node_id').source_original_model_node_id;common=new.index.intersection(old.index);old_parent_retained=old.loc[common].isin(rawids);changed=new.loc[common]!=old.loc[common];oldframe=oldnodes.loc[oldnodes.root_id.eq(rid)&oldnodes.identity.eq(identity)].set_index('node_id');paired=original_lookup.index.intersection(oldframe.index);rho=float(spearmanr(original_lookup.loc[paired].pseudotime,oldframe.loc[paired].pseudotime).statistic) if len(paired)>2 else None
    # Actual root-to-tip chain length is an audit only, not a fitting/selection
    # criterion or a claim that transcriptional edges are physical migration.
    positions=pd.Index(ids);localparent=np.full(n,-1,int);localparent[positions.get_indexer(v)]=positions.get_indexer(u);tau=frame.pseudotime.to_numpy();hops=np.zeros(n,int);length=np.zeros(n);xy=frame[['spatial_x','spatial_y']].to_numpy()
    for q in np.argsort(tau,kind='stable'):
     p=localparent[q]
     if p>=0:hops[q]=hops[p]+1;length[q]=length[p]+float(np.linalg.norm(xy[q]-xy[p]))
    children=np.bincount(localparent[localparent>=0],minlength=n);tips=np.flatnonzero(children==0);edgelength=np.linalg.norm(lookup.loc[u][['spatial_x','spatial_y']].to_numpy()-lookup.loc[v][['spatial_x','spatial_y']].to_numpy(),axis=1)
    record={'count_view':view,'root_id':rid,'identity':identity,'n_cells':n,'n_edges':len(edges),'n_actual_regional_sources':len(sources),'n_parent_pairs_comparable_to_old':len(common),'actual_parent_changes_on_common_children':int(changed.sum()),'parent_changes_even_when_old_parent_still_retained':int((changed&old_parent_retained).sum()),'parent_changes_due_to_old_parent_not_retained':int((changed&~old_parent_retained).sum()),'new_order_SR_to_old_on_common_cells':rho,'max_coordinate_CSV_roundtrip_error_um':error,'n_measured_tips':len(tips),'max_actual_parent_chain_edges':int(hops.max()),'median_actual_tip_chain_edges':float(np.median(hops[tips])),'median_projected_edge_length_um':float(np.median(edgelength)),'max_projected_root_tip_chain_length_um_NOT_MIGRATION':float(length.max()),'all_edges_identity_compatible':True,'all_edges_observed_count_candidates':True,'strict_order_no_cycles':True,'original_anchor_input_unchanged':True,'old_single_root_metacell_preservation_claimed':False};rows.append(record)
    for q in sorted(sources):
     row=lookup.loc[q];source_rows.append({'count_view':view,'root_id':rid,'identity':identity,'core_node_id':q,'original_model_node_id':int(row.original_model_node_id),'original_cell_name':str(row.cell_name),'spatial_x':float(row.spatial_x),'spatial_y':float(row.spatial_y)})
  pd.DataFrame(rows).to_csv(core/'ACTUAL_TOPOLOGY_SOURCE_AND_COORDINATE_AUDIT.csv',index=False);source=pd.DataFrame(source_rows);source.to_csv(core/'EXACT_OBSERVED_REGIONAL_SOURCE_CELL_CONTRACT.csv',index=False)
  for key,a in source.groupby(['root_id','identity']):
   if a.count_view.nunique()==2:
    b=a.loc[a.count_view.eq('WholeCell')].original_model_node_id;c=a.loc[a.count_view.eq('Nuclear')].original_model_node_id;assert set(b)==set(c),'Count-view comparison changed source-cell IDs.'
  (core/'SOURCE_CONTRACT_SHA256.json').write_text(json.dumps({'original_anchor_input_sha256':rootsha,'checked_source_contract_sha256':hashlib.sha256((core/'EXACT_OBSERVED_REGIONAL_SOURCE_CELL_CONTRACT.csv').read_bytes()).hexdigest(),'n_forests_audited':len(rows),'raw_coordinates_never_displaced':True,'regional_sources_explicit_not_single_founder_cells':True,'projection_lengths_not_biological_migration':True},indent=2));print(relative,'actual topology/coordinates/sources passed',len(rows),'forests',flush=True)

if __name__=='__main__':main()
