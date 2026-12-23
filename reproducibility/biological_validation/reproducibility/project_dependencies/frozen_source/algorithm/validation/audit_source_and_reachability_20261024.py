"""Locate support loss and source heterogeneity without changing any fit."""
import os,sys,json
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='2'
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'algorithm/visualization'))
import draw_research_freeze_20261024 as F
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import dijkstra,connected_components
from scipy.stats import spearmanr
from scipy.spatial import cKDTree
OUT=ROOT/'outputs/Tree_root_cause_audit_20261024'

def main():
 d=F.load();classes=F.marker_classes(d);rows=[];mix=[];matched=[]
 for rid,identity in F.CASES:
  n=d['nodes'].loc[d['nodes'].root_id.eq(rid)&d['nodes'].identity.eq(identity)]
  local=pd.read_csv(ROOT/f'outputs/Trajectory_continuity_revision_20261024/{rid}_NODES.csv')
  ids=n.node_id.to_numpy(int);seeds=n.loc[n.is_source_cell.astype(str).str.lower().eq('true'),'node_id'].to_numpy(int)
  g=sparse.load_npz(ROOT/f'outputs/Trajectory_continuity_revision_20261024/{rid}_CANDIDATES.npz')
  sub=g[ids][:,ids];si=pd.Index(ids).get_indexer(seeds)
  pre=np.isfinite(dijkstra(sub,directed=False,indices=si,min_only=True))
  nc,component=connected_components(sub,directed=False)
  for layer in ['published_cell_type','display_class']:
   values=d['obs'][layer] if layer=='published_cell_type' else classes.display_class
   for label,count in values.iloc[seeds].value_counts().items():mix.append({'root_id':rid,'identity':identity,'field':layer,'source_label':label,'n_sources':int(count),'fraction_sources':float(count/len(seeds))})
  root=d['roots'].loc[rid,['x','y']].to_numpy(float);lid=local.node_id.to_numpy(int)
  spatial_distance=np.linalg.norm(d['model_xy'][lid]-root,axis=1)
  nearest_source=cKDTree(d['model_xy'][seeds]).query(d['model_xy'][lid])[0]
  rows.append({'root_id':rid,'identity':identity,'unchanged_anchor_x':root[0],'unchanged_anchor_y':root[1],'frozen_cohort_cells':len(n),'source_cells':len(seeds),'physical_graph_components_before_stage_prior':int(nc),'source_reachable_before_stage_prior':int(pre.sum()),'retained_after_stage_prior':len(local),'source_reachable_fraction':len(local)/len(n),'local_order_vs_anchor_distance_spearman':float(spearmanr(local.pseudotime,spatial_distance).statistic),'local_order_vs_nearest_source_distance_spearman':float(spearmanr(local.pseudotime,nearest_source).statistic)})
  folder=F.native_edges(rid,'PAGA_DPT')[1];shared=pd.read_csv(folder/'EXACT_SHARED_CELLS_AND_SEED.csv',dtype={'cell_name':str})
  own=pd.read_csv(folder/'MATCHED_SINGLE_SEED_NICHEFOREST_EDGES.csv')
  allset=set(shared.node_id);assert set(own.source)|set(own.target)<=allset
  ed=own[['source','target']].drop_duplicates().to_numpy(int);length=np.linalg.norm(d['model_xy'][ed[:,0]]-d['model_xy'][ed[:,1]],axis=1)
  matched.append({'root_id':rid,'identity':identity,'same_native_input_cells':len(shared),'single_actual_supplied_seed_node':int(shared.loc[shared.is_supplied_seed.astype(str).str.lower().eq('true'),'node_id'].iloc[0]),'own_full_tree_edges_on_native_input':len(ed),'own_edge_median_um':float(np.median(length)),'own_fraction_edges_over150um':float(np.mean(length>150)),'scope':'Same sampled cells/single seed; own reciprocal graph versus native method graph, not the multi-source full-data spatial model.'})
 pd.DataFrame(rows).to_csv(OUT/'SOURCE_REACHABILITY_AND_DISTANCE.csv',index=False)
 pd.DataFrame(mix).to_csv(OUT/'ACTUAL_SOURCE_LABEL_COMPOSITION.csv',index=False)
 pd.DataFrame(matched).to_csv(OUT/'MATCHED_INPUT_NICHEFOREST_AUDIT.csv',index=False)
 print(pd.DataFrame(rows).to_string(index=False),flush=True)
 print(pd.DataFrame(mix).to_string(index=False),flush=True)
 print(pd.DataFrame(matched).to_string(index=False),flush=True)

if __name__=='__main__':main()
