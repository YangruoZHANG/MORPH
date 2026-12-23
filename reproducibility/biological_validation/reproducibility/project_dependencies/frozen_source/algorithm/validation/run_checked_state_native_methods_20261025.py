"""Fresh native methods on identical current state units and supplied sources.

All methods receive exact same observed-member units/counts/common raw-cell
mean PCA and actual source-state ID. Native inference is expression based.
Clinical-stage information is explicit in the NicheForest adapter, not a
recovery-accuracy claim. These supplied-start diagrams are qualitative, not
autonomous root-finding or matched full-population accuracy benchmarks.
"""
import os,sys,json,argparse,traceback
from pathlib import Path
os.environ['NUMBA_DISABLE_JIT']='1'
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='2'
ROOT=Path(__file__).resolve().parents[2]
for p in ['algorithm/validation','algorithm/experimental']:sys.path.insert(0,str(ROOT/p))
import numpy as np
import pandas as pd
import anndata as ad
from scipy import sparse
from run_native_regional_comparison_20261024 import fit
from source_preserving_state_units_v22_20261024 import candidate_from_pcs
from count_spatial_agreement_kernel_v70_20261025 import agreement_graph
from cell_resolved_multipath_v14_20261023 import constructors
from improve_trajectory_continuity_v20_20261024 import fit_cohort
BASE=ROOT/'outputs/Count_spatial_agreement_states_v70_20261025/ensemble'
OUT=BASE/'native_methods'
CASES={'R0':'Stromal','R1':'B_cell','R2':'Malignant_epithelial'}

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--root',required=True,choices=list(CASES));args=ap.parse_args();rid=args.root;identity=CASES[rid];seed=202610440;dest=OUT/rid;dest.mkdir(parents=True,exist_ok=True);units=pd.read_csv(BASE/'EXACT_STATE_UNITS.csv');frame=pd.read_csv(BASE/'WholeCell'/f'{rid}_{identity}/FULL_STATE_NODES.csv');source=frame.loc[frame.is_source_state,'node_id'].to_numpy(int);other=np.setdiff1d(frame.node_id,source);ids=np.sort(np.r_[source,np.random.default_rng(seed).choice(other,min(1200,len(other)),replace=False)]);metadata=units.iloc[ids].copy();metadata.index=metadata.unit_id.astype(str);x=sparse.load_npz(BASE/'EXACT_SUMMED_WholeCell_COUNTS.npz')[ids];a=ad.AnnData(X=x.copy(),obs=metadata.copy());original=ad.read_h5ad(ROOT/'outputs/NicheForest_current_research_freeze_20261024/data/BREAST_ORIGINAL_COUNTS.h5ad',backed='r');a.var_names=original.var_names;a.obsm['spatial']=metadata[['spatial_x','spatial_y']].to_numpy();a.obsm['X_pca']=np.load(BASE/'WholeCell/MEAN_NORMALIZED_RAW_CELL_PC_STATE_FEATURES.npy')[ids];a.uns['iroot']=int(pd.Index(ids).get_loc(int(source[0])));a.uns['source_scope']='One source-state ensemble of fixed observed source-cell members, not an experimental founder.';metadata.assign(is_supplied_source=np.isin(ids,source)).to_csv(dest/'EXACT_SHARED_STATE_UNIT_ROSTER.csv',index=False);a.write_h5ad(dest/'EXACT_SHARED_UNITS_COUNTS_PCA_AND_SOURCE.h5ad',compression='gzip')
 protocol={'root_id':rid,'identity':identity,'deterministic_sample_seed':seed,'n_state_units':len(ids),'n_original_cells_represented':int(metadata.n_raw_cells.sum()),'actual_source_state_IDs':source.tolist(),'same_observed_units_counts_common_PCA_and_source_for_all_methods':True,'unit_coordinates':'Exact observed member representatives; counts are exact member sums, features are mean normalized raw-cell PCs. No artificial intermediate.','native_geometry':'Expression-only published adapters and previously fixed parameters, not forced spatial routes.','root_finding':'Supplied source identical across methods, not autonomous initial-state discovery.','clinical_prior':'DCIS/invasive stage prior used only by the declared NicheForest stage-admissibility adapter; do not claim its forced direction is an independently recovered advantage.','comparative_claim':'Qualitative original-space projection. Full-data Figure1C and1201-unit native samples are not a matched accuracy benchmark; identical-input NicheForest control saved for review.'};(dest/'PROTOCOL.json').write_text(json.dumps(protocol,indent=2))
 g=candidate_from_pcs(a.obsm['X_pca'],a.obsm['spatial'],np.repeat(identity,len(a)));g=agreement_graph(g,metadata.reset_index(drop=True));localmeta=metadata.reset_index(drop=True);localmeta['node_id']=np.arange(len(a));localmeta['is_source_cell']=np.arange(len(a))==a.uns['iroot'];own=fit_cohort(g,localmeta,localmeta);p=own['parent_local'];nodes=own['nodes'];free=np.flatnonzero(p>=0);pd.DataFrame({'source':ids[nodes[p[free]]],'target':ids[nodes[free]]}).to_csv(dest/'MATCHED_NICHEFOREST_EDGES.csv',index=False)
 protocol['matched_nicheforest_root_reachable_units']=len(nodes);protocol['matched_nicheforest_explicit_abstentions']=len(a)-len(nodes);(dest/'PROTOCOL.json').write_text(json.dumps(protocol,indent=2))
 if (dest/'STATUS.json').exists():print((dest/'STATUS.json').read_text());return
 try:status=fit(a,dest,seed)
 except Exception as exc:status=[{'method':'all_native','status':'failed','reason':str(exc)}];(dest/'FAILURE.txt').write_text(traceback.format_exc())
 for r in status:
  r['observations_are_state_units_not_single_cells']=True
  if 'n_cells' in r:r['n_state_units']=r.pop('n_cells')
 (dest/'STATUS.json').write_text(json.dumps(status,indent=2));print(json.dumps(status,indent=2),flush=True)

if __name__=='__main__':main()
