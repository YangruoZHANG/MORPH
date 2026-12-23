"""Verify output naming contract without changing the original scorer.

Save corrected-format derived backbones and score files separately. No input
counts, fine edges, root flags, program labels or ordering are changed.
"""
import os,sys,json,hashlib
from pathlib import Path
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='2'
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'algorithm/validation'))
import pandas as pd
import numpy as np
import anndata as ad
import score_current_constructor_with_original_metrics_20261024 as S

def normalize_backbone(nodes,backbone):
 fixed=backbone.copy();repairs=[]
 for rid,frame in nodes.groupby('root_id'):
  prefix=str(rid)+'_';branches=set(frame.branch_id.astype(str));assert all(b.startswith(prefix) for b in branches),'Node branch IDs must explicitly include their root.'
  ix=fixed.index[fixed.root_id.eq(rid)]
  for i in ix:
   for col in ['source_state','target_state']:
    value=str(fixed.at[i,col])
    if prefix+value in branches:continue
    if value in branches:
     replacement=value.removeprefix(prefix);fixed.at[i,col]=replacement;repairs.append({'row':int(i),'field':col,'before':value,'after':replacement})
    else:raise ValueError(f'Backbone endpoint {rid}/{value} has no matching node state.')
 return fixed,repairs

def main():
 scorer=ROOT/'algorithm/experimental/final_tree_method_development/run_phase_a_case_v1_1.py';before=hashlib.sha256(scorer.read_bytes()).hexdigest();assert before=='8541e0ef5fdc863843c77ce39d7900ec72e663d48987ee8aec4db465295c5ecd'
 for relative in sys.argv[1:]:
  base=(ROOT/relative).resolve();assert ROOT in base.parents
  for file in sorted(base.glob('*/NODES.csv')):
   folder=file.parent;nodes=pd.read_csv(file);edges=pd.read_csv(folder/'EDGES.csv');backbone=pd.read_csv(folder/'BACKBONE.csv');fixed,repairs=normalize_backbone(nodes,backbone)
   for rid,frame in nodes.groupby('root_id'):
    local=edges.loc[edges.root_id.eq(rid)];names=set(frame.unit_id.astype(str));assert set(local.source_name.astype(str))<=names and set(local.target_name.astype(str))<=names
   case=folder.name;a=ad.read_h5ad(ROOT/'outputs/Local_state_geometry_v31_20261024/independent_simulation'/case/'EXACT_COUNTS_AND_TRUTH.h5ad');seeds=[int(a.obs_names.get_loc(s)) for s in S.roots_from_truth(a)];truth=S.truth_context(a,list(map(str,a.uns['roots'])),seeds)
   metrics=S.Q.t0_metrics(str(a.uns['condition']),base.parent.name,{'nodes':nodes,'edges':edges,'backbone':fixed},truth);old=pd.read_csv(folder/'UNCHANGED_ORIGINAL_SCORER.csv')
   for col in ['fine_edge_F1','branch_ARI_rootwise','pseudotime_spearman']:
    np.testing.assert_allclose(old.set_index('root_id')[col],metrics.set_index('root_id')[col],equal_nan=True,atol=1e-12)
   fixed.to_csv(folder/'BACKBONE_CONTRACT_VERIFIED.csv',index=False);metrics.to_csv(folder/'UNCHANGED_ORIGINAL_SCORER_CONTRACT_VERIFIED.csv',index=False)
   audit={'n_backbone_prefix_fields_normalized':len(repairs),'repairs':repairs,'original_prediction_files_overwritten':False,'counts_roots_fine_edges_labels_and_order_changed':False,'original_scorer_sha256':before,'reported_fine_F1_branch_ARI_and_PT_unchanged':True,'warning':'Other backbone-based metrics must use the contract-verified score file, not a previous prefix-unchecked file.'};(folder/'SCORE_CONTRACT_VERIFICATION.json').write_text(json.dumps(audit,indent=2))
  print('Score output contract verified',relative,flush=True)
 assert hashlib.sha256(scorer.read_bytes()).hexdigest()==before

if __name__=='__main__':main()
