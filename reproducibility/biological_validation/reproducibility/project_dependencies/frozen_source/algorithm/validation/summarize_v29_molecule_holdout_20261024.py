"""Finish the prespecified paired spatial-block evaluation, no threshold search."""
import os,sys,json
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='2'
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'algorithm/experimental'))
from root_region_state_forest_v5_20261023 import bh
import numpy as np
import pandas as pd
OUT=ROOT/'outputs/Real_program_consistency_v29_20261024/molecule_holdout'
BASE=ROOT/'outputs/NicheForest_current_research_freeze_20261024'

def main():
 protocol=json.loads((OUT/'PROTOCOL.json').read_text());obs=pd.read_csv(BASE/'data/MODEL_CELL_INPUT.csv').set_index('node_id');rows=[];summary=[]
 for rid,identity in [('R0','Stromal'),('R1','B_cell'),('R2','Malignant_epithelial')]:
  frames=[];folds=[]
  for seed in protocol['splits']:
   folder=OUT/f'{rid}_{identity}'/str(seed);f=pd.read_csv(folder/'VALIDATION_CELL_SCORES.csv').set_index('node_id');frames.append(f)
   folds.append(json.loads((folder/'AUDIT.json').read_text()))
  common=frames[0].index
  for f in frames[1:]:common=common.intersection(f.index)
  avg=sum(f.loc[common] for f in frames)/len(frames);avg.to_csv(OUT/f'{rid}_COMMON_CELL_MEAN_SCORES.csv',index_label='node_id');xy=obs.loc[common,['spatial_x','spatial_y']].to_numpy()
  delta=avg.delta_program_log_score.to_numpy();effect=float(delta.sum()/avg.n_validation_molecules.sum());direct=float(avg.delta_fine_parent_log_score.sum()/avg.n_validation_molecules.sum())
  fold_positive=all(f['program_log_score_gain_per_molecule']>0 for f in folds)
  summary.append({'root_id':rid,'identity':identity,'n_common_original_cells':len(common),'mean_validation_molecules':float(avg.n_validation_molecules.sum()),'program_log_score_gain_per_molecule':effect,'fine_parent_log_score_gain_per_molecule_secondary':direct,'all_technical_splits_positive':fold_positive})
  for scale in [250,500,750]:
   _,block=np.unique(np.floor(xy/scale).astype(int),axis=0,return_inverse=True);sums=np.bincount(block,weights=delta);rng=np.random.default_rng(202611900+int(rid[1])*1000+scale);exceed=0
   for start in range(0,9999,1000):
    null=np.abs(rng.choice([-1,1],size=(min(1000,9999-start),len(sums)))@sums);exceed+=np.sum(null>=abs(sums.sum()))
   p=(1+exceed)/10000 if len(sums)>=12 else 1.
   rows.append({'root_id':rid,'identity':identity,'block_scale_um':scale,'n_spatial_blocks':len(sums),'paired_program_log_score_gain_per_molecule':effect,'two_sided_block_sign_flip_p':p,'all_technical_splits_positive':fold_positive})
 result=pd.DataFrame(rows);result['q_joint_9_tests']=bh(result.two_sided_block_sign_flip_p);result['pass']=result.paired_program_log_score_gain_per_molecule.gt(0)&result.all_technical_splits_positive&result.q_joint_9_tests.le(.1)&result.n_spatial_blocks.ge(12)
 result.to_csv(OUT/'PAIRED_SPATIAL_BLOCK_TESTS.csv',index=False);pd.DataFrame(summary).to_csv(OUT/'PAIRED_EFFECT_SUMMARY.csv',index=False)
 (OUT/'PRESPECIFIED_MOLECULE_HOLDOUT_DECISION.json').write_text(json.dumps({'primary_ancestral_program_emission_gate_pass':bool(result['pass'].all()),'same_original_cells_paired':True,'n_independent_biological_replicates':1,'technical_splits_not_biological_replicates':True,'all_primary_hypotheses_corrected_jointly':9,'secondary_fine_parent_effects_are_descriptive':True,'full_release_accepted':False},indent=2));print(result.to_string(index=False));print(pd.DataFrame(summary).to_string(index=False))

if __name__=='__main__':main()
