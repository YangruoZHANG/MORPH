"""Molecule-held-out validation of learned ancestral-state emission profiles.

Program labels, graph, root support, order and both forests are learned only
from the construction molecule counts. No validation molecule enters a feature,
label, program profile or parent decision. Spatial blocks, not cells/technical
splits, are uncertainty units. Not a lineage/biological-replication benchmark.
"""
import os,sys,json,argparse
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='2'
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
for p in ['algorithm/experimental','algorithm/experimental/final_tree_method_development']:sys.path.insert(0,str(ROOT/p))
import source_preserving_state_units_v22_20261024 as M
import branch_program_estimator_v9 as B
from cell_resolved_multipath_v14_20261023 import candidate,support_sets,constructors
from stage_admissible_epithelial_v16_20261023 import stage_fit
from program_consistent_parent_v29_20261024 import reconstruct
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn import set_config
set_config(working_memory=64)
OUT=ROOT/'outputs/Real_program_consistency_v29_20261024/molecule_holdout'
CASES=[('R0','Stromal'),('R1','B_cell'),('R2','Malignant_epithelial')]
PROTOCOL={'splits':[202611800,202611801,202611802],'counts':'Independent binomial80%construction/20%validation molecule allocations conditional on original observed counts. Three technical splits of one section; not3 independent biological replicates.','pipeline':'For each split rebuild original raw count features/candidates, root affinities, supports, fine potential, original programs and both forests using construction counts ONLY. Supplied spatial roots/identities/stage are priors.','emission':'Parent learned-program construction count profile, leave-child-out when same program, Jeffreys0.5 per-gene Dirichlet pseudocount, predict validation molecules of child. Same profile estimator for original and revised parent. Fine-parent profile is a separately reported secondary diagnostic.','primary':'Validation multinomial log-score improvement per molecule for ancestral program profile. Average paired per-cell scores over the3 technical splits on common evaluated cells; spatial-block sign-flip at250/500/750um,9999draws, at least12blocks; BH jointly over3roots x3scales.','acceptance':'All3 roots positive mean improvement, positive fold effects (technical consistency), and q<=.1all3blockscales. No expected ancestry/cell-conversion/causal claim.','selection':'Methods and cases fixed before these molecule outcomes. No radius/program-count/curve-shape tuning and no reusing the target molecules for programs.'}

def log_scores(train,valid,ids,old,new,program):
 _,labels=np.unique(program,return_inverse=True);profiles=np.zeros((labels.max()+1,train.shape[1]))
 np.add.at(profiles,labels,train[ids]);rows=[]
 for v in np.flatnonzero(old>=0):
  child=int(ids[v]);y=valid[child];tot=float(y.sum())
  if tot<=0:continue
  scores={}
  for name,parent in [('old',old[v]),('new',new[v])]:
   group=labels[parent];profile=profiles[group].copy()
   if labels[v]==group:profile-=train[child]
   profile=np.maximum(profile,0)+.5;profile/=profile.sum()
   direct=train[int(ids[parent])]+.5;direct/=direct.sum()
   scores[name]=(float(y@np.log(profile)),float(y@np.log(direct)))
  rows.append({'node_id':child,'n_validation_molecules':tot,'delta_program_log_score':scores['new'][0]-scores['old'][0],'delta_fine_parent_log_score':scores['new'][1]-scores['old'][1],'old_program_log_score':scores['old'][0],'new_program_log_score':scores['new'][0]})
 return pd.DataFrame(rows)

def main():
 global OUT
 p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--identity',required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--count-evidence',action='store_true');args=p.parse_args()
 estimator=B
 if args.count_evidence:
  import count_evidence_state_estimator_v37_20261024 as estimator
  OUT=ROOT/'outputs/Count_evidence_state_revision_v37_20261024/molecule_holdout'
  PROTOCOL.update({'splits':[202614000,202614001,202614002],'pipeline':'Fresh technical allocations: rebuild count-aware candidate graph, supports, order, Pearson-residual stable state proposal plus K1 profile evidence, and both parent forests from construction molecules ONLY. No reference labels or target molecule counts enter fitting.','selection':'Component follow-up after normalization diagnostics. Not independent confirmation of whole-model superiority; no biological replication.','acceptance':'Report all fold effects; no automatic publication acceptance or transfer of earlier q-values.'})
 assert (args.root,args.identity) in CASES and args.seed in PROTOCOL['splits']
 OUT.mkdir(parents=True,exist_ok=True);(OUT/'PROTOCOL.json').write_text(json.dumps(PROTOCOL,indent=2));dest=OUT/f'{args.root}_{args.identity}'/str(args.seed);dest.mkdir(parents=True,exist_ok=True)
 if (dest/'VALIDATION_CELL_SCORES.csv').exists():print('complete checkpoint retained',dest,flush=True);return
 raw,obs,oldnodes,roots=M.load();counts=sparse.csr_matrix(raw.X)[obs.raw_row.to_numpy(int)].astype(float);train=counts.copy();train.data=np.random.default_rng(args.seed).binomial(counts.data.astype(int),.8).astype(float);valid=counts-train
 ix=np.flatnonzero(obs.identity.to_numpy()==args.identity);local,pc=candidate(train[ix].toarray(),obs.iloc[ix][['spatial_x','spatial_y']].to_numpy(),np.repeat(args.identity,len(ix)));coo=local.tocoo();g=sparse.csr_matrix((coo.data,(ix[coo.row],ix[coo.col])),shape=counts.shape[:1]*2)
 supports,audit=support_sets(g,obs,roots);item=supports[args.root,args.identity];fit=stage_fit(g,obs,item) if args.identity=='Malignant_epithelial' else constructors(g,item);ids=fit['nodes'];sub=g[ids][:,ids].tocoo()
 if args.identity=='Malignant_epithelial':
  stage=obs.published_cell_type.map({'DCIS_1':0,'DCIS_2':0,'Invasive_Tumor':1,'Prolif_Invasive_Tumor':1}).to_numpy();keep=stage[ids[sub.col]]<=stage[ids[sub.row]];sub=sparse.csr_matrix((sub.data[keep],(sub.row[keep],sub.col[keep])),shape=sub.shape)
 else:sub=sub.tocsr()
 print('learn programs from construction molecules only',args.root,args.seed,len(ids),flush=True)
 dense=train.toarray();labels,selection=estimator.stable_hvg_kmeans(dense,list(map(int,ids)),complexity_penalty=.1);program=np.array([labels[int(i)] for i in ids]);new,record=reconstruct(sub,np.exp(-fit['tau']),fit['parent_local'],ids,program)
 scores=log_scores(dense,valid.toarray(),ids,fit['parent_local'],new,program);scores.to_csv(dest/'VALIDATION_CELL_SCORES.csv',index=False);pd.DataFrame(selection).to_csv(dest/'PROGRAM_SELECTION.csv',index=False)
 pd.DataFrame({'node_id':ids,'old_parent':np.where(fit['parent_local']>=0,ids[np.maximum(fit['parent_local'],0)],-1),'new_parent':np.where(new>=0,ids[np.maximum(new,0)],-1),'construction_only_pseudotime':fit['tau'],'construction_only_program':program}).to_csv(dest/'EXACT_TRAINING_RECONSTRUCTION.csv',index=False)
 record.update({'root_id':args.root,'identity':args.identity,'molecule_seed':args.seed,'n_evaluated_original_cells':len(scores),'n_validation_molecules':int(scores.n_validation_molecules.sum()),'program_log_score_gain_per_molecule':float(scores.delta_program_log_score.sum()/scores.n_validation_molecules.sum()),'fine_parent_log_score_gain_per_molecule':float(scores.delta_fine_parent_log_score.sum()/scores.n_validation_molecules.sum()),'final_accepted':False});(dest/'AUDIT.json').write_text(json.dumps(record,indent=2));print(record,flush=True)

if __name__=='__main__':main()
