"""Source-radius and molecule perturbations of the explicit stage-prior mode."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='2'
import sys,json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import spearmanr
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'algorithm/experimental'))
from niche_conditioned_identity_forests_v15_20261023 import load,per_identity_candidates
from cell_resolved_multipath_v14_20261023 import support_sets
from stage_admissible_epithelial_v16_20261023 import stage_fit
OUT=ROOT/'outputs/Epithelial_stage_stability_20261024'
PROTOCOL={'molecule_thinning_seeds':[202610450,202610451,202610452,202610453,202610454],
 'source_radii_um':[100,150,200],
 'graph_sensitivities':[{'label':'PC10','pcs':10},{'label':'PC20','pcs':20},{'label':'knn15','knn':15},{'label':'knn50','knn':50}],
 'scope':'Exact published malignant cells and unchanged input root points. Same fixed stage-prior mapping. Do not choose a radius or PC count after seeing a favorable trajectory.',
 'metrics':'Support Jaccard, common-cell order Spearman, stage-frontier/seed counts, all structural invariants. Technical sensitivity only, not replication or evidence that a stage prior is correct.'}

def fit(matrix,obs,roots,radius):
 ff,_=support_sets(matrix,obs,roots,radius);return {k:v for k,item in ff.items() if (v:=stage_fit(matrix,obs,item)) is not None}

def compare(label,base,other):
 rows=[]
 for key,item in base.items():
  if key not in other:rows.append({'variant':label,'root_id':key[0],'abstained':True});continue
  second=other[key];common=np.intersect1d(item['nodes'],second['nodes']);union=np.union1d(item['nodes'],second['nodes'])
  a=pd.Index(item['nodes']).get_indexer(common);b=pd.Index(second['nodes']).get_indexer(common)
  rows.append({'variant':label,'root_id':key[0],'abstained':False,'source_stage':second['source_stage'],'n_seeds':len(second['seeds']),
    'n_nodes':len(second['nodes']),'support_jaccard':len(common)/len(union),'order_spearman':spearmanr(item['tau'][a],second['tau'][b]).statistic,'linear_residual':second['residual']})
 return rows

def run():
 OUT.mkdir(exist_ok=True,parents=True);pp=OUT/'PROTOCOL.json'
 if pp.exists():assert json.loads(pp.read_text())==PROTOCOL
 else:pp.write_text(json.dumps(PROTOCOL,indent=2))
 raw,allcounts,allobs,roots=load();selected=np.flatnonzero(allobs.identity.eq('Malignant_epithelial'))
 counts=allcounts[selected].copy();obs=allobs.iloc[selected].reset_index(drop=True)
 full,_=per_identity_candidates(counts,obs);base=fit(full,obs,roots,150);rows=[]
 for radius in PROTOCOL['source_radii_um']:
  rows.extend(compare(f'radius_{radius}',base,fit(full,obs,roots,radius)));print('epithelial radius',radius,flush=True)
 for cfg in PROTOCOL['graph_sensitivities']:
  matrix,_=per_identity_candidates(counts,obs,**{k:v for k,v in cfg.items() if k!='label'});rows.extend(compare(cfg['label'],base,fit(matrix,obs,roots,150)));print('epithelial graph',cfg['label'],flush=True)
 for seed in PROTOCOL['molecule_thinning_seeds']:
  trial=counts.copy();trial.data=np.random.default_rng(seed).binomial(trial.data.astype(int),.8).astype(float)
  matrix,_=per_identity_candidates(trial,obs);rows.extend(compare('molecule_'+str(seed),base,fit(matrix,obs,roots,150)));print('epithelial thinning',seed,flush=True)
 pd.DataFrame(rows).to_csv(OUT/'ALL_STAGE_SENSITIVITIES.csv',index=False);print(pd.DataFrame(rows).to_string(index=False),flush=True)

if __name__=='__main__':run()
