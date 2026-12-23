from pathlib import Path
import sys,json,hashlib
import numpy as np
import pandas as pd
from scipy.stats import rankdata,ttest_1samp,spearmanr
O=Path(__file__).resolve().parent;R=O.parents[1];B=R/'outputs/biological_reference_validation_20261121';A=R/'outputs/biological_consistency_comprehensive_audit_20261125'
sys.path.insert(0,str(O.parent/'external_biology'))
sys.path.insert(0,str(R/'validation/external_biology'))
sys.path.insert(0,str(O/'vendor'))
from run_all import paths
P=paths(R);LOCK=json.loads((O/'PROTOCOL_LOCK.json').read_text(encoding='utf-8'))
if (O/'statistical_inputs/input_map.json').exists():
 local=O/'statistical_inputs';P.update({k:local/v for k,v in json.loads((local/'input_map.json').read_text(encoding='utf-8')).items()});B=local/'base';A=local/'prior_audit'
if hasattr(sys.stdout,'reconfigure'):sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr,'reconfigure'):sys.stderr.reconfigure(encoding='utf-8')
COHORTS=LOCK['cohorts'];VIEWS=LOCK['views'];SCALES=LOCK['spatial']['scales_um'];SEED=LOCK['spatial']['seed']
INPUTS=set();
def read(p,**kwargs):
 p=Path(p);INPUTS.add(p.resolve());return pd.read_parquet(p) if p.suffix=='.parquet' else pd.read_csv(p,**kwargs)
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(d,name):pd.DataFrame(d).to_csv(O/name,index=False)
def bh(p):
 p=np.nan_to_num(np.asarray(p,float),nan=1);i=np.argsort(p);v=np.empty(len(p));v[i]=np.minimum.accumulate((p[i]*len(p)/np.arange(1,len(p)+1))[::-1])[::-1];return np.minimum(v,1)
def classify(v):
 r=np.ptp(v)
 if r<=1e-12:return 'flat'
 d=np.diff(v);tol=.1*r
 if (d>=-tol).all():return ['early_activation','intermediate_activation','late_activation'][int(np.argmax(d))] if (d>tol).sum()==1 else 'monotonic_increase'
 if (d<=tol).all():return 'monotonic_decrease'
 if np.argmax(v) in [1,2] and max(v[0],v[3])<max(v)-tol:return 'intermediate_activation'
 if np.argmin(v) in [1,2] and min(v[0],v[3])>min(v)+tol:return 'transient_repression'
 return 'other_nonmonotonic'
def quartiles(t):return np.minimum(((rankdata(t,method='average')-1)/max(len(t)-1,1)*4).astype(int),3)
def blocks(n,scale):return np.unique(np.floor(n[['spatial_x','spatial_y']].to_numpy()/scale).astype(int),axis=0,return_inverse=True)[1]
def load():
 meta=read(B/'data/target_states.parquet');cat=read(P['catalog']);scores=read(P['fig6_program_scores']).set_index('node_id')
 z={}
 for view in VIEWS:
  p=B/f'data/state_expression_{view}.npz';INPUTS.add(p.resolve());d=np.load(p,allow_pickle=True);z[view]=(d['expression'],list(d['genes']))
 return meta,cat,scores,z
def all_sets(genes,cat):
 sets=[];universe=set(genes)
 for family,key in [('GO_Biological_Process_2023','go_catalog'),('Reactome_2022','reactome_catalog')]:
  p=P[key];INPUTS.add(p.resolve())
  for line in p.read_text(encoding='utf-8').splitlines():
   s=line.split('\t');g=set(s[2:])&universe
   if 3<=len(g)<=.8*len(genes):sets.append((family,s[0],g))
 for r in cat.itertuples():sets.append(('Primary_43',r.program,set(r.measured_genes.split(';'))))
 w=np.zeros((len(genes),len(sets)))
 for j,(_,_,s) in enumerate(sets):
  mask=np.isin(genes,list(s));w[mask,j]=1/mask.sum();w[~mask,j]=-1/(~mask).sum()
 return sets,w
