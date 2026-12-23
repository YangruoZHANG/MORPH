"""Registered mixed-neighborhood continuation, report every configuration.

Uses the same frozen cohorts and source cells. Physical local candidates plus
reciprocal expression candidates subject to explicit distance ceilings.
No model selected because a biological program happens to become significant.
"""
import os,sys,json
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='2'
os.environ['NICHEFOREST_POSITIVE_ITERATION']='1'
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
for rel in ['algorithm/experimental','algorithm/validation']:sys.path.insert(0,str(ROOT/rel))
import improve_trajectory_continuity_v20_20261024 as M
import validate_niche_programs_v16_20261024 as V
from validate_continuity_candidate_v20_20261024 import PANELS
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
OUT=M.OUT/'hybrid_v21';CAPS=[300,600,1200]

def candidates(counts,xy,genes=None):
 local,pc=M.geometry(counts,xy,genes=genes)
 dist,nn=NearestNeighbors(n_neighbors=min(31,len(pc)),n_jobs=2).fit(pc).kneighbors(pc);scales=np.maximum(dist[:,-1],1e-6)
 u=np.repeat(np.arange(len(pc)),nn.shape[1]);v=nn.ravel();good=u!=v;u=u[good];v=v[good]
 directed=sparse.csr_matrix((np.ones(len(u)),(u,v)),shape=local.shape);reciprocal=directed.multiply(directed.T)
 physical=local.copy();physical.data[:]=1;union=physical.maximum(reciprocal).tocoo();u=union.row;v=union.col
 length=np.linalg.norm(xy[u]-xy[v],axis=1);ex=np.linalg.norm(pc[u]-pc[v],axis=1)/np.sqrt(scales[u]*scales[v]);cost=ex+np.log1p(length/150)
 result={}
 for cap in CAPS:
  keep=length<=cap;result[cap]=sparse.csr_matrix((cost[keep],(u[keep],v[keep])),shape=local.shape)
 return result

def globalize(local,own,n):
 a=local.tocoo();return sparse.csr_matrix((a.data,(own[a.row],own[a.col])),shape=(n,n))

def main():
 OUT.mkdir(exist_ok=True,parents=True);(OUT/'PROTOCOL.json').write_text(json.dumps({'scope':'Development comparison, not frozen replacement','caps_um':CAPS,'cost':'standardized expression distance + log(1 + physical_length/150)','candidates':'Union local physical30NN within150um and reciprocal expression30NN, then physical distance ceiling. No added remote source or bridge.','hypotheses':'Same four illustration panels crossed over three cohorts and all three caps:36 hypotheses per constructor; full-family BH. No existing q values reused.','selection':'Report all caps. Spatial continuity is not proof of ancestry. Positive count or curve length alone does not adopt a model.'},indent=2))
 raw,obs,nodes,oldedges=M.load();counts=sparse.csr_matrix(raw.X)[obs.raw_row.to_numpy(int)].astype(float);xy=obs[['spatial_x','spatial_y']].to_numpy();identity=obs.identity.to_numpy();audit=[];tests=[];descriptive=[]
 references={}
 for rid,ident in M.CASES:
  own=np.flatnonzero(identity==ident);frame=nodes.loc[nodes.root_id.eq(rid)&nodes.identity.eq(ident)]
  missing=[cap for cap in CAPS if not (OUT/f'{rid}_cap{cap}_NODES.csv').exists()]
  variants=candidates(counts[own],xy[own]) if missing else {}
  for cap in CAPS:
   if cap not in missing:
    n=pd.read_csv(OUT/f'{rid}_cap{cap}_NODES.csv');e=pd.read_csv(OUT/f'{rid}_cap{cap}_EDGES.csv');f={'nodes':n.node_id.to_numpy(int),'tau':n.pseudotime.to_numpy()}
   else:
    matrix=globalize(variants[cap],own,len(obs));f=M.fit_cohort(matrix,obs,frame);n,e=M.frame_from_fit(obs,f,rid,ident)
    n.to_csv(OUT/f'{rid}_cap{cap}_NODES.csv',index=False);e.to_csv(OUT/f'{rid}_cap{cap}_EDGES.csv',index=False)
   references[rid,cap]=f
   audit.append({'root_id':rid,'identity':ident,'cap_um':cap,'n_nodes':len(n),'fraction_of_frozen_support':len(n)/len(frame),'edge_median_um':e.spatial_length_um.median(),'edge_p90_um':e.spatial_length_um.quantile(.9),'fraction_edges_within150':float(e.spatial_length_um.le(150).mean())})
  pd.DataFrame(audit).to_csv(OUT/'ALL_CONFIGURATIONS.csv',index=False);print(rid,'all full configurations fit',flush=True)
 for index,(name,genes) in enumerate(PANELS.items()):
  target=np.array([raw.var_names.get_loc(g) for g in genes]);train=np.setdiff1d(np.arange(raw.n_vars),target);depth=np.maximum(np.asarray(counts[:,train].sum(1)).ravel(),1)
  values=np.log1p(counts[:,target].toarray()/depth[:,None]*np.median(depth));z=np.zeros(values.shape)
  for ident in np.unique(identity):
   own=np.flatnonzero(identity==ident);z[own]=StandardScaler().fit_transform(values[own])
  score=z.mean(1)
  for rid,ident in M.CASES:
   checkpoint=OUT/f'{name}_{rid}_complete.json'
   if checkpoint.exists():
    saved=json.loads(checkpoint.read_text());tests+=saved['tests'];descriptive+=saved['descriptive'];print('resume',name,rid,flush=True);continue
   own=np.flatnonzero(identity==ident);frame=nodes.loc[nodes.root_id.eq(rid)&nodes.identity.eq(ident)]
   local_tests=[];local_descriptive=[]
   for cap,local in candidates(counts[own],xy[own],genes=train).items():
    matrix=globalize(local,own,len(obs));f=M.fit_cohort(matrix,obs,frame)
    for method,field in [('Multipath','tau'),('SPT','SPT_tau')]:
     r=V.test(f,field,score,z,xy,depth,200+index);r.update({'program':name,'root_id':rid,'identity':ident,'cap_um':cap,'method':method});local_tests.append(r)
    full=references[rid,cap];ids=full['nodes'];local_descriptive.append({'program':name,'root_id':rid,'identity':ident,'cap_um':cap,'full_rho':float(spearmanr(full['tau'],score[ids]).statistic)})
   checkpoint.write_text(json.dumps({'tests':local_tests,'descriptive':local_descriptive},indent=2));tests+=local_tests;descriptive+=local_descriptive
   print(name,rid,'all excluded-panel configurations fit',flush=True)
  pd.DataFrame(tests).to_csv(OUT/'TESTS_NO_FAMILY_Q.partial.csv',index=False)
 result=pd.DataFrame(tests)
 for method in ['Multipath','SPT']:
  keep=result.method.eq(method)
  for scale in [250,500,750]:result.loc[keep,f'q_{scale}']=V.bh(result.loc[keep,f'p_{scale}'])
 result['qualified']=result.partial_rho.abs().ge(.3)&result.LOO_sign_agreement.ge(.8)&result[[f'q_{s}' for s in [250,500,750]]].le(.1).all(axis=1)
 result=result.merge(pd.DataFrame(descriptive),on=['program','root_id','identity','cap_um'],how='left');result['full_sign_agrees']=np.sign(result.partial_rho)==np.sign(result.full_rho)
 result.to_csv(OUT/'ALL_NEW_PROGRAM_TESTS.csv',index=False)
 print(result.loc[result.method.eq('Multipath')].groupby('cap_um').qualified.sum().to_string(),flush=True)

if __name__=='__main__':main()
