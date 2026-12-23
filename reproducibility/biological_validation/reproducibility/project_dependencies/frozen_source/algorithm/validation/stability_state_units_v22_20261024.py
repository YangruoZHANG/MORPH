"""All-forest fixed molecule thinning and exactly matched spatial diagnostics."""
import os,sys,json
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='2'
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'algorithm/experimental'))
import source_preserving_state_units_v22_20261024 as M
from root_conditioned_map_tree_20261024 import route_statistics
import anndata as ad
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
OUT=M.OUT/'stability'

def main():
 OUT.mkdir(exist_ok=True,parents=True)
 (OUT/'PROTOCOL.json').write_text(json.dumps({'input':'Exact pooled raw sums; all source flags and units unchanged','seeds':[202610910,202610911,202610912,202610913,202610914],'perturbation':'Five independent80%binomial molecule thinnings; refit all feature/graph/affinity/order; technical only, not biological replicates','selection':'All supported root/identity forests; no best seed selection; report support Jaccard, order rank and exact parent-edge agreement','geometry_diagnostics':'Full paths over all retained nodes, not selected endpoint path shape','acceptance':'For the three previously declared illustrated identities, median technical order Spearman>=.8 and median support Jaccard>=.8; all-source invariants always required. No physical path-length gate.'},indent=2))
 a=ad.read_h5ad(M.OUT/'EXACT_POOLED_COUNTS.h5ad');units=pd.read_csv(M.OUT/'EXACT_OBSERVATION_UNITS.csv').set_index('node_id');full=pd.read_csv(M.OUT/'STATE_NODE_ASSIGNMENTS.csv');ed=pd.read_csv(M.OUT/'STATE_DIRECTED_EDGES.csv');rows=[];geometry=[]
 for key,n in full.groupby(['root_id','identity']):
  ids=n.node_id.to_numpy(int);index=pd.Index(ids);own=ed.loc[ed.root_id.eq(key[0])&ed.identity.eq(key[1])];p=np.full(len(ids),-1,int);p[index.get_indexer(own.target)]=index.get_indexer(own.source)
  xy=units[['spatial_x','spatial_y']].to_numpy();stats=route_statistics(p,xy[ids]);length=np.linalg.norm(xy[own.source]-xy[own.target],axis=1)
  geometry.append({'root_id':key[0],'identity':key[1],'n_units':len(ids),'median_hops':float(np.median(stats['hops'])),'median_root_path_tortuosity':float(np.nanmedian(stats['tortuosity'])),'edge_median_um':float(np.median(length)),'fraction_state_edges_over150um':float(np.mean(length>150))})
 pd.DataFrame(geometry).to_csv(OUT/'FULL_STATE_PATH_GEOMETRY.csv',index=False)
 for seed in range(202610910,202610915):
  checkpoint=OUT/f'thin_{seed}.csv'
  if checkpoint.exists():rows+=pd.read_csv(checkpoint).to_dict('records');continue
  counts=a.X.copy().astype(float);counts.data=np.random.default_rng(seed).binomial(counts.data.astype(int),.8).astype(float)
  if M.MEAN_PC:
   raw,obs,_,_=M.load();rawcounts=sparse.csr_matrix(raw.X)[obs.raw_row.to_numpy(int)].astype(float)
   rawcounts.data=np.random.default_rng(seed).binomial(rawcounts.data.astype(int),.8).astype(float)
   M.configure_raw_geometry(rawcounts,obs,pd.read_csv(M.OUT/'EXACT_UNIT_MEMBERS.csv'))
  graph=M.geometry(counts,units);fits,_=M.fit_all(graph,units);rr=[]
  for key,n in full.groupby(['root_id','identity']):
   if key not in fits:
    rr.append({'root_id':key[0],'identity':key[1],'seed':seed,'supported':False});continue
   fit=fits[key];ref=n.set_index('node_id');ids=fit['nodes'];common=np.intersect1d(ids,ref.index);ii=pd.Index(ids).get_indexer(common)
   newparent={int(ids[j]):int(ids[p]) for j,p in enumerate(fit['parent_local']) if p>=0}
   own=ed.loc[ed.root_id.eq(key[0])&ed.identity.eq(key[1])];oldparent=dict(zip(own.target.astype(int),own.source.astype(int)))
   both=set(oldparent)&set(newparent)
   rr.append({'root_id':key[0],'identity':key[1],'seed':seed,'supported':True,'n_common':len(common),'support_jaccard':len(common)/len(np.union1d(ids,ref.index)),'order_spearman':float(spearmanr(fit['tau'][ii],ref.loc[common,'pseudotime']).statistic),'exact_parent_agreement':float(np.mean([newparent[v]==oldparent[v] for v in both]))})
  pd.DataFrame(rr).to_csv(checkpoint,index=False);rows+=rr;pd.DataFrame(rows).to_csv(OUT/'ALL_THINNING.partial.csv',index=False);print(seed,'all forests thinned',flush=True)
 result=pd.DataFrame(rows);result.to_csv(OUT/'ALL_THINNING.csv',index=False);summary=result.groupby(['root_id','identity'])[['support_jaccard','order_spearman','exact_parent_agreement']].median();summary.to_csv(OUT/'MEDIAN_STABILITY.csv')
 selected=[('R0','Stromal'),('R1','B_cell'),('R2','Malignant_epithelial')];passed=bool(summary.loc[selected,'support_jaccard'].ge(.8).all() and summary.loc[selected,'order_spearman'].ge(.8).all())
 (OUT/'DECISION.json').write_text(json.dumps({'illustrative_cases_technical_stability_pass':passed,'full_release_accepted':False},indent=2));print(summary.to_string(),flush=True)

if __name__=='__main__':main()
