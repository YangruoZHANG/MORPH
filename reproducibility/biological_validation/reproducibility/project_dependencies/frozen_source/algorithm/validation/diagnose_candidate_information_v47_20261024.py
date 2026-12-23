"""Truth-assisted localization of error; NEVER an inference or result method.

Simulation truth is used exclusively to audit candidate shortcuts and source
reachability, not to propose real-data edges, change scoring or claim recovery.
"""
import os,sys,json
from pathlib import Path
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='2'
ROOT=Path(__file__).resolve().parents[2]
for p in ['algorithm/experimental','algorithm/validation']:sys.path.insert(0,str(ROOT/p))
import numpy as np
import pandas as pd
import anndata as ad
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.stats import spearmanr
import score_current_constructor_with_original_metrics_20261024 as S
IN=ROOT/'outputs/Count_aware_program_revision_v33_20261024/development'
OUT=ROOT/'outputs/Candidate_information_diagnostic_v47_20261024'

def root_component(g,source):
 _,c=connected_components(g,directed=False);return c==c[source]

def main():
 OUT.mkdir(parents=True,exist_ok=True);rows=[]
 protocol={'role':'TRUTH-ASSISTED SIMULATOR DIAGNOSTIC ONLY. Not an inference model, upper-bound optimizer, independent validation or biological evidence.','questions':'Are actual candidate edges crossing known simulated origins or nonadjacent/incomparable milestones? Does removing clearly incompatible edges leave a source-connected true-origin graph? Does the SAME potential solver still misorder cells after this diagnostic pruning?','truth_policy':'Truth used to label/prune this diagnostic graph only. These pruned graphs/order values must NEVER be promoted as NicheForest predictions, real-data fixes or method benchmark results.','support':'Original0.2milestone support definition. Edge is conservatively compatible if support sets share a milestone or include any directly adjacent truth milestones. Ambiguous edges are not automatically called false.','controls':'Same input counts, original candidate graph and source IDs. All24 existing development cases, all roots. Both candidate and selected-parent contamination reported.'}
 (OUT/'DIAGNOSTIC_NOT_A_METHOD.json').write_text(json.dumps(protocol,indent=2))
 for file in sorted(IN.glob('*/SCORES.csv')):
  folder=file.parent;dest=OUT/folder.name;dest.mkdir(exist_ok=True)
  if (dest/'AUDIT.csv').exists():rows.extend(pd.read_csv(dest/'AUDIT.csv').to_dict('records'));continue
  a=ad.read_h5ad(ROOT/'outputs/Local_state_geometry_v31_20261024/independent_simulation'/folder.name/'EXACT_COUNTS_AND_TRUTH.h5ad');x=a.X.toarray() if sparse.issparse(a.X) else np.asarray(a.X);condition=str(a.uns['condition']);seed=int(folder.name.rsplit('_',1)[1]);seeds=[int(a.obs_names.get_loc(s)) for s in S.roots_from_truth(a)];g,_=S.candidate(x,a.obsm['spatial'],np.repeat('unknown',a.n_obs));items=S.supports(g,seeds);truth=S.truth_context(a,list(map(str,a.uns['roots'])),seeds);origin=a.obs.origin.astype(int).to_numpy();names=a.obs_names.astype(str);time=np.asarray(a.uns['timecourse'],float);records=[]
  for j,item in enumerate(items):
   rid=f'R{j}';fit=S.constructors(g,item);ids=fit['nodes'];local=g[ids][:,ids].tocoo();mask=local.row<local.col;u,v=ids[local.row[mask]],ids[local.col[mask]];own=(origin[u]==j)&(origin[v]==j);states=[truth.state_support.get((str(name),rid),set()) for name in names];network=truth.graphs[rid].to_undirected()
   def compatible(s,t):return any(a==b or network.has_edge(a,b) for a in states[int(s)] for b in states[int(t)])
   ok=np.array([compatible(s,t) if o else False for s,t,o in zip(u,v,own)]);candidate_own=ids[origin[ids]==j];sub=g[candidate_own][:,candidate_own].tocoo();allowed=np.array([compatible(candidate_own[s],candidate_own[t]) for s,t in zip(sub.row,sub.col)]);oracle=sparse.csr_matrix((sub.data[allowed],(sub.row[allowed],sub.col[allowed])),shape=sub.shape);si=pd.Index(candidate_own).get_loc(seeds[j]);reachable=root_component(oracle,si);keep=candidate_own[reachable]
   original_own_graph=g[candidate_own][:,candidate_own];original_reachable=root_component(original_own_graph,si);old_common=pd.Index(ids).get_indexer(keep);old_rho=spearmanr(fit['tau'][old_common],time[keep]).statistic if len(keep)>2 else np.nan
   full_oracle=sparse.csr_matrix((oracle.data,(np.repeat(candidate_own,np.diff(oracle.indptr)),candidate_own[oracle.indices])),shape=g.shape)
   of=S.constructors(full_oracle,{'nodes':keep,'seeds':np.array([seeds[j]])});oracle_rho=spearmanr(of['tau'],time[keep]).statistic if len(keep)>2 else np.nan
   parent=fit['parent_local'];free=np.flatnonzero(parent>=0);pu,pv=ids[parent[free]],ids[free];parent_own=(origin[pu]==j)&(origin[pv]==j);badparent=np.array([not compatible(s,t) if o else False for s,t,o in zip(pu,pv,parent_own)])
   records.append({'condition':condition,'seed':seed,'root_id':rid,'n_original_support_cells':len(ids),'n_known_origin_cells_in_original_support':len(candidate_own),'n_candidates_undirected':len(u),'candidate_cross_origin_fraction':float(np.mean(~own)),'candidate_incompatible_fraction_among_own_origin':float(np.mean(~ok[own])) if own.any() else np.nan,'parent_cross_origin_fraction':float(np.mean(~parent_own)),'parent_incompatible_fraction_among_own_origin':float(np.mean(badparent[parent_own])) if parent_own.any() else np.nan,'original_within_origin_root_reach_fraction':float(np.mean(original_reachable)),'truth_compatible_within_origin_root_reach_fraction':float(np.mean(reachable)),'original_order_SR_on_same_truth_pruned_nodes':old_rho,'truth_pruned_diagnostic_order_SR':oracle_rho,'diagnostic_order_change':oracle_rho-old_rho,'diagnostic_truth_used':True,'usable_as_method_prediction':False})
  pd.DataFrame(records).to_csv(dest/'AUDIT.csv',index=False);rows.extend(records);pd.DataFrame(rows).to_csv(OUT/'ALL_AUDITS.partial.csv',index=False);print(condition,seed,'candidate information diagnostic complete',flush=True)
 a=pd.DataFrame(rows);a.to_csv(OUT/'ALL_AUDITS.csv',index=False);cols=['candidate_cross_origin_fraction','candidate_incompatible_fraction_among_own_origin','parent_cross_origin_fraction','parent_incompatible_fraction_among_own_origin','original_within_origin_root_reach_fraction','truth_compatible_within_origin_root_reach_fraction','original_order_SR_on_same_truth_pruned_nodes','truth_pruned_diagnostic_order_SR','diagnostic_order_change'];a.groupby('condition')[cols].mean().to_csv(OUT/'CONDITION_SUMMARY.csv');print(a[cols].mean().to_string(),flush=True)

if __name__=='__main__':main()
