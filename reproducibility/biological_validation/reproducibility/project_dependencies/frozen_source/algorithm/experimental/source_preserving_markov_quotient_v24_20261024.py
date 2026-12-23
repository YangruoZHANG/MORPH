"""Root/source-pure molecular coarsening with a mass-preserving Markov chain.

Corrects both failures of coordinate-only count pooling: molecularly distinct
cells cannot be pooled merely because they are close in tissue; internal
transition mass/self-loops cannot be discarded when changing resolution.
The same original raw graph parameters and raw roots are retained.
"""
import os,sys,json
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='2'
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'algorithm/experimental'))
import source_preserving_state_units_v22_20261024 as M
from niche_conditioned_identity_forests_v15_20261023 import per_identity_candidates
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import dijkstra
from scipy.sparse.linalg import bicgstab,gmres
from sklearn.decomposition import PCA
OUT=ROOT/'outputs/Source_preserving_Markov_quotient_v24_20261024'
PROTOCOL={'change':'Molecularly connected, size-bounded Kruskal units rather than coordinate-only pooling; exact quotient of raw conductance and row mass including internal self-loops. No pooled-count single-cell NB normalization.','fixed':'Original raw per-identity Pearson theta100 PCA15 reciprocal30 candidate costs, spatial bound0.1*d/(d+350), alpha.97, source raw IDs and affiliation .2; no physical radius on STATE edges.','groups':'Merge original candidate edges in increasing cost only when identity, clinical stage, all supplied source flags and all inferred root-support flags agree; maximum9 from original observed unit-size median. No pair lacking an original molecular candidate is used to connect a group.','quotient':'Wc=H W H^T; Dc=H D H^T (row sums), Pc=Dc^-1 Wc, including diagonal/internal mass. Roots stay absorbing; solve hS=1,hF=alpha(Pc h)F; tau=-log h. Each unit chooses highest-conductance admissible increasing-h parent.','sources':'All raw source cells preserved exactly; source-pure groups; source points and raw regional source eligibility unchanged. Exact initial-cell synthetic mode explicitly allows one supplied cell.','meaning':'Molecular state tree at a supported observation resolution, spatially localized by measured member coordinates. Not a continuous migration path or causal lineage proof.','validation':'Raw member mapping/count conservation; all-program omission rebuilds raw graph, memberships and grouping from training genes only; fresh simulation evaluates expanded original-cell order; fixed technical thinnings. No figure length/curvature acceptance criterion.','status':'Development, not accepted final release.'}

def raw_frame(obs,source_nodes):
 f=obs.copy();f['n_raw_cells']=1
 f['stage']=obs.published_cell_type.map({'DCIS_1':0,'DCIS_2':0,'Invasive_Tumor':1,'Prolif_Invasive_Tumor':1}).fillna(-1).astype(int)
 rids=sorted(source_nodes.root_id.unique(),key=lambda r:int(r[1:]))
 for rid in rids:
  seeds=source_nodes.loc[source_nodes.root_id.eq(rid)&source_nodes.is_source_cell.astype(str).str.lower().eq('true'),'node_id'].to_numpy(int)
  f['source_'+rid]=np.isin(f.index,seeds)
 return f

def root_support(graph,raw,minimum_sources):
 support,audit=M.supports(graph,raw,minimum_source_raw_cells=minimum_sources);result={}
 for key,item in support.items():
  ids=item['nodes'];seeds=item['seeds'];back=graph[ids][:,ids].tocoo()
  if key[1]=='Malignant_epithelial':
   stage=raw.stage.to_numpy();ok=stage[ids[back.col]]<=stage[ids[back.row]]
   back=sparse.csr_matrix((back.data[ok],(back.row[ok],back.col[ok])),shape=back.shape)
  else:back=back.tocsr()
  si=pd.Index(ids).get_indexer(seeds);reach=np.isfinite(dijkstra(back.T.tocsr(),directed=True,indices=si,min_only=True))
  result[key]={'nodes':ids[reach],'seeds':seeds,'backward_cost':back[reach][:,reach].tocsr()}
 return result,audit

def groups_from_graph(graph,raw,support,maximum):
 n=len(raw);parent=np.arange(n);mass=np.ones(n,int)
 keys=list(raw.source_R0.astype(int)) if 'source_R0' in raw else None
 signature=pd.DataFrame({'identity':raw.identity,'stage':raw.stage})
 for name in raw.columns:
  if name.startswith('source_R'):signature[name]=raw[name].to_numpy(bool)
 for (rid,identity),item in sorted(support.items()):signature[rid+'_'+identity]=np.isin(np.arange(n),item['nodes'])
 groupkey=pd.MultiIndex.from_frame(signature).factorize()[0]
 def find(i):
  while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
  return i
 coo=sparse.triu(graph,k=1).tocoo();order=np.lexsort((coo.col,coo.row,coo.data))
 for ix in order:
  u,v=int(coo.row[ix]),int(coo.col[ix])
  if groupkey[u]!=groupkey[v]:continue
  a,b=find(u),find(v)
  if a==b or mass[a]+mass[b]>maximum:continue
  if a>b:a,b=b,a
  parent[b]=a;mass[a]+=mass[b]
 representatives=np.array([find(i) for i in range(n)]);_,labels=np.unique(representatives,return_inverse=True)
 H=sparse.csr_matrix((np.ones(n),(labels,np.arange(n))),shape=(labels.max()+1,n))
 return labels,H

def fit_quotient(item,labels):
 ids=item['nodes'];local_labels=labels[ids];unique,inverse=np.unique(local_labels,return_inverse=True)
 H=sparse.csr_matrix((np.ones(len(ids)),(inverse,np.arange(len(ids)))),shape=(len(unique),len(ids)))
 cost=item['backward_cost'];w=cost.copy();w.data=np.exp(-np.minimum(w.data*w.data,700))
 W=(H@w@H.T).tocsr();D=np.asarray(H@np.asarray(w.sum(1)).ravel()).ravel()
 np.testing.assert_allclose(np.asarray(W.sum(1)).ravel(),D,atol=1e-10,rtol=1e-10)
 P=sparse.diags(1/np.maximum(D,1e-300))@W
 seeds=np.unique(labels[item['seeds']]);si=pd.Index(unique).get_indexer(seeds);free=np.setdiff1d(np.arange(len(unique)),si);h=np.ones(len(unique))
 if len(free):
  A=sparse.eye(len(free),format='csr')-.97*P[free][:,free];b=.97*np.asarray(P[free][:,si].sum(1)).ravel()
  value,info=bicgstab(A,b,rtol=1e-12,atol=0,maxiter=5000)
  if info!=0:value,info=gmres(A,b,rtol=1e-12,atol=0,restart=100,maxiter=1000)
  if info!=0:raise RuntimeError('Quotient potential did not converge')
  h[free]=value
 assert np.isfinite(h).all() and (h>0).all() and (h<=1+1e-9).all()
 residual=float(np.linalg.norm(h[free]-.97*(P@h)[free])/max(np.linalg.norm(h[free]),1e-12));assert residual<1e-8
 parent=np.full(len(unique),-1,int)
 for v in free:
  a,b=W.indptr[v:v+2];nn=W.indices[a:b];values=W.data[a:b];ok=h[nn]>h[v];u=nn[ok];weights=values[ok];assert len(u)
  parent[v]=u[np.lexsort((unique[u],-weights))[0]]
 # Matched shortest-path control on exactly the same quotient transitions.
 p=P.copy();p.setdiag(0);p.eliminate_zeros();p.data=-np.log(np.clip(p.data,1e-300,1-1e-12))
 sp,prev,source=dijkstra(p.T.tocsr(),directed=True,indices=si,min_only=True,return_predecessors=True)
 assert np.isfinite(sp).all()
 return {'nodes':unique,'seeds':seeds,'tau':-np.log(h),'h':h,'parent_local':parent,'SPT_tau':sp,'SPT_parent_local':np.where(prev<0,-1,prev),'row_sum_error':float(np.max(np.abs(np.asarray(W.sum(1)).ravel()-D))),'linear_residual':residual}

def fit(counts,obs,source_nodes,genes=None,minimum_sources=6):
 raw=raw_frame(obs,source_nodes);graph,pcs=per_identity_candidates(counts,obs,genes=genes)
 support,audit=root_support(graph,raw,minimum_sources)
 maximum=int(pd.read_csv(M.MAPFILE,usecols=['metacell_index']).metacell_index.value_counts().median())
 labels,H=groups_from_graph(graph,raw,support,maximum)
 unitcounts=(H@counts).tocsr();rows=[];members=[];xy=raw[['spatial_x','spatial_y']].to_numpy()
 for unit in range(H.shape[0]):
  ix=H[unit].indices;center=xy[ix].mean(0);rep=int(ix[np.lexsort((ix,np.linalg.norm(xy[ix]-center,axis=1)))[0]])
  row={'node_id':unit,'unit_id':f'Q{unit:05d}','identity':str(raw.identity.iloc[rep]),'published_cell_type':str(raw.published_cell_type.iloc[rep]),'stage':int(raw.stage.iloc[rep]),'n_raw_cells':len(ix),'spatial_x':xy[rep,0],'spatial_y':xy[rep,1],'representative_raw_node_id':rep,'representative_cell_name':str(raw.cell_name.iloc[rep])}
  row.update({c:bool(raw[c].iloc[rep]) for c in raw if c.startswith('source_R')});rows.append(row)
  members.extend({'unit_node_id':unit,'raw_node_id':int(i),'raw_row':int(raw.raw_row.iloc[i]),'cell_name':str(raw.cell_name.iloc[i])} for i in ix)
 units=pd.DataFrame(rows).set_index('node_id');member=pd.DataFrame(members);fits={key:fit_quotient(item,labels) for key,item in support.items()}
 assert len(member)==len(raw) and member.raw_node_id.nunique()==len(raw)
 np.testing.assert_array_equal(np.asarray(unitcounts.sum(0)),np.asarray(counts.sum(0)))
 for key,item in support.items():
  actual=set(member.loc[member.unit_node_id.isin(fits[key]['seeds']),'raw_node_id'])
  assert actual==set(item['seeds'])
 return {'counts':unitcounts,'units':units,'members':member,'labels':labels,'fits':fits,'source_audit':audit,'maximum_raw_mass':maximum}

def run():
 import anndata as ad
 OUT.mkdir(parents=True,exist_ok=True);(OUT/'PROTOCOL.json').write_text(json.dumps(PROTOCOL,indent=2))
 raw,obs,source,roots=M.load();counts=sparse.csr_matrix(raw.X)[obs.raw_row.to_numpy(int)].astype(float)
 result=fit(counts,obs,source);units=result['units'];units.to_csv(OUT/'EXACT_OBSERVATION_UNITS.csv',index_label='node_id');result['members'].to_csv(OUT/'EXACT_UNIT_MEMBERS.csv',index=False);result['source_audit'].to_csv(OUT/'EXACT_SOURCE_AUDIT.csv',index=False);roots.to_csv(OUT/'UNCHANGED_SPATIAL_ANCHORS.csv',index=False)
 a=ad.AnnData(X=result['counts'],obs=units.copy());a.var_names=raw.var_names;a.obs_names=units.unit_id.to_numpy();a.write_h5ad(OUT/'EXACT_POOLED_COUNTS.h5ad',compression='gzip')
 frames=[];edges=[];audit=[]
 for (rid,identity),f in result['fits'].items():
  ids=f['nodes'];p=f['parent_local'];n=units.iloc[ids].copy();n['node_id']=ids;n['root_id']=rid;n['potential_distance']=f['tau'];n['pseudotime']=f['tau']/max(max(f['tau']),1e-12);n['is_source_cell']=p<0;frames.append(n)
  edges.extend({'root_id':rid,'identity':identity,'source':int(ids[u]),'target':int(ids[v])} for v,u in enumerate(p) if u>=0)
  audit.append({'root_id':rid,'identity':identity,'n_units':len(ids),'n_raw_cells':int(units.n_raw_cells.iloc[ids].sum()),'source_raw_cells':int(units.n_raw_cells.iloc[ids[p<0]].sum()),'row_sum_error':f['row_sum_error'],'linear_residual':f['linear_residual']})
 pd.concat(frames,ignore_index=True).to_csv(OUT/'STATE_NODE_ASSIGNMENTS.csv',index=False);pd.DataFrame(edges).to_csv(OUT/'STATE_DIRECTED_EDGES.csv',index=False);pd.DataFrame(audit).to_csv(OUT/'FULL_MODEL_AUDIT.csv',index=False)
 print(pd.DataFrame(audit).to_string(index=False),flush=True)

if __name__=='__main__':run()
