"""Estimate spatial contribution from held-out molecule prediction, not shape.

Distinct roles: construction molecules define expression neighbors; separate
calibration molecules estimate one convex kernel-mixture coefficient; third
test molecules assess prediction. Roots/truth/desired lengths never estimate
the coefficient. Lambda0 nests the original expression constructor exactly.
"""
import numpy as np
from scipy import sparse
from scipy.optimize import brentq
from scipy.sparse.linalg import bicgstab,gmres

def row_stochastic(w):
 w=sparse.csr_matrix(w);d=np.asarray(w.sum(1)).ravel();return sparse.diags(1/np.maximum(d,1e-300))@w

def expression_kernel(cost):
 w=sparse.csr_matrix(cost).copy();w.data=np.exp(-np.minimum(w.data*w.data,700));return row_stochastic(w)

def calibrate(train,calibration,test,cost,spatial_adjacency):
 x=np.asarray(train,float);y=np.asarray(calibration,float);held=np.asarray(test,float);pe=expression_kernel(cost);ps=row_stochastic(spatial_adjacency);empty=np.asarray(ps.sum(1)).ravel()==0
 if empty.any():ps=sparse.diags((~empty).astype(float))@ps+sparse.diags(empty.astype(float))@pe
 # The same fixed Jeffreys count profile estimator is used by both kernels.
 profile=(x+.5)/(x.sum(1,keepdims=True)+.5*x.shape[1]);qe=np.asarray(pe@profile);qs=np.asarray(ps@profile);delta=qs-qe
 def derivative(weight):return float(np.sum(y*delta/np.maximum(qe+weight*delta,1e-300)))
 d0,d1=derivative(0),derivative(1)
 if y.sum()==0 or d0<=0:weight=0.
 elif d1>=0:weight=1.
 else:weight=float(brentq(derivative,0,1,xtol=1e-12))
 mixed=np.maximum(qe+weight*delta,1e-300);baseline=np.maximum(qe,1e-300);test_gain=np.sum(held*(np.log(mixed)-np.log(baseline)),axis=1)
 return weight,{'lambda_spatial':weight,'calibration_molecule_count':int(y.sum()),'test_molecule_count':int(held.sum()),'calibration_log_score_gain':float(np.sum(y*(np.log(mixed)-np.log(baseline)))),'test_log_score_gain_per_molecule':float(test_gain.sum()/max(held.sum(),1)),'coefficient_estimator':'Concave calibration log-likelihood; analytic endpoint signs or derivative root. No search over plot/trajectory/benchmark scores.','no_test_molecules_used_for_coefficient':True},test_gain

def reconstruct(cost,spatial_adjacency,weight,seeds,ids,baseline_fit=None):
 g=sparse.csr_matrix(cost);ids=np.asarray(ids,int);seeds=np.asarray(seeds,int);n=len(ids)
 if not 0<=weight<=1:raise ValueError('Invalid fitted convex weight.')
 if weight==0 and baseline_fit is not None:
  result=dict(baseline_fit);result['audit']={'lambda_spatial':0.,'exact_original_constructor_nested':True,'actual_parent_changes_vs_original':0,'source_ids_unchanged':True,'final_accepted':False};return result
 pe=expression_kernel(g);ps=row_stochastic(spatial_adjacency);empty=np.asarray(ps.sum(1)).ravel()==0
 if empty.any():ps=sparse.diags((~empty).astype(float))@ps+sparse.diags(empty.astype(float))@pe
 p=((1-weight)*pe+weight*ps).tocsr();p.eliminate_zeros();free=np.setdiff1d(np.arange(n),seeds);h=np.ones(n);relative=0.
 if len(free):
  A=sparse.eye(len(free),format='csr')-.97*p[free][:,free];b=.97*np.asarray(p[free][:,seeds].sum(1)).ravel();values,info=bicgstab(A,b,rtol=1e-12,atol=0,maxiter=5000)
  if info!=0:values,info=gmres(A,b,rtol=1e-12,atol=0,restart=100,maxiter=1000)
  if info!=0:raise RuntimeError('Calibrated-kernel root potential did not converge.')
  h[free]=values;relative=float(np.linalg.norm(A@values-b)/max(np.linalg.norm(b),1e-300))
 if not np.isfinite(h).all() or (h<=0).any() or (h>1+1e-9).any() or relative>1e-8:raise RuntimeError('Fitted kernel does not support all declared source-reachable cells; no silent deletion.')
 parent=np.full(n,-1,int)
 for v in free:
  start,end=p.indptr[v:v+2];nn=p.indices[start:end];prob=p.data[start:end];keep=h[nn]>h[v];options=nn[keep];prob=prob[keep]
  if not len(options):raise RuntimeError('Source potential lacks a supported upstream transition.')
  parent[v]=options[np.lexsort((ids[options],-prob))[0]]
 assert np.array_equal(np.flatnonzero(parent<0),np.sort(seeds));assert (h[parent[free]]>h[free]).all();assert (np.asarray(p[free,parent[free]]).ravel()>0).all()
 return {'nodes':ids,'seeds':ids[seeds],'h':h,'tau':-np.log(h),'parent_local':parent,'audit':{'lambda_spatial':weight,'actual_parent_changes_vs_original':int(np.sum(parent!=baseline_fit['parent_local'])) if baseline_fit is not None else None,'source_ids_unchanged':True,'n_cells':n,'n_sources':len(seeds),'relative_solve_residual':relative,'spatial_edges_are_actual_measured_cell_neighbors':True,'no_curve_or_length_term':True,'new_potential_and_parents':True,'final_accepted':False}}
