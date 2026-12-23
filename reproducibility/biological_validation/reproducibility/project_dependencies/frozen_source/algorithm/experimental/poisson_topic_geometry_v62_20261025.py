"""Poisson count-factor geometry with library exposure separated from state.

KL-NMF is used as a count likelihood factor model, not as a cell-type or fate
partition. Normalize each gene factor, rescale its cell mass consistently,
then use Hellinger topic proportions. Same15-dimensional budget and30NN
candidate rule as the original geometry; no spatial candidates added.
"""
import warnings
import numpy as np
from scipy import sparse
from sklearn.decomposition import NMF
from sklearn.exceptions import ConvergenceWarning
from sklearn.neighbors import NearestNeighbors

def fit_topics(counts,dimension=15):
 x=sparse.csr_matrix(counts,dtype=float);active=np.asarray(x.sum(1)).ravel()>0;ix=np.flatnonzero(active);features=np.zeros((len(active),min(dimension,max(len(ix)-1,1),x.shape[1])));reconstructed=np.zeros(x.shape)
 if len(ix)<2:return features,reconstructed,{'n_informative_rows':len(ix),'n_zero_count_rows':int((~active).sum()),'n_factors':0,'converged':True}
 k=min(dimension,len(ix)-1,x.shape[1]);model=NMF(n_components=k,init='nndsvda',solver='mu',beta_loss='kullback-leibler',max_iter=1000,tol=1e-4,random_state=42)
 with warnings.catch_warnings(record=True) as caught:
  warnings.simplefilter('always',ConvergenceWarning);weight=model.fit_transform(x[ix]);loading=model.components_
 factor_mass=loading.sum(1);mass=weight*factor_mass[None,:];proportion=mass/np.maximum(mass.sum(1,keepdims=True),1e-300);features[ix]=np.sqrt(proportion);reconstructed[ix]=weight@loading
 return features,reconstructed,{'n_informative_rows':len(ix),'n_zero_count_rows':int((~active).sum()),'n_factors':k,'n_iterations':int(model.n_iter_),'poisson_KL_deviance_sqrt_2x':float(model.reconstruction_err_),'converged':not any(issubclass(w.category,ConvergenceWarning) for w in caught),'factor_count_is_not_celltype_or_branch_count':True,'no_counts_or_coordinates_imputed_for_inference':True}

def candidate(counts,xy,identity,genes=None,knn=30):
 x=sparse.csr_matrix(counts);xy=np.asarray(xy);identity=np.asarray(identity);genes=np.arange(x.shape[1]) if genes is None else np.asarray(genes,int);rr=[];cc=[];dd=[];scales=np.ones(len(xy));audit=[];features=np.zeros((len(xy),15))
 for label in np.unique(identity):
  ids=np.flatnonzero(identity==label);f,_,record=fit_topics(x[ids][:,genes]);features[ids,:f.shape[1]]=f;active=np.asarray(x[ids][:,genes].sum(1)).ravel()>0;good=ids[active];record['identity']=str(label);audit.append(record)
  if len(good)<2:continue
  k=min(knn,len(good)-1);distance,neighbors=NearestNeighbors(n_neighbors=k+1,n_jobs=2).fit(features[good]).kneighbors(features[good])
  for j,node in enumerate(good):
   keep=neighbors[j]!=j;nn=neighbors[j][keep][:k];d=distance[j][keep][:k];scales[node]=max(float(d[-1]),1e-8);rr.extend(np.repeat(node,len(nn)));cc.extend(good[nn]);dd.extend(d)
 directed=sparse.csr_matrix((np.ones(len(rr),bool),(rr,cc)),shape=(len(xy),len(xy)));coo=directed.multiply(directed.T).tocoo();keep=coo.row<coo.col;u,v=coo.row[keep],coo.col[keep];molecular=np.linalg.norm(features[u]-features[v],axis=1)/np.sqrt(scales[u]*scales[v]);physical=np.linalg.norm(xy[u]-xy[v],axis=1);cost=molecular+.1*physical/(physical+350);g=sparse.csr_matrix((np.r_[cost,cost],(np.r_[u,v],np.r_[v,u])),shape=(len(xy),len(xy)))
 return g,features,audit
