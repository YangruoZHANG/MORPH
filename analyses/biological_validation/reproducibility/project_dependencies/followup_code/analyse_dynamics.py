"""Complete fixed-order dynamics, physical-block uncertainty and all-set enrichment."""
from common import *
def block_stats(x,q,b):
 nb=b.max()+1;sums=np.zeros((nb,4,x.shape[1]));counts=np.zeros((nb,4),int)
 for k in range(4):
  ix=q==k;np.add.at(sums[:,k],b[ix],x[ix]);counts[:,k]=np.bincount(b[ix],minlength=nb)
 return sums,counts
def uncertainty(x,q,b,base_classes,nboot=500):
 sums,counts=block_stats(x,q,b);nb=len(sums);rng=np.random.default_rng(SEED)
 boots=[];end=[];cl=[]
 for _ in range(nboot):
  weights=np.bincount(rng.integers(nb,size=nb),minlength=nb)
  den=weights@counts
  if (den==0).any():continue
  v=np.einsum('b,bqg->qg',weights,sums)/den[:,None]
  boots.append(np.maximum(v[1],v[2])-np.maximum(v[0],v[3]));end.append(v[3]-v[0]);cl.append([classify(v[:,j]) for j in range(x.shape[1])])
 bs=np.array(boots);es=np.array(end);cl=np.array(cl)
 lodo=[]
 for i in range(nb):
  den=counts.sum(0)-counts[i]
  if (den==0).any():continue
  v=(sums.sum(0)-sums[i])/den[:,None];lodo.append([classify(v[:,j]) for j in range(x.shape[1])])
 return dict(n_blocks=nb,n_valid_bootstrap=len(bs),intermediate_low=np.nanquantile(bs,.025,axis=0),intermediate_high=np.nanquantile(bs,.975,axis=0),endpoint_low=np.nanquantile(es,.025,axis=0),endpoint_high=np.nanquantile(es,.975,axis=0),bootstrap_class_agreement=(cl==np.array(base_classes)).mean(0),lodo_class_agreement=(np.array(lodo)==np.array(base_classes)).mean(0) if lodo else np.full(x.shape[1],np.nan))
def descriptives(x,t,names,kinds,cohort,view,method,scope):
 q=quartiles(t);v=np.stack([x[q==k].mean(0) for k in range(4)]);out=[];curves=[]
 for j,name in enumerate(names):
  a=v[:,j];sd=a.std(ddof=0)
  out.append(dict(cohort=cohort,view=view,method=method,feature=name,feature_type=kinds[j],n_states=len(x),classification=classify(a),**{f'S{k}_mean':a[k] for k in range(4)},endpoint_effect=a[3]-a[0],standardized_endpoint=(a[3]-a[0])/sd if sd else np.nan,S1_minus_S0=a[1]-a[0],S2_minus_S1=a[2]-a[1],S3_minus_S2=a[3]-a[2],intermediate_peak_effect=max(a[1:3])-max(a[[0,3]]),intermediate_trough_effect=min(a[[0,3]])-min(a[1:3]),peak_stage=int(a.argmax()),trough_stage=int(a.argmin()),spearman=spearmanr(t,x[:,j]).statistic if np.ptp(x[:,j]) else np.nan,scope=scope))
 ranks=(rankdata(t)-1)/max(len(t)-1,1);bins=np.minimum((ranks*20).astype(int),19)
 for b in range(20):
  m=bins==b
  if m.any():
   for j,name in enumerate(names):curves.append(dict(cohort=cohort,view=view,method=method,feature=name,feature_type=kinds[j],bin=b,tau_rank_center=(b+.5)/20,n_states=int(m.sum()),mean=float(x[m,j].mean())))
 for r in out:
  a=np.array([r[f'S{k}_mean'] for k in range(4)]);tol=.1*np.ptp(a);diff=np.diff(a);mono=bool((diff>=-tol).all() or (diff<=tol).all());r['monotonic_with_locked_tolerance']=mono;r['intermediate_peak_class']=bool(r['classification']=='intermediate_activation' and not mono);r['activation_timing_vs_shape_note']='intermediate activation can be a monotonic middle step; peak flag separately identifies a transient interior maximum'
 return out,curves,q,v
def contrasts(x,q,b):
 specs=[('S1_minus_S0',q==1,q==0),('S2_minus_S1',q==2,q==1),('S3_minus_S2',q==3,q==2),('intermediate_minus_endpoints',np.isin(q,[1,2]),np.isin(q,[0,3]))];nb=b.max()+1
 for label,pos,neg in specs:
  n1=np.bincount(b[pos],minlength=nb);n0=np.bincount(b[neg],minlength=nb);ok=(n1>0)&(n0>0)
  a=np.zeros((nb,x.shape[1]));d=a.copy();np.add.at(a,b[pos],x[pos]);np.add.at(d,b[neg],x[neg])
  yield label,(a[ok]/n1[ok,None]-d[ok]/n0[ok,None])/np.maximum(x.std(0),.05),np.flatnonzero(ok)
def main():
 meta,cat,scores,z=load();result=[];curves=[];boot=[];enrichment=[];block_rows=[]
 genes=z['Nuclear'][1];sets,w=all_sets(genes,cat)
 for c in COHORTS:
  n=read(P[c]).set_index('node_id');m=meta[(meta.cohort==c)&(meta.count_view=='Nuclear')].set_index('state_id');n=n.loc[m.index];t=m.tau0_raw.to_numpy();q=quartiles(t)
  for view in VIEWS:
   x=z[view][0][m.index];prog=scores.loc[m.index].to_numpy() if view=='Nuclear' else None
   # Original global-z programme score is defined for Nuclear only. WholeCell has all genes; never substitute a new programme definition.
   allx=np.column_stack([x,prog]) if prog is not None else x;names=genes+list(scores.columns) if prog is not None else genes;kinds=['gene']*len(genes)+(['original_programme']*len(scores.columns) if prog is not None else [])
   rows,cc,q,v=descriptives(allx,t,names,kinds,c,view,'MORPH','internal frozen order; not independent biological validation');result+=rows;curves+=cc
   for scale in SCALES:
    b=blocks(n,scale);u=uncertainty(allx,q,b,[r['classification'] for r in rows],LOCK['spatial']['n_bootstrap'])
    for j,name in enumerate(names):boot.append(dict(cohort=c,view=view,feature=name,feature_type=kinds[j],scale_um=scale,**{k:val[j] if isinstance(val,np.ndarray) else val for k,val in u.items()},interval_scope='physical-block resampling descriptive within one section; not patient CI'))
    print('dynamics',c,view,scale,'blocks',u['n_blocks'],flush=True)
  x=z['Nuclear'][0][m.index]
  for scale in SCALES:
   for label,d,valid in contrasts(x,q,blocks(n,scale)):
    vals=d@w
    for j,(family,term,gs) in enumerate(sets):
     for sign in [1,-1]:
      p=ttest_1samp(vals[:,j]*sign,0,alternative='greater').pvalue if len(d)>=8 else np.nan
      enrichment.append(dict(cohort=c,view='Nuclear',scale_um=scale,contrast=label,family=family,term=term,sign='activation' if sign==1 else 'repression',n_measured_genes=len(gs),n_background=313,n_paired_blocks=len(d),competitive_effect=vals[:,j].mean() if len(d) else np.nan,p=float(p) if np.isfinite(p) else 1,status='RUN' if len(d)>=8 else 'INSUFFICIENT_BLOCKS',measured_genes=';'.join(sorted(gs)),analysis='new intermediate/adjacent competitive tests; not historical enrichment'))
    for k,bl in enumerate(valid):
     for j,r in enumerate(cat.itertuples()):
      block_rows.append(dict(cohort=c,scale_um=scale,contrast=label,block_id=bl,programme=r.program,competitive_value=float(vals[k,len(sets)-len(cat)+j])))
 save(result,'INTERMEDIATE_STATE_DYNAMICS.csv');save(curves,'continuous_pseudotime_dynamics.csv');save(boot,'spatial_block_dynamics_stability.csv')
 d=pd.DataFrame(enrichment);d['q_global']=bh(d.p);d['significant']=d.q_global.le(.05)&d.status.eq('RUN');d.to_csv(O/'NEW_INTERMEDIATE_COMPETITIVE_ENRICHMENT.csv',index=False);save(block_rows,'new_enrichment_primary43_block_values.csv')
 print('saved',len(result),'dynamics;',len(d),'enrichment tests;',int(d.significant.sum()),'significant',flush=True)
 if INPUTS:save([dict(path=str(p.relative_to(R)),sha256=sha(p),bytes=p.stat().st_size) for p in sorted(INPUTS)],'analysis_input_hashes.csv')
if __name__=='__main__':main()
