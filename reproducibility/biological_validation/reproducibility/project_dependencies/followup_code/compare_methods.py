from common import *
from analyse_dynamics import descriptives,uncertainty
def main():
 meta,cat,scores,z=load();rows=[];curves=[];stability=[];coverage=[];pairs=[]
 for c in COHORTS:
  path=B/f'cross_method_benchmark/exploratory/{c}/method_state_orders.csv';order=read(path);wide=order.pivot(index='state_id',columns='method',values='pseudotime').dropna();assert len(wide)==1201
  n=read(P[c]).set_index('node_id').loc[wide.index];x=z['Nuclear'][0][wide.index];y=scores.loc[wide.index].to_numpy();allx=np.column_stack([x,y]);names=z['Nuclear'][1]+list(scores.columns);kinds=['gene']*313+['original_programme']*43
  for method in wide:
   r,cc,q,v=descriptives(allx,wide[method].to_numpy(),names,kinds,c,'Nuclear',method,'EXPLORATORY: same evaluation 1201 states, MORPH full-fit versus baseline subset-fit; no superiority test')
   rows+=r;curves+=cc
   for scale in SCALES:
    u=uncertainty(allx,q,blocks(n,scale),[rr['classification'] for rr in r],500)
    for j,name in enumerate(names):stability.append(dict(cohort=c,view='Nuclear',method=method,feature=name,feature_type=kinds[j],scale_um=scale,**{k:val[j] if isinstance(val,np.ndarray) else val for k,val in u.items()},scope='same evaluation states; different fitting inputs; spatial-block descriptive stability'))
   coverage.append(dict(cohort=c,method=method,n_evaluation_states=len(wide),n_frozen_states=int((meta.cohort.eq(c)&meta.count_view.eq('Nuclear')).sum()),coverage=len(wide)/int((meta.cohort.eq(c)&meta.count_view.eq('Nuclear')).sum()),same_evaluation_expression=True,same_fitting_states=False,orientation='existing source orientation retained; no response optimization',strict_full_same_input_refit='NOT_RUN: optional new full-cohort four-method refits not undertaken within this follow-up; archived fits differ',branch_function_comparison='NOT_RUN: no common branch semantics/independent branch labels across all four'))
   print('method',c,method,'complete',flush=True)
  for a in wide:
   for b in wide:
    if a<b:pairs.append(dict(cohort=c,method_a=a,method_b=b,pseudotime_spearman=spearmanr(wide[a],wide[b]).statistic,identical_rank_order=np.array_equal(rankdata(wide[a]),rankdata(wide[b]))))
 save(rows,'FAIR_METHOD_COMPARISON.csv');save(curves,'method_continuous_dynamics.csv');save(stability,'method_spatial_block_stability.csv');save(coverage,'method_coverage_scope.csv');save(pairs,'method_order_identity.csv')
 # Each source's independent labels are unavailable for these within-section archived order projections.
 save([dict(cohort=c,task='same-feature same-state new four-method fit',status='NOT_RUN',reason='optional new algorithm refitting deferred: available archived baseline fit rosters differ; no result substituted') for c in COHORTS],'strict_matched_refit_status.csv')
if __name__=='__main__':main()
