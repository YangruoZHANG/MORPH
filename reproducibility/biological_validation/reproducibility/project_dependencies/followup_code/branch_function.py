from common import *
from analyse_dynamics import descriptives
def main():
 meta,cat,scores,z=load();assign=read(O/'structural_branch_state_assignments.csv');summary=read(O/'STRUCTURAL_BRANCH_VALIDATION.csv');all_dyn=[];tests=[];composition=[];blockvalues=[]
 for c in COHORTS:
  n=read(P[c]).set_index('node_id');a=assign[assign.cohort==c].set_index('state_id').loc[n.index];labels=a.structural_branch.to_numpy();eligible=labels!='TRUNK_OR_RESIDUAL';t=n.pseudotime.to_numpy();y=scores.loc[n.index].to_numpy();genes=z['Nuclear'][1];x=z['Nuclear'][0][n.index];allx=np.column_stack([x,y]);names=genes+list(scores.columns);types=['gene']*len(genes)+['original_programme']*len(scores.columns)
  for label in sorted(set(labels[eligible])):
   ix=labels==label;rows,_,_,_=descriptives(allx[ix],t[ix],names,types,c,'Nuclear','MORPH','internal structural branch; no independent lineage truth')
   for r in rows:r['structural_branch']=label
   all_dyn+=rows
   for field in ['published_cell_type','stage']:
    for val,count in n.loc[ix,field].value_counts(dropna=False).items():composition.append(dict(cohort=c,structural_branch=label,field=field,label=val,n_states=count,proportion=count/ix.sum(),independence='not independent: identity conditioned; R2 stage direction constrained'))
   for scale in SCALES:
    b=blocks(n,scale);nb=b.max()+1;pos=ix;neg=eligible&~ix
    n1=np.bincount(b[pos],minlength=nb);n0=np.bincount(b[neg],minlength=nb);valid=(n1>0)&(n0>0)
    s=np.zeros((nb,y.shape[1]));s0=s.copy();np.add.at(s,b[pos],y[pos]);np.add.at(s0,b[neg],y[neg]);d=s[valid]/n1[valid,None]-s0[valid]/n0[valid,None]
    if len(d):
     rng=np.random.default_rng(SEED);draw=d[rng.integers(len(d),size=(500,len(d)))].mean(1);low,high=np.quantile(draw,[.025,.975],axis=0)
    else:low=high=np.full(y.shape[1],np.nan)
    for j,prog in enumerate(scores):
     for sign in [1,-1]:
      p=ttest_1samp(d[:,j]*sign,0,alternative='greater').pvalue if len(d)>=8 else np.nan
      tests.append(dict(cohort=c,structural_branch=label,programme=prog,scale_um=scale,sign='higher' if sign==1 else 'lower',n_states=int(ix.sum()),n_other_eligible_states=int(neg.sum()),n_paired_blocks=int(valid.sum()),mean_difference=d[:,j].mean() if len(d) else np.nan,descriptive_low=low[j],descriptive_high=high[j],p=p if np.isfinite(p) else 1,status='RUN' if len(d)>=8 else 'INSUFFICIENT_BLOCKS',interval_scope='paired spatial-block resampling within one section',independent_lineage_validation=False))
     for k,bl in enumerate(np.flatnonzero(valid)):blockvalues.append(dict(cohort=c,structural_branch=label,programme=prog,scale_um=scale,block_id=int(bl),branch_minus_other=float(d[k,j])))
  # Shared trunk and residual are exported once, not included in branch-vs-branch comparisons.
  print(c,'branches',len(set(labels[eligible])),'eligible',int(eligible.sum()),'trunk/residual',int((~eligible).sum()),flush=True)
 save(all_dyn,'structural_branch_feature_dynamics.csv');d=pd.DataFrame(tests);d['q_global']=bh(d.p);d['significant']=d.q_global.le(.05)&d.status.eq('RUN');d.to_csv(O/'structural_branch_programme_tests.csv',index=False);save(blockvalues,'structural_branch_programme_block_values.csv');save(composition,'structural_branch_annotation_composition.csv')
 for idx,r in summary.iterrows():
  dd=d[(d.structural_branch==r.structural_branch)&(d.scale_um==500)];summary.loc[idx,'n_programmes_q05_primary_scale']=dd[dd.significant].programme.nunique();summary.loc[idx,'max_paired_blocks_primary_scale']=dd.n_paired_blocks.max();summary.loc[idx,'functional_test_status']='RUN' if (dd.status=='RUN').any() else 'INSUFFICIENT_BLOCKS'
 summary.to_csv(O/'STRUCTURAL_BRANCH_VALIDATION.csv',index=False)
 print('branch tests',len(d),'q05',int(d.significant.sum()),flush=True)
if __name__=='__main__':main()
