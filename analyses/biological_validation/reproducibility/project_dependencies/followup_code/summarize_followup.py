from common import *
def main():
 d=read(O/'INTERMEDIATE_STATE_DYNAMICS.csv');b=read(O/'structural_branch_feature_dynamics.csv');rows=[]
 for (c,f),s in b[b.feature_type.eq('original_programme')].groupby(['cohort','feature']):
  rows.append(dict(cohort=c,programme=f,n_branches=len(s),positive_endpoint_branches=int((s.endpoint_effect>0).sum()),negative_endpoint_branches=int((s.endpoint_effect<0).sum()),intermediate_activation_branches=int(s.classification.eq('intermediate_activation').sum()),endpoint_min=s.endpoint_effect.min(),endpoint_max=s.endpoint_effect.max(),scope='unadjusted descriptive directions across structural branches; NOT significant opposing biological lineages'))
 save(rows,'branch_opposing_endpoint_descriptions.csv')
 save(d.groupby(['cohort','view','feature_type','classification']).size().rename('n_features').reset_index(),'dynamic_class_counts.csv')
 method=read(O/'FAIR_METHOD_COMPARISON.csv');s=read(O/'method_spatial_block_stability.csv');out=[]
 for (c,m),t in method[method.feature_type.eq('original_programme')].groupby(['cohort','method']):
  for scale in SCALES:
   st=s[s.cohort.eq(c)&s.method.eq(m)&s.scale_um.eq(scale)&s.feature_type.eq('original_programme')]
   out.append(dict(cohort=c,method=m,scale_um=scale,n_programmes=43,intermediate_activation=int(t.classification.eq('intermediate_activation').sum()),transient_repression=int(t.classification.eq('transient_repression').sum()),mean_bootstrap_class_agreement=st.bootstrap_class_agreement.mean(),mean_LODO_class_agreement=st.lodo_class_agreement.mean(),scope='descriptive exploratory projection; 1201 common evaluation states, different fitting rosters; complexity is not accuracy'))
 save(out,'method_programme_dynamics_summary.csv')
 print('Complete class, branch and method summaries saved')
if __name__=='__main__':main()
