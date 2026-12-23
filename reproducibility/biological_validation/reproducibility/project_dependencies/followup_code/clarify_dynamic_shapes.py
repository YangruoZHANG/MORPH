from common import *
def main():
 for name in ['INTERMEDIATE_STATE_DYNAMICS.csv','structural_branch_feature_dynamics.csv','FAIR_METHOD_COMPARISON.csv']:
  p=O/name;d=pd.read_csv(p);v=d[[f'S{k}_mean' for k in range(4)]].to_numpy();tol=.1*np.ptp(v,axis=1);dv=np.diff(v,axis=1);mono=(dv>=-tol[:,None]).all(1)|(dv<=tol[:,None]).all(1);d['monotonic_with_locked_tolerance']=mono;d['intermediate_peak_class']=d.classification.eq('intermediate_activation')&~mono;d['activation_timing_vs_shape_note']='intermediate activation can be a monotonic middle step; peak flag separately identifies a transient interior maximum';d.to_csv(p,index=False)
 print('Timing/shape flags added without changing any classification, means or interval')
if __name__=='__main__':main()
