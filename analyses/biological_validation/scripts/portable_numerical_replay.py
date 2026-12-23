"""Repository-independent numerical verification from packaged raw sufficient statistics."""
from pathlib import Path
import json
import numpy as np,pandas as pd
from scipy.stats import rankdata,spearmanr,kendalltau
O=Path(__file__).resolve().parents[1]
def residual(v,c):
 d=rankdata(c,axis=0);d=(d-d.mean(0))/np.maximum(d.std(0),1);d=np.column_stack([np.ones(len(d)),d]);v=rankdata(v,axis=0);v=v-d@np.linalg.lstsq(d,v,rcond=None)[0];norm=np.linalg.norm(v,axis=0);return np.divide(v,norm,out=np.full(v.shape,np.nan),where=norm>1e-8)
def main():
 checks=[]
 def check(name,actual,expected,tol=1e-10):
  ok=bool(np.allclose(actual,expected,atol=tol,rtol=tol,equal_nan=True));checks.append(dict(check=name,passed=ok,max_abs_error=float(np.nanmax(np.abs(np.asarray(actual)-np.asarray(expected))))));assert ok,name
 stage=pd.read_csv(O/'figure_source_data/GSE242330_COUNTS_TO_SCORE_ALL48_ROWS.csv');stage['recomputed']=np.log1p(stage.pooled_count*1e6/stage.total_all_assay_count);check('all48 raw-stage count to logCPM',stage.recomputed,stage.ln1p_CPM)
 score=pd.read_csv(O/'final_statistics/audit/07_gse242330_programme_scores.csv');computed=stage.groupby(['replicate','stage']).recomputed.mean()
 check('all8 pseudobulk scores',[computed.loc[(r.replicate,r.stage)] for r in score.itertuples()],score.programme_score)
 for rep,g in score.groupby('replicate'):
  g=g.sort_values('stage_index');check(f'profile{rep} Spearman',spearmanr(g.stage_index,g.programme_score).statistic,1);check(f'profile{rep} Kendall',kendalltau(g.stage_index,g.programme_score).statistic,1)
 ex=pd.read_csv(O/'figure_source_data/RAW_TO_STATE_NUMERICAL_EXAMPLES.csv');check('all member count-depth-log values (float32 cache tolerance)',np.log1p(ex.raw_gene_count*ex.positive_depth_median/np.maximum(ex.raw_cell_panel_depth,1)),ex.ln1p_scaled,1e-6)
 for key,g in ex.groupby(['cohort','view','state_id']):check(str(key)+' actual member mean',np.sum(g.ln1p_scaled*g.member_weight),g.cached_metacell_mean.iloc[0],1e-6)
 data=np.load(O/'reproducibility/project_dependencies/base/data/state_expression_Nuclear.npz',allow_pickle=True);genes=list(data['genes']);panels=json.loads((O/'reproducibility/CONTROLLED_PROTOCOL_LOCK.json').read_text())['panels'];assoc=pd.read_csv(O/'final_statistics/controlled_panel_associations.csv')
 for c,gs in panels.items():
  for condition in ['full_features','held14']:
   s=pd.read_csv(O/f'controlled_statistics/{c}/{condition}/per_state_results.csv');x=data['expression'][s.state_id.to_numpy()][:,[genes.index(g) for g in gs]];panel=((x-x.mean(0))/np.maximum(x.std(0),1e-12)).mean(1);check(c+condition+' response from actual nuclear matrix',panel,s.fixed_panel_score)
   cv=s[['non_target_nuclear_depth','mean_log1p_nucleus_area','log1p_state_mass','spatial_x','spatial_y']].to_numpy();ref=assoc[assoc.cohort.eq(c)&assoc.condition.eq(condition)&assoc.scale_um.eq(500)].set_index('method')
   for m in ['MORPH','CellRank-on-DPT','PAGA+DPT','Palantir']:
    rho=spearmanr(s[m],panel).statistic;z=residual(np.column_stack([s[m],panel]),cv);partial=float(z[:,0]@z[:,1]);check(c+condition+m+' unadjusted rho',rho,ref.loc[m,'rho']);check(c+condition+m+' partial rho',partial,ref.loc[m,'partial_rho'])
   check(c+condition+' identical shared DPT',s['CellRank-on-DPT'],s['PAGA+DPT'])
 pd.DataFrame(checks).to_csv(O/'reproducibility/PORTABLE_NUMERICAL_REPLAY_CHECKS.csv',index=False);print(json.dumps(dict(passed=len(checks),failed=sum(not x['passed'] for x in checks),original_repository_required=False)),flush=True)
if __name__=='__main__':main()
