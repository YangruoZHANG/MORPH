import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='2'
from pathlib import Path
import sys,json
import numpy as np,pandas as pd
from scipy.stats import rankdata,spearmanr
O=Path(__file__).resolve().parents[1];R=O.parents[1];OLD=R/'outputs/biological_validation_targeted_followup_20261126';A=R/'outputs/biological_consistency_comprehensive_audit_20261125';B=R/'outputs/biological_reference_validation_20261121'
# PORTABLE_FALLBACK
if not A.exists():A=O/'final_statistics/audit'
if not OLD.exists():OLD=O/'reproducibility/project_dependencies/followup_code'
if not B.exists():B=O/'reproducibility/project_dependencies/base'
sys.path.insert(0,str(O/'reproducibility/project_dependencies/external_biology'))
sys.path.insert(0,str(OLD))
from analyse_dynamics import descriptives,uncertainty
from common import bh,blocks
METHODS=['MORPH','CellRank-on-DPT','PAGA+DPT','Palantir'];PANELS={'R0-b0':['PCOLCE','FBLN1','MMP2','MMP1'],'R1-b0':['MZB1','PRDM1','TNFRSF17','DERL3','SLAMF7','TENT5C'],'R2-b0':['FASN','SCD','SQLE','SEC24A']}
def residual(v,c):
 d=rankdata(c,axis=0);d=(d-d.mean(0))/np.maximum(d.std(0),1);d=np.column_stack([np.ones(len(d)),d]);v=rankdata(v,axis=0);v=v-d@np.linalg.lstsq(d,v,rcond=None)[0];norm=np.linalg.norm(v,axis=0);return np.divide(v,norm,out=np.full(v.shape,np.nan),where=norm>1e-8)
def references(c):
 d=pd.read_csv(A/'05_gene_level_direction_concordance.csv');d=d[d.cohort.eq(c)&d.gene.isin(PANELS[c])]
 if c=='R1-b0':
  d=d[d.reference_id.eq('GSE219011')];alias=pd.read_csv(A/'GSE194123_alias_corrected_gene_effects.csv').rename(columns={'gene_symbol':'gene'});alias=alias[alias.gene.isin(PANELS[c])&alias.panel.eq('Secretory')];alias['reference_id']='GSE194123';alias['analysis']='Secretory_alias_corrected';d=pd.concat([d,alias],ignore_index=True)
 if c=='R2-b0':d=d[d.analysis.eq('overall::Lipid_4')]
 return d
def score(c,cond):
 source=O/'controlled_fits'/c/cond;out=O/'controlled_statistics'/c/cond;out.mkdir(parents=True,exist_ok=True)
 if (out/'COMPLETE.json').exists():return
 orders=pd.read_csv(source/'state_pseudotime.csv').set_index('state_id');offered=len(orders);missing=[m for m in METHODS if m not in orders or orders[m].notna().sum()<20]
 coverage=pd.DataFrame([dict(cohort=c,condition=cond,method=m,offered=offered,covered=int(orders[m].notna().sum()) if m in orders else 0,common_n=int(orders.reindex(columns=METHODS).notna().all(axis=1).sum()),all_rankings_available=not missing) for m in METHODS]);coverage.to_csv(out/'coverage.csv',index=False)
 if missing:
  (out/'COMPLETE.json').write_text(json.dumps(dict(status='INCOMPLETE_FOUR_METHOD_COMPARISON',missing=missing)));return
 common=orders.dropna(subset=METHODS);assert len(common)>=20;n=pd.read_csv(O/'reproducibility/controlled_inputs'/c/'states.csv').set_index('node_id').loc[common.index];data=np.load(B/'data/state_expression_Nuclear.npz',allow_pickle=True);genes=list(data['genes']);x=data['expression'][common.index];catalog=pd.read_csv(A/'original_43_programme_catalog.csv');program=pd.read_csv(OLD/'statistical_inputs/definitions/ALL_UNIT_43_PROGRAM_SCORES.csv').set_index('node_id').loc[common.index];j=[genes.index(g) for g in PANELS[c]];px=x[:,j];panel=((px-px.mean(0))/np.maximum(px.std(0),1e-12)).mean(1);values=np.column_stack([x,program.to_numpy(),panel]);names=genes+list(program.columns)+['fixed_panel'];kinds=['gene']*313+['original_programme']*43+['fixed_panel'];cov=pd.read_csv(A/'technical_sensitivity_state_covariates.csv');cov=cov[cov.cohort.eq(c)].set_index('state_id').loc[common.index];covariates=cov[['non_target_nuclear_depth','mean_log1p_nucleus_area','log1p_state_mass','spatial_x','spatial_y']].to_numpy();records=[];curves=[];state=common.copy();state['cohort']=c;state['condition']=cond;state['fixed_panel_score']=panel;state=state.join(cov.drop(columns=['cohort','programme','pseudotime_rank'],errors='ignore'));state.to_csv(out/'per_state_results.csv');reference=references(c);external=[];association=[];paired=[]
 zr=residual(values,covariates);zt=residual(common[METHODS].to_numpy(),covariates);partial=zt.T@zr
 for mi,m in enumerate(METHODS):
  t=common[m].to_numpy();rr,cc,q,v=descriptives(values,t,names,kinds,c,'Nuclear',m,'controlled full fitting roster, conditional A; shared common covered rows; modalities differ');curves.extend([{**r,'condition':cond} for r in cc]);rho=np.array([spearmanr(t,values[:,k]).statistic if np.ptp(values[:,k]) else np.nan for k in range(values.shape[1])])
  for (ref,analysis),refgenes in reference.groupby(['reference_id','analysis']):
   refgenes=refgenes.drop_duplicates('gene').set_index('gene').reindex(PANELS[c]);rs=refgenes.reference_effect.to_numpy(float);ms=np.array([rr[genes.index(g)]['standardized_endpoint'] for g in PANELS[c]]);valid=np.isfinite(rs)&(rs!=0)&np.isfinite(ms);correct=valid&(np.sign(rs)==np.sign(ms));external.append(dict(cohort=c,condition=cond,method=m,reference=ref,analysis=analysis,n_common_states=len(common),n_evaluable=int(valid.sum()),n_concordant=int(correct.sum()),direction_concordance=float(correct.sum()/valid.sum()) if valid.any() else np.nan,across_gene_spearman=spearmanr(ms[valid],rs[valid]).statistic if valid.sum()>=3 else np.nan,morph_effect_definition='method-specific frozen-direction rank quartile S3-S0 / SD_four_means; not clinical-label group contrast'))
  for scale in [250,500,750]:
   b=blocks(n,scale);nb=b.max()+1;u=uncertainty(values,q,b,[r['classification'] for r in rr],500);sums=np.zeros((nb,values.shape[1]));np.add.at(sums,b,zt[:,mi,None]*zr);signs=np.random.default_rng(2026112602).choice([-1,1],size=(999,nb));p=(1+(np.abs(signs@sums)>=np.abs(sums.sum(0))-1e-14).sum(0))/1000;p[~np.isfinite(partial[mi])]=np.nan
   for k,r in enumerate(rr):records.append({**r,'condition':cond,'scale_um':scale,'n_blocks':nb,'rho':rho[k],'partial_rho':partial[mi,k],'block_signflip_p':p[k] if nb>=8 else np.nan,'bootstrap_class_agreement':u['bootstrap_class_agreement'][k],'lodo_class_agreement':u['lodo_class_agreement'][k],'endpoint_low':u['endpoint_low'][k],'endpoint_high':u['endpoint_high'][k],'intermediate_low':u['intermediate_low'][k],'intermediate_high':u['intermediate_high'][k],'held_out_of_fit':cond=='held14' and r['feature'] in [*PANELS[c],'fixed_panel'],'scope':'conditional within-cohort ordering; no lineage truth; 43 programme fit overlap disclosed'})
  print('SCORED',c,cond,m,len(common),flush=True)
 for scale in [250,500,750]:
  b=blocks(n,scale);members=[np.flatnonzero(b==i) for i in range(b.max()+1)];rng=np.random.default_rng(2026112601);draws=[];partials=[]
  for sample in rng.integers(len(members),size=(500,len(members))):
   ix=np.concatenate([members[k] for k in sample]);ts=common[METHODS].to_numpy()[ix];y=panel[ix];draws.append([spearmanr(ts[:,k],y).statistic for k in range(4)]);z=residual(np.column_stack([ts,y]),covariates[ix]);partials.append(z[:,:4].T@z[:,4])
  draws=np.array(draws);partials=np.array(partials);np.savez_compressed(out/f'paired_panel_draws_{scale}.npz',unadjusted=draws,partial=partials)
  for mi,m in enumerate(METHODS):
   association.append(dict(cohort=c,condition=cond,method=m,n_states=len(common),scale_um=scale,rho=spearmanr(common[m],panel).statistic,partial_rho=partial[mi,-1],rho_low=np.quantile(draws[:,mi],.025),rho_high=np.quantile(draws[:,mi],.975),partial_low=np.quantile(partials[:,mi],.025),partial_high=np.quantile(partials[:,mi],.975),interval='500 physical-block bootstrap draws; within-section descriptive'))
   if mi:paired.append(dict(cohort=c,condition=cond,competitor=m,scale_um=scale,n_common_states=len(common),delta_rho=spearmanr(common['MORPH'],panel).statistic-spearmanr(common[m],panel).statistic,low=np.quantile(draws[:,0]-draws[:,mi],.025),high=np.quantile(draws[:,0]-draws[:,mi],.975),delta_partial=partial[0,-1]-partial[mi,-1],partial_low=np.quantile(partials[:,0]-partials[:,mi],.025),partial_high=np.quantile(partials[:,0]-partials[:,mi],.975)))
 pd.DataFrame(records).to_csv(out/'feature_metrics.csv',index=False);pd.DataFrame(curves).to_csv(out/'curves.csv',index=False);pd.DataFrame(external).to_csv(out/'external_direction_metrics.csv',index=False);pd.DataFrame(association).to_csv(out/'panel_associations.csv',index=False);pd.DataFrame(paired).to_csv(out/'paired_panel_differences.csv',index=False);(out/'COMPLETE.json').write_text(json.dumps(dict(status='COMPLETE',n_common_states=len(common)),indent=2))
def main():
 import argparse
 p=argparse.ArgumentParser();p.add_argument('--cohort');p.add_argument('--condition');args=p.parse_args()
 if args.cohort:score(args.cohort,args.condition);return
 rows=[];coverage=[];assocs=[];diff=[];ext=[]
 for c in PANELS:
  for cond in ['full_features','held14']:
   score(c,cond);d=O/'controlled_statistics'/c/cond;coverage.append(pd.read_csv(d/'coverage.csv'))
   if (d/'feature_metrics.csv').exists():
    rows.append(pd.read_csv(d/'feature_metrics.csv'));assocs.append(pd.read_csv(d/'panel_associations.csv'));diff.append(pd.read_csv(d/'paired_panel_differences.csv'));ext.append(pd.read_csv(d/'external_direction_metrics.csv'))
 allr=pd.concat(rows,ignore_index=True);allr['q_joint']=bh(np.r_[allr.block_signflip_p.fillna(1),np.ones(25704-len(allr))])[:len(allr)];allr.to_csv(O/'CONTROLLED_METHOD_COMPARISON_RESULTS.csv',index=False);pd.concat(coverage).to_csv(O/'final_statistics/controlled_coverage.csv',index=False);pd.concat(assocs).to_csv(O/'final_statistics/controlled_panel_associations.csv',index=False);pd.concat(diff).to_csv(O/'final_statistics/controlled_paired_panel_differences.csv',index=False);pd.concat(ext).to_csv(O/'final_statistics/controlled_external_directions.csv',index=False);allr[allr.condition.eq('held14')&allr.held_out_of_fit].to_csv(O/'TARGET_EXCLUSION_VALIDATION_RESULTS.csv',index=False);print('ALL CONTROLLED METRICS COMPLETE',len(allr),flush=True)
if __name__=='__main__':main()
