"""Frozen scoring of the new Phase B/C/D experiments from saved predictions."""
from pathlib import Path
import json
import hashlib
import importlib.util
import sys

import anndata as ad
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('experiment_driver',HERE/'run_experiments.py')
driver=importlib.util.module_from_spec(spec);spec.loader.exec_module(driver)

def ratio(n,d):return n/d if d else np.nan

def summarize_counts(table):
    called=table.called.to_numpy(bool)
    true=table.primary.ne('none').to_numpy()
    sign_correct=(table.predicted_primary==table.primary).to_numpy()
    tp=int(np.sum(called&true&sign_correct));fp=int(np.sum(called&(~true|~sign_correct)));fn=int(np.sum(true&(~called|~sign_correct)));tn=int(np.sum(~true&~called))
    positive=table.primary.eq('promotion').to_numpy();negative=table.primary.eq('inhibition').to_numpy()
    collision_truth=table.signature.map(driver.as_bool).to_numpy();collision=table.predicted_signature.to_numpy(bool)
    collision_tp=int(np.sum(collision&collision_truth&sign_correct&called));collision_fp=int(np.sum(collision&~collision_truth));collision_fn=int(np.sum(collision_truth))-collision_tp
    branch_correct=(table.affected_branch.astype(str)==table.truth_affected_branch.astype(str)).to_numpy()
    return dict(tp=tp,fp=fp,fn=fn,tn=tn,n_relations=len(table),n_true=int(true.sum()),n_null=int((~true).sum()),promotion_recall=ratio(int(np.sum(called&sign_correct&positive)),int(positive.sum())),inhibition_recall=ratio(int(np.sum(called&sign_correct&negative)),int(negative.sum())),recall=ratio(tp,int(true.sum())),precision=ratio(tp,tp+fp),f1=ratio(2*tp,2*tp+fp+fn),fpr=ratio(int(np.sum(called&~true)),int((~true).sum())),wrong_sign_rate=ratio(int(np.sum(called&true&~sign_correct)),int(np.sum(called&true))),direction_accuracy=ratio(tp,int(np.sum(called&true))),abstention_rate=float(np.mean(~called)),case_any_fp=bool(fp),fdp=ratio(fp,int(called.sum())),collision_tp=collision_tp,collision_fp=collision_fp,collision_fn=collision_fn,collision_recall=ratio(collision_tp,int(collision_truth.sum())),conditional_signature_recall=ratio(collision_tp,int(np.sum(collision_truth&called&sign_correct))),collision_precision=ratio(collision_tp,collision_tp+collision_fp),collision_fpr=ratio(collision_fp,int(np.sum(~collision_truth))),branch_accuracy=ratio(int(np.sum(called&true&sign_correct&branch_correct)),int(np.sum(called&true&sign_correct))),end_to_end_branch_recall=ratio(int(np.sum(called&true&sign_correct&branch_correct)),int(true.sum())),signature_branch_accuracy=ratio(int(np.sum(collision&collision_truth&sign_correct&branch_correct)),collision_tp))

def add_localization(frame,directory):
    truth=pd.read_csv(directory/'event/generator_truth.csv')
    node=pd.read_csv(directory/'phase_a/T0_STATE_NODE_ASSIGNMENTS.csv')
    for index,row in frame.iterrows():
        called=bool(row.called)
        predicted=set(str(row.get('localized_support_unit_ids','')).split(';'))-{'','nan','none'} if called else set()
        positions=node.index[(node.root_id==row.receiver_root)&(node.branch_id==row.truth_affected_branch)] if row.primary!='none' else []
        actual=set(node.loc[positions,'unit_id'])
        hit=len(predicted&actual)
        frame.loc[index,'localized_state_tp']=hit;frame.loc[index,'localized_state_fp']=len(predicted-actual);frame.loc[index,'localized_state_fn']=len(actual-predicted)
        frame.loc[index,'localized_state_precision']=ratio(hit,len(predicted));frame.loc[index,'localized_state_recall']=ratio(hit,len(actual));frame.loc[index,'localized_state_f1']=ratio(2*hit,len(predicted)+len(actual))
    return frame

def prediction(table,arm):
    table=table.copy()
    table['called']=table.is_called.fillna(False).map(driver.as_bool)
    table['predicted_primary']=np.where(table.called,np.where(pd.to_numeric(table.raw_monotone_statistic,errors='coerce')<0,'inhibition','promotion'),'none')
    table['predicted_signature']=table.called&table.event_type.eq('collision_convergence')
    if arm=='primary_only':table['predicted_signature']=False
    table['arm']=arm
    return table

def spatial_reference(directory,truth):
    a=ad.read_h5ad(directory/'event/synthetic.h5ad');nodes=pd.read_csv(directory/'phase_a/T0_STATE_NODE_ASSIGNMENTS.csv');xy=a.obs[['spatial_x','spatial_y']].to_numpy();x=np.log1p(a.X)
    s=x[:,:driver.GENES_PER_SET].mean(1);y=x[:,driver.GENES_PER_SET:2*driver.GENES_PER_SET].mean(1)
    table=truth.rename(columns={'affected_branch':'truth_affected_branch'}).copy()
    for index,row in table.iterrows():
        si=np.flatnonzero(nodes.root_id==row.source_root);ri=np.flatnonzero(nodes.root_id==row.receiver_root)
        ss=si[s[si]>=np.quantile(s[si],.6)]
        distance=cdist(xy[ri],xy[ss]).min(1)
        contact=float(np.mean(distance<=20.))>=.5
        rho=float(spearmanr(-distance,y[ri]).statistic)
        table.loc[index,'called']=contact;table.loc[index,'predicted_primary']=('promotion' if rho>=0 else 'inhibition') if contact else 'none';table.loc[index,'predicted_signature']=contact;table.loc[index,'affected_branch']='none'
    table['arm']='spatial_proximity';return table

def bootstrap(data,metric,seed,n=5000):
    values=np.asarray(data,dtype=float);values=values[np.isfinite(values)]
    if not len(values):return np.nan,np.nan
    rng=np.random.default_rng(seed);draws=np.mean(values[rng.integers(0,len(values),(n,len(values)))],axis=1)
    return tuple(np.quantile(draws,[.025,.975]))

def main():
    dest=HERE/'analysis';dest.mkdir(exist_ok=True)
    relations=[];cases=[];structural=[];statuses=[]
    for spec in driver.roster(False):
        directory=HERE/'formal'/spec['case_id']
        file=directory/'STATUS.json'
        status=json.loads(file.read_text()) if file.exists() else dict(spec,status='NOT_RUN')
        statuses.append(status)
        for arm in (['full','no_env'] if spec['experiment'] in ['A','B'] else ['full']):
            source=directory/'predictions'/arm/'relations_with_truth.csv'
            if not source.exists():continue
            raw=pd.read_csv(source,keep_default_na=False)
            table=prediction(raw,arm)
            variants=[table]
            if spec['experiment']=='B' and arm=='full':
                variants += [prediction(raw,'primary_only'),spatial_reference(directory,pd.read_csv(directory/'event/relation_truth.csv',keep_default_na=False))]
            for item in variants:
                item=add_localization(item,directory);item['case_id']=spec['case_id'];item['experiment']=spec['experiment'];item['scenario']=spec['scenario'];item['effect']=spec['effect'];item['seed']=spec['seed']
                relations.append(item)
                cases.append(dict(spec,arm=item.arm.iloc[0],run_status=status['status'],**summarize_counts(item)))
        f=directory/'refinement/per_case_metrics.csv'
        if f.exists():
            t=pd.read_csv(f);t['experiment']='C';structural.append(t)
    pd.DataFrame(statuses).to_csv(dest/'all_execution_status.csv',index=False)
    if relations:pd.concat(relations,ignore_index=True).to_csv(dest/'all_relation_results.csv',index=False)
    per=pd.DataFrame(cases);per.to_csv(dest/'per_case_metrics.csv',index=False)
    structures=pd.concat(structural,ignore_index=True) if structural else pd.DataFrame();structures.to_csv(dest/'topology_per_case_metrics.csv',index=False)
    summaries=[];differences=[]
    metrics=['promotion_recall','inhibition_recall','recall','precision','f1','fpr','wrong_sign_rate','direction_accuracy','abstention_rate','collision_recall','conditional_signature_recall','collision_precision','collision_fpr','branch_accuracy','end_to_end_branch_recall','signature_branch_accuracy']
    for (experiment,scenario,effect,arm),group in per.groupby(['experiment','scenario','effect','arm']):
        for metric in metrics:
            values=group[metric].to_numpy(float);lo,hi=bootstrap(values,metric,926140001)
            summaries.append(dict(experiment=experiment,scenario=scenario,effect=effect,arm=arm,metric=metric,mean=float(np.nanmean(values)) if np.isfinite(values).any() else np.nan,ci_low=lo,ci_high=hi,n_valid=int(np.isfinite(values).sum()),n_cases=len(group),n_planned=sum(s['experiment']==experiment and s['scenario']==scenario and s['effect']==effect for s in driver.roster(False)),interval='5000 independent-case bootstrap descriptive interval'))
    for (experiment,scenario,effect),group in per[per.experiment.isin(['A','B'])].groupby(['experiment','scenario','effect']):
        for metric in metrics:
            pivot=group.pivot(index='case_id',columns='arm',values=metric)
            if not {'full','no_env'}<=set(pivot):continue
            delta=pivot['full']-pivot['no_env'];lo,hi=bootstrap(delta,metric,926140002)
            differences.append(dict(experiment=experiment,scenario=scenario,effect=effect,metric=metric,comparison='full minus no_env',mean_difference=delta.mean(),ci_low=lo,ci_high=hi,n_paired_valid=int(delta.notna().sum())))
    if len(structures):
        for scenario,g in structures.groupby('scenario'):
            for method,h in g.groupby('method'):
                for metric in ['edge_f1','branch_ari','pseudotime_spearman_graph_depth','coverage','swap_precision','correction_recall','wrong_added_edges','added_edges','false_modification','candidate_legal','connected','acyclic','root_protected']:
                    values=pd.to_numeric(h[metric],errors='coerce');lo,hi=bootstrap(values,metric,926140003)
                    summaries.append(dict(experiment='C',scenario=scenario,arm=method,metric=metric,mean=values.mean(),ci_low=lo,ci_high=hi,n_valid=int(values.notna().sum()),n_cases=len(h),n_planned=30))
            for metric in ['edge_f1','branch_ari','pseudotime_spearman_graph_depth','coverage','swap_precision','correction_recall']:
                pivot=g.pivot(index='case_id',columns='method',values=metric)
                for left,right in [('Full Refinement','Baseline Tree'),('Full Refinement','Local-cost-only'),('Oracle-relation Refinement','Full Refinement')]:
                    delta=pivot[left]-pivot[right];lo,hi=bootstrap(delta,metric,926140004)
                    differences.append(dict(experiment='C',scenario=scenario,metric=metric,comparison=left+' minus '+right,mean_difference=delta.mean(),ci_low=lo,ci_high=hi,n_paired_valid=int(delta.notna().sum())))
    pd.DataFrame(summaries).to_csv(dest/'summary_metrics.csv',index=False);pd.DataFrame(differences).to_csv(dest/'paired_intervals.csv',index=False)
    print('Scored',len(per),'case-arm rows;',len(structures),'topology rows;',len(relations),'relation tables')

if __name__=='__main__':main()
