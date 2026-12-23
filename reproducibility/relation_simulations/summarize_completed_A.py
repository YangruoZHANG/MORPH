"""Complete A-only readout while the unchanged B/C formal queue continues."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import score_results as s
HERE=Path(__file__).resolve().parent

def main():
    dest=HERE/'analysis_A_complete';dest.mkdir(exist_ok=True);rows=[];relations=[]
    for spec in s.driver.roster(False):
        if spec['experiment']!='A':continue
        d=HERE/'formal'/spec['case_id'];status=json.loads((d/'STATUS.json').read_text());assert status['status']=='COMPLETE'
        for arm in ['full','no_env']:
            p=s.prediction(pd.read_csv(d/'predictions'/arm/'relations_with_truth.csv',keep_default_na=False),arm)
            rows.append(dict(**spec,arm=arm,**s.summarize_counts(p)));relations.append(p.assign(case_id=spec['case_id'],scenario=spec['scenario'],effect=spec['effect'],seed=spec['seed']))
    per=pd.DataFrame(rows);per.to_csv(dest/'per_case_metrics.csv',index=False);pd.concat(relations).to_csv(dest/'all_relation_results.csv',index=False)
    metrics=['promotion_recall','inhibition_recall','recall','precision','f1','fpr','wrong_sign_rate','direction_accuracy'];means=[];diffs=[]
    for (scenario,effect,arm),d in per.groupby(['scenario','effect','arm']):
        for metric in metrics:
            lo,hi=s.bootstrap(d[metric],metric,926140001)
            means.append(dict(scenario=scenario,effect=effect,arm=arm,metric=metric,mean=d[metric].mean(),ci_low=lo,ci_high=hi,n_valid=d[metric].notna().sum(),n_cases=len(d)))
    for (scenario,effect),d in per.groupby(['scenario','effect']):
        for metric in metrics:
            wide=d.pivot(index='case_id',columns='arm',values=metric);delta=wide['full']-wide['no_env'];lo,hi=s.bootstrap(delta,metric,926140002)
            diffs.append(dict(scenario=scenario,effect=effect,metric=metric,mean_full_minus_no_env=delta.mean(),ci_low=lo,ci_high=hi,n_pairs=delta.notna().sum()))
    pd.DataFrame(means).to_csv(dest/'summary_metrics.csv',index=False);pd.DataFrame(diffs).to_csv(dest/'paired_intervals.csv',index=False)
    print('A complete: 240 cases, 480 arms, 2880 relation rows; B/C excluded from this A-only readout.')

if __name__=='__main__':main()
