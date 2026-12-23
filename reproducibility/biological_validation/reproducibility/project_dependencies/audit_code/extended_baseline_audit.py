"""Reuse archived R0/R2 projections; distinguish evaluation and fitting rosters."""
from pathlib import Path
import sys,hashlib
import numpy as np
import pandas as pd
from scipy.stats import rankdata,spearmanr
OUT=Path(__file__).resolve().parent;REPO=OUT.parents[1];BASE=REPO/'outputs/biological_reference_validation_20261121';CROSS=BASE/'cross_method_benchmark'
sys.path.insert(0,str(CROSS/'code'));from score_external_comparison import score_ref
sys.path.insert(0,str(OUT));import run_audit as a

def main():
    d=pd.read_csv(OUT/'14_baseline_method_comparison.csv');d=d[~d.cohort.isin(['R0-b0','R2-b0'])]
    old=pd.read_csv(CROSS/'exploratory/projected_reference_metrics.csv');old['analysis']='original archived exploratory projection';old['source_file']='cross_method_benchmark/exploratory/projected_reference_metrics.csv'
    old['limitation']='MORPH fit full cohort; baseline fit 1201-state subset. Common evaluation roster does not make fitting inputs identical.'
    new=[];by=[];source=[];prog=[]
    z=np.load(BASE/'data/state_expression_Nuclear.npz',allow_pickle=True)
    for c in ['R0-b0','R2-b0']:
        folder=CROSS/'exploratory'/c;orders=pd.read_csv(folder/'method_state_orders.csv');effects=pd.read_csv(folder/'method_effects.csv')
        shared=orders.pivot(index='state_id',columns='method',values='pseudotime').dropna();assert len(shared)==1201
        for name in ['method_state_orders.csv','method_effects.csv','common_state_ids.csv','method_coverage_audit.csv']:
            p=folder/name;source.append(dict(path=str(p.relative_to(REPO)),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
        if c=='R2-b0':
            ref=pd.read_csv(BASE/'malignant_followup/per_gene_effects.csv')
            for (acc,an),part in ref[ref.programme=='Lipid_4'].groupby(['accession','analysis']):
                r=part[['gene','reference_standardized']].rename(columns={'gene':'gene_symbol','reference_standardized':'reference_effect'})
                su,ge=score_ref(effects,r,acc+'::'+an,'all_measured_intersection');su['cohort']=c;su['panel']='Lipid_4';su['status']='EXPLORATORY_DIFFERENT_FITTING_ROSTERS';su['analysis']='standardized reference effect, frozen common evaluation subset';su['n_common_states']=1201;su['coverage']=1201/8298;su['limitation']='MORPH fit 8298, baselines fit 1201; not a strict same-input inference comparison';new.append(su);by.append(ge.assign(cohort=c,source_definition='standardized reference effects'))
        ix=pd.Index(z['genes']).get_indexer(a.PANELS[c]);x=z['expression'][shared.index][:,ix];score=((x-x.mean(0))/x.std(0,ddof=0)).mean(1)
        for method in shared:
            tau=shared[method].to_numpy();rank=(rankdata(tau)-1)/(len(tau)-1);q=np.minimum((rank*4).astype(int),3);v=np.array([score[q==i].mean() for i in range(4)])
            prog.append(dict(cohort=c,method=method,n_evaluation_states=1201,coverage=1201/(2599 if c=='R0-b0' else 8298),programme_spearman=spearmanr(tau,score).statistic,programme_endpoint=v[3]-v[0],dynamics=a.classify(v),status='EXPLORATORY_DIFFERENT_FITTING_ROSTERS',reason='Archived genuine native orders available, but fitting rosters differ; no refit permitted in this audit'))
    pd.concat([d,old,*new],ignore_index=True).to_csv(OUT/'14_baseline_method_comparison.csv',index=False)
    pd.concat(by).to_csv(OUT/'R2_exploratory_common_subset_method_genes.csv',index=False)
    pd.DataFrame(prog).to_csv(OUT/'R0_R2_exploratory_programme_comparison.csv',index=False)
    pd.DataFrame(source).to_csv(OUT/'R0_R2_native_order_source_hashes.csv',index=False)
    pd.read_csv(CROSS/'coverage_and_orientation.csv').to_csv(OUT/'all_native_method_coverage_and_orientation.csv',index=False)
    print('Reused native R0/R2 1201-state subsets; retained fitting-roster caveat, no new inference.')

if __name__=='__main__':main()
