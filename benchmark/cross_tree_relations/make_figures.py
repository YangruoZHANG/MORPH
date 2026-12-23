"""Publication figures from the frozen experiment summary tables."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'pdf.fonttype':42,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False})
COLORS={'full':'#3975A5','no_env':'#CF8A53','Full Refinement':'#3975A5','Baseline Tree':'#697582','Local-cost-only':'#CF8A53','Oracle-relation Refinement':'#7B61A8'}

def save(fig,name):
    out=HERE/'figures';out.mkdir(exist_ok=True)
    for ext in ['pdf','svg','png']:fig.savefig(out/f'{name}.{ext}',bbox_inches='tight',dpi=220)
    plt.close(fig)

def main():
    summary=pd.read_csv(HERE/'analysis/summary_metrics.csv')
    a=summary[summary.experiment=='A']
    fig,axes=plt.subplots(2,4,figsize=(12,5.8),sharex=True)
    for j,scenario in enumerate(['clean','measured','noisy','omitted']):
        for i,metric in enumerate(['recall','fpr']):
            ax=axes[i,j]
            for arm in ['full','no_env']:
                part=a[(a.scenario==scenario)&(a.metric==metric)&(a.arm==arm)].sort_values('effect')
                ax.plot(part.effect,part['mean'],'o-',color=COLORS[arm],label=arm)
                ax.fill_between(part.effect,part.ci_low,part.ci_high,color=COLORS[arm],alpha=.12)
            ax.set_ylim(-.03,1.03);ax.set_ylabel('Typed recall' if i==0 else 'Null-pair FPR')
            if i==0:ax.set_title(scenario.replace('_',' ').capitalize())
            else:ax.set_xlabel('Latent coefficient magnitude')
    axes[0,0].legend();fig.suptitle('Environment-program adjustment across prespecified scenarios',fontsize=12)
    fig.text(.5,-.015,'Case means and descriptive 95% bootstrap intervals; 20 independent cases per scenario and effect.',ha='center',fontsize=8)
    save(fig,'A_environment_ablation')
    b=summary[(summary.experiment=='B')&summary.arm.isin(['full','no_env'])]
    scenarios=['promotion_signature','inhibition_signature','promotion','inhibition','contact_only','environment_signature_null']
    fig,axes=plt.subplots(1,3,figsize=(13,4.8))
    for ax,metric,title in zip(axes,['recall','collision_recall','collision_fpr'],['Primary typed recall','End-to-end signature recall','Signature false-positive rate']):
        for k,arm in enumerate(['full','no_env']):
            part=b[(b.metric==metric)&(b.arm==arm)].set_index('scenario').reindex(scenarios)
            x=np.arange(6)+(k-.5)*.16
            ax.errorbar(x,part['mean'],yerr=np.vstack([part['mean']-part.ci_low,part.ci_high-part['mean']]),fmt='o',capsize=2,color=COLORS[arm],label=arm)
        ax.set_xticks(range(6),[s.replace('_','\n') for s in scenarios],rotation=45,ha='right');ax.set_ylim(-.03,1.03);ax.set_title(title)
    axes[0].legend();fig.suptitle('Primary and additional collision-signature recovery',fontsize=12)
    fig.text(.5,-.03,'NA denotes a zero truth denominator; 30 independent cases per scenario. All six scenarios retained.',ha='center',fontsize=8)
    save(fig,'B_collision_signature')
    c=summary[summary.experiment=='C'];scenarios=['recoverable','ambiguous','correct','null_error','ineligible','unavailable_parent']
    fig,axes=plt.subplots(1,3,figsize=(13,4.8))
    for ax,metric,title in zip(axes,['edge_f1','swap_precision','false_modification'],['Directed edge F1','Precision among accepted swaps','Any structural modification']):
        for k,arm in enumerate(['Baseline Tree','Local-cost-only','Full Refinement','Oracle-relation Refinement']):
            part=c[(c.metric==metric)&(c.arm==arm)].set_index('scenario').reindex(scenarios);x=np.arange(6)+(k-1.5)*.14
            ax.errorbar(x,part['mean'],yerr=np.vstack([part['mean']-part.ci_low,part.ci_high-part['mean']]),fmt='o',capsize=2,color=COLORS[arm],label=arm)
        ax.set_xticks(range(6),[s.replace('_','\n') for s in scenarios],rotation=45,ha='right');ax.set_ylim(-.03,1.03);ax.set_title(title)
    axes[0].legend(fontsize=6);fig.suptitle('Controlled local parent-edge refinement',fontsize=12)
    fig.text(.5,-.03,'NA swap precision means no accepted swap; 30 cases per scenario. Structural integrity is reported separately.',ha='center',fontsize=8)
    save(fig,'C_local_refinement')

if __name__=='__main__':main()
