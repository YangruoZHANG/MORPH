"""Draw the external pathology contrasts and the frozen R2 programme scores."""
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def save(fig, out, name):
    fig.savefig(out/f'{name}.pdf', metadata={'CreationDate':None,'ModDate':None})
    fig.savefig(out/f'{name}.svg')
    fig.savefig(out/f'{name}.png',dpi=175)
    plt.close(fig)


def main(out):
    folder=out/'figures'
    folder.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size':8,'font.family':'sans-serif',
                         'font.sans-serif':['Arial','DejaVu Sans'],'pdf.fonttype':42,
                         'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False})
    data=pd.read_csv(out/'per_gene_effects.csv').query("analysis=='overall' and programme=='Lipid_4'")
    summary=pd.read_csv(out/'dataset_programme_summary.csv').query("analysis=='overall'")
    accessions=list(dict.fromkeys(data.accession))
    fig,axs=plt.subplots(1,len(accessions),figsize=(7.2,2.7),layout='constrained',squeeze=False)
    fig.suptitle('External pathology-stage comparison',fontsize=10)
    xy=data[['morph_standardized','reference_standardized']].to_numpy(float)
    span=np.nanmax(np.abs(xy),axis=0)
    labels={'FASN':'o','SCD':'s','SQLE':'^','SEC24A':'D'}
    for ax,acc in zip(axs.flat,accessions):
        d=data.loc[data.accession.eq(acc)&data.eligible]
        s=summary.loc[summary.accession.eq(acc)&summary.programme.eq('Lipid_4')].iloc[0]
        assert len(d)==s.n and d.concordant.sum()==s.k
        ax.axhline(0,color='.7',lw=.7)
        ax.axvline(0,color='.7',lw=.7)
        for row in d.itertuples():
            ax.scatter(row.morph_standardized,row.reference_standardized,
                       marker=labels[row.gene],s=27,color='#386C8A' if row.concordant else '#B46947')
        ax.set(xlim=(-span[0]*1.15,span[0]*1.15),ylim=(-span[1]*1.15,span[1]*1.15),
               title=f'{acc}\n{int(s.k)}/{int(s.n)} same direction',
               xlabel='MORPH contrast (SD)')
    axs[0,0].set_ylabel('Reference contrast (SD)')
    handles=[plt.Line2D([],[],linestyle='',marker=marker,label=gene,color='.25') for gene,marker in labels.items()]
    fig.legend(handles=handles,loc='outside lower center',ncols=4,frameon=False)
    save(fig,folder,'R2_pathology_gene_effects')

    selections=['Lipid_4','FASN_SCD_SQLE','Hallmark_Cholesterol','R-HSA-191273','R-HSA-1655829','R-HSA-2426168']
    short={'Lipid_4':'Four markers','FASN_SCD_SQLE':'FASN/SCD/SQLE','Hallmark_Cholesterol':'Cholesterol homeostasis',
           'R-HSA-191273':'Cholesterol biosynthesis','R-HSA-1655829':'SREBP regulation',
           'R-HSA-2426168':'SREBP activation'}
    local=pd.read_csv(out/'MORPH_R2_programmes_by_frozen_quartile.csv')
    fig,axes=plt.subplots(1,2,figsize=(7.2,3.4),width_ratios=[1,1.45],layout='constrained')
    palette=['#386C8A','#B46947','#537B5E','#745E90','#906D3C','#74828A']
    for programme,color in zip(selections,palette):
        profile=local.loc[local.programme.eq(programme)]
        axes[0].plot(profile.quartile,profile.programme_z_mean,'.-',label=short[programme],color=color,lw=1)
    axes[0].set(xlabel='Frozen R2 pseudotime quartile',ylabel='Mean programme score (SD)',title='MORPH state expression')
    axes[0].legend(fontsize=6,frameon=False,loc='best')
    for i,(acc,color) in enumerate(zip(accessions,palette)):
        d=summary.loc[summary.accession.eq(acc)].set_index('programme').reindex(selections)
        x=d.reference_programme_delta.to_numpy(float)
        lo=d.programme_low.to_numpy(float)
        hi=d.programme_high.to_numpy(float)
        y=np.arange(len(selections))+(i-(len(accessions)-1)/2)*.15
        axes[1].hlines(y,lo,hi,color=color,lw=.9)
        axes[1].scatter(x,y,color=color,s=14,label=acc)
    axes[1].axvline(0,color='.7',lw=.7)
    axes[1].set(yticks=np.arange(len(selections)),yticklabels=[short[k] for k in selections],
                xlabel='Invasive − DCIS programme effect (SD)',title='External pathology contrasts')
    axes[1].invert_yaxis()
    axes[1].legend(fontsize=6,frameon=False,loc='best')
    save(fig,folder,'R2_programme_comparisons')


if __name__=='__main__':
    main(Path(sys.argv[1]))
