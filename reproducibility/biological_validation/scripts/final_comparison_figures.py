"""Display every cohort/comparator, including all unfavourable differences."""
from final_figures import *
def main():
 a=pd.read_csv(O/'final_statistics/controlled_panel_associations.csv');d=pd.read_csv(O/'final_statistics/controlled_paired_panel_differences.csv');fig,axs=plt.subplots(3,2,figsize=(7.5,8.6),layout='constrained')
 for row,c in enumerate(PANELS):
  s=a[a.cohort.eq(c)&a.condition.eq('held14')&a.scale_um.eq(500)];ax=axs[row,0]
  for i,r in enumerate(s.itertuples()):ax.plot([r.partial_low,r.partial_high],[i,i],color=COL[c],lw=2);ax.scatter(r.partial_rho,i,color=COL[c]);ax.text(.96,i,f'{r.partial_rho:.3f}',transform=ax.get_yaxis_transform(),va='center',ha='right',fontsize=8)
  ax.set_yticks(range(len(s)),s.method);ax.invert_yaxis();ax.set_ylim(3.8,-.7);ax.set_xlim(-.15,.85);ax.axvline(0,color='#aaa',lw=.8);ax.set_xlabel('Fixed-panel partial Spearman ρ');label(ax,chr(65+row*2),f'{c[:2]} | held14 refit, n={s.n_states.iloc[0]:,}')
  s=d[d.cohort.eq(c)&d.condition.eq('held14')&d.scale_um.eq(500)];ax=axs[row,1]
  for i,r in enumerate(s.itertuples()):ax.plot([r.partial_low,r.partial_high],[i,i],color=COL[c],lw=2);ax.scatter(r.delta_partial,i,color=COL[c])
  ax.set_yticks(range(len(s)),s.competitor);ax.invert_yaxis();ax.set_xlim(-.3,.22);ax.axvline(0,color='#aaa',lw=.8);ax.set_xlabel('MORPH − comparator partial ρ');label(ax,chr(66+row*2),'Paired 500 μm block interval')
 save(fig,'Main_Figure_C',True);data(a[a.condition.eq('held14')],'MainC_held14_all_scales_associations.csv');data(d[d.condition.eq('held14')],'MainC_held14_all_scales_paired.csv')
 fig,axs=plt.subplots(1,3,figsize=(7.5,4.8),layout='constrained')
 for ax,c in zip(axs,PANELS):
  s=d[d.cohort.eq(c)&d.condition.eq('held14')&~d.competitor.eq('PAGA+DPT')]
  for i,r in enumerate(s.itertuples()):ax.plot([r.partial_low,r.partial_high],[i,i],color=COL[c]);ax.scatter(r.delta_partial,i,color=COL[c],s=15)
  ax.set_yticks(range(len(s)),[f'{r.competitor}\n{r.scale_um} μm' for r in s.itertuples()],fontsize=8);ax.invert_yaxis();ax.axvline(0,color='#aaa');ax.set_title(c[:2]+' | all prespecified scales');ax.set_xlabel('MORPH − comparator partial ρ')
 save(fig,'Controlled_held14_all_scales')
 alias=pd.read_csv(O/'final_statistics/audit/GSE194123_alias_corrected_summary.csv');old=pd.read_csv(O/'final_statistics/audit/08_three_trajectory_summary.csv');old=old[old.reference_id.eq('GSE194123')&old.analysis.eq('Secretory')].iloc[0];new=alias[alias.panel.eq('Secretory')].iloc[0];rows=pd.DataFrame([dict(version='Historical alias-incomplete',k=old.n_concordant,n=old.n_evaluable,rho=old.effect_spearman_rho),dict(version='Exact FAM46C → TENT5C',k=new.n_concordant,n=new.n_evaluable,rho=new.effect_spearman_rho)]);fig,axs=plt.subplots(1,2,figsize=(7.5,3),layout='constrained');axs[0].bar(rows.version,rows.k/rows.n,color=['#aaa',COL['R1-b0']]);axs[0].set_ylim(0,1.2);axs[0].set_ylabel('Direction fraction');axs[1].bar(rows.version,rows.rho,color=['#aaa',COL['R1-b0']]);axs[1].set_ylim(0,1);axs[1].set_ylabel('Across-gene Spearman ρ')
 for i,r in rows.iterrows():axs[0].text(i,1.03,f'{int(r.k)}/{int(r.n)}',ha='center')
 for ax in axs:ax.tick_params(axis='x',labelrotation=12)
 save(fig,'GSE194123_alias_correction');data(rows,'Supp_GSE194123_alias_correction.csv');print('Main C, all scales and exact alias correction figures generated',flush=True)
if __name__=='__main__':main()
