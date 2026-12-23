"""Publication figures from complete new numerical tables only."""
from common import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import ListedColormap
from matplotlib.backends.backend_pdf import PdfPages
F=O/'figures';F.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'})
COL={'R0-b0':'#327F98','R2-b0':'#BA654B'}
def export(fig,name):
 for ext in ['pdf','svg','png']:fig.savefig(F/(name+'.'+ext),bbox_inches='tight',dpi=300)
 plt.close(fig)
def main():
 d=read(O/'INTERMEDIATE_STATE_DYNAMICS.csv');s=read(O/'spatial_block_dynamics_stability.csv');curves=read(O/'continuous_pseudotime_dynamics.csv')
 fig,axs=plt.subplots(2,4,figsize=(13,6.5),layout='constrained')
 for i,c in enumerate(COHORTS):
  markers=['MMP1','MMP2','PCOLCE','FBLN1'] if c=='R0-b0' else ['SQLE','SCD','FASN','SEC24A']
  for ax,g in zip(axs[i],markers):
   r=d[d.cohort.eq(c)&d.view.eq('Nuclear')&d.feature.eq(g)].iloc[0];cc=curves[curves.cohort.eq(c)&curves.view.eq('Nuclear')&curves.feature.eq(g)]
   ax.plot(cc.tau_rank_center,cc['mean'],color=COL[c],alpha=.5,lw=1.2,label='20-bin means');ax.plot([.125,.375,.625,.875],[r[f'S{k}_mean'] for k in range(4)],'o-',color=COL[c],label='Fixed quartiles')
   ci=s[s.cohort.eq(c)&s.view.eq('Nuclear')&s.feature.eq(g)&s.scale_um.eq(500)].iloc[0]
   ax.set_title(c[:2]+' | '+g,loc='left',fontweight='bold');ax.set_xlabel('Frozen pseudotime rank');ax.set_ylabel('Mean log-normalized expression')
   ax.text(.02,.98,f"Peak − endpoints: {r.intermediate_peak_effect:.3g}\nBlock interval [{ci.intermediate_low:.3g}, {ci.intermediate_high:.3g}]",transform=ax.transAxes,va='top',fontsize=8)
 axs[0,0].legend(loc='lower right',fontsize=7);export(fig,'A_fixed_markers_and_intermediate_effects')
 # All313 genes in fixed assay order: no response-driven selection.
 genes=[g for g in read(O/'INTERMEDIATE_STATE_DYNAMICS.csv').query("feature_type == 'gene'").feature.unique()]
 fig,axs=plt.subplots(1,2,figsize=(12,8),layout='constrained')
 for ax,c in zip(axs,COHORTS):
  t=d[d.cohort.eq(c)&d.view.eq('Nuclear')&d.feature_type.eq('gene')].set_index('feature').loc[genes];v=t[[f'S{k}_mean' for k in range(4)]].to_numpy();v=(v-v.mean(1,keepdims=True))/np.maximum(v.std(1,keepdims=True),1e-12);im=ax.imshow(v,aspect='auto',cmap='RdBu_r',vmin=-2,vmax=2);ax.set_title(c[:2]+' | all 313 assayed genes');ax.set_xticks(range(4),['S0','S1','S2','S3']);ax.set_yticks([]);ax.set_ylabel('All assay genes, fixed input order');fig.colorbar(im,ax=ax,label='Within-gene four-mean z-score',shrink=.5)
 export(fig,'B_complete_gene_dynamics')
 # Every original programme and every method; categorical classification is not accuracy.
 md=read(O/'FAIR_METHOD_COMPARISON.csv');classes=['flat','early_activation','intermediate_activation','late_activation','monotonic_increase','monotonic_decrease','transient_repression','other_nonmonotonic'];cm=ListedColormap(['#ddd','#EAB676','#B86F3D','#C44536','#297780','#658EBC','#8B70A5','#99986A'])
 fig,axs=plt.subplots(1,2,figsize=(13,11),layout='constrained')
 for ax,c in zip(axs,COHORTS):
  t=md[md.cohort.eq(c)&md.feature_type.eq('original_programme')];pivot=t.pivot(index='feature',columns='method',values='classification').sort_index();arr=pivot.map(classes.index).to_numpy();ax.imshow(arr,aspect='auto',cmap=cm,vmin=-.5,vmax=7.5);ax.set_yticks(range(len(pivot)),[x.split('::')[-1] for x in pivot.index],fontsize=8);ax.set_xticks(range(len(pivot.columns)),pivot.columns,rotation=35,ha='right',fontsize=9);ax.set_title(c[:2]+' | common 1,201 states\nExploratory: different fitting rosters')
 from matplotlib.patches import Patch
 fig.legend(handles=[Patch(color=cm(i),label=v.replace('_',' ')) for i,v in enumerate(classes)],loc='outside lower center',ncol=4,fontsize=9);export(fig,'C_all_programmes_four_methods')
 # Geometry contains only actual frozen edges; colour is fixed structural partition.
 assign=read(O/'structural_branch_state_assignments.csv');fig,axs=plt.subplots(1,2,figsize=(12,6),layout='constrained')
 for ax,c in zip(axs,COHORTS):
  n=read(P[c]).set_index('node_id');e=read(P[c].with_name('FULL_STATE_EDGES.csv'));a=assign[assign.cohort.eq(c)].set_index('state_id').loc[n.index];xy=n[['spatial_x','spatial_y']];lines=np.stack([xy.loc[e.source].to_numpy(),xy.loc[e.target].to_numpy()],axis=1);ax.add_collection(LineCollection(lines,colors='#ccc',lw=.2,rasterized=True));ok=~a.is_shared_trunk.to_numpy();codes=pd.Categorical(a.loc[ok,'structural_branch']).codes;ax.scatter(xy.iloc[~ok,0],xy.iloc[~ok,1],color='#c9c9c9',s=2,rasterized=True,label='Trunk/residual');ax.scatter(xy.iloc[ok,0],xy.iloc[ok,1],c=codes,cmap='turbo',s=4,rasterized=True);ax.set_aspect('equal');ax.invert_yaxis();ax.set_xlabel('x (μm)');ax.set_ylabel('y (μm)');ax.set_title(c[:2]+' | frozen structural branches\nTrunk/residual counted once');ax.legend(fontsize=8,loc='lower left')
 export(fig,'D_disjoint_structural_branches')
 # Programme branch effects in readable pages, every branch and all43 programmes.
 bd=read(O/'structural_branch_feature_dynamics.csv');bd=bd[bd.feature_type.eq('original_programme')]
 for c in COHORTS:
  v=bd[bd.cohort.eq(c)].pivot(index='structural_branch',columns='feature',values='endpoint_effect').sort_index();limit=max(np.quantile(np.abs(v),.98),.1)
  for page,start in enumerate(range(0,len(v),24)):
   z=v.iloc[start:start+24];fig,ax=plt.subplots(figsize=(14,7),layout='constrained');im=ax.imshow(z.to_numpy(),aspect='auto',cmap='RdBu_r',vmin=-limit,vmax=limit);ax.set_xticks(range(len(z.columns)),[g.split('::')[-1] for g in z.columns],rotation=70,ha='right',fontsize=8);ax.set_yticks(range(len(z)),[g.replace(c+'_','') for g in z.index],fontsize=9);ax.set_title(c[:2]+' | every structural branch, original43 programmes\nWithin-branch S3−S0; internal descriptive effects');fig.colorbar(im,ax=ax,label='Endpoint score difference',shrink=.6);export(fig,f'E_{c[:2]}_branch_programmes_page{page+1}')
 en=read(O/'NEW_INTERMEDIATE_COMPETITIVE_ENRICHMENT.csv');primary=en[en.scale_um.eq(500)&en.contrast.eq('intermediate_minus_endpoints')&en.family.eq('Primary_43')&en.sign.eq('activation')]
 fig,axs=plt.subplots(1,2,figsize=(13,10),layout='constrained')
 for ax,c in zip(axs,COHORTS):
  t=primary[primary.cohort.eq(c)].sort_values('term');yy=np.arange(len(t));ax.axvline(0,color='#aaa',lw=.8);ax.scatter(t.competitive_effect,yy,c=np.where(t.significant,COL[c],'#bbb'),s=25);ax.set_yticks(yy,[x.split('::')[-1] for x in t.term],fontsize=8);ax.set_title(c[:2]+' | all original43 programmes');ax.set_xlabel('Intermediate − endpoints competitive block contrast')
 export(fig,'F_new_intermediate_competitive_tests')
 fig,ax=plt.subplots(figsize=(9,5),layout='constrained');targets=[('R0-b0','MMP1'),('R0-b0','MMP2'),('R2-b0','SQLE'),('R2-b0','SCD')];ax.axvline(0,color='#777',lw=.8)
 for i,(c,g) in enumerate(targets):
  effect=d[d.cohort.eq(c)&d.view.eq('Nuclear')&d.feature.eq(g)].iloc[0].intermediate_peak_effect
  for j,scale in enumerate(SCALES):
   r=s[s.cohort.eq(c)&s.view.eq('Nuclear')&s.feature.eq(g)&s.scale_um.eq(scale)].iloc[0];yy=i+(j-1)*.18;color=['#88A9C3','#326A91','#203B52'][j];ax.plot([r.intermediate_low,r.intermediate_high],[yy,yy],color=color,lw=2);ax.plot(effect,yy,'o',color=color,label=str(scale)+' μm' if i==0 else None)
 ax.set_yticks(range(4),[c[:2]+' '+g for c,g in targets]);ax.invert_yaxis();ax.set_xlabel('Interior maximum − endpoint maximum (normalized expression)');ax.set_title('Fixed intermediate effect, all three spatial-block scales\n95% descriptive block-resampling intervals; one tissue section');ax.legend();export(fig,'H_intermediate_effect_spatial_intervals')
 # External panels added only after real data scoring succeeds.
 p=O/'external_CAF_patient_metrics.csv'
 if p.exists():
  t=pd.read_csv(p);t=t[t.programme.eq('fixed_ECM_four')];fig,ax=plt.subplots(figsize=(9,4.5),layout='constrained');ax.axhline(.5,color='#aaa',ls='--');ax.scatter(np.arange(len(t)),t.AUROC,color='#327F98');ax.set_xticks(range(len(t)),t.patient,rotation=60,ha='right',fontsize=8);ax.set_ylim(0,1);ax.set_ylabel('Held-out patient AUROC');ax.set_title('Author CAF state recognition; fixed four-gene ECM score\n18/26 patients evaluable; missing points fail ≥20 cells/class');ax.set_xlabel('Unordered myCAF vs MSC/iCAF labels; not lineage accuracy');export(fig,'G_external_CAF_patient_recognition')
 p=O/'external_R2_gene_pair_coexpression.csv'
 if p.exists():
  t=pd.read_csv(p);fig,ax=plt.subplots(figsize=(9,4.5),layout='constrained');ax.axvline(0,color='#aaa',lw=.8)
  for i,r in enumerate(t.itertuples()):
   ax.plot([r.patient_boot_low,r.patient_boot_high],[i-.08,i-.08],color='#BA654B',lw=2);ax.plot(r.external_patient_spearman,i-.08,'o',color='#BA654B',label='External: 20 patient means + patient interval' if i==0 else None);ax.plot(r.morph_state_spearman,i+.08,'s',color='#327F98',label='MORPH: 8,298 frozen states (descriptive)' if i==0 else None)
  ax.set_yticks(range(len(t)),t.gene1+' / '+t.gene2);ax.invert_yaxis();ax.set_xlim(-.6,1);ax.set_xlabel('Spearman correlation');ax.set_title('R2 fixed four-gene coexpression\nDifferent observation units; exploratory, no trajectory accuracy');ax.legend(fontsize=8,loc='lower right');export(fig,'I_R2_external_gene_pair_patterns')
 p=O/'external_R2_programme_state_summary.csv'
 if p.exists():
  t=pd.read_csv(p);programs=['fixed_lipid_four','fixed_lipid_three','Hallmark_2020::Cholesterol Homeostasis'];fig,axs=plt.subplots(1,3,figsize=(13,4.5),layout='constrained')
  for ax,prog in zip(axs,programs):
   sub=t[t.programme.eq(prog)].sort_values('author_state');yy=np.arange(len(sub));ax.axvline(0,color='#bbb',lw=.8)
   for i,r in enumerate(sub.itertuples()):ax.plot([r.patient_boot_low,r.patient_boot_high],[i,i],color='#BA654B',lw=2);ax.plot(r.equal_patient_mean,i,'o',color='#BA654B')
   ax.set_yticks(yy,[x.replace('Cancer ','')+' (n='+str(n)+')' for x,n in zip(sub.author_state,sub.n_patients)]);ax.invert_yaxis();ax.set_xlabel('Mean programme score; patient interval');ax.set_title(prog.split('::')[-1].replace('fixed_','').replace('_',' ')+'\nUnordered author cancer states',fontsize=10)
  export(fig,'J_R2_external_programme_states')
 print('Figures',len(list(F.glob('*.pdf'))),'PDFs + SVG/PNG',flush=True)
if __name__=='__main__':main()
