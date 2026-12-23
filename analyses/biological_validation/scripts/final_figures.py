from pathlib import Path
import os,sys,shutil
O=Path(__file__).resolve().parents[1];R=O.parents[1];A=R/'outputs/biological_consistency_comprehensive_audit_20261125';T=R/'outputs/biological_validation_targeted_followup_20261126';B=R/'outputs/biological_reference_validation_20261121'
# PORTABLE_FALLBACK
if not A.exists():A=O/'final_statistics/audit'
if not T.exists():T=O/'final_statistics/followup'
if not B.exists():B=O/'reproducibility/project_dependencies/base'
os.environ['MPLCONFIGDIR']=str(O/'reproducibility/mpl_cache')
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.collections import LineCollection
from matplotlib.backends.backend_pdf import PdfPages
from PIL import Image
if Path('C:/Windows/Fonts/arial.ttf').exists():font_manager.fontManager.addfont('C:/Windows/Fonts/arial.ttf')
plt.rcParams.update({'font.family':'Arial','font.size':8,'axes.titlesize':9,'axes.labelsize':8,'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8,'pdf.fonttype':42,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False})
COL={'R0-b0':'#C53D56','R1-b0':'#387FB5','R2-b0':'#27916D'};PANELS={'R0-b0':['PCOLCE','FBLN1','MMP2','MMP1'],'R1-b0':['MZB1','PRDM1','TNFRSF17','DERL3','SLAMF7','TENT5C'],'R2-b0':['FASN','SCD','SQLE','SEC24A']};sources=[]
def data(df,name):df.to_csv(O/'figure_source_data'/name,index=False)
def save(fig,name,main=False):
 folder=O/('main_figures' if main else 'supplementary_figures');folder.mkdir(exist_ok=True)
 for ext in ['pdf','svg','png']:fig.savefig(folder/(name+'.'+ext),dpi=300,facecolor='white')
 if main:
  import tifffile
  with Image.open(folder/(name+'.png')) as im:rgb=np.asarray(im.convert('RGB'))
  tifffile.imwrite(folder/(name+'.tif'),rgb,photometric='rgb',compression='deflate',resolution=(300,300),resolutionunit='INCH',metadata=None)
 plt.close(fig)
def label(ax,panel,title):ax.set_title(panel+'  '+title,loc='left',fontweight='bold',pad=7)
def main_A():
 fig,axs=plt.subplots(3,2,figsize=(7.5,8.6),layout='constrained');q=pd.read_csv(A/'03_internal_quartile_expression.csv');inv=pd.read_csv(A/'01_trajectory_inventory.csv');cov=pd.read_csv(A/'technical_covariate_sensitivity.csv')
 ax=axs[0,0]
 for c in PANELS:
  npth=R/inv.set_index('cohort').loc[c,'source'];npth=npth if npth.exists() else O/f'reproducibility/controlled_inputs/{c}/frozen_nodes.csv';n=pd.read_csv(npth);xy=n[['spatial_x','spatial_y']].to_numpy();ep=Path(R/inv.set_index('cohort').loc[c,'source']).with_name('FULL_STATE_EDGES.csv');ep=ep if ep.exists() else O/f'reproducibility/controlled_inputs/{c}/frozen_edges.csv';e=pd.read_csv(ep);nix=n.set_index('node_id');lines=np.stack([nix.loc[e.source,['spatial_x','spatial_y']].to_numpy(),nix.loc[e.target,['spatial_x','spatial_y']].to_numpy()],axis=1);ax.add_collection(LineCollection(lines,colors=COL[c],lw=.12,alpha=.2,rasterized=True));tau=n.pseudotime.rank(pct=True).to_numpy();cmap=matplotlib.colors.LinearSegmentedColormap.from_list(c,['#f2f2f2',COL[c]]);ax.scatter(xy[:,0],xy[:,1],c=tau,cmap=cmap,s=.6,rasterized=True);roots=n[n.is_source_state];ax.scatter(roots.spatial_x,roots.spatial_y,marker='*',s=35,color=COL[c],edgecolor='black',lw=.4,label=c[:2]+f' (n={len(n):,})')
 ax.set_aspect('equal');ax.invert_yaxis();ax.set_xlabel('x (μm)');ax.set_ylabel('y (μm)');ax.legend(loc='upper left',fontsize=8);label(ax,'A','Frozen spatial trajectories')
 rows=[];names=[]
 for c,gs in PANELS.items():
  for g in gs:
   s=q[q.cohort.eq(c)&q.view.eq('Nuclear')&q.gene.eq(g)].sort_values('stage');v=s['mean'].to_numpy();rows.append((v-v.mean())/max(v.std(),1e-12));names.append(c[:2]+' '+g)
 ax=axs[0,1];im=ax.imshow(rows,aspect='auto',cmap='RdBu_r',vmin=-2,vmax=2);ax.set_yticks(range(14),names);ax.set_xticks(range(4),['S0','S1','S2','S3']);label(ax,'B','Fixed marker expression');fig.colorbar(im,ax=ax,shrink=.65,label='Within-gene z');data(pd.DataFrame(rows,index=names,columns=['S0','S1','S2','S3']).reset_index(),'MainA_B_marker_heatmap.csv')
 ax=axs[1,0]
 for i,r in enumerate(cov.itertuples()):
  ax.plot([r.rho_unadjusted,r.rho_partial_frozen_order],[i,i],color=COL[r.cohort],lw=2);ax.scatter(r.rho_unadjusted,i,marker='o',color=COL[r.cohort],label='Unadjusted' if i==0 else None);ax.scatter(r.rho_partial_frozen_order,i,marker='s',facecolor='white',edgecolor=COL[r.cohort],label='Adjusted' if i==0 else None);ax.text(max(r.rho_unadjusted,r.rho_partial_frozen_order)+.012,i,f'{r.rho_unadjusted:.3f}/{r.rho_partial_frozen_order:.3f}',fontsize=8,va='center')
 ax.set_yticks(range(3),['R0','R1','R2']);ax.set_xlim(0,.65);ax.set_ylim(-.6,2.6);ax.set_xlabel('Programme–pseudotime Spearman ρ');ax.legend(loc='lower left',fontsize=8);label(ax,'C','Internal programme association');data(cov,'MainA_C_associations.csv')
 # All principal references, including pathology-label and true pseudotime contrasts.
 old=pd.read_csv(A/'08_three_trajectory_summary.csv');alias=pd.read_csv(A/'GSE194123_alias_corrected_summary.csv');path=pd.read_csv(B/'malignant_followup/dataset_programme_summary.csv');supp=pd.read_csv(A/'R2_supplemental_frozen_quartile_summary.csv');caf=pd.read_csv(T/'NEW_EXTERNAL_REFERENCE_RESULTS.csv');external=[]
 for day in [1,20]:
  row=old[old.cohort.eq('R0-b0')&old.analysis.eq(f'TGFb_minus_control_D{day}')].iloc[0];external.append(dict(cohort='R0-b0',label='R0 WI38 D'+str(day),k=row.n_concordant,n=row.n_evaluable,tau_fraction=np.nan,design='stimulus'))
 row=caf[caf.analysis.eq('unordered_myCAF_vs_MSC_iCAF_vs_frozen_endpoint')].iloc[0];external.append(dict(cohort='R0-b0',label='R0 breast CAF',k=row.n_concordant,n=row.n_genes,tau_fraction=np.nan,design='unordered functional state'))
 for ref in ['GSE219011','GSE194123']:
  row=(old[old.cohort.eq('R1-b0')&old.reference_id.eq(ref)].iloc[0] if ref=='GSE219011' else alias[alias.panel.eq('Secretory')].iloc[0]);external.append(dict(cohort='R1-b0',label='R1 '+ref[3:],k=row.n_concordant,n=row.n_evaluable,tau_fraction=np.nan,design='paired in-vitro endpoints'))
 for ref in ['GSE66301','GSE41227','GSE59246','GSE3893']:
  row=path[path.accession.eq(ref)&path.analysis.eq('overall')&path.programme.eq('Lipid_4')].iloc[0];sr=supp[supp.reference_id.eq(ref)&supp.analysis.eq('overall')&supp.programme.eq('Lipid_4')].iloc[0];external.append(dict(cohort='R2-b0',label='R2 '+ref[3:],k=row.k,n=row.n,tau_fraction=sr.n_concordant/sr.n_evaluable,design='clinical-label vs separate τ-endpoint'))
 ax=axs[1,1]
 for i,r in enumerate(external):
  value=r['k']/r['n'];ax.scatter(value,i,color=COL[r['cohort']],s=19);ax.text(value+.025,i,f"{int(r['k'])}/{int(r['n'])}",va='center',fontsize=8)
  if np.isfinite(r['tau_fraction']):ax.scatter(r['tau_fraction'],i+.15,marker='x',color='black',s=19)
 ax.set_yticks(range(len(external)),[r['label'] for r in external]);ax.invert_yaxis();ax.set_xlim(-.04,1.2);ax.set_xticks([0,.5,1]);ax.set_xlabel('Direction fraction (×: R2 τ endpoint)');label(ax,'D','All reference contexts');data(pd.DataFrame(external),'MainA_D_external_concordance.csv')
 ax=axs[2,0];fx=pd.read_csv(A/'05_gene_level_direction_concordance.csv');g=PANELS['R1-b0'];m=fx[fx.cohort.eq('R1-b0')&fx.reference_id.eq('GSE219011')].set_index('gene');a=pd.read_csv(A/'GSE194123_alias_corrected_gene_effects.csv');a=a[a.panel.eq('Secretory')].set_index('gene_symbol');matrix=np.column_stack([m.loc[g,'morph_standardized_effect'],m.loc[g,'reference_effect'],a.loc[g,'reference_effect']]);im=ax.imshow(matrix,aspect='auto',cmap='RdBu_r',vmin=-3,vmax=3);ax.set_yticks(range(6),g);ax.set_xticks(range(3),['MORPH','219011','194123'],rotation=25,ha='right')
 for i in range(6):
  for j in range(3):ax.text(j,i,f'{matrix[i,j]:.2f}',ha='center',va='center',fontsize=8,color='black')
 label(ax,'E','R1 gene effects (source-scaled)');data(pd.DataFrame(matrix,index=g,columns=['MORPH','GSE219011','GSE194123']).reset_index(),'MainA_E_R1_effects.csv')
 ax=axs[2,1];st=pd.read_csv(A/'07_gse242330_programme_scores.csv')
 for rep,s in st.groupby('replicate'):s=s.sort_values('stage_index');ax.plot(s.stage_index,s.programme_score,'o-',color=['#387FB5','#A4C8E0'][int(rep)-1],label='Profile '+str(rep),ms=4)
 ax.set_xticks(range(4),['MBC','prePB','PB','PC']);ax.set_ylabel('Mean six ln(1 + pseudobulk CPM)');ax.set_xlabel('Author FACS-defined state');ax.legend(fontsize=8);ax.text(.02,.97,'n=4 states/profile; exact p=0.0833',transform=ax.transAxes,va='top',fontsize=8);label(ax,'F','Secretory programme by stage');data(st,'MainA_F_eight_stage_scores.csv');save(fig,'Main_Figure_A',True)
def main_B():
 fig,axs=plt.subplots(3,2,figsize=(7.5,8.6),layout='constrained');ass=pd.read_csv(T/'structural_branch_state_assignments.csv');inv=pd.read_csv(A/'01_trajectory_inventory.csv');ax=axs[0,0]
 for c in ['R0-b0','R2-b0']:
  npth=R/inv.set_index('cohort').loc[c,'source'];npth=npth if npth.exists() else O/f'reproducibility/controlled_inputs/{c}/frozen_nodes.csv';n=pd.read_csv(npth).set_index('node_id');a=ass[ass.cohort.eq(c)].set_index('state_id').loc[n.index];ok=~a.is_shared_trunk;ax.scatter(n.loc[~ok,'spatial_x'],n.loc[~ok,'spatial_y'],s=.5,c='#bbb',rasterized=True);ax.scatter(n.loc[ok,'spatial_x'],n.loc[ok,'spatial_y'],s=.6,c=COL[c],rasterized=True,label=c[:2])
 ax.invert_yaxis();ax.set_aspect('equal');ax.set_xlabel('x (μm)');ax.set_ylabel('y (μm)');ax.legend(markerscale=4);label(ax,'A','Disjoint structural subtrees')
 bd=pd.read_csv(T/'structural_branch_feature_dynamics.csv');gs=['Epithelial Mesenchymal Transition','Cholesterol Homeostasis','Adipogenesis','p53 Pathway','STRESS_RESPONSE','Protein Secretion'];names=[next(p for p in bd.feature.unique() if p.endswith(g)) for g in gs];rows=bd[bd.feature.isin(names)].pivot(index='structural_branch',columns='feature',values='endpoint_effect').sort_index().reindex(columns=names);ax=axs[0,1];im=ax.imshow(rows,aspect='auto',cmap='RdBu_r',vmin=-.5,vmax=.5);ax.set_yticks([11.5,59.5],['R0: 24 branches','R2: 72 branches']);ax.axhline(23.5,color='black',lw=.8);ax.set_xticks(range(6),['EMT','Chol.','Adipo.','p53','Stress','Secr.'],rotation=45,ha='right');label(ax,'B','Within-branch endpoint effects');fig.colorbar(im,ax=ax,shrink=.6,label='S3−S0 score');data(rows.reset_index(),'MainB_B_branch_programmes.csv')
 counts=pd.read_csv(T/'structural_branch_function_summary.csv');ax=axs[1,0]
 for j,key in enumerate(['n_structural_branches','n_testable_at_500','n_with_programme_difference']):
  x=np.arange(2)+(j-1)*.23;vals=counts[key];bars=ax.bar(x,vals,width=.21,color=['#bfc3c7','#74808b','#354b5e'][j],label=['All','Testable','Functional q≤.05'][j]);ax.bar_label(bars,fontsize=8,padding=2)
 ax.set_xticks(range(2),['R0: 9/21 testable','R2: 18/56 testable']);ax.set_ylabel('Number of structural branches');ax.set_ylim(0,90);ax.legend(fontsize=8,loc='upper left');label(ax,'C','Denominators of functional tests');data(counts,'MainB_C_branch_counts.csv')
 curves=pd.read_csv(T/'continuous_pseudotime_dynamics.csv');dyn=pd.read_csv(T/'INTERMEDIATE_STATE_DYNAMICS.csv');bs=pd.read_csv(T/'spatial_block_dynamics_stability.csv');keys=[('R0-b0','MMP1'),('R0-b0','MMP2'),('R2-b0','SQLE'),('R2-b0','SCD')];ax=axs[1,1];styles=['-','--','-','--']
 for j,(c,g) in enumerate(keys):
  s=curves[curves.cohort.eq(c)&curves.feature.eq(g)&curves.view.eq('Nuclear')].sort_values('bin');v=s['mean'].to_numpy();ax.plot(s.tau_rank_center,(v-v.mean())/max(v.std(),1e-12),styles[j],color=COL[c],label=c[:2]+' '+g,lw=1)
 ax.set_xlabel('Frozen pseudotime rank');ax.set_ylabel('Within-gene standardized curve');ax.legend(fontsize=8);label(ax,'D','Complete intermediate dynamics')
 ax=axs[2,0];ax.axvline(0,color='#aaa',lw=.8);out=[]
 for i,(c,g) in enumerate(keys):
  r=bs[bs.cohort.eq(c)&bs.feature.eq(g)&bs.view.eq('Nuclear')&bs.scale_um.eq(500)].iloc[0];d=dyn[dyn.cohort.eq(c)&dyn.feature.eq(g)&dyn.view.eq('Nuclear')].iloc[0];ax.plot([r.intermediate_low,r.intermediate_high],[i,i],color=COL[c],lw=2);ax.scatter(d.intermediate_peak_effect,i,color=COL[c],s=18);out.append({**r.to_dict(),'point':d.intermediate_peak_effect})
 ax.set_yticks(range(4),[c[:2]+' '+g for c,g in keys]);ax.invert_yaxis();ax.set_xlabel('Interior maximum − endpoint maximum');label(ax,'E','Spatial-block peak uncertainty');data(pd.DataFrame(out),'MainB_E_intermediate_intervals.csv')
 enrich=pd.read_csv(O/'figure_source_data/R2_INTERMEDIATE_PROGRAMME_EFFECTS.csv');blocks=pd.read_csv(T/'new_enrichment_primary43_block_values.csv');ax=axs[2,1]
 from scipy.stats import t as student
 out=[]
 for i,r in enumerate(enrich.itertuples()):
  vals=blocks[blocks.cohort.eq('R2-b0')&blocks.scale_um.eq(500)&blocks.contrast.eq('intermediate_minus_endpoints')&blocks.programme.eq(r.term)].competitive_value.to_numpy();mean=vals.mean();err=student.ppf(.975,len(vals)-1)*vals.std(ddof=1)/np.sqrt(len(vals));ax.plot([mean-err,mean+err],[i,i],color=COL['R2-b0'],lw=2);ax.scatter(mean,i,color=COL['R2-b0']);ax.text(.99,i+.18,f'n={r.n_measured_genes} genes; q={r.q_global:.4f}',transform=ax.get_yaxis_transform(),ha='right',va='bottom',fontsize=8);out.append({**r._asdict(),'block_CI_low':mean-err,'block_CI_high':mean+err})
 ax.set_yticks(range(len(enrich)),[x.split('::')[-1] for x in enrich.term]);ax.set_ylim(-.7,1.7);ax.set_xlabel('Competitive block contrast');ax.axvline(0,color='#aaa',lw=.8);label(ax,'F','Measured intermediate programmes');data(pd.DataFrame(out),'MainB_F_competitive_effects.csv');save(fig,'Main_Figure_B',True)
def supplemental():
 folder=O/'supplementary_figures/retained';folder.mkdir(parents=True,exist_ok=True);index=[]
 for tag,parent in [('audit',A),('followup',T)]:
  for p in (parent/'figures').rglob('*'):
   if p.is_file() and p.suffix in ['.pdf','.svg','.png']:
    name=tag+'_'+p.name;shutil.copy2(p,folder/name);index.append(dict(file='supplementary_figures/retained/'+name,source=str(p.relative_to(R)),scope='retained original supplementary candidate;not new independent experiment'))
 # All313 genes, readable names, fixed assay order in multipage PDF and per-page SVG/PNG.
 d=pd.read_csv(A/'03_internal_quartile_expression.csv');gene_order=list(np.load(B/'data/state_expression_Nuclear.npz',allow_pickle=True)['genes'])
 for c in PANELS:
  t=d[d.cohort.eq(c)&d.view.eq('Nuclear')].pivot(index='gene',columns='stage',values='mean').loc[gene_order];data(t.reset_index(),'Supp_all_genes_'+c+'.csv')
  with PdfPages(O/'supplementary_figures'/('All313Genes_'+c[:2]+'.pdf')) as pdf:
   for page,start in enumerate(range(0,313,32)):
    s=t.iloc[start:start+32];v=s.to_numpy();v=(v-v.mean(1,keepdims=True))/np.maximum(v.std(1,keepdims=True),1e-12);fig,ax=plt.subplots(figsize=(5.2,8),layout='constrained');im=ax.imshow(v,aspect='auto',cmap='RdBu_r',vmin=-2,vmax=2);ax.set_yticks(range(len(s)),s.index);ax.set_xticks(range(4),s.columns);ax.set_title(c[:2]+' | all assay genes, page '+str(page+1));fig.colorbar(im,ax=ax,label='Within-gene four-mean z');pdf.savefig(fig)
    for ext in ['svg','png']:fig.savefig(O/'supplementary_figures'/f'All313Genes_{c[:2]}_page{page+1}.{ext}',dpi=300)
    plt.close(fig)
 # Six controlled full/held14 panels: all labels and negative paired differences, no winner selection.
 p=O/'final_statistics/controlled_panel_associations.csv'
 if p.exists():
  a=pd.read_csv(p);f=O/'final_statistics/controlled_paired_panel_differences.csv';delta=pd.read_csv(f);data(a,'Supp_controlled_panel_associations.csv');data(delta,'Supp_controlled_paired_differences.csv');fig,axs=plt.subplots(2,3,figsize=(7.5,6.5),layout='constrained')
  for row,cond in enumerate(['full_features','held14']):
   for col,c in enumerate(PANELS):
    ax=axs[row,col];s=a[a.cohort.eq(c)&a.condition.eq(cond)&a.scale_um.eq(500)];
    for i,r in enumerate(s.itertuples()):ax.plot([r.partial_low,r.partial_high],[i,i],color=COL[c],lw=2);ax.scatter(r.partial_rho,i,color=COL[c],s=18)
    ax.set_yticks(range(len(s)),s.method,fontsize=8);ax.set_xlim(-.15,1);ax.axvline(0,color='#aaa',lw=.8);ax.set_title(c[:2]+' '+cond+'\nn='+str(int(s.n_states.iloc[0])));ax.set_xlabel('Panel partial Spearman ρ')
  save(fig,'Controlled_same_input_panel_associations')
  fig,axs=plt.subplots(1,3,figsize=(7.5,4),layout='constrained')
  for ax,c in zip(axs,PANELS):
   s=delta[delta.cohort.eq(c)&delta.condition.eq('held14')&delta.scale_um.eq(500)];
   for i,r in enumerate(s.itertuples()):ax.plot([r.partial_low,r.partial_high],[i,i],color=COL[c],lw=2);ax.scatter(r.delta_partial,i,color=COL[c],s=18)
   ax.set_yticks(range(len(s)),s.competitor,fontsize=8);ax.axvline(0,color='#aaa',lw=.8);ax.set_xlabel('MORPH − comparator partial ρ');ax.set_title(c[:2]+' actual held14 refit')
  save(fig,'Controlled_held14_paired_differences')
 pd.DataFrame(index).to_csv(O/'figure_source_data/SUPPLEMENTARY_RETAINED_FIGURE_INDEX.csv',index=False)
def main():
 main_A();main_B();supplemental();print('Final main figures and complete supplementary sources generated',flush=True)
if __name__=='__main__':main()
