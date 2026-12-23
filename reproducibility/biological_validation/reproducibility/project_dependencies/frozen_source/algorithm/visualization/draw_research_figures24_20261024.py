"""Evidence-led Figures2/4 from the single current result registry."""
from draw_research_freeze_20261024 import *
from sklearn.decomposition import PCA
from matplotlib.colors import Normalize

def plate(number,assets,rows,foot):
 fig=plt.figure(figsize=(8.2,11.3));elements=[]
 for letter,heading,y,items in rows:
  fig.text(.025,y,f'{letter}  {heading}',fontsize=12,weight='bold',color=INK,va='top')
  elements.append({'kind':'text','name':letter,'text':f'{letter}  {heading}','x':40,'y':(1-y)*2210,'w':1520,'h':50,'size':26,'bold':True})
  for key,title,rect in items:
   ax=fig.add_axes(rect);ax.imshow(plt.imread(assets[key]));ax.axis('off')
   fig.text(rect[0]+.003,rect[1]+rect[3]+.009,title,fontsize=7.6,weight='bold',color=INK,va='bottom')
   elements.extend([{'kind':'image','name':key,'key':key,'x':rect[0]*1600,'y':(1-rect[1]-rect[3])*2210,'w':rect[2]*1600,'h':rect[3]*2210},
    {'kind':'text','name':key+' title','text':title,'x':(rect[0]+.003)*1600,'y':(1-rect[1]-rect[3]-.027)*2210,'w':rect[2]*1600,'h':42,'size':17,'bold':True}])
 fig.text(.027,.012,foot,fontsize=5.5,color='#657581');save(fig,f'Figure{number}_current');plt.close(fig)
 (OUT/f'_build/figure{number}_manifest.json').write_text(json.dumps({'figure':number,'assets':{k:{'path':v} for k,v in assets.items()},'elements':elements},indent=2))

def figure2(d):
 assets={};aff=pd.read_csv(OUT/'forest/ROOT_AFFINITIES.csv');xy=d['model_umap'];nodes=d['nodes'];audit=pd.read_csv(OUT/'forest/FOREST_AUDIT.csv')
 for j,rid in enumerate(ROOTCOL,1):
  def plot(ax,rid=rid):
   ax.scatter(d['umap'][::3,0],d['umap'][::3,1],s=.3,c='#E2E6E9',lw=0,rasterized=True)
   n=nodes.loc[nodes.root_id.eq(rid)];ids=n.node_id.to_numpy(int)
   ax.scatter(xy[ids,0],xy[ids,1],s=.55,c=ROOTCOL[rid],alpha=.5,lw=0,rasterized=True)
   source=n.loc[n.is_source_cell.astype(str).str.lower().eq('true'),'node_id'].to_numpy(int)
   ax.scatter(xy[source,0],xy[source,1],s=7,facecolor='none',edgecolor=ROOTCOL[rid],lw=.55)
   clean(ax,d['umap'],False)
  assets[f'A{j}']=panel_image(f'Figure2_A{j}',plot)
 probs=aff[[f'R{j}_final_structural_affinity' for j in range(3)]].to_numpy();valid=probs.sum(1)>0
 primary=probs.argmax(1);entropy=-(probs*np.log(np.maximum(probs,1e-15))).sum(1)/np.log(3)
 shared=(probs>=.2).sum(1)>1
 def assignment(ax):
  ax.scatter(xy[~valid,0],xy[~valid,1],s=.3,c='#E1E5E8',lw=0,rasterized=True)
  for j,rid in enumerate(ROOTCOL):
   keep=valid&(primary==j);ax.scatter(xy[keep,0],xy[keep,1],s=.5,c=ROOTCOL[rid],alpha=.6,lw=0,rasterized=True)
  clean(ax,xy,False)
 def support(ax):
  for mask,color in [(~valid,'#E1E5E8'),(valid&~shared,'#8497AA'),(valid&shared,'#9275B3')]:ax.scatter(xy[mask,0],xy[mask,1],s=.5,c=color,lw=0,rasterized=True)
  ax.legend(handles=[Line2D([],[],marker='o',ls='',ms=3,c=c,label=t) for c,t in [('#8497AA','One supported region'),('#9275B3','Shared regional support')]],fontsize=6,loc='upper right');clean(ax,xy,False)
 def ambiguity(ax):
  sc=ax.scatter(xy[valid,0],xy[valid,1],s=.5,c=entropy[valid],cmap='YlOrBr',vmin=0,vmax=1,lw=0,rasterized=True);clean(ax,xy,False);ax.figure.colorbar(sc,ax=ax,fraction=.025,pad=.01,label='Normalized entropy')
 for key,f in [('B1',assignment),('B2',support),('B3',ambiguity)]:assets[key]=panel_image('Figure2_'+key,f)
 def parentchanges(ax):
  a=audit.copy();a['label']=a.root_id+' '+a.identity.str.replace('_',' ');a=a.sort_values(['root_id','identity']);val=a.matched_SPT_replaced_parents/a.n_edges
  ax.barh(np.arange(len(a)),val,color=[ROOTCOL[r] for r in a.root_id],height=.65);ax.set_yticks(range(len(a)),a.label,fontsize=5.7);ax.invert_yaxis();ax.set_xlim(0,1);ax.set_xlabel('Replaced parent edges / retained edges');ax.grid(axis='x',alpha=.15)
 assets['C1']=panel_image('Figure2_C1',parentchanges,size=(6,4.8))
 def confirmation(ax):
  a=pd.read_csv(OUT/'evidence/ordering_confirmation/PAIRED_DATASET_SCORES.csv');order=a.groupby('condition').gain.mean().sort_values().index
  for j,c in enumerate(order):
   v=a.loc[a.condition.eq(c),'gain'].to_numpy();ax.scatter(v,np.repeat(j,len(v)),s=10,c='#91B8C9',alpha=.7);ax.scatter(v.mean(),j,s=22,c=INK,marker='D',zorder=5)
  ax.axvline(0,c='#8293A3',ls='--',lw=.7);ax.set_yticks(range(len(order)),order,fontsize=6);ax.set_xlabel('Paired ordering gain over matched SPT');ax.grid(axis='x',alpha=.15)
 assets['C2']=panel_image('Figure2_C2',confirmation,size=(5,4.8))
 def context(ax):
  q=pd.read_csv(OUT/'evidence/context_validation/ALL_CONTEXT_TESTS.csv');q=q.loc[q.radius_um.eq(60)&~q.low_power_abstention.astype(str).str.lower().eq('true')].copy()
  labels=q.source+' '+q.ligand+' / '+q.receptor;groups=sorted(labels.unique());colors={'R0':ROOTCOL['R0'],'R1':ROOTCOL['R1'],'R2':ROOTCOL['R2']}
  for j,g in enumerate(groups):
   rows=q.loc[labels.eq(g)];ax.scatter(rows.R2_gain,np.repeat(j,len(rows))+np.linspace(-.14,.14,len(rows)),s=13,c=[colors[r] for r in rows.root_id],alpha=.75)
  ax.axvline(0,c='#8B99A5',ls='--',lw=.8);ax.set_yticks(range(len(groups)),groups,fontsize=6);ax.set_xlabel('Spatial held-out predictive gain');ax.set_title('0 accepted context-driven updates',loc='left',fontsize=9,pad=12);ax.grid(axis='x',alpha=.15)
 assets['D1']=panel_image('Figure2_D1',context,size=(7,3.5))
 def localcoverage(ax):
  a=pd.read_csv(OUT/'forest/spatial_realization_soft/LOCAL_REALIZATION_AUDIT.csv');a=a.loc[[any(r.root_id==x and r.identity==y for x,y in CASES) for r in a.itertuples()]].copy()
  labels=a.root_id+' '+a.identity.str.replace('_',' ')
  ax.barh(labels,a.local_fraction*100,color=[ROOTCOL[r] for r in a.root_id],height=.45)
  for j,row in enumerate(a.itertuples()):ax.text(row.local_fraction*100+.035,j,f'{row.locally_reachable_n:,} / {row.global_n:,}',fontsize=7,va='center')
  ax.set_xlim(0,max(a.local_fraction*100)*1.55);ax.set_xlabel('Locally reachable cells (% of global state support)');ax.set_title('Partial local realization, not whole-tissue ancestry',loc='left',fontsize=8,pad=12);ax.grid(axis='x',alpha=.15)
 assets['D2']=panel_image('Figure2_D2',localcoverage,size=(6,3.5))
 rows=[('A','Regional support in the same actual-cell expression space',.982,[(f'A{j+1}',f'({j+1}) {r}: fixed source region',(.025+j*.323,.77,.305,.165)) for j,r in enumerate(ROOTCOL)]),
 ('B','Soft regional assignment and shared support',.737,[(f'B{j+1}',t,(.025+j*.323,.52,.305,.17)) for j,t in enumerate(['(1) Primary region','(2) Shared support','(3) Membership entropy'])]),
 ('C','Multipath ordering changes parent selection without fixed T0 directions',.486,[('C1','(1) All retained root-identity forests',(.025,.255,.475,.186)),('C2','(2) Independent 60-dataset confirmation',(.535,.255,.44,.186))]),
 ('D','Evidence gates for cross-tree context and local tissue routes',.219,[('D1','(1) Measured ligand-receptor candidates',(.025,.035,.54,.142)),('D2','(2) Local realization coverage',(.59,.035,.385,.142))])]
 plate(2,assets,rows,'Source circles are observed cells near fixed regional anchors. Soft membership is structural support, not an ancestry probability. All tested context hypotheses remain uncalled.')

PROGRAMS=['NAIVE_MEMORY_T','CYTOTOXIC_EFFECTOR','CHECKPOINT_EXHAUSTION','PROLIFERATION','TNF-alpha Signaling via NF-kB','LUMINAL_IDENTITY','BASAL_IDENTITY','EPITHELIAL_JUNCTION','NAIVE_B_ASSOCIATED','SECRETORY_B','B_CELL_IDENTITY','STROMAL_REMODELLING','CONTRACTILE_STATE','INFLAMMATORY_MACROPHAGE','C1Q_MRC1_MACROPHAGE']
def figure4(d,classes):
 assets={};tests=pd.read_csv(OUT/'evidence/ALL_PROGRAM_TESTS.csv');tests['short']=tests.program.str.split('::').str[-1]
 tests=tests.loc[tests.method.eq('Multipath')].copy();dec=pd.read_csv(OUT/'evidence/FULL_DATA_PROGRAM_DECILES.csv');dec['short']=dec.program.str.split('::').str[-1]
 audit=pd.read_csv(OUT/'forest/FOREST_AUDIT.csv')
 def identities(ax):
  table=audit.pivot(index='identity',columns='root_id',values='n_nodes').fillna(0);table.to_csv(OUT/'evidence/FIG4_MEMBERSHIP_COUNTS.csv')
  bottom=np.zeros(len(table))
  for rid in ROOTCOL:
   ax.barh(range(len(table)),table[rid],left=bottom,color=ROOTCOL[rid],label=rid,height=.7);bottom+=table[rid]
  ax.set_yticks(range(len(table)),table.index.str.replace('_',' '),fontsize=6);ax.set_xlabel('Root-cell assignments (shared cells can recur)');ax.legend(fontsize=6);ax.grid(axis='x',alpha=.15)
 assets['A1']=panel_image('Figure4_A1',identities,size=(5,3.8))
 def associations(ax):
  groups=[('R0','Stromal'),('R1','B_cell'),('R1','CD8_T'),('R1','Dendritic'),('R2','Malignant_epithelial'),('R2','Macrophage')]
  programs=[p for p in PROGRAMS if p in set(tests.short)];matrix=np.zeros((len(programs),len(groups)));qualified=np.zeros_like(matrix,bool)
  for i,p in enumerate(programs):
   for j,(r,t) in enumerate(groups):
    a=tests.loc[tests.short.eq(p)&tests.root_id.eq(r)&tests.identity.eq(t)]
    if len(a):matrix[i,j]=a.iloc[0].partial_rho;qualified[i,j]=bool(a.iloc[0].qualified)
  image=ax.imshow(matrix,cmap='RdBu_r',vmin=-.7,vmax=.7,aspect='auto')
  for i,j in zip(*np.where(qualified)):ax.text(j,i,'•',ha='center',va='center',fontsize=8,color=INK)
  ax.set_yticks(range(len(programs)),[p.replace('_',' ').title() for p in programs],fontsize=5.6);ax.set_xticks(range(len(groups)),[r+' '+t.replace('_',' ') for r,t in groups],rotation=35,ha='right',fontsize=5.8);ax.tick_params(length=0);ax.figure.colorbar(image,ax=ax,fraction=.035,pad=.02,label='Panel-excluded partial rank correlation')
  pd.DataFrame(matrix,index=programs,columns=[r+' '+t for r,t in groups]).to_csv(OUT/'evidence/FIG4_SELECTED_ASSOCIATIONS.csv')
 assets['A2']=panel_image('Figure4_A2',associations,size=(6.5,4.3))
 # A transparent ordinary PCA of actual program decile profiles, not a
 # purported hyperbolic embedding or an inferred cell genealogy.
 tab=dec.pivot(index=['root_id','identity','decile'],columns='program',values='mean_score').fillna(0)
 zz=StandardScaler().fit_transform(tab);pc=PCA(2,random_state=42).fit_transform(zz)
 projected=tab.index.to_frame(index=False);projected['PC1']=pc[:,0];projected['PC2']=pc[:,1];projected.to_csv(OUT/'data/FIG4_PROGRAM_PROFILE_PCA.csv',index=False)
 def profilemap(ax,mode):
  for rid,identity in CASES:
   keep=(projected.root_id==rid)&(projected.identity==identity);s=projected.loc[keep].sort_values('decile');ax.plot(s.PC1,s.PC2,c=ROOTCOL[rid],lw=1.2,alpha=.7)
   color=ROOTCOL[rid] if mode=='identity' else s.decile
   ax.scatter(s.PC1,s.PC2,c=color,s=20,cmap='viridis' if mode!='identity' else None,vmin=0 if mode!='identity' else None,vmax=9 if mode!='identity' else None,zorder=4)
   ax.annotate(rid+' '+identity.replace('_',' '),(s.PC1.iloc[-1],s.PC2.iloc[-1]),xytext=(4,3),textcoords='offset points',fontsize=6)
  ax.scatter(pc[:,0],pc[:,1],s=5,color='#BCC5CD',alpha=.35,zorder=0);ax.set_xlabel('Program-profile PC1');ax.set_ylabel('Program-profile PC2');ax.grid(alpha=.13)
  if mode!='identity':ax.figure.colorbar(plt.cm.ScalarMappable(norm=Normalize(0,9),cmap='viridis'),ax=ax,fraction=.035,label='Within-forest order decile')
 for j,mode in enumerate(['identity','order'],1):assets[f'B{j}']=panel_image(f'Figure4_B{j}',lambda ax,m=mode:profilemap(ax,m),size=(5.2,3.5))
 examples=[('R0','Stromal',['STROMAL_REMODELLING']),('R1','B_cell',['NAIVE_B_ASSOCIATED','SECRETORY_B']),('R2','Malignant_epithelial',['BASAL_IDENTITY']),('R1','CD8_T',['NAIVE_MEMORY_T'])]
 for j,(rid,identity,programs) in enumerate(examples,1):
  def trend(ax,rid=rid,identity=identity,programs=programs):
   for k,program in enumerate(programs):
    a=dec.loc[dec.root_id.eq(rid)&dec.identity.eq(identity)&dec.short.eq(program)].sort_values('decile')
    ax.plot(a.mean_tau,a.mean_score,marker='o',ms=3,lw=1.2,color=['#477DB2','#8D72B3'][k] if len(programs)>1 else ROOTCOL[rid],label=program.replace('_',' ').title())
   ax.set_xlabel('Within-forest state order');ax.set_ylabel('Mean program score');ax.grid(alpha=.15);ax.legend(fontsize=6,loc='best');ax.set_title(rid+' '+identity.replace('_',' '),loc='left',fontsize=8)
  assets[f'C{j}']=panel_image(f'Figure4_C{j}',trend,size=(5,3.3))
 for j,(rid,identity) in enumerate(CASES,1):assets[f'D{j}']=panel_image(f'Figure4_D{j}',lambda ax,r=rid,t=identity:draw_local(ax,d,classes,r,t),size=(4.6,3.8))
 rows=[('A','Regional identity structure and independently withheld program genes',.982,[('A1','(1) All 20 root-identity forests',(.025,.775,.39,.165)),('A2','(2) Selected interpretable program panels',(.455,.765,.52,.175))]),
 ('B','Ordered program profiles in a common biological state space',.728,[('B1','(1) Identity-specific trajectories of decile profiles',(.025,.525,.46,.16)),('B2','(2) The same profiles colored by state order',(.515,.525,.46,.16))]),
 ('C','Identity-concordant biological gradients',.484,[(f'C{j+1}',f'({j+1}) '+title,(.025+(j%2)*.49,.305-(j//2)*.135,.46,.100)) for j,title in enumerate(['Stromal remodelling','B-cell secretory state','Epithelial basal-associated state','CD8 T-cell memory-associated state'])]),
 ('D','Local tissue context of the illustrated state gradients',.148,[(f'D{j+1}',f'({j+1}) '+rid+' '+identity.replace('_',' '),(.025+j*.323,.027,.305,.077)) for j,(rid,identity) in enumerate(CASES)])]
 plate(4,assets,rows,'Dots in A2: effect / spatial-block multiplicity gates passed. B uses ordinary PCA of decile profiles. C shows unsmoothed descriptive means; local routes in D have partial coverage.')

if __name__=='__main__':
 setup();d=load();classes=marker_classes(d);figure2(d);figure4(d,classes);print('Figures2/4 generated',flush=True)
