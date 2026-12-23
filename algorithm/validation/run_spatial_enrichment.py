"""Reproduce measured-panel enrichment from the fixed spatial forests."""
import argparse
import re
import shutil
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import dijkstra
from scipy.stats import hypergeom, rankdata, ttest_1samp
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data/breast'
REFERENCE = ROOT / 'results/breast_morph'

GROUPS=[('R0','Stromal'),('R1','B_cell'),('R1','CD8_T'),('R1','Macrophage'),('R2','Malignant_epithelial'),('R2','Stromal')]
NAMES=['R0-b0','R1-b0','R1-b1','R1-b2','R2-b0','R2-b1']
COL=['#C53D56','#387FB5','#71A5C9','#A4C8E0','#27916D','#88BFA0']
IDENT=['Stromal','B cells','CD8 T','Myeloid','Tumour','Stromal']
MODCOL={'Immune identity':'#4B78A8','Cell cycle':'#C7535A','Immune signalling':'#8C5E9F','Stress / damage':'#A36C3D','Metabolic':'#4F8C78','Growth / secretion':'#8A7A38','Tissue remodelling':'#A35C83','Other':'#B8BEC5'}
DISPLAY_MODULES={'Stromal':{'Stress / damage','Metabolic','Growth / secretion','Tissue remodelling'},'B_cell':{'Immune identity','Immune signalling','Cell cycle','Stress / damage','Metabolic','Growth / secretion'},'CD8_T':{'Immune identity','Immune signalling','Cell cycle','Stress / damage','Metabolic','Growth / secretion'},'Macrophage':{'Immune identity','Immune signalling','Stress / damage','Metabolic','Growth / secretion'},'Malignant_epithelial':{'Cell cycle','Stress / damage','Metabolic','Growth / secretion','Tissue remodelling'}}

def bh(p):
 p=np.asarray(p,float);order=np.argsort(p);q=np.empty(len(p));q[order]=np.minimum.accumulate((p[order]*len(p)/np.arange(1,len(p)+1))[::-1])[::-1];return np.minimum(q,1)
def module(s):
 s=s.lower()
 for terms,m in [(['cell cycle','g2-m','e2f','mitotic','proliferation','spindle','dna replication'],'Cell cycle'),(['interferon','inflamm','il-6','il-2','tnf','complement','allograft','cytokine'],'Immune signalling'),(['t_cell','b_cell','nk_like','myeloid','dendritic','treg','cytotoxic','naive_memory','lymph','antigen','t cell','b cell'],'Immune identity'),(['hypoxia','uv response','p53','apoptosis','stress','dna damage'],'Stress / damage'),(['glycolysis','oxidative','cholesterol','adipogenesis','xenobiotic','heme','metabol','lipid'],'Metabolic'),(['mtorc1','kras','androgen','estrogen','secretion','secretory','transport','vesicle'],'Growth / secretion'),(['junction','mesenchymal','myogenesis','coagulation','angiogenesis','matrix','collagen','adhesion','remodel'],'Tissue remodelling')]:
  if any(t in s for t in terms):return m
 return 'Other'

def analyse(d):
 catalog=pd.read_csv(REFERENCE/'programme_holdout/EVERY_ORIGINAL_PROGRAM_AND_EXCLUSION.csv')
 assert len(catalog)==43
 genes=pd.Index(d['raw'].var_names.astype(str));x=sparse.csr_matrix(d['nuc']);depth=np.asarray(x.sum(1)).ravel();median=np.median(depth[depth>0]);norm=np.log1p(x.toarray()/np.maximum(depth[:,None],1)*median).astype(np.float32)
 # Exact core-cell aggregation; no inferred location or invented expression.
 unitgene=np.asarray(d['mean']@norm[d['core'].raw_row.to_numpy(int)])
 assert unitgene.shape==(len(d['units']),len(genes))
 z=StandardScaler().fit_transform(unitgene)
 score=np.column_stack([z[:,genes.get_indexer(s.split(';'))].mean(1) for s in catalog.measured_genes])
 pd.DataFrame(score,columns=catalog.program).to_csv(OUT/'source_data/ALL_UNIT_43_PROGRAM_SCORES.csv',index_label='node_id')
 catalog.to_csv(OUT/'source_data/ORIGINAL_43_PROGRAM_CATALOG.csv',index=False)
 frames=[];gene_tests=[];control=[];block_differences={}
 for j,key in enumerate(GROUPS):
  n,e=d['fits'][key];ids=n.node_id.to_numpy(int);tau=(rankdata(n.pseudotime,method='average')-1)/max(len(n)-1,1);step=np.minimum((tau*4).astype(int),3)
  a=n.copy();a['cohort']=NAMES[j];a['root_id']=key[0];a['step']=step;a['tau_rank']=tau;a['colour']=COL[j];frames.append(a)
  # For each ordered quartile, compare to the other quartiles in the SAME
  # root/identity forest using paired 500-um spatial-block means.
  blockxy=np.floor(d['xy'][ids]/500).astype(int);_,block=np.unique(blockxy,axis=0,return_inverse=True);nb=block.max()+1
  for st in range(4):
   m=step==st;n1=np.bincount(block[m],minlength=nb);n0=np.bincount(block[~m],minlength=nb);valid=(n1>0)&(n0>0)
   mean1=np.zeros((nb,len(genes)));mean0=np.zeros_like(mean1);np.add.at(mean1,block[m],unitgene[ids[m]]);np.add.at(mean0,block[~m],unitgene[ids[~m]])
   diff=mean1[valid]/n1[valid,None]-mean0[valid]/n0[valid,None]
   block_differences[NAMES[j],st]=diff/np.maximum(unitgene[ids].std(0),.05)
   if len(diff)>=8:
    p=ttest_1samp(diff,0,axis=0,alternative='greater').pvalue;p=np.nan_to_num(p,nan=1)
    effect=diff.mean(0)/np.maximum(unitgene[ids].std(0),.05)
   else:p=np.ones(len(genes));effect=np.zeros(len(genes))
   gene_tests.extend({'cohort':NAMES[j],'step':st,'gene':g,'paired_blocks':int(valid.sum()),'standardized_effect':float(effect[k]),'p':float(p[k])} for k,g in enumerate(genes))
  # Same frozen candidate graph, same observed units and source states.
  sub=d['g'][ids][:,ids];seeds=np.flatnonzero(n.is_source_state.to_numpy(bool));dist,pred,_=dijkstra(sub,directed=False,indices=seeds,min_only=True,return_predecessors=True)
  for k,v in enumerate(pred):
   if v>=0:control.append({'cohort':NAMES[j],'source':int(ids[v]),'target':int(ids[k])})
 assignments=pd.concat(frames,ignore_index=True);assignments.to_csv(OUT/'source_data/FROZEN_COHORT_STEP_ASSIGNMENTS.csv',index=False)
 gt=pd.DataFrame(gene_tests);gt['q_global']=bh(gt.p);gt['foreground']=gt.q_global.le(.05)&gt.standardized_effect.ge(.30);gt.to_csv(OUT/'source_data/ALL_STEP_GENE_TESTS.csv',index=False)
 control=pd.DataFrame(control);control.to_csv(OUT/'source_data/MATCHED_SOURCE_SHORTEST_PATH_EDGES.csv',index=False)
 # Background is the measured assay panel, never the entire genome.
 universe=set(genes);sets=[]
 folder=ROOT/'results/spatial_enrichment'
 for family in ['GO_Biological_Process_2023','Reactome_2022']:
  src=folder/(family+'.gmt');shutil.copy2(src,OUT/'source_data'/src.name)
  for line in src.read_text().splitlines():
   tok=line.split('\t');gs=set(tok[2:])&universe
   if 3<=len(gs)<=len(universe)*.8:sets.append((family,tok[0],gs))
 for r in catalog.itertuples():sets.append(('Primary_43',r.program,set(r.measured_genes.split(';'))))
 # Duplicate measured gene-sets retain term labels but are accounted for
 # in the complete, joint BH family, rather than selecting favourable terms.
 enrichment=[]
 for (cohort,st),g in gt.groupby(['cohort','step'],sort=False):
  fg=set(g.loc[g.foreground,'gene']);N=len(fg)
  for family,name,gs in sets:
   hit=sorted(fg&gs);p=float(hypergeom.sf(len(hit)-1,len(universe),len(gs),N)) if hit else 1.
   enrichment.append({'cohort':cohort,'step':int(st),'family':family,'term':name,'module':module(name),'n_foreground':N,'n_background':len(universe),'n_set_measured':len(gs),'overlap':len(hit),'overlap_genes':';'.join(hit),'fold_enrichment':len(hit)/max(N*len(gs)/len(universe),1e-12),'p':p})
 enrich=pd.DataFrame(enrichment);enrich['q_global']=bh(enrich.p);enrich['significant']=enrich.q_global.le(.05)&enrich.overlap.ge(3)
 enrich.to_csv(OUT/'source_data/ALL_MEASURED_PANEL_GO_REACTOME_ORA.csv',index=False)
 enrich.loc[enrich.significant].to_csv(OUT/'source_data/SIGNIFICANT_ENRICHMENTS.csv',index=False)
 print('ORA significant',int(enrich.significant.sum()),'/',len(enrich),'tests; foreground genes',gt.groupby(['cohort','step']).foreground.sum().to_dict(),flush=True)
 # Continuous competitive gene-set testing complements the thresholded ORA.
 # Each spatial block supplies one observed programme-vs-complement contrast.
 # Correlated genes are aggregated BEFORE testing; genes are not replicates.
 weights=np.zeros((len(genes),len(sets)))
 for k,(_,_,gs) in enumerate(sets):
  include=np.array([g in gs for g in genes]);weights[include,k]=1/include.sum();weights[~include,k]=-1/(~include).sum()
 rows=[]
 for (cohort,st),diff in block_differences.items():
  values=diff@weights
  if len(values)>=8:
   pp=np.nan_to_num(ttest_1samp(values,0,axis=0,alternative='greater').pvalue,nan=1);effects=values.mean(0)
  else:pp=np.ones(len(sets));effects=np.zeros(len(sets))
  for k,(family,term,gs) in enumerate(sets):rows.append({'cohort':cohort,'step':st,'family':family,'term':term,'module':module(term),'n_background':len(genes),'n_set_measured':len(gs),'paired_blocks':len(diff),'competitive_effect':float(effects[k]),'p':float(pp[k]),'measured_genes':';'.join(sorted(gs))})
 enrich=pd.DataFrame(rows);enrich['q_global']=bh(enrich.p);enrich['significant']=enrich.q_global.le(.05)&enrich.competitive_effect.gt(0)
 enrich.to_csv(OUT/'source_data/ALL_COMPETITIVE_SPATIAL_BLOCK_GENE_SET_TESTS.csv',index=False)
 enrich.loc[enrich.significant].to_csv(OUT/'source_data/SIGNIFICANT_COMPETITIVE_ENRICHMENTS.csv',index=False)
 print('Competitive spatial-block enrichments',int(enrich.significant.sum()),'/',len(enrich),flush=True)
 # Entire 43-program matrix is descriptive. Frozen gene-disjoint tests,
 # not the post-hoc heatmap, provide the separate independent evidence.
 effect=np.column_stack([score[f.node_id].mean(0) for f in frames])
 effect=effect/np.maximum(score[np.unique(assignments.node_id)].std(0)[:,None],.05)
 pd.DataFrame(effect,index=catalog.program,columns=NAMES).to_csv(OUT/'source_data/COHORT_PROGRAM_EFFECT_HEATMAP.csv')
 story=[]
 for j,key in enumerate(GROUPS):
  f=frames[j]
  for st in range(4):
   sel=f.loc[f.step.eq(st)];hit=enrich.loc[enrich.cohort.eq(NAMES[j])&enrich.step.eq(st)&enrich.significant&enrich.module.isin(DISPLAY_MODULES[key[1]])&~enrich.term.str.contains('viral|HIV|kidney|renal',case=False,regex=True)].sort_values(['q_global','p','term'])
   mscore=score[sel.node_id].mean(0);best=int(mscore.argmax())
   if len(hit):r=hit.iloc[0];term=r.term;mod=r.module;status='Competitive enrichment q<=0.05';q=float(r.q_global)
   else:term=catalog.iloc[best].program;mod=module(term);status='descriptive score only';q=None
   story.append({'cohort':NAMES[j],'root_id':key[0],'identity':key[1],'step':st,'n_units':len(sel),'n_observed_cells':int(sel.n_raw_cells.sum()),'term':term,'module':mod,'evidence':status,'competitive_q':q,'top_program_score':float(mscore[best])})
 story=pd.DataFrame(story);story.to_csv(OUT/'source_data/ORDERED_STEP_FUNCTIONAL_STORY.csv',index=False)
 # Common, ordinary program PCA with a single invertible radial compression.
 unique=np.unique(assignments.node_id);pc=PCA(2,random_state=42).fit_transform(StandardScaler().fit_transform(score[unique]));pc-=np.median(pc,axis=0)
 r=np.linalg.norm(pc,axis=1);s=max(float(np.median(r)),1e-8);coord=pc/(s+r[:,None])*.98
 xy=np.full((len(d['units']),2),np.nan);xy[unique]=coord
 pd.DataFrame({'node_id':unique,'disk_x':coord[:,0],'disk_y':coord[:,1],'PC1':pc[:,0],'PC2':pc[:,1]}).to_csv(OUT/'source_data/COMMON_PROGRAM_DISK_COORDINATES.csv',index=False)
 modules=list(MODCOL);modscore=np.column_stack([score[:,[i for i,v in enumerate(catalog.program) if module(v)==m]].mean(1) if any(module(v)==m for v in catalog.program) else np.zeros(len(score)) for m in modules]);dominant=np.argmax(modscore,axis=1)
 np.savez_compressed(OUT/'_build/plot_payload.npz',score=score,unitgene=unitgene,xy=xy,unique=unique,dominant=dominant,effect=effect)
 return catalog,assignments,enrich,story,xy,unique,dominant,effect,control


def main():
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'outputs/spatial_enrichment')
    args = parser.parse_args()
    OUT = args.output.resolve()
    if OUT.is_relative_to(ROOT/'results'):
        parser.error('Use an output directory outside the deposited results.')
    (OUT/'source_data').mkdir(parents=True, exist_ok=True)
    (OUT/'_build').mkdir(exist_ok=True)
    units = pd.read_csv(DATA/'EXACT_STATE_UNITS.csv')
    forest_dir = REFERENCE/'ensembles/WholeCell'
    fits = {}
    for key in GROUPS:
        folder = forest_dir/('_'.join(key))
        fits[key] = (pd.read_csv(folder/'FULL_STATE_NODES.csv'),
                     pd.read_csv(folder/'FULL_STATE_EDGES.csv'))
    inputs = {
        'raw': ad.read_h5ad(DATA/'BREAST_ORIGINAL_COUNTS.h5ad', backed='r'),
        'nuc': sparse.load_npz(DATA/'NUCLEAR_Q20_ORIGINAL_CELL_GENE_ORDER.npz'),
        'mean': sparse.load_npz(DATA/'MEAN_STATE_OPERATOR.npz'),
        'core': pd.read_csv(DATA/'EXACT_CORE_CELL_INPUT.csv'),
        'units': units,
        'xy': units[['spatial_x', 'spatial_y']].to_numpy(),
        'g': sparse.load_npz(forest_dir/'FULL_CANDIDATE_COSTS.npz'),
        'fits': fits,
    }
    analyse(inputs)
    for name in ('ALL_STEP_GENE_TESTS.csv', 'ALL_MEASURED_PANEL_GO_REACTOME_ORA.csv',
                 'ALL_COMPETITIVE_SPATIAL_BLOCK_GENE_SET_TESTS.csv'):
        expected = pd.read_csv(ROOT/'results/spatial_enrichment'/name)
        observed = pd.read_csv(OUT/'source_data'/name)
        pd.testing.assert_frame_equal(observed, expected, check_dtype=False,
                                      check_exact=False, rtol=1e-8, atol=1e-10)
        print(f'{len(observed):,} rows match {name}')


if __name__ == '__main__':
    main()
