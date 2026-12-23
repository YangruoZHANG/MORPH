"""Same-section molecule-level audit, guarded by exact original-count parity.

Nuclear-only molecules are a localization sensitivity, not corrected ground
truth. Matched-depth hypergeometric controls separate simple count loss from
gene-specific nuclear localization. No identity or root is overwritten.
"""
import os,json,sys
from pathlib import Path
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='2'
ROOT=Path(__file__).resolve().parents[2]
import numpy as np
import pandas as pd
import anndata as ad
from scipy import sparse
SOURCE=ROOT/'data/external_prior_knowledge/breast_original_study_reference'
BASE=ROOT/'outputs/NicheForest_current_research_freeze_20261024'
OUT=ROOT/'outputs/Original_nuclear_molecule_audit_v46_20261024'
PANELS={'T_identity':['CD3D','CD3E','CD3G','CD247','TRAC'],'Stromal_identity':['DCN','LUM','PDGFRA','PDGFRB','COL1A1','POSTN']}

def reconstruct(raw,cells):
 if (OUT/'RECONSTRUCTION_PARITY.json').exists():
  audit=json.loads((OUT/'RECONSTRUCTION_PARITY.json').read_text())
  if audit['n_count_entries_different']==0:return sparse.load_npz(OUT/'NUCLEAR_Q20_ORIGINAL_CELL_GENE_ORDER.npz')
  history=OUT/'RECONSTRUCTION_PARITY_CASE_SENSITIVE_DIAGNOSTIC.json'
  if not history.exists():history.write_text(json.dumps(audit,indent=2))
 manifest=json.loads((SOURCE/'VERIFIED_ORIGINAL_MOLECULE_SOURCE.json').read_text());assert manifest['verified_md5']=='67f59ab12c611e3e208e1710db0f2856'
 names=pd.Index(cells.cell_name.astype(str));genes=pd.Index(raw.var_names.astype(str).str.upper());assert names.is_unique and genes.is_unique
 whole=np.zeros(raw.shape,np.int32);nuclear=np.zeros(raw.shape,np.int32);unmatched={};totals={'n_source_transcript_rows':0,'n_q20_assigned_panel_rows':0,'n_q20_nuclear_assigned_panel_rows':0}
 for chunkno,frame in enumerate(pd.read_csv(SOURCE/'xe1_transcripts.csv.gz',usecols=['cell_id','feature_name','overlaps_nucleus','qv'],dtype={'cell_id':'string','feature_name':'string','overlaps_nucleus':'int8','qv':'float32'},chunksize=500000)):
  # Canonical input uppercases HGNC symbols (e.g. C15ORF48), whereas
  # the source table uses C15orf48. This is case normalization only;
  # no alias guesses, barcode shift or threshold adjustment is permitted.
  row=names.get_indexer(frame.cell_id);col=genes.get_indexer(frame.feature_name.str.upper());valid=(row>=0)&(col>=0)&(frame.qv.to_numpy()>=20);nuc=valid&frame.overlaps_nucleus.eq(1).to_numpy()
  np.add.at(whole,(row[valid],col[valid]),1);np.add.at(nuclear,(row[nuc],col[nuc]),1)
  for feature,number in frame.loc[(row>=0)&(col<0)&frame.qv.ge(20).to_numpy(),'feature_name'].value_counts().items():unmatched[str(feature)]=unmatched.get(str(feature),0)+int(number)
  totals['n_source_transcript_rows']+=len(frame);totals['n_q20_assigned_panel_rows']+=int(valid.sum());totals['n_q20_nuclear_assigned_panel_rows']+=int(nuc.sum())
  if chunkno%10==0:print('molecule rows audited',totals['n_source_transcript_rows'],flush=True)
 expected=sparse.csr_matrix(raw.X,dtype=np.int32);difference=sparse.csr_matrix(whole)-expected;difference.eliminate_zeros()
 sparse.save_npz(OUT/'DIAGNOSTIC_WHOLE_Q20_RECONSTRUCTION.npz',sparse.csr_matrix(whole));sparse.save_npz(OUT/'DIAGNOSTIC_NUCLEAR_Q20_RECONSTRUCTION.npz',sparse.csr_matrix(nuclear))
 pd.DataFrame({'gene':genes,'n_mismatched_cell_entries':np.asarray((difference!=0).sum(0)).ravel(),'canonical_molecule_sum':np.asarray(expected.sum(0)).ravel(),'reconstructed_molecule_sum':whole.sum(0),'absolute_count_error':np.asarray(abs(difference).sum(0)).ravel()}).to_csv(OUT/'PER_GENE_RECONSTRUCTION_PARITY.csv',index=False)
 (OUT/'UNMATCHED_ASSIGNED_Q20_FEATURE_NAMES.json').write_text(json.dumps(unmatched,indent=2))
 audit={**totals,'n_cells':raw.n_obs,'n_genes':raw.n_vars,'n_count_entries_different':difference.nnz,'maximum_absolute_count_difference':int(np.max(np.abs(difference.data))) if difference.nnz else 0,'qv_cutoff':20,'feature_symbol_matching':'Exact uppercase HGNC symbols only; source C15orf48/C2orf42/C5orf46/C6orf132 are uppercase in canonical input. No gene alias substitution.','exact_string_cell_id_match_no_offset':True,'cell_ids_labels_and_coordinates_overwritten':False,'source_md5':manifest['verified_md5']}
 (OUT/'RECONSTRUCTION_PARITY.json').write_text(json.dumps(audit,indent=2))
 if difference.nnz:raise RuntimeError('Source-molecule reconstruction does not exactly match canonical counts. Stop; no nuclear biological interpretation permitted.')
 assert (nuclear<=whole).all();nuc=sparse.csr_matrix(nuclear);sparse.save_npz(OUT/'NUCLEAR_Q20_ORIGINAL_CELL_GENE_ORDER.npz',nuc);pd.DataFrame({'raw_row':np.arange(len(names)),'original_cell_name':names}).to_csv(OUT/'ORIGINAL_CELL_ROW_MAP.csv',index=False);pd.DataFrame({'gene_column':np.arange(len(genes)),'original_gene_name':genes}).to_csv(OUT/'ORIGINAL_GENE_COLUMN_MAP.csv',index=False)
 print('All-cell original-count reconstruction exact',audit,flush=True);return nuc

def summary(x,genes,population,method,seed=None):
 ix={name:[genes.get_loc(g) for g in markers if g in genes] for name,markers in PANELS.items()};positive={name:(x[:,positions]>0).sum(1)>=2 for name,positions in ix.items()};rows=[]
 for name,positions in ix.items():rows.append({'population':population,'count_view':method,'technical_seed':seed,'n_cells':len(x),'panel':name,'fraction_detecting_at_least2_markers':float(np.mean(positive[name])),'mean_marker_molecule_count':float(x[:,positions].sum(1).mean()),'mean_total_panel_molecules':float(x.sum(1).mean())})
 rows.append({'population':population,'count_view':method,'technical_seed':seed,'n_cells':len(x),'panel':'T_and_Stromal_both_at_least2','fraction_detecting_at_least2_markers':float(np.mean(positive['T_identity']&positive['Stromal_identity'])),'mean_marker_molecule_count':None,'mean_total_panel_molecules':float(x.sum(1).mean())});return rows

def main():
 OUT.mkdir(parents=True,exist_ok=True);protocol={'source':'Official MD5-verified xe1_transcripts.csv.gz, same original section. No new independent patient.','primary_guard':'Reconstruct ALL original313-gene cell counts from exact cell_id, feature_name, qv>=20, and require equality of EVERY count entry to the canonical input before any interpretation. No barcode shift or threshold search.','sensitivity':'Subset those same assigned molecules to overlaps_nucleus==1. Does not correct all segmentation errors or make nucleus-only counts biological ground truth.','depth_controls':'For each cell, uniformly sample exactly its observed nuclear panel-molecule total from its original whole-cell molecule multiset (multivariate hypergeometric),3technical random draws seed202615000..002. Compare identical measured marker panels.','identity_scope':'Keep original published identity and learned expression-state labels as audit strata. Do not infer T-to-stroma conversion or relabel cells automatically.','roots':'Original root inputs, cells and coordinates untouched. No tree or figure replaced.'}
 (OUT/'PROTOCOL.json').write_text(json.dumps(protocol,indent=2));raw=ad.read_h5ad(BASE/'data/BREAST_ORIGINAL_COUNTS.h5ad');cells=pd.read_csv(BASE/'data/PUBLISHED_CELL_METADATA.csv',dtype={'cell_name':str});nuc=reconstruct(raw,cells);whole=sparse.csr_matrix(raw.X,dtype=np.int32);genes=pd.Index(raw.var_names.astype(str));obs=pd.read_csv(BASE/'data/MODEL_CELL_INPUT.csv');rows=[]
 for rid,identity in [('R0','Stromal'),('R1','B_cell'),('R2','Malignant_epithelial')]:
  frame=pd.read_csv(ROOT/f'outputs/Count_aware_program_revision_v33_20261024/real_data/{rid}_{identity}/NODE_ASSIGNMENTS.csv')
  for state,part in frame.groupby('learned_expression_program'):
   ids=obs.iloc[part.node_id.to_numpy(int)].raw_row.to_numpy(int);x=whole[ids].toarray();z=nuc[ids].toarray();name=rid+'_'+identity+'_'+state;rows+=summary(x,genes,name,'original_whole_cell');rows+=summary(z,genes,name,'nucleus_overlapping');amount=z.sum(1,dtype=np.int64)
   for seed in [202615000,202615001,202615002]:
    rng=np.random.default_rng(seed);matched=np.array([rng.multivariate_hypergeometric(row.astype(np.int64),int(n)) if n else np.zeros_like(row) for row,n in zip(x,amount)]);rows+=summary(matched,genes,name,'whole_cell_exact_nuclear_depth_control',seed)
   pd.DataFrame(rows).to_csv(OUT/'MARKER_CODETECTION.partial.csv',index=False);print(name,'nuclear and matched-depth audit complete',flush=True)
 pd.DataFrame(rows).to_csv(OUT/'MARKER_CODETECTION.csv',index=False);print('Nuclear localization audit complete; no automatic annotation or tree replacement.',flush=True)

if __name__=='__main__':main()
