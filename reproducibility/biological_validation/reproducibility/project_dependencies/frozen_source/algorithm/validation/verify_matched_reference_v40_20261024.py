"""Verify original geometry and compare ambiguous signal with matched reference.

This does not overwrite any published annotation or infer a cell conversion.
Reference belongs to the same study and is not a new biological replicate.
"""
import os,sys,json,zipfile,xml.etree.ElementTree as ET,importlib.util
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='2'
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
import numpy as np
import pandas as pd
import h5py
import anndata as ad
from scipy import sparse
BASE=ROOT/'outputs/NicheForest_current_research_freeze_20261024'
INPUT=ROOT/'data/external_prior_knowledge/breast_original_study_reference'
OUT=ROOT/'outputs/Matched_reference_annotation_audit_v40_20261024'
PANELS={'T_cell_identity':['CD3D','CD3E','CD3G','CD247','TRAC'],
        'Stromal_identity':['DCN','LUM','PDGFRA','PDGFRB','COL1A1','POSTN'],
        'B_cell_identity':['MS4A1','CD19','CD79A','CD79B','BANK1'],
        'Epithelial_identity':['EPCAM','KRT8','KRT18','KRT19','KRT5','KRT14']}

def detection_summary(x,genes,name,identity):
    rows=[];positive={}
    for panel,markers in PANELS.items():
        ix=[genes.get_loc(g) for g in markers if g in genes];value=x[:,ix].toarray() if sparse.issparse(x) else x[:,ix];n=(value>0).sum(1);positive[panel]=n>=2
        rows.append({'population':name,'annotation':identity,'n_cells':x.shape[0],'panel':panel,'n_measured_marker_genes':len(ix),'fraction_at_least2_detected_genes':float(np.mean(n>=2)),'mean_marker_counts':float(value.sum(1).mean())})
    rows.append({'population':name,'annotation':identity,'n_cells':x.shape[0],'panel':'T_and_Stromal_both_at_least2','n_measured_marker_genes':None,'fraction_at_least2_detected_genes':float(np.mean(positive['T_cell_identity']&positive['Stromal_identity'])),'mean_marker_counts':None})
    return rows

def main():
    OUT.mkdir(exist_ok=True);metadata=pd.read_csv(INPUT/'xe1_cells.csv.gz').set_index('cell_id');target=ad.read_h5ad(BASE/'data/BREAST_ORIGINAL_COUNTS.h5ad');cells=pd.read_csv(BASE/'data/PUBLISHED_CELL_METADATA.csv',dtype={'cell_name':str});match=metadata.loc[cells.cell_name.astype(int)]
    delta=match[['x_centroid','y_centroid']].to_numpy()-cells[['spatial_x','spatial_y']].to_numpy();assert np.allclose(delta,0,rtol=0,atol=1e-8)
    geometry={'n_cells':len(cells),'original_author_metadata_all_cell_ids_match':True,'max_absolute_coordinate_difference_um':float(np.max(np.abs(delta))),'unsupervised_sheet_join_not_verified_and_not_used':True}
    (OUT/'ORIGINAL_GEOMETRY_VERIFICATION.json').write_text(json.dumps(geometry,indent=2))
    book=ROOT/'outputs/Manuscript_method_biology_alignment_20261022/published_annotations/Cell_Barcode_Type_Matrices.xlsx';spec=importlib.util.spec_from_file_location('reader',ROOT/'algorithm/validation/align_published_breast_annotations_20261023.py');reader=importlib.util.module_from_spec(spec);spec.loader.exec_module(reader)
    with zipfile.ZipFile(book) as z:
        strings=[''.join(i.itertext()) for i in ET.fromstring(z.read('xl/sharedStrings.xml'))];labels=reader.worksheet(z,'xl/worksheets/sheet1.xml',strings)
    print('reference label headers',labels.columns.tolist());print(labels.head().to_string(index=False));print(labels.iloc[:,1].value_counts().to_string(),flush=True)
    labels.columns=['barcode','reference_type'];labels.barcode=labels.barcode.astype(str);assert labels.barcode.is_unique
    filename=next(INPUT.glob('*filtered_feature_bc_matrix.h5'))
    with h5py.File(filename) as handle:
        m=handle['matrix'];reference=sparse.csc_matrix((m['data'][:],m['indices'][:],m['indptr'][:]),shape=tuple(m['shape'][:])).T.tocsr();barcodes=pd.Index([b.decode() for b in m['barcodes'][:]]);genes=pd.Index([g.decode().upper() for g in m['features']['name'][:]])
    annotation=labels.set_index('barcode').reference_type.reindex(barcodes)
    # Published annotations can be a subset of filtered cells. Do not impute
    # missing labels or shift barcodes to manufacture a complete match.
    alignment={'n_matrix_cells':len(barcodes),'n_published_labels':len(labels),
               'n_exact_barcode_matches':int(annotation.notna().sum()),
               'n_matrix_cells_without_published_label':int(annotation.isna().sum()),
               'n_published_barcodes_absent_from_matrix':int((~labels.barcode.isin(barcodes)).sum())}
    (OUT/'EXACT_BARCODE_OVERLAP.json').write_text(json.dumps(alignment,indent=2))
    assert alignment['n_exact_barcode_matches']>0,'No exact reference barcode matches.'
    # Fixed-RNA profiling can contain multiple probes for the same symbol.
    # Sum measured probe counts by exact uppercase gene symbol, not first hit.
    unique_genes=pd.Index(genes.unique());mapping=unique_genes.get_indexer(genes)
    projection=sparse.csr_matrix((np.ones(len(genes)),(np.arange(len(genes)),mapping)),shape=(len(genes),len(unique_genes)))
    reference=reference@projection
    pd.DataFrame({'reference_feature_symbol':genes,'collapsed_gene_index':mapping}).to_csv(OUT/'REFERENCE_PROBE_TO_GENE_SUM_MAP.csv',index=False)
    genes=unique_genes
    target_genes=pd.Index([str(g).upper() for g in target.var_names]);common=target_genes[target_genes.isin(genes)]
    (OUT/'PANEL_GENE_OVERLAP.json').write_text(json.dumps({'n_target_genes':len(target_genes),'n_exact_shared_genes':len(common),'target_genes_not_measured_in_reference':target_genes[~target_genes.isin(genes)].tolist()},indent=2))
    assert len(common)>0
    rindex=genes.get_indexer(common);ref=reference[:,rindex]
    pd.DataFrame({'reference_barcode':barcodes,'original_reference_type':annotation.to_numpy()}).to_csv(OUT/'VERIFIED_REFERENCE_LABELS.csv',index=False)
    rows=[]
    for label in sorted(annotation.dropna().unique()):rows.extend(detection_summary(ref[annotation.to_numpy()==label],common,'Matched_full_transcript_reference',label))
    obs=pd.read_csv(BASE/'data/MODEL_CELL_INPUT.csv');tx=sparse.csr_matrix(target.X)[:,target_genes.get_indexer(common)]
    for rid,identity in [('R0','Stromal'),('R1','B_cell'),('R2','Malignant_epithelial')]:
        state=pd.read_csv(ROOT/f'outputs/Count_aware_program_revision_v33_20261024/real_data/{rid}_{identity}/NODE_ASSIGNMENTS.csv')
        for label,frame in state.groupby('learned_expression_program'):
            rawrows=obs.iloc[frame.node_id.to_numpy(int)].raw_row.to_numpy(int);rows.extend(detection_summary(tx[rawrows],common,rid+'_'+label,identity))
            area=match.iloc[rawrows];pd.DataFrame({'cell_name':frame.cell_name.to_numpy(),'cell_area':area.cell_area.to_numpy(),'nucleus_area':area.nucleus_area.to_numpy(),'transcript_counts':area.transcript_counts.to_numpy()}).to_csv(OUT/f'{rid}_{label}_ORIGINAL_CELL_GEOMETRY.csv',index=False)
    pd.DataFrame(rows).to_csv(OUT/'REFERENCE_AND_TARGET_MARKER_CODETECTION.csv',index=False)
    (OUT/'REFERENCE_ALIGNMENT.json').write_text(json.dumps({'n_reference_cells':reference.shape[0],'n_reference_genes':reference.shape[1],'n_matched_panel_genes':len(common),**alignment,'published_target_labels_overwritten':False,'scope':'Exact-barcode annotated subset only; unannotated reference cells excluded from class summaries. Matched reference comparison of signal and geometry only. Does not resolve segmentation, prove ancestry or create an independent patient replicate.'},indent=2));print('Matched reference verification complete',reference.shape,alignment,flush=True)

if __name__=='__main__':main()
