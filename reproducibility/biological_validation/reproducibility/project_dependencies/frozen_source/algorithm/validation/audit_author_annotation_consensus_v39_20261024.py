"""Read BOTH original same-specimen annotations, never relabel by a story."""
from pathlib import Path
import json,zipfile,xml.etree.ElementTree as ET,importlib.util
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/Annotation_consensus_audit_v39_20261024'
BOOK=ROOT/'outputs/Manuscript_method_biology_alignment_20261022/published_annotations/Cell_Barcode_Type_Matrices.xlsx'

def main():
    OUT.mkdir(exist_ok=True);spec=importlib.util.spec_from_file_location('annotation_reader',ROOT/'algorithm/validation/align_published_breast_annotations_20261023.py');reader=importlib.util.module_from_spec(spec);spec.loader.exec_module(reader)
    with zipfile.ZipFile(BOOK) as z:
        strings=[''.join(x.itertext()) for x in ET.fromstring(z.read('xl/sharedStrings.xml'))]
        unsup=reader.worksheet(z,'xl/worksheets/sheet3.xml',strings)
        sup=reader.worksheet(z,'xl/worksheets/sheet4.xml',strings)
    print('original unsupervised headers',unsup.columns.tolist());print(unsup.head().to_string(index=False));print(unsup.iloc[:,1].value_counts().to_string())
    unsup=unsup.rename(columns={'Barcode':'cell_name','Cluster':'original_unsupervised_label','ident':'original_unsupervised_label'});sup=sup.rename(columns={'Barcode':'cell_name','Cluster':'original_supervised_label'})
    for f in [unsup,sup]:f.cell_name=f.cell_name.astype(str).str.replace(r'\.0$','',regex=True);assert f.cell_name.is_unique
    print('barcode ranges',len(sup),sup.cell_name.astype(int).min(),sup.cell_name.astype(int).max(),len(unsup),unsup.cell_name.astype(int).min(),unsup.cell_name.astype(int).max())
    data=sup.merge(unsup,on='cell_name',how='outer',validate='one_to_one');data.to_csv(OUT/'CANDIDATE_LITERAL_BARCODE_JOIN_NOT_VERIFIED.csv',index=False)
    table=pd.crosstab(data.original_supervised_label,data.original_unsupervised_label);table.to_csv(OUT/'ANNOTATION_CROSS_TABLE.csv');print(table.loc[['Stromal','CD4+_T_Cells','CD8+_T_Cells','B_Cells']].to_string())
    base=ROOT/'outputs/Count_aware_program_revision_v33_20261024/real_data'
    for rid,identity in [('R0','Stromal'),('R1','B_cell'),('R2','Malignant_epithelial')]:
        frame=pd.read_csv(base/f'{rid}_{identity}/NODE_ASSIGNMENTS.csv',dtype={'cell_name':str});frame=frame.merge(data,on='cell_name',how='left',validate='one_to_one');pd.crosstab(frame.learned_expression_program,frame.original_unsupervised_label).to_csv(OUT/f'{rid}_{identity}_STATES_VS_ORIGINAL_UNSUPERVISED.csv');print(rid,identity,pd.crosstab(frame.learned_expression_program,frame.original_unsupervised_label).to_string())
    (OUT/'PROVENANCE.json').write_text(json.dumps({'source':'Same original author workbook. Supervised barcode alignment verified against counts previously; unsupervised barcode/index convention is NOT YET VERIFIED.','supervised_sheet':'Xenium R1 Fig1-5 (supervised),sheet4','unsupervised_sheet':'Xenium R1 Fig 3 (unsupervised),sheet3','scope':'Candidate literal barcode join only. Do NOT use for relabeling before index convention is independently resolved. No label replaced. Author study discusses immune/stromal assignment differences and segmentation.'},indent=2))

if __name__=='__main__':main()
