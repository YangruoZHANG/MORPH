from common import *
from normalize_temporal import soft_samples
import gzip
def main():
 D=O/'references';rows=[]
 for acc in ['GSE148673','GSE161529','GSE225600','GSE243168']:
  path=D/(acc+'_soft.response')
  if path.exists() and path.read_bytes().startswith(b'\x1f\x8b'):
   d=soft_samples(path);d.to_csv(O/(acc+'_sample_metadata.tsv'),sep='\t');rows.append(dict(accession=acc,n_geo_samples=len(d),columns=';'.join(d.columns),source=str(path.relative_to(O)),sha256=sha(path)))
 save(rows,'candidate_GEO_sample_schema.csv')
 f=D/'HTAN_metadata.csv.response';h=read(f,low_memory=False);j=h[h.batch.eq('Japan')];j.groupby(['ID','histology','subtype','cell_types_subsets'],dropna=False).size().rename('n_cells').reset_index().to_csv(O/'GSE195861_third_party_annotation_counts.csv',index=False)
 save([dict(source='HTAN four-cohort author atlas',n_total_rows=len(h),n_Japan_rows=len(j),columns=';'.join(h.columns),barcode_column_present=False,patient_column='ID (grouped author label); no barcode join',n_P3_barcode_joins_verified=0,original_Tokura_annotation=False,status='NOT_RUN',reason='CSV omits cell barcodes and original row names. nCount/nFeature matches are not valid identifiers. 5.1GB RDS may contain row names but not acquired; labels are third-party integration annotations.')],'GSE195861_barcode_annotation_audit.csv')
 # Metadata from discovered whole-tissue bulk is audited but never relabelled sorted CAF.
 f=D/'INVADE_meta.txt.response'
 if f.exists():
  m=read(f,sep='\t');m.groupby(['Type','Histomolecular class (IHC surrogate)'],dropna=False).size().rename('n_samples').reset_index().to_csv(O/'INVADE_whole_tissue_design_audit.csv',index=False)
 # Every source study is retained irrespective of accessibility/concordance.
 candidates=[
 ('GSE176078/SCP1039','Wu breast cancer atlas','human breast cancer; author CAF and cancer epithelial states','cross-sectional author states, no experimental time','PRIMARY: acquire counts+barcode annotations; all eligible states scored','PENDING_ARCHIVE'),
 ('GSE195861','Tokura DCIS/IDC/normal','human breast cancer; 7 DCIS/6 IDC/6 matched LN/1 normal','author sample pathology, not longitudinal same-cell time','primary R2 candidate; cached P3 counts but no verified malignant barcode annotation','NOT_RUN'),
 ('E-MTAB-8107','Single-cell ovarian colorectal breast','only breast specimens eligible; mixed organs must be filtered','cross-sectional','biologically eligible breast component; no verified loaded breast barcode-expression author CAF join','NOT_RUN'),
 ('GSE148673','human breast cancer','breast CAF/malignant candidate; see downloaded exact GEO SOFT','cross-sectional','raw counts alone insufficient; no joined author CAF/malignant labels obtained','NOT_RUN'),
 ('GSE161529','Pal human breast atlas','normal/preneoplastic/cancer human breast','sample condition != longitudinal cell ground truth','processed archive available; raw data not acquired in this targeted follow-up; no joined author state matrix','NOT_RUN'),
 ('GSE225600','paired primary and metastatic lymph node','human breast cancer; 4 patients','paired tissue sites, not DCIS/IDC or real time','processed counts have no acquired malignant/CAF barcode annotation; preserve candidate','NOT_RUN'),
 ('Zenodo7540604/E-MTAB-10607','Cords CAF classification','human breast cancer; 14 patient CAF programme reference','unordered CAF subtypes','author DE tables+clinical tables downloaded; 2.17GB scRNA object ZIP not acquired; no patient-level expression join','PUBLISHED_DE_TABLES_ONLY'),
 ('Figshare20348712','CAP CAF atlas','human breast perivascular/cancer associated pericytes','unordered CAP; not interchangeable with all CAFs','205MB RDS available; no R/RDS loader installed; no arbitrary reassignment to CAF','NOT_RUN'),
 ('Figshare21591351/INVADE','whole-tissue DCIS/MI-DCIS/IBC bulk','human breast; 55 samples, clinical metadata','pathology labels; unpaired samples','counts and metadata verified but NOT sorted CAF, not malignant-cell truth; metadata retained without new concordance scoring','METADATA_ONLY'),
 ('Zenodo21539847','HTAN four-cohort integration','includes GSE195861 Japan batch, third-party cell annotations','cross-sectional histology','45MB metadata obtained; no barcode/index column; no safe join to cached P3 counts','NOT_RUN'),
 ('GSE110021','historical WI-38 stimulus','human lung fibroblast cell line; different disease/tissue','real perturbation and two exposure times','retain original mixed/negative results; no repeat scoring','HISTORICAL_RETAINED')]
 save([dict(accession=a,title=t,biological_match=b,ordering_basis=o,inclusion_or_exclusion_reason=r,status=s,selection_basis='locked tissue/species/design/label-access criteria, never concordance') for a,t,b,o,r,s in candidates],'reference_candidate_decisions.csv')
 print(pd.DataFrame(rows).to_string(index=False));print('HTAN Japan rows',len(j),'no barcode column')
if __name__=='__main__':main()
