"""Exact symbol repair, not gene selection: preserve original extraction and augment 8 mapped columns."""
from common import *
import tarfile,shutil
MAP={'FAM46C':'TENT5C','SDPR':'CAVIN2','KIAA0101':'PCLAF','PROL1':'OPRPN','C8ORF4':'TCIM'}
def canonical(s):return s.astype(str).str.upper().replace(MAP)
def main():
 D=O/'external_statistical_inputs';src=D/'atlas_evaluation_expression.npz';data=np.load(src,allow_pickle=True);x=data['expression'].copy();genes=list(data['genes']);original=pd.read_csv(D/'atlas_original_features.tsv',sep='\t',header=None)[0];canon=canonical(original);old=original.astype(str).replace({'FAM46C':'TENT5C'});missing=sorted(set(genes)-set(old));assert len(missing)==8 and set(missing)<=set(canon)
 mapping=[]
 for g in missing:
  ix=np.flatnonzero(canon.eq(g));assert len(ix)==1
  mapping.append(dict(raw_symbol=original.iloc[ix[0]],canonical_symbol=g,source_feature_row_1based=int(ix[0]+1),mapping='case normalization' if original.iloc[ix[0]].upper()==g else 'verified previous symbol',source_url={'CAVIN2':'https://www.ncbi.nlm.nih.gov/gene/8436','PCLAF':'https://search.clinicalgenome.org/kb/genes/HGNC%3A28961/groups','OPRPN':'https://www.ncbi.nlm.nih.gov/gene/58503','TCIM':'https://www.ncbi.nlm.nih.gov/gene/56892'}.get(g,'')))
 save(mapping,'atlas_exact_symbol_mapping_corrections.csv')
 backup=O/'execution_history/initial_exact_case_extraction';backup.mkdir(parents=True,exist_ok=True)
 for p in O.glob('external_*.csv'):shutil.copy2(p,backup/p.name)
 for name in ['NEW_EXTERNAL_REFERENCE_RESULTS.csv','reference_candidate_decisions.csv']:shutil.copy2(O/name,backup/name)
 inputhash=sha(src);metadata=pd.read_csv(D/'atlas_evaluation_metadata.csv.gz',index_col=0);barcodes=pd.read_csv(D/'atlas_original_barcodes.tsv',sep='\t',header=None)[0];cm=np.full(len(barcodes),-1,int);cm[pd.Index(barcodes).get_indexer(metadata.index)]=np.arange(len(metadata));gm=canon.map({g:j for j,g in enumerate(missing)}).fillna(-1).to_numpy(int);counts=np.zeros((len(metadata),8),np.float32)
 path=O/'references/GSE176078_Wu_etal_2021_BRCA_scRNASeq.tar.gz'
 with tarfile.open(path,'r:gz') as t:
  member=next(m for m in t.getmembers() if m.name.endswith('/count_matrix_sparse.mtx'));f=t.extractfile(member);line=f.readline()
  while line.startswith(b'%'):line=f.readline()
  nnz=int(line.split()[2]);seen=0
  for chunk in pd.read_csv(f,sep=' ',header=None,names=['gene','cell','count'],dtype=np.int32,chunksize=2_000_000):
   gi=chunk.gene.to_numpy()-1;ci=chunk.cell.to_numpy()-1;ok=(gm[gi]>=0)&(cm[ci]>=0);np.add.at(counts,(cm[ci[ok]],gm[gi[ok]]),chunk['count'].to_numpy()[ok]);seen+=len(chunk)
  assert seen==nnz
 norm=np.log1p(counts*10000/data['full_library_counts'][:,None]).astype(np.float32)
 for j,g in enumerate(missing):x[:,genes.index(g)]=norm[:,j]
 dest=D/'atlas_evaluation_expression_alias_corrected.npz';np.savez_compressed(dest,expression=x,genes=data['genes'],barcodes=data['barcodes'],full_library_counts=data['full_library_counts'])
 assert np.array_equal(x[:,[genes.index(g) for g in genes if g not in missing]],data['expression'][:,[genes.index(g) for g in genes if g not in missing]])
 (O/'ATLAS_ALIAS_REPAIR_RECEIPT.json').write_text(json.dumps(dict(original_expression_sha256=inputhash,corrected_expression_sha256=sha(dest),raw_archive_sha256=json.loads((O/'ATLAS_DOWNLOAD_RECEIPT.json').read_text())['sha256'],n_unchanged_columns=305,n_corrected_columns=8,assay_gene_coverage_after=313,primary_R0_R2_panels_changed=False,policy='No feature set/label/threshold/seed changed; primary four genes unaffected; original extraction preserved'),indent=2),encoding='utf-8');print('PASS exact alias repair;305 columns bitwise unchanged; primary panels unchanged',flush=True)
if __name__=='__main__':main()
