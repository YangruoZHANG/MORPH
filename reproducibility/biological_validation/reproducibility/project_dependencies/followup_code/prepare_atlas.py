"""Stream real full-library counts; retain only actual assay-gene cells for scoring."""
from common import *
import tarfile,io
def main():
 path=O/'references/GSE176078_Wu_etal_2021_BRCA_scRNASeq.tar.gz';receipt=json.loads((O/'ATLAS_DOWNLOAD_RECEIPT.json').read_text(encoding='utf-8'));assert receipt['archive_readable'] and path.stat().st_size==558829202
 out=O/'external_statistical_inputs';out.mkdir(exist_ok=True);meta=read(O/'references/metadata.csv',index_col=0,low_memory=False);targets=list(np.load(B/'data/state_expression_Nuclear.npz',allow_pickle=True)['genes'])
 with tarfile.open(path,'r:gz') as tar:
  names={Path(m.name).name:m for m in tar.getmembers() if m.isfile()}
  features=pd.read_csv(tar.extractfile(names['count_matrix_genes.tsv']),sep='\t',header=None);barcodes=pd.read_csv(tar.extractfile(names['count_matrix_barcodes.tsv']),sep='\t',header=None)
  features.to_csv(out/'atlas_original_features.tsv',sep='\t',index=False,header=False);barcodes.to_csv(out/'atlas_original_barcodes.tsv',sep='\t',index=False,header=False)
  assert features.shape[1]==1 and barcodes.shape[1]==1,(features.shape,barcodes.shape)
  symbols=features[0].astype(str).replace({'FAM46C':'TENT5C'});barcodes=barcodes[0].astype(str);assert barcodes.is_unique and meta.index.is_unique and set(meta.index)==set(barcodes)
  meta=meta.loc[barcodes];meta.index.name='barcode';meta.to_csv(out/'atlas_author_metadata.csv.gz',compression='gzip')
  m=symbols.map({g:i for i,g in enumerate(targets)}).fillna(-1).to_numpy(int);selected=meta.celltype_major.isin(['CAFs','Cancer Epithelial']).to_numpy();colmap=np.full(len(meta),-1,int);colmap[selected]=np.arange(selected.sum());counts=np.zeros((selected.sum(),len(targets)),np.float32);depth=np.zeros(len(meta),np.float64)
  f=tar.extractfile(names['count_matrix_sparse.mtx']);line=f.readline()
  while line.startswith(b'%'):line=f.readline()
  ng,nc,nnz=map(int,line.split());assert ng==len(features) and nc==len(barcodes)
  seen=0
  for chunk in pd.read_csv(f,sep=' ',header=None,names=['gene','cell','count'],dtype={'gene':np.int32,'cell':np.int32,'count':np.int32},chunksize=2_000_000):
   gi=chunk.gene.to_numpy()-1;ci=chunk.cell.to_numpy()-1;val=chunk['count'].to_numpy();depth+=np.bincount(ci,weights=val,minlength=nc);ok=(m[gi]>=0)&selected[ci];np.add.at(counts,(colmap[ci[ok]],m[gi[ok]]),val[ok]);seen+=len(chunk)
   if seen%20_000_000==0:print('streamed',seen,'/',nnz,flush=True)
  assert seen==nnz
 evalmeta=meta.loc[selected].copy();evalmeta['full_library_counts']=depth[selected];assert (evalmeta.full_library_counts>0).all()
 # Actual counts can differ from an author's filtered-object nCount; report instead of assuming equality.
 evalmeta['author_nCount_difference']=evalmeta.full_library_counts-evalmeta.nCount_RNA
 norm=np.log1p(counts*10000/np.maximum(depth[selected,None],1)).astype(np.float32)
 np.savez_compressed(out/'atlas_evaluation_expression.npz',expression=norm,genes=np.asarray(targets),barcodes=evalmeta.index.to_numpy(dtype=str),full_library_counts=depth[selected])
 evalmeta.to_csv(out/'atlas_evaluation_metadata.csv.gz',compression='gzip')
 save([dict(item='matrix_schema',n_genes=ng,n_cells=nc,nonzero_entries=nnz,n_kept_cells=int(selected.sum()),n_CAF=int(meta.celltype_major.eq('CAFs').sum()),n_cancer_epithelial=int(meta.celltype_major.eq('Cancer Epithelial').sum()),n_normal_epithelial_excluded=int(meta.celltype_major.eq('Normal Epithelial').sum()),n_assay_genes_present=int(np.isin(targets,symbols).sum()),all_barcode_joins_verified=True,max_author_depth_difference=float(np.abs(evalmeta.author_nCount_difference).max()),archive_sha256=receipt['sha256'])],'atlas_expression_annotation_QA.csv')
 print('PASS real counts + author barcode join',norm.shape,flush=True)
if __name__=='__main__':main()
