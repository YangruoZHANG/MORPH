"""Validate resumed GEO bytes and record the exact inputs of the R2 analysis."""
from datetime import datetime, timezone
import gzip
from pathlib import Path
import re
import shutil
import sys

import pandas as pd

from run_all import sha

FTP='https://ftp.ncbi.nlm.nih.gov/geo'
STUDIES={
    'GSE195861_family.soft.gz':'series/GSE195nnn/GSE195861/soft',
    'GSE66301_family.soft.gz':'series/GSE66nnn/GSE66301/soft',
    'GSE66301_DCIS_vs_IDC_six_pairs.xlsx':'series/GSE66nnn/GSE66301/suppl',
    'GSE41227_series_matrix.txt.gz':'series/GSE41nnn/GSE41227/matrix',
    'GSE41227_Group_4_Epi_processed_table.txt.gz':'series/GSE41nnn/GSE41227/suppl',
    'GSE59246_series_matrix.txt.gz':'series/GSE59nnn/GSE59246/matrix',
    'GPL1352.annot.gz':'platforms/GPL1nnn/GPL1352/annot',
    'GPL13607_family.soft.gz':'platforms/GPL13nnn/GPL13607/soft',
}
for ending in ['barcodes.tsv.gz','features.tsv.gz','matrix.mtx.gz']:
    STUDIES['GSM5852286_P3_filtered_feature_bc_matrix_'+ending]='samples/GSM5852nnn/GSM5852286/suppl'


def assemble(cache):
    name='GSE59246_series_matrix.txt.gz'
    final=cache/name
    if final.is_file():
        return True
    prefix=cache/(name+'.new')
    if not prefix.is_file() or prefix.stat().st_size<13023600:
        return False
    ranges={}
    total=36309768
    for file in cache.glob('59246_range_*.part'):
        header=file.with_suffix('.headers').read_text(encoding='utf-8',errors='replace')
        match=re.search(r'^Content-Range: bytes (\d+)-(\d+)/(\d+)\s*$',header,re.M|re.I)
        if not match or not re.search(r'^HTTP/\S+ 206\b',header,re.M):
            continue
        a,b,n=map(int,match.groups())
        if n==total and file.stat().st_size==b-a+1:
            ranges.setdefault(a,[]).append((b,file))
    used=[]
    curr=13023600
    while curr<total:
        if curr not in ranges:
            return False
        end,part=max(ranges[curr])
        used.append(part)
        curr=end+1
    if curr!=total:
        return False
    temp=cache/(name+'.assembled')
    with temp.open('wb') as stream,prefix.open('rb') as first:
        stream.write(first.read(13023600))
        for part in used:
            with part.open('rb') as f:
                shutil.copyfileobj(f,stream)
    assert temp.stat().st_size==total
    with gzip.open(temp,'rb') as stream:
        while stream.read(1024*1024):
            pass
    temp.replace(final)
    (cache.parent/'range_assembly.log').write_text(
        f'{name}: 13,023,600-byte existing source prefix plus {", ".join(p.name for p in used)}. '
        f'HTTP 206 ranges, total {total} bytes, gzip CRC passed.\n',encoding='utf-8')
    return True


def manifest(repo):
    root=repo/'outputs/biological_reference_validation_20261121'
    out=root/'malignant_followup'
    cache=out/'references'
    assemble(cache)
    result=[]
    platform=cache/'GPL13607_platform_table.soft.gz'
    if not platform.is_file():
        source=cache/'GPL13607_family.soft.gz'
        if not source.is_file():
            source=cache/'GPL13607_family.soft.gz.partial'
        if source.is_file():
            with gzip.open(source,'rb') as stream:
                for line in stream:
                    if line.startswith(b'!platform_table_begin'):
                        records=[line]
                        break
                else:
                    raise ValueError('GPL13607 platform begin missing')
                for line in stream:
                    records.append(line)
                    if line.startswith(b'!platform_table_end'):
                        break
                assert len(records)==62979 and records[-1].startswith(b'!platform_table_end')
            platform.write_bytes(gzip.compress(b''.join(records),mtime=0))
    if platform.is_file():
        result.append((f'{FTP}/{STUDIES["GPL13607_family.soft.gz"]}/GPL13607_family.soft.gz',
                       platform.relative_to(repo).as_posix(),platform.stat().st_size,sha(platform),
                       datetime.fromtimestamp(platform.stat().st_mtime,timezone.utc).isoformat(),
                       'EXTRACTED_COMPLETE_PLATFORM_TABLE_62976_FEATURES'))
    for name,subpath in STUDIES.items():
        url=f'{FTP}/{subpath}/{name}'
        file=cache/name
        fallback={'GPL13607_family.soft.gz':'.partial','GSE59246_series_matrix.txt.gz':'.new'}.get(name)
        if not file.is_file() and fallback:
            file=cache/(name+fallback)
        status='COMPLETE' if file.name==name and file.is_file() else 'PARTIAL_OR_UNAVAILABLE'
        if name=='GPL13607_family.soft.gz' and file.name.endswith('.partial') and file.is_file():
            status='COMPLETE_PLATFORM_TABLE_IN_PARTIAL_FAMILY_SOFT'
        result.append((url,str(file.relative_to(repo)),file.stat().st_size if file.is_file() else None,
                       sha(file) if file.is_file() else '',
                       datetime.fromtimestamp(file.stat().st_mtime,timezone.utc).isoformat() if file.is_file() else '',status))
    old=pd.read_csv(root/'02_REFERENCE_PROVENANCE.tsv',sep='\t')
    for row in old.loc[old.reference_id.eq('GSE3893')].dropna(subset=['path']).itertuples():
        p=root/row.path
        if p.is_file():
            assert sha(p)==row.sha256
            result.append((row.url,p.relative_to(repo).as_posix(),p.stat().st_size,row.sha256,row.date_utc,'REUSED_VERIFIED_CACHE'))
    extra=[root/'data'/name for name in ('target_states.parquet','state_expression_Nuclear.npz','target_programmes.csv')]
    extra.append(repo/'SUBMISSION_FINAL/outputs/Figures_124_unified_trajectories_20261025/figure4/source_data/Reactome_2022.gmt')
    for p in extra:
        result.append(('local frozen source',p.relative_to(repo).as_posix(),p.stat().st_size,sha(p),
                       datetime.fromtimestamp(p.stat().st_mtime,timezone.utc).isoformat(),'FROZEN_INPUT'))
    pd.DataFrame(result,columns=['source','path','bytes','sha256','file_mtime_utc','status']).to_csv(out/'source_manifest.tsv',sep='\t',index=False)


if __name__=='__main__':
    manifest(Path(sys.argv[1]).resolve())
