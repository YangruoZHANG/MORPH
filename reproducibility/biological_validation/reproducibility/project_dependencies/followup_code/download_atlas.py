"""Resume official atlas archive into NEW output, preserving earlier partial files."""
from common import *
import shutil,subprocess,tarfile,datetime
O.joinpath('references').mkdir(exist_ok=True)
name='GSE176078_Wu_etal_2021_BRCA_scRNASeq.tar.gz';old=B/'data/external_references'/name;dest=O/'references'/name
if not dest.exists():
 candidates=[p for p in [old,Path(str(old)+'.partial'),Path(str(old)+'.retry')] if p.exists()]
 if candidates:shutil.copyfile(max(candidates,key=lambda p:p.stat().st_size),dest)
url='https://ftp.ncbi.nlm.nih.gov/geo/series/GSE176nnn/GSE176078/suppl/'+name
before=dest.stat().st_size if dest.exists() else 0
cmd=['curl.exe','-fL','--retry','2','--connect-timeout','15','--max-time','600','--speed-time','30','--speed-limit','1024','-C','-','-o',str(dest),url]
r=subprocess.run(cmd,capture_output=True,text=True)
(O/'references/atlas_curl_stdout.txt').write_text(r.stdout,encoding='utf-8');(O/'references/atlas_curl_stderr.txt').write_text(r.stderr,encoding='utf-8')
record=dict(url=url,time_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),command=cmd,returncode=r.returncode,previous_bytes=before,bytes=dest.stat().st_size if dest.exists() else 0)
if dest.exists():
 record['sha256']=sha(dest)
 try:
  with tarfile.open(dest,'r:gz') as t:
   members=t.getmembers();record['archive_readable']=True
   save([dict(name=m.name,size=m.size) for m in members],'atlas_archive_members.csv')
   # Only small author annotations/metadata are extracted here; no path traversal.
   for m in members:
    if m.isfile() and m.size<40_000_000 and any(k in m.name.lower() for k in ['metadata','meta_data','annotation']):
     p=O/'references'/Path(m.name).name;p.write_bytes(t.extractfile(m).read())
 except Exception as e:record.update(archive_readable=False,archive_error=repr(e))
(O/'ATLAS_DOWNLOAD_RECEIPT.json').write_text(json.dumps(record,indent=2),encoding='utf-8');print(json.dumps(record,indent=2))
