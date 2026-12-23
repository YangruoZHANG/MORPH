"""Download the exact public source molecule table with official MD5 check."""
from pathlib import Path
import urllib.request,hashlib,json,time,shutil
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'data/external_prior_knowledge/breast_original_study_reference'
NAME='xe1_transcripts.csv.gz'
URL='https://zenodo.org/records/10076046/files/'+NAME+'?download=1'
MD5='67f59ab12c611e3e208e1710db0f2856'

def digest(path):
 h=hashlib.md5()
 with path.open('rb') as f:
  for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
 return h.hexdigest()

def main():
 OUT.mkdir(parents=True,exist_ok=True);target=OUT/NAME;part=OUT/(NAME+'.part')
 if target.exists():
  assert digest(target)==MD5,'Existing source file checksum mismatch; preserved without overwrite.'
  print('Existing exact public molecule table verified',flush=True);return
 assert shutil.disk_usage(OUT).free>3*1024**3,'At least3GiB free space required.'
 start=part.stat().st_size if part.exists() else 0;headers={'User-Agent':'NicheForest-source-audit/1.0'}
 if start:headers['Range']=f'bytes={start}-'
 with urllib.request.urlopen(urllib.request.Request(URL,headers=headers),timeout=90) as response:
  if start and response.status!=206:raise RuntimeError('Server did not honor resume; partial source preserved.')
  last=time.monotonic();size=start
  with part.open('ab' if start else 'xb') as stream:
   while True:
    block=response.read(4*1024*1024)
    if not block:break
    stream.write(block);size+=len(block)
    if time.monotonic()-last>15:print('Public molecule source downloaded MiB',round(size/1024**2,1),flush=True);last=time.monotonic()
 assert digest(part)==MD5,'Downloaded checksum mismatch; partial source preserved, not used.'
 assert not target.exists();part.rename(target)
 manifest={'source_record':'https://zenodo.org/records/10076046','url':URL,'filename':NAME,'size_bytes':target.stat().st_size,'official_md5':MD5,'verified_md5':digest(target),'scope':'Original same-section source molecules, not a new sample. Nuclear assignment is an orthogonal segmentation sensitivity, not automatic correction or cell-lineage proof.'}
 (OUT/'VERIFIED_ORIGINAL_MOLECULE_SOURCE.json').write_text(json.dumps(manifest,indent=2));print('MD5-verified original molecule table',manifest,flush=True)

if __name__=='__main__':main()
