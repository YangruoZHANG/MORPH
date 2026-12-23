"""Bounded8-way exact HTTP ranges; official checksum before quantitative use."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import urllib.request,hashlib,json,time,shutil,psutil
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'data/external_prior_knowledge/breast_original_study_reference'
NAME='xe1_transcripts.csv.gz';TOTAL=1416091672;BLOCK=32*1024*1024
URL='https://zenodo.org/records/10076046/files/'+NAME+'?download=1'
MD5='67f59ab12c611e3e208e1710db0f2856'

def digest(path):
 h=hashlib.md5()
 with path.open('rb') as f:
  for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
 return h.hexdigest()

def fetch(index):
 start=index*BLOCK;end=min(TOTAL,(index+1)*BLOCK)-1;dest=OUT/'xe1_transcript_download_ranges'/f'{index:04d}.bin';length=end-start+1
 for attempt in range(4):
  current=dest.stat().st_size if dest.exists() else 0
  if current==length:return index,current
  if current>length:raise RuntimeError('Oversized range file preserved; no overwrite.')
  begin=start+current
  try:
   req=urllib.request.Request(URL,headers={'User-Agent':'NicheForest-source-audit/1.0','Range':f'bytes={begin}-{end}'})
   with urllib.request.urlopen(req,timeout=90) as response:
    expected=f'bytes {begin}-{end}/{TOTAL}'
    if response.status!=206 or response.headers.get('Content-Range')!=expected:raise RuntimeError('Server did not return the exact requested range.')
    with dest.open('ab' if current else 'xb') as f:
     remaining=length-current
     while remaining:
      b=response.read(min(1024*1024,remaining))
      if not b:raise IOError('Incomplete source range.')
      f.write(b);remaining-=len(b)
   if dest.stat().st_size!=length:raise IOError('Range size mismatch.')
   return index,length
  except Exception:
   if attempt==3:raise
   time.sleep(min(5*2**attempt,40))

def main():
 OUT.mkdir(parents=True,exist_ok=True);target=OUT/NAME
 if target.exists():assert digest(target)==MD5;print('Existing source checksum verified',flush=True);return
 assert shutil.disk_usage(OUT).free>4*1024**3
 # Stop only this task's obsolete sequential downloader; preserve its partial
 # bytes. Never enumerate or terminate unrelated user Python sessions.
 for p in psutil.process_iter(['pid','cmdline','cwd']):
  try:
   cmd=p.info['cmdline'] or [];cwd=p.info['cwd']
   if len(cmd)>1 and Path(cmd[1]).name=='fetch_original_molecule_table_v46_20261024.py' and cwd and Path(cwd).resolve()==ROOT:
    print('Stopping owned sequential downloader; partial file retained',p.pid,flush=True);p.terminate();p.wait(timeout=10)
  except (psutil.NoSuchProcess,psutil.AccessDenied):continue
 ranges=OUT/'xe1_transcript_download_ranges';ranges.mkdir(exist_ok=True);count=(TOTAL+BLOCK-1)//BLOCK;done=0
 with ThreadPoolExecutor(max_workers=8) as pool:
  futures=[pool.submit(fetch,i) for i in range(count)]
  for f in as_completed(futures):
   index,size=f.result();done+=1;print('Verified-size source ranges completed',done,'/',count,'range',index,flush=True)
 combined=OUT/(NAME+'.parallel.part');assert not combined.exists(),'Existing assembly preserved.'
 with combined.open('xb') as output:
  for i in range(count):
   with (ranges/f'{i:04d}.bin').open('rb') as source:shutil.copyfileobj(source,output,8*1024*1024)
 assert combined.stat().st_size==TOTAL and digest(combined)==MD5,'Official checksum failed; do not use.'
 assert not target.exists();combined.rename(target)
 manifest={'source_record':'https://zenodo.org/records/10076046','url':URL,'filename':NAME,'size_bytes':TOTAL,'official_md5':MD5,'verified_md5':MD5,'scope':'Original same-section source molecules, not a new sample. Exact range assembly verified against official whole-file MD5. Nuclear localization is a sensitivity audit, not automatic correction or lineage proof.'}
 (OUT/'VERIFIED_ORIGINAL_MOLECULE_SOURCE.json').write_text(json.dumps(manifest,indent=2));print('COMPLETE official whole-file MD5 verified',flush=True)

if __name__=='__main__':main()
