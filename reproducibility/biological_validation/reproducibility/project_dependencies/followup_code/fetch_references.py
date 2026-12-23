"""Retrieve official source pages and small metadata; retain status and content hashes."""
from pathlib import Path
import requests,hashlib,json,concurrent.futures,datetime
from bs4 import BeautifulSoup
O=Path(__file__).resolve().parent;D=O/'references';D.mkdir(exist_ok=True)
URLS={
 'zenodo':'https://zenodo.org/api/records/10076046',
 'janesick_preprint':'https://www.biorxiv.org/content/10.1101/2022.10.06.510405v2.full',
 'janesick_published':'https://www.nature.com/articles/s41467-023-43458-x',
 'bioproject':'https://www.ncbi.nlm.nih.gov/bioproject/PRJNA1017494',
 'wu_atlas_paper':'https://pmc.ncbi.nlm.nih.gov/articles/PMC9044823/',
 'tokura_paper':'https://aacrjournals.org/cancerres/article/82/18/3236/707442/Single-Cell-Transcriptome-Profiling-Reveals',
 'tokura_supplements':'https://aacr.figshare.com/search?q=CAN-22-0090',
 'broad_study':'https://singlecell.broadinstitute.org/single_cell/api/v1/studies/SCP1039',
 'broad_files':'https://singlecell.broadinstitute.org/single_cell/api/v1/studies/SCP1039/study_files',
 'wu_github':'https://api.github.com/repos/Swarbricklab-code/BrCa_cell_atlas/git/trees/main?recursive=1',
 'janesick_github':'https://api.github.com/repos/10XGenomics/janesick_nature_comms_2023_companion/git/trees/main?recursive=1',
 'caf_classification':'https://www.nature.com/articles/s41467-023-39762-1',
 'caf_plasticity':'https://www.nature.com/articles/s41467-024-47068-z',
}
for acc in ['GSE176078','GSE195861','GSE148673','GSE161529','GSE225600']:
 URLS[acc]='https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc='+acc
 URLS[acc+'_listing']=f'https://ftp.ncbi.nlm.nih.gov/geo/series/{acc[:-3]}nnn/{acc}/suppl/'
def fetch(item):
 name,url=item; dest=D/(name+'.response');start=datetime.datetime.now(datetime.timezone.utc).isoformat()
 try:
  r=requests.get(url,timeout=(12,45));dest.write_bytes(r.content)
  binary=r.content.startswith(b'%PDF') or r.content.startswith(b'PK') or r.content.startswith(b'\x1f\x8b')
  text=('[binary source preserved byte-for-byte in .response; not text-decoded]' if binary else BeautifulSoup(r.content,'html.parser').get_text('\n',strip=True) if 'html' in r.headers.get('Content-Type','') else r.content.decode(r.encoding or 'utf-8',errors='replace'))
  (D/(name+'.txt')).write_text(text,encoding='utf-8')
  return dict(name=name,url=url,resolved_url=r.url,http_status=r.status_code,time_utc=start,bytes=len(r.content),sha256=hashlib.sha256(r.content).hexdigest(),content_type=r.headers.get('Content-Type'),path=str(dest.relative_to(O)))
 except Exception as e:return dict(name=name,url=url,time_utc=start,error=repr(e),http_status=None)
if __name__=='__main__':
 with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:rows=list(pool.map(fetch,URLS.items()))
 (O/'REFERENCE_FETCH_LOG.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
 print(json.dumps(rows,indent=2))
