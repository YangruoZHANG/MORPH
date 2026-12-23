"""Additional official metadata/supplement searches; no scoring in this module."""
from fetch_references import fetch,D,O
from bs4 import BeautifulSoup
import requests,json,concurrent.futures
urls={
 'biostudies_E-MTAB-8107':'https://www.ebi.ac.uk/biostudies/api/v1/studies/E-MTAB-8107',
 'biostudies_E-MTAB-8107_files':'https://www.ebi.ac.uk/biostudies/api/v1/studies/E-MTAB-8107/info',
 'janesick_author_readme':'https://raw.githubusercontent.com/10XGenomics/janesick_nature_comms_2023_companion/main/README.md',
 'wu_author_monocle':'https://raw.githubusercontent.com/Swarbricklab-code/BrCa_cell_atlas/main/monocle_analysis_stromal_cells/scoring_tuveson_CAF_signatures.R',
 'tokura_pdf':'https://aacrjournals.org/cancerres/article-pdf/doi/10.1158/0008-5472.CAN-22-0090/3180770/can-22-0090.pdf',
 'tokura_figshare_doi':'https://api.figshare.com/v2/articles?resource_doi=10.1158/0008-5472.CAN-22-0090',
 'tokura_publisher':'https://aacrjournals.org/cancerres/article/82/18/3236/707442/',
 'GSE243168_soft':'https://ftp.ncbi.nlm.nih.gov/geo/series/GSE243nnn/GSE243168/soft/GSE243168_family.soft.gz',
}
for acc in ['GSE148673','GSE161529','GSE225600']:
 urls[acc+'_soft']=f'https://ftp.ncbi.nlm.nih.gov/geo/series/{acc[:-3]}nnn/{acc}/soft/{acc}_family.soft.gz'
for paper in ['caf_classification','caf_plasticity','janesick_published']:
 p=D/(paper+'.response')
 if p.exists():
  soup=BeautifulSoup(p.read_bytes(),'html.parser')
  for i,a in enumerate(soup.find_all('a',href=True)):
   href=a['href']
   if 'static-content.springer-cdn.com' in href and any(x in href.lower() for x in ['.csv','.xlsx','.pdf']):urls[paper+'_supp_'+str(i)]=href
if __name__=='__main__':
 with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:rows=list(pool.map(fetch,urls.items()))
 try:
  r=requests.post('https://api.figshare.com/v2/articles/search',json={'search_for':'CAN-22-0090','limit':100},timeout=45);(D/'tokura_figshare_search.json').write_text(r.text,encoding='utf-8');rows.append(dict(name='tokura_figshare_search',url=r.url,http_status=r.status_code,bytes=len(r.content)))
 except Exception as e:rows.append(dict(name='tokura_figshare_search',error=repr(e)))
 (O/'REFERENCE_METADATA_FETCH_LOG.json').write_text(json.dumps(rows,indent=2),encoding='utf-8');print(json.dumps(rows,indent=2))
