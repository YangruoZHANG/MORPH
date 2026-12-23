from fetch_references import fetch,D,O
import json,concurrent.futures
from bs4 import BeautifulSoup
urls={
 'caf_classification_zenodo':'https://zenodo.org/api/records/7540604',
 'caf_classification_zenodo_raw':'https://zenodo.org/api/records/5769017',
 'caf_sorted_bulk':'https://api.figshare.com/v2/articles/21591351',
 'caf_bulk_clinical':'https://api.figshare.com/v2/articles/21591429',
 'caf_plasticity_atlas':'https://api.figshare.com/v2/articles/25092977',
 'caf_plasticity_atlas_zenodo':'https://zenodo.org/api/records/10809335',
 'caf_original_scRNA':'https://api.figshare.com/v2/articles/20348712',
 'tokura_figshare_portal':'https://aacr.figshare.com/search?q=Single-Cell%20Transcriptome%20Profiling',
 'caf_biostudies':'https://www.ebi.ac.uk/biostudies/api/v1/studies/E-MTAB-10607',
}
for paper in ['caf_classification','caf_plasticity','janesick_published']:
 soup=BeautifulSoup((D/(paper+'.response')).read_bytes(),'html.parser')
 for i,a in enumerate(soup.find_all('a',href=True)):
  h=a['href']
  if '/MOESM' in h or '_MOESM' in h:
   if any(k in h.lower() for k in ['.csv','.xlsx','.pdf']):urls[paper+'_MOESM_'+str(i)]=h if h.startswith('http') else 'https://www.nature.com'+h
if __name__=='__main__':
 with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:rows=list(pool.map(fetch,urls.items()))
 (O/'DISCOVERED_SOURCES_LOG.json').write_text(json.dumps(rows,indent=2),encoding='utf-8');print(json.dumps(rows,indent=2))
