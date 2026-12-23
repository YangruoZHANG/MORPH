"""Official HGNC/PubMed/Crossref metadata; no invented bibliography fields."""
from pathlib import Path
import requests,pandas as pd,json,re,concurrent.futures,xml.etree.ElementTree as ET,hashlib,datetime
O=Path(__file__).resolve().parents[1];R=O.parents[1];A=R/'outputs/biological_consistency_comprehensive_audit_20261125';B=R/'outputs/biological_reference_validation_20261121';D=O/'reproducibility/reference_sources';D.mkdir(parents=True,exist_ok=True)
def request(item):
 key,url=item
 try:
  r=requests.get(url,headers={'Accept':'application/json' if key.startswith('HGNC') else '*/*'},timeout=(15,60));(D/(key+'.response')).write_bytes(r.content);return dict(key=key,url=url,status=r.status_code,bytes=len(r.content),sha256=hashlib.sha256(r.content).hexdigest(),checked_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
 except Exception as e:return dict(key=key,url=url,error=repr(e))
def main():
 m=pd.read_csv(A/'02_marker_panel_provenance.csv').drop_duplicates('gene');m=m[m.gene.isin(['PCOLCE','FBLN1','MMP2','MMP1','MZB1','PRDM1','TNFRSF17','DERL3','SLAMF7','TENT5C','FASN','SCD','SQLE','SEC24A'])];datasets=pd.read_csv(A/'04_external_reference_metadata.csv');pmids=set()
 for v in m.citation_id.astype(str):pmids.update(re.findall(r'(?<![0-9])\d{7,8}(?![0-9])',v))
 for v in datasets.PMID.dropna().astype(str):pmids.update(re.findall(r'\d{7,8}',v))
 pmids.add('12962652')
 # GEO paper IDs for stage-resolved and other retained/not-run references come from actual cached SOFT.
 softpaths=[B/'next_validation/references/GSE242330_family.soft.gz',B/'next_validation/references/GSE269194_family.soft.gz']
 import gzip
 for p in softpaths:
  if p.exists():
   text=gzip.open(p,'rt',encoding='utf-8',errors='replace').read();pmids.update(re.findall(r'!Series_pubmed_id = (\d+)',text))
 urls={**{'HGNC_'+g:'https://rest.genenames.org/fetch/symbol/'+g for g in m.gene},'PUBMED':'https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pubmed&retmode=xml&id='+','.join(sorted(pmids)),'PLOS_FIGURES':'https://journals.plos.org/ploscompbiol/s/figures'}
 dois=['10.1172/jci.insight.124529','10.1038/s41467-020-15835-3','10.1038/s41588-021-00911-1','10.1038/s41467-023-43458-x']
 urls.update({'CROSSREF_'+str(i):'https://api.crossref.org/works/'+doi for i,doi in enumerate(dois)})
 with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:logs=list(pool.map(request,urls.items()))
 (D/'FETCH_LOG.json').write_text(json.dumps(logs,indent=2),encoding='utf-8')
 print('Metadata fetches',[(x['key'],x.get('status')) for x in logs],flush=True)
if __name__=='__main__':main()
