"""Download lawful OA XML and verified metadata; never bypass access controls."""
from pathlib import Path
import json,time,hashlib
import xml.etree.ElementTree as ET
import requests
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/End_to_end_method_audit_20261023/literature'
PAPERS=[
 ('CellRank2','10.1038/s41592-024-02303-9'),
 ('COMMOT','10.1038/s41592-022-01728-4'),
 ('TraSig','10.1186/s13059-022-02629-7'),
 ('PAGA','10.1186/s13059-019-1663-x'),
 ('Pearson_residuals','10.1186/s13059-021-02451-7'),
 ('Slingshot','10.1186/s12864-018-4772-0'),
 ('Original_breast_study','10.1038/s41467-023-43458-x'),
 ('Breast_single_cell_atlas','10.1038/s41588-021-00911-1'),
 ('Breast_B_cell_atlas','10.1038/s41467-021-22300-2'),
 ('Memory_T_cell_states','10.1016/j.cell.2018.10.038')]

def run():
 OUT.mkdir(exist_ok=True,parents=True);records=[]
 session=requests.Session();session.headers['User-Agent']='NicheForest-method-audit/1.0 (open-access research)'
 for key,doi in PAPERS:
  r={'key':key,'requested_doi':doi,'download_type':'none','full_text_verified':False}
  try:
   meta=session.get('https://www.ebi.ac.uk/europepmc/webservices/rest/search',params={'query':f'DOI:{doi}','format':'json'},timeout=40)
   meta.raise_for_status();items=meta.json()['resultList']['result'];assert items
   m=next(x for x in items if x.get('doi','').lower()==doi.lower());r.update(m)
   if m.get('isOpenAccess')=='Y' and m.get('pmcid'):
    url=f'https://www.ebi.ac.uk/europepmc/webservices/rest/{m["pmcid"]}/fullTextXML'
    response=session.get(url,timeout=40);response.raise_for_status()
    doc=ET.fromstring(response.content)
    title=' '.join(''.join(doc.find('.//article-title').itertext()).split())
    assert len(doc.findall('.//body//p'))>10
    dois=[x.text for x in doc.findall('.//article-id') if x.attrib.get('pub-id-type')=='doi']
    assert doi.lower() in [x.lower() for x in dois if x]
    path=OUT/(key+'.xml');path.write_bytes(response.content)
    r.update({'download_type':'open-access full-text XML (not PDF)','full_text_verified':True,'verified_title':title,'source_url':url,'sha256':hashlib.sha256(response.content).hexdigest(),'body_paragraphs':len(doc.findall('.//body//p'))})
   else:r['note']='Metadata only; no OA full-text downloaded'
  except Exception as e:r['error']=str(e)
  records.append(r);print(key,r.get('full_text_verified'),r.get('error',''),flush=True);time.sleep(.4)
 (OUT/'VERIFIED_SOURCE_MANIFEST.json').write_text(json.dumps(records,indent=2,ensure_ascii=False),encoding='utf-8')
 # Full texts remain available for source-grounded local reading.
 return records
if __name__=='__main__':run()
