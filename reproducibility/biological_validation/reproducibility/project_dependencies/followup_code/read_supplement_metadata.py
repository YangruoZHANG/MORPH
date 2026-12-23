from common import *
sys.path.insert(0,str(O/'vendor'))
from pypdf import PdfReader
import re,io
def main():
 rows=[]
 for p in (O/'references').glob('janesick*MOESM*.response'):
  if p.read_bytes()[:4]!=b'%PDF':continue
  doc=PdfReader(io.BytesIO(p.read_bytes()));text=[]
  for i,page in enumerate(doc.pages):
   t=page.extract_text() or '';text.append(f'\n## Page {i+1}\n'+t)
   for word in ['PAM50','ER+','HER2','PR−','T2N1M0','Life Sciences','Sample #1']:
    for m in re.finditer(re.escape(word),t,re.I):rows.append(dict(source=p.name,page=i+1,query=word,context=t[max(m.start()-150,0):m.end()+220].replace('\n',' ')))
  (O/'references'/(p.stem+'_extracted_text.md')).write_text('\n'.join(text),encoding='utf-8')
 save(rows,'source_tumour_supplement_keyword_hits.csv');print('source supplement hits',len(rows),'PAM50',sum(r['query']=='PAM50' for r in rows))
if __name__=='__main__':main()
