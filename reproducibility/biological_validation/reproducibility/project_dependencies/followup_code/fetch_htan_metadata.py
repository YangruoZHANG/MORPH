from fetch_references import fetch,D,O
import requests,json
url='https://zenodo.org/api/records/21539847'
r=requests.get(url,timeout=45);(D/'HTAN_record.json').write_bytes(r.content);r.raise_for_status();meta=r.json();rows=[]
for f in meta['files']:
 if 'meta.data' in f['key']:
  rows.append(fetch(('HTAN_metadata.csv',f['links']['self'])))
(O/'HTAN_METADATA_DOWNLOAD_LOG.json').write_text(json.dumps(rows,indent=2),encoding='utf-8');print(json.dumps(rows,indent=2))
