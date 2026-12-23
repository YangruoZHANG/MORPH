from fetch_references import fetch,D,O
import json,concurrent.futures
record=json.loads((D/'caf_sorted_bulk.response').read_text(encoding='utf-8'))
urls={f['name']:f['download_url'] for f in record['files']}
if __name__=='__main__':
 with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:rows=list(pool.map(fetch,urls.items()))
 (O/'CAF_SORTED_BULK_DOWNLOAD_LOG.json').write_text(json.dumps(rows,indent=2),encoding='utf-8');print(json.dumps(rows,indent=2))
