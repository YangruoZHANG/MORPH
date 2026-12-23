"""Bounded schema inspection only: no quantitative claims from partial data."""
import urllib.request,gzip,json,sys,time
URL='https://zenodo.org/records/10076046/files/xe1_transcripts.csv.gz?download=1'
headers={'User-Agent':'NicheForest-source-audit/1.0'}
if '--range-check' in sys.argv:headers['Range']='bytes=1048576-2097151'
request=urllib.request.Request(URL,headers=headers)
with urllib.request.urlopen(request,timeout=60) as response:
 if '--range-check' in sys.argv:
  start=time.monotonic();block=response.read(1048576)
  print(json.dumps({'status':response.status,'content_range':response.headers.get('Content-Range'),'content_length':response.headers.get('Content-Length'),'bytes_read':len(block),'read_seconds':time.monotonic()-start}));sys.exit(0)
 with gzip.GzipFile(fileobj=response) as stream:
  header=stream.readline().decode('utf-8').strip()
  rows=[stream.readline().decode('utf-8').strip() for _ in range(2)]
  print(json.dumps({'scope':'Partial schema inspection, not a verified quantitative dataset.','url':URL,'header':header,'first_rows':rows},indent=2))
