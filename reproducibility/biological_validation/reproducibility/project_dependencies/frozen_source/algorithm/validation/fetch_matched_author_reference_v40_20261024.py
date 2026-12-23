"""Obtain original-study reference/metadata, checksum before any inference."""
from pathlib import Path
import hashlib,json,urllib.request,time
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'data/external_prior_knowledge/breast_original_study_reference'
FILES=[('xe1_cells.csv.gz','5bbac58bb5edd91bc577603587b6d04e'),('Chromium_FFPE_Human_Breast_Cancer_Chromium_FFPE_Human_Breast_Cancer_count_sample_filtered_feature_bc_matrix.h5','8a1952451f6892dce1fc6f62461eaade')]

def main():
    OUT.mkdir(exist_ok=True,parents=True);records=[]
    for filename,expected in FILES:
        target=OUT/filename;url='https://zenodo.org/records/10076046/files/'+filename+'?download=1'
        if not target.exists():
            print('Downloading original-study file',filename,flush=True)
            request=urllib.request.Request(url,headers={'User-Agent':'NicheForest-original-study-verification/1.0'})
            with urllib.request.urlopen(request,timeout=120) as response,target.open('wb') as handle:
                while True:
                    block=response.read(1024*1024)
                    if not block:break
                    handle.write(block)
        digest=hashlib.md5(target.read_bytes()).hexdigest();assert digest==expected,(filename,digest,expected)
        records.append({'file':filename,'original_study_url':url,'md5':digest,'verified':True,'size_bytes':target.stat().st_size})
        print('Checksum verified',filename,flush=True)
    (OUT/'VERIFIED_SOURCE_MANIFEST.json').write_text(json.dumps({'scope':'Original same-study reference data and metadata. Does not create a new biological replicate or validate cell ancestry.','files':records},indent=2))

if __name__=='__main__':main()
