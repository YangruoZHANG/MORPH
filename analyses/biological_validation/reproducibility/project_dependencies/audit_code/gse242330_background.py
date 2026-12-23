"""Single cached-raw pass for a fixed matched-background sensitivity analysis."""
from pathlib import Path
import sys,gzip,tarfile,csv,json,hashlib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr,kendalltau
from scipy.spatial.distance import cdist
from openpyxl import load_workbook
OUT=Path(__file__).resolve().parent;BASE=OUT.parents[1]/'outputs/biological_reference_validation_20261121'
sys.path.insert(0,str(BASE/'next_validation/scripts'))
from external_transfer import get_tags,STAGES
LOCK=json.loads((OUT/'BACKGROUND_CONTROL_LOCK.json').read_text())
TARGET=['MZB1','PRDM1','TNFRSF17','DERL3','SLAMF7','FAM46C']

def main():
    refs=BASE/'next_validation/references';book=load_workbook(refs/'GSE242330_SampleTag.xlsx',read_only=True,data_only=True)
    values=[];detect=[];allcounts=[];numbers=[];names_by_rep=[]
    with tarfile.open(refs/'GSE242330_RAW.tar') as tar:
        for rep,gsm in enumerate(['GSM7758185','GSM7758186'],1):
            tags,_=get_tags(book,rep)
            with gzip.open(tar.extractfile(f'{gsm}_NPCD_rep{rep}_RSEC_ReadsPerCell.csv.gz'),'rt',encoding='utf-8') as f:
                for line in f:
                    if line.startswith('Cell_Index,'):break
                genes=next(csv.reader([line]))[1:]
                names_by_rep.append(genes)
                pool=np.zeros((4,len(genes)),dtype=np.int64);det=pool.copy();n=np.zeros(4,dtype=np.int64)
                for line in f:
                    cell,counts=line.split(',',1);stage=tags.get(int(cell),(None,None))[0]
                    if stage not in STAGES:continue
                    a=np.fromstring(counts,dtype=np.int64,sep=',')
                    if a.sum()==0:continue
                    k=STAGES.index(stage);pool[k]+=a;det[k]+=a>0;n[k]+=1
            values.append(np.log1p(1e6*pool/pool.sum(1,keepdims=True)));detect.append(det);numbers.append(n);allcounts.append(pool)
            print('All-gene raw aggregation profile',rep,'cells',sum(n),'genes',len(genes),flush=True)
    book.close()
    # Feature rosters can differ across experimental profiles. Preserve each
    # profile's complete library denominator, then align symbols for matching.
    common=set(names_by_rep[0]).intersection(names_by_rep[1]);names=[g for g in names_by_rep[0] if g in common]
    for rep in range(2):
        ix=pd.Index(names_by_rep[rep]).get_indexer(names)
        values[rep]=values[rep][:,ix];detect[rep]=detect[rep][:,ix]
    x=np.vstack(values);det=np.vstack(detect).sum(0)/np.concatenate(numbers).sum();mean=x.mean(0)
    # Row names are original assay symbols; only the six agreed aliases are used.
    idx=np.array([names.index(g) for g in TARGET]);eligible=np.array([i for i,g in enumerate(names) if g not in TARGET and x[:,i].std()>0])
    feats=np.column_stack([mean,det]);sd=feats[eligible].std(0);feats=(feats-feats[eligible].mean(0))/sd
    dist=cdist(feats[idx],feats[eligible]);pools=eligible[np.argsort(dist,axis=1,kind='stable')[:,:LOCK['candidate_pool_per_marker']]]
    correlation=np.corrcoef(x[:,idx],rowvar=False);target_corr=correlation[np.triu_indices(6,1)].mean()
    rng=np.random.default_rng(LOCK['seed']);draws=[]
    target_scores=np.stack(values)[:,:,idx].mean(2)
    for k in range(LOCK['attempts']):
        chosen=np.array([rng.choice(pool) for pool in pools]);unique=len(set(chosen))==6
        detgap=np.abs(det[chosen]-det[idx]).max()
        cor=np.corrcoef(x[:,chosen],rowvar=False)[np.triu_indices(6,1)].mean()
        accepted=unique and detgap<=.1 and abs(cor-target_corr)<=.1
        for rep in range(2):
            v=values[rep][:,chosen].mean(1)
            draws.append(dict(draw=k,profile=rep+1,genes=';'.join(np.array(names)[chosen]),accepted=accepted,unique=unique,max_detection_difference=detgap,mean_gene_correlation=cor,target_mean_gene_correlation=target_corr,rho=spearmanr(np.arange(4),v).statistic,kendall=kendalltau(np.arange(4),v).statistic,endpoint_delta=v[3]-v[0],all_positive_adjacent=bool((np.diff(v)>0).all())))
    d=pd.DataFrame(draws);d.to_csv(OUT/'gse242330_matched_background_all_attempts.csv',index=False)
    summaries=[]
    for rep in range(2):
        z=d[(d.profile==rep+1)&d.accepted];t=target_scores[rep]
        summaries.append(dict(profile=rep+1,n_attempts=LOCK['attempts'],n_accepted=len(z),target_endpoint=t[3]-t[0],target_rho=1.,background_endpoint_median=z.endpoint_delta.median(),background_endpoint_q025=z.endpoint_delta.quantile(.025),background_endpoint_q975=z.endpoint_delta.quantile(.975),background_monotonic_fraction=z.all_positive_adjacent.mean(),empirical_endpoint_p=(1+int((z.endpoint_delta>=t[3]-t[0]).sum()))/(1+len(z)) if len(z) else np.nan,status='EXPLORATORY_MATCHED_BASELINE' if len(z) else 'NOT_RUN_NO_ACCEPTED_SETS'))
    pd.DataFrame(summaries).to_csv(OUT/'gse242330_matched_background_summary.csv',index=False)
    pd.DataFrame(dict(gene=names,mean_eight_stage_lnCPM=mean,detection_fraction=det,is_target=np.isin(names,TARGET))).to_csv(OUT/'gse242330_background_gene_features.csv',index=False)
    print(pd.DataFrame(summaries).to_string(index=False),flush=True)

if __name__=='__main__':main()
