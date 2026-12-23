"""Full-cohort frozen-classifier depth sensitivity and descriptive markers.

The classifiers are fitted once to the recorded full-count partitions. Three
independent count-thinning experiments test assignment sensitivity, not new
biological replicates or a re-clustering benchmark. Marker summaries are
descriptive, not new post-selection enrichment p-values.
"""
import os,sys,json,math
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='2'
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'algorithm/experimental'))
import numpy as np
import pandas as pd
import anndata as ad
from scipy import sparse
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score
from count_aware_program_estimator_v33_20261024 import pearson
BASE=ROOT/'outputs/NicheForest_current_research_freeze_20261024'
OUT=ROOT/'outputs/Count_aware_program_revision_v33_20261024/real_depth_sensitivity'
PANELS={'STROMAL_REMODELLING':['LUM','POSTN','PCOLCE','FBLN1','MMP2','MMP1'],
        'NAIVE_B':['TCL1A','BANK1','MS4A1','CD19','CD79B'],
        'SECRETORY_B':['MZB1','PRDM1','TNFRSF17','DERL3','SLAMF7','TENT5C'],
        'LUMINAL':['FOXA1','GATA3','MLPH','AGR3','KRT8'],
        'BASAL':['KRT5','KRT14','KRT15','KRT6B'],
        'CYCLING':['MKI67','TOP2A','CENPF','PCLAF'],
        'EPITHELIAL_JUNCTION':['CLDN4','CEACAM6','KLF5']}

def features(x,kind,frequency=None):
    if kind=='RawLog':return np.log1p(x)
    if frequency is None:return pearson(x)
    d=np.maximum(x.sum(1),1);mu=d[:,None]*frequency[None,:]
    return np.clip((x-mu)/np.sqrt(np.maximum(mu+mu*mu/100,1e-8)),-np.sqrt(len(x)),np.sqrt(len(x)))

def fitted_classifier(x,labels,kind):
    matrix=features(x,kind);n_hvg=min(matrix.shape[1],max(10,int(math.ceil(2*math.sqrt(matrix.shape[1])))))
    genes=np.argsort(matrix.var(0),kind='mergesort')[-n_hvg:];scale=StandardScaler().fit(matrix[:,genes]);pc=PCA(min(10,len(x)-1,len(genes)),random_state=20260810).fit(scale.transform(matrix[:,genes]));z=pc.transform(scale.transform(matrix[:,genes]));names=np.unique(labels);centers=np.array([z[labels==q].mean(0) for q in names]);freq=x.sum(0)/max(x.sum(),1)
    def predict(new):
        z=pc.transform(scale.transform(features(new,kind,freq)[:,genes]));distance=np.sum((z[:,None,:]-centers[None,:,:])**2,axis=2);return names[np.argmin(distance,axis=1)]
    return predict

def main():
    OUT.mkdir(exist_ok=True,parents=True);raw=ad.read_h5ad(BASE/'data/BREAST_ORIGINAL_COUNTS.h5ad');obs=pd.read_csv(BASE/'data/MODEL_CELL_INPUT.csv');x=sparse.csr_matrix(raw.X)[obs.raw_row.to_numpy(int)];rows=[];markers=[];descriptive=[]
    protocol={'data':'Three full observed cohorts with fixed source IDs. Every full-data fitted cell evaluated, not an illustrative subsample.','fit':'Recorded raw-log and count-aware full-count state partitions. Recover their PCA/centroid classifiers once; verify full-count assignment matches. Then freeze all means, gene frequencies, scales, PCA and centroids.','stress':'3technical trials, random half of cells binomially thinned to25% of their measured molecules, other half unchanged. Seed202612800..802 independent of identity/state/markers. No extra biological samples.','outcomes':'Label-change fraction and partition ARI to the same full-count labels, reported for both classifiers. This tests frozen assignment sensitivity, not de-novo re-clustering or biological lineage accuracy.','markers':'Depth-normalized descriptive mean log-expression; no post-selection significance or causal claim.'}
    (OUT/'PROTOCOL.json').write_text(json.dumps(protocol,indent=2))
    for rid,identity in [('R0','Stromal'),('R1','B_cell'),('R2','Malignant_epithelial')]:
        old=pd.read_csv(ROOT/f'outputs/Real_program_consistency_v29_20261024/{rid}_{identity}/NODE_ASSIGNMENTS.csv');new=pd.read_csv(ROOT/f'outputs/Count_aware_program_revision_v33_20261024/real_data/{rid}_{identity}/NODE_ASSIGNMENTS.csv');np.testing.assert_array_equal(old.node_id,new.node_id);ids=old.node_id.to_numpy(int);counts=x[ids].toarray().astype(float)
        classifiers={};labelset={}
        for name,frame in [('RawLog',old),('CountAware',new)]:
            labels=frame.learned_expression_program.to_numpy();predict=fitted_classifier(counts,labels,name);match=float(np.mean(predict(counts)==labels));assert match>.999,'Cannot reconstruct a recorded fitted classifier accurately.'
            classifiers[name]=predict;labelset[name]=labels;descriptive.append({'root_id':rid,'identity':identity,'method':name,'full_label_recovery_fraction':match})
        for seed in [202612800,202612801,202612802]:
            rng=np.random.default_rng(seed);factor=np.where(rng.random(len(ids))<.5,.25,1.);thin=rng.binomial(counts.astype(int),factor[:,None]).astype(float)
            for name,predict in classifiers.items():
                pred=predict(thin);labels=labelset[name];rows.append({'root_id':rid,'identity':identity,'technical_seed':seed,'method':name,'n_original_cells':len(ids),'assignment_change_fraction':float(np.mean(pred!=labels)),'partition_ARI_to_original':adjusted_rand_score(labels,pred)})
        lib=np.maximum(counts.sum(1),1);norm=np.log1p(counts/lib[:,None]*np.median(lib))
        for panel,genes in PANELS.items():
            if (identity=='Stromal' and panel!='STROMAL_REMODELLING') or (identity=='B_cell' and panel not in ['NAIVE_B','SECRETORY_B']) or (identity=='Malignant_epithelial' and panel in ['STROMAL_REMODELLING','NAIVE_B','SECRETORY_B']):continue
            measured=[raw.var_names.get_loc(g) for g in genes if g in raw.var_names]
            score=norm[:,measured].mean(1)
            for label in np.unique(labelset['CountAware']):
                keep=labelset['CountAware']==label;markers.append({'root_id':rid,'identity':identity,'learned_state':label,'n_cells':int(keep.sum()),'panel':panel,'n_measured_genes':len(measured),'mean_depth_normalized_log_expression':float(score[keep].mean()),'mean_original_order':float(new.pseudotime.to_numpy()[keep].mean())})
        pd.DataFrame(rows).to_csv(OUT/'FROZEN_CLASSIFIER_DEPTH_SENSITIVITY.partial.csv',index=False);print(rid,'full-cohort depth assignment checks complete',flush=True)
    pd.DataFrame(rows).to_csv(OUT/'FROZEN_CLASSIFIER_DEPTH_SENSITIVITY.csv',index=False);pd.DataFrame(markers).to_csv(OUT/'DESCRIPTIVE_STATE_MARKER_PANELS.csv',index=False);pd.DataFrame(descriptive).to_csv(OUT/'CLASSIFIER_RECONSTRUCTION_CHECK.csv',index=False)
    print(pd.DataFrame(rows).groupby(['root_id','method'])[['assignment_change_fraction','partition_ARI_to_original']].mean().to_string(),flush=True)

if __name__=='__main__':main()
