"""Development comparison of a specific normalization inconsistency.

Two existing draws per simulator condition, never selected on performance.
Full counts and an independently assigned four-fold capture-depth stress.
Truth enters only the unchanged scorer after both methods have finished.
This is development evidence, not a final independent acceptance test.
"""
import os,sys,json,importlib.util
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='2'
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
for p in ['algorithm/validation','algorithm/experimental']:sys.path.insert(0,str(ROOT/p))
import numpy as np
import pandas as pd
from scipy import sparse
import anndata as ad
from scipy.stats import spearmanr
from sklearn.metrics import adjusted_rand_score
import score_current_constructor_with_original_metrics_20261024 as S
import count_aware_program_estimator_v33_20261024 as B
EVIDENCE_CHECK=os.environ.get('NICHEFOREST_COUNT_EVIDENCE')=='1'
if EVIDENCE_CHECK:import count_evidence_state_estimator_v37_20261024 as B
from program_consistent_parent_v29_20261024 import reconstruct
OUT=ROOT/'outputs/Count_aware_program_revision_v33_20261024/development'
if EVIDENCE_CHECK:OUT=ROOT/'outputs/Count_evidence_state_revision_v37_20261024/development'
INPUT=ROOT/'outputs/Local_state_geometry_v31_20261024/independent_simulation'
PROTOCOL={'role':'Mechanism-driven development, not a publication acceptance test.',
          'data':'First2 existing draws per each of12 original simulator conditions, deterministic seed ordering. Full data plus cell-wise binomial thinning with probability .25 or1 assigned independently of truth. Counts remain integer, no spatial coordinates changed.',
          'change':'Only raw-log HVG/PCA program features replaced by theta100 Pearson residual HVG/PCA. Original k2..6, silhouette/stability,20featurebootstraps, KMeans initializations, complexity.1 and v29parent rule retained.',
          'unchanged':'Same input/source/graph/h/support in each paired old/new comparison. Roots and score functions unchanged. Program labels may genuinely change, so branch ARI is measured rather than asserted invariant.',
          'metrics':'All original scorer outputs, state-edgeF1, branchARI, PT, coverage. Additional within-dataset full-versus-thinned program-label ARI reports technical robustness. No success/failure decision selected from these data.'}

def main():
    if EVIDENCE_CHECK:
        PROTOCOL['change']='Count-aware stable proposal followed by the fixed K1 versus proposed-K negative-binomial plug-in BIC safeguard. Parent objective unchanged. No new decision threshold.'
        PROTOCOL['interpretation']='Program-label ARI is reported as the existing scorer diagnostic, not evidence that expression states are fate branches. This is reused development data, not independent acceptance.'
    OUT.mkdir(parents=True,exist_ok=True);(OUT/'PROTOCOL.json').write_text(json.dumps(PROTOCOL,indent=2));cases={}
    for p in INPUT.glob('*/EXACT_COUNTS_AND_TRUTH.h5ad'):
        condition=p.parent.name.rsplit('_',1)[0];cases.setdefault(condition,[]).append(p)
    chosen=[p for condition,paths in sorted(cases.items()) for p in sorted(paths,key=lambda p:int(p.parent.name.rsplit('_',1)[1]))[:2]]
    assert len(chosen)==24
    rows=[];robust=[]
    for file in chosen:
        a=ad.read_h5ad(file);condition=str(a.uns['condition']);seed=int(file.parent.name.rsplit('_',1)[1]);dest=OUT/file.parent.name;dest.mkdir(exist_ok=True)
        if (dest/'SCORES.csv').exists():
            rows+=pd.read_csv(dest/'SCORES.csv').to_dict('records')
            if (dest/'PARTITION_STABILITY.csv').exists():robust+=pd.read_csv(dest/'PARTITION_STABILITY.csv').to_dict('records')
            continue
        original=a.X.toarray() if sparse.issparse(a.X) else np.asarray(a.X);seeds=[int(a.obs_names.get_loc(s)) for s in S.roots_from_truth(a)];truth=S.truth_context(a,list(map(str,a.uns['roots'])),seeds);names=a.obs_names.astype(str)
        all_labels={};case_rows=[]
        for mode in ['full','depth_stress']:
            counts=original.copy()
            if mode=='depth_stress':
                rng=np.random.default_rng(seed+80000);factor=np.where(rng.random(a.n_obs)<.5,.25,1.)
                counts=rng.binomial(counts.astype(int),factor[:,None]).astype(float)
                pd.DataFrame({'cell_name':names,'capture_probability':factor}).to_csv(dest/'EXACT_DEPTH_STRESS.csv',index=False)
            graph,pc=S.candidate(counts,a.obsm['spatial'],np.repeat('unknown',a.n_obs));supports=S.supports(graph,seeds)
            results={m:{'nodes':[],'edges':[],'backbone':[]} for m in ['RawLog_Programs','CountAware_Programs']}
            for j,item in enumerate(supports):
                rid=f'R{j}';f=S.constructors(graph,item);ids=f['nodes']
                for method,estimator in [('RawLog_Programs',S.BRANCH),('CountAware_Programs',B)]:
                    labels,audit=estimator.stable_hvg_kmeans(counts,list(map(int,ids)),complexity_penalty=.1)
                    program=np.array([labels[int(i)] for i in ids]);p,record=reconstruct(graph[ids][:,ids],f['h'],f['parent_local'],ids,program)
                    all_labels[mode,rid,method]=dict(zip(ids,program));rr=results[method]
                    pd.DataFrame(audit).to_csv(dest/f'{mode}_{rid}_{method}_PROGRAM_AUDIT.csv',index=False)
                    for node,tau in zip(ids,f['tau']):rr['nodes'].append({'root_id':rid,'node_id':int(node),'unit_id':str(names[node]),'branch_id':rid+'_'+labels[int(node)],'pseudotime':float(tau),'is_root':int(node)==seeds[j]})
                    for v,u in enumerate(p):
                        if u<0:continue
                        x,y=int(ids[u]),int(ids[v]);rr['edges'].append({'root_id':rid,'source':x,'target':y,'source_name':str(names[x]),'target_name':str(names[y])})
                        if labels[x]!=labels[y]:rr['backbone'].append({'root_id':rid,'source_state':labels[x],'target_state':labels[y]})
            for method,result in results.items():
                for kind in result:result[kind]=pd.DataFrame(result[kind],columns={'nodes':['root_id','node_id','unit_id','branch_id','pseudotime','is_root'],'edges':['root_id','source','target','source_name','target_name'],'backbone':['root_id','source_state','target_state']}[kind])
                folder=dest/mode/method;folder.mkdir(parents=True,exist_ok=True)
                for kind,value in result.items():value.to_csv(folder/(kind.upper()+'.csv'),index=False)
                metrics=S.Q.t0_metrics(condition,method,result,truth);metrics.to_csv(folder/'UNCHANGED_ORIGINAL_SCORER.csv',index=False);r=metrics.loc[metrics.root_id.eq('ALL')].iloc[0]
                case_rows.append({'condition':condition,'seed':seed,'mode':mode,'method':method,'fine_edge_F1':r.fine_edge_F1,'branch_ARI_rootwise':r.branch_ARI_rootwise,'pseudotime_spearman':r.pseudotime_spearman,'coverage':result['nodes'].unit_id.nunique()/a.n_obs})
            print(condition,seed,mode,'paired reconstruction scored',flush=True)
        case_robust=[]
        for j in range(len(seeds)):
            rid=f'R{j}'
            for method in ['RawLog_Programs','CountAware_Programs']:
                old=all_labels['full',rid,method];new=all_labels['depth_stress',rid,method];common=sorted(set(old)&set(new))
                case_robust.append({'condition':condition,'seed':seed,'root_id':rid,'method':method,'n_common_cells':len(common),'full_vs_depth_stress_program_ARI':adjusted_rand_score([old[i] for i in common],[new[i] for i in common])})
        pd.DataFrame(case_rows).to_csv(dest/'SCORES.csv',index=False);pd.DataFrame(case_robust).to_csv(dest/'PARTITION_STABILITY.csv',index=False)
        rows+=case_rows;robust+=case_robust;pd.DataFrame(rows).to_csv(OUT/'ALL_SCORES.partial.csv',index=False)
    df=pd.DataFrame(rows);df.to_csv(OUT/'ALL_SCORES.csv',index=False);pd.DataFrame(robust).to_csv(OUT/'PARTITION_STABILITY.csv',index=False)
    effects=[]
    for mode in ['full','depth_stress']:
        for metric in ['fine_edge_F1','branch_ARI_rootwise','pseudotime_spearman','coverage']:
            p=df.loc[df['mode'].eq(mode)].pivot(index=['condition','seed'],columns='method',values=metric);gain=p.CountAware_Programs-p.RawLog_Programs
            effects.append({'mode':mode,'metric':metric,'mean_gain':gain.mean(),'worst_condition_gain':gain.groupby(level='condition').mean().min(),'n_datasets':len(gain)})
    pd.DataFrame(effects).to_csv(OUT/'DEVELOPMENT_EFFECTS.csv',index=False);print(pd.DataFrame(effects).to_string(index=False),flush=True)

if __name__=='__main__':main()
