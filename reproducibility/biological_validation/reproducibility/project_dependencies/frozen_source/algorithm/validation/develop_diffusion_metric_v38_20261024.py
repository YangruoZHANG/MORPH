import os,sys,json
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='2'
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
for p in ['algorithm/experimental','algorithm/validation']:sys.path.insert(0,str(ROOT/p))
import numpy as np
import pandas as pd
import anndata as ad
from scipy import sparse
import score_current_constructor_with_original_metrics_20261024 as S
from density_corrected_diffusion_forest_v38_20261024 import reconstruct
DIRECT_ORDER=os.environ.get('NICHEFOREST_DIRECT_DIFFUSION_ORDER')=='1'
if DIRECT_ORDER:from root_diffusion_order_v49_20261024 import reconstruct
IN=ROOT/'outputs/Count_aware_program_revision_v33_20261024/development'
OUT=ROOT/'outputs/Density_corrected_diffusion_v38_20261024/development'
if DIRECT_ORDER:OUT=ROOT/'outputs/Direct_root_diffusion_order_v49_20261024/development'

def main():
    OUT.mkdir(exist_ok=True,parents=True);(OUT/'PROTOCOL.json').write_text(json.dumps({'role':'Same24 fixed development datasets, not fresh confirmation.','hypothesis':'Repeated fine-parent edits kept the same potentially density-sensitive point order. Test a different intrinsic order: density-normalized multiscale diffusion distance, then minimum root-to-cell geodesics.','protected':'Same raw counts, root IDs, candidates and support. No spatial-neighbor augmentation, radius, desired shape, marker/truth in fitting. Same v33 corrected state labels for an isolated constructor ablation.','settings':'Canonical density correction1,15nontrivial diffusion coordinates,discount.97from previous numerical budgets. No parameter search.','outputs':'Actual measured-cell parents and new intrinsic order. Original scorer unchanged. All failed outcomes retained.'},indent=2));rows=[]
    if DIRECT_ORDER:
        (OUT/'PROTOCOL.json').write_text(json.dumps({'role':'Same24 fixed development cases, not independent acceptance.','hypothesis':'Isolate the root-order estimator: original graph and candidate costs unchanged. Direct truncated diffusion-pseudotime distance from fixed roots, source-connected minimax envelope, shortest paths to order plateaus only, same local minimum original-cost parent objective.','settings':'15nontrivial modes matching the existing spectral/PCA budget, no density correction, edge-metric replacement, desired length or parameter sweep.','gene_state_scope':'Same recorded count-aware expression-state labels for both paired constructors. Expression states are not claimed to be terminal fates.','protected':'All original candidate edges, support cells and source IDs. Original scorer unchanged. Rootless or unreachable cells cause failure rather than silent deletion.','interpretation':'Ordinal state organization only. Not lineage tracing or physical migration.'},indent=2))
    for score in sorted(IN.glob('*/SCORES.csv')):
        folder=score.parent;dest=OUT/folder.name;dest.mkdir(exist_ok=True)
        if (dest/'SCORES.csv').exists():rows+=pd.read_csv(dest/'SCORES.csv').to_dict('records');continue
        a=ad.read_h5ad(ROOT/'outputs/Local_state_geometry_v31_20261024/independent_simulation'/folder.name/'EXACT_COUNTS_AND_TRUTH.h5ad');x=a.X.toarray() if sparse.issparse(a.X) else np.asarray(a.X);condition=str(a.uns['condition']);seed=int(folder.name.rsplit('_',1)[1]);seeds=[int(a.obs_names.get_loc(s)) for s in S.roots_from_truth(a)];g,pc=S.candidate(x,a.obsm['spatial'],np.repeat('unknown',a.n_obs));items=S.supports(g,seeds);result={'nodes':[],'edges':[],'backbone':[]}
        for j,item in enumerate(items):
            rid=f'R{j}';ids=item['nodes'];source=pd.Index(ids).get_indexer(item['seeds']);f=reconstruct(g[ids][:,ids],source,ids);reference=pd.read_csv(folder/'full/CountAware_Programs/NODES.csv');labels=reference.loc[reference.root_id.eq(rid)].set_index('node_id').branch_id.to_dict()
            for node,tau in zip(ids,f['tau']):result['nodes'].append({'root_id':rid,'node_id':int(node),'unit_id':str(a.obs_names[node]),'branch_id':labels[int(node)],'pseudotime':float(tau),'is_root':int(node)==seeds[j]})
            for v,u in enumerate(f['parent_local']):
                if u<0:continue
                s,t=int(ids[u]),int(ids[v]);result['edges'].append({'root_id':rid,'source':s,'target':t,'source_name':str(a.obs_names[s]),'target_name':str(a.obs_names[t])})
                if labels[s]!=labels[t]:result['backbone'].append({'root_id':rid,'source_state':labels[s],'target_state':labels[t]})
            (dest/f'{rid}_AUDIT.json').write_text(json.dumps(f['audit'],indent=2))
        for k in result:result[k]=pd.DataFrame(result[k],columns={'nodes':['root_id','node_id','unit_id','branch_id','pseudotime','is_root'],'edges':['root_id','source','target','source_name','target_name'],'backbone':['root_id','source_state','target_state']}[k]);result[k].to_csv(dest/(k.upper()+'.csv'),index=False)
        truth=S.truth_context(a,list(map(str,a.uns['roots'])),seeds);m=S.Q.t0_metrics(condition,'DensityCorrected_Diffusion',result,truth);m.to_csv(dest/'UNCHANGED_ORIGINAL_SCORER.csv',index=False);r=m.loc[m.root_id.eq('ALL')].iloc[0];row={'condition':condition,'seed':seed,'fine_edge_F1':r.fine_edge_F1,'branch_ARI_rootwise':r.branch_ARI_rootwise,'pseudotime_spearman':r.pseudotime_spearman,'coverage':result['nodes'].unit_id.nunique()/a.n_obs};pd.DataFrame([row]).to_csv(dest/'SCORES.csv',index=False);rows.append(row);pd.DataFrame(rows).to_csv(OUT/'ALL_SCORES.partial.csv',index=False);print(condition,seed,'intrinsic metric scored',flush=True)
    a=pd.DataFrame(rows);a.to_csv(OUT/'ALL_SCORES.csv',index=False);b=pd.read_csv(IN/'ALL_SCORES.csv');b=b.loc[b['mode'].eq('full')&b.method.eq('CountAware_Programs')];c=a.merge(b,on=['condition','seed'],suffixes=('_new','_old'));records=[]
    for key in ['fine_edge_F1','branch_ARI_rootwise','pseudotime_spearman','coverage']:
        gain=c[key+'_new']-c[key+'_old'];records.append({'metric':key,'mean_gain':gain.mean(),'worst_condition_gain':gain.groupby(c.condition).mean().min(),'n_datasets':len(c)})
    pd.DataFrame(records).to_csv(OUT/'DEVELOPMENT_EFFECTS.csv',index=False);print(pd.DataFrame(records).to_string(index=False),flush=True)

if __name__=='__main__':main()
