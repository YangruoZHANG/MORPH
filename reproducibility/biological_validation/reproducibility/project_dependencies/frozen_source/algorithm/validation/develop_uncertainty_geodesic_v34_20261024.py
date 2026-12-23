"""Registered mechanism test on the same 24 development draws, not a holdout."""
import os,sys,json
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='2'
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
for p in ['algorithm/experimental','algorithm/validation']:sys.path.insert(0,str(ROOT/p))
import numpy as np
import pandas as pd
import anndata as ad
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.stats import rankdata
import score_current_constructor_with_original_metrics_20261024 as S
from uncertainty_joint_geodesic_v34_20261024 import reconstruct
COUNT_ONLY=os.environ.get('NICHEFOREST_DIRECTION_COUNT_ONLY')=='1'
if COUNT_ONLY:from count_only_directional_paths_v44_20261024 import reconstruct
IN=ROOT/'outputs/Count_aware_program_revision_v33_20261024/development'
OUT=ROOT/'outputs/Uncertainty_joint_geodesic_v34_20261024/development'
if COUNT_ONLY:OUT=ROOT/'outputs/Count_only_directional_paths_v44_20261024/development'

def boot_orders(counts,xy,items,seed):
    orders={j:[] for j in range(len(items))};rng=np.random.default_rng(seed+110000)
    for repeat in range(5):
        thin=rng.binomial(counts.astype(int),.8).astype(float);g,_=S.candidate(thin,xy,np.repeat('unknown',len(thin)))
        for j,item in enumerate(items):
            ids=item['nodes'];sub=g[ids][:,ids];nc,components=connected_components(sub,directed=False);si=pd.Index(ids).get_indexer(item['seeds']);good=np.isin(components,np.unique(components[si]));chosen=ids[good]
            f=S.constructors(g,{'nodes':chosen,'seeds':item['seeds']});vector=np.full(len(ids),np.nan);position=pd.Index(ids).get_indexer(chosen);vector[position]=rankdata(f['tau'],method='average')/len(chosen);vector[si]=0;orders[j].append(vector)
    return orders

def main():
    OUT.mkdir(exist_ok=True,parents=True)
    protocol={'role':'Development only. Same24 preselected simulation draws, no new draw selection by outcomes.','hypothesis':'Previous hard monotonic point-order constraints can disconnect spatial paths. Replace by5binomial80% direction-frequency perturbations with Jeffreys half-count smoothing. Same state normalization correction asv33.','candidates':'Union original expression candidates and measured-cell spatial Gabriel candidates within identity/support. No fixed radius. Epithelial clinical direction must be gated for real-data application.','cost':'Squared self-tuned PCA distance + squared spatial distance scaled by endpoint median Gabriel-edge lengths -log(direction frequency). Negative-log affinity formulation, no tuned tradeoff weight.','sources':'Exact same actual supplied cells. Every original supported cell retained. Directed minimum source-path cost gives parent and new order.','scoring':'Original unmodified scorer. Comparev33 exact same count-aware program labels and counts. Nothing is publication-final from development results.'}
    if COUNT_ONLY:
        protocol.update({'hypothesis':'Isolate noisy hard-order exclusion without spatial-geometry confounding. Direction frequency changes edge likelihood on the ORIGINAL candidate graph; sources define new cumulative path order.','candidates':'Exactly original count-based candidate edges, same supports/sources. No Gabriel/spatial edge added. No annotation/truth branch labels enter path fitting.','cost':'Original candidate cost squared - log(Jeffreys half-count smoothed technical forward-direction frequency). Root-path likelihood optimum, not a claimed global arborescence likelihood optimum.','gene_state_scope':'Same count-aware expression-class labels crossed over constructors for an isolated edge/order test; these labels are not claimed to be fate branches.','prefix_contract':'Node branch IDs include root prefix; backbone IDs exclude it as required by the unchanged scorer.'})
    (OUT/'PROTOCOL.json').write_text(json.dumps(protocol,indent=2));rows=[]
    for score in sorted(IN.glob('*/SCORES.csv')):
        folder=score.parent;dest=OUT/folder.name;dest.mkdir(exist_ok=True)
        if (dest/'SCORES.csv').exists():rows+=pd.read_csv(dest/'SCORES.csv').to_dict('records');continue
        file=ROOT/'outputs/Local_state_geometry_v31_20261024/independent_simulation'/folder.name/'EXACT_COUNTS_AND_TRUTH.h5ad'
        a=ad.read_h5ad(file);counts=a.X.toarray() if sparse.issparse(a.X) else np.asarray(a.X);xy=np.asarray(a.obsm['spatial']);seed=int(folder.name.rsplit('_',1)[1]);condition=str(a.uns['condition']);seeds=[int(a.obs_names.get_loc(s)) for s in S.roots_from_truth(a)];truth=S.truth_context(a,list(map(str,a.uns['roots'])),seeds)
        g,pc=S.candidate(counts,xy,np.repeat('unknown',a.n_obs));items=S.supports(g,seeds);orders=boot_orders(counts,xy,items,seed);result={'nodes':[],'edges':[],'backbone':[]}
        for j,item in enumerate(items):
            rid=f'R{j}';ids=item['nodes'];source=pd.Index(ids).get_indexer(item['seeds'])
            if COUNT_ONLY:f=reconstruct(g[ids][:,ids],source,ids,orders[j])
            else:f=reconstruct(g[ids][:,ids],pc[ids],xy[ids],source,ids,orders[j])
            p=f['parent_local']
            if COUNT_ONLY:np.savez_compressed(dest/f'{rid}_EXACT_TECHNICAL_ORDER_REPLICATES.npz',node_ids=ids,orders=np.asarray(orders[j]))
            reference=pd.read_csv(folder/'full/CountAware_Programs/NODES.csv');reference=reference.loc[reference.root_id.eq(rid)].set_index('node_id');labels=reference.branch_id.to_dict()
            for node,tau in zip(ids,f['tau']):result['nodes'].append({'root_id':rid,'node_id':int(node),'unit_id':str(a.obs_names[node]),'branch_id':labels[int(node)],'pseudotime':float(tau),'is_root':int(node)==seeds[j]})
            for v,u in enumerate(p):
                if u<0:continue
                x,y=int(ids[u]),int(ids[v]);result['edges'].append({'root_id':rid,'source':x,'target':y,'source_name':str(a.obs_names[x]),'target_name':str(a.obs_names[y])})
                if labels[x]!=labels[y]:result['backbone'].append({'root_id':rid,'source_state':str(labels[x]).removeprefix(rid+'_') if COUNT_ONLY else labels[x],'target_state':str(labels[y]).removeprefix(rid+'_') if COUNT_ONLY else labels[y]})
            (dest/f'{rid}_AUDIT.json').write_text(json.dumps(f['audit'],indent=2))
        for k in result:result[k]=pd.DataFrame(result[k],columns={'nodes':['root_id','node_id','unit_id','branch_id','pseudotime','is_root'],'edges':['root_id','source','target','source_name','target_name'],'backbone':['root_id','source_state','target_state']}[k]);result[k].to_csv(dest/(k.upper()+'.csv'),index=False)
        metrics=S.Q.t0_metrics(condition,'Uncertainty_Geodesic',result,truth);metrics.to_csv(dest/'UNCHANGED_ORIGINAL_SCORER.csv',index=False);r=metrics.loc[metrics.root_id.eq('ALL')].iloc[0]
        row={'condition':condition,'seed':seed,'fine_edge_F1':r.fine_edge_F1,'branch_ARI_rootwise':r.branch_ARI_rootwise,'pseudotime_spearman':r.pseudotime_spearman,'coverage':result['nodes'].unit_id.nunique()/a.n_obs};pd.DataFrame([row]).to_csv(dest/'SCORES.csv',index=False);rows.append(row);pd.DataFrame(rows).to_csv(OUT/'ALL_SCORES.partial.csv',index=False);print(condition,seed,row,flush=True)
    new=pd.DataFrame(rows);new.to_csv(OUT/'ALL_SCORES.csv',index=False);old=pd.read_csv(IN/'ALL_SCORES.csv');old=old.loc[old['mode'].eq('full')&old.method.eq('CountAware_Programs')];m=new.merge(old,on=['condition','seed'],suffixes=('_new','_reference'))
    summary=[]
    for metric in ['fine_edge_F1','branch_ARI_rootwise','pseudotime_spearman','coverage']:
        gain=m[metric+'_new']-m[metric+'_reference'];summary.append({'metric':metric,'mean_gain':gain.mean(),'worst_condition_gain':gain.groupby(m.condition).mean().min(),'n_datasets':len(m)})
    pd.DataFrame(summary).to_csv(OUT/'DEVELOPMENT_EFFECTS.csv',index=False);print(pd.DataFrame(summary).to_string(index=False),flush=True)

if __name__=='__main__':main()
