import os,sys,json
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='2'
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
for p in ['algorithm/experimental','algorithm/validation']:sys.path.insert(0,str(ROOT/p))
import numpy as np
import pandas as pd
import networkx as nx
import anndata as ad
from scipy import sparse
import score_current_constructor_with_original_metrics_20261024 as S
from community_state_forest_v35_20261024 import reconstruct
IN=ROOT/'outputs/Count_aware_program_revision_v33_20261024/development'
OUT=ROOT/'outputs/Community_state_forest_v35_20261024/development'

def main():
    OUT.mkdir(exist_ok=True,parents=True)
    protocol={'role':'Development on the same24 deterministic datasets. Not independent confirmation.',
              'hypothesis':'Raw-log KMeans programs are not connected lineage branches; cell-by-cell parent selection cannot repair a misspecified state graph. Learn connected count-graph communities, infer globally rooted state topology, and solve fine potential again.',
              'state_learning':'Leiden modularity at fixed library default resolution1, random seed20260810, until convergence. No prechosen number of states or tuning by truth/curve shape.',
              'state_topology':'Normalize observed cross-state conductance by sqrt(child outgoing volume times parent incoming volume). Rooted minimum arborescence with exact supplied-source states. Clinical direction remains a separate prior when available.',
              'labels':'Report BOTH exact unchanged v33 program-label branchARI and topology-derived branch labels on the coarse tree. Functional programs, graph states and fate branches are distinct objects.',
              'primary_development_metrics':'Original state-edgeF1, signed PT, exact coverage, and original scorer branchARI for both label definitions. All failures retained. No physical-shape objective.'}
    (OUT/'PROTOCOL.json').write_text(json.dumps(protocol,indent=2));rows=[]
    for score in sorted(IN.glob('*/SCORES.csv')):
        folder=score.parent;dest=OUT/folder.name;dest.mkdir(exist_ok=True)
        if (dest/'SCORES.csv').exists():rows+=pd.read_csv(dest/'SCORES.csv').to_dict('records');continue
        file=ROOT/'outputs/Local_state_geometry_v31_20261024/independent_simulation'/folder.name/'EXACT_COUNTS_AND_TRUTH.h5ad';a=ad.read_h5ad(file);counts=a.X.toarray() if sparse.issparse(a.X) else np.asarray(a.X);condition=str(a.uns['condition']);seed=int(folder.name.rsplit('_',1)[1]);seeds=[int(a.obs_names.get_loc(s)) for s in S.roots_from_truth(a)]
        g,pc=S.candidate(counts,a.obsm['spatial'],np.repeat('unknown',a.n_obs));items=S.supports(g,seeds);results={m:{'nodes':[],'edges':[],'backbone':[]} for m in ['Community_program_labels','Community_topology_labels']};valid=True
        for j,item in enumerate(items):
            rid=f'R{j}';ids=item['nodes'];old=S.constructors(g,item);source=pd.Index(ids).get_indexer(item['seeds'])
            try:f=reconstruct(g[ids][:,ids],old['h'],source,ids)
            except Exception as exc:
                (dest/'FAILURE.json').write_text(json.dumps({'root_id':rid,'error':str(exc),'no_substitute_output':True},indent=2));print(condition,seed,'FAILED',str(exc),flush=True);valid=False;break
            reference=pd.read_csv(folder/'full/CountAware_Programs/NODES.csv');reference=reference.loc[reference.root_id.eq(rid)].set_index('node_id');program=reference.branch_id.to_dict()
            tree=nx.Graph();tree.add_nodes_from(range(f['n_program_regions']));tree.add_node(-1)
            for child,parent in f['source_supported_state_arcs']:tree.add_edge(int(parent),int(child))
            for state in set(f['program_region'][source]):tree.add_edge(-1,int(state))
            topolabel=S.Q.P.topology_branch_labels(tree,-1)
            for method in results:
                labels=program if method=='Community_program_labels' else {int(node):str(topolabel[int(state)]) for node,state in zip(ids,f['program_region'])}
                result=results[method]
                for node,tau in zip(ids,f['tau']):result['nodes'].append({'root_id':rid,'node_id':int(node),'unit_id':str(a.obs_names[node]),'branch_id':labels[int(node)],'pseudotime':float(tau),'is_root':int(node)==seeds[j]})
                for v,u in enumerate(f['parent_local']):
                    if u<0:continue
                    x,y=int(ids[u]),int(ids[v]);result['edges'].append({'root_id':rid,'source':x,'target':y,'source_name':str(a.obs_names[x]),'target_name':str(a.obs_names[y])})
                    if labels[x]!=labels[y]:result['backbone'].append({'root_id':rid,'source_state':labels[x],'target_state':labels[y]})
            (dest/f'{rid}_AUDIT.json').write_text(json.dumps(f['audit'],indent=2))
        if not valid:continue
        truth=S.truth_context(a,list(map(str,a.uns['roots'])),seeds);local=[]
        for method,result in results.items():
            for k in result:result[k]=pd.DataFrame(result[k],columns={'nodes':['root_id','node_id','unit_id','branch_id','pseudotime','is_root'],'edges':['root_id','source','target','source_name','target_name'],'backbone':['root_id','source_state','target_state']}[k])
            target=dest/method;target.mkdir(exist_ok=True)
            for k,v in result.items():v.to_csv(target/(k.upper()+'.csv'),index=False)
            metrics=S.Q.t0_metrics(condition,method,result,truth);metrics.to_csv(target/'UNCHANGED_ORIGINAL_SCORER.csv',index=False);r=metrics.loc[metrics.root_id.eq('ALL')].iloc[0]
            local.append({'condition':condition,'seed':seed,'method':method,'fine_edge_F1':r.fine_edge_F1,'branch_ARI_rootwise':r.branch_ARI_rootwise,'pseudotime_spearman':r.pseudotime_spearman,'coverage':result['nodes'].unit_id.nunique()/a.n_obs})
        pd.DataFrame(local).to_csv(dest/'SCORES.csv',index=False);rows+=local;pd.DataFrame(rows).to_csv(OUT/'ALL_SCORES.partial.csv',index=False);print(condition,seed,local,flush=True)
    pd.DataFrame(rows).to_csv(OUT/'ALL_SCORES.csv',index=False)

if __name__=='__main__':main()
