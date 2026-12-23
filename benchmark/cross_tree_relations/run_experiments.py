"""New, independently seeded simulations for the approved Phase B/C/D protocol."""
import os
for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[name]='1'
import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from types import SimpleNamespace

import anndata as ad
import networkx as nx
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr
from sklearn.metrics import adjusted_rand_score

HERE=Path(__file__).resolve().parent
SOURCE=HERE/'source'
sys.path.insert(0,str(SOURCE))
import run_phase_b_relation_detector_v5 as detector
import run_phase_c_oracle_refinement_v6 as refiner
import run_phase_d_inferred_refinement_v3 as inferred

N=240
GENES_PER_SET=12
EFFECTS=[.15,.35,.65]
ENVIRONMENTS=['clean','measured','noisy','omitted']
B_SCENARIOS=['promotion_signature','inhibition_signature','promotion','inhibition','contact_only','environment_signature_null']
C_SCENARIOS=['recoverable','ambiguous','correct','null_error','ineligible','unavailable_parent']

def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()

def roster(pilot=False):
    rows=[]
    offset=900000 if pilot else 0
    for environment in ENVIRONMENTS:
        for strength,beta in enumerate(EFFECTS):
            for rep in range(1 if pilot else 20):
                i=len([x for x in rows if x['experiment']=='A'])
                rows.append(dict(experiment='A',case_id=f'A_{environment}_{strength}_{rep:02d}',scenario=environment,effect=beta,rep=rep,seed=926110000+offset+i,signature_effect=0.))
    for scenario in B_SCENARIOS:
        for rep in range(1 if pilot else 30):
            i=len([x for x in rows if x['experiment']=='B'])
            rows.append(dict(experiment='B',case_id=f'B_{scenario}_{rep:02d}',scenario=scenario,effect=.35,rep=rep,seed=926120000+offset+i,signature_effect=EFFECTS[min(rep//10,2)] if 'signature' in scenario and scenario!='environment_signature_null' else 0.))
    for scenario in C_SCENARIOS:
        for rep in range(1 if pilot else 30):
            i=len([x for x in rows if x['experiment']=='C'])
            rows.append(dict(experiment='C',case_id=f'C_{scenario}_{rep:02d}',scenario=scenario,effect=.15 if scenario=='ambiguous' else .65,rep=rep,seed=926130000+offset+i,signature_effect=.65 if scenario=='ineligible' and rep>=15 else 0.))
    return rows

def standard(x):
    return (x-np.mean(x))/max(float(np.std(x)),1e-9)

def generate(spec,directory):
    """Counts and geometry first; latent effects never enter the fitted design."""
    rng=np.random.default_rng(spec['seed'])
    n=3*N
    ids=np.arange(n)
    roots=np.repeat(np.arange(3),N)
    branch=np.tile(np.repeat([0,1],N//2),3)
    tau=np.tile(np.tile(np.linspace(0,1,N//2),2),3)
    xy=rng.uniform(0,100,(n,2))
    # Overlapping measured coordinate domains, independent root-specific counts.
    xy[:,0]+=np.repeat([0,15,-15],N)
    phase=rng.uniform(0,2*np.pi,4)
    z=standard(np.sin(xy[:,0]/13+phase[0])+np.cos(xy[:,1]/17+phase[1]))
    h=standard(np.cos(xy[:,0]/9+phase[2])*np.sin(xy[:,1]/12+phase[3]))
    env=spec['scenario'] if spec['experiment']=='A' else ('measured' if spec['scenario']=='environment_signature_null' else 'clean')
    active_env=env!='clean'
    source_latent=2.8+.5*rng.normal(size=n)+(.65*z if active_env else 0)+(.5*h if env=='omitted' else 0)
    source_latent[roots!=0]-=2.3
    source_counts=rng.poisson(np.exp(np.clip(source_latent[:,None]+rng.normal(0,.15,(n,GENES_PER_SET)),-3,6)))
    source_score=np.log1p(source_counts).mean(1)
    chosen=np.flatnonzero((roots==0)&(source_score>=np.quantile(source_score[roots==0],.60)))
    exposure=np.zeros(n)
    for root in [1,2]:
        positions=np.flatnonzero(roots==root)
        exposure[positions]=detector.exposure_from_source(xy[positions],xy[chosen],source_score[chosen],.35)[0]
    x=np.zeros(n)
    for root in [1,2]:
        mask=roots==root
        x[mask]=standard(exposure[mask])
    coefficient=np.zeros(n)
    signature_coefficient=np.zeros(n)
    events=[]
    if spec['experiment']=='A':
        definitions=[(1,'promotion',1),(2,'inhibition',-1)]
    elif spec['experiment']=='B':
        sign=-1 if spec['scenario'].startswith('inhibition') else 1
        definitions=[] if spec['scenario'] in ['contact_only','environment_signature_null'] else [(1,'inhibition' if sign<0 else 'promotion',sign)]
    else:
        sign=-1 if spec['scenario']=='ineligible' and spec['rep']<15 else 1
        definitions=[] if spec['scenario']=='null_error' else [(1,'inhibition' if sign<0 else 'promotion',sign)]
    for receiver,event_type,sign in definitions:
        mask=(roots==receiver)&(branch==0)
        coefficient[mask]=sign*spec['effect']
        eta=spec['signature_effect']
        if eta:signature_coefficient[mask]=eta
        events.append(dict(source_root='R0',receiver_root=f'R{receiver}',primary=event_type,signature=bool(eta>0),affected_branch='b0'))
    noise=rng.normal(0,.55,n)
    shared=(.65*z if active_env else 0)+(.55*h if env=='omitted' else 0)
    response_latent=2.8+.25*tau+coefficient*x+shared+noise
    signature_latent=2.8+.15*tau+signature_coefficient*x+(.8*z if spec['scenario']=='environment_signature_null' else 0)+rng.normal(0,.55,n)
    arrays=[source_counts]
    gene_sets={'source':[f'S{i}' for i in range(GENES_PER_SET)],'response':[f'P{i}' for i in range(GENES_PER_SET)],'signature':[f'K{i}' for i in range(GENES_PER_SET)]}
    arrays += [rng.poisson(np.exp(np.clip(v[:,None]+rng.normal(0,.15,(n,GENES_PER_SET)),-3,6))) for v in [response_latent,signature_latent]]
    proxy=z+rng.normal(0,.08 if env!='noisy' else 1.5,n)
    gene_sets['environment']=[f'E{i}' for i in range(GENES_PER_SET)]
    arrays.append(rng.poisson(np.exp(np.clip(2.8+.7*proxy[:,None]+rng.normal(0,.1,(n,GENES_PER_SET)),-3,6))))
    for j in range(10):
        gene_sets[f'negative{j}']=[f'Q{j}_{i}' for i in range(GENES_PER_SET)]
        latent=2.8+.2*tau+rng.normal(0,.6,n)
        arrays.append(rng.poisson(np.exp(np.clip(latent[:,None]+rng.normal(0,.15,(n,GENES_PER_SET)),-3,6))))
    matrix=np.column_stack(arrays).astype(np.int32)
    genes=sum(gene_sets.values(),[])
    names=np.array([f'U{i:04d}' for i in ids])
    obs=pd.DataFrame({'spatial_x':xy[:,0],'spatial_y':xy[:,1],'cell.type':np.repeat('observed_cell',n)},index=names)
    a=ad.AnnData(matrix,obs=obs,var=pd.DataFrame(index=genes))
    (directory/'event').mkdir(parents=True,exist_ok=True)
    a.write_h5ad(directory/'event/synthetic.h5ad',compression='gzip')
    (directory/'formal_metacell').mkdir()
    pd.DataFrame({'cell_name':names,'metacell_id':names}).to_csv(directory/'formal_metacell/cell_to_metacell_mapping.csv',index=False)
    node=pd.DataFrame({'root_id':[f'R{x}' for x in roots],'unit_id':names,'membership':1.,'pseudotime':tau,'branch_id':[f'b{x}' for x in branch],'node_id':ids,'is_root':False})
    truth_edges=[]
    for root in range(3):
        anchor=root*N
        node.loc[node.node_id==anchor,'is_root']=True
        for br in [0,1]:
            segment=np.flatnonzero((roots==root)&(branch==br))
            if br:truth_edges.append((root,anchor,int(segment[0])))
            truth_edges += [(root,int(u),int(v)) for u,v in zip(segment[:-1],segment[1:])]
    true_parent=N+N//2
    child=N+20
    if spec['experiment']=='C':
        truth_edges=[(rr,(true_parent if rr==1 and v==child else u),v) for rr,u,v in truth_edges]
    baseline=list(truth_edges)
    if spec['experiment']=='C' and spec['scenario']!='correct':
        baseline=[(rr,(child-1 if rr==1 and v==child else u),v) for rr,u,v in baseline]
    edge=lambda values:pd.DataFrame([dict(root_id=f'R{rr}',source=u,target=v,source_name=names[u],target_name=names[v],edge_cost=1.,candidate_legal=True) for rr,u,v in values])
    phase=directory/'phase_a';phase.mkdir()
    node.to_csv(phase/'T0_STATE_NODE_ASSIGNMENTS.csv',index=False)
    edge(baseline).to_csv(phase/'T0_FINE_TRAJECTORY_EDGES.csv',index=False)
    edge(truth_edges).to_csv(directory/'event/truth_tree.csv',index=False)
    # Candidates depend on observable features and the explicitly supplied graph contract.
    candidate_pairs=set((min(u,v),max(u,v)) for _,u,v in baseline)
    for root in range(3):
        local=np.flatnonzero(roots==root)
        candidate_pairs.update((min(int(u),int(v)),max(int(u),int(v))) for u,v in zip(local[::4],local[1::4]))
    if spec['experiment']=='C' and spec['scenario']!='unavailable_parent':candidate_pairs.add((min(true_parent,child),max(true_parent,child)))
    rows=[]
    log=np.log1p(matrix)
    for u,v in sorted(candidate_pairs):
        rows.append(dict(source=u,target=v,D_joint=float(np.linalg.norm(log[u]-log[v])/np.sqrt(len(genes))+.01*np.linalg.norm(xy[u]-xy[v])),D_expression=float(np.linalg.norm(log[u]-log[v])/np.sqrt(len(genes))),trajectory_edge_eligible=True))
    pd.DataFrame(rows).to_csv(phase/'C1_MULTIRESOLUTION_CANDIDATE_EDGES.csv',index=False)
    meta=directory/'generic_upstream_v1_exact_root'/spec['case_id'];meta.mkdir(parents=True)
    a.write_h5ad(meta/'metacell_adata.h5ad',compression='gzip')
    catalog=[]
    for key,role in [('response','primary_relation'),('signature','type_signature'),('environment','environment_covariate')]+[(f'negative{j}','negative_control') for j in range(10)]:
        catalog.append(dict(program_id=key,program_role=role,source_genes=';'.join(gene_sets['source']),receiver_genes=';'.join(gene_sets[key])))
    pd.DataFrame(catalog).to_csv(directory/'program_catalog.csv',index=False)
    truth=[]
    for source in range(3):
        for receiver in range(3):
            if source==receiver:continue
            event=next((e for e in events if e['source_root']==f'R{source}' and e['receiver_root']==f'R{receiver}'),None)
            truth.append(dict(source_root=f'R{source}',receiver_root=f'R{receiver}',primary=event['primary'] if event else 'none',signature=bool(event and event['signature']),affected_branch=event['affected_branch'] if event else 'none'))
    pd.DataFrame(truth).to_csv(directory/'event/relation_truth.csv',index=False)
    pd.DataFrame({'unit_id':names,'latent_z':z,'latent_h':h,'generated_exposure':exposure,'primary_coefficient':coefficient,'signature_coefficient':signature_coefficient,'true_branch':branch,'true_tau':tau}).to_csv(directory/'event/generator_truth.csv',index=False)
    (directory/'INPUT.json').write_text(json.dumps(spec,indent=2))
    assert len(node)==3*N and matrix.min()>=0
    for root,g in edge(truth_edges).groupby('root_id'):assert nx.is_tree(nx.Graph(g[['source','target']].itertuples(index=False,name=None)))
    (directory/'INPUT_CHECK.json').write_text(json.dumps({'passed':True,'counts_nonnegative':True,'mapping_complete':True,'unique_root_unit':not node.duplicated(['root_id','unit_id']).any(),'truth_excluded_from_phase_b':True,'n_cells':n,'n_genes':len(genes),'true_parent_in_candidate':spec['scenario']!='unavailable_parent','new_generator':True},default=bool))

def command(command,log):
    with log.open('w',encoding='utf-8') as stream:
        result=subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT)
    if result.returncode:raise RuntimeError(f'Command failed ({result.returncode}): {log}')

def run_phase_b(spec,directory,arm):
    out=directory/'predictions'/arm
    if (out/'consensus/PHASE_B_CMI_E_EVIDENCE.csv').exists():
        evidence=pd.read_csv(out/'consensus/PHASE_B_CMI_E_EVIDENCE.csv')
        truth=pd.read_csv(directory/'event/relation_truth.csv',keep_default_na=False).rename(columns={'affected_branch':'truth_affected_branch'})
        joined=truth.merge(evidence,on=['source_root','receiver_root'],how='left',validate='one_to_one')
        joined['arm']=arm;joined['case_id']=spec['case_id'];joined['seed']=spec['seed']
        joined.to_csv(out/'relations_with_truth.csv',index=False)
        return joined
    for scale,label in [(.65,'scale065'),(.80,'scale080')]:
        cmd=[sys.executable,str(SOURCE/'run_phase_b_multichannel_detector_v6.py'),'--run-dir',str(directory),'--phase-a-dir',str(directory/'phase_a'),'--program-catalog',str(directory/'program_catalog.csv'),'--dataset',spec['case_id'],'--output',str(out/label),'--seed',str(spec['seed']),'--permutations','399','--primary-significance','conjunctive','--collision-environment-trust-min','0.30','--competition-scope','event-local','--primary-contact-support',str(scale),'--q-cutoff','0.15','--effect-cutoff','0.10','--raw-effect-cutoff','0.15','--minimum-oof-gain','-0.10']
        if arm=='no_env':cmd.append('--disable-environment-programs')
        out.mkdir(parents=True,exist_ok=True)
        (out/f'{label}_COMMAND.json').write_text(json.dumps(cmd,indent=2))
        command(cmd,out/f'{label}.log')
    cmd=[sys.executable,str(SOURCE/'run_phase_b_multiscale_consensus_v1.py'),'--scale065-dir',str(out/'scale065'),'--scale080-dir',str(out/'scale080'),'--output',str(out/'consensus')]
    command(cmd,out/'consensus.log')
    evidence=pd.read_csv(out/'consensus/PHASE_B_CMI_E_EVIDENCE.csv')
    truth=pd.read_csv(directory/'event/relation_truth.csv',keep_default_na=False).rename(columns={'affected_branch':'truth_affected_branch'})
    joined=truth.merge(evidence,on=['source_root','receiver_root'],how='left',validate='one_to_one')
    joined['arm']=arm;joined['case_id']=spec['case_id'];joined['seed']=spec['seed']
    joined.to_csv(out/'relations_with_truth.csv',index=False)
    return joined

def as_bool(value):return str(value).lower() in ['true','1']

def topology_scores(edges,nodes,truth,baseline):
    actual={(str(r.root_id),int(r.source),int(r.target)) for r in edges.itertuples()}
    target={(str(r.root_id),int(r.source),int(r.target)) for r in truth.itertuples()}
    old={(str(r.root_id),int(r.source),int(r.target)) for r in baseline.itertuples()}
    common=len(actual&target);precision=common/len(actual) if actual else np.nan;recall=common/len(target)
    scores=[];aris=[];connected=True;acyclic=True;protected=True
    for root,part in nodes.groupby('root_id'):
        ids=part.node_id.astype(int).tolist();anchor=int(part.loc[part.is_root.map(as_bool),'node_id'].iloc[0])
        graph=nx.Graph([(u,v) for rr,u,v in actual if rr==root]);graph.add_nodes_from(ids)
        true=nx.Graph([(u,v) for rr,u,v in target if rr==root]);true.add_nodes_from(ids)
        connected &= nx.is_connected(graph);acyclic &= nx.is_forest(graph)
        protected &= graph.degree(anchor)==nx.Graph([(u,v) for rr,u,v in old if rr==root]).degree(anchor)
        depths=nx.single_source_shortest_path_length(graph,anchor);td=nx.single_source_shortest_path_length(true,anchor)
        scores.append(float(spearmanr([depths.get(i,np.nan) for i in ids],[td[i] for i in ids]).statistic))
        def labels(g):
            labels={anchor:'root'}
            for neighbor in sorted(g.neighbors(anchor)):
                cut=g.copy();cut.remove_node(anchor)
                for i in nx.node_connected_component(cut,neighbor):labels[i]=str(neighbor)
            return [labels.get(i,'unreachable') for i in ids]
        aris.append(adjusted_rand_score(labels(true),labels(graph)))
    added=actual-old;removed=old-actual;correct=len((added&target));errors=len(old-target)
    correct_swaps=sum(any(rr==r0 and v==child and (r0,u,child) in removed for r0,u,child in old-target) for rr,parent,v in added&target)
    return dict(edge_f1=2*precision*recall/(precision+recall) if precision+recall else 0.,branch_ari=float(np.mean(aris)),pseudotime_spearman_graph_depth=float(np.nanmean(scores)),coverage=len(set(nodes.node_id))/len(nodes),connected=connected,acyclic=acyclic,root_protected=not any(v==int(nodes.loc[(nodes.root_id==rr)&nodes.is_root.map(as_bool),'node_id'].iloc[0]) for rr,u,v in actual),added_edges=len(added),removed_edges=len(removed),correct_added_edges=correct,swap_precision=correct/len(added) if added else np.nan,correction_recall=correct_swaps/errors if errors else np.nan,false_modification=bool(added or removed),wrong_added_edges=len(added-target),pseudotime_definition='unweighted root graph distance applied identically to truth, baseline and all four arms')

def refine_case(spec,directory,evidence):
    nodes=pd.read_csv(directory/'phase_a/T0_STATE_NODE_ASSIGNMENTS.csv');baseline=pd.read_csv(directory/'phase_a/T0_FINE_TRAJECTORY_EDGES.csv');candidate=pd.read_csv(directory/'phase_a/C1_MULTIRESOLUTION_CANDIDATE_EDGES.csv');truth=pd.read_csv(directory/'event/truth_tree.csv')
    mapping=pd.read_csv(directory/'formal_metacell/cell_to_metacell_mapping.csv')
    dest=directory/'refinement';dest.mkdir(exist_ok=True)
    arms={'Baseline Tree':baseline.copy()}
    # Standalone observed-cost comparator, without relation or truth access.
    local=baseline.copy();best=None
    for root,part in nodes.groupby('root_id'):
        anchor=int(part.loc[part.is_root.map(as_bool),'node_id'].iloc[0]);graph=nx.Graph(local.loc[local.root_id==root,['source','target']].itertuples(index=False,name=None));parents={v:path[-2] for v,path in nx.single_source_shortest_path(graph,anchor).items() if len(path)>1}
        features=refiner.candidate_feature_lookup(candidate,set(graph));tau=part.set_index('node_id').pseudotime.to_dict()
        for child,old in parents.items():
            if child==anchor or child in graph.neighbors(anchor):continue
            cut=graph.copy();cut.remove_edge(old,child);subtree=nx.node_connected_component(cut,child)
            for new in [anchor,*graph.neighbors(anchor)]:
                key=refiner.edge_key(new,child)
                if new in subtree or new==old or key not in features or tau[new]>=tau[child]:continue
                oldf=features.get(refiner.edge_key(old,child));newf=features[key]
                if oldf is None:continue
                gain=oldf['event_cost']-newf['event_cost']
                option=(gain,str(root),old,child,new)
                if gain>0 and (best is None or option>best):best=option
    if best:
        gain,root,old,child,new=best;mask=(local.root_id==root)&(local.source==old)&(local.target==child);local.loc[mask,'source']=new;local.loc[mask,'source_name']=nodes.set_index('node_id').loc[new,'unit_id']
    arms['Local-cost-only']=local
    for name,oracle in [('Full Refinement',False),('Oracle-relation Refinement',True)]:
        current=baseline.copy();audits=[];trials=[]
        if oracle:
            tr=pd.read_csv(directory/'event/relation_truth.csv',keep_default_na=False)
            calls=tr[tr.primary!='none'].to_dict('records')
        else:calls=evidence[evidence.is_called.map(as_bool)].to_dict('records')
        for index,row in enumerate(calls):
            if oracle:
                event_type='collision_convergence' if row['signature'] else row['primary']
                row.update(event_type=event_type,receiver_window_start=0.,receiver_window_end=1.)
            if row['event_type']!='promotion' or (not oracle and not as_bool(row.get('refinement_eligible',False))):
                audits.append({'accepted':False,'reason':'ineligible_relation'});continue
            relation=SimpleNamespace(**row)
            event=SimpleNamespace(event_id=f'event_{index}',event_type='promotion',source_root=str(row['source_root']),receiver_root=str(row['receiver_root']),affected_branch=str(row['affected_branch']),causal=True,effect_strength=1.,receiver_program_genes=';'.join([f'P{i}' for i in range(GENES_PER_SET)]))
            exposure=inferred.inferred_event_exposure(directory,relation,mapping,nodes,directory/'program_catalog.csv')
            probability=inferred.inferred_branch_probability(relation,nodes)
            current,trial,audit=refiner.refine_event(directory,spec['case_id'],current,nodes,candidate,event,.35,pd.DataFrame(),exposure_override=exposure,branch_probability_override=probability)
            audits.append(audit)
            if len(trial):trials.append(trial)
        arms[name]=current
        label=name.split()[0].lower()
        (dest/f'{label}_audit.json').write_text(json.dumps(audits,indent=2,default=str))
        if trials:pd.concat(trials).to_csv(dest/f'{label}_candidate_decisions.csv',index=False)
    metrics=[]
    candidate_keys={refiner.edge_key(int(x.source),int(x.target)) for x in candidate.itertuples()}
    for name,edges in arms.items():
        scores=topology_scores(edges,nodes,truth,baseline)
        scores['candidate_legal']=all(refiner.edge_key(int(x.source),int(x.target)) in candidate_keys for x in edges.itertuples())
        scores['should_abstain']=spec['scenario'] in ['correct','null_error','ineligible','unavailable_parent']
        if spec['scenario']=='unavailable_parent':scores['correction_recall']=np.nan
        scores.update(case_id=spec['case_id'],scenario=spec['scenario'],seed=spec['seed'],method=name)
        metrics.append(scores)
        edges.to_csv(dest/(name.replace(' ','_')+'_edges.csv'),index=False)
    pd.DataFrame(metrics).to_csv(dest/'per_case_metrics.csv',index=False)

def run_case(spec,pilot):
    directory=HERE/('pilot' if pilot else 'formal')/spec['case_id']
    started=time.time()
    try:
        if (directory/'STATUS.json').exists():
            status=json.loads((directory/'STATUS.json').read_text())
            if status['status']=='COMPLETE':return status
        directory.mkdir(parents=True,exist_ok=True)
        if not (directory/'INPUT_CHECK.json').exists():generate(spec,directory)
        arms=['full','no_env'] if spec['experiment'] in ['A','B'] else ['full']
        result=None
        for arm in arms:result=run_phase_b(spec,directory,arm)
        if spec['experiment']=='C':refine_case(spec,directory,result)
        status={**spec,'status':'COMPLETE','elapsed_seconds':time.time()-started}
    except Exception as exc:
        directory.mkdir(parents=True,exist_ok=True)
        (directory/'ERROR.txt').write_text(traceback.format_exc())
        status={**spec,'status':'FAILED','error':str(exc),'elapsed_seconds':time.time()-started}
    (directory/'STATUS.json').write_text(json.dumps(status,indent=2))
    return status

def main():
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['pilot','formal']);parser.add_argument('--experiment',choices=['A','B','C','all'],default='all');parser.add_argument('--workers',type=int,default=6);parser.add_argument('--limit',type=int)
    args=parser.parse_args();pilot=args.stage=='pilot'
    specs=[row for row in roster(pilot) if args.experiment=='all' or row['experiment']==args.experiment]
    if args.limit:specs=specs[:args.limit]
    if not pilot:
        lock=json.loads((HERE/'PROTOCOL_LOCK.json').read_text())
        assert lock['driver_sha256']==digest(Path(__file__)),'Frozen driver changed'
    manifest=HERE/f'{args.stage}_{args.experiment}_seed_manifest.csv';pd.DataFrame(specs).to_csv(manifest,index=False)
    statuses=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(run_case,spec,pilot) for spec in specs]
        for future in as_completed(futures):
            status=future.result();statuses.append(status);print(status['case_id'],status['status'],round(status['elapsed_seconds'],1),flush=True)
            pd.DataFrame(statuses).to_csv(HERE/f'{args.stage}_{args.experiment}_status.csv',index=False)
    print('Completed',len(statuses),'cases; failures',sum(s['status']!='COMPLETE' for s in statuses),flush=True)

if __name__=='__main__':main()
