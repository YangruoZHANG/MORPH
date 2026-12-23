"""C-specific pre-formal generator amendment for independently observed transition genes."""
import os
for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[name]='1'
from pathlib import Path
import json
import sys
import hashlib
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import anndata as ad
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import run_experiments as driver
BASE_GENERATE=driver.generate

def generate_transition_case(spec,directory):
    BASE_GENERATE(spec,directory)
    rng=np.random.default_rng(np.random.SeedSequence([spec['seed'],314159]))
    path=directory/'event/synthetic.h5ad';a=ad.read_h5ad(path)
    truth=pd.read_csv(directory/'event/generator_truth.csv')
    nodes=pd.read_csv(directory/'phase_a/T0_STATE_NODE_ASSIGNMENTS.csv')
    local=np.arange(driver.N*3)%driver.N
    # A latent transition state follows the true grafted branch. It is observed
    # in the receiving post-entry state group and the source-adjacent context
    # group. The signal is fixed before candidate costs are recomputed and
    # does not use a rank, score, algorithm call, or an acceptance decision.
    latent=((nodes.root_id=='R1')&(((nodes.branch_id=='b0')&(local>=20)&(local<120))|((nodes.branch_id=='b1')&(local>=120)&(local<132)))).to_numpy(float)
    if spec['scenario']=='ambiguous':strength=.35
    else:strength=.9
    transition=rng.poisson(np.exp(2.+strength*latent[:,None]+rng.normal(0,.35,(len(nodes),12))))
    counts=np.column_stack([a.X,transition]).astype(np.int32)
    updated=ad.AnnData(counts,obs=a.obs.copy(),var=pd.DataFrame(index=list(a.var_names)+[f'TRANSITION_{i}' for i in range(12)]))
    updated.write_h5ad(path,compression='gzip')
    updated.write_h5ad(directory/'generic_upstream_v1_exact_root'/spec['case_id']/'metacell_adata.h5ad',compression='gzip')
    truth['latent_transition_state']=latent;truth.to_csv(directory/'event/generator_truth.csv',index=False)
    # Candidate endpoints are fixed by the original controlled-graph contract;
    # observed costs are recomputed from the amended observed matrix.
    file=directory/'phase_a/C1_MULTIRESOLUTION_CANDIDATE_EDGES.csv';candidate=pd.read_csv(file)
    log=np.log1p(counts);xy=updated.obs[['spatial_x','spatial_y']].to_numpy()
    for i,row in candidate.iterrows():
        u,v=int(row.source),int(row.target);expression=float(np.linalg.norm(log[u]-log[v])/np.sqrt(log.shape[1]))
        candidate.loc[i,'D_expression']=expression;candidate.loc[i,'D_joint']=expression+.01*np.linalg.norm(xy[u]-xy[v])
    candidate.to_csv(file,index=False)
    check=json.loads((directory/'INPUT_CHECK.json').read_text());check.update(n_genes=counts.shape[1],transition_mechanism='latent state groups along the true grafted branch, independent of costs and algorithm outcomes',transition_signal_strength=strength)
    (directory/'INPUT_CHECK.json').write_text(json.dumps(check,indent=2))

driver.generate=generate_transition_case

def run_transition_case(spec,pilot):
    driver.HERE=HERE/'transition_pilot' if pilot else HERE
    return driver.run_case(spec,pilot)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['pilot','formal']);parser.add_argument('--workers',type=int,default=12);args=parser.parse_args()
    pilot=args.stage=='pilot'
    if pilot:driver.HERE=HERE/'transition_pilot'
    else:
        lock=json.loads((HERE/'C_PROTOCOL_LOCK.json').read_text())
        assert lock['generator_sha256']==driver.digest(Path(__file__))
        assert lock['base_driver_sha256']==driver.digest(HERE/'run_experiments.py')
    specs=[spec for spec in driver.roster(pilot) if spec['experiment']=='C']
    if pilot:
        for spec in specs:spec['seed']+=300000
    directory=HERE/'transition_pilot' if pilot else HERE
    directory.mkdir(exist_ok=True)
    pd.DataFrame(specs).to_csv(directory/f'{args.stage}_C_seed_manifest.csv',index=False)
    statuses=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(run_transition_case,spec,pilot) for spec in specs]
        for future in as_completed(futures):
            result=future.result();statuses.append(result);print(result['case_id'],result['status'],round(result.get('elapsed_seconds',0),1),flush=True)
            pd.DataFrame(statuses).to_csv(directory/f'{args.stage}_C_status.csv',index=False)

if __name__=='__main__':main()
