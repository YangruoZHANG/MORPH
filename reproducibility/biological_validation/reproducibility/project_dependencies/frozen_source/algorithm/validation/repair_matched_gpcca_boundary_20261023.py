"""Repair only a numerical conjugate-eigenvalue boundary; preserve failed runs."""
import os
os.environ['NUMBA_DISABLE_JIT']='1'
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[key]='2'
from pathlib import Path
import json,hashlib,traceback
import anndata as ad
import numpy as np
from scipy import sparse
from threadpoolctl import threadpool_limits
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'algorithm/experimental'))
import run_matched_metacell_baselines_20261023 as base
from cellrank.kernels import PrecomputedKernel
from cellrank.estimators import GPCCA

OUT=base.OUT/'numerical_boundary_recovery'
OUT.mkdir(exist_ok=True)
protocol={'reason':'Native GPCCA rejects upper minChi boundary 8 because it splits a conjugate eigenvalue pair',
          'deterministic_recovery':'Keep the saved transition matrix, supplied root and all data unchanged; try upper boundary9 only, retaining native minChi and terminal-stability selection',
          'not_allowed':'No terminal-state forcing, no gene/root changes, no visual selection, no deletion of failed primary run',
          'scope':'All three R2 repeats showing precisely this numerical exception'}
(OUT/'RECOVERY_PROTOCOL.json').write_text(json.dumps(protocol,indent=2))
with threadpool_limits(limits=2):
    for seed in base.SEEDS:
        original=base.OUT/str(seed)/'R2';dest=OUT/str(seed)/'R2';dest.mkdir(exist_ok=True,parents=True)
        failure=(original/'CellRank_FAILURE.txt').read_text()
        assert 'split complex conjugate eigenvalues' in failure
        a=ad.read_h5ad(original/'INFERENCE_INPUT_AND_NATIVE_RESULTS.h5ad')
        matrix=sparse.load_npz(original/'CellRank_transition_matrix.npz')
        try:
            est=GPCCA(PrecomputedKernel(matrix,adata=a))
            est.compute_schur(n_components=12,method='brandts')
            est.compute_macrostates(n_states=[3,9],n_cells=5)
            no_terminal=False
            try:est.predict_terminal_states(method='stability',stability_threshold=.96,n_cells=5,allow_overlap=False)
            except ValueError as exc:
                if str(exc)!='No macrostates have been selected.':raise
                no_terminal=True
            targets=[]
            for terminal in ([] if no_terminal else est.terminal_states.cat.categories):
                ids=np.flatnonzero(est.terminal_states.eq(terminal).to_numpy())
                if len(ids):targets.append(int(ids[np.argmax(np.asarray(est.macrostates_memberships)[ids].max(axis=1))]))
            routes=base.paths(base.graph(a,matrix),int(a.uns['iroot']),targets)
            result=base.export(a,'R2','CellRank_DPT',a.obs.dpt_pseudotime.to_numpy(),routes,dest,seed,
                               {'minChi_range':[3,9],'n_terminal_states':len(targets),'numerical_recovery':True,
                                'abstained_no_terminal_at_stability_0_96':no_terminal,
                                'macrostate_stabilities':np.diag(np.asarray(est.coarse_T)).tolist(),
                                'transition_matrix_sha256':hashlib.sha256((original/'CellRank_transition_matrix.npz').read_bytes()).hexdigest()})
            print(seed,result['status'],result['n_paths'],flush=True)
        except Exception:
            (dest/'RECOVERY_FAILED.txt').write_text(traceback.format_exc())
            print(seed,'recovery failed; original failure retained',flush=True)
