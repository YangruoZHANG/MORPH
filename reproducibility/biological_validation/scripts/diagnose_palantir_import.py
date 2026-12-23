import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='2'
os.environ['NUMBA_DISABLE_JIT']='1'
import faulthandler,time
faulthandler.dump_traceback_later(25,repeat=False)
print('Begin native Palantir import',flush=True)
import palantir
print('Native Palantir import completed',flush=True)
faulthandler.cancel_dump_traceback_later()
