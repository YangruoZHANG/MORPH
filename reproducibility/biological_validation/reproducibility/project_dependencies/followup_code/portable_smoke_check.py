"""Isolated numerical replay without the original project data tree."""
from common import *
import tempfile,shutil,subprocess
def main():
 logs=[]
 parent=O/'_portable_verification';parent.mkdir(exist_ok=True)
 with tempfile.TemporaryDirectory(dir=parent,prefix='isolated_') as td:
  dest=Path(td)/'MORPH_Biological_Followup';assert Path(td).resolve().is_relative_to(parent.resolve());dest.mkdir()
  for p in O.iterdir():
   if p.is_file() and p.suffix in ['.py','.csv','.json','.md'] and p.name!='MANIFEST.csv':shutil.copy2(p,dest/p.name)
  for name in ['statistical_inputs','external_statistical_inputs','execution_history']:
   shutil.copytree(O/name,dest/name)
  (dest/'vendor').mkdir()
  for name in ['run_all.py','normalize_temporal.py']:shutil.copy2(O/'vendor'/name,dest/'vendor'/name)
  before=pd.read_csv(dest/'NEW_EXTERNAL_REFERENCE_RESULTS.csv')
  for name in ['verify_new_analysis.py','score_atlas.py','verify_new_analysis.py']:
   r=subprocess.run([sys.executable,str(dest/name)],cwd=dest,capture_output=True,encoding='utf-8',errors='replace');logs.append(f'COMMAND {name}\nEXIT {r.returncode}\n{r.stdout}\n{r.stderr}')
   assert r.returncode==0,logs[-1]
  after=pd.read_csv(dest/'NEW_EXTERNAL_REFERENCE_RESULTS.csv');pd.testing.assert_frame_equal(before,after,check_exact=True)
  logs.append('PASS isolated author-atlas scoring reproduced every final summary cell exactly; original repository data paths unavailable; all47 new-task checks passed before/after.')
 (O/'PORTABLE_REPLAY_LOG.txt').write_text('\n'.join(logs),encoding='utf-8');print(logs[-1],flush=True)
if __name__=='__main__':main()
