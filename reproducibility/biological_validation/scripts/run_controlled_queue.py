from pathlib import Path
import subprocess,sys,time,json,psutil
O=Path(__file__).resolve().parents[1]
def main():
 records=[]
 for c in ['R0-b0','R1-b0','R2-b0']:
  for condition in ['full_features','held14']:
   dest=O/'controlled_fits'/c/condition
   if (dest/'COMPLETE.json').exists():continue
   command=[sys.executable,str(O/'scripts/controlled_fit.py'),'--cohort',c,'--condition',condition];start=time.monotonic();peak=0
   with (O/'logs'/f'{c}_{condition}.log').open('w',encoding='utf-8') as f:
    proc=subprocess.Popen(command,stdout=f,stderr=subprocess.STDOUT)
    while proc.poll() is None:
     try:
      pp=psutil.Process(proc.pid);peak=max(peak,sum(q.memory_info().rss for q in [pp,*pp.children(recursive=True)] if q.is_running()))
     except (psutil.NoSuchProcess,psutil.AccessDenied):pass
     time.sleep(1)
   rec=dict(cohort=c,condition=condition,returncode=proc.returncode,wall_seconds=time.monotonic()-start,peak_process_tree_RSS_bytes=peak,command=command)
   records.append(rec);(O/'reproducibility/CONTROLLED_RUNTIME_JOBS.json').write_text(json.dumps(records,indent=2),encoding='utf-8');print(rec,flush=True)
if __name__=='__main__':main()
