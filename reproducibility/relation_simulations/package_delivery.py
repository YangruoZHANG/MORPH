"""Compact complete scientific delivery: inputs, native evidence, all metrics and code."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib,json,zipfile,io,csv,sys
from datetime import datetime
import pandas as pd
HERE=Path(__file__).resolve().parent

def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def include(p):
    r=p.relative_to(HERE);parts=r.parts
    if '__pycache__' in parts or p.suffix in ['.zip','.pyc'] or p.name in ['package_delivery.log','DELIVERY_MANIFEST.csv']:return False
    if parts[0]=='formal':
        sub=parts[2:]
        if len(sub)==1:return True
        if sub[0] in ['event','phase_a','refinement']:return True
        if sub[0]=='predictions':return p.suffix=='.log' or p.name.endswith('_COMMAND.json') or p.name=='relations_with_truth.csv' or p.parent.name in ['scale065','scale080','consensus']
        return False
    if parts[0] in ['pilot','transition_pilot']:
        # Include small pilot evidence and metadata; duplicated upstream H5AD
        # and cached intermediate channel tables remain in the workspace.
        return 'generic_upstream_v1_exact_root' not in parts and 'formal_metacell' not in parts and ('channel_primary_response' not in parts and 'channel_collision_signature' not in parts)
    if parts[0]=='execution_repairs':return 'pre_repair_analysis' not in parts and ('refinement' not in parts or p.suffix in ['.csv','.json'])
    return parts[0] not in ['formal_metacell','generic_upstream_v1_exact_root']

def append_interpretation():
    per=pd.read_csv(HERE/'analysis/topology_per_case_metrics.csv');groups=[]
    for scenario in ['recoverable','ambiguous']:
        g=per[per.scenario==scenario]
        vals={m:(int(h.correction_recall.sum()),len(h)) for m,h in g.groupby('method')}
        groups.append(f"- {scenario}: Full修正{vals['Full Refinement'][0]}/{vals['Full Refinement'][1]}；Local-cost-only修正{vals['Local-cost-only'][0]}/{vals['Local-cost-only'][1]}；Oracle修正{vals['Oracle-relation Refinement'][0]}/{vals['Oracle-relation Refinement'][1]}。")
    note='\n\n## 最终执行修复与主张边界\n\n10个C实例在已接受换边后的日志路径缺少receiver_tau_start字段。该字段在原生refine_event中只用于audit字典，不参与任何候选选择、阈值或换边决策。保留初始ERROR/STATUS与未改输入哈希后，仅从原有CMI-E证据续算局部修复。缺失true-scale元数据记为null，未虚构真值起点。原生源码哈希、数据、种子、统计阈值均未修改；最终600/600完成，全部720个结构输出通过检查。pilot未覆盖这个接受换边日志路径，限制与修复均公开。\n\n'+'\n'.join(groups)+'\n\nFull在这两种修复情景下均未超过Local-cost-only，当前结果不能支持“关系引导修复整体更有效”的主张。A的两臂观察FPR均为0，不支持通过本实验归因于环境程序的误报降低；零误报的退化bootstrap区间不是总体FPR等于零的证明。B须同时报告40%端到端和75%条件signature召回，不能只展示后者。所有情景、失败历史、不利结果和NA均保留。\n'
    for name in ['RESULTS_CN.md','PAPER_INTEGRATION.md']:
        p=HERE/name;s=p.read_text(encoding='utf-8');marker='\n\n## 最终执行修复与主张边界';s=s.split(marker)[0];p.write_text(s+note,encoding='utf-8')
    cmd='''# Reproduce the approved Phase B/C/D experiments

Use the recorded environment/requirements. Source hashes and protocols are
immutable. To actually refit, put code/config/source in a NEW working directory
without existing formal/pilot results. Completed case STATUS files are skipped.

```
python run_experiments.py pilot --experiment A --workers 12
python run_experiments.py pilot --experiment B --workers 12
python run_C_compatible.py pilot --workers 12
python run_experiments.py formal --experiment A --workers 12
python run_experiments.py formal --experiment B --workers 12
python run_C_compatible.py formal --workers 12
python verify_portable.py
python score_results.py
python additional_tables.py
python make_figures.py
python finalize_delivery.py --reports-only
python interpret_results.py
```

For the original ten saved logging failures, use repair_refinement_audit.py;
it resumes only failed C refinements and asserts original input/evidence hashes.
It does not rerun the detector or change model statistics. The original frozen
driver/generator stays untouched; run_C_compatible.py supplies missing audit-only
metadata. Full saved native commands are provenance paths from the original
machine; the wrappers generate current-machine paths in a new working copy.
verify_results.py is the original path-normalization-limited historical checker;
use verify_delivery.py in the project or verify_portable.py in this archive.
'''
    (HERE/'RUN_COMMANDS.md').write_text(cmd,encoding='utf-8')

def main():
    v=json.loads((HERE/'analysis/VERIFICATION.json').read_text());assert v['completed']==600 and v['failures']==0
    append_interpretation()
    history=HERE.parent/'teammate_relation_benchmark/summary/combined_cmie_predictions_v2.csv'
    refs=HERE/'reference';refs.mkdir(exist_ok=True)
    pd.DataFrame({'seed':sorted(pd.read_csv(history).seed.unique())}).to_csv(refs/'historical_signed_lr_seed_roster.csv',index=False)
    (refs/'README.md').write_text('Historical teammate signed-LR seeds are included ONLY for seed-overlap exclusion. None of those 1,170 results is re-run or credited as a new Phase B/C/D experiment.\nOriginal summary SHA256: '+digest(history)+'\n',encoding='utf-8')
    source=(HERE/'verify_delivery.py').read_text(encoding='utf-8');needle="historical=pd.read_csv(HERE.parent/'teammate_relation_benchmark/summary/combined_cmie_predictions_v2.csv')"
    replacement="history=HERE.parent/'teammate_relation_benchmark/summary/combined_cmie_predictions_v2.csv'\n    historical=pd.read_csv(history if history.exists() else HERE/'reference/historical_signed_lr_seed_roster.csv')"
    assert needle in source;(HERE/'verify_portable.py').write_text(source.replace(needle,replacement),encoding='utf-8')
    (HERE/'DELIVERY_README.md').write_text('''# MORPH cross-trajectory validation experiments

Approved new, controlled Phase B/C/D simulations: A 240, B 180, C 180.
This implementation is distinct from the teammate's signed-LR benchmark and
does not reclassify the accepted descriptive breast contacts or alter its trees.

Start with FINAL_COMPLETION_REPORT.md, RESULTS_CN.md, PAPER_INTEGRATION.md,
PROTOCOL.md and RUN_COMMANDS.md. Protocol/source locks, actual executed scripts,
requirements, seeds, runtime, native evidence, all metric rows/intervals,
three figure sets, and preserved failure/repair receipts are included.

Each case includes one observed count H5AD, true relations/states/tree,
initial/candidate graph, final native scale/consensus evidence and execution
commands/logs. C includes every final edge set and structure check. Duplicate
upstream H5AD copies and per-window internal channel caches are omitted from this
compact archive; their unchanged full workspace entries remain in MANIFEST.csv
and they are regenerated by the included native wrappers. No fabricated input
or simplified detector substitutes for the native source. Source filenames are
retained so imports and frozen hashes remain verifiable.

Ten accepted-swap audit logging failures were resumed using the explicit
compatibility wrapper. The original errors and pre-repair statuses remain
under execution_repairs. Final biological/metric performance, rather than
execution completion, must be read from the complete tables. Rerunning on a
fresh directory uses run_C_compatible.py; saved complete cases are skipped.

DELIVERY_MANIFEST.csv hashes exactly the included file bytes. Large raw GEO or
Xenium inputs are not part of this independent synthetic experiment package.
No GitHub upload was performed.
''',encoding='utf-8')
    status=pd.read_csv(HERE/'analysis/all_execution_status.csv');top=pd.read_csv(HERE/'analysis/topology_per_case_metrics.csv');relations=pd.read_csv(HERE/'analysis/all_relation_results.csv')
    report='# A/B/C 正式实验完成记录\n\n'+status.groupby(['experiment','status']).size().to_string()+'\n\n'+f'逐关系记录{len(relations)}行；四臂拓扑记录{len(top)}行。原生源码、冻结协议、独立种子及配对开关核验通过。10个C日志接口错误已从缓存证据修复，未重跑CMI-E，历史错误保留。\n\n'+ '\n'.join(['A：两臂FPR均为0，Full准确环境情景召回0.075/0.225/0.375。','B：促进+signature与抑制+signature均12/30端到端检出，正确primary检出后12/16；二者不得混为同一分母。','C：recoverable Full 1/30 vs Local-cost-only 16/30；ambiguous Full 0/30 vs Local-cost-only 13/30。不能据此声称Full更有效。'])+'\n\n全部原表及负结果见analysis，论文适用边界见PAPER_INTEGRATION.md；复现入口见RUN_COMMANDS.md。\n\nCompleted at '+datetime.now().astimezone().isoformat()+'\n'
    (HERE/'FINAL_COMPLETION_REPORT.md').write_text(report,encoding='utf-8')
    files=[p for p in sorted(HERE.rglob('*')) if p.is_file() and include(p) and p.name!='MANIFEST.csv']
    archive=HERE/'MORPH_CrossTrajectory_Validation_Experiments.zip';rows=[]
    def payload(p):
        b=p.read_bytes();return p,b,hashlib.sha256(b).hexdigest()
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z,ThreadPoolExecutor(max_workers=8) as pool:
        # executor.map is consumed in batches to bound stored file payloads.
        for start in range(0,len(files),64):
            for p,b,h in pool.map(payload,files[start:start+64]):
                rel=p.relative_to(HERE).as_posix();z.writestr(rel,b);rows.append(dict(relative_path=rel,bytes=len(b),sha256=h))
        full=pd.read_csv(HERE/'MANIFEST.csv').set_index('relative_path')
        for r in rows:full.loc[r['relative_path'],['bytes','sha256']]=[r['bytes'],r['sha256']]
        full.reset_index().to_csv(HERE/'MANIFEST.csv',index=False)
        b=(HERE/'MANIFEST.csv').read_bytes();z.writestr('MANIFEST.csv',b);rows.append(dict(relative_path='MANIFEST.csv',bytes=len(b),sha256=hashlib.sha256(b).hexdigest()))
        pd.DataFrame(rows).to_csv(HERE/'DELIVERY_MANIFEST.csv',index=False);z.write(HERE/'DELIVERY_MANIFEST.csv','DELIVERY_MANIFEST.csv')
    with zipfile.ZipFile(archive) as z:assert z.testzip() is None
    print('Verified archive',archive.name,'files',len(rows)+1,'bytes',archive.stat().st_size,'sha256',digest(archive),flush=True)

if __name__=='__main__':main()
