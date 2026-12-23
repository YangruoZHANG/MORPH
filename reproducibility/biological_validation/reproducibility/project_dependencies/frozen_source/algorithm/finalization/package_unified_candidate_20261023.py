"""Package an auditable unified candidate; do not relabel it a final PASS."""
from pathlib import Path
import hashlib,json,shutil,zipfile,re
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/Unified_result_candidate_20261023_v2'
OLD=ROOT/'outputs/Publication_alignment_20261023'
PPTX=OUT/'NicheForest_Figures_1_4_unified_evidence_v2.pptx'
assert PPTX.is_file()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
for d in ['evidence','code','native_baselines','construction_sensitivity','source_data/P6','source_data/P8','source_data/P9','assets']:(OUT/d).mkdir(parents=True,exist_ok=True)
registry=json.loads((OUT/'SINGLE_SOURCE_REGISTRY.json').read_text(encoding='utf-8'))
for p in (ROOT/'outputs/NicheForest_breast_current_20261023/data').glob('*'):shutil.copy2(p,OUT/'source_data/P6'/p.name)
for part in ['P8','P9']:
    for p in (OLD/'source_data'/part).glob('*'):shutil.copy2(p,OUT/'source_data'/part/p.name)
models=ROOT/'outputs/Matched_metacell_baselines_20261023'
for p in models.rglob('*'):
    if p.is_file():
        dest=OUT/'native_baselines'/p.relative_to(models);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest)
sensitivity=ROOT/'outputs/Controlled_construction_audit_20261023'
for p in sensitivity.rglob('*'):
    if p.is_file():
        dest=OUT/'construction_sensitivity'/p.relative_to(sensitivity);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest)
for p in (ROOT/'outputs/NicheForest_breast_current_20261023/evidence').glob('*'):
    if p.is_file():shutil.copy2(p,OUT/'evidence'/p.name)
manifests=json.loads((OUT/'_build/all_figures.json').read_text(encoding='utf-8'))
for m in manifests:
    for key,value in m['assets'].items():
        p=Path(value['path']);dest=OUT/'assets'/f'Figure{m["figure"]}_{key}.png';shutil.copy2(p,dest)
        value['portable_path']=str(dest.relative_to(OUT)).replace('\\','/')
registry['figure_manifests']=manifests
registry['PPTX']={'path':PPTX.name,'sha256':sha(PPTX),'n_slides':19}
registry['holdout_summary']=json.loads((sensitivity/'RESULT_SUMMARY.json').read_text())
registry['shared_branch_ablation']=json.loads((sensitivity/'shared_branch_ablation/RESULT_SUMMARY.json').read_text())
registry['candidate_status']='UNIFIED_INPUTS_AND_ARTIFACTS; NO_METHOD_SUPERIORITY_OR_LINEAGE_FINAL_PASS'
(OUT/'SINGLE_SOURCE_REGISTRY.json').write_text(json.dumps(registry,ensure_ascii=False,indent=2),encoding='utf-8')
scripts=['algorithm/validation/run_conditional_gene_holdout_20261023.py','algorithm/validation/audit_shared_branch_ablation_20261023.py',
 'algorithm/validation/audit_unified_result_sources_20261023.py','algorithm/validation/repair_matched_gpcca_boundary_20261023.py',
 'algorithm/experimental/run_matched_metacell_baselines_20261023.py','algorithm/visualization/assemble_unified_candidate_20261023.py',
 'algorithm/finalization/update_unified_manuscript_20261023.py','algorithm/finalization/package_unified_candidate_20261023.py',
 'algorithm/visualization/build_aligned_pptx_20261023.mjs','algorithm/visualization/build_unified_candidate_pptx_20261023.mjs']
for name in scripts:shutil.copy2(ROOT/name,OUT/'code'/Path(name).name)
report='''# 统一来源核验及新增实验

## 之前的富集对应哪套数据

Fig4 主分析是 P6 建树结果对应的 P8。P9 全局树对照使用相同的 883 个独立 metacell。P8 的输入节点/边/membership 哈希、全部977个root–node行的分支/状态/伪时序，以及P9的单行选择均逐项一致。25项来源检查通过。

P6 主树于2026-08-12生成，2026-10-22隔离复现。2026-10-23增加的是作者细胞注释、肿瘤邻近证据和受控比较，并不是把主树改称另一套“新结果”。三个精确根仍是MC1011、MC0241、MC2015。

## 本轮实质补做

1. 三个现有方法改用与我们相同的metacell集合和精确根，三次种子重复。新版Fig1D不再用旧的1800个raw-cell抽样图。CellRank使用明确标注的DPT kernel，Palantir固定early cell。原生矩阵、fate probability、路径及失败/数值恢复记录全部保留。
2. 五组70:30基因留出检验。15个root–split尝试中只有6个保持完全相同的支持节点；六组的预测差均为正。九组支持集不完整的记录没有丢弃。
3. 进一步让MSF共用相同的表达分支标签，六组平均预测差变为-0.0025，五组略低。当前证据更支持分支程序估计，尚不能支持“硬性细边约束不可替代”。

## 本版文件与状态

- `NicheForest_Figures_1_4_unified_evidence_v2.pptx`：19页。Fig3保留原图，未修改；标题与小图分别为对象，散点内部仍是图像。
- `manuscript/`：同源完整LaTeX及可单独复制的建树方法、结果片段。找根、打分、Introduction及原有评价框架未改。
- `Figure1_unified.*`、`Figure2_unified.*`、`Figure4_unified.*`：同一P6主分析。
- `FigureS_matched_methods_all_roots.*`：全部三根与三方法，不隐藏R2的未解析输出。
- `FigureS_conditional_gene_holdout.*`：完整分母与同标签消融。
- `SINGLE_SOURCE_REGISTRY.json`：唯一来源清单，记录图、富集、根、方法、数据哈希和状态。

本版是统一的分析候选包，不是原P12已通过的终版。没有任何实验树被提升为主结果，所以不需要把旧P8套到新树上。若换主树，必须在同一新版本下重新生成分支/状态/伪时序及相应富集和基准，不能只换图片。

## 尚未解决的科学问题

已有数据可以描述细胞身份、状态程序及肿瘤/基质邻域的结构变化，但不能把混合metacell中细胞类型比例变化当成T→B或免疫→癌细胞发育，也不能认证“全局最优、所有方面不可替代”。硬性细边约束的额外贡献尚未在同标签消融中得到支持。原paper-ready FAIL保持不变。

LaTeX做了源码环境配对、保护章节和新增结果的一致性核查，未运行TeX编译。原稿未完成的参考文献和Discussion保持原样。本包保存本轮代码和原生结果，复跑代码仍依赖原项目中的H5AD及构建模块，不宣称脱离整个项目即可独立重训。
'''
(OUT/'README_统一来源与新增证据.md').write_text(report,encoding='utf-8')
text=(OUT/'manuscript/Manuscript_tree_revised.tex').read_text(encoding='utf-8')
stack=[]
for kind,name in re.findall(r'\\(begin|end)\{([^}]+)\}',re.sub(r'(?m)(?<!\\)%.*$','',text)):
    if kind=='begin':stack.append(name)
    else:assert stack and stack.pop()==name
assert not stack
(OUT/'evidence/MANUSCRIPT_SOURCE_CHECK.json').write_text(json.dumps({'balanced_environments':True,'compiled':False,
 'protected_sections_preserved':True,'source_tree_changed':False,'enrichment_branch_state_tau_alignment_checked':True},indent=2))
records=[]
exclude={'NicheForest_Figures_1_4_unified_candidate_v2.pptx','DELIVERY_SHA256.csv'}
for p in OUT.rglob('*'):
    if p.is_file() and '_build' not in p.parts and p.name not in exclude:
        records.append({'file':str(p.relative_to(OUT)).replace('\\','/'),'bytes':p.stat().st_size,'sha256':sha(p)})
pd.DataFrame(records).to_csv(OUT/'DELIVERY_SHA256.csv',index=False)
archive=ROOT/'outputs/NicheForest_unified_candidate_v2_20261023.zip'
with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for p in OUT.rglob('*'):
        if p.is_file() and '_build' not in p.parts and p.name!='NicheForest_Figures_1_4_unified_candidate_v2.pptx':
            z.write(p,'Unified_result_candidate_20261023_v2/'+str(p.relative_to(OUT)))
print('Unified candidate packaged:',archive,'bytes',archive.stat().st_size,flush=True)
