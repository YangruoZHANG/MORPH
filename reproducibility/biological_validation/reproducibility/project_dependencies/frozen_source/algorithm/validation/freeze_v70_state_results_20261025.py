"""Snapshot a tested state-organization result, verify it, then publish a pointer.

Never overwrites a released version. Does not certify experimental ancestry,
causal interactions, global optimality or the legacy Figure3 benchmark.
"""
import os,sys,json,hashlib,shutil,subprocess,zipfile,importlib.metadata
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
NAME='NicheForest_state_forests_v70_FROZEN_20261025'
FINAL=ROOT/'outputs'/NAME
STAGE=ROOT/'outputs/_build_freeze_v70_20261025'
CHECKED=ROOT/'outputs/Checked_visualization_suite_20261025'

def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
 return h.hexdigest()

def copy_file(relative):
 source=ROOT/relative;target=STAGE/relative
 if not source.is_file():raise FileNotFoundError(source)
 target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,target)

def main():
 if FINAL.exists():raise FileExistsError('Released versions are not overwritten: '+str(FINAL))
 ready=json.loads((ROOT/'outputs/Freeze_readiness_v70_20261025/READINESS.json').read_text())
 assert ready['fresh_raw_count_reproduction_passed'] and ready['n_forests_reproduced']==36
 STAGE.mkdir(parents=True,exist_ok=True)
 # Preserve the implementation and its actual imports, not a disconnected
 # single-script excerpt. Bytecode and hidden caches are not source.
 shutil.copytree(ROOT/'algorithm',STAGE/'algorithm',dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
 for relative in [
  'outputs/Count_spatial_agreement_states_v70_20261025',
  'outputs/Count_spatial_agreement_spatial_control_v70_20261025',
  'outputs/Count_spatial_agreement_matched_unit_benchmark_v70_20261025',
  'outputs/Freeze_readiness_v70_20261025']:
  shutil.copytree(ROOT/relative,STAGE/relative,dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__'))
 oldbase='outputs/NicheForest_current_research_freeze_20261024'
 inputs=[oldbase+'/data/'+s for s in ['BREAST_ORIGINAL_COUNTS.h5ad','PUBLISHED_CELL_METADATA.csv','CANONICAL_SPATIAL_ANCHORS.csv','RAW_CELL_UMAP_COORDINATES.csv','FIXED_PARTITION_PALETTE.json']]
 inputs += [
  oldbase+'/evidence/FIG1_CLUSTER_COMPOSITION.csv',
  'outputs/Original_nuclear_molecule_audit_v46_20261024/NUCLEAR_Q20_ORIGINAL_CELL_GENE_ORDER.npz',
  'outputs/Original_nuclear_molecule_audit_v46_20261024/RECONSTRUCTION_PARITY.json',
  'outputs/Marker_disjoint_lineage_state_forests_v59_20261025/EXACT_CORE_CELL_INPUT.csv',
  'outputs/Marker_disjoint_lineage_state_forests_v59_20261025/EXACT_OBSERVED_REGIONAL_SOURCE_CELL_CONTRACT.csv',
  'outputs/NicheForest_paper_frozen_candidate/P6_frozen_breast/relation_input/formal_metacell/cell_to_metacell_mapping.csv',
  'outputs/Count_aware_state_forest_v6_20261023/PROGRAM_CATALOG.csv',
  'data/external_prior_knowledge/breast_original_study_reference/xe1_cells.csv.gz',
  'data/选择的root/selected_roots_breast.csv',
  'outputs/Regional_state_matched_unit_benchmark_v66_20261025/ALL_MATCHED_UNIT_SCORES.csv',
  'outputs/Rooted_gradient_matched_unit_benchmark_v67_20261025/ALL_MATCHED_UNIT_SCORES.csv',
  'outputs/Root_passage_matched_unit_benchmark_v68_20261025/ALL_MATCHED_UNIT_SCORES.csv']
 for rel in inputs:copy_file(rel)
 # Preserve the exact60 development simulation inputs, not only mean scores.
 import pandas as pd
 index=pd.read_csv(ROOT/'outputs/Count_spatial_agreement_matched_unit_benchmark_v70_20261025/ALL_REUSED_DEVELOPMENT_INPUTS.csv')
 for rel in index.input:copy_file(str(rel).replace('\\','/'))
 # Figure2's explicit previous-model parent comparator.
 previous=Path('outputs/Regional_source_ensemble_states_v63_20261025/ensemble/WholeCell')
 for file in (ROOT/previous).rglob('FULL_STATE_*.csv'):copy_file(str(file.relative_to(ROOT)))
 # Retain legacy Fig3 only as unmodified artwork, never as a current score.
 oldmanifest=ROOT/oldbase/'_build/all_figures.json';copy_file(str(oldmanifest.relative_to(ROOT)))
 figure3=next(m for m in json.loads(oldmanifest.read_text()) if m['figure']==3)
 for asset in figure3['assets'].values():
  f=Path(asset['path']);f=f if f.is_absolute() else ROOT/oldbase/f
  copy_file(str(f.relative_to(ROOT)))
 # Deliverables are byte-identical to the inspected version. Exclude private
 # layout candidates and the earlier archive. Editable objects remain editable.
 delivery=STAGE/'deliverables';delivery.mkdir(exist_ok=True)
 for directory in ['panels','source_data','manuscript','code']:
  shutil.copytree(CHECKED/directory,delivery/directory,dirs_exist_ok=True)
 files=[*CHECKED.glob('Figure*.png'),*CHECKED.glob('Figure*.pdf'),*CHECKED.glob('Figure*.svg'),CHECKED/'NicheForest_Figures_1_4_checked_with_biology_20261025_v2.pptx']
 for f in files:shutil.copy2(f,delivery/f.name)
 audit=STAGE/'audit';audit.mkdir(exist_ok=True)
 for name in ['SCIENTIFIC_AUDIT.json','FIGURE_CONTRACT.json','UNCHANGED_FIG3_ASSET_HASHES.json']:
  shutil.copy2(CHECKED/'_build'/name,audit/name)
 # The source report flags publication acceptance false, which is deliberately
 # retained. A data/code freeze and experimental validation are different states.
 versions={}
 for name in ['numpy','pandas','scipy','scikit-learn','anndata','matplotlib','scanpy','cellrank','palantir']:
  try:versions[name]=importlib.metadata.version(name)
  except importlib.metadata.PackageNotFoundError:versions[name]='not installed in this Python environment'
 (audit/'PYTHON_ENVIRONMENT.json').write_text(json.dumps({'python':sys.version,'packages':versions},indent=2))
 env=os.environ.copy();env['NICHEFOREST_COUNT_SPATIAL_AGREEMENT']='1';env['NICHEFOREST_POSITIVE_ITERATION']='1'
 check=subprocess.run([sys.executable,str(STAGE/'algorithm/validation/verify_v70_freeze_readiness_20261025.py')],cwd=STAGE,env=env,capture_output=True,text=True,encoding='utf8',errors='replace')
 (audit/'FROZEN_COPY_REPRODUCTION.log').write_text(check.stdout+'\n'+check.stderr,encoding='utf8')
 if check.returncode:raise RuntimeError('Snapshot reproduction failed; no frozen pointer published. See '+str(audit/'FROZEN_COPY_REPRODUCTION.log'))
 frozenready=json.loads((STAGE/'outputs/Freeze_readiness_v70_20261025/READINESS.json').read_text());assert frozenready['n_forests_reproduced']==36
 state={'release_id':NAME,'freeze_date_Asia_Shanghai':'2026-10-25','result_version_frozen':True,'freeze_scope':'Within-identity regional cellular-state forests, original-space visualization and conditional functional association.','model':'count/spatial agreement v70; source ensemble; alpha0.97; reciprocal30NN; fixed current source-cell roster','snapshot_raw_count_reproduction_passed':True,'all36_forests_every_parent_identical':True,'figures1_2_4_and_pptx_same_current_result':True,'figure3':'Legacy artwork unchanged; not validation of this constructor. Teammate update remains separate.','experimental_ancestry_validated':False,'causal_cross_tree_effects_validated':False,'global_optimality_claimed':False,'publication_acceptance_claimed':False,'next_revision_rule':'Any change to input, source roster, model, tests, tree or scientific interpretation requires a new release ID and new checks. Never overwrite this version.','raw_molecule_scope':'Exact original whole-cell and audited nuclear count matrices included. Raw full molecule tables are not included; this snapshot reproduces from those audited count matrices.','frozen_location':str(FINAL)}
 (STAGE/'FREEZE_STATUS.json').write_text(json.dumps(state,indent=2),encoding='utf8')
 report='''# v70状态轨迹结果冻结说明

结论：冻结当前v70建树结果，不继续为图形外观、路线长度或想要的故事调整模型。冻结对象是可复现的区域条件、身份内细胞状态轨迹及条件功能关联，并非已验证的细胞祖先谱系。

## 为什么现在可以冻结

从原始计数重新计算单元、特征、候选图、区域支持和排序后，全部36组全细胞/核内森林的节点、源点和每条父边与当前版本一致。在此快照内再次复现也通过。源点、原始细胞ID、计数、临床先验和原评分函数均有校验记录。

相同60组开发集，旧有界空间模型的状态邻接F1/排序相关均值为0.6147/0.7956，当前为0.6388/0.8334。此前导电梯度父边方案为0.3865/0.7956，无折扣通行时间方案为0.6148/0.7755，均不构成替代当前模型的综合改善依据。这些是已测试方案之间的开发比较，不是证明全局最优。

新增R2诊断仅去掉临床方向约束，固定同一节点、同一起点和同一候选图。全细胞/核内排序与当前版的Spearman相关为0.9936/0.9709，父边一致率为94.54%/89.59%。无约束版分别出现80/8297和103/8265条逆临床阶段边。保留当前明确声明的方向约束，可避免这些不符合所用临床顺序的边，同时主要排序没有完全依赖该约束。此诊断并未移除既有分期参与单元定义和源点选择，不能视为完全不使用临床信息的实验。

R0基质ECM和R1 B细胞分泌关联得到整面板留出、两种特征视图及同状态纯空间对照支持。R2仍命名为“分期约束的恶性上皮状态组织”，其独立功能证据较弱这一点保留。无需把三条都证明为实验谱系才能冻结研究版本。

## 冻结后能写什么

可以写模型重选实际父边、在开发对照中改善排序和相应图指标，并描述身份内ECM重塑、B细胞分泌相关梯度和恶性上皮状态组织。不能写成T细胞变成基质/肿瘤细胞，不能宣称肿瘤诱导了另一身份的命运变化，也不能把输入临床方向当作独立发现的准确率。

长距离边仍是状态关联，不等于细胞移动轨迹；精确父边不稳定不等于整体排序不稳定。Fig1D仍为共同给定起点的定性比较，不是独立找根或生物学准确率排名。Fig3原图未改，其历史成绩不得归属于这版新构树器。

## 文件与复现

`deliverables/`保存同一版本的图1/2/4、包含未改Fig3的12页PPTX、建树Methods/Results和全部展示源表。各小图独立对象与可编辑标题保持原样。

`outputs/Count_spatial_agreement_states_v70_20261025/ensemble/`保存完整节点、父边、单元成员、候选图、整面板留出及技术重复。`outputs/Freeze_readiness_v70_20261025/`保存重新从原计数复现与R2方向约束诊断。

`algorithm/`保存当前实现及其导入模块，相关原始全细胞计数、已审计核内计数、注释、源点、60组开发模拟输入和原评分代码均按项目相对路径保存。历史P6映射仅用于重现单元上限9的来源，不提供本次根或轨迹。

在快照根目录用本机科学Python执行`algorithm/validation/verify_v70_freeze_readiness_20261025.py`可重现全部36组父边。完整模型和功能检验入口与源代码一同保存。绘图脚本会写入其固定输出子目录，建议将快照复制到新工作目录后重跑，不在冻结目录覆盖运行。

`SHA256_MANIFEST.json`记录冻结文件的内容校验值。`FREEZE_STATUS.json`记录冻结的结论范围。数据文件中既有publication_accepted=false保留原样，它表示没有实验谱系/投稿接受认证，与本次结果版本冻结不矛盾。

后续出现真正错误或有独立证据支持的算法改进，应另建版本复核，禁止覆盖这份快照。Fig3更新、全篇文字整合、文献与投稿排版仍是独立任务，不影响这套建树结果的固定。
'''
 (STAGE/'冻结说明.md').write_text(report,encoding='utf8')
 # Every artifact, including copied raw inputs, is content-addressed. The
 # manifest excludes itself; publication pointer and zip live outside snapshot.
 manifest=[{'path':p.relative_to(STAGE).as_posix(),'bytes':p.stat().st_size,'sha256':sha(p)} for p in sorted(STAGE.rglob('*')) if p.is_file() and '__pycache__' not in p.parts and p.name!='SHA256_MANIFEST.json']
 (STAGE/'SHA256_MANIFEST.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
 # Re-read every snapshotted file before publishing; source files were copied,
 # not hard-linked to mutable working outputs.
 for row in manifest:assert sha(STAGE/row['path'])==row['sha256']
 STAGE.rename(FINAL)
 pointer=ROOT/'outputs/CURRENT_FROZEN_RESULT.json'
 if pointer.exists():raise FileExistsError('Existing result pointer requires explicit review: '+str(pointer))
 pointer.write_text(json.dumps({'release_id':NAME,'path':str(FINAL),'manifest_sha256':sha(FINAL/'SHA256_MANIFEST.json'),'scope':state['freeze_scope'],'experimental_ancestry_validated':False},indent=2),encoding='utf8')
 archive=ROOT/'outputs'/(NAME+'.zip')
 with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
  for p in sorted(FINAL.rglob('*')):
   if p.is_file() and '__pycache__' not in p.parts:z.write(p,arcname=NAME+'/'+p.relative_to(FINAL).as_posix())
 with zipfile.ZipFile(archive) as z:assert z.testzip() is None
 print(json.dumps({'frozen_release':str(FINAL),'files_hashed':len(manifest),'archive':str(archive),'archive_bytes':archive.stat().st_size,'snapshot_reproduced36_forests':True},indent=2),flush=True)

if __name__=='__main__':main()
