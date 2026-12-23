"""Assemble the figure/manuscript delivery with source tables and audit records."""
from pathlib import Path
import hashlib, json, shutil, re, zipfile
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/Publication_alignment_20261023'
P8=ROOT/'outputs/NicheForest_paper_frozen_candidate/P8_breast_biological_validation'
P9=ROOT/'outputs/NicheForest_paper_frozen_candidate/P9_multitree_vs_singletree'
FROZEN=ROOT/'outputs/NicheForest_breast_current_20261023'
BIO=ROOT/'outputs/Manuscript_method_biology_alignment_20261022'
assert (OUT/'NicheForest_Figures_1_4_aligned_with_biology.pptx').is_file(),'PPTX must be published before packaging'

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
for directory in ['figures','evidence','code','source_data/P8','source_data/P9']:(OUT/directory).mkdir(parents=True,exist_ok=True)
names={1:'Figure1_Spatially resolved reconstruction of root-conditioned trajectories',
       2:'Figure2_Soft root sharing and evidence-guided organization of trajectory forests',
       4:'Figure4_Root-conditioned trajectories resolve distinct and shared biological programs'}
for n,name in names.items():
    for ext in ['png','pdf']:shutil.copy2(OUT/f'Figure{n}_aligned.{ext}',OUT/'figures'/f'{name}.{ext}')
    shutil.copy2(OUT/f'Figure{n}_aligned.png',OUT/'manuscript'/f'{name}.png')
# The full manuscript references figures/; include the unchanged Figure 3 for compilation context.
for p in (OUT/'figures').glob('*'):pass
existing3=ROOT/'outputs/Figures_1_4_editable_PPTX/Figure3_State-constrained forests improve branch recovery across diverse trajectory regimes.png'
shutil.copy2(existing3,OUT/'figures'/existing3.name)
(OUT/'manuscript/figures').mkdir(exist_ok=True)
for p in (OUT/'figures').glob('*.png'):shutil.copy2(p,OUT/'manuscript/figures'/p.name)
manifest=json.loads((OUT/'_build/all_figures.json').read_text(encoding='utf-8'))
for m in manifest:
    for key,asset in m['assets'].items():
        p=Path(asset['path']);dest=OUT/'panels'/f'Figure{m["figure"]}_{key}_retained_source.png'
        if p.resolve()!=dest.resolve():shutil.copy2(p,dest)
        asset['delivered_panel']=str(dest.relative_to(OUT)).replace('\\','/')
(OUT/'source_data/FIGURE_PANEL_MANIFEST.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
for p in (FROZEN/'data').glob('*'):shutil.copy2(p,OUT/'source_data'/p.name)
for p in (FROZEN/'evidence').glob('*'):
    if p.is_file():shutil.copy2(p,OUT/'evidence'/p.name)
shutil.copy2(FROZEN/'CURRENT_VERSION.json',OUT/'CURRENT_VERSION.json')
for name in ['RAW_CELLS_WITH_PUBLISHED_ANNOTATIONS.csv','BRANCH_STAGE_PUBLISHED_CELL_COMPOSITION.csv',
             'BRANCH_STAGE_PROGRAM_AND_TUMOR_CONTEXT.csv','METACELL_TUMOR_NEIGHBORHOOD.csv',
             'TUMOR_CONTEXT_ANALYSIS_PROTOCOL.json','EXACT_ROOT_PUBLISHED_CELL_COMPOSITION.csv',
             'BRANCH_PROGRAM_TRANSCRIPT_ATTRIBUTION.csv']:
    shutil.copy2(BIO/name,OUT/'source_data'/name)
idx=pd.read_csv(P8/'P8_INDEPENDENT_SIGNATURE_INDEX.csv')
primary=idx.loc[idx.family.isin(['external_curated','Hallmark_2020'])];assert len(primary)==43
primary.to_csv(OUT/'source_data/P8/PRIMARY_PROGRAM_INDEX.csv',index=False)
scores=pd.read_csv(P8/'P8_INDEPENDENT_SIGNATURE_SCORES.csv')
scores=scores.loc[scores.score_id.isin(primary.score_id)]
assert scores.unit_id.nunique()==883 and len(scores)==883*43
scores.to_csv(OUT/'source_data/P8/PRIMARY_43_PROGRAM_SCORES.csv',index=False)
for name in ['P8_BRANCH_SIGNATURE_CONTRASTS.csv','P8_CONTINUOUS_PSEUDOTIME_FUNCTIONS.csv','P8_STEP_FUNCTIONAL_SCORES.csv']:
    df=pd.read_csv(P8/name);df=df.loc[df.score_id.isin(primary.score_id)]
    df.to_csv(OUT/'source_data/P8'/name,index=False)
for name in ['P8_INPUT_MANIFEST.csv','P8_CONSTRUCTION_GENE_MANIFEST.csv','P8_PREREGISTRATION.json',
             'P8_CURATED_IMMUNE_SIGNATURES.csv','P8_GENE_SET_AVAILABILITY.csv','P8_STEP_ASSIGNMENTS.csv',
             'P8_SECONDARY_PATHWAY_TESTS.csv','P8_DECISION.json']:
    shutil.copy2(P8/name,OUT/'source_data/P8'/name)
for p in P9.glob('*.csv'):shutil.copy2(p,OUT/'source_data/P9'/p.name)
provenance=[]
for row in pd.read_csv(P8/'P8_INPUT_MANIFEST.csv').itertuples():
    p=Path(row.file)
    if p.is_file():provenance.append({'file':p.name,'matches_recorded_P8_hash':sha(p)==row.sha256})
assert all(x['matches_recorded_P8_hash'] for x in provenance)
(OUT/'evidence/P8_SOURCE_HASH_RECHECK.json').write_text(json.dumps(provenance,indent=2))
scripts=['algorithm/visualization/redraw_aligned_figures_20261023.py','algorithm/visualization/build_aligned_pptx_20261023.mjs',
         'algorithm/reporting/write_aligned_explanations_20261023.py','algorithm/finalization/revise_tree_manuscript_20261023.py',
         'algorithm/finalization/freeze_breast_current_analysis_20261023.py','algorithm/finalization/package_aligned_delivery_20261023.py',
         'algorithm/validation/evaluate_breast_biological_context_20261023.py','algorithm/validation/align_published_breast_annotations_20261023.py',
         'algorithm/validation/verify_author_cell_identity_20261023.py','algorithm/validation/run_breast_identity_conditioned_candidates_20261023.py']
for name in scripts:shutil.copy2(ROOT/name,OUT/'code'/Path(name).name)
tex=(OUT/'manuscript/Manuscript_tree_revised.tex').read_text(encoding='utf-8')
cited=set()
for group in re.findall(r'\\cite\w*\{([^}]+)\}',tex):cited.update(x.strip() for x in group.split(','))
defined=set(re.findall(r'\\bibitem(?:\[[^]]*\])?\{([^}]+)\}',tex))
envs=re.findall(r'\\(begin|end)\{([^}]+)\}',re.sub(r'(?m)(?<!\\)%.*$','',tex))
stack=[];mismatches=[]
for kind,name in envs:
    if kind=='begin':stack.append(name)
    elif not stack or stack.pop()!=name:mismatches.append(name)
assert not stack and not mismatches
audit={'balanced_latex_environments':True,'new_annotation_citation_defined':'janesick2023xenium' in defined,
       'unresolved_inherited_citation_keys':sorted(cited-defined),'latex_compiled':False,
       'reason':'No TeX engine found on PATH; the supplied manuscript also contains inherited bibliography placeholders and empty sections outside the authorized edits.',
       'root_and_scoring_preservation':json.loads((OUT/'manuscript/PRESERVATION_AUDIT.json').read_text())}
(OUT/'evidence/MANUSCRIPT_SOURCE_QA.json').write_text(json.dumps(audit,indent=2))
readme='''# 本轮统一交付：2026-10-23

## 文件入口

- `figures/`：Fig1、Fig2、Fig4 的新版 PNG/PDF；Fig3 是保留的原图，未重画。
- `NicheForest_Figures_1_4_aligned_with_biology.pptx`：四张组图及 12 页详细中文解释。小图、标题分别为可移动对象；小图内部散点/连线仍是图像，独立 PDF/SVG 小图在 `panels/`。
- `manuscript/Manuscript_tree_revised.tex`：完整 LaTeX；同目录有可单独复制的建树 Methods 和 Results 片段、修改清单。
- `CURRENT_VERSION.json`：固定三个根和建树对象；`source_data/`：绘图及生物学解释的底表；`evidence/`：核验、敏感性和原始冻结审查记录。

## 已统一的关键内容

Fig1D 使用真实 CellRank、PAGA+DPT、Palantir 的既有淋巴细胞子集空间结果。Fig1C 与 Fig4D 使用核验后的原论文细胞身份。Fig4 的 P8 输入哈希已重新核对，43 项主程序与 P6 的 883 个 metacell 一致。橙色虚线为 3 条连通性连接，不画发育箭头。正文修正旧版的 membership 计数，区分原有找根/传播结果与后续扩展候选图。

## 使用边界

当前结构是可复现、带明确解释范围的主分析版本，不是全局最优的证明，也没有把原始 paper-ready FAIL 改成 PASS。主要生物学结论是免疫状态与肿瘤/基质邻域的程序组织，不是 T→B 或免疫→癌细胞的已证实谱系。外部方法空间图是上下文比较，不能代替公平量化实验。

完整 LaTeX 仍保留原稿的 Discussion 空节和未完成参考文献。本轮只修改授权的建树方法和对应结果；未安装 TeX 编译器，已检查环境配对与新引用，未声称完成编译。

`code/` 保存本轮源代码。脚本继续使用项目中已存在的原始 H5AD、候选图及早期绘图模块；此交付包不是脱离整个项目的独立建模环境。原始数据目录及旧 PPTX 未覆盖。
'''
(OUT/'README_交付说明.md').write_text(readme,encoding='utf-8')
manifest=[]
for p in OUT.rglob('*'):
    if p.is_file() and '_build' not in p.parts and p.name!='DELIVERY_SHA256.csv':
        manifest.append({'file':str(p.relative_to(OUT)).replace('\\','/'),'bytes':p.stat().st_size,'sha256':sha(p)})
pd.DataFrame(manifest).to_csv(OUT/'DELIVERY_SHA256.csv',index=False)
dest=ROOT/'outputs/NicheForest_Fig124_manuscript_delivery_20261023.zip'
with zipfile.ZipFile(dest,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for p in OUT.rglob('*'):
        if p.is_file() and '_build' not in p.parts:z.write(p,'Publication_alignment_20261023/'+str(p.relative_to(OUT)))
print('Delivery archive:',dest,'files',len(manifest),'bytes',dest.stat().st_size,flush=True)
