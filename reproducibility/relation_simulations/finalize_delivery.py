"""Write factual Chinese interpretation and manuscript integration from all results."""
from pathlib import Path
import hashlib
import json
import zipfile
import csv
import sys
import pandas as pd

HERE=Path(__file__).resolve().parent

def render(frame):return frame.to_csv(index=False)

def main():
    analysis=HERE/'analysis';summary=pd.read_csv(analysis/'summary_metrics.csv');paired=pd.read_csv(analysis/'paired_intervals.csv');status=pd.read_csv(analysis/'all_execution_status.csv');verification=json.loads((analysis/'VERIFICATION.json').read_text())
    text='# Phase B/C/D 新独立模拟正式结果\n\n'
    text+='本次采用已批准的项目Phase B/C/D原源码，源哈希通过核验。数据来自新生成器，研究对象是给定根、状态、分支和初始伪时间下的关系分析，以及受控候选图上的局部修复。既有1170组signed-LR数据和480组partial-rank校准均未重新执行，也未混入本次分母。\n\n'
    text+='## 完成与失败\n\n'+status.groupby(['experiment','status']).size().to_string()+'\n\n'
    text+='源协议与阈值在正式数据生成前锁定。pilot与正式种子分离。原pilot的分支列名合并错误已修正，只重算适配与评分，完整错误痕迹保留。生产失败情况以上表及all_execution_status.csv为准，没有替换不利案例。\n\n'
    text+='## A 环境调整\n\n下面完整列出三个效应等级与四个环境情景的Full/no_env核心指标。均值为独立case宏平均，Precision无调用时为NA。配对差为Full减no_env，负FPR差表示误报较少，负recall差表示召回损失。区间为5000次独立case bootstrap的描述性区间，无细胞伪重复。\n\n```csv\n'
    a=summary[(summary.experiment=='A')&summary.metric.isin(['promotion_recall','inhibition_recall','precision','f1','fpr','wrong_sign_rate','direction_accuracy'])]
    text+=render(a[['scenario','effect','arm','metric','mean','ci_low','ci_high','n_valid','n_planned']])+'```\n\n完整配对差见paired_intervals.csv。准确测量的环境proxy也含Poisson测量噪声，不能称作直接观测真环境。遗漏场景的第二环境变量从未输入算法。\n\n'
    text+='## B 主要关系与附加signature\n\n```csv\n'+render(summary[(summary.experiment=='B')&summary.metric.isin(['recall','collision_recall','conditional_signature_recall','collision_precision','collision_fpr','branch_accuracy'])][['scenario','arm','metric','mean','ci_low','ci_high','n_valid','n_planned']])+'```\n\n条件signature召回只有primary正确检测的真signature对才有分母，须与端到端结果并列。所有漏检仍在端到端分母中。分支及定位状态/细胞TP/FP/FN保存在all_relation_results.csv，绝不能把拒绝行中的event_type当作正式调用。primary_only与空间参考属于辅助对照。\n\n'
    text+='## C 局部结构修复\n\nC在任何正式C数据生成前，按协议补入12个独立过渡基因，并通过独立pilot后单独锁定；基因总数为180，生成细节与哈希见C_GENERATOR_AMENDMENT.md、C_PROTOCOL_LOCK.json。这些基因由预定真实状态群生成，未按算法成本或正式结果反推。\n\n```csv\n'+render(summary[(summary.experiment=='C')&summary.metric.isin(['edge_f1','branch_ari','swap_precision','correction_recall','false_modification'])][['scenario','arm','metric','mean','ci_low','ci_high','n_valid','n_planned']])+'```\n\n完整结构检查在topology_per_case_metrics.csv及completeness_audit.csv。Swap Precision为NA表示没有换边，不能解释为100%正确。正确初始树和不可搜索真父边的Correction Recall为NA。假修改率只在correct/null_error/ineligible/unavailable_parent这些应拒绝场景解释。\n\n'
    text+='四臂使用同一根图距离规则重算顺序，结果列名pseudotime_spearman_graph_depth。该顺序与原输入tau是不同定义，不能把顺序变化都归因于边修复。直接局部算子的T1即本实验的Tfinal，本次没有评估Phase D后续孤立分量修剪阶段，也没有评价从原始计数完成建树的端到端流程。Oracle提供真关系和真分支，仍不提供真父边。\n\n'
    text+='## 解释边界\n\n任何新增模拟优势仅适用于锁定生成机制、测量面板、样本量和候选接口；任何不利条件须一同报告。单切片event-local Phase B与分组OOF signed-LR的统计单位和检验语义不同。当前乳腺接触图仍为描述性候选，模拟结果不会自动赋予真实患者的因果、谱系或促进抑制结论。\n'
    (HERE/'RESULTS_CN.md').write_text(text,encoding='utf-8')
    integration='# Paper integration\n\n本研究为新独立模拟，应置于Methods的Cross-trajectory relation validation小节，并在Supplementary Methods写明生成机制、已知根/状态/分支输入、pilot分离、完整阈值和独立case重采样。不得将其标作1170 signed-LR的复算。\n\n'
    integration+='## Experiment A\n\n支持讨论环境程序调整在四种可观测性条件下的影响。Results应同时引用Full/no_env的召回、FPR、NA分母及配对差，而不是只挑误报下降。建议图A置于环境调整消融小节，所有弱效应、带噪、遗漏情景进入补充表。准确测量场景的实际配对差见下表；设计建议不作为事先注册的联合成功检验。\n\n```csv\n'
    integration+=render(paired[(paired.experiment=='A')&paired.scenario.eq('measured')&paired.metric.isin(['recall','fpr'])])+'```\n\n'
    integration+='## Experiment B\n\n支持对“primary之后附加signature”的实现与表现进行分层说明。图B及完整primary/signature/定位分母适合关系类型识别小节。若端到端召回弱，即使条件召回较高，也只能报告“primary检出后的signature表现”，不能声称整体collision高准确率。空间接触基线用于显示几何接近的局限。\n\n'
    integration+='## Experiment C\n\n支持受控错误边与拒绝场景下的局部换边检查。图C和结构检查适合Guarded topology refinement小节，Oracle为上界参考。任何Full相对Baseline或Local-cost-only的改善都必须报告具体情景和配对区间。若没有改善，应保留负结果并限制方法性主张。\n\n```csv\n'+render(paired[(paired.experiment=='C')&paired.metric.eq('edge_f1')])+'```\n\n'
    integration+='## 仍缺乏证据的结论\n\n- 当前乳腺两条候选接触的真实促进/抑制作用及临床独立重复。\n- 从原始表达自动发现根、状态和候选图后的完整端到端关系/修复准确率。\n- 未测环境下普遍消除假相关的能力。\n- 与signed-LR 1170结果可互换的统计解释。\n- 真实谱系、细胞迁移和干预因果效应。\n- C后续修剪阶段及其他候选图/生成机制的泛化。\n\n主文是否采用具体优势应以RESULTS_CN.md和全部原表为准，保留所有失败、不利条件和NA。\n'
    (HERE/'PAPER_INTEGRATION.md').write_text(integration,encoding='utf-8')
    (HERE/'RUN_COMMANDS.md').write_text('# Reproduction\n\nUse the recorded Python environment and install requirements.txt. Run in an independent working copy.\n\n```sh\npython run_experiments.py pilot --experiment all --workers 12\npython run_experiments.py formal --experiment A --workers 12\npython run_experiments.py formal --experiment B --workers 12\npython run_transition_refinement.py pilot --workers 12\npython run_transition_refinement.py formal --workers 12\npython verify_delivery.py\npython score_results.py\npython make_figures.py\npython finalize_delivery.py\n```\n\nThe released PROTOCOL_LOCK.json must match the included sources. Keep existing checkpoints to inspect saved results. Fresh refitting requires preserving the frozen protocol and regenerating files in a fresh directory. Do not overwrite the original project snapshots.\n',encoding='utf-8')
    if '--reports-only' not in sys.argv:
        with (HERE/'MANIFEST.csv').open('w',encoding='utf-8',newline='') as f:
            writer=csv.writer(f);writer.writerow(['relative_path','bytes','sha256'])
            for path in sorted(HERE.rglob('*')):
                if path.is_file() and path.name!='MANIFEST.csv' and '__pycache__' not in path.parts:
                    writer.writerow([path.relative_to(HERE).as_posix(),path.stat().st_size,run_digest(path)])
    print('Wrote full Chinese report, manuscript integration, commands and file inventory.')

def run_digest(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()

if __name__=='__main__':main()
