"""Explicit, result-dependent judgments using the protocol's prespecified goals."""
from pathlib import Path
import pandas as pd
import numpy as np

HERE=Path(__file__).resolve().parent

def main():
    out=HERE/'analysis';summary=pd.read_csv(out/'summary_metrics.csv');paired=pd.read_csv(out/'paired_intervals.csv');extra=pd.read_csv(out/'B_signature_strength_results.csv');struct=pd.read_csv(out/'topology_per_case_metrics_with_rates.csv')
    judgments=['\n\n## Based on the completed results\n']
    chinese=['\n\n## 按实际配对结果解释\n']
    for effect in [.15,.35,.65]:
        values=paired[(paired.experiment=='A')&paired.scenario.eq('measured')&paired.effect.eq(effect)].set_index('metric')
        full=summary[(summary.experiment=='A')&summary.scenario.eq('measured')&summary.effect.eq(effect)&summary.arm.eq('full')].set_index('metric')
        fpr=values.loc['fpr'];recall=values.loc['recall']
        line=f"准确环境测量、效应{effect:g}：Full减no_env的FPR差={fpr.mean_difference:.4f} [{fpr.ci_low:.4f}, {fpr.ci_high:.4f}]，召回差={recall.mean_difference:.4f} [{recall.ci_low:.4f}, {recall.ci_high:.4f}]。"
        line+= '配对区间支持该条件的误报下降。' if fpr.ci_high<0 else '配对区间没有支持该条件的误报下降。'
        line+= f" Full召回={full.loc['recall','mean']:.4f}；设计中的0.8召回参考只作建议，不标作事先注册的联合成功门槛。"
        chinese.append('- '+line);judgments.append('- A. '+line)
    for scenario in ['promotion_signature','inhibition_signature']:
        values=summary[(summary.experiment=='B')&summary.scenario.eq(scenario)&summary.arm.eq('full')].set_index('metric')
        unconditional=values.loc['collision_recall','mean'];conditional=values.loc['conditional_signature_recall','mean'];branch=values.loc['signature_branch_accuracy','mean']
        line=f"{scenario}：端到端signature召回={unconditional:.4f}，primary正确检出后的条件召回={conditional:.4f}，正确signature检出后的分支定位准确率={branch:.4f}。"
        line+= '协议未为B预先设定0.8通过门槛；应描述实际端到端表现，并列报告假阳性及逐强度结果，不能用条件召回替代整体性能。'
        chinese.append('- '+line);judgments.append('- B. '+line)
    for scenario in ['recoverable','ambiguous']:
        values=paired[(paired.experiment=='C')&paired.scenario.eq(scenario)&paired.metric.eq('edge_f1')&paired.comparison.eq('Full Refinement minus Baseline Tree')].iloc[0]
        line=f"C {scenario}：Full减Baseline的Edge F1差={values.mean_difference:.6f} [{values.ci_low:.6f}, {values.ci_high:.6f}]。"
        line+='可报告该受控情景的结构改善，是否安全还需同时检查swap precision与应拒绝情景。' if values.ci_low>0 else '区间没有支持稳定的正向结构改善，不能将其写成已证明的修复优势。'
        chinese.append('- '+line);judgments.append('- C. '+line)
    checks=struct[['connected','acyclic','root_protected','candidate_legal']].all().all()
    chinese.append('- 四臂全部结构完整性检查'+('通过。' if checks else '存在失败，详见逐实例表。'))
    for name,lines in [('RESULTS_CN.md',chinese),('PAPER_INTEGRATION.md',judgments)]:
        p=HERE/name;p.write_text(p.read_text(encoding='utf-8')+'\n'.join(lines)+'\n',encoding='utf-8')
    print('Wrote conditional claims and limits from the prespecified result thresholds.')

if __name__=='__main__':main()
