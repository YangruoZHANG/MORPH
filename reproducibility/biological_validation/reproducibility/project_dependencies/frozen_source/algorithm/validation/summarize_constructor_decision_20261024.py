"""Preserve unsuccessful tests and prevent an experiment becoming 'final'."""
from pathlib import Path
import json,hashlib
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/Constructor_decision_audit_20261024'

def main():
    OUT.mkdir(exist_ok=True)
    experiments=[
        ('State-consistent parents','Program_consistent_forest_v29_20261024/locked_independent_confirmation/DECISION.json'),
        ('Unconstrained local-state geometry','Local_state_geometry_v31_20261024/independent_simulation/DECISION.json'),
        ('Molecular-spatial Pareto refinement','Pareto_local_state_v32_20261024/independent_simulation/DECISION.json')]
    rows=[]
    for name,rel in experiments:
        p=ROOT/'outputs'/rel;a=json.loads(p.read_text())
        lo,hi=a['paired_stratified_bootstrap95CI']
        rows.append({'method':name,'independent_simulator_draws':a['n_fresh_independent_simulator_draws'],'mean_original_state_edge_F1_gain':a['mean_state_edge_F1_gain'],'paired_stratified_CI95_low':lo,'paired_stratified_CI95_high':hi,'worst_condition_mean_gain':a['worst_condition_mean_gain'],'registered_gate_pass':a['gate_pass'],'decision_source':str(p.relative_to(ROOT))})
    table=pd.DataFrame(rows);table.to_csv(OUT/'REGISTERED_INDEPENDENT_DECISIONS.csv',index=False)
    effects=pd.read_csv(ROOT/'outputs/Real_program_consistency_v29_20261024/molecule_holdout/PAIRED_EFFECT_SUMMARY.csv')
    effects.to_csv(OUT/'REAL_MOLECULE_HOLDOUT_EFFECTS.csv',index=False)
    root=ROOT/'outputs/NicheForest_current_research_freeze_20261024/data/CANONICAL_SPATIAL_ANCHORS.csv'
    root_table=pd.read_csv(root)
    root_table.to_csv(OUT/'UNCHANGED_CANONICAL_ANCHORS.csv',index=False)
    audits=[]
    for version,folder in [('v29','Real_program_consistency_v29_20261024'),('v30','Spatial_program_consistency_v30_20261024'),('v31','Local_state_geometry_v31_20261024'),('v32','Pareto_local_state_v32_20261024')]:
        path=ROOT/'outputs'/folder
        cases=[json.loads(p.read_text()) for p in path.glob('R*_*/*AUDIT.json') if p.name=='CASE_AUDIT.json']
        changed=sum(c['changed_actual_parent_edges'] for c in cases)
        audits.append({'version':version,'n_fitted_forests':len(cases),'total_changed_actual_parent_edges':changed})
        status={'publication_final_accepted':False,'use_as_final_figure':False,'status':'Experimental result only. Do not choose by highest version number, file modification date or visual path length.','selection_basis':'Registered independent decision and biological interpretation scope; failed gates have not been changed.'}
        if version=='v29':status['supported_scope']='Positive held-out upstream-program emission effects in three illustrated cohorts from one section. Does not demonstrate topology superiority or tissue lineage.'
        elif version=='v30':status['supported_scope']='Within-original-graph spatial minimum conditional on the v29 upstream program. No independent superiority acceptance.'
        else:status['registered_simulation_gate_pass']=False
        (path/'NOT_A_PUBLICATION_FINAL.json').write_text(json.dumps(status,indent=2),encoding='utf-8')
    pd.DataFrame(audits).to_csv(OUT/'GENUINE_PARENT_RECONSTRUCTION_CHANGES.csv',index=False)
    status={'requested_publication_final_completed':False,'all_three_recent_independent_gates_failed':True,'do_not_promote_latest_experimental_directory':True,'root_coordinate_file_sha256':hashlib.sha256(root.read_bytes()).hexdigest(),'main_PPTX_or_manuscript_promoted':False,'fig3_modified':False,'original_scoring_modified':False,'biological_replicates':1,'valid_result_scope':'Within-identity conditional state ordering and measured program associations. No observed cell-ancestry, physical migration or cancer-induced cross-identity transformation.','why_stopping_model_selection_here':'Repeatedly proposing additional hypotheses until one test becomes significant would not establish the requested biological optimum. The positive molecular finding is retained, but failed topology/spatial-trajectory requirements remain failed.'}
    (OUT/'DECISION.json').write_text(json.dumps(status,indent=2),encoding='utf-8')
    lines=['# 构树改进的实际结果与冻结决定','',
           '## 决定','',
           '本轮已经修改和运行构树代码，但没有得到满足全部要求、可作为论文最终结果的版本。三个最近的独立模拟验收均未通过，不能把最新版目录、较长轨迹或更清晰的图视为最终模型。未把这些实验图替换进正式 PPTX 或论文。Fig3、原找根算法及原评分函数未修改。','',
           '## 问题究竟在哪里','',
           '1. 原候选图主要由表达空间的互为30近邻组成。它可以连接组织中相距很远、但表达状态相似的细胞。原空间代价 0.1d/(d+350) 在长距离处饱和，相距数毫米的边不会受到持续增加的惩罚。','2. 将空间边硬限制在150微米内会切断大量原图路径，使源点可到达的局部轨迹骤短。移除这一限制则暴露长距离分子状态边，投影成大幅折返。两种现象是建模目标冲突的表现，不是更换画法就能解决。','3. 固定空间锚点、源区域内的多个真实源细胞、单个谱系祖细胞是三种不同对象。当前模型使用的是前两者，不能把一个区域内不同身份的细胞都写成某个T细胞的后代。','4. 当前全局伪时序是条件分子状态顺序，不等于细胞在切片上移动的时间。全局功能面板关联通过检验，也不能自动转移成某条新选空间路线的显著性或真实祖先关系。','',
           '## 实际修改与验收','']
    for row in rows:
        lines+= [f"### {row['method']}",'',f"使用新模拟集 {row['independent_simulator_draws']} 组，原评分函数的状态映射边 F1 平均变化 {row['mean_original_state_edge_F1_gain']:+.6f}，分层配对 bootstrap 95% CI [{row['paired_stratified_CI95_low']:+.6f}, {row['paired_stratified_CI95_high']:+.6f}]。最差条件平均变化 {row['worst_condition_mean_gain']:+.6f}。注册验收：未通过。",'']
    lines+=['第一种修改重选真实父边，使父节点优先来自同一学习表达状态。第二种增加同状态内真实细胞的 Gabriel 局部候选，再在固定顺序下选最短空间父边，不设置半径或曲率参数。第三种要求局部候选同时不增加经验转录本比例的 Hellinger 距离和空间距离，不设置二者的加权系数。它们都保留实际坐标、源点和全局顺序；新增局部候选的版本明确改变了候选图，没有假称图不变。','',
            '第二种的整体 F1 有正向改善，但空间混杂条件退步超过预定门槛，因此仍拒绝冻结。第三种加上分子不劣约束后，未检出稳定的整体 F1 优势。失败门槛没有改成通过。','',
            '## 可以保留的正面发现','']
    for r in effects.itertuples():lines.append(f"- {r.root_id} {r.identity}：留出分子程序对数预测得分增加 {r.program_log_score_gain_per_molecule:.6f}/molecule，三个技术划分均为正。")
    lines+=['','三种空间分块尺度的联合校正 q=0.0001。它们来自同一组织切片的三次分子划分，不是三个独立生物学重复。局部几何版本保持每个父节点的学习程序标签完全相同，因此相同程序预测分布的结果属于可证明的不变量，不应称为又完成了一次独立生物学验证。新父细胞自身的次要预测分数没有继承。','',
            '## 三条过程能解释到哪一步','',
            '- R0 基质细胞：较低至较高的基质重塑相关程序。身份仍为原研究注释的 Stromal，不能写成T细胞转变为基质细胞，也未证明肿瘤诱导了该过程。','- R1 B细胞：初始相关程序下降、分泌相关程序升高。这支持B细胞内部的分泌状态连续体。横断面顺序不等于观察到了每一条B细胞到浆细胞的真实谱系。','- R2 恶性上皮：基底样、腔面样、增殖及CLDN4/CEACAM6相关状态差异。DCIS/浸润方向使用了临床注释先验，不能再将该方向当成独立发现。','',
            '## 比较方法与指标的边界','',
            '原状态映射边 F1 来自真实细胞边到模拟真值状态的映射，是未定向边集合的恢复指标，不是实际细胞祖先识别率，也不是箭头方向准确率。CellRank、PAGA+DPT、Palantir 的现有原始空间图使用共同抽样细胞和共同提供的起始细胞，不能当成自动找根的完整比较。额外保存了三个重复、三类示例的9组匹配输入本方法控制，并核对原始细胞ID、计数、坐标与起始细胞完全相同；没有凭轨迹长度宣称其他方法更差。','',
            '## 为什么没有同步发布新PPT和正文','',
            '用户要求先有生物学合理且经检查的最终模型，再同步Fig1/2/4、PPTX与建树Methods/Results。当前尚未达到这一条件。把失败版本写进正文并标成最优，会掩盖真实的稳健性问题。现有正式交付保留，没有被实验版本覆盖。','',
            '## 证据文件','',
            '本目录包含注册独立验收汇总、真实分子留出效应、固定锚点和实际换边数量。各CSV记录具体源文件。完整模拟计数、真值、原评分全输出及实际父边保留在对应实验目录，可逐项复核。','']
    (OUT/'构树改进结果与未冻结原因.md').write_text('\n'.join(lines),encoding='utf-8')
    print(table.to_string(index=False));print(pd.DataFrame(audits).to_string(index=False))

if __name__=='__main__':main()
