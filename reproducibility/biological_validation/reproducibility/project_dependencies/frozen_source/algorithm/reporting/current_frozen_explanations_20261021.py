"""Create interpretation text linked to frozen P6/P8 data, not display markers."""
from pathlib import Path
import json
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/Current_frozen_figures_corrected_20261021'
BUILD=OUT/'_build'
P8=ROOT/'outputs/NicheForest_paper_frozen_candidate/P8_breast_biological_validation'
STORY=ROOT/'outputs/Figures_1_4_explained_20261021/_build/figure4_step_story_evidence.csv'
P=[]
def page(title,sections,image=None,table=None,notes=''):
    P.append(dict(title=title,sections=[dict(heading=a,text=b) for a,b in sections],image=image,table=table,notes=notes))

meanings={
 'G2/M checkpoint':'细胞进入有丝分裂前的检查与分裂相关活动，反映细胞周期状态。',
 'Proliferation':'细胞周期与增殖相关表达，指细胞处于活跃增殖状态，可叠加于不同细胞身份。',
 'Naive/memory T':'初始或记忆T细胞相关表达特征，涉及淋巴细胞维持与归巢，不能单独确定具体T亚型。',
 'Xenobiotic Metabolism':'外源物处理、解毒及相关代谢酶表达，表示代谢适应。',
 'Inflammatory Response':'细胞因子、炎症调节及免疫应答相关表达。',
 'T-cell core':'T细胞受体与淋巴细胞身份相关的基础表达特征。',
 'Adipogenesis':'与脂质处理和代谢调节相关的基因集合。在这里描述表达程序，不表示淋巴细胞变成脂肪细胞。',
 'Myogenesis':'肌动蛋白、收缩与细胞结构相关表达可参与该集合。在这里解释为结构重塑相关特征，不命名为肌细胞分化。',
 'IL-6/JAK/STAT3':'IL-6相关信号经JAK/STAT3传递的表达特征，与炎症刺激和细胞应答有关。',
 'E2F targets':'E2F调控的DNA复制与细胞周期相关基因表达。',
 'Estrogen response late':'雌激素应答基因集合相关表达，包含激素调节与生长相关特征，不能据此确定雌激素受体状态。',
 'Glycolysis':'葡萄糖分解利用相关表达，反映能量代谢需求及代谢状态。',
 'Coagulation':'凝血、细胞外环境及组织应答相关基因集合，不代表在切片上直接观察到凝血事件。',
 'B-cell signature':'B细胞相关表达集合，用来比较分支之间的身份相关信号。混合metacell也可能带有该信号。',
 'Androgen Response':'雄激素应答基因集合相关表达，表示共享的激素或生长调节特征。',
 'Myeloid-like':'髓系相关表达特征，可反映免疫状态差异或metacell内的细胞组成差异。',
 'IL-2/STAT5':'IL-2相关信号经STAT5传递的表达特征，与淋巴细胞存活、扩增和功能调节相关。',
}
branches={
 'R0':[('b0','G2/M检查点、增殖、初始/记忆T相关、外源物代谢这些程序在有序状态中相继成为相对突出的信号。'),('b1','根附近突出炎症应答，主干突出增殖，后续状态突出外源物代谢。末段状态只有1个metacell。')],
 'R1':[('b0','本次状态摘要只保留了root状态，突出T-cell core。不能从这张阶段表补出不存在的后续阶段。'),('b1','脂质与代谢相关程序之后，出现结构重塑、外源物代谢和IL-6/JAK/STAT3相关表达。'),('b2','细胞周期相关程序之后，出现激素应答、糖酵解与凝血/组织应答相关表达。')],
 'R2':[('b0','主干出现B-cell signature，较晚状态突出雌激素应答相关程序。较晚状态只有2个metacell。'),('b1','有序状态分别突出雄激素应答、结构重塑、髓系相关特征和IL-2/STAT5信号。')],
}

page('这套图使用同一套冻结结果',[
 ('三个根固定不动','R0/C13固定为MC1011，R1/C00固定为MC0241，R2/C21固定为MC2015。绘图过程不重新找根，也不按图形是否好看来替换起点。'),
 ('建树与富集对应起来','Fig. 1、Fig. 2使用P6/T0。Fig. 4使用同一批883个metacell及其P8/P9分析。Fig. 3属于独立模拟与方法比较实验，不把模拟分数混入breast生物学结论。'),
 ('降维只负责展示','本次重新计算表达空间UMAP，使用表达矩阵、固定参数与随机种子，不输入轨迹、根标签或富集结果。UMAP换位置不会改变原始切片坐标、根节点和T0边。'),
 ('保留的最终拓扑','breast共974条fine edge、7条分支。6个跨树候选没有达到正式调用标准，因此Tfinal与T0相同。图中的候选连线没有成为新增的生物学相互作用。')
],notes='P6_BREAST_DECISION.json; P65_ROOT_TOPOLOGY_AND_PROVENANCE.csv; P12_FREEZE_STATUS.json。当前冻结候选结果不等同于paper-final PASS发布。')

page('Fig. 1：背景细胞身份与轨迹程序分别怎么看',[
 ('颜色具体表示什么','局部图彩色点使用准备好的原始细胞粗注释。蓝色是T-cell annotation，青绿是NK-cell annotation，紫色是B-cell annotation，金色是myeloid annotation，粉色是tumor/epithelial。各图图例只列出实际出现的颜色。'),
 ('为什么附近会出现多种细胞','P6在metacell层面建树，一个metacell可以包含多种原始细胞注释。切片局部背景显示保留节点周围210个坐标单位以内、同时靠近路径的真实邻近细胞，也包括不属于该树的空间背景。另一种颜色表示局部组成不同，不能直接解释成细胞跨谱系转化。'),
 ('黑线与箭头表示什么','黑线由正式T0边组成，沿原始切片位置连接，没有移动节点去拼成树。箭头按该root的伪时序增加方向显示，并列时沿根向外的树顺序标注。星号是固定根，空心圆是选中的分支末端。'),
 ('功能过程从哪里来','增殖、代谢、炎症信号等解释来自P8的基因集评分与有序状态分析，分别列在后续分支解释页。背景颜色回答细胞注释，功能评分回答该状态突出哪些生物活动。')
])

comp=pd.read_csv(P8/'P8_CELL_COMPOSITION.csv')
story=pd.read_csv(STORY)
for r,root,label in [('R0',1011,'C13'),('R1',241,'C00'),('R2',2015,'C21')]:
    rows=comp[(comp.root_id.eq(r))&comp.scope.eq('root')&comp.annotation_level.eq('cell_type_coarse')].sort_values('fraction',ascending=False).head(4)
    ctext='，'.join(f'{x.cell_type}约{x.fraction*100:.1f}%' for x in rows.itertuples())
    interpretations='\n'.join(f'{r}_{b}：{t}' for b,t in branches[r])
    page(f'{r}／{label}：切片上的组成与分支解释',[
      ('先认根，再沿线看分支',f'星号固定为MC{root:04d}。局部图保留同一T0的所有分支代表路径，不沿用旧A0展示锚点，也不沿用旧版上皮或T亚型发育链名称。'),
      ('该root覆盖的原始细胞组成',ctext+'。这些是整个root所代表的原始细胞比例。局部图同时显示路径附近其他细胞作为空间背景，因此局部颜色比例不等于root组成。'),
      ('从P8读取的具体过程',interpretations),
      ('这张图表达的生物学结论','同一root下连接了表达程序不同的状态，分支保留各自的空间走向。这里的过程是状态和功能程序的有序变化，不把混合注释强行写成一种成熟细胞变成另一种成熟细胞。')
    ],image=str(OUT/f'panels/Fig1_C{int(r[1])+1}.png'))
    for b,summary in branches[r]:
        ss=story[story.branch_id.eq(f'{r}_{b}')].sort_values('step_order')
        table=dict(headers=['状态','节点数','中位伪时序','突出程序','具体生物学含义'],
          rows=[[str(x.state_id),str(x.n),f'{x.median_tau:.3f}',x.primary_program,meanings.get(x.primary_program,'对应基因集合的相对表达特征。')] for x in ss.itertuples()],
          widths=[170,120,170,320,660])
        page(f'{r}_{b}：每个阶段的程序具体是什么意思',[
          ('沿冻结状态读取',summary),
          ('表中“突出”的含义','这些程序是既定P8评分与状态摘要选出的相对突出信号，不表示每个状态只表达这一种程序。表内节点数为该分支状态的metacell数。'),
          ('连续性证据','阶段摘要来自固定的T0状态。P8另行检验程序与连续伪时序的关联，避免仅靠早中晚分箱给出过程结论。')
        ],table=table,notes=f'P8_STEP_FUNCTIONAL_SCORES.csv与冻结阶段摘要，branch={r}_{b}。Hallmark集合名称按原始基因集解释，不作为细胞类型命名。')

page('Fig. 2：候选图、软归属与保留轨迹',[
 ('A：允许哪些连接成为候选','三个小图分别显示各root支持范围内的合法候选边。候选图比最终代表图更密集，因为它展示建树前可供选择的连接，不代表这些连接全部进入结果。'),
 ('B：一个metacell可以得到多个root支持','B1颜色对应最大soft membership的root。B2按至少0.20的支持值区分单root与多root支持。B3用归一化熵显示支持是否分散，值越高代表归属越不集中。'),
 ('C：轨迹与伪时序来自同一结果','切片图和UMAP图显示相同T0边的不同投影。伪时序表示root条件下的相对次序，颜色由深变浅。不同root的相同数值不能直接当作相同真实时间。'),
 ('E：建树筛选后的结构','候选图包含大量可行连接，代表图只显示T0中有依据的路径。完整974条边仍保存在源数据中，展示稀疏化没有修改模型结果。')
])
page('Fig. 2D：促进、抑制与碰撞候选的含义',[
 ('图中实际测试了什么','6个候选来自P6已记录的有序root对，包含promotion-like和inhibition-like候选。空间图标出候选局部支持位置，E1为R0到R1的促进样候选，E2为R0到R2的抑制样候选。'),
 ('候选标签如何理解','促进样或抑制样描述检测器测试的关联假设。碰撞描述树或支持区域接近的情境，本次冻结表没有独立正式collision调用，不能为了补齐三类而新增事件。'),
 ('结果是什么','6个候选全部未通过正式调用门槛。模型保留原有T0，没有根据这些候选新增或删除树边。虚线不代表细胞移动路线，也不表示已经证明的分子调控。'),
 ('图上能看见的模型作用','候选生成与正式结论分开呈现。空间接近可以触发检查，但证据不足时模型不据此修改拓扑。')
],image=str(OUT/'panels/Fig2_D1.png'))

page('Fig. 3：模拟比较的分数分别回答什么',[
 ('A：已知真值的模拟重建','原点标签、预测分支、伪时序和有向树描述同一模拟数据。A5保留全部真值边和预测状态边，用于比较结构，不用真实breast组织代替模拟真值。'),
 ('B：1,000组配对数据','两种方法都获得真值root。Coverage衡量覆盖，Branch ARI衡量分支一致性，State-edge F1衡量状态连接恢复，伪时序相关衡量排序。配对差值为NicheForest减Root-MSF。'),
 ('B的主要结果','Branch ARI均值提高约0.079，增益在歧义较强的条件更明显。其余指标保留图中实际数值，不把分支恢复的改善扩大为所有指标都更优。'),
 ('C：历史方法的背景比较','C使用另一组7个模拟集。方法的输入与原生起点假设不同，因此C作为上下文比较，与B的1,000组配对实验分开解释。')
])

for key,title,sections in [
 ('A','Fig. 4A：根、分支和状态的嵌套结构',[
  ('每一圈画什么','中心显示883个唯一metacell。内圈按root分组，中圈按7条冻结分支分组，外圈按有序状态分组。圈层描述同一批数据的组织层次。'),
  ('颜色代表什么','外圈颜色对应状态中突出的程序大类，例如免疫身份、细胞周期、免疫信号、代谢、组织重塑。它们描述表达活动，不是互斥细胞类型。'),
  ('旁边的对照说明什么','在相同883个metacell上，多树相对复杂度匹配全局树的程序分离度增加0.057、纯度增加0.154。连续性差值为−0.063，图中仍保留实际方向。')]),
 ('B','Fig. 4B：43个独立主程序的分支差异',[
  ('横纵轴与颜色','行是外部定义的43个主程序，列是冻结分支。红色和蓝色分别表示相对更高或更低的标准化分支效应，不能把颜色直接读成基因表达绝对高低。'),
  ('独立具体指什么','评分先移除50个用于精细分支归属的HVG。外部curated signature和Hallmark定义提供主证据，GO和Reactome提供后续过程解释。'),
  ('分支差异的结果','7条分支均达到预设程序特异性门槛。R0两分支的B-cell signature差异方向相反，R2两分支的Complement差异方向相反，这些是分支程序差异，不授权命名新的细胞谱系。')]),
 ('C1','Fig. 4C：同一生物程序地图上的四种读法',[
  ('C1与C2','C1按冻结分支着色，观察不同root和分支在程序空间中的分布。C2在同一坐标中改用root条件伪时序着色，观察排序与程序空间位置的关系。'),
  ('C3','C3按优势程序模块着色。例如淋巴身份、髓系/APC身份、细胞周期、炎症信号、应激代谢、合成生长及组织重塑。相同空间位置的改色帮助解释分支对应的功能背景。'),
  ('C4','C4显示相同metacell的复杂度匹配全局树。所有对照共享数据和程序地图，区别来自树组织方式。圆盘是Poincaré-style展示，不当作组织坐标或实际发育时间。')]),
 ('D1','Fig. 4D：程序状态落在哪些组织区域',[
  ('四张小图选择了哪些分支','分别选择R0-b0、R1-b1、R1-b2和R2-b1，把这些分支的有序状态放回切片。灰色提供组织参照，彩色标记或轮廓显示对应状态的位置。'),
  ('读图的顺序','先在每张图顶部读取S0、S1等状态的程序名称，再看相同颜色落在哪些区域。这样把程序差异与空间分布对应起来。'),
  ('可得到的结论','不同有序状态占据不同组织区域，支持状态相关的空间组织。轮廓不表示细胞在切片上的移动，也不单独证明早期细胞迁移到晚期区域。')]),
 ('E','Fig. 4E：分支特异与共享的富集模块',[
  ('扇区与连带','一侧扇区是冻结分支，另一侧扇区是富集功能模块。连带依据既定的次级富集结果汇总，表现哪些分支与哪些模块相联系。'),
  ('共享是什么意思','多个分支连接同一模块，表示它们共享相关基因集合的富集信号。它不表示这些分支之间存在细胞转化、物理接触或直接调控。'),
  ('怎样与B图配合','B图比较独立主程序的分支效应，E图概括GO/Reactome次级功能富集。二者提供不同层面的解释，不能把次级模块当成独立重复实验。')])]:
    page(title,sections,image=None,notes=f'Fig4 {key}; P8/P9 frozen results. See corresponding figure panel and original source tables.')

page('程序名不是细胞名称：几种最容易误读的标签',[
 ('Adipogenesis和Myogenesis','在本数据里分别读取脂质代谢相关程序与结构重塑相关程序。它们是基因集名称，不意味着免疫细胞真的分化成脂肪细胞或肌细胞。'),
 ('激素应答与Coagulation','雌激素或雄激素应答集合可以反映共享的调节表达。Coagulation包含凝血及组织应答相关成分，不能据此报告切片中发生了凝血或确定受体临床分型。'),
 ('检查点与细胞毒状态','检查点相关基因参与免疫抑制或活化应答。细胞毒程序涉及杀伤相关分子。单一集合分数不足以把细胞完整命名为终末耗竭T细胞、NK细胞或某一成熟亚型。'),
 ('本文主要解释层级','固定root下的分支结构，分支间的表达程序差异，以及程序沿伪时序的变化。具体细胞类型转换需要另外的身份和谱系证据。')
])
BUILD.mkdir(parents=True,exist_ok=True)
(BUILD/'current_explanations.json').write_text(json.dumps(P,ensure_ascii=False,indent=2),encoding='utf-8')
print('Prepared',len(P),'current-result explanation slides')
